"""
Base classes and concrete rule-based controllers for energy_system_control.

This module defines the abstract :class:`Controller` interface shared by all
controllers of the package, together with two concrete controllers:

- :class:`HeaterControllerWithBandwidth`: on/off control of a heater (or heat
  pump) that keeps a measured storage temperature within a comfort band.
- :class:`ChargeController`: rule-based charge/discharge of a battery through
  its charger, driven by the AC-side power balance.

Unit conventions: internal states use SI units, except power and energy which
are expressed in `kW` and `kJ`. Temperatures read from sensors are in `K`,
while user-facing temperature inputs are given in `°C` and converted
internally with C2K. Durations given in `h` are converted to `s` multiplying
by 3600. For power flows and control actions, the sign convention is positive
when the flow enters the controlled component and negative when it leaves it.
"""
from typing import List, Dict, Any
from abc import ABC, abstractmethod
from energy_system_control.helpers import *
from energy_system_control.components.base import Component
from energy_system_control.core.base_classes import InitContext
from energy_system_control.sensors.sensors import Sensor
from energy_system_control.sim.state import SimulationState
from energy_system_control.controllers.predictors import Predictor

class Controller(ABC):
    """
    Abstract base class for all controllers.

    A controller reads measurements from a set of sensors (and optionally
    predictions from predictors), computes an action for each controlled
    component through the abstract method :meth:`_compute_action`, and then
    applies dynamic limitations (minimum ON/OFF times) via
    :meth:`check_dynamic_limitations` before returning the action from
    :meth:`get_action`.

    Actions are dictionaries mapping each controlled component name to its
    action value. For on/off components the action is a dimensionless load
    factor (1.0 = fully ON, 0.0 = OFF); for power-based components (e.g.
    battery chargers) the action is a power `kW`, positive when the power
    enters the component (e.g. charging) and negative when it leaves (e.g.
    discharging).
    """
    name: str
    time: float
    time_id: int
    time_step: float
    controlled_component_names: List[str]
    sensor_names: Dict[str, str]
    predictor_names: Dict[str, str]
    controlled_components: Dict[str, Component]
    sensors: Dict[str, Sensor]
    predictors: Dict[str, Predictor]
    obs: dict
    previous_action: dict
    minimum_load: dict
    minimum_time_on: dict
    minimum_time_off: dict
    def __init__(self, 
                 name, 
                 controlled_components: List[str], 
                 sensors: Dict[str, str],
                 minimum_time_off_h: dict = None,
                 minimum_time_on_h: dict = None,
                 predictors: Dict[str, str] = None,
                 minimum_load: dict = None):
        """
        Class for a generic controller

        Parameters
        ----------
        name : str
            Name of the controller `-`
        controlled_components : list of str
            A list of the names of the controlled components. Component
            objects are also accepted and are converted to their ``name``
            attribute.
        sensors : dict
            A dictionary where each item corresponds to a sensor: the key is
            the name of the variable read by the controller (e.g. 'Storage
            temperature') and the value is the name of the sensor. Sensor
            objects are also accepted and are converted to their ``name``
            attribute.
        minimum_time_off_h : dict, optional
            Dictionary mapping a controlled component name to the minimum time
            `h` that the component must remain OFF before it can be turned ON
            again. Values are converted to `s` multiplying by 3600. Defaults
            to an empty dictionary.
        minimum_time_on_h : dict, optional
            Dictionary mapping a controlled component name to the minimum time
            `h` that the component must remain ON before it can be turned OFF
            again. Values are converted to `s` multiplying by 3600. Defaults
            to an empty dictionary.
        predictors : dict, optional
            A dictionary of the predictors used by the controller: the key is
            the name of the variable to be predicted and the value is the name
            of the predictor. Defaults to an empty dictionary.
        minimum_load : dict, optional
            Dictionary mapping a controlled component name to its minimum
            load `-` (fraction of nominal power) applied when the component
            is forced to stay ON by the minimum-time limitations. Defaults to
            0.0 for every controlled component.
        """
        # Inizializzazione sicura degli argomenti mutabili
        if minimum_time_off_h is None:
            minimum_time_off_h = {}
        if minimum_time_on_h is None:
            minimum_time_on_h = {}
        if predictors is None:
            predictors = {}
        if minimum_load is None:
            minimum_load = {k: 0.0 for k in controlled_components}

        self.name = name
        # Accept both names (str) and objects (Component/Sensor/Predictor) anywhere a name is expected
        self.controlled_component_names = [name_of(c) for c in controlled_components]
        self.sensor_names = {var: name_of(s) for var, s in sensors.items()}
        self.predictor_names = {var: name_of(p) for var, p in predictors.items()}
        self.minimum_time_off = {name_of(k): v*3600 for k, v in minimum_time_off_h.items()}
        self.minimum_time_on = {name_of(k): v*3600 for k, v in minimum_time_on_h.items()}
        self.on_off_time_limitations = bool(len(self.minimum_time_off) + len(self.minimum_time_on))
        self.minimum_load = minimum_load

    def initialize(self, ctx: InitContext):
        """
        Bind the controller to the environment: resolve controlled components,
        sensors and predictors by name and initialize the memory of the
        previous actions (0) and of the time since the last state change
        (0.0 `s`) for each controlled component.

        Parameters
        ----------
        ctx : InitContext
            Initialization context providing access to the environment
            (components, sensors, predictors).
        """
        self.load_controlled_components(ctx.environment.components)
        self.load_sensors(ctx.environment.sensors)
        self.load_predictors(ctx.environment.predictors)
        self.previous_action = {comp: 0 for comp in self.controlled_components}
        self.time_since_last_state_change = {comp: 0.0 for comp in self.controlled_components}

    def get_obs(self, environment, state) -> Dict[str, Any]:
        """
        Read all sensors and predictions for the current time step.

        Parameters
        ----------
        environment
            Current simulation environment.
        state : SimulationState
            Current simulation state.

        Returns
        -------
        dict
            Dictionary mapping each sensor variable name to its measurement
            (units depend on the sensor, e.g. `K` for temperatures, `kW` for
            powers, `-` for SOC). Predictions are stored in
            ``self.predictions``.
        """
        self.obs = {var: sensor.get_measurement() for var, sensor in self.sensors.items()}
        self.predictions = {var: predictor.predict(state) for var, predictor in self.predictors.items()}
        return self.obs

    def _resolve_named(self, kind: str, names, pool: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve names (or objects) against a registry, raising a KeyError with close-match suggestions if unknown."""
        resolved = {}
        for name in names:
            name = name_of(name)
            if name not in pool:
                suggestions = close_matches(name, pool.keys())
                msg = (f"Controller '{self.name}': unknown {kind} '{name}'. "
                       f"Available {kind}s: {sorted(pool)}")
                if suggestions:
                    msg += f". Did you mean: {suggestions}?"
                raise KeyError(msg)
            resolved[name] = pool[name]
        return resolved

    def load_controlled_components(self, components: Dict[str, Any]):
        """Resolve the controlled component names against the environment's components registry."""
        self.controlled_components = self._resolve_named('component', self.controlled_component_names, components)

    def load_sensors(self, sensors: Dict[str, Any]):
        """Resolve the sensor names against the environment's sensors registry, keyed by variable name."""
        self.sensors = {var: self._resolve_named('sensor', [sensor_name], sensors)[name_of(sensor_name)]
                        for var, sensor_name in self.sensor_names.items()}

    def load_predictors(self, predictors: Dict[str, Any]):
        """Resolve the predictor names against the environment's predictors registry, keyed by variable name."""
        self.predictors = {var: self._resolve_named('predictor', [predictor_name], predictors)[name_of(predictor_name)]
                           for var, predictor_name in self.predictor_names.items()}

    def get_action(self, state, **kwargs):
        """
        Compute the action for the current time step and apply the dynamic
        limitations (minimum ON/OFF times).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` and ``state.time_step``
            are in `s`).
        **kwargs
            Extra keyword arguments forwarded to :meth:`_compute_action`.

        Returns
        -------
        dict
            Dictionary mapping each controlled component name to its action
            after dynamic limitations. The same dictionary is stored in
            ``self.previous_action``.
        """
        action = self._compute_action(state, **kwargs)
        action = self.check_dynamic_limitations(state, action)
        self.previous_action = action
        return action

    @abstractmethod
    def _compute_action(self, state, **kwargs):
        """Compute the raw action dictionary for the current state. Must be implemented by subclasses."""
        raise NotImplementedError

    def check_dynamic_limitations(self, state, action):
        """
        Apply dynamic limitations to a raw action (currently only the minimum
        ON/OFF times).

        Parameters
        ----------
        state : SimulationState
            Current simulation state.
        action : dict
            Raw action dictionary mapping controlled component names to
            actions.

        Returns
        -------
        dict
            The limited action dictionary.
        """
        action = self.check_time_elapsed_since_last_state_change(
            state, action
        )
        # Future:
        # action = self.check_ramp_limits(state, action)
        return action

    def check_time_elapsed_since_last_state_change(self, state, action):
        """
        Enforce the minimum ON/OFF times on on/off controlled components.

        For each controlled component with both a minimum time OFF and a
        minimum time ON defined (stored in `s`), a requested state change
        (action > 0 vs previous action <= 0) is only accepted if the time
        elapsed since the last state change `s` is at least the corresponding
        minimum; otherwise the component is kept OFF (action set to 0.0) or
        kept ON at its minimum load `-`.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time_step`` in `s`).
        action : dict
            Raw action dictionary mapping controlled component names to
            actions.

        Returns
        -------
        dict
            The limited action dictionary.
        """
        # Method to ensure that the controlled component is not turned ON/OFF too often
        if self.on_off_time_limitations:
            for component_name in self.controlled_component_names:
                # Salta i componenti che non hanno vincoli di tempo definiti per evitare KeyError
                if component_name not in self.minimum_time_off or component_name not in self.minimum_time_on:
                    continue

                # we force the boolean representation of the current and previous state to avoid issues with float comparisons
                current_state_is_on = bool(action[component_name] > 0)
                previous_state_is_on = bool(self.previous_action.get(component_name, 0) > 0)

                # Check whether the action is valid
                if current_state_is_on == previous_state_is_on:
                    # If the state has not changed we simply update the time elapsed since last state change
                    self.time_since_last_state_change[component_name] += state.time_step
                elif current_state_is_on and not previous_state_is_on:
                    # the component needs to be turned ON, we check if the minimum time OFF has passed
                    if self.time_since_last_state_change[component_name] >= self.minimum_time_off[component_name]:
                        self.time_since_last_state_change[component_name] = 0.0
                    else:
                        # If the minimum time OFF has not passed, we keep the component OFF
                        action[component_name] = 0.0
                        self.time_since_last_state_change[component_name] += state.time_step
                elif not current_state_is_on and previous_state_is_on:
                    # the component needs to be turned OFF, we check if the minimum time ON has passed
                    if self.time_since_last_state_change[component_name] >= self.minimum_time_on[component_name]:
                        self.time_since_last_state_change[component_name] = 0.0
                    else:
                        # If the minimum time ON has not passed, we keep the component ON
                        action[component_name] = self.minimum_load.get(component_name, 0.0)
                        self.time_since_last_state_change[component_name] += state.time_step
        return action
    
class HeaterControllerWithBandwidth(Controller):
    """
    Controller for a heater with a bandwidth: it tries to keep the temperature within the specific band

    The temperature T read from ``temperature_sensor`` `K` is compared against
    the comfort setpoint and its bandwidth (hysteresis):

    - if T <= T_comfort: the heater is turned ON (action = 1);
    - if T_comfort < T <= T_comfort + bandwidth: the previous action is kept;
    - if T > T_comfort + bandwidth: the heater is turned OFF (action = 0).

    An external input > 0 (e.g. a PV-available signal) forces the heater ON,
    overriding the bandwidth logic. Minimum ON/OFF times can be enforced
    through the base class dynamic limitations.

    The action returned by :meth:`get_action` is a dictionary
    ``{controlled_component: 1 | 0 | previous action}``, i.e. a dimensionless
    on/off command `-`.
    """
    def __init__(self, 
                 name, 
                 controlled_component: str, 
                 temperature_sensor: str,
                 temperature_comfort: float, 
                 temperature_bandwidth: float,
                 minimum_time_off_h: float | None = None,
                 minimum_time_on_h: float | None = None):
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        controlled_component : str
            Name (or object) of the controlled heater/heat pump component.
        temperature_sensor : str
            Name (or object) of the sensor measuring the storage temperature;
            the reading is expected in `K` and is stored under the variable
            'Storage temperature'.
        temperature_comfort : float
            Comfort temperature setpoint `°C`, converted internally to
            kelvin via C2K.
        temperature_bandwidth : float
            Width of the hysteresis band `K` added above the comfort setpoint
            (a temperature difference, numerically equal in °C; not
            converted).
        minimum_time_off_h : float, optional
            Minimum time the heater must stay OFF before being turned ON
            again `h`, converted to `s` multiplying by 3600. Defaults to None
            (no limitation).
        minimum_time_on_h : float, optional
            Minimum time the heater must stay ON before being turned OFF again
            `h`, converted to `s` multiplying by 3600. Defaults to None (no
            limitation).
        """

        if minimum_time_off_h is not None:
            minimum_time_off_h = {controlled_component: minimum_time_off_h}
        else:
            minimum_time_off_h = {}
            
        if minimum_time_on_h is not None:
            minimum_time_on_h = {controlled_component: minimum_time_on_h}
        else:
            minimum_time_on_h = {}
            
        super().__init__(name, 
                         [controlled_component], 
                         {'Storage temperature': temperature_sensor}, 
                         minimum_time_off_h=minimum_time_off_h,
                         minimum_time_on_h=minimum_time_on_h)
                         
        self.temperature_comfort = C2K(temperature_comfort)
        self.temperature_bandwidth = temperature_bandwidth
        self.temperature_sensor_name = temperature_sensor
        self.controlled_heater_name = controlled_component

    def _compute_action(self, state: SimulationState, external_input: int | float = 0):
        """
        Compute the on/off action of the heater for the current time step.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time_step`` in `s`).
        external_input : int or float, optional
            External dimensionless override: if > 0, the heater is forced ON
            (action = max(external_input, bandwidth action)). Defaults to 0.

        Returns
        -------
        dict
            ``{controlled_heater_name: 1 | 0 | previous action}`` after the
            minimum ON/OFF time check.
        """
        temperature = self.obs["Storage temperature"]
        action = {}
        if temperature <= self.temperature_comfort:
            action[self.controlled_heater_name] = 1
        elif temperature <= self.temperature_comfort + self.temperature_bandwidth:
            action = self.previous_action.copy()
        else: 
            action[self.controlled_heater_name] = 0
        if external_input > 0:
            action[self.controlled_heater_name] = max(external_input, action[self.controlled_heater_name])
        action = self.check_time_elapsed_since_last_state_change(state, action)
        self.previous_action = action
        return action


class ChargeController(Controller):
    """
    Rule-based controller for charging/discharging a battery through its charger.

    The controller reads the battery SOC `-` and, optionally, the PV power
    `kW` and the AC-side output power `kW`. The DC-side balance
    ``DC_balance = PV_power + AC_output / baseline_inverter_efficiency``
    `kW` sets the desired direction: if positive the battery is charged, if
    negative it is discharged. The requested energy per time step `kJ` is
    limited both by the charger power limits `kW` and by the energy actually
    available in the battery between SOC_min and SOC_max (the battery capacity
    is stored in `kJ`).

    The action returned by :meth:`get_action` is
    ``{'<battery_name>_charger': power `kW`}``, positive when charging (power
    entering the battery) and negative when discharging.
    """
    battery_name: str
    battery_charger_name: str
    SOC_max: float
    SOC_min: float
    baseline_battery_efficiency: float
    baseline_inverter_efficiency: float
    def __init__(self, name, 
                 battery_name: str,   
                 battery_SOC_sensor_name: str, 
                 AC_output_sensor_name: str | None = None,
                 PV_power_sensor_name: str | None = None,
                 SOC_min: float = 0.3, 
                 SOC_max: float = 0.9, 
                 baseline_battery_efficiency: float = 0.9,
                 baseline_inverter_efficiency: float = 0.92):
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        battery_name : str
            Name (or object) of the controlled battery; its charger is assumed
            to be named ``'<battery_name>_charger'``.
        battery_SOC_sensor_name : str
            Name (or object) of the sensor reading the battery state of charge
            `-`, stored under the variable 'battery SOC'.
        AC_output_sensor_name : str, optional
            Name (or object) of the sensor reading the AC-side output power
            `kW` (e.g. the inverter AC output), stored under the variable
            'output power'. If None, this variable is not read. Defaults to
            None.
        PV_power_sensor_name : str, optional
            Name (or object) of the sensor reading the PV power `kW`, stored
            under the variable 'PV power'. If None, this variable is not read.
            Defaults to None.
        SOC_min : float, optional
            Minimum allowed state of charge `-`, used as discharge limit.
            Defaults to 0.3.
        SOC_max : float, optional
            Maximum allowed state of charge `-`, used as charge limit.
            Defaults to 0.9.
        baseline_battery_efficiency : float, optional
            Battery charge/discharge efficiency `-` used to relate the stored
            energy `kJ` to the charger power. Defaults to 0.9.
        baseline_inverter_efficiency : float, optional
            Inverter efficiency `-` used to convert the AC output power `kW`
            to the DC side. Defaults to 0.92.
        """
        # battery_name and the sensor arguments may be names (str) or objects
        battery_name = name_of(battery_name)
        battery_SOC_sensor_name = name_of(battery_SOC_sensor_name)
        if AC_output_sensor_name is not None:
            AC_output_sensor_name = name_of(AC_output_sensor_name)
        if PV_power_sensor_name is not None:
            PV_power_sensor_name = name_of(PV_power_sensor_name)
        self.battery_name = battery_name
        self.battery_charger_name = f'{battery_name}_charger'
        self.SOC_min = SOC_min
        self.SOC_max = SOC_max
        self.baseline_battery_efficiency = baseline_battery_efficiency
        self.baseline_inverter_efficiency = baseline_inverter_efficiency
        sensors = {'battery SOC': battery_SOC_sensor_name}
        if PV_power_sensor_name is not None:
            sensors['PV power'] = PV_power_sensor_name
        if AC_output_sensor_name is not None:
            sensors['output power'] = AC_output_sensor_name
        super().__init__(name, controlled_components=[self.battery_charger_name, self.battery_name], sensors = sensors)
    
    def initialize(self, ctx):
        """Bind components and sensors from the initialization context (see :meth:`Controller.initialize`)."""
        super().initialize(ctx)      

    def _compute_action(self, state: SimulationState):
        """
        Compute the battery charger power for the current time step.

        Positive action means charging the battery. The action `kW` is
        limited by the charger maximum charge/discharge power `kW` and by the
        energy available in the battery between SOC_min and SOC_max `kJ`
        (capacity stored in `kJ`, divided by ``state.time_step`` `s`).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time_step`` in `s`).

        Returns
        -------
        dict
            ``{battery_charger_name: power `kW`}``.
        """
        # In the case of the inverter, the action is the energy required to balance the controlled sensor node (normally the exchange with the grid)
        # This involves two checks:
        #   - Power check (the power should not be higher than what is allowed by the battery)
        #   - Energy check (we should not be asking from the battery more energy then what is stored inside)
        PV_power_input = self.obs['PV power'] if 'PV power' in self.obs.keys() else 0.0
        AC_output = self.obs['output power'] if 'output power' in self.obs.keys() else 0.0
        DC_output = AC_output / self.baseline_inverter_efficiency
        DC_balance = PV_power_input + DC_output
        SOC = self.obs['battery SOC']
        # Deriving action. NOTE: Positive action means charging the battery
        if DC_balance >= 0:  # If the node balance is positive, the inverter will try to charge the battery
            energy_to_charge = min(self.controlled_components[self.battery_name].charger.get_maximum_charge_power(), DC_balance) * state.time_step  # First we limit based on battery power limits
            action_value = min(self.controlled_components[self.battery_name].battery_pack.max_capacity * (self.SOC_max - SOC) * self.baseline_battery_efficiency, energy_to_charge) / state.time_step # Then we limit based on the available energy
        else:
            energy_to_discharge = min(self.controlled_components[self.battery_name].charger.get_maximum_discharge_power(), -DC_balance) * state.time_step # First we limit based on battery power limits
            action_value = -min(self.controlled_components[self.battery_name].battery_pack.max_capacity * (SOC - self.SOC_min) * self.baseline_battery_efficiency, energy_to_discharge) / state.time_step # Then we limit based on the available energy
        action = {self.battery_charger_name: action_value}
        self.previous_action = action
        return action
