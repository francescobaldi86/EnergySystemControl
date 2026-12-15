"""
Composite battery components.

This module provides ready-to-use battery models implemented as composite
components, i.e. a controlled charger (BatteryCharger) internally connected to
a battery pack (BatteryPack or LithiumIonBatteryPack, selected via a registry):

- Battery: generic battery with configurable capacity, C-rate/E-rate and
  charge/discharge efficiencies.
- LithiumIonBattery: lithium-ion battery (lithium-ion pack) with a minimum
  state-of-charge discharge limit.
- LeadAcidBattery: VRLA GEL lead-acid battery with a minimum-SOC cut-off and
  linear discharge-power derating at low SOC.
"""

import copy

from energy_system_control.components.base import CompositeComponent
from energy_system_control.components.controlled_components.electric import BatteryCharger
from energy_system_control.components.storage_units.electric_storage import BatteryPack, LithiumIonBatteryPack
from energy_system_control.sim.state import SimulationState

BATTERY_REGISTRY = {
    "base": BatteryPack,
    "lithium ion": LithiumIonBatteryPack,
}

class Battery(CompositeComponent):
    """
    Composite model of an electric battery.

    The battery is composed of a BatteryCharger (a controlled component,
    exposed through the main electricity port) internally connected to a
    battery pack (BatteryPack or LithiumIonBatteryPack, chosen via
    ``battery_type``). The controller-facing action is an electric power
    request `kW`: a positive action charges the battery, a negative action
    discharges it. The charger saturates the request at the maximum
    charge/discharge power (capacity `kWh` times C-rate/E-rate) and applies
    the charge/discharge efficiencies `-`.

    Sign convention: a flow is positive when it enters the component and
    negative when it leaves it, so charging corresponds to a positive flow
    at the main port and discharging to a negative one.

    The state of charge SOC `-` is tracked by the internal battery pack,
    which stores the capacity internally as energy in `kJ`
    (capacity `kWh` * 3600). SOC changes with the energy flowing through
    the pack port over the time step (time_step in `s`) minus the
    self-discharge losses; the pack raises an error if SOC leaves the [0, 1]
    range.

    Ports (all on the 'electricity' layer, flows in `kW`):
    - main_connection_port_name = '<name>_electricity_port': external port;
      positive flow charges the battery, negative flow discharges it.
    - charger_port_name = '<name>_charger_port' and
      battery_pack_port_name = '<name>_pack_electricity_port': internal
      ports connecting the charger to the pack.
    """
    c_rate: float
    e_rate: float
    main_connection_port_name: str
    charger_port_name: str
    battery_pack_port_name: str
    battery_pack : BatteryPack
    charger: BatteryCharger
    SOC: float

    def __init__(self, 
                 name: str,
                 capacity: float,
                 battery_type: str = 'base', 
                 crate: float = 1.0, 
                 erate: float = 1.0, 
                 efficiency_charge: float = 0.92, 
                 efficiency_discharge: float = 0.94, 
                 SOC_0: float = 0.5, 
                 self_discharge_rate: float = 0.0):
        """
        Model of a simple electric battery.

        Parameters
        ----------
        name : str
            Name of the component. Used as prefix for the port names.
        capacity : float
            Design maximum energy capacity `kWh` of the battery. Internally converted to energy in `kJ` (multiplied by 3600) in the battery pack.
        battery_type : str, optional
            Key of BATTERY_REGISTRY selecting the battery pack class: 'base' for BatteryPack, 'lithium ion' for LithiumIonBatteryPack. Defaults to 'base'.
        crate : float, optional
            C-rate `-` of the battery. Sets the maximum charging power `kW` as capacity `kWh` * crate (if crate = 1, P_charge_max `kW` = E_max `kWh`). Defaults to 1.0.
        erate : float, optional
            E-rate `-` of the battery. Sets the maximum discharging power `kW` as capacity `kWh` * erate (if erate = 1, P_discharge_max `kW` = E_max `kWh`). Defaults to 1.0.
        efficiency_charge : float, optional
            Efficiency `-` of the charging process, i.e. the fraction of the power drawn at the main port that is stored in the pack. Defaults to 0.92.
        efficiency_discharge : float, optional
            Efficiency `-` of the discharging process, i.e. the fraction of the stored power that is released at the main port. Defaults to 0.94.
        SOC_0 : float, optional
            Battery state of charge `-` at simulation start (0 = empty, 1 = full). Defaults to 0.5.
        self_discharge_rate : float, optional
            Battery self-discharge rate `-/h`, i.e. the fraction of the current charge lost per hour. Defaults to 0.0 (no self-discharge).
        """
        super().__init__(name, {})
        self.crate = crate
        self.erate = erate
        self.main_connection_port_name = f'{name}_electricity_port'
        self.charger_port_name = f'{name}_charger_port'
        self.battery_pack_port_name = f'{name}_pack_electricity_port'
        cls = BATTERY_REGISTRY[battery_type]
        self.battery_pack = cls(name = f'{self.name}_pack', capacity = capacity, SOC_0 = SOC_0, self_discharge_rate = self_discharge_rate)
        self.charger = BatteryCharger(name = f'{name}_charger',
                                      main_port_name = self.main_connection_port_name,
                                      max_charging_power = capacity * self.crate,
                                      max_discharging_power = capacity * self.erate, 
                                      efficiency_charge = efficiency_charge,
                                      efficiency_discharge = efficiency_discharge,
                                      battery_pack = self.battery_pack)

    def get_internal_components(self):
        """Return the internal components of the composite: the battery pack and the charger, keyed by their names."""
        return {f'{self.name}_pack': self.battery_pack, f'{self.name}_charger': self.charger}

    def get_internal_connections(self):
        """Return the internal connections as (port, port) tuples: the battery pack port is connected to the charger port."""
        return [(self.battery_pack_port_name, self.charger_port_name)]

    def __deepcopy__(self, memo):
        """Deep-copy the battery and re-run the charger.step wrapping hook on the copy (see _wrap_charger_step)."""
        # copy.deepcopy treats functions as atomic, so a charger.step wrapper stored as an
        # instance attribute (a closure over the original battery) would keep referencing the
        # original object in the copy. We therefore re-run the wrapping hook on the copy.
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            setattr(new, key, copy.deepcopy(value, memo))
        new._wrap_charger_step()
        return new

    def _wrap_charger_step(self):
        """Hook for subclasses that wrap charger.step; re-run after a deepcopy."""

    @property
    def SOC(self):
        """State of charge `-` of the internal battery pack (0 = empty, 1 = full)."""
        return self.battery_pack.SOC
    

class LithiumIonBattery(Battery):
    """
    Lithium-ion battery: a Battery composite built with a lithium-ion pack
    (battery_type forced to 'lithium ion', i.e. LithiumIonBatteryPack).

    The lithium-ion pack defines its own SOC_min/SOC_max bounds, and the
    BatteryCharger linearly derates the maximum charge/discharge power when
    the SOC approaches those limits. In addition, the charger step is
    wrapped so that any discharge request (action < 0 `kW`) is clamped to
    0.0 `kW` when the SOC is at or below this class's SOC_min.
    """

    def __init__(self, SOC_min: float = 0.1, **kwargs):
        """
        Parameters
        ----------
        SOC_min : float, optional
            Minimum state of charge `-` below which no discharge is allowed; discharge actions are set to 0.0 `kW`. Defaults to 0.1.
        **kwargs
            Forwarded to Battery.__init__ (name, capacity `kWh`, crate `-`, erate `-`, efficiency_charge `-`, efficiency_discharge `-`, SOC_0 `-`, self_discharge_rate `-/h`); battery_type is forced to 'lithium ion'.
        """
        # we initialize the mother class creating self.charger and self.battery_pack with the lithium ion type
        super().__init__(**kwargs, battery_type='lithium ion')

        self.SOC_min = SOC_min

        self._wrap_charger_step()

    def _wrap_charger_step(self):
        """Wrap charger.step so that discharge actions are blocked when SOC <= SOC_min."""
        # bind the unwrapped step from the class: after a deepcopy self.charger.step is the
        # stale closure of the original object, so it must not be reused as original_step
        original_step = BatteryCharger.step.__get__(self.charger, BatteryCharger)

        # we define a new step method that checks the SOC before allowing discharge
        def safe_charger_step(state, action=None):
            # if there is a discharge action and the SOC is below the minimum, we set the action to 0 (no discharge)
            if action is not None and action < 0 and self.battery_pack.SOC <= self.SOC_min:
                action = 0.0
            return original_step(state, action)

        # we override the step method of the charger with our new safe method
        self.charger.step = safe_charger_step


class LeadAcidBattery(Battery):
    """
    Model of a VRLA GEL deep-cycle lead-acid battery (e.g., Victron BAT412126101), based on the generic Battery composite with a standard BatteryPack (battery_type = 'base').

    The capacity `kWh` is also stored in the attribute battery_capacity. The
    charger step is wrapped to enforce, on top of the base Battery behaviour:
    - overcharge prevention: the charge action `kW` is limited so that the
      SOC cannot exceed 1.0 within the current time step;
    - deep-discharge cut-off: the discharge action is set to 0.0 `kW` when
      SOC <= SOC_min;
    - linear derating: for SOC between SOC_min and SOC_derate, the maximum
      discharge power is linearly reduced from its rated value down to 0 at
      SOC_min. The rated maximum discharging power of the charger is
      hard-coded to 0.636 `kW`.
    """

    def __init__(self, SOC_min: float = 0.3, SOC_derate: float = 0.6, **kwargs):
        """
        Model of a VRLA GEL Deep Cycle Lead-Acid Battery (e.g., Victron BAT412126101).

        Parameters
        ----------
        SOC_min : float, optional
            Minimum state of charge `-` below which the battery stops providing power (depth-of-discharge limit); discharge actions are set to 0.0 `kW`. Defaults to 0.3.
        SOC_derate : float, optional
            State of charge `-` threshold below which the maximum discharge power starts to linearly derate towards 0 at SOC_min. Defaults to 0.6.
        **kwargs
            Forwarded to Battery.__init__ (name, capacity `kWh`, crate `-`, erate `-`, efficiency_charge `-`, efficiency_discharge `-`, SOC_0 `-`, self_discharge_rate `-/h`). If only crate is given, erate is set equal to crate. Defaults applied here unless overridden: efficiency_charge = 0.85 `-`, efficiency_discharge = 0.95 `-`, self_discharge_rate = 0.0000277 `-/h` (< 2 % per month at 20 °C, converted to an hourly basis); battery_type is forced to 'base'.
        """
        # Set typical physical parameters for GEL VRLA batteries
        kwargs.setdefault('efficiency_charge', 0.85)
        kwargs.setdefault('efficiency_discharge', 0.95)
        # Self-discharge rate of <2% per month (at 20°C) converted to an hourly basis
        kwargs.setdefault('self_discharge_rate', 0.0000277) 
        
        # Allinea erate a crate se erate non è stato specificato esplicitamente
        if 'crate' in kwargs and 'erate' not in kwargs:
            kwargs['erate'] = kwargs['crate']
            
        # Initialize the mother class utilizing 'base' to load the standard BatteryPack from BATTERY_REGISTRY
        super().__init__(**kwargs, battery_type='base')
        
        self.SOC_min = SOC_min
        self.SOC_derate = SOC_derate
        
        self.battery_capacity = kwargs.get('capacity', 0.0)

        self.charger.max_discharging_power = 0.636
        
        self._wrap_charger_step()

    def _wrap_charger_step(self):
        """Wrap charger.step to enforce overcharge prevention, the SOC_min cut-off and linear discharge derating."""
        # bind the unwrapped step from the class: after a deepcopy self.charger.step is the
        # stale closure of the original object, so it must not be reused as original_step
        original_step = BatteryCharger.step.__get__(self.charger, BatteryCharger)

        def safe_charger_step(state, action=None):
            if action is not None: 
                current_soc = self.battery_pack.SOC
                dt_h = state.time_step / 3600.0 # CORRETTO: conversione da secondi a ore
                
                # Charge: Overcharge prevention (Virtual Curtailment)
                if action > 0:
                    # Maximum energy (kWh) that the battery can still store before reaching 100%
                    energy_space_kwh = self.battery_capacity * max(0.0, 1.0 - current_soc)
                    
                    # Maximum acceptable power in this step without exceeding SOC = 1.0
                    max_charge_power = energy_space_kwh / (self.charger.efficiency_charge * dt_h)
                    
                    # The final physical limit is the minimum between the remaining thermodynamic space 
                    # and the nominal maximum charging power (C-rate limit)
                    max_charge_power = min(max_charge_power, self.charger.max_charging_power)
                    
                    # Cut the excess power requested by the controller
                    action = min(action, max_charge_power)

                # Deep discharge prevention and linear derating 
                elif action < 0:
                    # Absolute cutoff of power output if the SOC drops below the critical minimum threshold
                    if current_soc <= self.SOC_min:
                        action = 0.0  
                    else: 
                        # 1. Limite energetico del time-step
                        available_energy_kwh = self.battery_capacity * (current_soc - self.SOC_min)
                        max_step_discharge = (-available_energy_kwh * self.charger.efficiency_discharge / dt_h)
                        
                        # 2. Limite di potenza fisica (con o senza derating)
                        if current_soc < self.SOC_derate:
                            derating_factor = (current_soc - self.SOC_min) / (self.SOC_derate - self.SOC_min)
                            max_power_discharge = -self.charger.max_discharging_power * derating_factor
                        else:
                            max_power_discharge = -self.charger.max_discharging_power
                            
                        # Limit the requested discharge action to what the battery can physically provide
                        action = max(action, max_power_discharge, max_step_discharge)
                        
            return original_step(state, action)
        
        # Override the default charger step method with the new constrained method
        self.charger.step = safe_charger_step