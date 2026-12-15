"""Sensors for observing ports and components during a simulation.

A sensor is measured once per time step by the simulator and exposes the
result through ``get_measurement()``, where controllers and predictors can
read it.  Measured quantities follow the package unit conventions: SI units
internally, except power and energy which are in `kW` and `kJ`; therefore
temperatures are in `K`, powers in `kW`, and dimensionless quantities (SOC,
ratios) in `-`.  Port flows are positive when they enter the component that
owns the port and negative when they leave it.

Main classes:

- :class:`Sensor` -- abstract base class (``measure``, ``get_measurement``).
- :class:`PortSensor`, :class:`ComponentSensor` -- bases for sensors that
  read a port or a component.
- :class:`FlowTemperatureSensor`, :class:`PowerSensor`,
  :class:`ElectricPowerSensor`, :class:`HeatPowerSensor` -- port-based
  measurements (temperature in `K`, power in `kW`).
- :class:`SOCSensor`, :class:`TankTemperatureSensor`,
  :class:`HotWaterDemandSensor` -- component-based measurements (`-`, `K`,
  `kW`).
- :class:`SensorWithMemory` -- rolling time window of another sensor's output.
- :class:`DemandRatioSensor`, :class:`HotWaterDemandRatioSensor` -- cumulative
  daily energy demand relative to a reference daily consumption, `-`.
"""

from energy_system_control.components.storage_units.thermal_storage import HotWaterStorage, MultiNodeHotWaterTank
from energy_system_control.core.base_classes import InitContext
from energy_system_control.core.port import Port
from abc import ABC, abstractmethod
from collections import deque
from importlib.resources import files
from typing import Literal
import numpy as np
import pandas as pd

class Sensor(ABC):
    """Abstract base class for all sensors.

    A sensor reads one quantity (a port flow, a component state, ...) from the
    simulation at every time step and stores it in ``current_measurement``,
    where controllers and predictors can access it via :meth:`get_measurement`.

    Subclasses must implement :meth:`measure`.  The unit of the measurement is
    determined by the subclass and is documented on each subclass (e.g. `K`
    for temperatures, `kW` for power, `-` for SOC and demand ratios).
    """

    name: str
    current_measurement: float
    def __init__(self, name):
        """
        Parameters
        ----------
        name : str
            Unique name of the sensor, used as key in ``environment.sensors``.
        """
        self.name = name

    def get_measurement(self):
        """Return the measurement taken at the last time step.

        Returns
        -------
        float | np.ndarray | None
            ``self.current_measurement``, in the unit of the concrete sensor
            (`K` for temperatures, `kW` for power, `-` for SOC/ratios, or an
            array of such values for :class:`SensorWithMemory`).
        """
        return self.current_measurement

    def get_measurement_size(self):
        """Return the number of values in one measurement.

        Returns
        -------
        int
            Size of ``current_measurement``; 1 for scalar sensors (overridden
            by :class:`SensorWithMemory`).
        """
        return 1

    @abstractmethod
    def measure(self, environment, state):
        """Read the current value from the simulation and store it in
        ``current_measurement``.

        Parameters
        ----------
        environment : Environment
            The simulation environment, providing the ``ports``, ``components``
            and ``sensors`` dictionaries and the ``resolve_port`` /
            ``resolve_component`` / ``resolve_sensor`` helpers.
        state : SimulationState
            Current simulation state: ``state.time`` and ``state.time_step``
            are the elapsed simulation time and the step length in `s`,
            ``state.time_id`` is the step index, ``state.simulation_start_datetime``
            the optional calendar start, and ``state.environmental_data`` holds
            e.g. the cold-water temperature in `K`.
        """
        pass

    def _resolve_refs(self, environment):
        """Hook called once at initialization: resolve object references
        (ports, components, sensors) against the environment. Default: no-op."""
        pass

    def initialize(self, ctx: InitContext):
        """Resolve references against the environment and take a first measurement.

        Parameters
        ----------
        ctx : InitContext
            Initialization context holding ``environment`` and ``state``.
        """
        self._resolve_refs(ctx.environment)
        self.measure(ctx.environment, ctx.state)

    def reset(self):
        """Reset the sensor: set ``current_measurement`` to ``None``."""
        self.current_measurement = None


class PortSensor(Sensor):
    """Base class for sensors that operate on a
    :class:`~energy_system_control.core.port.Port`.

    The port is specified by ``port_name`` and resolved against the
    environment once at initialization (see :meth:`_resolve_refs`).  Port
    flows follow the package sign convention: a flow is positive when it
    enters the component that owns the port, negative when it leaves it.
    """
    port_name: str
    def __init__(self, name: str, port_name):
        """
        Parameters
        ----------
        name : str
            Unique name of the sensor, used as key in ``environment.sensors``.
        port_name : Port | str | tuple | Component
            The port to read from: a ``Port`` object, a full port-name string
            (e.g. ``'heat_pump_heat_output_port'``), a ``(component, role)``
            tuple, or a single-port ``Component``.
        """
        super().__init__(name)
        self.port_spec = port_name
        self.port_name = port_name if isinstance(port_name, str) else getattr(port_name, 'name', None)
        self._port = port_name if isinstance(port_name, Port) else None

    def _resolve_refs(self, environment):
        resolver = getattr(environment, 'resolve_port', None)
        if resolver is not None:
            self._port = resolver(self.port_spec)
            self.port_name = self._port.name
    
    def _get_port(self, environment):
        return self._port if self._port is not None else environment.ports[self.port_name]


class ComponentSensor(Sensor):
    """Base class for sensors that operate on a component's state.

    The component is specified by ``component_name`` and resolved against the
    environment once at initialization (see :meth:`_resolve_refs`).
    """
    component_name: str
    def __init__(self, name, component_name):
        """
        Parameters
        ----------
        name : str
            Unique name of the sensor, used as key in ``environment.sensors``.
        component_name : str | Component
            The component to read from: its name (str, looked up in
            ``environment.components``) or a ``Component`` object.
        """
        # ``component_name`` may be a component name (str) or a Component object.
        super().__init__(name)
        self.component_spec = component_name
        self.component_name = component_name if isinstance(component_name, str) else component_name.name
        self._component = None if isinstance(component_name, str) else component_name

    def _resolve_refs(self, environment):
        resolver = getattr(environment, 'resolve_component', None)
        if resolver is not None:
            self._component = resolver(self.component_spec)
            self.component_name = self._component.name

    def _get_component(self, environment):
        if self._component is not None:
            return self._component
        if self.component_name not in environment.components:
            raise KeyError(f"Sensor '{self.name}': unknown component '{self.component_name}'. "
                            f"Available components: {sorted(environment.components)}")
        return environment.components[self.component_name]

class FlowTemperatureSensor(PortSensor):
    """Sensor that measures the temperature of the fluid flowing through a port.

    ``get_measurement()`` returns the port temperature ``port.T`` in `K`.
    """

    def measure(self, environment, state):
        """Read the temperature of the port flow.

        Returns
        -------
        float
            Flow temperature of the port in `K`.
        """
        self.current_measurement = self._get_port(environment).T
        return self.current_measurement


class PowerSensor(PortSensor):
    """Sensor that measures the power flow at a specific port.

    ``get_measurement()`` returns the port flow ``port.flows[flow_type]`` in
    `kW`.  Sign convention: the measured power is positive when the flow
    enters the component that owns the port, negative when it leaves it.
    At the very first time step (``state.time_id == 0``) no flow has been
    computed yet, so the measurement is defined as 0.0 `kW`.
    """
    flow_type: str
    def __init__(self, name, port_name, flow_type, scale_factor: float = 1.0):
        """
        Parameters
        ----------
        name : str
            Name of the sensor.
        port_name : Port | str | tuple | Component
            The port it measures power from: a Port object, a full port-name
            string, a (component, role) tuple, or a single-port component.
        flow_type : str
            The flow layer to measure (e.g. 'electricity', 'heat'); the value
            is read from ``port.flows[flow_type]`` in `kW`.
        scale_factor : float, optional
            Dimensionless scaling factor `-`, stored on the sensor for
            downstream use; it is not applied inside :meth:`measure`.
            Defaults to 1.0.
        """
        super().__init__(name, port_name)
        self.flow_type = flow_type
        self.scale_factor = scale_factor

    def measure(self, environment, state):
        """Read the power flow of layer ``flow_type`` from the port.

        Returns
        -------
        float
            Power flow in `kW`, positive when entering the component that owns
            the port; 0.0 `kW` at the first time step (``state.time_id == 0``).
        """
        if state.time_id == 0:
            self.current_measurement = 0.0  # The first power measurement is always 0
        else:
            self.current_measurement = self._get_port(environment).flows[self.flow_type]
        return self.current_measurement


class ElectricPowerSensor(PowerSensor):
    """Power sensor fixed to the ``'electricity'`` flow layer.

    ``get_measurement()`` returns the electrical power at the port in `kW`,
    positive when it enters the component that owns the port.
    """
    def __init__(self, name: str, port_name):
        """
        Parameters
        ----------
        name : str
            Name of the sensor.
        port_name : Port | str | tuple | Component
            The port whose 'electricity' flow is measured, in `kW`.
        """
        super().__init__(name, port_name, 'electricity')

class HeatPowerSensor(PowerSensor):
    """Power sensor fixed to the ``'heat'`` flow layer.

    ``get_measurement()`` returns the heat power at the port in `kW`,
    positive when it enters the component that owns the port.
    """
    def __init__(self, name: str, port_name):
        """
        Parameters
        ----------
        name : str
            Name of the sensor.
        port_name : Port | str | tuple | Component
            The port whose 'heat' flow is measured, in `kW`.
        """
        super().__init__(name, port_name, 'heat')
    
class SOCSensor(ComponentSensor):
    """Sensor that measures the state of charge (SOC) of a storage component.

    ``get_measurement()`` returns ``component.SOC``, dimensionless `-`,
    typically in the range [0, 1].
    """

    def measure(self, environment, state):
        """Read the component's state of charge.

        Returns
        -------
        float
            State of charge, dimensionless `-` (typically 0 to 1).
        """
        self.current_measurement = self._get_component(environment).SOC
        return self.current_measurement


class TankTemperatureSensor(ComponentSensor):
    """Sensor that measures the water temperature of a hot-water storage tank.

    For a :class:`MultiNodeHotWaterTank` the temperature of the layer closest
    to ``sensor_height`` is returned; for a plain :class:`HotWaterStorage` the
    (uniform) tank temperature ``component.temperature`` is returned.

    ``get_measurement()`` returns the temperature in `K`.
    """
    sensor_height: float
    sensor_height_id: int
    def __init__(self, name: str, component_name, sensor_height: float | None = None):
        """
        Parameters
        ----------
        name : str
            Name of the sensor.
        component_name : str | Component
            The hot-water storage component to measure (name or object); it
            must be a :class:`HotWaterStorage` or :class:`MultiNodeHotWaterTank`.
        sensor_height : float, optional
            Height of the sensor above the tank bottom, in `m`. Only used for
            :class:`MultiNodeHotWaterTank`, where the layer containing this
            height is read. Defaults to None, which selects the middle layer
            (``number_of_layers // 2 - 1``).
        """
        # ``component_name`` may be a component name (str) or a Component object.
        super().__init__(name, component_name)
        self.sensor_height = sensor_height
        self.sensor_height_id = None

    def measure(self, environment, state):
        """Read the tank temperature at the configured height.

        Returns
        -------
        float
            Water temperature in `K`.
        """
        component = self._get_component(environment)
        if isinstance(component, MultiNodeHotWaterTank):
            if not self.sensor_height_id:
                self.sensor_height_id = component.identify_layer_by_height(
                    height = self.sensor_height,
                    default = component.number_of_layers // 2 - 1,
                    output_type = 'layer_id')
            self.current_measurement = component.T_layer[self.sensor_height_id]
        elif isinstance(component, HotWaterStorage):
            self.current_measurement = component.temperature
        return self.current_measurement


class HotWaterDemandSensor(ComponentSensor):
    """
    Sensor that measures the net heat flow drawn by a hot water demand component.

    This sensor reads the mass flow and the temperature difference between the
    hot water supplied to the demand and the cold water return, and returns the
    net power in `kW`:

    Q_net `kW` = mdot `kg/s` * cp [kJ/(kg*K)] * (T_hot `K` - T_cold `K`)

    where ``mdot`` is the mass flow at the demand's fluid port
    (``port.flows['mass']`` in `kg/s`, positive when hot water enters the
    demand), ``T_hot = port.T`` is the supply temperature in `K` and
    ``T_cold = state.environmental_data.temperature_cold_water`` is the cold
    water temperature in `K`.  If either temperature is not set yet, the
    measurement is 0.0 `kW`.

    ``get_measurement()`` returns the net heat power in `kW`, positive when the
    demand consumes heat.

    Parameters
    ----------
    name : str
        Name of the sensor.
    component_name : str | Component
        The hot water demand component to measure (name or object).
    port_role : str, optional
        The role of the demand's fluid port. Defaults to 'fluid_port'.
    """
    component_name: str
    port_name: str

    def __init__(self, name: str, component_name, port_role: str = 'fluid_port'):
        super().__init__(name, component_name)
        self.port_role = port_role
        # Legacy fallback name (pattern: {component_name}_fluid_port)
        self.port_name = f'{self.component_name}_fluid_port'
        self._port = None

    def _resolve_refs(self, environment):
        super()._resolve_refs(environment)
        resolve_port = getattr(environment, 'resolve_port', None)
        if resolve_port is not None:
            try:
                self._port = self._component.port(self.port_role)
            except (KeyError, AttributeError):
                self._port = resolve_port(f'{self.component_name}_fluid_port')
            self.port_name = self._port.name

    def _get_port(self, environment):
        return self._port if self._port is not None else environment.ports[self.port_name]

    def measure(self, environment, state):
        """Compute the net heat power drawn by the demand component.

        Returns
        -------
        float
            Net heat power in `kW` (mdot `kg/s` * cp [kJ/(kg*K)] *
            (T_hot - T_cold) `K`); 0.0 `kW` if a temperature is not set yet.
        """
        from energy_system_control.constants import WATER

        port = self._get_port(environment)
        # Get the mass flow and heat flow from the port
        mass_flow_kg = port.flows['mass']  # in kg
        # heat_flow_kJ = port.flows['heat']  # in kJ

        # Get temperatures
        T_hot_water = port.T  # Hot water temperature in K
        T_cold_water = state.environmental_data.temperature_cold_water  # Cold water temperature in K
        
        # Handle case where temperature might not be set yet
        if T_hot_water is None or T_cold_water is None:
            self.current_measurement = 0.0
        else:
            # Calculate net heat flow: Q_net = mass_flow * cp * (T_hot - T_cold)
            # Q_net_kJ = mass_flow_kg * WATER.cp * (T_hot_water - T_cold_water)
            # Convert to power in kW
            Q_net_kW = mass_flow_kg * WATER.cp * (T_hot_water - T_cold_water)
            self.current_measurement = Q_net_kW
        
        return self.current_measurement
    

class SensorWithMemory(Sensor):
    """
    A sensor that wraps another sensor and maintains a rolling buffer of its measurements.

    This sensor reads values from a source sensor and stores them as
    ``(time, value)`` pairs -- with ``time`` in `s`, the unit of ``state.time`` --
    for a specified time window.  The stored measurements are linearly
    resampled (``np.interp``) to a fixed number of values when accessed.

    Parameters
    ----------
    name : str
        Name of this sensor.
    source_sensor_name : str | Sensor
        Name (or object) of the sensor to read data from; it must exist in
        ``environment.sensors``.
    lookback_time : float
        How far back in time to store measurements, in the same time unit as
        ``state.time``, i.e. seconds of elapsed simulation time `s` (e.g.
        ``lookback_time=43200`` stores 12 hours of data). Must be positive.
        Note: an inline comment in the source labels this parameter "in
        hours", but ``state.time`` is elapsed simulation time in `s`, so the
        cutoff comparison is effectively performed in `s`.
    n_samples : int
        Number of values `-` to return in the ``current_measurement``
        attribute; the stored measurements are resampled to this size.
        Must be positive.

    Attributes
    ----------
    current_measurement : np.ndarray
        Numpy array of ``n_samples`` values in the source sensor's unit,
        resampled from the stored measurements in the lookback window, ordered
        chronologically.
    """
    
    source_sensor_name: str
    lookback_time: float
    n_samples: int
    
    def __init__(self, name: str, source_sensor_name, lookback_time: float, n_samples: int):
        # ``source_sensor_name`` may be a sensor name (str) or a Sensor object.
        super().__init__(name)
        self.source_sensor_spec = source_sensor_name
        self.source_sensor_name = source_sensor_name if isinstance(source_sensor_name, str) else source_sensor_name.name
        self._source_sensor = None if isinstance(source_sensor_name, str) else source_sensor_name
        self.lookback_time = lookback_time  # in hours
        self.n_samples = n_samples
        
        if lookback_time <= 0:
            raise ValueError("'lookback_time' must be positive")
        if n_samples <= 0:
            raise ValueError("'n_samples' must be positive")
        
        # Store measurements as (timestamp, value) tuples
        self.memory = deque()
        self.current_measurement = np.array([])

    def _resolve_refs(self, environment):
        resolver = getattr(environment, 'resolve_sensor', None)
        if resolver is not None:
            self._source_sensor = resolver(self.source_sensor_spec)
            self.source_sensor_name = self._source_sensor.name

    def get_measurement_size(self):
        """Return the number of values in one measurement.

        Returns
        -------
        int
            ``self.n_samples`` `-`.
        """
        return self.n_samples

    def measure(self, environment, state):
        """
        Read the latest measurement from the source sensor, add it to memory,
        remove old measurements, and resample to return n_samples values.

        Returns
        -------
        np.ndarray
            Array of ``n_samples`` values in the source sensor's unit,
            linearly interpolated over the stored lookback window.
        """
        # Get the current time from state (convert to hours if needed)
        current_time = state.time
        
        # Get the measurement from the source sensor
        if self._source_sensor is not None:
            source_sensor = self._source_sensor
        else:
            source_sensor = environment.sensors.get(self.source_sensor_name)
        if source_sensor is None:
            raise ValueError(f"Sensor '{self.name}': source sensor '{self.source_sensor_name}' not found "
                             f"in environment. Available sensors: {sorted(environment.sensors)}")
        
        source_value = source_sensor.get_measurement()
        
        # Add the new measurement to memory
        self.memory.append((current_time, source_value))
        
        # Remove measurements older than lookback_time
        cutoff_time = current_time - self.lookback_time
        while self.memory and self.memory[0][0] < cutoff_time:
            self.memory.popleft()
        
        # Resample the memory to n_samples values
        self.current_measurement = self._resample_measurements()
        
        return self.current_measurement
    
    def _resample_measurements(self) -> np.ndarray:
        """
        Resample stored measurements to n_samples evenly distributed values.
        
        Returns
        -------
        np.ndarray
            Array of n_samples values interpolated from the stored measurements.
        """
        if len(self.memory) == 0:
            return np.array([])
        
        if len(self.memory) == 1:
            # If only one sample, return array of that value repeated n_samples times
            return np.full(self.n_samples, self.memory[0][1])
        
        # Extract times and values from memory
        times = np.array([t for t, v in self.memory])
        values = np.array([v for t, v in self.memory])
        
        # Create n_samples evenly spaced time points across the stored range
        target_times = np.linspace(times[0], times[-1], self.n_samples)
        
        # Interpolate values at the target times
        resampled_values = np.interp(target_times, times, values)
        
        return resampled_values
    
    def reset(self):
        """Reset the sensor and clear the memory buffer."""
        super().reset()
        self.memory.clear()
        self.current_measurement = np.array([])


class DemandRatioSensor(Sensor):
    """Generic sensor that computes the **demand ratio**: the cumulative energy
    consumed so far in the current calendar day, divided by a reference daily
    consumption value.

    The sensor wraps another *source sensor* (e.g. a ``PowerSensor``) that
    reports instantaneous power in `kW`.  On each ``measure()`` call the source
    power is integrated over the time step (power `kW` * ``state.time_step``
    `s` / 3600) to obtain energy in `kWh`, which is accumulated per calendar
    day (the day index is derived from ``state.simulation_start_datetime``, or
    from ``state.time`` // 86400 if no start datetime is set).

    This is useful as an RL state variable because it tells the agent how much
    of the day's expected demand has already been used (a value between 0 and
    ~1 means most of the day's demand is still ahead).

    Parameters
    ----------
    name : str
        Name of the sensor.
    source_sensor_name : str | Sensor
        Name (or object) of the sensor whose power measurement is integrated.
        Must exist in ``environment.sensors``.
    reference_mode : {'custom', 'previous_day', 'past_average'}
        How the reference (denominator) daily consumption is determined:

        - ``'custom'``: use ``reference_value_kWh`` provided by the user.
        - ``'previous_day'``: use the total consumption of the previous
          calendar day (tracked internally).
        - ``'past_average'``: use the running average of all completed days.

        Defaults to 'custom'.
    reference_value_kWh : float, optional
        Fixed reference daily consumption in `kWh`. Required (and must be
        positive) when ``reference_mode='custom'``. Defaults to None.

    Attributes
    ----------
    current_measurement : float
        The demand ratio, dimensionless `-` (typically 0-1+): cumulative
        energy of the current calendar day `kWh` divided by the reference
        daily consumption `kWh`.
    """

    reference_mode: Literal['custom', 'previous_day', 'past_average']
    source_sensor_name: str

    def __init__(self, name: str, source_sensor_name,
                 reference_mode: str = 'custom',
                 reference_value_kWh: float | None = None):
        # ``source_sensor_name`` may be a sensor name (str) or a Sensor object.
        super().__init__(name)
        self.source_sensor_spec = source_sensor_name
        self.source_sensor_name = source_sensor_name if isinstance(source_sensor_name, str) else source_sensor_name.name
        self._source_sensor = None if isinstance(source_sensor_name, str) else source_sensor_name

        valid_modes = {'custom', 'previous_day', 'past_average'}
        if reference_mode not in valid_modes:
            raise ValueError(f"reference_mode must be one of {valid_modes}, got '{reference_mode}'")
        self.reference_mode = reference_mode

        if reference_mode == 'custom':
            if reference_value_kWh is None or reference_value_kWh <= 0:
                raise ValueError("reference_value_kWh must be a positive number when reference_mode='custom'")
            self._reference_kWh = float(reference_value_kWh)
        else:
            self._reference_kWh = None  # determined dynamically

        # State tracking for dynamic modes
        self._cumulative_today_kWh = 0.0
        self._daily_totals_kWh: list[float] = []
        self._current_day: int | None = None

    def _resolve_refs(self, environment):
        resolver = getattr(environment, 'resolve_sensor', None)
        if resolver is not None:
            self._source_sensor = resolver(self.source_sensor_spec)
            self.source_sensor_name = self._source_sensor.name
        self._validate_source_sensor(self._source_sensor)

    def _validate_source_sensor(self, sensor):
        """Hook for subclasses to validate the resolved source sensor type.
        Default: no validation (any sensor accepted)."""
        pass

    def _get_source_sensor(self, environment):
        if self._source_sensor is not None:
            return self._source_sensor
        sensor = environment.sensors.get(self.source_sensor_name)
        if sensor is None:
            raise ValueError(f"Sensor '{self.name}': source sensor '{self.source_sensor_name}' not found "
                             f"in environment. Available sensors: {sorted(environment.sensors)}")
        return sensor

    def _get_current_day(self, state) -> int:
        """Return the calendar-day index (days since simulation start)."""
        if state.simulation_start_datetime is not None:
            current_dt = state.simulation_start_datetime + pd.Timedelta(seconds=state.time)
            start_dt = state.simulation_start_datetime
            return (current_dt.normalize() - start_dt.normalize()).days
        # Fallback: use time in seconds / 86400
        return int(state.time // 86400)

    def _get_reference_kWh(self) -> float:
        """Return the reference daily consumption for the current measurement."""
        if self.reference_mode == 'custom':
            return self._reference_kWh
        elif self.reference_mode == 'previous_day':
            if self._daily_totals_kWh:
                return self._daily_totals_kWh[-1]
            return 1.0
        elif self.reference_mode == 'past_average':
            if self._daily_totals_kWh:
                return float(np.mean(self._daily_totals_kWh))
            return 1.0
        raise RuntimeError("unreachable")

    def measure(self, environment, state):
        """Integrate the source power over the time step and update the ratio.

        Returns
        -------
        float
            Demand ratio, dimensionless `-`: cumulative energy consumed in the
            current calendar day `kWh` divided by the reference daily
            consumption `kWh`.
        """
        source_sensor = self._get_source_sensor(environment)
        power_kW = source_sensor.get_measurement()
        if power_kW is None:
            raise ValueError(f"Source sensor {self.source_sensor_name} did not return a valid measurement")

        # Integrate energy for the current step (power_kW * dt_s / 3600 = kWh)
        energy_this_step_kWh = power_kW * state.time_step / 3600.0

        # Detect day change
        current_day = self._get_current_day(state)
        if self._current_day is None:
            self._current_day = current_day
        elif current_day > self._current_day:
            self._daily_totals_kWh.append(self._cumulative_today_kWh)
            self._cumulative_today_kWh = 0.0
            self._current_day = current_day

        self._cumulative_today_kWh += energy_this_step_kWh

        # Compute the ratio
        reference = self._get_reference_kWh()
        if reference and reference > 0:
            self.current_measurement = self._cumulative_today_kWh / reference
        else:
            self.current_measurement = 0.0

        return self.current_measurement

    def reset(self):
        """Reset the sensor and clear the per-day accumulation state."""
        super().reset()
        self._cumulative_today_kWh = 0.0
        self._daily_totals_kWh = []
        self._current_day = None


class HotWaterDemandRatioSensor(DemandRatioSensor):
    """Demand-ratio sensor specialised for **hot-water** demand.

    Extends :class:`DemandRatioSensor` with an additional ``'iea'`` reference
    mode that reads the IEA DHW profiles CSV bundled with the package, and
    validates that the source sensor is a heat-demand sensor
    (``HotWaterDemandSensor`` or ``HeatPowerSensor``).

    Parameters
    ----------
    name : str
        Name of the sensor.
    source_sensor_name : str | Sensor
        Name (or object) of a heat-demand sensor whose power in `kW` is
        integrated; must be a ``HotWaterDemandSensor`` or ``HeatPowerSensor``.
    reference_mode : {'custom', 'iea', 'previous_day', 'past_average'}
        How the reference daily consumption is determined.  In addition to the
        three modes of the generic sensor, ``'iea'`` reads
        ``DHW_profiles_IEA.csv`` and sums the column for ``iea_profile``
        (each row is a 15-minute slot in `kWh`, so the column sum is the daily
        total in `kWh`).  Defaults to 'custom'.
    reference_value_kWh : float, optional
        Fixed reference daily consumption in `kWh` (required, and must be
        positive, for ``'custom'``). Defaults to None.
    iea_profile : str, optional
        IEA profile label, one of ``'S'``, ``'M'``, ``'L'``.  Required for
        ``'iea'`` mode. Defaults to None.

    Attributes
    ----------
    current_measurement : float
        The demand ratio, dimensionless `-` (typically 0-1+): cumulative
        energy of the current calendar day `kWh` divided by the reference
        daily consumption `kWh`.
    """

    reference_mode: Literal['custom', 'iea', 'previous_day', 'past_average']

    def __init__(self, name: str, source_sensor_name,
                 reference_mode: str = 'custom',
                 reference_value_kWh: float | None = None,
                 iea_profile: str | None = None):
        valid_modes = {'custom', 'iea', 'previous_day', 'past_average'}
        valid_iea_profiles = {'S', 'M', 'L'}
        if reference_mode not in valid_modes:
            raise ValueError(f"reference_mode must be one of {valid_modes}, got '{reference_mode}'")

        if reference_mode == 'iea':
            if iea_profile is None:
                raise ValueError("iea_profile must be provided when reference_mode='iea'")
            if iea_profile not in valid_iea_profiles:
                raise ValueError(f"iea_profile must be one of {valid_iea_profiles}, got '{iea_profile}'")
            # Resolve IEA reference eagerly so errors surface at construction time
            iea_total = self._load_iea_daily_total(iea_profile)
            # Defer to parent with 'custom' + the resolved value, then override mode
            super().__init__(name, source_sensor_name,
                             reference_mode='custom',
                             reference_value_kWh=iea_total)
            self.reference_mode = 'iea'
            self.iea_profile = iea_profile
        else:
            super().__init__(name, source_sensor_name,
                             reference_mode=reference_mode,
                             reference_value_kWh=reference_value_kWh)
            self.iea_profile = None

    @staticmethod
    def _load_iea_daily_total(profile: str) -> float:
        """Read the IEA DHW profiles CSV and return the total daily energy
        (kWh) for the requested profile column."""
        path = files("energy_system_control.data") / "DHW_profiles_IEA.csv"
        df = pd.read_csv(path, sep=';', index_col=0)
        if profile not in df.columns:
            raise ValueError(
                f"IEA profile '{profile}' not found in DHW_profiles_IEA.csv. "
                f"Available profiles: {list(df.columns)}"
            )
        # Each row is a 15-min slot in kWh; the daily total is the column sum.
        return float(df[profile].sum())

    def _validate_source_sensor(self, sensor):
        """Ensure the source sensor measures heat demand."""
        if sensor is None:
            return  # will be caught later if still unresolved
        if not isinstance(sensor, (HotWaterDemandSensor, HeatPowerSensor)):
            raise TypeError(
                f"HotWaterDemandRatioSensor '{self.name}': source sensor "
                f"'{sensor.name}' must be a HotWaterDemandSensor or "
                f"HeatPowerSensor, got {type(sensor).__name__}"
            )

    def _get_reference_kWh(self) -> float:
        """Return the reference daily consumption (kWh) for the current step."""
        if self.reference_mode in ('custom', 'iea'):
            return self._reference_kWh
        return super()._get_reference_kWh()

