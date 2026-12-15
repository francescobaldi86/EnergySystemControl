"""Base classes and utilities for energy-system components.

This module provides the foundation of the component hierarchy:

- Component: base class with named ports and the initialize()/step() lifecycle.
- ExplicitComponent / ControlledComponent / ImplicitComponent: categories defining the simulation order.
- Bus: connection node enforcing per-layer flow balance.
- Grid: external utility connection acting as an infinite source/sink.
- StorageUnit: generic energy storage with a state of charge.
- CompositeComponent: component that contains other components.
- TimeSeriesData: raw time-series container resampled onto the simulation time grid.
"""

from typing import Dict, List, Callable, Any, Literal
from dataclasses import dataclass
import pandas as pd
import numpy as np
from datetime import datetime
from energy_system_control.core.port import Port
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext
from energy_system_control.helpers import resample_with_interpolation, TimeAlignment, close_matches

class Component:
    """Base class for components. Subclasses implement step(...).

    A component is a named object that exchanges flows with other
    components through its ports. Ports are declared via ``ports_info``
    and created at construction time, so ``component.port(role)`` works
    immediately.

    Port naming convention: the full port name is the port role prefixed
    with the component name, ``'<component name>_<role>'`` (e.g.
    ``'boiler_heat_output_port'``). ``port()`` and ``port_roles`` use this
    convention to resolve roles and full names.

    Sign convention: a flow is positive when it ENTERS the component and
    negative when it LEAVES the component.

    Simulation lifecycle: ``initialize(ctx)`` is called once by the
    simulator before the main loop; ``step(...)`` is called once per time
    step (subclasses typically override it as ``step(state, action)``).

    Every subclass is automatically registered in the class-level
    ``registry`` dictionary under its class name.

    Attributes
    ----------
    name : str
        Name of the component `-`; prefix of all its full port names.
    time_step : float
        Simulation time step `s`.
    registry : dict
        Class-level mapping of subclass name to subclass.
    ports_info : Dict[str, str]
        Mapping of full port name to port type.
    ports : Dict[str, Port]
        Mapping of full port name to the created Port object.
    """
    name: str
    time_step: float
    # environment: esc.Environment
    registry = {}
    ports_info: Dict[str, str]
    ports: Dict[str, Port]

    def __init__(self, name: str, ports_info: Dict[str, str]):
        """Create the component and its ports.

        Parameters
        ----------
        name : str
            Name of the component `-`. Used as the prefix of every full
            port name ('<name>_<role>') and as the component key in the
            environment.
        ports_info : Dict[str, str]
            Mapping of full port name to port type. Recognized port types
            (see Port.create_port_of_type): 'heat', 'fluid', 'electricity',
            'fuel', 'biogas'. By convention full port names are prefixed
            with the component name, e.g. {f'{name}_heat_port': 'heat'}.
        """
        self.name = name
        self.ports_info = ports_info
        self.ports = {}
        self.create_ports()  # ports exist from construction, so component.port(role) works immediately

    def __init_subclass__(cls, **kwargs):
        """Register each subclass in the class-level Component.registry under its class name."""
        super().__init_subclass__(**kwargs)
        Component.registry[cls.__name__] = cls

    def attach(self, *, get_environmental_data: Callable[[str, Any], None]):
        """Store the callback used to fetch environmental data by variable name.

        Parameters
        ----------
        get_environmental_data : Callable[[str, Any], None]
            Callback receiving a variable name and returning its value.
        """
        self._environmental_data = get_environmental_data

    def create_ports(self):
        """Instantiate one Port object per entry of ports_info.

        Idempotent: if ports already exist they are returned unchanged, so
        existing connections are never dropped.

        Returns
        -------
        Dict[str, Port]
            Mapping of full port name to Port object.
        """
        if self.ports:
            return self.ports  # idempotent: never recreate port objects (would drop connections)
        ports = {}
        for port_name, port_type in self.ports_info.items():
            self.ports[port_name] = Port.create_port_of_type(port_name, port_type)
            ports[port_name] = self.ports[port_name]
        return ports

    @property
    def port_roles(self) -> List[str]:
        """Port roles: port names with the leading '<component name>_' prefix removed.

        For example, the port 'boiler_heat_output_port' of the component
        'boiler' has role 'heat_output_port'.
        """
        prefix = f'{self.name}_'
        return [name[len(prefix):] if name.startswith(prefix) else name
                for name in self.ports]

    def port(self, role) -> Port:
        """Return a port handle by role, full port name, or Port object.

        ``component.port('heat_output_port')`` resolves to the port named
        ``'<component name>_heat_output_port'``; a full port name is matched
        exactly.

        Returns
        -------
        Port
            The matching port object.

        Raises
        ------
        KeyError
            If no port of this component matches; the message lists the
            available ports and roles and suggests close matches.
        """
        # First, try to see if the input was already a Port object
        if isinstance(role, Port):
            if role in self.ports.values():
                return role
            raise KeyError(f"Port '{role.name}' does not belong to component '{self.name}'. "
                           f"Its ports are: {list(self.ports.keys())}")
        # Then, it checks if the input is a port "full name", including the component name
        if role in self.ports:
            return self.ports[role]
        # Finally, it tries by assuming the input was the port's role
        full_name = f'{self.name}_{role}'
        if full_name in self.ports:
            return self.ports[full_name]
        suggestions = close_matches(str(role), self.ports.keys())
        msg = (f"Component '{self.name}' has no port '{role}'. "
               f"Available ports: {list(self.ports.keys())} (roles: {self.port_roles})")
        if suggestions:
            msg += f". Did you mean: {suggestions}?"
        raise KeyError(msg)

    def set_inherited_port_values(self, state: SimulationState):
        """Hook to set port attributes that are inherited by connected ports.

        Called once per time step before the components are simulated (e.g.
        by grids to propagate temperature, LHV or density). The base
        implementation does nothing.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time in `s`, environmental data).

        Returns
        -------
        dict
            Updates as {port_name: {attribute_name: value}} to propagate to
            the connected port; empty dict in the base implementation.
        """
        return {}
       
    def step(self):
        """Advance the component by one time step.

        No-op in the base class. Subclasses override it, typically as
        ``step(state, action)``; the simulator calls
        ``component.step(state, action)`` once per time step.
        """
        pass
    
    def initialize(self, ctx: InitContext):
        """Initialize the component once, before the simulation main loop.

        If the component defines a callable ``resample_data`` method, it is
        called to resample its time-series data onto the simulation time
        grid.

        Parameters
        ----------
        ctx : InitContext
            Initialization context providing the environment, the
            SimulationState (whose ``time_step`` is in `s` and is converted
            to `h` dividing by 3600), and optional rng, logger and config.
        """
        if callable(getattr(self, 'resample_data', None)):
            state = ctx.state
            self.resample_data(
                time_step_h = state.time_step / 3600.0, 
                simulation_end_h = (state.time_vector_for_prediction[-1] - state.time_vector_for_prediction[0]) / 3600.0,
                simulation_start_datetime = state.simulation_start_datetime)

class ExplicitComponent(Component):
    """Component that does not depend on anything else to be simulated.

    Explicit components are stepped first, at every time step, before
    controlled, algebraic (implicit), storage and grid components.
    """
    # Definition of a component that does not depend on anything else to be simulated
    def does_something(self):
        """Stub hook for explicit behaviour; no-op in the base class."""
        pass

class ControlledComponent(Component):
    """Component that can be simulated fully after its related controller has been simulated.

    Controlled components are stepped after all controllers have computed
    their actions; ``step(state, action)`` receives the action addressed to
    this component (None if no controller targets it).
    """
    # Definition of a component that can be simulated fully after its related controller has been simulated
    def does_something(self):
        """Stub hook for controlled behaviour; no-op in the base class."""
        pass

class ImplicitComponent(Component):
    """Component that depends on other components to be simulated.

    Implicit (algebraic) components are solved after the explicit and
    controlled components: the simulator iterates ``balance(state)`` until
    every port flow of the network is determined.
    """
    # Definition of a component that depends on other components to be simulated
    def balance(self, state: SimulationState):
        """Solve the component's balance equations for the missing port flows.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        tuple
            (is_solved, updated_ports) as documented in Bus.balance; no-op
            (None) in the base class.
        """
        pass

class Bus(Component):
    """Connection node enforcing flow balance on each of its layers.

    A bus has no physical model of its own: for every layer, the flow of
    the one port whose value is still missing is set to minus the sum of
    the known flows of the other ports, so that the sum of the flows into
    the bus equals the sum of the flows out of the bus. Sign convention:
    flows are positive entering a component, negative leaving it.
    """
    def balance(self, state: SimulationState):
        """
        In the case of a bus, we assume that the sum of the flows into the bus is equal to the sum of the flows out of the bus.
        The balance function checks how many ports still haven't been assigned a value and calculates the missing one(s).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (unused by the balance itself).
        
        Returns
        -------
        tuple : (is_solved, updated_ports)
            - is_solved (bool): True if balance is complete, False if more than one port is missing
            - updated_ports (list): Names of ports whose flow was updated by this method

        Raises
        ------
        ValueError
            If the bus is already fully simulated (no port flow missing).
        """
        # Identify all unique layers across all ports
        all_layers = set()
        for port in self.ports.values():
            all_layers.update(port.layers)

        # For each layer, find ports with missing values
        ports_with_missing_per_layer = {}
        for layer in all_layers:
            ports_with_missing_per_layer[layer] = []
            for port_name, port in self.ports.items():
                if layer in port.layers and port.flows[layer] is None:
                    ports_with_missing_per_layer[layer].append(port_name)
        
        # Check if there are any layers with 2 or more missing ports
        for layer, missing_ports in ports_with_missing_per_layer.items():
            if len(missing_ports) >= 2:
                return False, []
        
        # At this point, each layer has at most 1 missing port
        # Check if all layers have exactly 1 missing port pointing to the same port(s)
        ports_to_update = set()
        for layer, missing_ports in ports_with_missing_per_layer.items():
            ports_to_update.update(missing_ports)
        
        # If no ports are missing, raise an error (already fully simulated)
        if len(ports_to_update) == 0:
            raise ValueError(f"Component '{self.name}' (Bus) is already fully simulated and should not be simulated again")
        
        # Calculate the missing flow value(s) for each port
        updated_port_names = []
        for port_name in ports_to_update:
            port = self.ports[port_name]
            for layer in port.layers:
                if port.flows[layer] is None:
                    # Calculate the sum of all other flows for this layer
                    sum_of_known_flows = 0.0
                    for other_port_name, other_port in self.ports.items():
                        if other_port_name != port_name and layer in other_port.layers:
                            if other_port.flows[layer] is not None:
                                sum_of_known_flows += other_port.flows[layer]
                    
                    # The missing flow is the negative of the sum
                    port.flows[layer] = -sum_of_known_flows
            
            updated_port_names.append(port_name)
        
        return True, updated_port_names


class Grid(Component):
    """External utility/grid connection acting as an infinite source/sink.

    A grid exposes a single port named '<name>_<utility_type>_port' of the
    given utility type; its balancing role is to absorb whatever residual
    flow the rest of the network leaves unsolved on that port. Subclasses
    (e.g. ElectricityGrid, GasGrid, ColdWaterGrid) may set inherited port
    attributes (temperature, LHV, density) via set_inherited_port_values.

    Attributes
    ----------
    utility_type : str
        Port type of the utility connection `-`.
    port_name : str
        Full name of the single grid port.
    """
    # Balancing utilities are only used because their task is to ensure the balance of the nodes they are connected to. 
    def __init__(self, name: str, utility_type):
        """Create the grid and its single utility port.

        Parameters
        ----------
        name : str
            Name of the grid `-`; the port is named
            '<name>_<utility_type>_port'.
        utility_type : str
            Port type of the utility connection, one of the types accepted
            by Port.create_port_of_type ('heat', 'fluid', 'electricity',
            'fuel', 'biogas') `-`. It is also used as the layer name of the
            port flows.
        """
        self.utility_type = utility_type
        self.port_name = f'{name}_{self.utility_type}_port'
        super().__init__(name, {self.port_name: self.utility_type})

    def step(self, state: SimulationState, action):
        """Advance the grid by one time step.

        No-op: in theory nothing is needed here, the grid simply absorbs
        the residual flow of the network on its port.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time fields in `s`).
        action
            Control action addressed to the grid (unused).
        """
        pass  # In theory, nothing is needed here!


class StorageUnit(Component):
    """Generic storage unit.

    Stores energy and tracks a state of charge SOC `-` (typically bounded
    in [0, 1]) against a maximum capacity. Internally the capacity is kept
    in `kJ` (subclasses convert from the user-facing `kWh` multiplying by
    3600). Subclasses must implement step(), calculate_losses() and
    check_storage_state().

    Attributes
    ----------
    max_capacity : float
        Maximum storable energy `kJ`.
    SOC : float
        State of charge `-`, fraction of max_capacity.
    """
    max_capacity: float
    SOC: float

    def __init__(self, name: str, ports_info: dict):
        """Create the storage unit and its ports.

        Parameters
        ----------
        name : str
            Name of the component `-`; prefix of all its full port names.
        ports_info : dict
            Mapping of full port name to port type, as in Component.
        """
        super().__init__(name, ports_info)

    def step(self, state: SimulationState, action):
        """Advance the storage by one time step; must be implemented by subclasses.

        Storage doesn't actively add Q (unless charged/discharged), but
        subclasses implement the SOC update from the port flow `kW` over
        the time step `s`, plus any losses.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time fields in `s`).
        action
            Control action addressed to the storage (used by subclasses).

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        # Storage doesn't actively add Q (unless charged/discharged), but could implement losses
        raise(NotImplementedError)
    
    def calculate_losses(self):
        """Compute the storage losses for the current time step; must be implemented by subclasses.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        raise(NotImplementedError)
    
    def check_storage_state(self):
        """Check that the state of charge is within its allowed bounds; must be implemented for each sub type.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        # This function must be implemented for each sub type
        raise(NotImplementedError)
    
    def initialize(self, state: SimulationState):
        """Reset the state of charge to its initial value.

        Note: this signature takes ``state`` directly, unlike
        Component.initialize(ctx: InitContext).

        Parameters
        ----------
        state : SimulationState
            Object passed by the caller; only used here to reset
            ``self.SOC = self.SOC_0`` (initial SOC `-`, defined by subclasses).
        """
        self.SOC = self.SOC_0


class CompositeComponent(Component):
    """A composite component is a component that contains other components.

    Composites usually expose no ports of their own: port() falls back to
    searching the ports of the internal components returned by
    get_internal_components().
    """
    def get_internal_components(self):
        """Return the internal components as {name: Component}; empty by default."""
        return {}

    def get_internal_connections(self):
        """Return the list of internal connections; empty by default."""
        return[]

    def port(self, role) -> Port:
        """Resolve a port role on a composite: composites usually have no ports of
        their own, so the role (or '<composite name>_<role>') is searched among
        the ports of the internal components.

        Raises
        ------
        KeyError
            If the role matches neither the composite's own ports nor any
            internal component's port.
        """
        try:
            return super().port(role)
        except KeyError:
            pass
        wanted = {role, f'{self.name}_{role}'}
        for internal in self.get_internal_components().values():
            for port_name, port in internal.ports.items():
                if port_name in wanted:
                    return port
        internal_ports = [p for c in self.get_internal_components().values() for p in c.ports]
        raise KeyError(f"Composite component '{self.name}' has no port '{role}' (neither its own nor "
                       f"internal). Internal ports: {internal_ports}")


@dataclass()
class TimeSeriesData:
    """Container for a raw time series and its metadata.

    resample() converts the raw series onto the simulation time grid and
    stores the result in ``data``, applying the unit conversion associated
    with ``var_type`` (power converted to `kW`, energy to average power
    `kW` over the time step).

    Parameters
    ----------
    raw : pd.Series
        Raw time series with a DatetimeIndex (if None, resample() raises
        ValueError).
    var_type : {'energy', 'power', 'volume', 'mass', 'temperature'}
        Kind of variable `-`: 'energy' is the energy exchanged within each
        time interval, 'power' an instantaneous power, 'volume'/'mass' an
        amount, 'temperature' an intensive state.
    var_unit : {'Wh', 'kWh', 'MWh', 'W', 'kW', 'MW', 'l', 'm3', 'kg', 'C', 'K'}
        Unit of the raw values `-`: energy in Wh/kWh/MWh, power in W/kW/MW,
        volume in l or m3, mass in kg, temperature in °C ('C') or K.
    time_alignment : TimeAlignment
        How the raw timestamps are interpreted: 'datetime', 'yearly' or
        'daily' `-`.
    data : np.ndarray | None, optional
        Resampled values on the simulation time grid; None until resample()
        is called. Defaults to None.

    Attributes
    ----------
    energy_to_power_converter : dict
        Class-level conversion factors from energy units to kWh
        ({'Wh': 1e-3, 'kWh': 1.0, 'J': 1/3_600_000, 'kJ': 1/3600}).
    """
    raw: pd.Series
    var_type: Literal['energy', 'power', 'volume', 'mass', 'temperature']
    var_unit: Literal['Wh', 'kWh', 'MWh', 'W', 'kW', 'MW', 'l', 'm3', 'kg', 'C', 'K']
    time_alignment: TimeAlignment
    data: np.ndarray | None = None
    energy_to_power_converter = {'Wh': 1e-3, 'kWh': 1.0, 'J': 1.0/3_600_000, 'kJ': 1.0/3600}

    def resample(self, 
                 time_step_h: float, 
                 simulation_end_h: float, 
                 simulation_start_datetime: datetime | None = None):
        """Resample the raw series onto the simulation time grid; stores the result in self.data.

        Conversions applied by var_type:
        - 'power': resampled as an intensive variable and converted to `kW`
          (units not starting with 'k', i.e. W and MW, are scaled by 1e-3).
        - 'energy': resampled as an extensive variable and converted to the
          average power over each time step `kW` via
          data * (1 / time_step_h) * energy_to_power_converter[var_unit].
        - 'temperature': resampled with interpolation as an intensive variable.
        - 'volume', 'mass': resampled as extensive variables, kept in their
          raw unit (l/m3 or kg).

        Parameters
        ----------
        time_step_h : float
            Simulation time step `h`; converted to seconds (multiplied by
            3600) to build the target resampling frequency.
        simulation_end_h : float
            Simulation duration `h`; if longer than the raw data, the series
            is repeated as necessary.
        simulation_start_datetime : datetime, optional
            Start timestamp of the simulation, used when time_alignment is
            not 'datetime'. Defaults to None.

        Raises
        ------
        ValueError
            If raw is None or var_type is not handled by the conversion
            chain.
        """
        # Resamples the raw data to the format required 
        if self.raw is not None:
            target_freq = f"{int(time_step_h*3600)}s"
            if self.var_type == 'temperature':
                self.data = resample_with_interpolation(df = self.raw, 
                                                        target_freq = target_freq,
                                                        simulation_end_s = simulation_end_h*3600.0,
                                                        simulation_start_datetime = simulation_start_datetime,
                                                        time_alignment = self.time_alignment,
                                                        var_type="intensive")
            if self.var_type == 'power':
                self.data = resample_with_interpolation(df = self.raw, 
                                                        target_freq = target_freq,
                                                        simulation_end_s = simulation_end_h*3600.0,
                                                        simulation_start_datetime = simulation_start_datetime,
                                                        time_alignment = self.time_alignment,
                                                        var_type="intensive")
                if self.var_unit[0] != 'k':
                    self.data = self.data * 1.0e-3
            elif self.var_type == 'energy':
                self.data = resample_with_interpolation(df = self.raw, 
                                                        target_freq = target_freq,
                                                        simulation_end_s = simulation_end_h*3600.0,
                                                        simulation_start_datetime = simulation_start_datetime,
                                                        time_alignment = self.time_alignment,
                                                        var_type="extensive")
                self.data = self.data * (1.0 / time_step_h) * self.energy_to_power_converter[self.var_unit]
            elif self.var_type in {'volume', 'mass'}:
                self.data = resample_with_interpolation(df = self.raw, 
                                                        target_freq = target_freq,
                                                        simulation_end_s = simulation_end_h*3600.0,
                                                        simulation_start_datetime = simulation_start_datetime,
                                                        time_alignment = self.time_alignment,
                                                        var_type="extensive")
            else:
                raise(ValueError, f'Unknown variable type {self.var_type}')
        else:
            raise(ValueError, 'No raw data available to resample for TimeSeriesDemand object')
