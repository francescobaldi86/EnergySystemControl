"""Base classes for controlled components.

This module provides:

- GenericControlledComponent: generic source/sink with a single port and power limits, driven by an energy action.
- HeatSource: generic heat source with a heat output port and an input energy-carrier port.
"""

from energy_system_control.components.base import ControlledComponent
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.port import FuelPort, BiogasPort
from abc import abstractmethod

class GenericControlledComponent(ControlledComponent):
    """Generic controlled source/sink with a single port and power limits.

    The component exposes one port named '<name>_<port_type>_port'. The
    control action is the energy [kJ] to be exchanged during the time step;
    it is converted to a power [kW] dividing by the time step [s] and
    clipped to [power_min, power_max]. The port flow is set with inverted
    sign, because a flow is positive when it ENTERS the component while the
    requested power is positive when it LEAVES the component.

    Attributes
    ----------
    port_name : str
        Full name of the single port.
    port_type : str
        Port type, also used as the flow layer name [-].
    power_min : float
        Minimum (most negative) allowed power [kW].
    power_max : float
        Maximum allowed power [kW].
    """
    def __init__(self, name: str, port_type: str, max_power: float, type: str):
        """Create the component, its port and its power limits.

        Parameters
        ----------
        name : str
            Name of the component [-]; the port is named
            '<name>_<port_type>_port'.
        port_type : str
            Type of the single port, one of the types accepted by
            Port.create_port_of_type ('heat', 'fluid', 'electricity',
            'fuel', 'biogas') [-]; also used as the flow layer name.
        max_power : float
            Maximum absolute power [kW] the component can exchange.
        type : str
            Operating mode [-]: 'source' sets the power range to
            [0, max_power], 'sink' to [-max_power, 0], 'bidirectional' to
            [-max_power, max_power].
        """
        self.port_name = f'{name}_{port_type}_port'
        self.port_type = port_type
        super().__init__(name, {self.port_name: port_type})
        match type:
            case 'source':
                self.power_min, self.power_max = 0.0, max_power
            case 'sink':
                self.power_min, self.power_max = -max_power, 0.0
            case 'bidirectional': 
                self.power_min, self.power_max = -max_power, max_power

    def step(self, state: SimulationState, action):
        """Execute one time step with the requested energy action.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time fields in [s]).
        action : float
            Requested energy [kJ] for this time step. It is converted to a
            power [kW] as action / self.time_step (time_step in [s]) and
            clipped to [power_min, power_max] [kW]; the port flow is set to
            the negative of that power, since flows are positive entering
            the component and the requested power is positive when leaving.
        """
        # Assuming action is a value in kJ
        required_power = action / self.time_step
        # According to the port paradigm, flow is POSITIVE if ENTERING the component. 
        # On the other hand, required_power is positive when LEAVING the component. 
        if required_power > self.power_max: 
            self.ports[self.port_name].flows[self.port_type] = -self.power_max
        elif required_power < self.power_min: 
            self.ports[self.port_name].flows[self.port_type] = -self.power_min
        else:
            self.ports[self.port_name].flows[self.port_type] = -action


class HeatSource(ControlledComponent):
    """Generic heat source (partial class): converts an input energy carrier into heat.

    Two ports are created: '<name>_heat_output_port' (type 'heat') and
    '<name>_<source_type>_input_port' (type source_type). Subclasses
    implement get_heat_output() and get_efficiency(); the required input
    power is heat output / efficiency. In step(), the control action
    modulates the heat output (a fraction [-] of the nominal output): the
    heat output port flow is set negative (heat leaving the component,
    [kW]) and the input port flow positive (input power entering, [kW]).
    For biogas inputs the chemical power is also converted to a mass flow
    [kg/s] via the LHV [kJ/kg] and a volume flow [m3/s] via the density
    [kg/m3] carried by the BiogasPort.

    Attributes
    ----------
    heat_output_port_name : str
        Full name of the heat output port.
    power_input_port_name : str
        Full name of the input energy-carrier port.
    source_type : str
        Input carrier [-]: 'electricity', 'fuel' or 'biogas'.
    """
    # Partial class, implements a generic heat source
    heat_output_port_name: str
    power_input_port_name: str
    source_type: str
    def __init__(self, name: str, source_type: str):
        """Create the heat source and its two ports.

        Parameters
        ----------
        name : str
            Name of the component [-]; the ports are named
            '<name>_heat_output_port' and '<name>_<source_type>_input_port'.
        source_type : str
            Input energy carrier [-], one of 'electricity', 'fuel',
            'biogas'; determines the input port type.

        Raises
        ------
        KeyError
            If source_type is not one of 'electricity', 'fuel', 'biogas'.
        """
        if source_type not in {'electricity', 'fuel', 'biogas'}:
            raise(KeyError, f'Source type for heat source {name} is not accepted. {source_type} was provided')
        self.heat_output_port_name = f'{name}_heat_output_port'
        self.power_input_port_name = f'{name}_{source_type}_input_port'
        self.source_type = source_type
        super().__init__(name, {self.heat_output_port_name: 'heat', self.power_input_port_name: source_type})

    @abstractmethod
    def get_heat_output(self, state: SimulationState):
        """Return the heat output power [kW] at the current state (abstract).

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        float
            Heat output power [kW].
        """
        return NotImplementedError
    
    @abstractmethod
    def get_efficiency(self, state: SimulationState):
        """Return the conversion efficiency (or COP) [-] at the current state (abstract).

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        float
            Efficiency/COP [-].
        """
        raise NotImplementedError
    
    def get_power_input(self, state: SimulationState):
        """Return the required input power [kW] = get_heat_output(state) / get_efficiency(state).

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        float
            Input power [kW].
        """
        return self.get_heat_output(state) / self.get_efficiency(state)

    def step(self, state: SimulationState, action):
      """Execute one time step.

      Parameters
      ----------
      state : SimulationState
          Current simulation state (time fields in [s]).
      action : float
          Modulation factor [-] multiplying the heat output (typically 0 or
          1 for on/off sources). The delivered heat [kW] is
          get_heat_output(state) * action; the heat output port flow is set
          to minus that value (negative = heat leaving the component), and
          the input port flow to get_power_input(state) * action [kW]
          (positive = input power entering). For a BiogasPort, the
          'chemical_energy' layer is set to that input power [kW], the
          'mass' layer to chemical_power / LHV [kg/s] (LHV in [kJ/kg]) and
          the 'volume' layer to mass_flow / density [m3/s] (density in
          [kg/m3]); mass and volume flows are set to 0.0 if LHV or density
          are not positive.
      """
      # Potenza termica erogata dalla caldaia
      heat_output = self.get_heat_output(state) * action
      self.ports[self.heat_output_port_name].flows["heat"] = -heat_output

      power_input_port = self.ports[self.power_input_port_name]

      if isinstance(power_input_port, BiogasPort):
        # Potenza chimica richiesta al combustibile [kW]
        chemical_energy = self.get_power_input(state) * action

        power_input_port.flows["chemical_energy"] = chemical_energy

        LHV = power_input_port.LHV
        density = power_input_port.density

        # Portata massica del biogas [kg/s], se LHV è in kJ/kg
        if LHV is not None and LHV > 0:
            power_input_port.flows["mass"] = chemical_energy / LHV
        else:
            power_input_port.flows["mass"] = 0.0

        # Portata volumetrica [m³/s]
        if density is not None and density > 0:
            power_input_port.flows["volume"] = (
                power_input_port.flows["mass"] / density
            )
        else:
            power_input_port.flows["volume"] = 0.0

      else:
        power_input_port.flows[self.source_type] = self.get_power_input(state) * action
