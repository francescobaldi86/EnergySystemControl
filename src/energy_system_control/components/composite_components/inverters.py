"""
Composite inverter components.

This module provides the components used to couple a DC side (PV, storage) to
an AC side (grid, engine, loads) through a DC/AC converter:

- Inverter: composite component made of a DC bus (PV input ports, ESS port),
  an AC bus (grid input port, engine port, AC output ports) and an internal
  inverter converter linking the two buses.
- InverterConverter: implicit component with one AC port and one DC port that
  computes the unknown port flow from the known one via a conversion
  efficiency.
- FixedEfficiencyInverterConverter: inverter converter with a constant
  efficiency equal to its design efficiency.
"""

from energy_system_control.components.base import CompositeComponent, ImplicitComponent
from energy_system_control.core.base_classes import InitContext
from energy_system_control.sim.state import SimulationState
from energy_system_control.helpers import *
from energy_system_control.components.base import Bus
from typing import Dict, List

class Inverter(CompositeComponent):
    """
    Composite inverter component coupling a DC side to an AC side.

    Internally it is composed of:
    - a DC Bus ('<name>_dc_bus') with the PV input port(s), the ESS port
      (typically connected to a battery) and an internal DC bus port;
    - an AC Bus ('<name>_ac_bus') with the grid input port, the engine port,
      the AC output port(s) and an internal AC bus port;
    - an InverterConverter ('<name>_inverter', by default a
      FixedEfficiencyInverterConverter) connecting the internal DC bus port
      to the internal AC bus port through its '<name>_inverter_dc_port' and
      '<name>_inverter_ac_port'.

    All ports are on the 'electricity' layer and carry power flows in `kW`.
    Sign convention: a flow is positive when it enters the component and
    negative when it leaves it. PV power and the ESS (battery) connect on
    the DC side; the grid, the engine and the AC loads connect on the AC
    side.
    """
    efficiency: float
    #PV_port_name: str
    AC_output_port_name: str
    grid_port_name: str

    def __init__(self, 
                 name, 
                 design_efficiency: float = 0.92, 
                 efficiency_type: str = 'fixed', 
                 number_of_ac_output_ports: int = 1, 
                 number_of_pv_input_ports: int = 1):
        """
        Parameters
        ----------
        name : str
            Name of the component; used as prefix for all port and internal component names.
        design_efficiency : float, optional
            Design conversion efficiency `-` of the DC/AC converter, used when efficiency_type = 'fixed'. Defaults to 0.92.
        efficiency_type : str, optional
            Type of the internal inverter converter; currently only 'fixed' is supported, which creates a FixedEfficiencyInverterConverter with the given design_efficiency. Defaults to 'fixed'.
        number_of_ac_output_ports : int, optional
            Number of AC output ports on the AC bus. If 1, the port is named '<name>_AC_output_port'; if more than 1, the ports are named '<name>_AC_output_port_<i>'. Defaults to 1.
        number_of_pv_input_ports : int, optional
            Number of PV input ports on the DC bus. If 1, the port is named '<name>_PV_input_port'; if more than 1, the ports are named '<name>_PV_input_port_<i>'. Defaults to 1.
        """
        super().__init__(name, {})
        
        self.PV_port_name = f'{name}_PV_input_port'
        self.PV_port_names = [f'{name}_PV_input_port_{i}' for i in range(number_of_pv_input_ports)] if number_of_pv_input_ports > 1 else [f'{name}_PV_input_port']
        self.AC_output_port_names = [f'{name}_AC_output_port_{i}' for i in range(number_of_ac_output_ports)] if number_of_ac_output_ports > 1 else [f'{name}_AC_output_port']
        self.grid_port_name = f'{name}_grid_input_port'
        self.ESS_port_name = f'{name}_ESS_port'
        self.engine_port_name = f'{name}_engine_port'

        dc_bus_ports_info = {self.ESS_port_name: 'electricity', f'{self.name}_dc_bus_internal_port': 'electricity'}

        for pv_port in self.PV_port_names:
            dc_bus_ports_info[pv_port] = 'electricity'

        self.dc_bus = Bus(name = f'{name}_dc_bus', 
                          ports_info=dc_bus_ports_info)
        
        ac_bus_ports_info = {self.grid_port_name: 'electricity', self.engine_port_name: 'electricity', f'{self.name}_ac_bus_internal_port': 'electricity'}
        for port_name in self.AC_output_port_names:
            ac_bus_ports_info[port_name] = 'electricity'
        self.ac_bus = Bus(name = f'{name}_ac_bus', 
                          ports_info = ac_bus_ports_info)
        
        if efficiency_type == 'fixed':
            self.converter = FixedEfficiencyInverterConverter(name = f'{name}_inverter', 
                                                     design_efficiency = design_efficiency)
        

    def get_internal_components(self):
        """Return the internal components of the composite: the DC bus, the AC bus and the inverter converter, keyed by their names."""
        return {f'{self.name}_dc_bus': self.dc_bus, f'{self.name}_ac_bus': self.ac_bus, f'{self.name}_inverter': self.converter}
    
    def get_internal_connections(self):
        """Return the internal connections as (port, port) tuples: internal DC bus port to converter DC port, and internal AC bus port to converter AC port."""
        return [(f'{self.name}_dc_bus_internal_port', f'{self.name}_inverter_dc_port'),
               (f'{self.name}_ac_bus_internal_port', f'{self.name}_inverter_ac_port')]
    

class InverterConverter(ImplicitComponent):
    """
    Implicit DC/AC inverter converter with one AC port and one DC port.

    Both ports are on the 'electricity' layer and carry power flows in `kW`.
    The component is solved by its balance method: given the flow on one
    port, it computes the flow on the other through the conversion
    efficiency eta = self.efficiency `-`:
    - AC to DC (positive AC flow, i.e. power entering from the AC side):
      dc_flow = -ac_flow * eta
    - DC to AC (positive DC flow, i.e. power entering from the DC side):
      ac_flow = -dc_flow * eta
    - for negative flows the conversion runs in the opposite direction and
      divides by eta instead of multiplying (e.g. dc_flow = -ac_flow / eta
      when ac_flow < 0).

    Sign convention: a flow is positive when it enters the component and
    negative when it leaves it, so the computed flow always has the opposite
    sign of the known one and losses always reduce the output magnitude.
    """

    def __init__(self, name: str, design_efficiency: float):
        """
        Parameters
        ----------
        name : str
            Name of the component; the ports are named '<name>_ac_port' and '<name>_dc_port'.
        design_efficiency : float
            Design conversion efficiency `-` used by the balance equations.
        """
        self.design_efficiency = design_efficiency
        self.ac_port_name = f'{name}_ac_port'
        self.dc_port_name = f'{name}_dc_port'
        super().__init__(name, {f'{name}_ac_port': 'electricity', f'{name}_dc_port': 'electricity'})
        

    def initialize(self, ctx: InitContext):
        """Initialize the component; nothing to do for the inverter converter."""
        pass

    def balance(self, state: SimulationState):
        """
        Solve the DC/AC conversion: compute the unknown port flow from the known one via the efficiency.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time_step in `s`); not used by this component.

        Returns
        -------
        tuple
            (is_solved, updated_ports): is_solved is True if exactly one port already had a flow `kW` and the other was computed, False if both flows are still None. updated_ports is the list of port names whose flow was set.

        Raises
        ------
        ValueError
            If both ports already have a flow value (over-determined system).
        """
        ac_flow = self.ports[self.ac_port_name].flows['electricity']
        dc_flow = self.ports[self.dc_port_name].flows['electricity']
        if ac_flow is not None and dc_flow is not None:
            raise ValueError(f'Both ports of the inverter {self.name} have a flow value. This is not allowed.')
        elif ac_flow is None and dc_flow is None:
            return False, []
        elif ac_flow is not None:
            if ac_flow >= 0:  # Positive AC flow: the inverter is converting AC to DC
                self.ports[self.dc_port_name].flows['electricity'] = -ac_flow * self.efficiency
            elif ac_flow < 0:  # Negative AC flow: the inverter is converting DC to AC
                self.ports[self.dc_port_name].flows['electricity'] = -ac_flow / self.efficiency
            return True, [self.dc_port_name]
        elif dc_flow is not None:
            if dc_flow >= 0:  # Positive DC flow: the inverter is converting DC to AC
                self.ports[self.ac_port_name].flows['electricity'] = -dc_flow * self.efficiency
            elif dc_flow < 0:  # Negative DC flow: the inverter is converting AC to DC
                self.ports[self.ac_port_name].flows['electricity'] = -dc_flow / self.efficiency
            return True, [self.ac_port_name]
        else:
            raise ValueError('Something is wrong with the flows')
        
    @property
    def efficiency(self):
        """Conversion efficiency `-` used for the current balance, from get_efficiency()."""
        return self.get_efficiency()

class FixedEfficiencyInverterConverter(InverterConverter):
    """Inverter converter with a constant conversion efficiency equal to its design efficiency."""

    def get_efficiency(self):
        """Return the constant conversion efficiency `-`, equal to design_efficiency."""
        return self.design_efficiency