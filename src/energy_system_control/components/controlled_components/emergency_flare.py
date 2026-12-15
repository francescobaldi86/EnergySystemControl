"""
Controlled emergency flare component.

Provides:
- EmergencyFlare: burns excess biogas up to a maximum chemical power.
"""
from energy_system_control.components.base import ControlledComponent
from energy_system_control.sim.state import SimulationState

class EmergencyFlare(ControlledComponent):
    """
    Emergency flare for excess biogas combustion.

    The flare destroys surplus biogas up to a maximum chemical power. It has a single
    biogas port (``<name>_biogas_port``); sign convention: the flow is positive when the
    biogas enters the flare, negative when it leaves. Besides the chemical power [kW],
    the port carries the equivalent mass flow [kg/s] and volume flow [m^3/s], derived
    from the LHV [kJ/kg] and density [kg/m^3] propagated on the port (e.g. by a
    BiogasStorage): mass = P_chemical / LHV, volume = mass / density.
    """
    def __init__(self, name: str, max_biogas_consumption_kW: float):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        max_biogas_consumption_kW : float
            Maximum biogas chemical power consumed at full flare operation (action = 1)
            [kW].
        """
        self.max_biogas_consumption_kW = max_biogas_consumption_kW
        self.biogas_port_name = f'{name}_biogas_port'
        super().__init__(name=name, ports_info={self.biogas_port_name: 'biogas'})

    def step(self, state: SimulationState, action: float):
        """
        Compute the biogas consumption of the flare for the current time step.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.
        action : float
            Control input [-]: 1 means full flare operation (biogas chemical power equal
            to ``max_biogas_consumption_kW``), 0 means no operation; values outside
            [0, 1] are clipped to that range. If None, no flows are set.
        """
        if action is None: 
            return
            
        # action 1 means full flare operation, 0 means no operation
        # we limit the action to the range [0, 1]
        action = max(0.0, min(1.0, float(action)))
        consumed_power = self.max_biogas_consumption_kW * action
        
        port = self.ports[self.biogas_port_name]
        port.flows['chemical_energy'] = consumed_power  
        
        # Translation of chemical energy to mass and volume based on
        # the thermodynamic properties propagated by the BiogasStorage
        if getattr(port, 'LHV', 0.0) > 0:
            port.flows['mass'] = (consumed_power / port.LHV)
            port.flows['volume'] = (port.flows['mass'] / getattr(port, 'density', 1.0))
        else:
            port.flows['mass'] = 0.0
            port.flows['volume'] = 0.0