"""
Controlled auxiliary heat-source components.

Provides:
- ResistanceHeater: electric resistance heater with fixed heat output and fixed efficiency.
- GasBoiler: biogas/fuel boiler with constant efficiency and a maximum thermal power.
"""
from energy_system_control.components.controlled_components.base import HeatSource
from energy_system_control.sim.state import SimulationState
from energy_system_control.components.controlled_components.base import ControlledComponent

class ResistanceHeater(HeatSource):
    """
    Electric resistance heater (Joule heating) with fixed heat output and fixed efficiency.

    The source type is electricity: when on, the heater draws the electric power
    P_el = Qdot_max / efficiency `kW` through the input port
    ``<name>_electricity_input_port`` (flow positive, entering the component) and delivers
    the heat Qdot_max `kW` through the heat output port ``<name>_heat_output_port`` (flow
    negative, leaving the component).
    """
    def __init__(self, name: str, Qdot_max: float, efficiency: float):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        Qdot_max : float
            Output heat flow `kW` of the unit when the heater is on.
        efficiency : float
            Efficiency `-` of the unit (fraction of the electric input power converted to heat).
        """
        super().__init__(name = name, source_type='electricity')
        self.Qdot_out = Qdot_max
        self.efficiency = efficiency

    def get_heat_output(self, state: SimulationState):
        """Return the fixed heat output `kW` of the heater (``Qdot_out``)."""
        return self.Qdot_out
    
    def get_efficiency(self, state: SimulationState):
        """Return the constant efficiency `-` of the heater."""
        return self.efficiency

class GasBoiler(HeatSource):
    """
    Fuel- or biogas-fired boiler with constant efficiency and a maximum thermal power.

    When on, the boiler delivers up to ``max_power`` `kW` of heat through the heat output
    port ``<name>_heat_output_port`` (flow negative, leaving the component) and draws the
    input power P_in = Q_dot / efficiency `kW` through the input port
    ``<name>_<source_type>_input_port`` (flow positive, entering the component); for
    fuel/biogas ports this is the chemical power `kW`, also converted to mass `kg/s` and
    volume `m^3/s` flows via the LHV `kJ/kg` and density [kg/m^3] propagated on the port.
    Heat is delivered only if the input port carries a fuel with positive LHV (e.g.
    propagated by a BiogasStorage).
    """

    def __init__(self, name: str, efficiency: float, max_power: float, source_type: str = "biogas"):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        efficiency : float
            Thermal efficiency `-` of the boiler (between 0.0 and 1.0), i.e. the ratio of
            the heat output to the input power.
        max_power : float
            Maximum thermal power output `kW` of the boiler.
        source_type : str, optional
            Energy carrier of the input port: 'biogas', 'fuel' or 'electricity'.
            Defaults to "biogas".
        """
        super().__init__(name, source_type)
        self.efficiency = efficiency    # Rendimento (0.0 - 1.0)
        self.max_power = max_power      # Potenza termica massima [kW]

    def get_heat_output(self, state):
        """
        Heat output `kW` of the boiler: ``max_power`` if the input port has a positive LHV
        (fuel available), 0.0 otherwise.
        """
        if self.ports[self.power_input_port_name].LHV > 0.0:
            return self.max_power
        else:
            return 0.0

    def get_efficiency(self, state=None) -> float:
        """Return the constant thermal efficiency `-` of the boiler."""
        return self.efficiency
