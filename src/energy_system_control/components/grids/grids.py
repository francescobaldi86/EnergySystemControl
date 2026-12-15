"""
Grids: balancing utility components that connect the simulated energy system to
external networks (electricity, water, gas). A grid closes the balance of the
node/bus it is connected to and carries the boundary conditions (e.g. temperature,
LHV, density) of the external utility on its port.

Main classes:
- ElectricityGrid: external electricity grid with a purchase cost and a feed-in value.
- ColdWaterGrid: cold (mains) water supply; propagates the cold water temperature to its port.
- GasGrid: fuel gas supply; propagates temperature, LHV and density to its fuel port.
"""

from energy_system_control.components.base import Grid
from energy_system_control.sim.state import SimulationState



class ElectricityGrid(Grid):
    """
    External electricity grid: the balancing utility that closes the electrical
    balance of the node/bus it is connected to.

    The grid performs no computation in its step (inherited from Grid); the
    'electricity' flow [kW] on its single port is set by the connected bus/balance.
    Sign convention (package convention: a flow is positive when it enters the
    component): on the grid port a positive flow is power fed INTO the grid
    (sold/exported to the grid), a negative flow is power drawn FROM the grid
    (purchased/imported). Controllers and reward functions use the economic
    attributes of this class: purchased energy is charged at
    cost_of_electricity_purchased, exported energy is remunerated at
    value_of_electricity_sold.
    """
    cost_of_energy_purchased: float
    value_of_energy_sold: float
    def __init__(self, name: str, cost_of_electricity_purchased: float = 0.0, value_of_electricity_sold: float = 0.0):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        cost_of_electricity_purchased : float, optional
            Unit cost of the electricity purchased (imported) from the grid [EUR/kWh].
            Defaults to 0.0.
        value_of_electricity_sold : float, optional
            Unit remuneration for the electricity sold (exported/feed-in) to the grid
            [EUR/kWh]. Defaults to 0.0.
        """
        super().__init__(name, 'electricity')
        self.cost_of_energy_purchased = cost_of_electricity_purchased
        self.value_of_energy_sold = value_of_electricity_sold


class ColdWaterGrid(Grid):
    """
    Cold (mains) water supply: a balancing utility for the fluid (water) network.

    It is useful because it reads the cold water temperature from the environmental
    data and propagates it to its fluid port, so that connected components (e.g. a
    hot water storage tank) know the inlet water temperature.

    Parameters (inherited from Grid.__init__)
    -----------------------------------------
    name : str
        Name of the component.
    utility_type : str
        Type of the utility, used to build the port name '<name>_<utility_type>_port'
        (typically 'fluid'). No default in Grid.__init__.
    """
    # Specific balancing utility for the cold water grid. Useful because it reads the temperature of the water
    def set_inherited_port_values(self, state: SimulationState):
        """
        Set the temperature of the grid's fluid port to the cold water temperature.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; the port temperature is set to
            state.environmental_data.temperature_cold_water [K].

        Returns
        -------
        dict
            {port_name: {'T': T_cold_water}} with T_cold_water in [K].
        """
        T_cold_water = state.environmental_data.temperature_cold_water
        self.ports[self.port_name].T = T_cold_water
        
        return {
            self.port_name: {
                'T': T_cold_water
            }
        }

class GasGrid(Grid):
    """
    Fuel gas supply: a balancing utility for the gas network.

    Besides the mass and chemical energy flows, its fuel port carries the gas
    temperature, lower heating value (LHV) and density, which are set to fixed
    values in set_inherited_port_values.
    """
    def __init__(self, name: str, utility_type: str = 'fuel'): 
        """
        Parameters
        ----------
        name : str
            Name of the component.
        utility_type : str, optional
            Type of the utility, used to build the port name '<name>_<utility_type>_port'
            (a FuelPort, typically 'fuel'). Defaults to 'fuel'.
        """
        super().__init__(name, utility_type)

    def set_inherited_port_values(self, state: SimulationState):
        """
        Set the gas properties on the grid's fuel port.

        The port temperature is taken from
        state.environmental_data.temperature_cold_water [K]; LHV and density are set
        to the fixed values 47000 [kJ/kg] and 0.7 [kg/m3].

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        dict
            {port_name: {'T': T_gas [K], 'LHV': LHV [kJ/kg], 'density': density [kg/m3]}}.
        """
        T_gas = state.environmental_data.temperature_cold_water
        self.ports[self.port_name].T = T_gas
        
        self.ports[self.port_name].LHV = 47000  # Esempio kJ/kg
        self.ports[self.port_name].density = 0.7  # Esempio kg/m3
        
        return {
            self.port_name: {
                'T': T_gas,
                'LHV': 47000,
                'density': 0.7
            }
        }
