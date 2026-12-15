"""
Thermal storage units: hot water storage tanks.

Main classes:
- HotWaterStorage: perfectly mixed (single-node) hot water storage tank.
- MultiNodeHotWaterTank: stratified multi-layer hot water tank (extends HotWaterStorage).
"""

from energy_system_control.components.base import StorageUnit
from energy_system_control.helpers import *
from energy_system_control.core.base_classes import InitContext
from energy_system_control.constants import WATER, METHANE, CARBON_DIOXIDE
from energy_system_control.sim.state import SimulationState
from typing import Dict, List
from scipy.linalg import solve_banded
import warnings, math
import os, requests
        

class HotWaterStorage(StorageUnit):
    """
    Perfectly mixed (single-node) hot water storage tank.

    Ports: '<name>_cold_water_input_port' and '<name>_hot_water_output_port' (type
    'fluid'), '<name>_main_heat_input_port' and, optionally,
    '<name>_aux_heat_input_port' (type 'heat'). Internal state: temperature [K] and
    SOC [-]. Geometry attributes volume [m3], height [m], diameter [m] and surface
    [m2] are derived from tank_volume and tank_height.
    """
    volume: float
    surface: float
    height: float
    diameter: float
    max_temperature: float
    cold_water_input_port_name: str
    hot_water_output_port_name: str
    main_heat_input_port_name: str
    aux_heat_input_port_name: str
    temperature: float
    convection_coefficient_losses: float

    def __init__(self, 
                 name, 
                 tank_volume: float, 
                 tank_height: float|None = None,
                 max_temperature: float = 80,
                 T_0: float = 40.0, 
                 convection_coefficient_losses: float = 0.8, 
                 located_inside: bool = True, 
                 T_amb: float = 22,
                 use_aux_heat_port: bool = False): 
        """
        Simplified model of a hot water storage tank, assuming perfect mixing
        (a single temperature node). The tank has two fluid ports (cold water input,
        hot water output) and one or two heat input ports (main and, optionally,
        auxiliary heat source).

        Energy balance over one time step dt [s]:
            dT = (heat_input + heat_fluid + heat_losses) * dt / (WATER.cp * volume * WATER.rho)
        with heat flows in [kW], WATER.cp [kJ/(kg K)], volume [m3] and WATER.rho [kg/m3],
        so the temperature change dT is in [K]. Internal temperatures are stored in [K].
        Heat losses to the ambient are:
            Q_loss = -convection_coefficient_losses * surface * (T - T_amb) * 1e-3  [kW]
        with the convection coefficient in [W/m2K] and the tank surface in [m2].
        The state of charge is SOC = (T - T_cold_water) / (max_temperature - T_cold_water) [-].

        Sign convention: flows are positive when they enter the component. The cold
        water inlet mass flow is set equal to minus the hot water outlet mass flow
        (the tank water mass is conserved).

        Parameters
        ----------
        name : str
            Name of the component.
        tank_volume : float
            Storage volume of the tank [L]; converted internally to [m3] multiplying by 1e-3.
        tank_height : float, optional
            Height of the tank [m]. If None, a height-to-diameter ratio of 2.0 is assumed
            (height = (16 * volume / pi)^(1/3), with volume in [m3]). Defaults to None.
        max_temperature : float, optional
            Maximum allowed storage temperature [°C]; converted internally to kelvin via
            C2K. Defaults to 80.
        T_0 : float, optional
            Starting temperature of the tank [°C]; converted internally to kelvin via C2K.
            Defaults to 40.0.
        convection_coefficient_losses : float, optional
            Convection coefficient used to calculate the heat losses to the ambient where
            the tank is located [W/m2K]. Defaults to 0.8.
        located_inside : bool, optional
            Defines where the tank is placed. If True, the heat losses are calculated
            against T_amb; if False, against the outdoor air temperature from the
            environmental data. Defaults to True.
        T_amb : float, optional
            Ambient temperature used to calculate the heat losses when located_inside is
            True [°C]; converted internally to kelvin via C2K. Defaults to 22.
        use_aux_heat_port : bool, optional
            Whether to instantiate an auxiliary heat input port in addition to the main
            one. Defaults to False.
        """
        self.volume = tank_volume * 1e-3  
        self.height = tank_height if tank_height else (self.volume * 16 / math.pi)**(1/3)  
        self.diameter = (4 * self.volume / self.height / math.pi)**0.5
        self.surface = math.pi * self.diameter * (self.height + 0.5 * self.diameter) 
        self.max_temperature = C2K(max_temperature)
        self.T_0 = C2K(T_0)
        self.T_amb = C2K(T_amb)
        self.convection_coefficient_losses = convection_coefficient_losses
        self.located_inside = located_inside
        
        self.cold_water_input_port_name = f'{name}_cold_water_input_port'
        self.hot_water_output_port_name = f'{name}_hot_water_output_port'
        self.main_heat_input_port_name = f'{name}_main_heat_input_port'
        
        self.fluid_port_names = [self.cold_water_input_port_name, self.hot_water_output_port_name]
        self.heat_input_port_names = [self.main_heat_input_port_name]
        
        ports_dict = {
            self.cold_water_input_port_name: 'fluid',
            self.hot_water_output_port_name: 'fluid',
            self.main_heat_input_port_name: 'heat'
        }
        
        if use_aux_heat_port:
            self.aux_heat_input_port_name = f'{name}_aux_heat_input_port'
            self.heat_input_port_names.append(self.aux_heat_input_port_name)
            ports_dict[self.aux_heat_input_port_name] = 'heat'
        else:
            self.aux_heat_input_port_name = None
        
        super().__init__(name, ports_dict)
    
    def step(self, state: SimulationState, action):
        """
        Advance the tank temperature by one time step.

        The cold water inlet mass flow [kg/s] is set to minus the hot water outlet mass
        flow [kg/s] (water mass conservation); the heat carried by the water is computed
        from the port temperatures [K] and WATER.cp [kJ/(kg K)] as a flow in [kW]. The
        temperature update uses the heat flows in [kW] and state.time_step [s]:
            dT = (heat_input + heat_fluid + heat_losses) * dt / (WATER.cp * volume * WATER.rho)
        and SOC is updated via temperature_to_SOC.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; `state.time_step` is the time step [s].
        action : optional
            Not used (heat inputs are imposed through the heat ports).
        """
        # Heat port inputs are provided from external sources. Hot water output also. Hence, only the cold water input is updated
        self.ports[self.cold_water_input_port_name].flows['mass'] = -self.ports[self.hot_water_output_port_name].flows['mass']
        cold_port = self.ports[self.cold_water_input_port_name]

        if cold_port.T is None:
         cold_port.T = state.environmental_data.temperature_cold_water

        cold_port.flows['heat'] = (abs(cold_port.flows['mass'])* WATER.cp*cold_port.T)
        
        heat_losses = self.calculate_losses(state)
        heat_input = 0.0
        for input_port in self.heat_input_port_names:
            if input_port in self.ports.keys():
                heat_input += self.ports[input_port].flows['heat']
        heat_fluid = self.ports[self.hot_water_output_port_name].flows['heat'] + self.ports[self.cold_water_input_port_name].flows['heat']
        self.temperature += (heat_input + heat_fluid + heat_losses) * state.time_step / (WATER.cp * self.volume * WATER.rho)
        self.SOC = self.temperature_to_SOC(state)

    def calculate_losses(self, state: SimulationState):
        """
        Heat losses to the ambient [kW] (negative when the tank is warmer than the ambient).

        Q_loss = -convection_coefficient_losses [W/m2K] * surface [m2] * (T - T_amb) [K] * 1e-3
        The ambient temperature is T_amb [K] if located_inside, otherwise the outdoor air
        temperature from state.environmental_data.temperature_ambient [K].

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        float
            Heat loss flow [kW].
        """
        ambient_temperature = self.T_amb if self.located_inside else state.environmental_data.temperature_ambient
        losses = -self.convection_coefficient_losses * self.surface * (self.temperature - ambient_temperature) * 1e-3
        return losses

    def set_inherited_port_values(self, state: SimulationState):
        """
        Propagate the tank temperature to the hot water output port and to all heat
        input ports.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        dict
            {port_name: {'T': temperature [K]}} for each updated port.
        """
        output = {}

        # Updating port values of hot water output port
        if self.hot_water_output_port_name in self.ports.keys():
            self.ports[self.hot_water_output_port_name].T = self.temperature
            output[self.hot_water_output_port_name] = {'T': self.temperature}

        # Updating port values of heat input ports
        for port_name in self.heat_input_port_names:
            if port_name in self.ports.keys():
                self.ports[port_name].T = self.temperature
                output[port_name] = {'T': self.temperature}
                
        return output
    
    def temperature_to_SOC(self, state: SimulationState):
        """
        Convert the tank temperature to a state of charge.

        SOC = (T - T_cold_water) / (max_temperature - T_cold_water) [-], with all
        temperatures in [K]. T_cold_water is taken from
        state.environmental_data.temperature_cold_water [K]; if unavailable, 20 °C
        (C2K(20)) is assumed.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        float
            State of charge [-].
        """
        try:
            T_cold_water = state.environmental_data.temperature_cold_water
        except (AttributeError, KeyError):
            T_cold_water = C2K(20)
        return (self.temperature - T_cold_water) / (self.max_temperature - T_cold_water)

    def initialize(self, ctx: InitContext):
        """
        Initialize the tank at T_0 [K], compute SOC_0, set the heat input port
        temperatures to T_0, then call the parent initializer.

        Parameters
        ----------
        ctx : InitContext
            Initialization context (ctx.state is the simulation state).
        """
        state = ctx.state
        self.temperature = self.T_0
        self.SOC_0 = self.temperature_to_SOC(state)
        for port_name in self.heat_input_port_names:
            if port_name in self.ports.keys():
                self.ports[port_name].T = self.T_0
        super().initialize(ctx)


class MultiNodeHotWaterTank(HotWaterStorage):
    """
    Stratified hot water storage tank: the tank volume is split into `number_of_layers`
    horizontal layers, each with its own temperature T_layer [K]. Extends HotWaterStorage
    with a multi-layer energy balance (see the __init__ docstring for the model equations,
    assumptions and parameters).
    """
    number_of_layers: int
    heat_injection_nodes: Dict[str, int]
    layer_cold_water_injection: int
    layer_hot_water_outlet: int
    T_layer: np.array
    convection_effect_coefficient: float
    layer_mass: float
    layer_height: float
    surface_cross_section: float
    surface_lateral_layer: float
    relative_temperature_layers_state: np.array
    internal_heat_exchange_coefficient: np.array
    ordered_layers: Dict[str, list]
    matrix_A: np.array
    matrix_B: np.array

    def __init__(self, 
                 name, 
                 tank_volume: float, 
                 tank_height: float | None = None, 
                 max_temperature: float = 80,
                 height_cold_water_input: float | None = None,
                 height_hot_water_output: float | None = None,
                 height_main_heat_input: float | list | None = None,
                 height_aux_heat_input: float | list | None = None, 
                 number_of_layers: int = 5, 
                 T_0: float = 40.0, 
                 convection_effect_coefficient: float = 1_000, 
                 convection_coefficient_losses: float = 0.8, 
                 located_inside: bool = True, 
                 T_amb: float = 22.0):
        """
        Stratified model of a hot water storage tank. Modeling reference is Leclercq et al. (2024) "Dynamic modeling and experimental validation of an electric water heater with a double storage tank configuraiton." ECOS 2024 Proceedings.

        The tank is discretized into `number_of_layers` horizontal layers; the temperature
        of each layer T_layer [K] is advanced by solving a tridiagonal linear system
        (scipy.linalg.solve_banded) that accounts for heat conduction/convection between
        adjacent layers, heat losses through the lateral tank surface, water advection
        between layers and heat injection from the heat input ports. The overall tank
        temperature is the mean of the layer temperatures [K] and
        SOC = (T - T_cold_water) / (max_temperature - T_cold_water) [-].

        Note that it is assumed that:
        - Layer numbering starts from the top: 0 is the top layer (node), N-1 is the bottom layer (node)
        - Cold water injection happens at a single node, hot water extraction at a single node
        - Heat addition from each source happens within a single node or over a height
          interval (list of two heights); nodes cannot have multiple functions (e.g. the
          hot water outlet node cannot also be the heating node)
        - All heights are measured from the bottom of the tank [m]

        Parameters
        ----------
        name : str
            Name of the component.
        tank_volume : float
            Storage volume of the tank [L]; converted internally to [m3] multiplying by 1e-3.
        tank_height : float, optional
            Height of the tank [m]. If None, a height-to-diameter ratio of 2.0 is assumed
            (height = (16 * volume / pi)^(1/3), with volume in [m3]). Defaults to None.
        max_temperature : float, optional
            Maximum allowed storage temperature [°C]; converted internally to kelvin via
            C2K. Defaults to 80.
        height_cold_water_input : float, optional
            Height [m] above the tank bottom at which cold water is injected; mapped to the
            containing layer. Defaults to None (bottom layer, node N-1).
        height_hot_water_output : float, optional
            Height [m] above the tank bottom of the hot water outlet; mapped to the
            containing layer. Defaults to None (top layer, node 0).
        height_main_heat_input : float | list, optional
            Height [m] above the tank bottom of the main heat input, or a list of two
            heights [lower, upper] in [m] delimiting the heated interval. Defaults to None
            (bottom layer, node N-1).
        height_aux_heat_input : float | list, optional
            Height [m] above the tank bottom of the auxiliary heat input, or a list of two
            heights [lower, upper] in [m] delimiting the heated interval. Defaults to None
            (bottom layer, node N-1).
        number_of_layers : int, optional
            Number of layers (nodes) used to discretize the tank [-]. A minimum value of 3
            is recommended (not enforced in code). Defaults to 5.
        T_0 : float, optional
            Starting temperature of the tank [°C] (at initialization a small decreasing
            gradient is applied across the layers); converted internally to kelvin via
            C2K. Defaults to 40.0.
        convection_effect_coefficient : float, optional
            Factor [-] by which the heat exchange coefficient between adjacent layers is
            multiplied when convection is included (i.e. when a lower layer is warmer than
            the layer above). Defaults to 1_000.
        convection_coefficient_losses : float, optional
            Convection coefficient used to calculate the heat losses to the ambient where
            the tank is located [W/m2K]. Defaults to 0.8.
        located_inside : bool, optional
            Defines where the tank is placed. If True, the heat losses are calculated
            against T_amb; if False, against the outdoor air temperature from the
            environmental data. Defaults to True.
        T_amb : float, optional
            Ambient temperature used to calculate the heat losses when located_inside is
            True [°C]; converted internally to kelvin via C2K. Defaults to 22.0.
        """
        super().__init__(name, 
                         tank_volume = tank_volume, 
                         tank_height = tank_height, 
                         max_temperature = max_temperature,
                         T_0 = T_0, 
                         convection_coefficient_losses = convection_coefficient_losses, 
                         located_inside = located_inside, 
                         T_amb = T_amb)
        self.number_of_layers = number_of_layers
        self.layer_mass = self.volume * WATER.rho / self.number_of_layers
        self.layer_height = self.height / self.number_of_layers
        self.surface_cross_section = math.pi * self.diameter**2 / 4
        self.surface_lateral_total = math.pi * self.diameter * self.height
        self.surface_lateral_layer = self.surface_lateral_total / self.number_of_layers
        self.surface_losses_layer_vec = np.ones(self.number_of_layers) * self.surface_lateral_layer
        self.surface_losses_layer_vec[0] += self.surface_cross_section
        self.surface_losses_layer_vec[self.number_of_layers-1] += self.surface_cross_section
        self.convection_effect_coefficient = convection_effect_coefficient
        self.convection_coefficient_losses = convection_coefficient_losses
        # Identifying layers for heat exchange with the ports
        self.cold_water_input_location = self.identify_layer_by_height(height = height_cold_water_input, default = self.number_of_layers-1)
        self.hot_water_output_location = self.identify_layer_by_height(height = height_hot_water_output, default = 0)
        self.main_heating_source_location = self.identify_heat_input_layers(height_main_heat_input, default=self.number_of_layers-1)
        self.aux_heating_source_location = self.identify_heat_input_layers(height_aux_heat_input, default=self.number_of_layers-1)
        self.heating_source_locations = {
            self.main_heat_input_port_name: self.main_heating_source_location, 
            self.aux_heat_input_port_name: self.aux_heating_source_location}
        self.matrix_B = None
        self.matrix_A = None
        self.water_mass_flow_t = None
    
    def identify_heat_input_layers(self, input_heights: float | list | None = None, default: int | None = None):
        """
        Map the heat input height(s) to the layers they cover.

        Parameters
        ----------
        input_heights : float | list | None
            None (use `default`), a single height [m] above the tank bottom, or a list of
            two heights [lower, upper] in [m] delimiting the heated interval.
        default : int | None
            Layer id used when input_heights is None.

        Returns
        -------
        np.ndarray
            Vector of length number_of_layers with the fraction [-] of each layer covered
            by the heat input (1.0 for a fully covered layer).

        Raises
        ------
        IndexError
            If input_heights is a list whose length is not 2.
        """
        vector_with_heat_input_layers = np.zeros(self.number_of_layers, dtype=np.float16)
        if not input_heights:
            default = default if default else 0
            vector_with_heat_input_layers[default] = 1
        elif isinstance(input_heights, (int, float)):
            vector_with_heat_input_layers[self.identify_layer_by_height(height = input_heights, default = default, output_type='layer_id')] = 1
        elif isinstance(input_heights, list):
            if len(input_heights) != 2:
                raise(IndexError, f'The length of the heat input heights of the hot water storage {self.name} should be provided either as a float or as a list with two elements')
            else:
                for layer in range(self.number_of_layers):
                    layer_start_height = self.height - (layer + 1) * self.layer_height
                    layer_end_height = self.height - layer * self.layer_height
                    if (layer_start_height >= input_heights[0]) and (layer_end_height <= input_heights[1]):
                        vector_with_heat_input_layers[layer] = 1.0
                    elif (layer_start_height < input_heights[0]) and (layer_end_height <= input_heights[1]):
                        vector_with_heat_input_layers[layer] = (layer_end_height - input_heights[0]) / self.layer_height
                    elif (layer_start_height >= input_heights[0]) and (layer_end_height > input_heights[1]):
                        vector_with_heat_input_layers[layer] = (input_heights[1] - layer_start_height) / self.layer_height
                    else:
                        vector_with_heat_input_layers[layer] = 0
        return vector_with_heat_input_layers

    def identify_layer_by_height(self, height: float|int|None, default: int, output_type: str = 'vector'):
        """
        Map a height above the tank bottom to the corresponding layer.

        Parameters
        ----------
        height : float | int | None
            Height [m] above the tank bottom; if None (or 0), `default` is used.
        default : int
            Layer id returned when height is None or 0.
        output_type : str, optional
            'vector' to return a one-hot vector of length number_of_layers, 'layer_id' to
            return the integer layer id. Defaults to 'vector'.

        Returns
        -------
        np.ndarray | int
            One-hot layer vector or layer id. Layer 0 is the top layer.
        """
        layer_id = int(self.number_of_layers - height // self.layer_height - 1) if height else default
        if output_type == 'vector':
            output = np.zeros(self.number_of_layers, dtype=np.int16)
            output[layer_id] = 1
            return output
        elif output_type == 'layer_id':
            return layer_id

    def step(self, state: SimulationState, action):
        """
        Advance the layer temperatures by one time step.

        The water mass flows between adjacent layers [kg/s] are derived from the hot
        water outlet demand; if the flows or the ordering of the layer temperatures
        changed with respect to the previous step, the tridiagonal matrix A is rebuilt
        and the linear system A @ T_new = -(B @ T_layer + C) is solved with
        scipy.linalg.solve_banded. The tank temperature is set to the mean of T_layer
        [K] and SOC via temperature_to_SOC; the cold water inlet port mass flow [kg/s]
        and heat flow [kW] are updated accordingly.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; `state.time_step` is the time step [s].
        action : optional
            Not used (flows are imposed through the connected ports).

        Returns
        -------
        dict
            Empty dict.
        """
        # Sanity check of the current state
        self._check_state(state)
        # Checking if water mass flows changed with respect to the previous time step
        update_coefficients = self._check_need_to_update_coefficients()
        internal_water_flows, inlet_water_flow, outlet_water_flow = self._update_water_flows()
        if update_coefficients is True:
            internal_heat_exchange_coefficients = self._update_heat_transfer_coefficients()
            self._update_A_matrix(internal_heat_exchange_coefficients, internal_water_flows, outlet_water_flow)
        C = self._create_C_vector(state, inlet_water_flow)
        D = -(self.matrix_B * self.T_layer + C)
        # Solve the thrediagonal system
        T_new = solve_banded((1, 1), self.matrix_A, D)
        # Assign the new temperature values to the layer temperatures
        self.T_layer = T_new
        # Calculate the overall average temperature and related SOC
        self.temperature = self.T_layer.mean()
        self.SOC = self.temperature_to_SOC(state)
        # In the end, the only value that needs updating is the input from the cold water grid
        self.ports[self.cold_water_input_port_name].flows['mass'] = self.water_mass_flow_t
        self.ports[self.cold_water_input_port_name].flows['heat'] = self.water_mass_flow_t * WATER.cp * self.ports[self.cold_water_input_port_name].T
        return {}

    def _check_need_to_update_coefficients(self):
        """
        Checks the need to update the heat transfer coefficients and, consequently, the matrix A. 
        Returns a boolean (True: matrix A needs updating. False: it does not)
        The decision is based on two checks:
        - If there was a change in the water mass flow (that is, for instance, if there was a hot water demand at t-1 and not at t)
        - If there is a change in the relative temperature of the layers (that is, if T_i(t-1) > T_i+1(t-1) and T_i(t) < T_i+1(t))
        """
        # Check for changes in water mass flows
        change_in_water_mass_flow = not math.isclose(self.water_mass_flow_t, -self.ports[self.hot_water_output_port_name].flows['mass'], abs_tol = 1e-4)
        self.water_mass_flow_t = -self.ports[self.hot_water_output_port_name].flows['mass']
        # Check for changes in relative temperature layers
        relative_temperature_layers_state_new = np.array([0] * (self.number_of_layers + 1), dtype=bool)
        relative_temperature_layers_state_new[1:-1] = self.T_layer[1:] > self.T_layer[:-1]
        change_in_relative_temperature_layers_state = any(relative_temperature_layers_state_new != self.relative_temperature_layers_state)
        # Finally calculating the decision on whether to update the matrix A
        output = change_in_relative_temperature_layers_state or change_in_water_mass_flow
        # Updating the relative temperature layers state
        self.relative_temperature_layers_state = relative_temperature_layers_state_new
        return output

    def _update_water_flows(self):
        """
        Determine water mass flows associated with the tank.

        Returns
        -------
        internal_flows : np.ndarray
            Mass flow between adjacent layers [kg/s].

        inlet_flow : float
            Mass flow entering the tank [kg/s].

        outlet_flow : float
            Mass flow leaving the tank [kg/s].
        """

        n = self.number_of_layers
        internal_flows = np.zeros(n - 1)
        # Retrieving the external water demand
        if self.ports[self.hot_water_output_port_name].flows['mass'] is not None:
            water_demand = -self.ports[self.hot_water_output_port_name].flows['mass']
        else:
            water_demand = 0.0
        # If it's zero, simplifying the calculation: It's all zeros
        if water_demand <= 0:
            return internal_flows, 0.0, 0.0
        # Retrieving inlet and outlet layers
        inlet = self.cold_water_input_location.argmax()  # Finds the layer where the array is equal to 1
        outlet = self.hot_water_output_location.argmax()  # same as above
        # Setting inlet and outlet flows
        inlet_flow = water_demand
        outlet_flow = water_demand
        # Checking relative node position
        if inlet > outlet:
            # Flow from lower layers toward upper layers
            internal_flows[outlet:inlet] = water_demand
        elif inlet < outlet:
            # Flow from upper layers toward lower layers
            internal_flows[inlet:outlet] = -water_demand

        return internal_flows, inlet_flow, outlet_flow

    def _update_heat_transfer_coefficients(self):
        """Heat exchange coefficients between adjacent layers [W/(m2 K)]; the base value is
        WATER.k, multiplied by convection_effect_coefficient where convection occurs
        (a lower layer warmer than the one above)."""
        # First we update the vector of internal heat exchange coefficients
        internal_heat_exchange_coefficients_new = np.ones(self.number_of_layers+1, dtype=np.float32) * WATER.k
        internal_heat_exchange_coefficients_new[0] = 0.0
        internal_heat_exchange_coefficients_new[self.number_of_layers] = 0.0
        internal_heat_exchange_coefficients_new[self.relative_temperature_layers_state==1] = WATER.k * self.convection_effect_coefficient
        return internal_heat_exchange_coefficients_new

    def _update_A_matrix(self, 
                         internal_heat_exchange_coefficients: np.ndarray, 
                         internal_water_flows: np.ndarray, 
                         outlet_water_flow: float):
        """
        Assemble the tridiagonal matrix A (in scipy banded format, shape (3, n)) of the
        layer energy balance from heat-exchange, water-advection, outlet and loss terms.

        Parameters
        ----------
        internal_heat_exchange_coefficients : np.ndarray
            Heat exchange coefficients between adjacent layers [W/(m2 K)], length n+1.
        internal_water_flows : np.ndarray
            Mass flow between adjacent layers [kg/s], length n-1 (positive upward).
        outlet_water_flow : float
            Mass flow leaving the tank at the hot water outlet [kg/s].
        """
        n = self.number_of_layers
        # ------------------------------------------------------------------
        # Heat contributions
        # ------------------------------------------------------------------
        # Alpha term
        alpha_heat = (-internal_heat_exchange_coefficients[1:-1] * self.surface_cross_section / self.layer_height * 1e-3)
        # Beta term
        beta_heat = (-self.matrix_B
            + self.surface_cross_section / self.layer_height * (internal_heat_exchange_coefficients[1:] + internal_heat_exchange_coefficients[:-1])* 1e-3
            + self.convection_coefficient_losses * self.surface_losses_layer_vec * 1e-3
        ) 
        # Gamma term
        gamma_heat = (-internal_heat_exchange_coefficients[1:-1] * self.surface_cross_section / self.layer_height * 1e-3)
        # ------------------------------------------------------------------
        # Water-flow contributions
        # ------------------------------------------------------------------
        water_cp = WATER.cp
        # Initialization
        beta_water = np.zeros(n)
        gamma_water = np.zeros(n - 1)
        alpha_water = np.zeros(n - 1)
        for i, flow in enumerate(internal_water_flows):
            if flow > 0:
                # Flow from layer i+1 -> layer i
                # - layer i receives water from layer i+1
                # - layer i+1 loses water
                beta_water[i + 1] += flow * water_cp
                gamma_water[i] -= flow * water_cp
            elif flow < 0:
                # Flow from layer i -> layer i+1
                flow_abs = -flow
                beta_water[i] += flow_abs * water_cp
                alpha_water[i] -= flow_abs * water_cp
        # ------------------------------------------------------------------
        # External outlet
        # ------------------------------------------------------------------
        if outlet_water_flow > 0:
            outlet_node = self.hot_water_output_location.argmax()
            # Water leaving the tank carries enthalpy corresponding
            # to the temperature of the outlet node.
            beta_water[outlet_node] += outlet_water_flow * water_cp
        # ------------------------------------------------------------------
        # Assemble A
        # ------------------------------------------------------------------
        A = np.zeros((3, n), dtype=np.float32)
        A[0, 1:] = gamma_heat + gamma_water
        A[1, :] = beta_heat + beta_water
        A[2, :-1] = alpha_heat + alpha_water
        self.matrix_A = A
        
    def _create_C_vector(self, state: SimulationState, inlet_water_flow: float):
        """
        Build the C vector of the layer linear system: ambient loss terms, heat injected
        by the main/aux heat input ports (distributed over the heated layers) and the
        enthalpy carried in by the cold water inlet.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.
        inlet_water_flow : float
            Mass flow entering the tank at the cold water inlet [kg/s].

        Returns
        -------
        np.ndarray
            C vector of length number_of_layers.
        """
        ambient_temperature = self.T_amb if self.located_inside else state.environmental_data.temperature_ambient
        total_heat_from_main_heating_source = self.ports[self.main_heat_input_port_name].flows['heat']
        if self.aux_heat_input_port_name in self.ports.keys():
            total_heat_from_aux_heating_source = self.ports[self.aux_heat_input_port_name].flows['heat']
        else:
            total_heat_from_aux_heating_source = 0.0
        # Calculating useful vectors
        vector_cold_water_input = self.cold_water_input_location * inlet_water_flow * WATER.cp * self.ports[self.cold_water_input_port_name].T
        vector_heat_from_main_heating_source = total_heat_from_main_heating_source / self.main_heating_source_location.sum() * self.main_heating_source_location
        vector_heat_from_aux_heating_source = total_heat_from_aux_heating_source / self.aux_heating_source_location.sum() * self.aux_heating_source_location
        # Finally calculating the C vector
        C = -self.convection_coefficient_losses * self.surface_losses_layer_vec * ambient_temperature * 1e-3 - vector_heat_from_main_heating_source - vector_heat_from_aux_heating_source - vector_cold_water_input
        return C

    def set_inherited_port_values(self, state: SimulationState):
        """
        Propagate the layer temperatures to the ports: the hot water output port gets the
        temperature of the outlet layer [K], each heat input port gets the (maximum)
        temperature of its heating layer(s) [K].

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        dict
            {port_name: {'T': T_port [K]}} for each updated port.
        """
        output = {}
        
        # Propagazione temperatura per l'acqua in uscita
        if self.hot_water_output_port_name in self.ports.keys():
            T_port = self.T_layer[np.nonzero(self.hot_water_output_location==1)][0]
            self.ports[self.hot_water_output_port_name].T = T_port
            output[self.hot_water_output_port_name] = {'T': T_port}
            
        # Propagazione temperatura per le porte di calore
        for port_name in self.heat_input_port_names:
            if port_name in self.ports.keys():
                T_heating_port = self.T_layer[self.heating_source_locations[port_name]==1].max()
                self.ports[port_name].T = T_heating_port
                output[port_name] = {'T': T_heating_port}
                
        return output
        
    def initialize(self, ctx: InitContext):
        """
        Initialize the multi-layer state: T_layer set to T_0 [K] with a small decreasing
        gradient from top to bottom, zero water mass flow, and the matrices A and B built
        for the first step, then call the parent (HotWaterStorage) initializer.

        Parameters
        ----------
        ctx : InitContext
            Initialization context (ctx.state is the simulation state; its time_step [s]
            is used to build matrix_B).
        """
        state = ctx.state
        self.water_mass_flow_t = 0.0
        self.T_layer = self.T_layer = np.array([self.T_0 - 0.01 * x for x in range(self.number_of_layers)], dtype=np.float32)
        self.relative_temperature_layers_state = np.zeros(self.number_of_layers + 1, dtype=np.int16)
        internal_heat_exchange_coefficients = self._update_heat_transfer_coefficients()
        internal_water_flows, inlet_water_flow, outlet_water_flow = self._update_water_flows()
        self.matrix_B = np.array([-self.layer_mass * WATER.cp / state.time_step] * self.number_of_layers, dtype=np.float32)
        self._update_A_matrix(internal_heat_exchange_coefficients, internal_water_flows, outlet_water_flow)
        super().initialize(ctx)

    def _check_state(self, state, stage="unknown"):
        """
        Function that makes a "sanity check" before each simulation step. 
        This helps in an early identification of potential issues
        """
        Tmin = C2K(0)
        Tmax = C2K(100)

        if not np.all(np.isfinite(self.T_layer)):
            raise RuntimeError(
                f"{self.name}: non-finite temperature at "
                f"t={state.time}, step={state.time_id}, stage={stage}\n"
                f"T_layer={self.T_layer}"
            )

        if np.any(self.T_layer < Tmin) or np.any(self.T_layer > Tmax):
            raise RuntimeError(
                f"{self.name}: physically unreasonable temperature at "
                f"t={state.time}, step={state.time_id}, stage={stage}\n"
                f"T_layer={self.T_layer}"
            )

