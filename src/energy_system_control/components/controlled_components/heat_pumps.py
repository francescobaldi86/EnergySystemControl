"""
Controlled heat pump components.

Provides:
- HeatPump: base class for on/off electric heat pumps.
- HeatPumpConstantEfficiency: heat pump with constant COP and constant heat output.
- HeatPumpLorentzEfficiency: heat pump with constant Lorentz (second-law) efficiency.
"""
from energy_system_control.components.controlled_components.base import HeatSource
from energy_system_control.helpers import OnOffComponentError, C2K
from energy_system_control.sim.state import SimulationState
from abc import abstractmethod

class HeatPump(HeatSource):
    """
    On/off heat pump moving heat from an ambient source (air) to a heat sink (e.g. a hot
    water storage), driven by electricity.

    Base class for heat pumps: subclasses implement ``get_heat_output`` and
    ``get_efficiency``. The control action is binary (1.0 = on, 0.0 = off). When on, the
    heat pump delivers the heat output Q_dot [kW] through the heat output port
    ``<name>_heat_output_port`` (flow negative, i.e. leaving the component) and draws the
    electric power P_el = Q_dot / COP [kW] through the input port
    ``<name>_electricity_input_port`` (flow positive, i.e. entering the component), where
    COP [-] is the coefficient of performance returned by ``get_efficiency``.
    """
    def __init__(self, name: str, Qdot_design: float, COP_design: float):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        Qdot_design : float
            Design heat output [kW] of the heat pump.
        COP_design : float
            Design coefficient of performance [-] (heat output over electric power input
            at design conditions).
        """
        super().__init__(name = name, source_type='electricity')
        self.Qdot_design = Qdot_design
        self.COP_design = COP_design

    @property
    def COP(self): 
        """Coefficient of performance [-] of the heat pump (heat output over electric power input), via ``get_efficiency``."""
        return self.get_efficiency()
    
    def step(self, state: SimulationState, action):
        """
        Run one time step: check the on/off action and apply it via the HeatSource step,
        which scales the heat output and the power input by the action.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (the ambient temperature and the heat output port
            temperature drive the off-design COP in the subclasses).
        action : float
            Control input, either 1.0 (heat pump on) or 0.0 (off) [-].

        Raises
        ------
        OnOffComponentError
            If ``action`` is not exactly 0.0 or 1.0.
        """
        if action not in {0.0, 1.0}:
            raise OnOffComponentError(f'The control input to the component {self.name} of type "HeatPumpConstantEfficiency" should be either 1 or 0. {action} was provided at time step {state.time}')
        return super().step(state, action)


class HeatPumpConstantEfficiency(HeatPump):
    """
    Heat pump with constant heat output and constant COP, independent of the operating
    conditions (ambient and heat sink temperatures).

    When on, it delivers the constant heat output ``Qdot_design`` [kW] and draws the
    electric power Qdot_design / COP_design [kW].
    """
    def __init__(self, name: str, Qdot_design: float, COP_design: float):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        Qdot_design : float
            Constant heat output [kW] delivered when the heat pump is on.
        COP_design : float
            Constant coefficient of performance [-]; the electric power input when on is
            Qdot_design / COP_design [kW].
        """
        super().__init__(name = name, Qdot_design = Qdot_design, COP_design = COP_design)

    def get_efficiency(self, state:SimulationState):
        """Return the constant COP [-] (``COP_design``), independent of the state."""
        return self.COP_design
    
    def get_heat_output(self, state: SimulationState):
        """Return the constant heat output [kW] (``Qdot_design``), independent of the state."""
        return self.Qdot_design

    
class HeatPumpLorentzEfficiency(HeatPump):
    """
    Heat pump with a constant Lorentz (second-law) efficiency eta_lorentz [-].

    At off-design conditions, with T_air the ambient air temperature [K] and T_water the
    heat output port (water side) temperature [K], the COP is
    COP(T_air, T_water) = eta_lorentz * COP_Carnot(T_air, T_water), where the Carnot COP
    includes the heat-exchanger temperature pinches:
    COP_Carnot = (T_water + dT_water) / (T_water - T_air + dT_air + dT_water).
    The electric power input is W_dot = Q_dot / COP [kW]. The heat output is constant
    (``Qdot_design`` [kW]) unless ``heat_capacity_loss`` is non-zero, in which case it
    decreases linearly with the (T_water - T_air) difference above the design value.
    """
    COP_design: float
    eta_lorentz: float
    Wdot_design: float
    dT_air: float
    dT_water: float
    T_air_design: float
    T_water_design: float
    heat_capacity_loss: float
    def __init__(self, name, Qdot_design: float, Wdot_design: float | None = None, COP_design: float | None = None, eta_lorentz: float | None = None, T_air_design: float = 7, T_water_design: float = 40, dT_air : float = 5.0, dT_water: float = 5.0, heat_capacity_loss: float = 0.0):
        """
        Model of heat pump based on a constant second-law (Lorentz) efficiency. Example reference is Walden, Jasper VM, and Roger Padullés. "An analytical solution to optimal heat pump integration." Energy Conversion and Management 320 (2024): 118983.
        Note that the assumption is that of a constant heat output, while the power input varies with the COP.

        At off-design conditions the COP is COP(T_air, T_water) = eta_lorentz * COP_Carnot(T_air, T_water), with temperatures in [K] and
        COP_Carnot(T_air, T_water) = (T_water + dT_water) / (T_water - T_air + dT_air + dT_water),
        where T_air is the ambient air temperature and T_water the temperature of the heat output port (water side).
        The electric power input is W_dot = Q_dot / COP [kW].

        Exactly one of Wdot_design, COP_design and eta_lorentz must be provided; the other two are derived at the design point.

        Parameters
        ----------
        name : str
            Name of the component.
        Qdot_design : float
            Design heat output [kW] of the heat pump.
        Wdot_design : float, optional
            The electric power input [kW] in design conditions. Defaults to None.
        COP_design : float, optional
            The value of the COP of the heat pump [-] in design conditions. Defaults to None.
        eta_lorentz : float, optional
            The constant value of the Lorentz efficiency [-] of the heat pump, defined as eta_lorentz = COP / COP_Carnot. Defaults to None.
        T_air_design : float, optional
            The value of the ambient air temperature [°C] at which design conditions are calculated, converted to kelvin via C2K. Defaults to 7 °C according to EU regulation 814/2013.
        T_water_design : float, optional
            The value of the storage temperature [°C] at which design conditions are calculated, converted to kelvin via C2K. Defaults to 40 °C.
        dT_air : float, optional
            Temperature difference [K] between the temperature of the ambient air and the evaporation temperature. Defaults to 5.0 K.
        dT_water : float, optional
            Temperature difference [K] between the temperature of the water in the storage and the condensation temperature. Defaults to 5.0 K.
        heat_capacity_loss : float, optional
            Fraction of the design heat output lost for every additional K of the (T_water - T_air) difference with respect to the design value [K^-1]. Defaults to 0.0 (constant thermal power output).

        Raises
        ------
        ValueError
            If none or more than one of Wdot_design, COP_design, eta_lorentz is provided.
        """
        self.dT_air = dT_air
        self.dT_water = dT_water
        self.heat_capacity_loss = heat_capacity_loss
        self.T_air_design = C2K(T_air_design)
        self.T_water_design = C2K(T_water_design)
        provided = (Wdot_design is not None) + (COP_design is not None) + (eta_lorentz is not None)
        if provided == 1:
            pass
        elif provided == 0:
            raise ValueError('Exactly one between Wdot_design, COP_design and eta_lorentz must be provided, while you specified none of the three')
        else:
            raise ValueError('Exactly one between Wdot_design, COP_design and eta_lorentz must be provided, while you specified more than one')
        if Wdot_design:
            self.Wdot_design = Wdot_design
            self.COP_design = Qdot_design / self.Wdot_design
            self.eta_lorentz = self.COP_design * self.calculate_Carnot_COP(self.T_air_design, self.T_water_design)
        elif COP_design:
            self.COP_design = COP_design
            self.Wdot_design = Qdot_design / self.COP_design
            self.eta_lorentz = self.COP_design / self.calculate_Carnot_COP(self.T_air_design, self.T_water_design)
        elif eta_lorentz:
            self.eta_lorentz = eta_lorentz
            self.COP_design = self.eta_lorentz * self.calculate_Carnot_COP(self.T_air_design, self.T_water_design)
            self.Wdot_design = Qdot_design / self.COP_design
        self.Qdot_design = self.Wdot_design * self.COP_design
        super().__init__(name = name, Qdot_design = self.Qdot_design, COP_design = self.COP_design)

    def calculate_Carnot_COP(self, T_air, T_water):
        """
        Carnot COP including the heat-exchanger temperature pinches:
        COP_Carnot = (T_water + dT_water) / (T_water - T_air + dT_air + dT_water).

        Parameters
        ----------
        T_air : float
            Temperature of the cold source (ambient air) [K].
        T_water : float
            Temperature of the hot sink (water side of the condenser) [K].

        Returns
        -------
        float
            Carnot COP [-].
        """
        return (T_water + self.dT_water) / (T_water - T_air + self.dT_air + self.dT_water)
    
    def get_heat_output(self, state: SimulationState):
        """
        Heat output [kW] at the current operating conditions, computed from the ambient
        temperature [K] in ``state.environmental_data.temperature_ambient`` and the heat
        output port temperature [K].
        """
        return self._get_heat_output(state.environmental_data.temperature_ambient, self.ports[self.heat_output_port_name].T)

    def _get_heat_output(self, T_air, T_water):
        """
        Heat output [kW] for given source and sink temperatures [K]: the constant
        ``Qdot_design``, or ``Qdot_design * (1 - heat_capacity_loss * ((T_water - T_air) - (T_water_design - T_air_design)))``
        when ``heat_capacity_loss`` != 0.
        """
        if self.heat_capacity_loss != 0.0:
            return self.Qdot_design * (1 - self.heat_capacity_loss * ((T_water - T_air) - (self.T_water_design - self.T_air_design)))
        else:
            return self.Qdot_design
        
    def get_efficiency(self, state: SimulationState):
        """
        COP [-] at the current operating conditions, computed from the ambient temperature
        [K] in ``state.environmental_data.temperature_ambient`` and the heat output port
        temperature [K].
        """
        return self._get_efficiency(state.environmental_data.temperature_ambient, self.ports[self.heat_output_port_name].T)
    
    def _get_efficiency(self, T_air, T_water):
        """COP [-] for given source and sink temperatures [K]: eta_lorentz * calculate_Carnot_COP(T_air, T_water)."""
        return self.eta_lorentz * self.calculate_Carnot_COP(T_air, T_water)