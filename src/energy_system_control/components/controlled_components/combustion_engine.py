"""
Controlled combustion engine component.

Provides:
- InternalCombustionEngine: controllable engine converting fuel chemical power into electricity.
"""
from energy_system_control.components.base import ControlledComponent
from energy_system_control.sim.state import SimulationState
from energy_system_control.helpers import FuelType

class InternalCombustionEngine(ControlledComponent):
    """
    Controllable internal combustion engine converting fuel chemical power into electricity.

    The control action is the electric load factor alpha = P_el / P_el_design, between
    0.0 and 1.0 `-`. The electric power output is P_el = alpha * P_el_design `kW` and the
    fuel chemical power input is P_fuel = P_el / eta_el(alpha) `kW`, where the electrical
    efficiency eta_el is either the constant ``efficiency_el`` or a quadratic polynomial
    in the load factor, eta_el(alpha) = -0.3167 * alpha^2 + 0.4752 * alpha + 0.0064 `-`.

    Ports: an electricity port (``<name>_electricity_port``) and a fuel port
    (``<name>_<fuel>_port``). Sign convention: a flow is positive when it enters the
    component and negative when it leaves it, so the electricity flow is negative (power
    generated) while the fuel flows are positive (fuel consumed). The fuel port carries
    the chemical power `kW` plus the equivalent mass flow `kg/s` and volume flow `m^3/s`,
    obtained with the LHV `kJ/kg` and density [kg/m^3] propagated on the port (e.g. by a
    BiogasStorage): mass = P_fuel / LHV, volume = mass / density.
    """
    def __init__(self, name: str, P_el_design: float, efficiency_el: float | None = None, 
                 fuel: FuelType | None = None, polynomial_efficiency: bool = True):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        P_el_design : float
            Design (nominal) electric power output `kW`.
        efficiency_el : float, optional
            Constant electrical efficiency `-`, used only when ``polynomial_efficiency``
            is False. Defaults to None (quadratic polynomial efficiency is used).
        fuel : FuelType, optional
            Fuel feeding the engine: 'biogas' or 'generic_fuel' (the latter is internally
            remapped to the generic 'fuel' port type); sets the type of the fuel port.
            Defaults to None (in practice a valid fuel type must be provided, otherwise
            port creation fails).
        polynomial_efficiency : bool, optional
            If True, the electrical efficiency follows the quadratic polynomial in the
            load factor; if False, the constant ``efficiency_el`` is used.
            Defaults to True.
        """
        self.P_el_design = P_el_design
        self.efficiency_el = efficiency_el
        self.polynomial_efficiency = polynomial_efficiency

        # Riconoscimento del fuel (corretto l'operatore 'is' in '==')
        if fuel == 'generic_fuel':
            fuel = 'fuel'
        
        # definizione delle porte
        self.electric_port_name = f'{name}_electricity_port'
        self.fuel_port_name = f'{name}_{fuel}_port'
        
        # registrazione delle porte
        super().__init__(name=name,
                         ports_info={self.electric_port_name: 'electricity', self.fuel_port_name: fuel})

    def create_ports(self):
        """Create and return the ports of the component (electricity and fuel)."""
        ports = super().create_ports()
        return ports

    def get_efficiency(self, load_factor: float) -> float:
        """
        Electrical efficiency of the engine as a function of the load factor.

        The parameter load_factor is the ratio (P_el / P_el_design) and is between 0.0
        and 1.0. If ``polynomial_efficiency`` is True (or ``efficiency_el`` is None), the
        efficiency follows the quadratic polynomial
        eta = -0.3167 * load_factor^2 + 0.4752 * load_factor + 0.0064;
        otherwise the constant ``efficiency_el`` is returned. A non-positive load
        factor gives zero efficiency.

        Parameters
        ----------
        load_factor : float
            Load factor alpha = P_el / P_el_design `-`, between 0.0 and 1.0.

        Returns
        -------
        float
            Electrical efficiency `-`.
        """
        if load_factor <= 0.0:
            return 0.0

        if not self.polynomial_efficiency and self.efficiency_el is not None:
            return self.efficiency_el

        eta = -0.3167 * (load_factor ** 2) + 0.4752 * load_factor + 0.0064
        return eta

    def step(self, state: SimulationState, action: float):
        '''
        Compute the port flows for the current time step.

        Sign convention: a flow entering (absorbed by) the component is positive, a flow
        leaving (delivered by) the component is negative. The electricity flow is set to
        -P_el_design * action `kW` (power generated, hence negative) and the fuel flows
        (chemical power `kW`, mass `kg/s`, volume `m^3/s`) to the consumed fuel.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (its time is used in the error message).
        action : float
            Control input: the electric load factor alpha in [0.0, 1.0] (dimensionless), i.e. the
            fraction of the design electric power to generate.

        Raises
        ------
        ValueError
            If ``action`` is not between 0.0 and 1.0.
        '''
        if action is None:
            return

        # Sblocco per il controllo continuo: l'azione coincide con il fattore di carico
        if not (0.0 <= action <= 1.0):
            raise ValueError(
                f'The control input to the component {self.name} of type "InternalCombustionEngine" '
                f'should be a load factor between 0.0 and 1.0. {action} was provided at time step {state.time}'
            )

        generated_power = self.P_el_design * action

        if generated_power > 0.0:
            # L'action rappresenta esattamente il load_factor (alfa)
            current_efficiency = self.get_efficiency(action)
            fuel_consumed = generated_power / current_efficiency
        else:
            fuel_consumed = 0.0
        
        # calcolo elettricità prodotta
        self.ports[self.electric_port_name].flows['electricity'] = -generated_power
        # calcolo combustibile consumato (espresso come potenza chimica entrante)
        self.ports[self.fuel_port_name].flows['chemical_energy'] = fuel_consumed
        self.ports[self.fuel_port_name].flows['mass'] = fuel_consumed / self.ports[self.fuel_port_name].LHV
        self.ports[self.fuel_port_name].flows['volume'] = self.ports[self.fuel_port_name].flows['mass'] / self.ports[self.fuel_port_name].density