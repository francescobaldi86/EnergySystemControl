from energy_system_control.components.base import ImplicitComponent
from energy_system_control.sim.state import SimulationState


class InstantaneousGasBoiler(ImplicitComponent):
    """
    Caldaia istantanea a gas (scaldabagno) che segue la domanda termica (introdotta per test_10: caldaia
    a GPL delle docce del rifugio).

    E' un componente implicito: non ha un controllore. Quando la porta termica conosce il calore richiesto
    (dalla HeatDemand collegata), la caldaia calcola il combustibile:
        chemical_energy [kW] = Q_utile / eta
        mass [kg/s]          = chemical_energy / LHV
    Con Q_utile = 10 kW ed eta = 0.85 consuma 15.3 g/min di GPL per ogni minuto di fiamma, come il modello
    della ricostruzione dei consumi della campagna 2026.

    SOSTITUISCE (solo per test_10) GasBoiler (other_heat_sources.py): GasBoiler e' un componente
    controllato on/off che eroga sempre la potenza massima e richiede un controllore che legga la domanda;
    con i sensori della libreria, che leggono il passo precedente, la caldaia risponderebbe con un minuto
    di ritardo a cicli che durano in media 3 minuti. Qui la caldaia eroga esattamente la potenza richiesta
    nello stesso passo, entro max_power.

    Porte:
        '<name>_heat_output_port' (heat): da collegare alla porta della HeatDemand;
        '<name>_fuel_input_port'  (fuel): da collegare alla porta di LPGSupply.

    Parameters
    ----------
    name : str
        Nome del componente.
    efficiency : float, optional
        Rendimento della caldaia sul PCI [-]. Defaults to 0.85.
    max_power : float, optional
        Potenza termica utile massima [kW]. Defaults to 10.0.
    default_LHV : float, optional
        PCI del combustibile [kJ/kg] se la porta non lo riceve. Defaults to 46055 (GPL).
    """

    def __init__(self, name: str, efficiency: float = 0.85, max_power: float = 10.0,
                 default_LHV: float = 46055.0):
        self.efficiency = efficiency
        self.max_power = max_power
        self.default_LHV = default_LHV
        self.heat_output_port_name = f'{name}_heat_output_port'
        self.fuel_input_port_name = f'{name}_fuel_input_port'
        super().__init__(name, {self.heat_output_port_name: 'heat', self.fuel_input_port_name: 'fuel'})

    def balance(self, state: SimulationState):
        heat_flow = self.ports[self.heat_output_port_name].flows['heat']
        if heat_flow is None:
            return False, []
        heat_output = -heat_flow                          # calore uscente dalla caldaia [kW]
        if heat_output < -1e-9:
            raise ValueError(f'{self.name}: la caldaia non puo\' assorbire calore ({heat_output:.3f} kW al tempo {state.time})')
        if heat_output > self.max_power + 1e-6:
            raise ValueError(f'{self.name}: richiesti {heat_output:.2f} kW, oltre la potenza massima di {self.max_power} kW (tempo {state.time})')

        fuel_port = self.ports[self.fuel_input_port_name]
        LHV = fuel_port.LHV if fuel_port.LHV else self.default_LHV
        chemical_power = max(0.0, heat_output) / self.efficiency
        fuel_port.flows['chemical_energy'] = chemical_power
        fuel_port.flows['mass'] = chemical_power / LHV
        return True, [self.fuel_input_port_name]
