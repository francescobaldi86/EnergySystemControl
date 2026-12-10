from energy_system_control.components.controlled_components.combustion_engine import InternalCombustionEngine
from energy_system_control.sim.state import SimulationState


class DieselGenerator(InternalCombustionEngine):
    """
    Gruppo elettrogeno diesel con consumo di combustibile lineare nella potenza (retta di Willans),
    introdotto per test_10 (rifugio in isola, generatore diesel da 30 kW).

    Consumo orario di gasolio:   F [l/h] = F0 + b * P_el        (P_el in kW)
    Rendimento elettrico:        eta = P_el / (F * rho * PCI / 3600)

    F0 e' il consumo a vuoto (il motore acceso consuma anche senza carico), b il consumo specifico
    marginale. Se F0 e b non sono assegnati vengono ricavati da due punti di rendimento:
        - (P_ref, eta_ref):  di default 5.46 kW e 0.21, carico medio e rendimento del generatore del
                             rifugio riportati nella tesi di S. Noldin (fattore di carico 18.2%);
        - (P_el_design, eta_full): di default 0.33 a pieno carico, valore tipico ipotizzato.
    Con i valori di default: F0 = 1.16 l/h, b = 0.266 l/kWh (circa 9.1 l/giorno sul 2025, contro 8.6 misurati).

    SOSTITUISCE (solo per test_10) due parti di InternalCombustionEngine, in combustion_engine.py:
        1. get_efficiency: InternalCombustionEngine usa la curva polinomiale adimensionalizzata del motore a
           biogas/GPL (massimo 18.5% ad alpha = 0.75). Per un gruppo diesel quella curva cala troppo a basso
           carico: al 18% di carico darebbe un rendimento dell'8%, cioe' circa 2.7 volte il gasolio misurato.
        2. step: con la retta di Willans il motore acceso consuma F0 anche a carico nullo, mentre
           InternalCombustionEngine calcola il combustibile come P_el / eta, che si annulla con P_el.
           Inoltre la porta 'fuel' (FuelPort) ha solo i layer 'mass' e 'chemical_energy': qui non si scrive
           il layer 'volume' (che InternalCombustionEngine aggiunge) e i litri si contano a parte.

    L'azione e' il fattore di carico alpha = P_el / P_el_design compreso tra 0 e 1. Il motore e' acceso
    se alpha > 0: un alpha molto piccolo rappresenta il motore acceso quasi a vuoto (consuma circa F0).

    Convenzione segni: flusso entrante (assorbito) = positivo, flusso uscente (erogato) = negativo.

    Parameters
    ----------
    name : str
        Nome del componente. La porta del combustibile e' '<name>_fuel_port', da collegare a DieselSupply.
    P_el_design : float
        Potenza elettrica nominale [kW].
    F0_l_h, b_l_kWh : float, optional
        Coefficienti della retta di Willans [l/h] e [l/kWh]. Se None si ricavano dai due punti di rendimento.
    P_ref, eta_ref : float, optional
        Punto di rendimento a carico parziale [kW], [-]. Defaults to 5.46 e 0.21.
    eta_full : float, optional
        Rendimento a pieno carico [-]. Defaults to 0.33.
    LHV : float, optional
        Potere calorifico inferiore del gasolio [kJ/kg]. Defaults to 42800.
    density_kg_l : float, optional
        Densita' del gasolio [kg/l]. Defaults to 0.835.
    """

    def __init__(self, name: str, P_el_design: float,
                 F0_l_h: float | None = None, b_l_kWh: float | None = None,
                 P_ref: float = 5.46, eta_ref: float = 0.21, eta_full: float = 0.33,
                 LHV: float = 42800.0, density_kg_l: float = 0.835):
        super().__init__(name=name, P_el_design=P_el_design, fuel='generic_fuel', polynomial_efficiency=False)
        self.LHV = LHV
        self.density_kg_l = density_kg_l
        self.kWh_per_litre = LHV * density_kg_l / 3600.0       # energia chimica di un litro [kWh/l]

        if F0_l_h is None or b_l_kWh is None:
            F_full = P_el_design / (eta_full * self.kWh_per_litre)     # [l/h] a pieno carico
            F_ref = P_ref / (eta_ref * self.kWh_per_litre)             # [l/h] al punto parziale
            b_l_kWh = (F_full - F_ref) / (P_el_design - P_ref)
            F0_l_h = F_ref - b_l_kWh * P_ref
        self.F0_l_h = F0_l_h
        self.b_l_kWh = b_l_kWh

        # grandezze dell'ultimo passo, utili per il post-processing
        self.last_fuel_l_h = 0.0
        self.last_fuel_power = 0.0

    def get_fuel_consumption_l_h(self, load_factor: float) -> float:
        """Consumo di gasolio [l/h] al fattore di carico dato (0 se il motore e' spento)."""
        if load_factor <= 0.0:
            return 0.0
        return self.F0_l_h + self.b_l_kWh * self.P_el_design * load_factor

    def get_efficiency(self, load_factor: float) -> float:
        """Rendimento elettrico [-] dalla retta di Willans."""
        fuel_l_h = self.get_fuel_consumption_l_h(load_factor)
        if fuel_l_h <= 0.0:
            return 0.0
        return self.P_el_design * load_factor / (fuel_l_h * self.kWh_per_litre)

    def step(self, state: SimulationState, action: float):
        if action is None:
            return
        if not (0.0 <= action <= 1.0):
            raise ValueError(
                f'The control input to the component {self.name} of type "DieselGenerator" '
                f'should be a load factor between 0.0 and 1.0. {action} was provided at time step {state.time}'
            )

        generated_power = self.P_el_design * action                       # [kW]
        fuel_l_h = self.get_fuel_consumption_l_h(action)                  # [l/h]
        fuel_power = fuel_l_h * self.kWh_per_litre                        # [kW] chimici

        self.ports[self.electric_port_name].flows['electricity'] = -generated_power
        fuel_port = self.ports[self.fuel_port_name]
        fuel_port.flows['chemical_energy'] = fuel_power
        fuel_port.flows['mass'] = fuel_l_h * self.density_kg_l / 3600.0   # [kg/s]

        self.last_fuel_l_h = fuel_l_h
        self.last_fuel_power = fuel_power
