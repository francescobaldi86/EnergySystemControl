from typing import List, Tuple
from energy_system_control.controllers.base import Controller
from energy_system_control.sim.state import SimulationState


class IslandSupervisorController(Controller):
    """
    Controllore dell'impianto in isola del rifugio (introdotto per test_10): comanda il caricatore della
    batteria e il generatore diesel, riproducendo la gestione reale descritta nella tesi di S. Noldin.

    Funzionamento reale riprodotto
    ------------------------------
    - Generatore spento ("modalita' Sunny Island"): il Sunny Island forma la rete e bilancia la barra AC
      con la batteria. Il fotovoltaico copre i carichi; il surplus carica la batteria; se la batteria non
      lo accetta (piena o al limite di carica) il SI riduce il fotovoltaico (frequency shift power control):
      quella parte finisce in IslandBalance come curtailment. Il deficit e' coperto dalla batteria, entro
      i limiti della batteria e la potenza del SI (P_SI_rated continua, P_SI_30min per al massimo 30 min).
    - Generatore acceso: i gestori lo avviano a mano, di norma due volte al giorno in coincidenza con forno
      e lavastoviglie (finestre generator_schedule), oppure quando la batteria e' scarica o serve piu'
      potenza di quella del SI. Quando il generatore e' acceso il SI stacca il fotovoltaico
      (disconnect_pv_on_generator=True): il generatore alimenta tutti i carichi e, attraverso il SI, carica
      la batteria al massimo che essa accetta. Il fotovoltaico staccato finisce in IslandBalance come
      curtailment. Con disconnect_pv_on_generator=False il fotovoltaico resta collegato (scenario di
      ottimizzazione proposto nella tesi, cap. 5.3).
    - Accensione di emergenza: SOC <= soc_start_emergency, oppure deficit che batteria e SI non possono
      coprire. Spegnimento: fuori dalle finestre, dopo il tempo minimo di accensione, quando la causa
      dell'emergenza e' rientrata (SOC >= soc_stop_emergency per un avvio da batteria scarica; deficit di
      nuovo coperto dal SI per un avvio da potenza).

    Correzioni rispetto ai controllori della libreria
    -------------------------------------------------
    SOSTITUISCE (solo per test_10) le seguenti parti di DualFuelEngineRuleBasedController
    (rule_based_dual_fuel.py) e di Controller (base.py):
        1. Ritardo dei sensori: le potenze di carichi e fotovoltaico si leggono con CurrentValueSensor
           (valore del passo corrente) invece che con ElectricPowerSensor (valore del passo precedente).
        2. Bilancio AC/DC: DualFuelEngineRuleBasedController assegna alla batteria FV + motore - domanda,
           sommando potenze lato DC e lato AC senza rendimenti. Qui il bilancio si fa sulla barra AC con i
           rendimenti dell'IslandInverter (inverter FV e Sunny Island) e la batteria riceve la potenza lato DC.
        3. Limiti della batteria: la potenza richiesta alla batteria e' gia' limitata con le stesse regole
           di LeadAcidBatteryCorrected (SOC minimo, derating in scarica, riduzione della carica sopra SOC_taper,
           energia disponibile nel passo), cosi' il controllore sa in anticipo se il deficit sara' coperto e
           puo' avviare il generatore nello stesso passo.
        4. Tempi minimi: Controller.check_time_elapsed_since_last_state_change tiene acceso il componente a un
           carico minimo fisso (minimum_load). Per un generatore che segue il carico quel valore non ha senso:
           qui i tempi minimi agiscono solo sullo stato acceso/spento e il carico si calcola dopo.

    Parameters
    ----------
    name : str
        Nome del controllore.
    battery_name : str
        Nome della batteria (LeadAcidBatteryCorrected): il controllore comanda '<battery_name>_charger'.
    generator_name : str
        Nome del DieselGenerator.
    inverter_name : str
        Nome dell'IslandInverter (rendimenti e limiti del Sunny Island).
    battery_soc_sensor : str
        Sensore dello stato di carica della batteria (SOCSensor).
    demand_sensors : list of str
        CurrentValueSensor delle utenze elettriche collegate alle porte AC.
    pv_sensors : list of str
        CurrentValueSensor dei campi fotovoltaici (potenza lato DC).
    generator_schedule : list of (float, float), optional
        Finestre giornaliere di accensione programmata del generatore, in ore locali [inizio, fine).
        Defaults to [(6.0, 8.0), (17.0, 19.0)].
    soc_start_emergency, soc_stop_emergency : float, optional
        Soglie di SOC per l'accensione e lo spegnimento di emergenza [-]. Defaults to 0.35 e 0.7.
    min_time_on_h, min_time_off_h : float, optional
        Tempi minimi di accensione e di spegnimento del generatore [h]. Defaults to 1.0 e 0.5.
    disconnect_pv_on_generator : bool, optional
        Stacco del fotovoltaico a generatore acceso, come nel rifugio. Defaults to True.
    idle_load_factor : float, optional
        Fattore di carico usato quando il generatore e' acceso ma non deve erogare potenza (solo con
        disconnect_pv_on_generator=False): rappresenta il funzionamento a vuoto. Defaults to 0.001.
    """

    def __init__(self, name: str,
                 battery_name: str,
                 generator_name: str,
                 inverter_name: str,
                 battery_soc_sensor: str,
                 demand_sensors: List[str],
                 pv_sensors: List[str],
                 generator_schedule: List[Tuple[float, float]] = ((6.0, 8.0), (17.0, 19.0)),
                 soc_start_emergency: float = 0.35,
                 soc_stop_emergency: float = 0.7,
                 min_time_on_h: float = 1.0,
                 min_time_off_h: float = 0.5,
                 disconnect_pv_on_generator: bool = True,
                 idle_load_factor: float = 0.001):

        self.battery_name = battery_name
        self.battery_charger_name = f'{battery_name}_charger'
        self.generator_name = generator_name
        self.inverter_name = inverter_name
        self.demand_keys = [f'demand_{i}' for i in range(len(demand_sensors))]
        self.pv_keys = [f'pv_{i}' for i in range(len(pv_sensors))]

        sensors = {key: s for key, s in zip(self.demand_keys, demand_sensors)}
        sensors.update({key: s for key, s in zip(self.pv_keys, pv_sensors)})
        sensors['battery_SOC'] = battery_soc_sensor

        # i tempi minimi NON vengono passati a Controller: sono gestiti qui (punto 4 della docstring)
        super().__init__(name=name,
                         controlled_components=[self.battery_charger_name, generator_name],
                         sensors=sensors)

        self.generator_schedule = [tuple(w) for w in generator_schedule]
        self.soc_start_emergency = soc_start_emergency
        self.soc_stop_emergency = soc_stop_emergency
        self.min_time_on_s = min_time_on_h * 3600.0
        self.min_time_off_s = min_time_off_h * 3600.0
        self.disconnect_pv_on_generator = disconnect_pv_on_generator
        self.idle_load_factor = idle_load_factor

    # ------------------------------------------------------------------ inizializzazione
    def initialize(self, ctx):
        super().initialize(ctx)
        components = ctx.environment.components
        self.battery = components[self.battery_name]
        self.generator = components[self.generator_name]
        self.inverter = components[self.inverter_name]
        self.eta_si = self.inverter.battery_inverter_efficiency
        self.eta_pv = self.inverter.pv_inverter_efficiency
        self.P_gen_design = self.generator.P_el_design

        start = ctx.state.simulation_start_datetime
        self.start_hour = start.hour + start.minute / 60.0 + start.second / 3600.0

        self.generator_on = False
        self.time_in_state_s = self.min_time_off_s     # all'inizio il generatore puo' partire subito
        self.emergency_cause = None                    # None, 'SOC basso' o 'potenza'
        self.si_overload_s = 0.0                       # tempo trascorso sopra P_SI_rated
        self.start_log = []                            # (ora dall'inizio [h], causa) di ogni avviamento

    # ------------------------------------------------------------------ limiti della batteria
    def _max_charge_dc(self, dt_h: float) -> float:
        """Potenza massima di carica lato DC [kW], con le regole di LeadAcidBatteryCorrected."""
        b = self.battery
        soc = b.battery_pack.SOC
        power_limit = b.get_maximum_charge_power() if hasattr(b, 'get_maximum_charge_power') \
            else b.charger.max_charging_power
        energy_limit = b.battery_capacity * max(0.0, 1.0 - soc) / (b.charger.efficiency_charge * dt_h)
        return max(0.0, min(power_limit, b.charger.max_charging_power, energy_limit))

    def _max_discharge_dc(self, dt_h: float) -> float:
        """Potenza massima di scarica lato DC [kW], con le regole di LeadAcidBattery."""
        b = self.battery
        soc = b.battery_pack.SOC
        if soc <= b.SOC_min:
            return 0.0
        energy_limit = b.battery_capacity * (soc - b.SOC_min) * b.charger.efficiency_discharge / dt_h
        power_limit = b.charger.max_discharging_power
        if soc < b.SOC_derate:
            power_limit *= (soc - b.SOC_min) / (b.SOC_derate - b.SOC_min)
        return max(0.0, min(power_limit, energy_limit))

    # ------------------------------------------------------------------ logica
    def _local_hour(self, state: SimulationState) -> float:
        return (self.start_hour + state.time / 3600.0) % 24.0

    def _in_schedule(self, hour: float) -> bool:
        return any(a <= hour < b for a, b in self.generator_schedule)

    def _compute_action(self, state: SimulationState, **kwargs):
        dt_s = state.time_step
        dt_h = dt_s / 3600.0

        load_ac = sum(self.obs[k] for k in self.demand_keys)              # [kW] carichi sulla barra AC
        pv_ac = sum(self.obs[k] for k in self.pv_keys) * self.eta_pv      # [kW] fotovoltaico sulla barra AC
        soc = self.obs['battery_SOC']
        in_window = self._in_schedule(self._local_hour(state))

        charge_dc_max = min(self._max_charge_dc(dt_h), self.inverter.P_SI_rated * self.eta_si)
        discharge_dc_max = self._max_discharge_dc(dt_h)
        p_si_now = self.inverter.P_SI_30min if self.si_overload_s < 1800.0 else self.inverter.P_SI_rated

        # il Sunny Island da solo riesce a coprire il deficit?
        deficit_ac = max(0.0, load_ac - pv_ac)
        si_feasible = deficit_ac <= min(p_si_now, discharge_dc_max * self.eta_si) + 1e-9

        # ---------------------------------------------- stato del generatore (acceso/spento)
        if not self.generator_on:
            cause = None
            if in_window:
                cause = 'programmato'
            elif soc <= self.soc_start_emergency:
                cause = 'SOC basso'
            elif not si_feasible:
                cause = 'potenza'
            if cause is not None and self.time_in_state_s >= self.min_time_off_s:
                self.generator_on = True
                self.time_in_state_s = 0.0
                self.emergency_cause = None if cause == 'programmato' else cause
                self.start_log.append((state.time / 3600.0, cause))
        else:
            # un'emergenza puo' nascere anche a generatore gia' acceso (es. fine finestra con batteria scarica)
            if self.emergency_cause is None and not in_window:
                if soc <= self.soc_start_emergency:
                    self.emergency_cause = 'SOC basso'
                elif not si_feasible:
                    self.emergency_cause = 'potenza'
            if self.emergency_cause == 'SOC basso':
                cause_cleared = soc >= self.soc_stop_emergency
            elif self.emergency_cause == 'potenza':
                cause_cleared = si_feasible and soc > self.soc_start_emergency
            else:
                cause_cleared = True
            want_off = (not in_window) and cause_cleared
            if want_off and self.time_in_state_s >= self.min_time_on_s:
                self.generator_on = False
                self.time_in_state_s = 0.0
                self.emergency_cause = None
        self.time_in_state_s += dt_s

        # ---------------------------------------------- potenze
        if self.generator_on:
            # il generatore alimenta i carichi e carica la batteria attraverso il Sunny Island
            charge_dc = charge_dc_max
            charge_ac = charge_dc / self.eta_si
            pv_used = 0.0 if self.disconnect_pv_on_generator else pv_ac
            p_gen = load_ac + charge_ac - pv_used
            if p_gen > self.P_gen_design:                       # prima si riduce la carica della batteria
                charge_ac = max(0.0, charge_ac - (p_gen - self.P_gen_design))
                charge_dc = charge_ac * self.eta_si
                p_gen = min(self.P_gen_design, load_ac + charge_ac - pv_used)
            generator_action = min(1.0, max(p_gen / self.P_gen_design, self.idle_load_factor))
            battery_action = charge_dc
            self.si_overload_s = 0.0
        else:
            generator_action = 0.0
            net_ac = pv_ac - load_ac
            if net_ac >= 0.0:                                   # surplus: carica, il resto viene tagliato
                battery_action = min(net_ac * self.eta_si, charge_dc_max)
                self.si_overload_s = 0.0
            else:                                               # deficit: scarica, il resto non e' servito
                p_si_ac = min(-net_ac, p_si_now, discharge_dc_max * self.eta_si)
                battery_action = -p_si_ac / self.eta_si
                self.si_overload_s = self.si_overload_s + dt_s if p_si_ac > self.inverter.P_SI_rated else 0.0

        return {self.battery_charger_name: battery_action, self.generator_name: generator_action}
