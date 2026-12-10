from energy_system_control.components.base import Bus, CompositeComponent
from energy_system_control.components.composite_components.inverters import Inverter, FixedEfficiencyInverterConverter


class IslandInverter(Inverter):
    """
    Sistema di inverter di un impianto in isola accoppiato in corrente alternata (introdotto per test_10:
    Sunny Island + inverter fotovoltaico del rifugio).

    Funzionamento descritto nella tesi di S. Noldin: il Sunny Island (SI) forma la rete monofase a 230 V e
    50 Hz e mantiene il bilancio della barra AC con la batteria (P_rinnovabili + P_batteria = P_carichi);
    l'inverter fotovoltaico vede la rete del SI come una rete pubblica e vi immette la produzione. Quindi:
        - fotovoltaico -> inverter FV (DC/AC, rendimento pv_inverter_efficiency) -> barra AC;
        - batteria <-> Sunny Island (bidirezionale, rendimento battery_inverter_efficiency) <-> barra AC;
        - generatore e utenze direttamente sulla barra AC.

    SOSTITUISCE (solo per test_10) la topologia di Inverter (inverters.py), che e' accoppiato in corrente
    continua: fotovoltaico e batteria sullo stesso bus DC e un solo convertitore verso la barra AC. Con
    Inverter il fotovoltaico caricherebbe la batteria senza alcuna conversione e il rendimento sarebbe lo
    stesso per tutti i percorsi. Qui ogni percorso ha le sue conversioni:
        FV -> utenze:          eta_FV                    (0.96)
        FV -> batteria:        eta_FV * eta_SI           (0.96 * 0.95)
        batteria -> utenze:    eta_SI                    (0.95)
        generatore -> batteria: eta_SI                   (0.95)

    I nomi delle porte esterne sono gli stessi di Inverter, quindi i collegamenti nello script di
    simulazione non cambiano rispetto a test_9:
        '<name>_PV_input_port_<i>', '<name>_ESS_port', '<name>_engine_port',
        '<name>_grid_input_port' (in isola va collegata a IslandBalance), '<name>_AC_output_port_<i>'.

    I limiti di potenza del Sunny Island non sono imposti dai convertitori (componenti impliciti senza
    controllore) ma sono letti dal controllore dell'isola (IslandSupervisorController), che ne tiene conto
    quando decide la potenza della batteria e l'avvio del generatore.

    Parameters
    ----------
    name : str
        Nome del componente.
    battery_inverter_efficiency : float, optional
        Rendimento del Sunny Island, in entrambi i versi [-]. Defaults to 0.95 (massimo 95.8%, SMA SI 8.0H).
    pv_inverter_efficiency : float, optional
        Rendimento dell'inverter fotovoltaico [-]. Defaults to 0.96 (rendimento europeo Fronius Primo).
    P_SI_rated : float, optional
        Potenza continua del Sunny Island a 25 gradi C [kW]. Defaults to 6.0 (SI 8.0H).
    P_SI_30min : float, optional
        Potenza del Sunny Island per 30 minuti a 25 gradi C [kW]. Defaults to 8.0 (SI 8.0H).
    number_of_ac_output_ports, number_of_pv_input_ports : int, optional
        Numero di porte per le utenze e per i campi fotovoltaici. Defaults to 1.
    """

    def __init__(self, name: str,
                 battery_inverter_efficiency: float = 0.95,
                 pv_inverter_efficiency: float = 0.96,
                 P_SI_rated: float = 6.0,
                 P_SI_30min: float = 8.0,
                 number_of_ac_output_ports: int = 1,
                 number_of_pv_input_ports: int = 1):
        CompositeComponent.__init__(self, name, {})
        self.battery_inverter_efficiency = battery_inverter_efficiency
        self.pv_inverter_efficiency = pv_inverter_efficiency
        self.P_SI_rated = P_SI_rated
        self.P_SI_30min = P_SI_30min

        # porte esterne: stessi nomi di Inverter
        self.PV_port_names = [f'{name}_PV_input_port_{i}' for i in range(number_of_pv_input_ports)]
        self.AC_output_port_names = [f'{name}_AC_output_port_{i}' for i in range(number_of_ac_output_ports)]
        self.grid_port_name = f'{name}_grid_input_port'
        self.ESS_port_name = f'{name}_ESS_port'
        self.engine_port_name = f'{name}_engine_port'

        # bus DC della batteria (lato DC del Sunny Island)
        self.dc_bus = Bus(name=f'{name}_dc_bus',
                          ports_info={self.ESS_port_name: 'electricity',
                                      f'{name}_dc_bus_internal_port': 'electricity'})

        # bus DC del fotovoltaico (lato DC dell'inverter FV)
        pv_bus_ports_info = {f'{name}_pv_bus_internal_port': 'electricity'}
        for pv_port in self.PV_port_names:
            pv_bus_ports_info[pv_port] = 'electricity'
        self.pv_bus = Bus(name=f'{name}_pv_bus', ports_info=pv_bus_ports_info)

        # barra AC: rete del Sunny Island
        ac_bus_ports_info = {self.grid_port_name: 'electricity',
                             self.engine_port_name: 'electricity',
                             f'{name}_ac_bus_internal_port': 'electricity',
                             f'{name}_ac_bus_pv_port': 'electricity'}
        for port_name in self.AC_output_port_names:
            ac_bus_ports_info[port_name] = 'electricity'
        self.ac_bus = Bus(name=f'{name}_ac_bus', ports_info=ac_bus_ports_info)

        # Sunny Island (stesso nome interno del convertitore di Inverter) e inverter fotovoltaico
        self.converter = FixedEfficiencyInverterConverter(name=f'{name}_inverter',
                                                          design_efficiency=battery_inverter_efficiency)
        self.pv_converter = FixedEfficiencyInverterConverter(name=f'{name}_pv_inverter',
                                                             design_efficiency=pv_inverter_efficiency)

    def get_internal_components(self):
        return {f'{self.name}_dc_bus': self.dc_bus,
                f'{self.name}_pv_bus': self.pv_bus,
                f'{self.name}_ac_bus': self.ac_bus,
                f'{self.name}_inverter': self.converter,
                f'{self.name}_pv_inverter': self.pv_converter}

    def get_internal_connections(self):
        return [(f'{self.name}_dc_bus_internal_port', f'{self.name}_inverter_dc_port'),
                (f'{self.name}_ac_bus_internal_port', f'{self.name}_inverter_ac_port'),
                (f'{self.name}_pv_bus_internal_port', f'{self.name}_pv_inverter_dc_port'),
                (f'{self.name}_ac_bus_pv_port', f'{self.name}_pv_inverter_ac_port')]
