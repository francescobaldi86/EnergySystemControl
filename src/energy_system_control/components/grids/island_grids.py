from energy_system_control.components.base import Grid
from energy_system_control.components.grids.grids import GasGrid
from energy_system_control.sim.state import SimulationState


class DieselSupply(GasGrid):
    """
    Fornitura di gasolio (taniche/serbatoio) del gruppo elettrogeno del rifugio (introdotta per test_10).

    E' un'utenza di bilanciamento: fornisce al DieselGenerator tutto il gasolio che richiede e permette
    di contarne i kg dai risultati della porta '<name>_fuel_port' (layer 'mass'); i litri si ottengono
    dividendo per la densita'.

    SOSTITUISCE (solo per test_10) i valori fissi impostati da GasGrid.set_inherited_port_values in
    grids.py (LHV = 47000 kJ/kg, density = 0.7 kg/m3), che non corrispondono al gasolio:
        - LHV = 42800 kJ/kg;
        - density = 835 kg/m3 (0.835 kg/l, gasolio liquido).
    E' la stessa soluzione adottata per il GPL con LPGSupply (fuel_grids.py, test_9).

    Parameters
    ----------
    name : str
        Nome del componente.
    LHV : float, optional
        Potere calorifico inferiore del gasolio [kJ/kg]. Defaults to 42800.
    density : float, optional
        Densita' del gasolio [kg/m3]. Defaults to 835.
    """

    def __init__(self, name: str, LHV: float = 42800.0, density: float = 835.0):
        super().__init__(name, utility_type='fuel')
        self.LHV = LHV
        self.density = density

    def set_inherited_port_values(self, state: SimulationState):
        port = self.ports[self.port_name]
        port.T = state.environmental_data.temperature_ambient
        port.LHV = self.LHV
        port.density = self.density
        return {self.port_name: {'T': port.T, 'LHV': self.LHV, 'density': self.density}}


class IslandBalance(Grid):
    """
    Bilancio della barra AC di un impianto in isola (introdotto per test_10 al posto di ElectricityGrid).

    Il rifugio non e' collegato alla rete: questo componente NON rappresenta un'utenza reale, ma chiude il
    bilancio della barra AC dell'inverter e permette di contare le due situazioni in cui l'impianto in isola
    non riesce a bilanciare produzione e consumo:
        - flusso entrante POSITIVO = produzione che nessuno puo' assorbire: nel rifugio il Sunny Island
          la taglia (frequency shift power control con batteria piena, oppure stacco del fotovoltaico quando
          il generatore e' acceso). Si conta come fotovoltaico non prodotto (curtailment).
        - flusso entrante NEGATIVO = domanda che nessuno puo' coprire: energia non servita. In un impianto
          ben gestito deve restare nulla o quasi; se compare, indica che il controllore avvia il generatore
          troppo tardi o che la batteria / il Sunny Island sono sottodimensionati.

    Va collegato alla porta '<inverter>_grid_input_port' dell'IslandInverter.
    """

    def __init__(self, name: str):
        super().__init__(name, 'electricity')
