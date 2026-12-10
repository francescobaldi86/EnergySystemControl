from energy_system_control.sensors.sensors import Sensor


class CurrentValueSensor(Sensor):
    """
    Sensore che legge il valore del passo corrente di un componente a profilo imposto (introdotto per
    test_10): utenze da serie temporale (ElectricityDemand, FuelDemand, HeatDemand, ...) e pannelli
    fotovoltaici (PVpanel e sottoclassi).

    SOSTITUISCE (solo per test_10) PowerSensor / ElectricPowerSensor (sensors.py) per le grandezze che
    servono al controllore dell'isola. Il simulatore misura i sensori all'inizio del passo, quando le porte
    contengono ancora i flussi del passo precedente: PowerSensor restituisce quindi la potenza di un minuto
    prima (e 0 al primo passo). Con il rifugio collegato alla rete (test_9) l'errore finiva nella rete senza
    che si vedesse; in isola a ogni gradino di carico (forno, lavastoviglie, docce) comparirebbero energia
    non servita o fotovoltaico tagliato che nella realta' non ci sono, perche' il Sunny Island bilancia la
    barra istantaneamente.

    Per i componenti a profilo imposto il valore del passo corrente e' gia' noto (e' nella serie temporale
    ricampionata), quindi il sensore lo legge direttamente da component.ts.data[time_id]. Il valore e' in kW
    e positivo sia per le utenze sia per i produttori.

    Parameters
    ----------
    name : str
        Nome del sensore.
    component_name : str
        Nome del componente da leggere (deve avere l'attributo 'ts' con la serie ricampionata).
    scale_factor : float, optional
        Fattore moltiplicativo. Defaults to 1.0.
    """

    def __init__(self, name: str, component_name: str, scale_factor: float = 1.0):
        super().__init__(name)
        self.component_name = component_name
        self.scale_factor = scale_factor

    def measure(self, environment, state):
        component = environment.components[self.component_name]
        ts = getattr(component, 'ts', None)
        if ts is None or ts.data is None:
            raise AttributeError(f'Il sensore {self.name} richiede un componente a profilo imposto: '
                                 f'{self.component_name} non ha una serie temporale ricampionata')
        self.current_measurement = float(ts.data[state.time_id]) * self.scale_factor
        return self.current_measurement
