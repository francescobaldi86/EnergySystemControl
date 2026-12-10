from energy_system_control.components.explicit_components.demands import TimeSeriesDemand
from energy_system_control.core.base_classes import TimeSeriesData
from energy_system_control.sim.state import SimulationState


class FuelDemand(TimeSeriesDemand):
    """
    Utenza a combustibile con profilo imposto di potenza chimica (introdotta per test_10: fornelli a GPL
    della cucina del rifugio).

    Il profilo (CSV 'Time;Power [W]', potenza chimica del GPL, da prepara_profili_gpl.py) viene letto con
    from_csv(..., var_type='power', var_unit='W'). Ad ogni passo:
        chemical_energy [kW]  = valore del profilo
        mass [kg/s]           = chemical_energy / LHV
    con LHV ricevuto dalla porta collegata (LPGSupply, 46055 kJ/kg). Se la porta non ha LHV si usa
    default_LHV.

    La libreria ha gia' ElectricityDemand e HotWaterDemand, ma nessuna utenza a combustibile: questa classe
    e' nuova e non sostituisce parti esistenti.

    La porta e' '<name>_fuel_port', da collegare a '<LPGSupply>_fuel_port'.
    """

    demand_type = "fuel"

    def __init__(self, name: str, ts_data: TimeSeriesData, rescale_factor: float = 1.0,
                 default_LHV: float = 46055.0, **kwargs):
        self.default_LHV = default_LHV
        super().__init__(name=name, ts_data=ts_data, rescale_factor=rescale_factor, **kwargs)

    def step(self, state: SimulationState, action=None):
        chemical_power = self.ts.data[state.time_id]                  # [kW]
        port = self.ports[self.port_name]
        LHV = port.LHV if port.LHV else self.default_LHV              # [kJ/kg]
        port.flows['chemical_energy'] = chemical_power
        port.flows['mass'] = chemical_power / LHV


class HeatDemand(TimeSeriesDemand):
    """
    Utenza termica con profilo imposto di potenza termica utile (introdotta per test_10: acqua calda
    sanitaria delle docce, prodotta dalla caldaia istantanea a GPL).

    Il profilo (CSV 'Time;Power [W]', potenza utile ACS = 10 kW nei minuti di fiamma, da
    prepara_profili_gpl.py) viene letto con from_csv(..., var_type='power', var_unit='W').
    Ad ogni passo la porta 'heat' riceve la potenza richiesta (flusso entrante positivo).

    Diversamente da HotWaterDemand (demands.py), che lavora con portata e temperatura dell'acqua su un
    accumulo, qui la domanda e' gia' espressa in potenza utile, come nella ricostruzione dei consumi della
    campagna 2026: serve per una caldaia istantanea senza accumulo. E' una classe nuova e non sostituisce
    parti esistenti.

    La porta e' '<name>_heat_port', da collegare alla porta termica della caldaia (InstantaneousGasBoiler).
    """

    demand_type = "heat"

    def __init__(self, name: str, ts_data: TimeSeriesData, rescale_factor: float = 1.0, **kwargs):
        super().__init__(name=name, ts_data=ts_data, rescale_factor=rescale_factor, **kwargs)

    def step(self, state: SimulationState, action=None):
        self.ports[self.port_name].flows['heat'] = self.ts.data[state.time_id]     # [kW]
