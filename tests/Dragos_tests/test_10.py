import energy_system_control as esc
import os
import pandas as pd
from datetime import datetime

# Classi introdotte per test_10 (file nuovi: il resto della libreria non e' stato modificato)
from energy_system_control.components.explicit_components.pv_panels_local_time import PVpanelFromPVGISLocalTime
from energy_system_control.components.composite_components.island_inverter import IslandInverter
from energy_system_control.components.controlled_components.diesel_generator import DieselGenerator
from energy_system_control.components.grids.island_grids import DieselSupply, IslandBalance
from energy_system_control.components.explicit_components.gpl_demands import FuelDemand, HeatDemand
from energy_system_control.components.implicit_components.instantaneous_gas_boiler import InstantaneousGasBoiler
from energy_system_control.sensors.current_value_sensors import CurrentValueSensor
from energy_system_control.controllers.rule_based_island import IslandSupervisorController
# Classi introdotte per test_9 e riutilizzate
from energy_system_control.components.composite_components.lead_acid_battery_corrected import LeadAcidBatteryCorrected
from energy_system_control.components.grids.fuel_grids import LPGSupply

__HERE__ = os.path.dirname(os.path.realpath(__file__))
__TEST__ = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
__PLAYGROUND__ = os.path.join(__TEST__, 'PLAYGROUND', 'Dragos')
__SUPPORTO__ = os.path.join(__TEST__, 'PLAYGROUND', '04_Supporto_test_10')   # profili GPL di prepara_profili_gpl.py

P_GEN = 30.0            # potenza nominale del generatore diesel [kW]
DIESEL_KG_L = 0.835     # densita' del gasolio [kg/l]


def test_10():
    # Stato di fatto del rifugio Settimo Alpini (digital twin), impianto IN ISOLA:
    # - fotovoltaico est/ovest (2 x 3.6 kWp) con orari PVGIS portati all'ora locale (CEST);
    # - inverter accoppiati in AC: inverter FV + Sunny Island (SI 8.0H) con batteria al piombo
    #   BAE Secura PVV Solar 6 PVV 420 (24 celle, 48 V, 364 Ah C10 = 17.47 kWh);
    # - generatore diesel da 30 kW con consumo a retta di Willans, avviato in due finestre al giorno
    #   (forno e lavastoviglie) o in emergenza; a generatore acceso il fotovoltaico viene staccato;
    # - nessuna rete: IslandBalance conta il fotovoltaico tagliato e l'eventuale energia non servita;
    # - GPL: caldaia istantanea per le docce e fornelli della cucina, dai dati della campagna 2026.
    # Esclusi: legna (cucina a legna, accumulo ACS, stufe) e turbina idroelettrica (senza dati).
    # Tutti i profili sono in ora locale (CEST).
    components = [
        IslandBalance(name='island_balance'),
        PVpanelFromPVGISLocalTime(name='pv_panels_est', installed_power=3.6, latitude=46.216, longitude=12.215, tilt=30, azimuth=-90, years=[2023]),   # falda est
        PVpanelFromPVGISLocalTime(name='pv_panels_ovest', installed_power=3.6, latitude=46.216, longitude=12.215, tilt=30, azimuth=90, years=[2023]),  # falda ovest
        IslandInverter(name='inverter', battery_inverter_efficiency=0.95, pv_inverter_efficiency=0.96,
                       P_SI_rated=6.0, P_SI_30min=8.0, number_of_ac_output_ports=1, number_of_pv_input_ports=2),
        LeadAcidBatteryCorrected(name='battery', capacity=17.47, SOC_0=0.6, SOC_min=0.3, SOC_derate=0.6, crate=0.2, erate=0.5, SOC_taper=0.8),
        DieselGenerator(name='generator', P_el_design=P_GEN, P_ref=5.46, eta_ref=0.21, eta_full=0.33),
        DieselSupply(name='diesel_supply'),
        esc.ElectricityDemand.from_csv(name='demand_rifugio', path=os.path.join(__TEST__, 'DATA', 'consumi_totali_rifugio_2026.csv'),
                                       var_unit='kWh', rescale_factor=0.001, column_name='Power', time_alignment='yearly', date_format='%d/%m/%Y %H:%M'),
        HeatDemand.from_csv(name='demand_acs', path=os.path.join(__SUPPORTO__, 'domanda_acs_2026.csv'),
                            var_type='power', var_unit='W', column_name='Power [W]', time_alignment='yearly', date_format='%d/%m/%Y %H:%M'),
        InstantaneousGasBoiler(name='gas_boiler', efficiency=0.85, max_power=10.0),
        FuelDemand.from_csv(name='demand_cucina', path=os.path.join(__SUPPORTO__, 'consumi_cucina_gpl_2026.csv'),
                            var_type='power', var_unit='W', column_name='Power [W]', time_alignment='yearly', date_format='%d/%m/%Y %H:%M'),
        LPGSupply(name='lpg_caldaia'),   # bombole GPL: due fornitori per contare separatamente caldaia e cucina
        LPGSupply(name='lpg_cucina'),
    ]

    controllers = [
        IslandSupervisorController(
            name='island_controller',
            battery_name='battery',
            generator_name='generator',
            inverter_name='inverter',
            battery_soc_sensor='battery_SOC_sensor',
            demand_sensors=['demand_rifugio_current_sensor'],
            pv_sensors=['pv_est_current_sensor', 'pv_ovest_current_sensor'],
            generator_schedule=[(6.0, 8.0), (17.0, 19.0)],    # finestre di forno e lavastoviglie (ora locale)
            soc_start_emergency=0.35,
            soc_stop_emergency=0.7,
            min_time_on_h=1.0,
            min_time_off_h=0.5,
            disconnect_pv_on_generator=True                   # come nel rifugio
        ),
    ]

    sensors = [
        esc.SOCSensor('battery_SOC_sensor', 'battery'),
        CurrentValueSensor('demand_rifugio_current_sensor', 'demand_rifugio'),   # valore del passo corrente
        CurrentValueSensor('pv_est_current_sensor', 'pv_panels_est'),
        CurrentValueSensor('pv_ovest_current_sensor', 'pv_panels_ovest'),
        esc.ElectricPowerSensor('battery_power_sensor', 'battery_electricity_port'),
        esc.ElectricPowerSensor('generator_power_sensor', 'generator_electricity_port'),
        esc.ElectricPowerSensor('island_balance_sensor', 'island_balance_electricity_port'),
        esc.PowerSensor('diesel_mass_sensor', 'generator_fuel_port', flow_type='mass'),
        esc.PowerSensor('lpg_boiler_mass_sensor', 'gas_boiler_fuel_input_port', flow_type='mass'),
        esc.PowerSensor('lpg_kitchen_mass_sensor', 'demand_cucina_fuel_port', flow_type='mass'),
    ]

    connections = [
        ('inverter_PV_input_port_0', 'pv_panels_est_electricity_port'),
        ('inverter_PV_input_port_1', 'pv_panels_ovest_electricity_port'),
        ('inverter_grid_input_port', 'island_balance_electricity_port'),
        ('inverter_ESS_port', 'battery_electricity_port'),
        ('generator_electricity_port', 'inverter_engine_port'),
        ('generator_fuel_port', 'diesel_supply_fuel_port'),
        ('demand_rifugio_electricity_port', 'inverter_AC_output_port_0'),
        ('demand_acs_heat_port', 'gas_boiler_heat_output_port'),
        ('gas_boiler_fuel_input_port', 'lpg_caldaia_fuel_port'),
        ('demand_cucina_fuel_port', 'lpg_cucina_fuel_port'),
    ]

    env = esc.Environment(components=components, controllers=controllers, sensors=sensors, connections=connections)
    sim_config = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=1441.0, time_step_h=1/60, simulation_start_datetime=datetime(2026, 7, 25, 13, 0))
    sim = esc.Simulator(env, sim_config)
    results = sim.run()

    df_ports, df_controllers, df_sensors = results.to_dataframe()
    df_kpi, df_giornaliero = indicatori(env, sim_config, df_ports, df_controllers, df_sensors)

    os.makedirs(__PLAYGROUND__, exist_ok=True)
    excel_path = os.path.join(__PLAYGROUND__, "test_10_results.xlsx")
    with pd.ExcelWriter(excel_path) as writer:
        df_ports.to_excel(writer, sheet_name='Ports')
        df_sensors.to_excel(writer, sheet_name='Sensors')
        df_controllers.to_excel(writer, sheet_name='Controllers')
        df_kpi.to_excel(writer, sheet_name='Indicatori')
        df_giornaliero.to_excel(writer, sheet_name='Giornaliero')

    print(df_kpi.to_string())
    print(f"Simulazione test_10 completata. Dati salvati in: {excel_path}")
    return df_kpi


def indicatori(env, sim_config, ports, controllers, sensors):
    """Indicatori principali e bilanci giornalieri (le porte sono in kW o kg/s: somma sui passi * durata)."""
    dt_h = sim_config.time_step_h
    dt_s = dt_h * 3600
    giorni = sim_config.simulation_end_h / 24

    gen_on = controllers['island_controller:generator'] > 0
    carico = ports['demand_rifugio_electricity_port:electricity']                          # [kW] entrante
    pv_dc = -(ports['pv_panels_est_electricity_port:electricity'] + ports['pv_panels_ovest_electricity_port:electricity'])
    gen_el = -ports['generator_electricity_port:electricity']
    bilancio = ports['island_balance_electricity_port:electricity']                        # + tagliato, - non servito
    batt = ports['battery_electricity_port:electricity']                                    # + carica, - scarica (lato DC)
    gasolio_kg = ports['generator_fuel_port:mass'].sum() * dt_s
    gpl_caldaia = ports['gas_boiler_fuel_input_port:mass'].sum() * dt_s
    gpl_cucina = ports['demand_cucina_fuel_port:mass'].sum() * dt_s
    pv_ac_disp = pv_dc * env.components['inverter'].pv_inverter_efficiency
    tagliato = bilancio.clip(lower=0)
    E = lambda s: s.sum() * dt_h

    ctrl = env.controllers['island_controller']
    cause = pd.Series([c for _, c in ctrl.start_log], dtype=object)
    soc = sensors['battery_SOC_sensor']
    kpi = {
        'Giorni simulati [-]': giorni,
        'Domanda elettrica [kWh]': E(carico),
        'Domanda elettrica media [kWh/giorno]': E(carico) / giorni,
        'FV disponibile lato DC [kWh]': E(pv_dc),
        'FV tagliato (sulla barra AC) [kWh]': E(tagliato),
        '  di cui a generatore acceso [kWh]': E(tagliato[gen_on]),
        '  di cui a batteria piena [kWh]': E(tagliato[~gen_on]),
        'FV utilizzato sulla barra AC [kWh]': E(pv_ac_disp) - E(tagliato),
        'Energia non servita [kWh]': -E(bilancio.clip(upper=0)),
        'Energia del generatore [kWh]': E(gen_el),
        'Energia del generatore media [kWh/giorno]': E(gen_el) / giorni,
        'Ore di funzionamento del generatore [h]': gen_on.sum() * dt_h,
        'Avviamenti del generatore [-]': len(ctrl.start_log),
        '  programmati [-]': int((cause == 'programmato').sum()),
        '  per SOC basso [-]': int((cause == 'SOC basso').sum()),
        '  per potenza [-]': int((cause == 'potenza').sum()),
        'Carico medio del generatore acceso [kW]': gen_el[gen_on].mean() if gen_on.any() else 0.0,
        'Gasolio [l]': gasolio_kg / DIESEL_KG_L,
        'Gasolio medio [l/giorno]': gasolio_kg / DIESEL_KG_L / giorni,
        'Rendimento medio del generatore [-]': E(gen_el) / (gasolio_kg * 42800 / 3600) if gasolio_kg > 0 else 0.0,
        'Batteria: energia caricata lato DC [kWh]': E(batt.clip(lower=0)),
        'Batteria: energia scaricata lato DC [kWh]': -E(batt.clip(upper=0)),
        'SOC batteria iniziale/finale [-]': f"{soc.iloc[0]:.3f} / {soc.iloc[-1]:.3f}",
        'SOC batteria minimo/massimo [-]': f"{soc.min():.3f} / {soc.max():.3f}",
        'Quota di tempo con SOC > 0.95 [-]': (soc > 0.95).mean(),
        'Quota rinnovabile della domanda [-]': 1 - E(gen_el) / E(carico) if E(carico) > 0 else 0.0,
        'Rapporto carichi / (FV utilizzato + generatore) [-]': E(carico) / (E(pv_ac_disp) - E(tagliato) + E(gen_el)),
        'GPL caldaia ACS [kg]': gpl_caldaia,
        'GPL cucina [kg]': gpl_cucina,
        'GPL totale [kg]': gpl_caldaia + gpl_cucina,
    }
    df_kpi = pd.DataFrame({'Valore': kpi})

    giornaliero = pd.DataFrame({
        'Domanda elettrica [kWh]': carico * dt_h,
        'FV disponibile DC [kWh]': pv_dc * dt_h,
        'FV tagliato [kWh]': tagliato * dt_h,
        'Generatore [kWh]': gen_el * dt_h,
        'Ore generatore [h]': gen_on * dt_h,
        'Gasolio [l]': ports['generator_fuel_port:mass'] * dt_s / DIESEL_KG_L,
        'Energia non servita [kWh]': -bilancio.clip(upper=0) * dt_h,
        'GPL caldaia [kg]': ports['gas_boiler_fuel_input_port:mass'] * dt_s,
        'GPL cucina [kg]': ports['demand_cucina_fuel_port:mass'] * dt_s,
    }).resample('D').sum()
    giornaliero['SOC minimo [-]'] = soc.resample('D').min()
    giornaliero['SOC massimo [-]'] = soc.resample('D').max()
    return df_kpi, giornaliero


if __name__ == "__main__":
    test_10()
