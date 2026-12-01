import energy_system_control as esc
from energy_system_control.controllers.base import Controller
from energy_system_control.components.base import ControlledComponent
import pandas as pd
import matplotlib.pyplot as plt 
import numpy as np 
import os, math
from datetime import datetime

__HERE__ = os.path.dirname(os.path.realpath(__file__))
__TEST__ = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
__PLAYGROUND__ = os.path.join(__TEST__, 'PLAYGROUND', 'Dragos')
__DATA__ = os.path.join(__TEST__, 'DATA')


def test_biogas_1():
    components = [
        # Domanda di acqua calda sanitaria
        esc.HotWaterDemand.from_iea(name="demand_DHW",reference_temperature=40,profile_name="M",),
        # Produzione di biogas
        esc.AnaerobicDigester.from_csv(
            name="anaerobic_digester", 
            path=os.path.join(__DATA__, 'Lampedusa', "biogas_data_simulated_Lampedusa.csv"), 
            time_alignment = 'yearly', 
            date_format = '%Y-%m-%d %H:%M:%S',
            volume_flow_column_name = 'Produzione biogas [l/h]',
            methane_fraction_column_name = 'Contenuto metano in biogas prodotto [-]'),
        # Accumulo di biogas con dati temporali
        esc.BiogasStorage(name="biogas_storage",capacity=100.0,initial_soc=0.50,initial_methane_fraction=0.6),
        # Caldaia alimentata a biogas
        esc.GasBoiler(name="gas_boiler",efficiency=0.90,max_power=10.0,),
        # Accumulo di acqua calda
        esc.HotWaterStorage(name="hot_water_storage",max_temperature=80,tank_volume=200,T_0=45,convection_coefficient_losses=0.0,),
        # Rete di acqua fredda
        esc.ColdWaterGrid(name="water_grid",utility_type="fluid",),]

    controllers = [esc.HeaterControllerWithBandwidth("gas_boiler_controller","gas_boiler","storage_tank_temperature_sensor",40,10,)]

    sensors = [esc.TankTemperatureSensor("storage_tank_temperature_sensor","hot_water_storage",),
               esc.SOCSensor('biogas_storage_SOC_sensor','biogas_storage')]

    connections = [
        # Domanda e accumulo di acqua calda
        ("demand_DHW_fluid_port","hot_water_storage_hot_water_output_port",),
        # Caldaia e accumulo termico
        ("gas_boiler_heat_output_port","hot_water_storage_main_heat_input_port",),
        # Digestore e accumulo di biogas
        ("anaerobic_digester_biogas_port","biogas_storage_input",),
        # Accumulo di biogas e caldaia
        ("biogas_storage_output","gas_boiler_biogas_input_port",),
        # Ingresso dell'acqua fredda
        ("hot_water_storage_cold_water_input_port","water_grid_fluid_port",),]

    env = esc.Environment(components=components,controllers=controllers,sensors=sensors,connections=connections,)

    sim_config = esc.SimulationConfig(simulation_end_h=24.0 * 7,time_step_h=5/60)

    sim = esc.Simulator(env, sim_config)

    results = sim.run()

    df_ports, df_controllers, df_sensors = results.to_dataframe()

    # Verifica della temperatura dell'accumulo
    assert math.isclose(df_sensors.loc[df_sensors.index[int(10/sim_config.time_step_h)], "storage_tank_temperature_sensor"],322,abs_tol=1,)

    df_ports.to_csv(os.path.join(__HERE__,"test_1_results_ports.csv",),sep=";",)
    



def test_biogas_2():
    components = [
        esc.ElectricityGrid(name='electric_grid'),
        esc.AnaerobicDigester(name='biogas_producer', constant_biogas_rate=15_000, constant_methane_fraction=0.65),
        esc.BiogasStorage(name='biogas_storage', capacity=1.0, initial_soc = 0.5, initial_methane_fraction = 0.55),
        esc.InternalCombustionEngine(name='engine', P_el_design=50.0, efficiency_el=0.38, fuel='biogas'),
        esc.ElectricityDemand.from_csv(name='demand', 
                                       path=os.path.join(__TEST__, 'DATA', 'Lampedusa', 'yearly_data_electricity_demand_15min.csv'), 
                                       var_unit='kWh',
                                       rescale_factor = 1000, 
                                       column_name='value', 
                                       time_alignment='yearly'),
        esc.Bus(name='ac_bus', ports_info={
                    'ac_bus_engine_port': 'electricity',
                    'ac_bus_grid_port': 'electricity',
                    'ac_bus_demand_port': 'electricity'
                })
    ]
    
    sensors = [
        esc.SOCSensor('biogas_SOC_sensor', 'biogas_storage'),
        esc.ElectricPowerSensor('electricity_demand_sensor', 'demand_electricity_port'),
        esc.ElectricPowerSensor('engine_power_sensor', 'engine_electricity_port'),
        esc.ElectricPowerSensor('grid_exchange_sensor', 'electric_grid_electricity_port')
    ]
    
    controllers = [
        esc.EngineOnOffController('engine_controller', 
                              engine_name='engine', 
                              demand_sensor='electricity_demand_sensor', 
                              storage_sensor='biogas_SOC_sensor',
                              biogas_soc_on_threshold=0.8,
                              biogas_soc_off_threshold=0.2)
    ]
    
    connections = [
        # Circuito Fluido (Biogas)
        ('biogas_storage_input', 'biogas_producer_biogas_port'), 
        ('engine_biogas_port', 'biogas_storage_output'),
        # Circuito Elettrico: Motore, Rete e Domanda convergono tutti sulle porte del Bus
        ('engine_electricity_port', 'ac_bus_engine_port'),
        ('electric_grid_electricity_port', 'ac_bus_grid_port'),
        ('demand_electricity_port', 'ac_bus_demand_port')
    ]
    
    # 5. Creazione dell'ambiente e configurazione della simulazione
    env = esc.Environment(components=components, controllers=controllers, sensors=sensors, connections=connections)
    sim_config = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0*7, time_step_h=1/60)
    sim = esc.Simulator(env, sim_config)
    results = sim.run()
    df_ports, df_controllers, df_sensors = results.to_dataframe()

    os.makedirs(__PLAYGROUND__, exist_ok=True)
    excel_path = os.path.join(__PLAYGROUND__, "test_7_results.xlsx")
    with pd.ExcelWriter(excel_path) as writer:
        df_ports.to_excel(writer, sheet_name='Ports')
        df_sensors.to_excel(writer, sheet_name='Sensors')
        df_controllers.to_excel(writer, sheet_name='Controllers')

def test_biogas_3():
    # Similar to test_6, but with the biogas producer fueling the biogas storage connected to the internal combustion engine.
    components = [
        esc.HotWaterDemand.from_iea(name="demand_DHW", reference_temperature=40, profile_name='L'),
        esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
        esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45, convection_coefficient_losses=0.0),
        esc.ElectricityGrid(name='electric_grid'),
        esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        esc.PVpanelFromPVGIS(name='pv_panels_est', installed_power=3.6, latitude=46.216, longitude=12.215, tilt=30, azimuth = -90, years=[2023]), #pannelli fotovoltaici orientati a est
        esc.PVpanelFromPVGIS(name='pv_panels_ovest', installed_power=3.6, latitude=46.216, longitude=12.215, tilt=30, azimuth = 90, years=[2023]), #pannelli fotovoltaici orientati a ovest
        esc.LeadAcidBattery(name='battery', capacity=3.18, SOC_0=0.5, SOC_min=0.3, SOC_derate=0.6, crate = 0.2),
        esc.Inverter(name='inverter', number_of_ac_output_ports=2, number_of_pv_input_ports=2),
        esc.AnaerobicDigester(name='biogas_producer', constant_biogas_rate=3_000, constant_methane_fraction=0.65),
        esc.BiogasStorage(name='biogas_storage', capacity=1.0, initial_soc = 0.5, initial_methane_fraction=0.55),
        esc.InternalCombustionEngine(name='backup_engine', P_el_design=30, fuel='biogas', polynomial_efficiency=True),
        esc.EmergencyFlare(name='biogas_flare', max_biogas_consumption_kW=30.0),
        esc.ElectricityDemand.from_csv(name='demand_rifugio', path=os.path.join(__TEST__, 'DATA', 'Rifugio', 'consumi_totali_rifugio_2026.csv'),
                                     var_unit='kWh', rescale_factor=0.001, column_name='Power', time_alignment='yearly', date_format='%d/%m/%Y %H:%M')
    ]

    controllers = [
        esc.HeaterControllerWithBandwidth('heat_pump_controller', 'heat_pump', 'storage_tank_temperature_sensor', 40, 10),
        esc.BiogasEngineRuleBasedController(
            name='biogas_engine_rule_based_controller',
            battery_name='battery',
            engine_name='backup_engine',
            battery_soc_sensor='battery_SOC_sensor',
            biogas_soc_sensor='biogas_SOC_sensor',
            building_demand_sensor='building_demand_sensor',  # Dati CSV
            #hp_demand_sensor='hp_demand_sensor',            
            pv_power_sensor_est='pv_power_sensor_est',
            pv_power_sensor_ovest='pv_power_sensor_ovest',
            net_power_activation=0.2,
            engine_p_el_design=30,
            hp_component_name='heat_pump',
            hp_p_el_design=(1.5/3.2),  
            min_battery_soc_activation=0.7,
            biogas_soc_on_threshold=0.8,
            biogas_soc_off_threshold=0.2,
            min_time_on_h=0.75
        ),
        esc.ModulatingFlareController(
            name='flare_controller',
            flare_name='biogas_flare',
            biogas_soc_sensor='biogas_SOC_sensor',
            soc_activation=0.98, 
            Kp=50.0               
        )
    ]

    sensors = [
        esc.TankTemperatureSensor('storage_tank_temperature_sensor', 'hot_water_storage'),
        esc.SOCSensor('storage_tank_SOC_sensor', 'hot_water_storage'),
        esc.SOCSensor('battery_SOC_sensor', 'battery'),
        esc.SOCSensor('biogas_SOC_sensor', 'biogas_storage'),
        esc.ElectricPowerSensor('pv_power_sensor_est', 'inverter_PV_input_port_0'),
        esc.ElectricPowerSensor('pv_power_sensor_ovest', 'inverter_PV_input_port_1'),
        esc.ElectricPowerSensor('hp_demand_sensor', 'inverter_AC_output_port_0'), 
        esc.ElectricPowerSensor('building_demand_sensor', 'inverter_AC_output_port_1'),
        esc.ElectricPowerSensor('battery_power_sensor', 'battery_electricity_port'),
        esc.ElectricPowerSensor('grid_power_sensor', 'electric_grid_electricity_port'),
        esc.ElectricPowerSensor('engine_power_sensor', 'backup_engine_electricity_port'),
        esc.PowerSensor('engine_fuel_sensor', 'backup_engine_biogas_port', flow_type='mass'),
        esc.PowerSensor('flare_volume_sensor', 'biogas_flare_biogas_port', flow_type='volume', scale_factor=3600),
    ]

    connections = [
        ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
        ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
        ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
        ('inverter_PV_input_port_0', 'pv_panels_est_electricity_port'),
        ('inverter_PV_input_port_1', 'pv_panels_ovest_electricity_port'),
        ('inverter_grid_input_port', 'electric_grid_electricity_port'),
        ('inverter_ESS_port', 'battery_electricity_port'),
        ('backup_engine_electricity_port', 'inverter_engine_port'),
        ('biogas_storage_input', 'biogas_producer_biogas_port'), 
        ('backup_engine_biogas_port', 'biogas_storage_output'),
        ('heat_pump_electricity_input_port', 'inverter_AC_output_port_0'),
        ('demand_rifugio_electricity_port', 'inverter_AC_output_port_1'),
        ('biogas_flare_biogas_port', 'biogas_storage_flare_output')
    ]

    env = esc.Environment(components=components, controllers=controllers, sensors=sensors, connections=connections)
    sim_config = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=1441.0, time_step_h=1/60, simulation_start_datetime=datetime(2026, 7, 25, 13, 0))
    sim = esc.Simulator(env, sim_config)
    results = sim.run()
    
    df_ports, df_controllers, df_sensors = results.to_dataframe()

    assert True


class BoilerController(Controller):

    def _compute_action(self, state):
        # Caldaia sempre accesa al 100%
        return {k: 1.0 for k in self.controlled_component_names}

class FakeHeatSink(ControlledComponent):

    def __init__(self, name):
        self.heat_input_port_name = f"{name}_heat_input_port"

        super().__init__(name,{self.heat_input_port_name: "heat"})

    def step(self, state, action):
        # Il calore viene semplicemente assorbito.Non ci interessa modellare il comportamento termico:serve solo a mantenere collegata l'uscita della caldaia.
        pass
        
def test_biogas_4():

    components = [esc.AnaerobicDigester(name="anaerobic_digester",constant_biogas_rate=20.0, constant_methane_fraction=0.57,),
        esc.BiogasStorage(name="biogas_storage",capacity=100.0,initial_soc=0.40,initial_methane_fraction=0.57,),
        esc.GasBoiler( name="gas_boiler",efficiency=0.90,max_power=20.0,source_type="biogas",),FakeHeatSink(name="heat_sink"),]

    controllers = [BoilerController("boiler_controller",["gas_boiler"],{},)]

    sensors = [esc.SOCSensor("biogas_storage_SOC_sensor","biogas_storage",)]

    connections = [("anaerobic_digester_biogas_port","biogas_storage_input",),
        ("biogas_storage_output","gas_boiler_biogas_input_port",),
        ("gas_boiler_heat_output_port","heat_sink_heat_input_port",),]

    env = esc.Environment(components=components,controllers=controllers,sensors=sensors,connections=connections,)

    sim_config = esc.SimulationConfig(simulation_end_h=168.0,time_step_h=1 / 60,)

    sim = esc.Simulator(env, sim_config)
    results = sim.run()

    df_ports, df_controllers, df_sensors = results.to_dataframe()

    storage = env.components["biogas_storage"]
    digester = env.components["anaerobic_digester"]

    print("\nRISULTATI FINALI")
    print(f"SOC iniziale: {storage.SOC_0:.4%}")
    print(f"SOC finale:   {storage.SOC:.4%}")
    print(f"Volume finale: {storage.volume_m3:.4f} m3")
    print(f"Massa finale: {storage.total_mass:.4f} kg")

    # VERIFICHE
    assert math.isclose(storage.SOC_0,0.4,abs_tol=1e-9,)
    assert 0.0 <= storage.SOC <= 1.0
    assert storage.volume_m3 <= 1.0 + 1e-9
    assert digester.biogas_rate_l_h == 20.0

    boiler_mass_flow = df_ports[ "gas_boiler_biogas_input_port:mass"]

    assert boiler_mass_flow.abs().max() > 0.0

    # Con produzione insufficiente e caldaia al 100%,lo storage non dovrebbe aumentare di SOC.
    assert storage.SOC <= 0.4