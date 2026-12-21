from operator import le
import energy_system_control as esc
import pytest
from energy_system_control.components.explicit_components.demands import HotWaterDemand, ElectricityDemand, CookingDemand
from energy_system_control.components.explicit_components.pv_panels import PVpanelFromPVGIS
from energy_system_control.components.explicit_components.producers import AnaerobicDigesterFromData
from energy_system_control.components.controlled_components.heat_pumps import HeatPump
from energy_system_control.components.controlled_components.other_heat_sources import GasStove, InductionStove
from energy_system_control.components.storage_units.biogas_storage import BiogasStorage
from energy_system_control.components.composite_components.inverters import Inverter
from energy_system_control.components.base import ImplicitComponent
from energy_system_control.components.grids.grids import ElectricityGrid, GasGrid, Grid
from energy_system_control.components.base import Bus
from energy_system_control.controllers.base import Controller
from energy_system_control.io.data_provider import CustomEnvironmentalProvider
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "DATA" / "Lampedusa"
DATA_FILE = DATA_DIR / "timeseries_data.csv"

df = pd.read_csv(DATA_FILE,sep=";",skiprows=3,header=None)

df.columns = ["time","electricity","dhw","cooking","pv_capacity_factor","biogas_capacity_factor","selling_market_limited","selling_market_very_limited"]
# Trasformo la colonna time in un indice temporale
df["time"] = pd.date_range(start="2025-01-01 00:00:00",periods=len(df),freq="h")

# Imposto time come indice del DataFrame
df = df.set_index("time")

electricity_profile = df["electricity"].to_numpy()
hot_water_profile = df["dhw"].to_numpy()
cooking_profile = df["cooking"].to_numpy()

class HeatExchanger(ImplicitComponent):
    """
    Scambiatore di calore semplificato:
    riceve calore da una HeatPort e lo trasferisce
    a una FluidPort, assegnando una temperatura.
    """
    def __init__(self, name: str, outlet_temperature: float = 45):

        self.heat_input_port_name = f"{name}_heat_input_port"
        self.fluid_output_port_name = f"{name}_fluid_output_port"

        self.outlet_temperature = outlet_temperature + 273.15

        super().__init__(name,{self.heat_input_port_name: "heat",self.fluid_output_port_name: "fluid"})

    def step(self, state, action=None):

        heat = self.ports[self.heat_input_port_name].flows["heat"]

        if heat is not None:
            fluid_port = self.ports[self.fluid_output_port_name]

            fluid_port.flows["heat"] = -heat
            fluid_port.T = self.outlet_temperature

    def set_inherited_port_values(self, state):
        fluid_port = self.ports[self.fluid_output_port_name]
        return {fluid_port.connected_port.name: {'T': self.outlet_temperature}}


def test_caso_tutto_elettrico():

    components = [PVpanelFromPVGIS(name="pv_panel", installed_power=5.0, latitude=35.50, longitude=12.60, tilt=30, azimuth=0, loss=14, years=[2023], time_alignment="yearly"),
        esc.HeatPumpConstantEfficiency(name="heat_pump", Qdot_design=8, COP_design=4.0),
        esc.HotWaterStorage(name = 'hot_water_storage', max_temperature = 80, tank_volume = 200, T_0 = 45, convection_coefficient_losses = 0.0),
        InductionStove(name="induction_stove",efficiency=0.9,max_power=2.0,source_type="electricity"),
        # HeatExchanger(name="heat_exchanger",outlet_temperature=45),
        HotWaterDemand.from_dataframe(name="hot_water_demand",df=df,column_name="dhw", time_alignment="datetime",var_type="power",var_unit="kW",reference_temperature=40),
        CookingDemand.from_dataframe(name="cooking_demand",df=df,column_name="cooking", time_alignment="datetime",var_type="power",var_unit="kW"),
        ElectricityDemand.from_dataframe(name="electricity_demand",df=df,column_name="electricity", time_alignment="datetime",var_type="power",var_unit="kW"),
        Inverter(name = 'inverter', number_of_ac_output_ports = 3),
        esc.ColdWaterGrid(name = 'water_grid', utility_type = 'fluid'),
        ElectricityGrid(name="electricity_grid",cost_of_electricity_purchased=0.25,value_of_electricity_sold=0.10)]

    controllers = [esc.HeaterControllerWithBandwidth('heat_pump_controller', 'heat_pump', 'hot_water_storage_sensor', 40.0, 5.0)]
    sensors = [esc.TankTemperatureSensor('hot_water_storage_sensor', 'hot_water_storage'),
               esc.PowerSensor('PV_power_sensor', 'inverter_PV_input_port_0', 'electricity'),
               esc.PowerSensor('grid_power_sensor', 'inverter_grid_input_port', 'electricity')]

    connections = [("pv_panel_electricity_port","inverter_PV_input_port_0"),
        ("inverter_AC_output_port_0","heat_pump_electricity_input_port"),
        ("inverter_AC_output_port_1","induction_stove_electricity_input_port"),
        ("inverter_AC_output_port_2","electricity_demand_electricity_port"),
        ("heat_pump_heat_output_port","hot_water_storage_main_heat_input_port"),
        ("hot_water_storage_hot_water_output_port","hot_water_demand_fluid_port"),
        ("induction_stove_heat_output_port","cooking_demand_heat_port"),
        ("hot_water_storage_cold_water_input_port","water_grid_fluid_port"),
        ("inverter_grid_input_port","electricity_grid_electricity_port")]

    env = esc.Environment(components=components,controllers=controllers,sensors=sensors,connections=connections)

    sim_config = esc.SimulationConfig(simulation_end_h=8760,time_step_h=1/60)

    sim = esc.Simulator(env, sim_config)

    results = sim.run()

    df_ports, df_controllers, df_sensors = results.to_dataframe()

    print('Simulazione completata, yey!')
  
    assert df_ports is not None

# if __name__ == "__main__":
#     test_caso_tutto_elettrico()

class CookingStoveController(Controller):

    def __init__(self,name, controlled_components,sensors, pv_min_power=1.0,biogas_min_soc=0.05,induction_max_power=0.76,biogas_max_power=0.6,gas_max_power=0.567):
        super().__init__( name=name, controlled_components=controlled_components, sensors=sensors)

        self.pv_min_power = pv_min_power
        self.biogas_min_soc = biogas_min_soc
        self.induction_max_power = induction_max_power
        self.biogas_max_power = biogas_max_power
        self.gas_max_power = gas_max_power

    def _compute_action(self, state):

        pv_power = self.obs['PV_power']
        biogas_soc = self.obs['biogas_SOC']
        cooking_demand = abs(self.obs['cooking_demand'])
        induction_power = 0.0
        biogas_power = 0.0
        gas_power = 0.0

        remaining_demand = cooking_demand
       
        # Priorità 1: fornello a induzione
        if pv_power >= self.pv_min_power:
            induction_power = min(remaining_demand, self.induction_max_power)
            remaining_demand -= induction_power
        # Priorità 2: fornello a biogas
        if biogas_soc > self.biogas_min_soc and remaining_demand > 0:
            biogas_power = min(remaining_demand, self.biogas_max_power)
            remaining_demand -= biogas_power
        # Priorità 3: fornello a gas naturale
        if remaining_demand > 0:
            gas_power = min(remaining_demand,self.gas_max_power)
            remaining_demand -= gas_power

        return {
            'induction_stove': induction_power,
            'biogas_stove': biogas_power,
            'gas_stove': gas_power
        }



class CookingStoveControllerWithBandwidth(Controller):

    def __init__(self, name, controlled_components, sensors, methane_source,pv_min_power=1.0, biogas_min_soc: float | None =None, 
                 biogas_max_soc=0.30,induction_max_power=0.76, biogas_max_power=0.6,gas_max_power=0.567, 
                 max_cooking_demand_episode: float = 1.18, reference_min_methane_fraction: float = 0.4, biogas_stove_reference_efficiency: float = 0.9):

        super().__init__(name=name,controlled_components=controlled_components,sensors=sensors)

        LHV_methane_kWh = 9.97
        self.methane_source = methane_source
        self.pv_min_power = pv_min_power

        self.biogas_min_soc = biogas_min_soc if biogas_min_soc is not None else max_cooking_demand_episode / (reference_min_methane_fraction * LHV_methane_kWh * biogas_stove_reference_efficiency)
        self.biogas_max_soc = biogas_max_soc

        self.induction_max_power = induction_max_power
        self.biogas_max_power = biogas_max_power
        self.gas_max_power = gas_max_power

        self.biogas_enabled = None
        self.selected_stove = None


    def _compute_action(self, state):

        pv_power = self.obs['PV_power']
        biogas_soc = self.obs['biogas_SOC']
        cooking_demand = abs(self.obs['cooking_demand'])

        if self.biogas_enabled is None:
            self.biogas_enabled = biogas_soc >= self.biogas_max_soc

        if biogas_soc <= self.biogas_min_soc:
            self.biogas_enabled = False
        elif biogas_soc >= self.biogas_max_soc:
            self.biogas_enabled = True

        action = {'induction_stove': 0.0,'biogas_stove': 0.0,'gas_stove': 0.0}

        if cooking_demand <= 1e-9:
            self.selected_stove = None
            return action

        if self.selected_stove is None:

            if pv_power >= self.pv_min_power:
                self.selected_stove = 'induction_stove'

            elif self.biogas_enabled:
                self.selected_stove = 'biogas_stove'

            else:
                self.selected_stove = 'gas_stove'

        # Mantengo il fornello selezionato
        if self.selected_stove == 'induction_stove':
            action['induction_stove'] = min(cooking_demand, self.induction_max_power)

        elif self.selected_stove == 'biogas_stove':
            action['biogas_stove'] = min(cooking_demand, self.biogas_max_power)

        elif self.selected_stove == 'gas_stove':
            action['gas_stove'] = min(cooking_demand, self.gas_max_power)

        return action

    def check_dynamic_limitations(self, state, action):

        action = super().check_dynamic_limitations(state, action)

        active_stoves = [stove for stove, power in action.items()
            if power > 1e-9]

        if len(active_stoves) > 1:
            raise RuntimeError(f"Più fornelli attivi: {active_stoves}")

        return action

class CustomEnvironmentalProviderAdapter:

    def __init__(self, provider):
        self.provider = provider

    def initialize(self, state, cfg):

        from energy_system_control.core.base_environment import InitContext

        ctx = InitContext(environment=None,state=state,config=cfg)

        self.provider.initialize(ctx)

    def __getattr__(self, name):
        return getattr(self.provider, name)
           
def test_3_fornelli():
    anaerobic_digester=AnaerobicDigesterFromData(name="anaerobic_digester",data_path=str(DATA_DIR),filename="biogas_data_simulated_Lampedusa.csv", time_alignment="yearly")
    components = [PVpanelFromPVGIS(name="pv_panel", installed_power=6.0, latitude=35.50, longitude=12.60, tilt=30, azimuth=0, loss=14, years=[2023], time_alignment="yearly"),
                  anaerobic_digester,
                  BiogasStorage(name="biogas_storage",capacity=1.0,initial_soc=0.5,initial_methane_fraction=0.6),
                  esc.HeatPumpLorentzEfficiency(name="heat_pump",COP_design=2.6,Qdot_design=1.0, T_air_design=7,T_water_design=53),
                  esc.HotWaterStorage(name = 'hot_water_storage', max_temperature = 80, tank_volume = 200, T_0 = 45, convection_coefficient_losses = 0.0),
                  InductionStove(name="induction_stove",efficiency=0.9,max_power=0.76,source_type="electricity"),
                  GasStove(name="biogas_stove",efficiency=0.9,max_power=0.6, source_type='biogas'),
                  GasStove(name="gas_stove",efficiency=0.9,max_power=0.567),
                  GasGrid(name="gas_grid",utility_type="fuel"),
                  HotWaterDemand.from_dataframe(name="hot_water_demand",df=df,column_name="dhw", time_alignment="datetime",var_type="power",var_unit="kW",reference_temperature=40),
                  CookingDemand.from_dataframe(name="cooking_demand",df=df,column_name="cooking", time_alignment="datetime",var_type="power",var_unit="kW"),
                  ElectricityDemand.from_dataframe(name="electricity_demand",df=df,column_name="electricity", time_alignment="datetime",var_type="power",var_unit="kW"),
                  Inverter(name = 'inverter', number_of_ac_output_ports = 3),
                  esc.ColdWaterGrid(name = 'water_grid', utility_type = 'fluid'),
                  ElectricityGrid(name="electricity_grid",cost_of_electricity_purchased=0.25,value_of_electricity_sold=0.10),
                  Bus(name="heat_bus",ports_info={"heat_bus_heat_input_port_0": "heat","heat_bus_heat_input_port_1": "heat",
                                                  "heat_bus_heat_input_port_2": "heat","heat_bus_heat_output_port": "heat", "heat_bus_mock_grid_port": "heat"}),
                  Grid(name='mock_heat_grid', utility_type='heat')]
                

    controllers = [esc.HeaterControllerWithBandwidth('heat_pump_controller', 'heat_pump', 'hot_water_storage_sensor', 40.0, 5.0),
                   CookingStoveControllerWithBandwidth(name='cooking_stove_controller',controlled_components=['induction_stove','biogas_stove','gas_stove'],
                                                       sensors={'PV_power': 'PV_power_sensor','biogas_SOC': 'biogas_storage_SOC_sensor', 'cooking_demand': 'cooking_demand_sensor'}, methane_source=anaerobic_digester)]
    sensors = [esc.TankTemperatureSensor('hot_water_storage_sensor', 'hot_water_storage'),
               esc.PowerSensor('PV_power_sensor', 'inverter_PV_input_port_0', 'electricity'),
               esc.PowerSensor('grid_power_sensor', 'inverter_grid_input_port', 'electricity'),
               esc.PowerSensor('cooking_demand_sensor', 'cooking_demand_heat_port', 'heat'),
               esc.SOCSensor('biogas_storage_SOC_sensor','biogas_storage')]

    connections = [("pv_panel_electricity_port","inverter_PV_input_port_0"),
        ("inverter_AC_output_port_0","heat_pump_electricity_input_port"),
        ("inverter_AC_output_port_1","induction_stove_electricity_input_port"),
        ("inverter_AC_output_port_2","electricity_demand_electricity_port"),
        ("anaerobic_digester_biogas_port", "biogas_storage_input"),
        ("biogas_storage_output","biogas_stove_biogas_input_port"),
        ("biogas_stove_heat_output_port","heat_bus_heat_input_port_0"),
        ("gas_grid_fuel_port","gas_stove_fuel_input_port"),
        ("gas_stove_heat_output_port","heat_bus_heat_input_port_1"),
        ("heat_pump_heat_output_port","hot_water_storage_main_heat_input_port"),
        ("hot_water_storage_hot_water_output_port","hot_water_demand_fluid_port"),
        ("induction_stove_heat_output_port","heat_bus_heat_input_port_2"),
        ("hot_water_storage_cold_water_input_port","water_grid_fluid_port"),
        ("inverter_grid_input_port","electricity_grid_electricity_port"),
        ("heat_bus_heat_output_port","cooking_demand_heat_port"),
        ('mock_heat_grid_heat_port', "heat_bus_mock_grid_port")]

    csv_path = DATA_DIR.parent / "Lampedusa" / "Timeseries_35.518_12.630_SA3_32deg_4deg_2023_2023.csv"

    # Leggo il file originale
    df_weather = pd.read_csv(csv_path, skiprows=8)
    
    df_weather.columns = df_weather.columns.str.strip()

    # Rinomino la colonna temporale
    df_weather = df_weather.rename(columns={"time": "datetime"})
    
    # Converto il formato PVGIS in datetime
    
    mask = df_weather["datetime"].astype(str).str.match(r"^\d{8}:\d{4}$",na=False)

    df_weather = df_weather.loc[mask].copy()
    df_weather["datetime"] = pd.to_datetime(df_weather["datetime"],format="%Y%m%d:%H%M")
    df_weather["datetime"] = df_weather["datetime"].apply(lambda x: x.replace(year=2025))
    # Salvo il CSV corretto
    df_weather = df_weather.rename(columns={"T2m": "temperature_ambient"})
   
    df_weather["temperature_cold_water"] = 15.0
    csv_path_fixed = DATA_DIR / "weather_data_fixed.csv"
    
    df_weather.to_csv(csv_path_fixed, index=False)
    
    env_data_provider = CustomEnvironmentalProviderAdapter(CustomEnvironmentalProvider(full_path=str(csv_path_fixed),column_names=None))

    
    # env = esc.Environment(components=components,controllers=controllers,sensors=sensors,connections=connections)
    env = esc.Environment(components=components,controllers=controllers,sensors=sensors,connections=connections, environmental_data_provider = env_data_provider)

    sim_config = esc.SimulationConfig(simulation_end_h=8760,time_step_h=1/60)

    sim = esc.Simulator(env, sim_config)

    results = sim.run()

    df_ports, df_controllers, df_sensors = results.to_dataframe()

    from grafici import generate_seasonal_plots

    generate_seasonal_plots(df_ports, df_sensors)
    print('Simulazione completata, yey!')
  
    assert df_ports is not None
 
if __name__ == "__main__":
    test_caso_tutto_elettrico()
    # test_3_fornelli()           