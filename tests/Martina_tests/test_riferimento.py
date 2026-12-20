from operator import le
import energy_system_control as esc
import pytest
from energy_system_control.components.explicit_components.demands import HotWaterDemand, ElectricityDemand, CookingDemand
from energy_system_control.components.explicit_components.pv_panels import PVpanelFromPVGIS
from energy_system_control.components.controlled_components.heat_pumps import HeatPump
from energy_system_control.components.controlled_components.other_heat_sources import GasBoiler, GasStove, ResistanceHeater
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

class BoilerController(Controller):

    def _compute_action(self, state):

        dhw_demand = self.obs['dhw_demand']

        if dhw_demand > 0:
            return {k: 1.0 for k in self.controlled_component_names}
        else:
            return {k: 0.0 for k in self.controlled_component_names}

def test_gas_only():

    components = [GasGrid(name="gas_grid_boiler", utility_type="gas"),GasGrid(name="gas_grid_stove", utility_type="fuel"),
                  ResistanceHeater(name="resistance_heater", Qdot_max=3.0, efficiency=1.0),
                  esc.HotWaterStorage(name="hot_water_storage",max_temperature=80,tank_volume=200,T_0=45,convection_coefficient_losses=0.0),
                  GasStove(name="gas_stove",efficiency=0.9,max_power=0.567),esc.ColdWaterGrid(name="water_grid",utility_type="fluid"),
                  ElectricityGrid(name="electricity_grid",cost_of_electricity_purchased=0.25,value_of_electricity_sold=0.10),
                  HotWaterDemand.from_dataframe(name="hot_water_demand",df=df,column_name="dhw",time_alignment="datetime",var_type="power",var_unit="kW",reference_temperature=40),
                  CookingDemand.from_dataframe(name="cooking_demand",df=df,column_name="cooking",time_alignment="datetime",var_type="power", var_unit="kW"),
                  ElectricityDemand.from_dataframe( name="electricity_demand",df=df,column_name="electricity", time_alignment="datetime", var_type="power",var_unit="kW"),
                  Bus(name="heat_bus",ports_info={"heat_bus_heat_input_port_0": "heat","heat_bus_heat_output_port": "heat"}),
                  Bus(name="electricity_bus",ports_info={"electricity_bus_electricity_input_port_0": "electricity", "electricity_bus_electricity_input_port_1": "electricity","electricity_bus_electricity_output_port": "electricity"})]

    controllers = [BoilerController(name="boiler_controller",controlled_components=["gas_boiler"],sensors={'dhw_demand':'dhw_demand_sensor'})]

    sensors = [esc.PowerSensor('dhw_demand_sensor','hot_water_demand_fluid_port','fluid'),
               esc.TankTemperatureSensor('hot_water_storage_sensor','hot_water_storage')]

    connections = [("electricity_grid_electricity_port","electricity_bus_electricity_input_port_0"),
                   ("electricity_bus_electricity_input_port_1","resistance_heater_electricity_input_port"),
                   ("electricity_bus_electricity_output_port","electricity_demand_electricity_port"),
                   ("resistance_heater_heat_output_port", "hot_water_storage_main_heat_input_port"),
                   ("hot_water_storage_hot_water_output_port", "hot_water_demand_fluid_port"),
                   ("hot_water_storage_cold_water_input_port","water_grid_fluid_port"),
                   ("gas_grid_stove_fuel_port", "gas_stove_fuel_input_port"),
                   ("gas_stove_heat_output_port","heat_bus_heat_input_port_0"),
                   ("heat_bus_heat_output_port","cooking_demand_heat_port"),]

    env = esc.Environment(components=components,controllers=controllers,sensors=sensors,connections=connections)

    sim_config = esc.SimulationConfig(simulation_end_h=8760,time_step_h=1/60)

    sim = esc.Simulator(env, sim_config)

    results = sim.run()

    df_ports, df_controllers, df_sensors = results.to_dataframe()

    from grafici import generate_seasonal_plots

    generate_seasonal_plots(df_ports, df_sensors)

    print('Simulazione completata, yey!')

    assert df_ports is not None

if __name__ == "__main__":
    test_gas_only()