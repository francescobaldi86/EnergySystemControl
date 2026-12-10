import pytest
import math
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext, EnvironmentalData

# ============================================================================
# ResistanceHeater
# ============================================================================

class TestResistanceHeater:
    """Tests for ResistanceHeater (controlled_components/other_heat_sources.py)."""

    def test_init(self):
        rh = esc.ResistanceHeater(name='heater', Qdot_max=3.0, efficiency=0.98)
        assert rh.name == 'heater'
        assert rh.Qdot_out == 3.0
        assert rh.efficiency == 0.98

    def test_get_heat_output(self):
        rh = esc.ResistanceHeater(name='heater', Qdot_max=5.0, efficiency=1.0)
        state = SimulationState()
        assert rh.get_heat_output(state) == 5.0

    def test_get_efficiency(self):
        rh = esc.ResistanceHeater(name='heater', Qdot_max=3.0, efficiency=0.95)
        state = SimulationState()
        assert rh.get_efficiency(state) == 0.95

    def test_in_simulation(self):
        """ResistanceHeater in a simple DHW system."""
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.ResistanceHeater(name='heater', Qdot_max=3.0, efficiency=0.99),
            esc.HotWaterStorage(name='tank', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [esc.TankTemperatureSensor('temp_sensor', 'tank')]
        controllers = [esc.HeaterControllerWithBandwidth('ctrl', 'heater', 'temp_sensor', 45, 5)]
        connections = [
            ('demand_DHW_fluid_port', 'tank_hot_water_output_port'),
            ('heater_heat_output_port', 'tank_main_heat_input_port'),
            ('heater_electricity_input_port', 'grid_electricity_port'),
            ('tank_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        env = esc.Environment(components=components, controllers=controllers,
                              sensors=sensors, connections=connections)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0,
                                   time_step_h=15 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        assert 'temp_sensor' in df.columns
        assert len(df) > 0
