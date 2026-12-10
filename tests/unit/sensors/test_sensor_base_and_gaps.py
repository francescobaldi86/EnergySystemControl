"""Tests covering gaps in sensors.py coverage:

- HeatPowerSensor direct tests (flow_type='heat')
- PowerSensor scale_factor parameter
- PowerSensor time_id==0 returns 0.0
- PortSensor with Port object (not just string)
- ComponentSensor._get_component() error path
- Sensor.reset() / Sensor.initialize()
- DemandRatioSensor edge cases: no datetime fallback, reset()
- HotWaterDemandRatioSensor dynamic modes in simulation
"""

import pytest
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sensors.sensors import (
    Sensor, PortSensor, ComponentSensor, PowerSensor,
    HeatPowerSensor, ElectricPowerSensor, FlowTemperatureSensor,
    DemandRatioSensor, HotWaterDemandRatioSensor,
)
from energy_system_control.core.port import Port
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import EnvironmentalData, InitContext


# ============================================================================
# HeatPowerSensor — direct tests
# ============================================================================

class TestHeatPowerSensor:
    """Direct tests for HeatPowerSensor (flow_type='heat')."""

    def test_initialization(self):
        s = HeatPowerSensor('heat_sensor', 'some_port')
        assert s.name == 'heat_sensor'
        assert s.flow_type == 'heat'
        assert s.scale_factor == 1.0

    def test_measures_heat_flow_in_simulation(self):
        """HeatPowerSensor should read the 'heat' flow from a DHW demand port."""
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
            esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='electric_grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [
            esc.TankTemperatureSensor('temp_sensor', 'hot_water_storage'),
            HeatPowerSensor('heat_sensor', 'demand_DHW_fluid_port'),
        ]
        controllers = [
            esc.HeaterControllerWithBandwidth('hp_ctrl', 'heat_pump', 'temp_sensor', 45, 5),
        ]
        connections = [
            ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
            ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
            ('heat_pump_electricity_input_port', 'electric_grid_electricity_port'),
            ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        env = esc.Environment(components=components, controllers=controllers,
                              sensors=sensors, connections=connections)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0,
                                   time_step_h=15 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        heat = df['heat_sensor'].dropna()
        assert len(heat) > 0
        # Heat flow should be non-negative (demand consumes heat)
        assert (heat >= -1e-6).all()
        # At least some positive values during the day
        assert heat.max() > 0


# ============================================================================
# PowerSensor — scale_factor and time_id==0
# ============================================================================

class TestPowerSensorGaps:
    """Tests for PowerSensor parameters and edge cases not covered elsewhere."""

    def test_scale_factor_stored(self):
        s = PowerSensor('p', 'port', flow_type='electricity', scale_factor=2.5)
        assert s.scale_factor == 2.5

    def test_default_scale_factor(self):
        s = PowerSensor('p', 'port', flow_type='electricity')
        assert s.scale_factor == 1.0

    def _make_port(self, name='some_port'):
        port = Port(name=name, layers={'electricity': None})
        port.flows['electricity'] = 5.0
        port.T = 300.0
        return port

    def test_time_id_zero_returns_zero(self):
        """PowerSensor.measure() at time_id==0 must return 0.0."""
        s = ElectricPowerSensor('p', 'some_port')
        port = self._make_port()

        class MockEnv:
            ports = {'some_port': port}
            def resolve_port(self, spec):
                return port

        state = SimulationState()
        state.time_id = 0
        state.time = 0.0
        state.time_step = 3600.0

        s._resolve_refs(MockEnv())
        val = s.measure(MockEnv(), state)
        assert val == 0.0, "At time_id==0, PowerSensor must return 0.0"

    def test_time_id_nonzero_reads_flow(self):
        """PowerSensor.measure() at time_id>0 reads the port flow."""
        s = ElectricPowerSensor('p', 'some_port')
        port = self._make_port()
        port.flows['electricity'] = -3.0

        class MockEnv:
            ports = {'some_port': port}
            def resolve_port(self, spec):
                return port

        state = SimulationState()
        state.time_id = 1
        state.time = 3600.0
        state.time_step = 3600.0

        s._resolve_refs(MockEnv())
        val = s.measure(MockEnv(), state)
        assert val == -3.0


# ============================================================================
# PortSensor with Port object
# ============================================================================

class TestPortSensorWithObject:
    """PortSensor should accept a Port object directly, not just a string."""

    def test_port_object_in_constructor(self):
        port = Port(name='my_port', layers={'electricity': None})
        s = FlowTemperatureSensor('ft', port)
        assert s._port is port
        assert s.port_name == 'my_port'


# ============================================================================
# ComponentSensor — error path
# ============================================================================

class TestComponentSensorErrorPath:
    """_get_component should raise KeyError for unknown component."""

    def test_unknown_component_raises(self):
        from energy_system_control.sensors.sensors import SOCSensor
        s = SOCSensor('soc', 'nonexistent_component')

        class MockEnv:
            components = {}

        with pytest.raises(KeyError, match="unknown component"):
            s._get_component(MockEnv())


# ============================================================================
# Sensor base — reset and initialize
# ============================================================================

class TestSensorBase:
    """Test Sensor.reset() and Sensor.initialize() on concrete sensors."""

    def test_reset_sets_measurement_to_none(self):
        s = ElectricPowerSensor('p', 'port')
        s.current_measurement = 5.0
        s.reset()
        assert s.current_measurement is None

    def test_demand_ratio_reset_clears_state(self):
        s = DemandRatioSensor('dr', 'src', reference_mode='custom', reference_value_kWh=10.0)
        s._cumulative_today_kWh = 5.0
        s._daily_totals_kWh = [3.0, 4.0]
        s._current_day = 2
        s.current_measurement = 0.5
        s.reset()
        assert s._cumulative_today_kWh == 0.0
        assert s._daily_totals_kWh == []
        assert s._current_day is None
        assert s.current_measurement is None


# ============================================================================
# DemandRatioSensor — edge cases
# ============================================================================

class TestDemandRatioSensorEdgeCases:
    """Edge cases for DemandRatioSensor not covered in the main test file."""

    def test_get_current_day_fallback_no_datetime(self):
        """Without simulation_start_datetime, day = time // 86400."""
        s = DemandRatioSensor('dr', 'src', reference_mode='custom', reference_value_kWh=10.0)
        state = SimulationState()
        state.simulation_start_datetime = None
        state.time = 0.0
        assert s._get_current_day(state) == 0
        state.time = 86399.0
        assert s._get_current_day(state) == 0
        state.time = 86400.0
        assert s._get_current_day(state) == 1
        state.time = 172800.0
        assert s._get_current_day(state) == 2

    def test_get_current_day_with_datetime_crossing_midnight(self):
        """With datetime starting at 23:00, +2h crosses to next day."""
        s = DemandRatioSensor('dr', 'src', reference_mode='custom', reference_value_kWh=10.0)
        state = SimulationState()
        state.simulation_start_datetime = pd.Timestamp('2025-03-21 23:00:00')
        state.time = 0.0
        assert s._get_current_day(state) == 0
        state.time = 2 * 3600.0  # 01:00 next day
        assert s._get_current_day(state) == 1

    def test_measure_raises_on_none_power(self):
        """If source sensor returns None, measure() must raise ValueError."""
        s = DemandRatioSensor('dr', 'src', reference_mode='custom', reference_value_kWh=10.0)

        class NoneSensor(Sensor):
            def __init__(self, name):
                super().__init__(name)
                self.current_measurement = None

            def measure(self, environment, state):
                return None

        src = NoneSensor('src')

        class MockEnv:
            sensors = {'src': src}

        state = SimulationState()
        state.time = 0.0
        state.time_step = 900.0
        state.simulation_start_datetime = pd.Timestamp('2025-01-01')

        s._source_sensor = src
        with pytest.raises(ValueError, match="did not return a valid measurement"):
            s.measure(MockEnv(), state)

    def test_missing_source_sensor_raises(self):
        """If source sensor is not in environment, measure() must raise ValueError."""
        s = DemandRatioSensor('dr', 'missing_sensor', reference_mode='custom', reference_value_kWh=10.0)

        class MockEnv:
            sensors = {}

        state = SimulationState()
        state.time = 0.0
        state.time_step = 900.0
        with pytest.raises(ValueError, match="not found"):
            s.measure(MockEnv(), state)


# ============================================================================
# HotWaterDemandRatioSensor — dynamic modes in simulation
# ============================================================================

class TestHotWaterDemandRatioSensorDynamic:
    """Test previous_day and past_average modes for HotWaterDemandRatioSensor."""

    def _build_and_run(self, mode):
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
            esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='electric_grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [
            esc.TankTemperatureSensor('temp_sensor', 'hot_water_storage'),
            esc.HotWaterDemandSensor('dhw_heat_sensor', 'demand_DHW'),
            HotWaterDemandRatioSensor('demand_ratio', 'dhw_heat_sensor', reference_mode=mode),
        ]
        controllers = [esc.HeaterControllerWithBandwidth('hp_ctrl', 'heat_pump', 'temp_sensor', 45, 5)]
        connections = [
            ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
            ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
            ('heat_pump_electricity_input_port', 'electric_grid_electricity_port'),
            ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        env = esc.Environment(components=components, controllers=controllers,
                              sensors=sensors, connections=connections)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0 * 3,
                                   time_step_h=5 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        return df['demand_ratio'].dropna(), env.sensors['demand_ratio']

    def test_previous_day_mode(self):
        ratios, sensor = self._build_and_run('previous_day')
        assert len(sensor._daily_totals_kWh) >= 2
        assert (ratios >= 0).all()
        assert np.isfinite(ratios).all()

    def test_past_average_mode(self):
        ratios, sensor = self._build_and_run('past_average')
        assert len(sensor._daily_totals_kWh) >= 2
        assert (ratios >= 0).all()
        assert np.isfinite(ratios).all()
