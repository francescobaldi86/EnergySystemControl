"""Tests for DemandRatioSensor and HotWaterDemandRatioSensor."""

import pytest
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sensors.sensors import DemandRatioSensor, HotWaterDemandRatioSensor


def _build_dhw_env(ratio_sensor):
    """Build a DHW environment with a HotWaterDemandSensor as source."""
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
        ratio_sensor,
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
    return esc.Environment(components=components, controllers=controllers,
                           sensors=sensors, connections=connections)


def _build_heat_power_env(ratio_sensor):
    """Build a DHW environment where the source is a HeatPowerSensor (not HotWaterDemandSensor).
    Used to prove the generic DemandRatioSensor works with any power-type sensor."""
    components = [
        esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
        esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
        esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
        esc.ElectricityGrid(name='electric_grid'),
        esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
    ]
    sensors = [
        esc.TankTemperatureSensor('temp_sensor', 'hot_water_storage'),
        esc.HeatPowerSensor('heat_power_src', 'demand_DHW_fluid_port'),
        ratio_sensor,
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
    return esc.Environment(components=components, controllers=controllers,
                           sensors=sensors, connections=connections)


# ============================================================================
# Generic DemandRatioSensor — validation
# ============================================================================

class TestDemandRatioSensorValidation:
    """Constructor validation for the generic DemandRatioSensor."""

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="reference_mode"):
            DemandRatioSensor('s', 'some_sensor', reference_mode='bogus')

    def test_iea_not_allowed_in_generic(self):
        """The generic sensor must reject 'iea' mode."""
        with pytest.raises(ValueError, match="reference_mode"):
            DemandRatioSensor('s', 'some_sensor', reference_mode='iea')

    def test_custom_requires_value(self):
        with pytest.raises(ValueError, match="reference_value_kWh"):
            DemandRatioSensor('s', 'some_sensor', reference_mode='custom')

    def test_custom_rejects_non_positive(self):
        with pytest.raises(ValueError, match="reference_value_kWh"):
            DemandRatioSensor('s', 'some_sensor', reference_mode='custom', reference_value_kWh=0)
        with pytest.raises(ValueError, match="reference_value_kWh"):
            DemandRatioSensor('s', 'some_sensor', reference_mode='custom', reference_value_kWh=-3)

    def test_dynamic_modes_no_reference_needed(self):
        s1 = DemandRatioSensor('s', 'some_sensor', reference_mode='previous_day')
        assert s1._reference_kWh is None
        s2 = DemandRatioSensor('s', 'some_sensor', reference_mode='past_average')
        assert s2._reference_kWh is None

    def test_source_sensor_accepts_object(self):
        src = esc.HotWaterDemandSensor('src', 'demand_DHW')
        s = DemandRatioSensor('ratio', src, reference_mode='custom', reference_value_kWh=5.0)
        assert s.source_sensor_name == 'src'
        assert s._source_sensor is src


# ============================================================================
# Generic DemandRatioSensor — in-simulation (DHW source)
# ============================================================================

class TestDemandRatioSensorCustom:
    """Custom mode in a full simulation with a HotWaterDemandSensor as source."""

    def test_custom_mode_runs_and_ratio_increases(self):
        sensor = DemandRatioSensor('demand_ratio', 'dhw_heat_sensor',
                                   reference_mode='custom', reference_value_kWh=5.845)
        env = _build_dhw_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0 * 3,
                                   time_step_h=5 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        assert len(ratios) > 0
        assert ratios.iloc[-1] > ratios.iloc[0] or ratios.iloc[0] == 0
        assert ratios.max() < 5.0

    def test_end_of_day_ratio_matches_reference(self):
        """IEA-M demand with custom ref = IEA-M total → end-of-day ratio ≈ 1.0."""
        sensor = DemandRatioSensor('demand_ratio', 'dhw_heat_sensor',
                                   reference_mode='custom', reference_value_kWh=5.845)
        env = _build_dhw_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0,
                                   time_step_h=15 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        assert 0.7 < ratios.iloc[-1] < 1.3


# ============================================================================
# Generic DemandRatioSensor — in-simulation (Electric PowerSensor source)
# ============================================================================

class TestDemandRatioSensorGenericPower:
    """Verify the generic sensor works with any power-type source sensor (HeatPowerSensor)."""

    def test_generic_with_heat_power_sensor(self):
        """Generic DemandRatioSensor works with a HeatPowerSensor source.
        Note: HeatPowerSensor measures total enthalpy flow (not net delta-T),
        so the ratio will differ from the HotWaterDemandSensor case — we only
        verify the sensor runs and produces valid output."""
        sensor = DemandRatioSensor('demand_ratio', 'heat_power_src',
                                   reference_mode='custom', reference_value_kWh=50.0)
        env = _build_heat_power_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0,
                                   time_step_h=15 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        assert len(ratios) > 0
        assert (ratios >= 0).all()
        assert np.isfinite(ratios).all()
        assert ratios.iloc[-1] > ratios.iloc[0] or ratios.iloc[0] == 0


# ============================================================================
# Dynamic modes
# ============================================================================

class TestDemandRatioSensorDynamic:
    """previous_day and past_average modes over a multi-day simulation."""

    def _run(self, mode):
        sensor = DemandRatioSensor('demand_ratio', 'dhw_heat_sensor', reference_mode=mode)
        env = _build_dhw_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0 * 3,
                                   time_step_h=5 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        return df['demand_ratio'].dropna(), env.sensors['demand_ratio']

    def test_previous_day_mode(self):
        ratios, sensor = self._run('previous_day')
        assert len(sensor._daily_totals_kWh) >= 2
        assert (ratios >= 0).all()
        assert np.isfinite(ratios).all()

    def test_past_average_mode(self):
        ratios, sensor = self._run('past_average')
        assert len(sensor._daily_totals_kWh) >= 2
        assert (ratios >= 0).all()
        assert np.isfinite(ratios).all()


# ============================================================================
# HotWaterDemandRatioSensor — validation
# ============================================================================

class TestHotWaterDemandRatioSensorValidation:
    """Validation specific to HotWaterDemandRatioSensor."""

    def test_iea_mode_loads_profile_m(self):
        s = HotWaterDemandRatioSensor('dr', 'dhw_heat_sensor',
                                      reference_mode='iea', iea_profile='M')
        assert abs(s._reference_kWh - 5.845) < 0.01
        assert s.reference_mode == 'iea'

    def test_iea_mode_loads_profile_s(self):
        s = HotWaterDemandRatioSensor('dr', 'dhw_heat_sensor',
                                      reference_mode='iea', iea_profile='S')
        assert abs(s._reference_kWh - 2.1) < 0.01

    def test_iea_mode_loads_profile_l(self):
        s = HotWaterDemandRatioSensor('dr', 'dhw_heat_sensor',
                                      reference_mode='iea', iea_profile='L')
        assert abs(s._reference_kWh - 11.55) < 0.01

    def test_iea_invalid_profile(self):
        with pytest.raises(ValueError, match="must be one of"):
            HotWaterDemandRatioSensor('dr', 'dhw_heat_sensor',
                                      reference_mode='iea', iea_profile='XXL')

    def test_iea_missing_profile(self):
        with pytest.raises(ValueError, match="iea_profile"):
            HotWaterDemandRatioSensor('dr', 'dhw_heat_sensor', reference_mode='iea')

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="reference_mode"):
            HotWaterDemandRatioSensor('dr', 'dhw_heat_sensor', reference_mode='bogus')

    def test_rejects_non_heat_sensor(self):
        """HotWaterDemandRatioSensor must reject a non-heat source sensor (e.g. TankTemperatureSensor)."""
        sensor = HotWaterDemandRatioSensor('dr', 'temp_sensor',
                                           reference_mode='custom', reference_value_kWh=10.0)
        env = _build_dhw_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=1.0,
                                   time_step_h=1.0,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        with pytest.raises(TypeError, match="HotWaterDemandSensor or HeatPowerSensor"):
            esc.Simulator(env, cfg).run()


# ============================================================================
# HotWaterDemandRatioSensor — in-simulation
# ============================================================================

class TestHotWaterDemandRatioSensorSimulation:

    def test_iea_mode_in_simulation(self):
        sensor = HotWaterDemandRatioSensor('demand_ratio', 'dhw_heat_sensor',
                                           reference_mode='iea', iea_profile='M')
        env = _build_dhw_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0 * 2,
                                   time_step_h=5 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        assert len(ratios) > 0
        assert ratios.iloc[-1] > 0.3

    def test_end_of_day_ratio_iea_match(self):
        """IEA-M demand + IEA-M reference → end-of-day ratio ≈ 1.0."""
        sensor = HotWaterDemandRatioSensor('demand_ratio', 'dhw_heat_sensor',
                                           reference_mode='iea', iea_profile='M')
        env = _build_dhw_env(sensor)
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0,
                                   time_step_h=15 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        assert 0.7 < ratios.iloc[-1] < 1.3

    def test_accepts_heat_power_sensor(self):
        """HotWaterDemandRatioSensor should also accept a HeatPowerSensor."""
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
            esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='electric_grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [
            esc.TankTemperatureSensor('temp_sensor', 'hot_water_storage'),
            esc.HeatPowerSensor('heat_sensor', 'demand_DHW_fluid_port'),
            HotWaterDemandRatioSensor('demand_ratio', 'heat_sensor',
                                      reference_mode='custom', reference_value_kWh=5.845),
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
        cfg = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0,
                                   time_step_h=15 / 60,
                                   simulation_start_datetime=pd.Timestamp('2025-03-21'))
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        assert len(ratios) > 0
        assert ratios.iloc[-1] > 0.3
