"""Performance tests for DemandRatioSensor and HotWaterDemandRatioSensor.

These tests are marked as 'slow' and should be skipped in normal test runs.
Run explicitly with: pytest tests/performance_tests/ --runslow

Tests verify:
1. Reference value constancy for 'custom' mode (generic) and 'iea' mode (HW-specific)
2. IEA profile values (S, M, L) match expected daily totals
3. Demand ratio accuracy as predictor of remaining daily DHW demand,
   using real Lampedusa DHW demand data (1 year, 15-min resolution)
"""

import os
import numpy as np
import pandas as pd
import pytest

from energy_system_control.sensors.sensors import DemandRatioSensor, HotWaterDemandRatioSensor

pytestmark = pytest.mark.slow

__TEST__ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STEPS_PER_DAY = 96  # 15-min resolution


def load_lampedusa_dhw():
    """Load Lampedusa DHW demand data (kWh per 15-min step)."""
    data_file = os.path.join(__TEST__, 'DATA', 'Lampedusa', 'dhw_demand_data.csv')
    df = pd.read_csv(data_file, sep=';')
    return df['DHW demand'].values


# ============================================================================
# REFERENCE CONSTANCY TESTS
# ============================================================================

class TestReferenceConstancy:
    """Verify that reference values remain constant for static modes."""

    def test_custom_reference_constant_generic(self):
        """Generic DemandRatioSensor custom mode: reference stays exactly as provided."""
        for val in [1.0, 5.845, 10.0, 23.26]:
            s = DemandRatioSensor('test', 'some_sensor',
                                  reference_mode='custom',
                                  reference_value_kWh=val)
            assert s._reference_kWh == float(val)
            for _ in range(5):
                assert s._get_reference_kWh() == float(val)

    def test_iea_profiles_constant(self):
        """HotWaterDemandRatioSensor IEA mode: reference is the profile daily sum and never changes."""
        expected = {'S': 2.1, 'M': 5.845, 'L': 11.55}
        for prof, exp in expected.items():
            s = HotWaterDemandRatioSensor('test', 'some_sensor',
                                          reference_mode='iea',
                                          iea_profile=prof)
            assert abs(s._reference_kWh - exp) < 0.01, \
                f"IEA {prof}: expected ~{exp}, got {s._reference_kWh}"
            for _ in range(5):
                ref = s._get_reference_kWh()
                assert abs(ref - exp) < 0.01, \
                    f"IEA {prof} reference changed: {ref} != {exp}"

    def test_iea_profiles_match_csv_sum(self):
        """IEA reference must equal the column sum of DHW_profiles_IEA.csv."""
        from importlib.resources import files
        path = files("energy_system_control.data") / "DHW_profiles_IEA.csv"
        df = pd.read_csv(path, sep=';', index_col=0)
        for prof in ['S', 'M', 'L']:
            csv_sum = float(df[prof].sum())
            s = HotWaterDemandRatioSensor('test', 'some_sensor',
                                          reference_mode='iea',
                                          iea_profile=prof)
            assert abs(s._reference_kWh - csv_sum) < 1e-9, \
                f"IEA {prof}: sensor={s._reference_kWh}, csv={csv_sum}"


# ============================================================================
# DEMAND RATIO ACCURACY ON LAMPEDUSA DATA
# ============================================================================

class TestDemandRatioAccuracyLampedusa:
    """Evaluate how well Q_REF * (1 - DemandRatio) predicts actual remaining
    daily DHW demand, using 1 year of Lampedusa data.

    For each timestep t within a day:
      - actual_cumulative(t) = sum of demand from day start to t
      - actual_remaining(t)  = sum of demand from t to day end
      - demand_ratio(t)      = actual_cumulative(t) / Q_REF
      - predicted_remaining  = Q_REF * (1 - demand_ratio(t))
      - error(t)             = predicted_remaining - actual_remaining(t)
    """

    @pytest.fixture(scope='class')
    def dhw_data(self):
        return load_lampedusa_dhw()

    @pytest.fixture(scope='class')
    def daily_totals(self, dhw_data):
        n_days = len(dhw_data) // STEPS_PER_DAY
        return np.array([dhw_data[d * STEPS_PER_DAY:(d + 1) * STEPS_PER_DAY].sum()
                         for d in range(n_days)])

    def _evaluate_mode(self, demand, daily_totals, q_ref_func):
        """Evaluate a reference mode over all timesteps."""
        n_days = len(demand) // STEPS_PER_DAY
        errors = []
        abs_errors = []
        rel_errors = []
        completed_totals = []

        for day in range(n_days):
            day_start = day * STEPS_PER_DAY
            day_end = day_start + STEPS_PER_DAY
            day_data = demand[day_start:day_end]
            daily_total = day_data.sum()
            cumulative = 0.0

            for step in range(STEPS_PER_DAY):
                q_ref = q_ref_func(day, cumulative, completed_totals)
                ratio = cumulative / q_ref if q_ref > 0 else 0.0
                predicted_remaining = q_ref * (1.0 - ratio)
                actual_remaining = day_data[step:].sum()

                err = predicted_remaining - actual_remaining
                errors.append(err)
                abs_errors.append(abs(err))
                if actual_remaining > 0.01:
                    rel_errors.append(abs(err) / actual_remaining)

                cumulative += day_data[step]

            completed_totals.append(daily_total)

        errors = np.array(errors)
        abs_errors = np.array(abs_errors)
        rel_errors = np.array(rel_errors) if rel_errors else np.array([0.0])

        return {
            'mae_kWh': float(np.mean(abs_errors)),
            'rmse_kWh': float(np.sqrt(np.mean(errors ** 2))),
            'mean_bias_kWh': float(np.mean(errors)),
            'mape_pct': float(np.mean(rel_errors) * 100),
            'max_abs_err_kWh': float(np.max(abs_errors)),
        }

    def test_custom_mode_accuracy(self, dhw_data, daily_totals):
        """Custom mode: use the mean daily total as fixed reference."""
        q_ref = float(np.mean(daily_totals))
        metrics = self._evaluate_mode(dhw_data, daily_totals, lambda d, c, t: q_ref)
        print(f"\n[Custom, Q_REF={q_ref:.2f} kWh] MAE={metrics['mae_kWh']:.3f} kWh, "
              f"RMSE={metrics['rmse_kWh']:.3f} kWh, MAPE={metrics['mape_pct']:.1f}%, "
              f"bias={metrics['mean_bias_kWh']:.3f} kWh")
        assert metrics['mae_kWh'] < q_ref

    def test_iea_m_mode_accuracy(self, dhw_data, daily_totals):
        """IEA M profile (5.845 kWh) as reference against Lampedusa data."""
        q_ref = 5.845
        metrics = self._evaluate_mode(dhw_data, daily_totals, lambda d, c, t: q_ref)
        print(f"\n[IEA-M, Q_REF={q_ref} kWh] MAE={metrics['mae_kWh']:.3f} kWh, "
              f"RMSE={metrics['rmse_kWh']:.3f} kWh, MAPE={metrics['mape_pct']:.1f}%, "
              f"bias={metrics['mean_bias_kWh']:.3f} kWh")
        assert metrics['mae_kWh'] > 0

    def test_previous_day_mode_accuracy(self, dhw_data, daily_totals):
        metrics = self._evaluate_mode(
            dhw_data, daily_totals,
            lambda d, c, t: t[-1] if t else 1.0)
        print(f"\n[PreviousDay] MAE={metrics['mae_kWh']:.3f} kWh, "
              f"RMSE={metrics['rmse_kWh']:.3f} kWh, MAPE={metrics['mape_pct']:.1f}%, "
              f"bias={metrics['mean_bias_kWh']:.3f} kWh")
        assert metrics['mae_kWh'] < float(np.mean(daily_totals))

    def test_past_average_mode_accuracy(self, dhw_data, daily_totals):
        metrics = self._evaluate_mode(
            dhw_data, daily_totals,
            lambda d, c, t: float(np.mean(t)) if t else 1.0)
        print(f"\n[PastAverage] MAE={metrics['mae_kWh']:.3f} kWh, "
              f"RMSE={metrics['rmse_kWh']:.3f} kWh, MAPE={metrics['mape_pct']:.1f}%, "
              f"bias={metrics['mean_bias_kWh']:.3f} kWh")
        assert metrics['mae_kWh'] < float(np.mean(daily_totals))

    def test_comparison_all_modes(self, dhw_data, daily_totals):
        """Compare all four modes side by side."""
        q_ref_custom = float(np.mean(daily_totals))
        modes = {
            'custom(mean)': lambda d, c, t: q_ref_custom,
            'iea_M': lambda d, c, t: 5.845,
            'previous_day': lambda d, c, t: t[-1] if t else 1.0,
            'past_average': lambda d, c, t: float(np.mean(t)) if t else 1.0,
        }
        print("\n" + "=" * 80)
        print("DEMAND RATIO ACCURACY COMPARISON (Lampedusa, 365 days)")
        print("=" * 80)
        print(f"{'Mode':<20} {'MAE kWh':>10} {'RMSE kWh':>10} "
              f"{'MAPE %':>8} {'Bias kWh':>10} {'MaxErr':>10}")
        print("-" * 80)
        results = {}
        for name, func in modes.items():
            m = self._evaluate_mode(dhw_data, daily_totals, func)
            results[name] = m
            print(f"{name:<20} {m['mae_kWh']:>10.3f} {m['rmse_kWh']:>10.3f} "
                  f"{m['mape_pct']:>8.1f} {m['mean_bias_kWh']:>10.3f} "
                  f"{m['max_abs_err_kWh']:>10.3f}")
        assert results['previous_day']['mae_kWh'] < results['iea_M']['mae_kWh']
        assert results['past_average']['mae_kWh'] < results['iea_M']['mae_kWh']


# ============================================================================
# SENSOR-LEVEL VERIFICATION (in-simulation)
# ============================================================================

class TestSensorInSimulation:
    """Verify the sensor produces correct ratios when run in a real simulation."""

    def _build_env(self, ratio_sensor):
        import energy_system_control as esc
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

    def test_ratio_at_end_of_day_matches_iea_total(self):
        """IEA-M demand + IEA-M reference → end-of-day ratio ≈ 1.0."""
        import energy_system_control as esc
        sensor = HotWaterDemandRatioSensor('demand_ratio', 'dhw_heat_sensor',
                                           reference_mode='iea', iea_profile='M')
        env = self._build_env(sensor)
        cfg = esc.SimulationConfig(
            time_start_h=0.0, simulation_end_h=24.0,
            time_step_h=15 / 60,
            simulation_start_datetime=pd.Timestamp('2025-03-21')
        )
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        final_ratio = ratios.iloc[-1]
        print(f"\nEnd-of-day ratio (IEA-M demand, IEA-M ref): {final_ratio:.4f}")
        assert 0.7 < final_ratio < 1.3

    def test_custom_reference_in_simulation(self):
        """Custom reference = 2x IEA-M total → end-of-day ratio ≈ 0.5."""
        import energy_system_control as esc
        sensor = DemandRatioSensor('demand_ratio', 'dhw_heat_sensor',
                                   reference_mode='custom',
                                   reference_value_kWh=5.845 * 2)
        env = self._build_env(sensor)
        cfg = esc.SimulationConfig(
            time_start_h=0.0, simulation_end_h=24.0,
            time_step_h=15 / 60,
            simulation_start_datetime=pd.Timestamp('2025-03-21')
        )
        results = esc.Simulator(env, cfg).run()
        _, _, df = results.to_dataframe()
        ratios = df['demand_ratio'].dropna()
        final_ratio = ratios.iloc[-1]
        print(f"\nEnd-of-day ratio (IEA-M demand, 2x custom ref): {final_ratio:.4f}")
        assert 0.3 < final_ratio < 0.7
