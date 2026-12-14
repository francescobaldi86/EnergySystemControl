# test_prediction_size.py
"""Tests for the fixed prediction horizon of predictors (prediction_horizon_h,
set at creation and read-only), for Predictor.get_prediction_size(), and for
its use when inferring the state dimension (DQN network input size) of the
RL controller."""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from energy_system_control.controllers.predictors import (
    OfflineForecastPredictor,
    DailyProfilePredictor,
    PerfectTimeSeriesPredictor,
    MLBasedPredictor,
    AutocorrPredictor,
    ProfileARPredictor,
)
from energy_system_control.controllers.RL.RLcontrollers import DoubleDeepQLearningController
from energy_system_control.controllers.RL.reward_functions import TemperatureMinMaxReward
from energy_system_control.core.base_classes import InitContext, TimeSeriesData
from energy_system_control.sensors.sensors import SensorWithMemory
from tests.utils import MockSensor

# The simulation_state fixture uses time_step_h = 0.25 -> 900 s -> 4 steps per hour
STEPS_PER_HOUR = 4


def make_ctx(simulation_state, sensors=None, predictors=None, components=None):
    env = SimpleNamespace(
        sensors=sensors or {},
        predictors=predictors or {},
        components=components or {},
    )
    return InitContext(environment=env, state=simulation_state)


class TestFixedHorizon:
    """The prediction horizon is a constructor argument and is read-only."""

    def test_horizon_is_read_only(self, mock_init_context, forecast_df):
        predictor = OfflineForecastPredictor(
            name="p", forecast_df=forecast_df, variable_to_predict="DHI",
            prediction_horizon_h=2,
        )
        predictor.initialize(mock_init_context)
        assert predictor.prediction_horizon_h == 2
        with pytest.raises(AttributeError):
            predictor.prediction_horizon_h = 5
        # predict() no longer accepts a horizon argument
        with pytest.raises(TypeError):
            predictor.predict(horizon_h=5, state=mock_init_context.state)

    def test_invalid_horizon_raises_at_creation(self, forecast_df):
        with pytest.raises(ValueError, match="prediction_horizon_h"):
            OfflineForecastPredictor(
                name="p", forecast_df=forecast_df, variable_to_predict="DHI",
                prediction_horizon_h=0,
            )

    def test_uninitialized_predictor_raises(self, forecast_df):
        predictor = OfflineForecastPredictor(
            name="p", forecast_df=forecast_df, variable_to_predict="DHI",
            prediction_horizon_h=2,
        )
        with pytest.raises(ValueError, match="not been initialized"):
            predictor.get_prediction_size()


class TestOfflineForecastPredictorSize:
    def test_single_variable_matches_predict_output(self, mock_init_context, forecast_df, simulation_state):
        predictor = OfflineForecastPredictor(
            name="p", forecast_df=forecast_df, variable_to_predict="DHI",
            prediction_horizon_h=2,
        )
        predictor.initialize(mock_init_context)
        size = predictor.get_prediction_size()
        assert size == 2 * STEPS_PER_HOUR
        predictions = predictor.predict(simulation_state)
        assert len(predictions) == size

    def test_multiple_variables(self, mock_init_context, forecast_df):
        predictor = OfflineForecastPredictor(
            name="p", forecast_df=forecast_df, variable_to_predict=["DHI", "DNI"],
            prediction_horizon_h=2,
        )
        predictor.initialize(mock_init_context)
        assert predictor.get_prediction_size() == 2 * STEPS_PER_HOUR * 2


class TestDailyProfilePredictorSize:
    def _make(self, variable_to_predict="power", prediction_horizon_h=24.0):
        profile = pd.DataFrame(
            index=np.arange(start=0.0, stop=24.0, step=1.0),
            data={"power": np.random.rand(24), "other": np.random.rand(24)},
        )
        return DailyProfilePredictor(
            name="p", variable_to_predict=variable_to_predict, profile=profile,
            prediction_horizon_h=prediction_horizon_h,
        )

    def test_size_matches_predict_output(self, simulation_state):
        predictor = self._make(prediction_horizon_h=2.0)
        predictor.initialize(make_ctx(simulation_state))
        size = predictor.get_prediction_size()
        assert size == 2 * STEPS_PER_HOUR
        predictions = predictor.predict(simulation_state)
        assert len(predictions) == size

    def test_default_horizon_is_24h(self, simulation_state):
        predictor = self._make()
        predictor.initialize(make_ctx(simulation_state))
        # The daily profile repeats over 24 h by default
        assert predictor.get_prediction_size() == 24 * STEPS_PER_HOUR

    def test_multiple_variables(self, simulation_state):
        predictor = self._make(variable_to_predict=["power", "other"], prediction_horizon_h=2.0)
        predictor.initialize(make_ctx(simulation_state))
        assert predictor.get_prediction_size() == 2 * STEPS_PER_HOUR * 2


class TestPerfectTimeSeriesPredictorSize:
    def test_1d_data(self, simulation_state):
        idx = pd.date_range("2026-01-01", periods=96 * 4, freq="15min")
        raw = pd.Series(np.random.rand(96 * 4), index=idx)
        ts_data = TimeSeriesData(raw=raw, time_alignment="datetime", var_type="power", var_unit="kW")
        predictor = PerfectTimeSeriesPredictor(
            name="p", data_source="external data", prediction_horizon_h=2,
            ts_data=ts_data, variable_to_predict=None,
        )
        predictor.resample_data(
            time_step_h=0.25, simulation_end_h=96,
            simulation_start_datetime=pd.Timestamp("2026-01-01"),
        )
        predictor.initialize(make_ctx(simulation_state))
        size = predictor.get_prediction_size()
        assert size == 2 * STEPS_PER_HOUR
        predictions = predictor.predict(simulation_state)
        assert predictions.size == size

    def test_2d_data_contributes_all_columns(self, simulation_state):
        ts_data = TimeSeriesData(raw=None, time_alignment="datetime", var_type="power", var_unit="kW")
        predictor = PerfectTimeSeriesPredictor(
            name="p", data_source="external data", prediction_horizon_h=2,
            ts_data=ts_data, variable_to_predict=None,
        )
        predictor.initialize(make_ctx(simulation_state))
        predictor.data = np.random.rand(96 * 4, 3)  # 3 variables
        size = predictor.get_prediction_size()
        assert size == 2 * STEPS_PER_HOUR * 3
        predictions = predictor.predict(simulation_state)
        assert predictions.size == size


class TestFixedHorizonPredictorsSize:
    """MLBased/Autocorr/ProfileAR predictors return the full configured horizon."""

    def test_ml_predictor(self, init_context_ml, simulation_state):
        predictor = MLBasedPredictor(
            prediction_horizon_h=2, sensor_name="test_sensor", model_type="tree",
            window_size_h=1, buffer_size_h=10, retrain_interval_h=2, min_sample_size_h=4,
        )
        predictor.initialize(init_context_ml)
        assert predictor.get_prediction_size() == 2 * STEPS_PER_HOUR
        predictions = predictor.predict(simulation_state)
        assert len(predictions) == 2 * STEPS_PER_HOUR

    def test_autocorr_predictor(self, init_context_autocorr, simulation_state):
        predictor = AutocorrPredictor(
            sensor_name="test_sensor", prediction_horizon_h=2, lags_h=[1, 24]
        )
        predictor.initialize(init_context_autocorr)
        assert predictor.get_prediction_size() == 2 * STEPS_PER_HOUR
        predictions = predictor.predict(simulation_state)
        assert len(predictions) == 2 * STEPS_PER_HOUR

    def test_profile_ar_predictor(self, init_context_autocorr, simulation_state):
        predictor = ProfileARPredictor(
            prediction_horizon_h=2, sensor_name="test_sensor"
        )
        predictor.initialize(init_context_autocorr)
        assert predictor.get_prediction_size() == 2 * STEPS_PER_HOUR
        predictions = predictor.predict(simulation_state)
        assert len(predictions) == 2 * STEPS_PER_HOUR


class TestDDQNStateDimInference:
    """The DQN controller must build its network with an input size equal to the
    flattened state vector: sensor measurement sizes + prediction sizes."""

    def test_state_dim_inferred_from_sensors_and_predictors(self, simulation_state):
        temp_sensor = MockSensor("temp_sensor", [300.0] * 400)
        mem_sensor = SensorWithMemory(
            name="mem_sensor", source_sensor_name="temp_sensor",
            lookback_time=12.0, n_samples=8,
        )
        profile = pd.DataFrame(
            index=np.arange(start=0.0, stop=24.0, step=1.0),
            data={"demand": np.random.rand(24)},
        )
        demand_pred = DailyProfilePredictor(
            name="demand_pred", variable_to_predict="demand", profile=profile,
            prediction_horizon_h=1,
        )

        env = SimpleNamespace(
            components={"heat_pump": SimpleNamespace(name="heat_pump")},
            sensors={"temp_sensor": temp_sensor, "mem_sensor": mem_sensor},
            predictors={"demand_pred": demand_pred},
        )
        ctx = InitContext(environment=env, state=simulation_state)

        # Mimic the simulator order: sensors and predictors initialize before controllers
        temp_sensor.measure(env, simulation_state)
        mem_sensor.measure(env, simulation_state)
        demand_pred.initialize(ctx)

        controller = DoubleDeepQLearningController(
            name="ddqn",
            sensors={"temperature": "temp_sensor", "history": "mem_sensor"},
            predictors={"demand": "demand_pred"},
            actions={"heat_pump": [0, 1]},
            state_dim=None,  # auto-infer
            exploration_policy={"type": "epsilon-greedy", "config info": {}},
            reward_function=TemperatureMinMaxReward(
                sensor_name="temp_sensor", min_temp=40, max_temp=60
            ),
            agent_config_info={"epsilon": 0.3, "buffer_size": 50, "batch_size": 4, "hidden_layers": [8]},
        )
        controller.initialize(ctx)

        # 1 scalar sensor + 8 memory samples + 4 prediction steps (1 h horizon at 900 s)
        expected = 1 + 8 + 1 * STEPS_PER_HOUR
        assert controller.state_dim == expected
        assert controller.agent.state_dim == expected
        assert controller.agent.online_net.net[0].in_features == expected

        # The state vector built at runtime must match the network input size
        controller.get_obs(env, simulation_state)
        rl_state = controller.preprocess_state(simulation_state)
        assert len(rl_state) == expected

    def test_explicit_state_dim_is_kept(self, simulation_state):
        temp_sensor = MockSensor("temp_sensor", [300.0] * 400)
        env = SimpleNamespace(
            components={"heat_pump": SimpleNamespace(name="heat_pump")},
            sensors={"temp_sensor": temp_sensor},
            predictors={},
        )
        ctx = InitContext(environment=env, state=simulation_state)
        temp_sensor.measure(env, simulation_state)

        controller = DoubleDeepQLearningController(
            name="ddqn",
            sensors={"temperature": "temp_sensor"},
            actions={"heat_pump": [0, 1]},
            state_dim=1,
            exploration_policy={"type": "epsilon-greedy", "config info": {}},
            reward_function=TemperatureMinMaxReward(
                sensor_name="temp_sensor", min_temp=40, max_temp=60
            ),
            agent_config_info={"epsilon": 0.3, "buffer_size": 50, "batch_size": 4, "hidden_layers": [8]},
        )
        controller.initialize(ctx)
        assert controller.state_dim == 1
        assert controller.agent.online_net.net[0].in_features == 1
