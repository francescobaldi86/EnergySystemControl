from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd
from typing import Literal
from collections import deque
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import TimeSeriesData
from energy_system_control.helpers import *

AlignMethod = Literal["raise", "ffill", "linear"]
ANNModelType = Literal["pure regressor", "regressor-classifier"]

class Predictor(ABC):
    variable_to_predict: str | None
    name : str

    def __init__(self, name: str, variable_to_predict: str, prediction_horizon_h: float):
        if prediction_horizon_h <= 0:
            raise ValueError(
                f"Predictor '{name}': 'prediction_horizon_h' must be positive, got {prediction_horizon_h}"
            )
        self.name = name
        self.variable_to_predict = variable_to_predict
        self._prediction_horizon_h = float(prediction_horizon_h)

    @property
    def prediction_horizon_h(self) -> float:
        """Fixed prediction horizon [h], set at creation. Read-only."""
        return self._prediction_horizon_h

    def initialize(self, ctx):
        self.time_step_simulation = float(ctx.state.time_step)
        return None
    
    def update(self):
        return None

    def get_prediction_size(self) -> int:
        """
        Return the number of scalar values that ``predict(state)`` returns at the
        simulation time step (i.e. with ``time_step_prediction_h=None``):
        the number of predicted time steps times the number of predicted variables.

        This is the contribution of this predictor to a controller state vector
        (e.g. part of the input size of a neural network in an RL controller).

        Returns
        -------
        int
            Total number of scalar prediction values (time steps x variables).

        Raises
        ------
        ValueError
            If the predictor has not been initialized yet (simulation time step unknown).
        """
        time_step_s = getattr(self, 'time_step_simulation', None)
        if time_step_s is None:
            raise ValueError(
                f"Predictor '{self.name}' has not been initialized yet: the simulation "
                "time step is unknown. Call initialize() first."
            )
        n_steps = int(round(self.prediction_horizon_h * 3600.0 / time_step_s))
        return n_steps * self._get_n_variables()

    def _get_n_variables(self) -> int:
        """Number of variables contained in the prediction output."""
        return len(safe_to_list(self.variable_to_predict))

    def predict(
        self,
        state: SimulationState,
        time_step_prediction_h: float | None = None
    ) -> np.array:
        """
        Return predictions from (now, now+prediction_horizon_h] on a dt grid.
        The horizon is fixed at creation and cannot be changed afterwards
        (see the read-only ``prediction_horizon_h`` property).

        Output: DataFrame indexed by target timestamps, columns = variables.
        """
        return None

    def adjust_prediction_to_timestep(self, prediction_raw, time_step_prediction_h):
        """
        Generic method that allows for the adjustment of the prediction to a specific time step
        """
        if time_step_prediction_h is None:
            time_step_prediction = self.time_step_simulation
            return prediction_raw
        time_step_prediction = time_step_prediction_h * 3600
        if time_step_prediction < self.time_step_simulation:
            raise ValueError(
                "time_step_prediction cannot be smaller than the simulation time step"
            )
        if time_step_prediction % self.time_step_simulation != 0:
            raise ValueError(f'The prediction time step must be a multiple of the simulation time step. Current values are ts_sim: {self.time_step_simulation/3600:.1f} h, ts_pred: {time_step_prediction_h:.1f} h')
        if time_step_prediction <= 0:
            raise ValueError("time_step_prediction must be positive")

        samples_per_bin = int(time_step_prediction / self.time_step_simulation)
        if len(prediction_raw.shape) == 1:
            return prediction_raw.reshape(-1, samples_per_bin).mean(axis=1)
        else:
            pred = np.ndarray(shape = (int(prediction_raw.shape[0] / samples_per_bin), prediction_raw.shape[1]))
            for var_id in range(prediction_raw.shape[1]):
                pred[:, var_id] = prediction_raw[:,var_id].reshape(-1, samples_per_bin).mean(axis=1)
            #return prediction_raw.reshape(-1, samples_per_bin).mean(axis=1)
            return pred
    
 
class OfflineForecastPredictor(Predictor):
    """
    A predictor class that uses pre-computed forecast data to make predictions.

    This class inherits from the Predictor base class and implements a predictor
    that uses pre-computed forecast data stored in a DataFrame. The predictor
    selects the most recent forecast available at the current time and uses it
    to make predictions for the specified horizon.

    Parameters
    ----------
    name : str
        Name of the predictor.
    forecast_df : pd.DataFrame
        A DataFrame containing the forecast data. The DataFrame should have a
        MultiIndex with levels for issue_time and valid_time, and columns for
        the variables to predict.
    variable_to_predict : str
        The name of the variable to predict.
    issue_level : str, optional
        The name of the level in the MultiIndex that contains the issue times.
        Defaults to "issue_time".
    valid_level : str, optional
        The name of the level in the MultiIndex that contains the valid times.
        Defaults to "valid_time".
    align : AlignMethod, optional
        The alignment method to use when aligning the forecast data to the target
        grid. Supported methods are "ffill" (forward fill) and "linear" (linear
        interpolation). Defaults to "ffill".

    Attributes
    ----------
    forecast_df : pd.DataFrame
        The DataFrame containing the forecast data.
    issue_level : str
        The name of the level in the MultiIndex that contains the issue times.
    valid_level : str
        The name of the level in the MultiIndex that contains the valid times.
    align : AlignMethod
        The alignment method to use when aligning the forecast data to the target
        grid.
    """
    forecast_df: pd.DataFrame          # MultiIndex(issue_time, valid_time), columns=variables
    issue_level: str
    valid_level: str
    align: AlignMethod
    dt_native_s: float

    def __init__(self,
                 name: str,
                 forecast_df: pd.DataFrame,
                 variable_to_predict: str,
                 prediction_horizon_h: float,
                 issue_level: str = "issue_time",
                 valid_level: str = "valid_time",
                 align: AlignMethod = "ffill"
                 ):
        super().__init__(name = name, variable_to_predict = variable_to_predict, prediction_horizon_h = prediction_horizon_h)
        self.forecast_df = forecast_df
        self.issue_level = issue_level
        self.valid_level = valid_level
        self.align = align
        self.dt_native_s = self.forecast_df.index.get_level_values(valid_level).to_series().diff().median().seconds
        


    def _select_issue_time(self, now: pd.Timestamp) -> pd.Timestamp:
        """
        Select the most recent forecast issue time that is available at or before the current time.

        Parameters
        ----------
        now : pd.Timestamp
            The current time.

        Returns
        -------
        pd.Timestamp
            The most recent forecast issue time that is available at or before the current time.

        Raises
        ------
        ValueError
            If no forecast is available at or before the current time.
        """
        issue_times = self.forecast_df.index.get_level_values(self.issue_level).unique().sort_values()
        eligible = issue_times[issue_times <= now]
        if len(eligible) == 0:
            raise ValueError(f"No forecast available at or before now={now}.")
        return eligible[-1]

    def predict(
        self,
        state: SimulationState,
        time_step_prediction_h: float | None = None
    ) -> np.array:
        """
        Return predictions from (now, now+prediction_horizon_h] on a dt grid.
        The horizon is the one fixed at creation (``prediction_horizon_h``).

        Parameters:
        -----------
        state : SimulationState
            The current state of the simulation (instance of the SimulationState class)
        time_step_prediction_h: float
            Prediction time step, in hours. Defaults to None (in which case, the simulation time step is used)

        Returns:
        --------
        np.array
            An array containing the predictions for the specified variables over the prediction horizon.

        Raises:
        -------
        KeyError
            If any of the specified variables are missing in the forecast DataFrame.
        ValueError
            If the forecast run does not cover the requested horizon with the specified time step.
        """
        horizon_h = self.prediction_horizon_h
        super().predict(state, time_step_prediction_h)
        # Determine best time for prediction
        now = state.simulation_start_datetime + pd.Timedelta(seconds=state.time)
        issue = self._select_issue_time(now)
        # Build target grid: (now, now+horizon] at dt
        start = now + pd.to_timedelta(state.time_step, 'second')
        end = now + pd.to_timedelta(horizon_h, 'hours')
        target_index = pd.date_range(start=start, end=end, freq=pd.to_timedelta(state.time_step, 'second'))
        # Slice forecast run
        run = self.forecast_df.xs(issue, level=self.issue_level)
        # Checking that the required horizon is available
        first_valid = run.index.min()
        last_valid = run.index.max()
        if start < first_valid or end > last_valid:
            raise ValueError(
                f"Forecast run issued at {issue} covers [{first_valid}, {last_valid}] "
                f"but requested [{start}, {end}]."
    )
        # Resample if needed
        if state.time_step == self.dt_native_s:
            out = run.reindex(target_index)
        else:
            out = self._align_to_grid(run, target_index, method=self.align)
        # Ensure variables exist
        variable_to_predict = safe_to_list(self.variable_to_predict)
        for var in variable_to_predict:
            if var not in out.columns:
                raise KeyError(f"Missing variables in forecast_df: {var}")

        pred = out.loc[target_index, self.variable_to_predict]
        if time_step_prediction_h is None:
            return pred.values
        pred = self.adjust_prediction_to_timestep(pred.values, time_step_prediction_h)

        return pred.values


    
    def _align_to_grid(
        self,
        series_df: pd.DataFrame,
        target_index: pd.DatetimeIndex,
        method: str,
    ) -> pd.DataFrame:

        """
        Aligns a time series DataFrame to a target datetime index using specified alignment method.

        Parameters:
        -----------
        series_df : pd.DataFrame
            The input time series DataFrame to be aligned. Must have a monotonic datetime index.
        target_index : pd.DatetimeIndex
            The target datetime index to which the series will be aligned.
        method : str
            The alignment method to use. Supported methods are:
            - "ffill": Forward fill (zero-order hold) to align the series.
            - "linear": Linear interpolation to align the series.

        Returns:
        --------
        pd.DataFrame
            The aligned DataFrame with the target datetime index.

        Raises:
        -------
        ValueError
            If the specified alignment method is not recognized.
        """

        # Ensure monotonic index for time-based operations
        series_df = series_df.sort_index()

        if method == "ffill":   # zero-order hold
            # First reindex to union so ffill has anchors, then select target
            union = target_index.union(series_df.index)
            return series_df.reindex(union).ffill().reindex(target_index)

        if method == "linear":
            union = target_index.union(series_df.index)
            return series_df.reindex(union).interpolate(method="time").reindex(target_index)

        raise ValueError(f"Unknown alignment method: {method}")


    @staticmethod
    def build_forecast_df(daily_frames: list[pd.DataFrame]) -> pd.DataFrame:
        """
        Each daily frame must contain:
        - a column 'issue_time' (same for all rows in that frame)
        - a column 'valid_time'
        - variable columns e.g. DHI/DNI
        """
        df = pd.concat(daily_frames, ignore_index=True)
        df["issue_time"] = pd.to_datetime(df["issue_time"])
        df["valid_time"] = pd.to_datetime(df["valid_time"])
        df = df.set_index(["issue_time", "valid_time"]).sort_index()
        return df


class DailyProfilePredictor(Predictor):
    profile: pd.DataFrame
    original_frequency: float
    """
    This class implements a generic predictor that does the
    prediction based on a fixed daily profile. Very simple, but kind of useful
    especially for testing.

    The daily profile is repeated once over the whole simulation + prediction
    margin (at `initialize`, or lazily on the first `predict` call), so each
    `predict` call is just an array slice instead of re-concatenating and
    re-indexing the profile at every time step.
    """

    def __init__(self, name: str, variable_to_predict: str, profile: pd.DataFrame, prediction_horizon_h: float = 24.0):
        self.check_raw_profile(profile)
        self.profile = profile.copy()
        self.profile.index = self.profile.index * 3600  # Converting profile indeces to seconds
        self.original_frequency = self.profile.index.to_series().diff().median()
        # the profile repeats daily, so the default horizon is 24 h
        super().__init__(name = name, variable_to_predict=variable_to_predict, prediction_horizon_h=prediction_horizon_h)
        self._columns = self.profile.columns.get_indexer(safe_to_list(self.variable_to_predict))
        if (self._columns < 0).any():
            raise KeyError(f"Variables {safe_to_list(self.variable_to_predict)} not in profile columns {list(self.profile.columns)}")
        # Cache of the repeated profile on the simulation time grid, built once
        # (at initialize, or lazily on the first predict call) instead of per step
        self._cache_start: pd.Timestamp | None = None
        self._cache_dt: float | None = None
        self._day_tile: np.ndarray | None = None      # profile resampled on one day at dt: (n_steps_per_day, n_vars)
        self._n_day: int = 0
        self._cache_values: np.ndarray | None = None  # day tile repeated over the covered horizon: (n_steps, n_vars)

    def initialize(self, ctx):
        super().initialize(ctx)
        state = ctx.state
        if state.simulation_start_datetime is not None and state.time_vector_for_prediction is not None and len(state.time_vector_for_prediction) > 0:
            end = state.simulation_start_datetime + pd.Timedelta(seconds=float(state.time_vector_for_prediction[-1]))
            self._ensure_cache(state.simulation_start_datetime, end, state.time_step)

    def _build_day_tile(self, dt_s: float):
        dt_s = float(dt_s)
        if abs(86400.0 % dt_s) > 1e-6:
            raise ValueError(f"Simulation time step ({dt_s} s) must divide 24 h (86400 s) for DailyProfilePredictor.")
        n_day = int(round(86400.0 / dt_s))
        day_grid = np.arange(n_day) * dt_s  # seconds within one day
        tile = self.profile.reindex(day_grid, method='ffill').to_numpy(dtype=float)
        return tile, n_day

    def _ensure_cache(self, now: pd.Timestamp, end: pd.Timestamp, dt_s: float):
        dt_s = float(dt_s)
        if self._cache_values is None or self._cache_dt != dt_s:
            self._cache_start = now.normalize()  # the profile repeats daily, so any midnight works as anchor
            self._cache_dt = dt_s
            self._day_tile, self._n_day = self._build_day_tile(dt_s)
            self._cache_values = np.empty((0, self._day_tile.shape[1]))
        n_needed = int(np.ceil((end - self._cache_start).total_seconds() / dt_s)) + 1
        if n_needed > len(self._cache_values):
            n_days = int(np.ceil(n_needed / self._n_day))
            self._cache_values = np.tile(self._day_tile, (n_days, 1))

    def predict(self, state, time_step_prediction_h: float | None = None):
        """
        Return predictions from (now, now+prediction_horizon_h] on a dt grid.

        Parameters:
        -----------
        state : SimulationState
            The current state of the simulation.
        time_step_prediction_h : float | None
            Prediction time step, in hours. If None, the simulation time step is used.

        Returns:
        --------
        np.array
            A Numpy array containing the predictions for the specified variable over the prediction horizon.
        """
        super().predict(state, time_step_prediction_h)
        # Determine the current time
        if state.simulation_start_datetime is None:
            raise(ValueError("Simulation start datetime not set in state."))
        now = state.simulation_start_datetime + pd.Timedelta(seconds=state.time)

        dt = state.time_step
        n_steps = int(self.prediction_horizon_h * 3600 / dt)
        end = now + pd.Timedelta(seconds=n_steps * dt)

        # The repeated profile is precomputed once; here we only slice it
        self._ensure_cache(now, end, dt)
        i0 = int((now - self._cache_start).total_seconds() // dt)
        out = self._cache_values[i0:i0 + n_steps][:, self._columns]
        if isinstance(self.variable_to_predict, str):
            out = out[:, 0]
        if not hasattr(self, 'time_step_simulation'):
            self.time_step_simulation = float(dt)  # predict called without initialize()
        return self.adjust_prediction_to_timestep(out, time_step_prediction_h)

    def check_raw_profile(self, profile):
        assert profile.index.min() == 0.0
        assert profile.index.max() <= 24.0
        assert profile.index.max() >= 23.0


class PerfectTimeSeriesPredictor(Predictor):
    data_source: str
    def __init__(self, name: str, data_source: str, prediction_horizon_h: float, ts_data: TimeSeriesData | None = None, read_component: str | None = None, variable_to_predict: str = None):
        super().__init__(name = name, variable_to_predict=variable_to_predict, prediction_horizon_h=prediction_horizon_h)
        self.data_source = data_source
        self.ts_data = ts_data
        self.read_component = read_component

    def initialize(self, ctx):
        match self.data_source:
            case 'component data':
                self.data = ctx.environment.components[self.read_component].ts.data
            case 'external data':
                self.data = self.ts_data.data
            case _:
                raise KeyError(f'Data source {self.data_source} not among the admissible options: ["component data", "external data"]')
        super().initialize(ctx)

    def _get_n_variables(self) -> int:
        # predict() slices the underlying data array, so a 2-D data array
        # contributes all of its columns to the prediction output
        data = getattr(self, 'data', None)
        if data is not None and np.ndim(data) == 2:
            return int(data.shape[1])
        return super()._get_n_variables()

    def predict(
        self,
        state: SimulationState,
        time_step_prediction_h: float | None = None,
    ) -> np.ndarray:
        super().predict(state, time_step_prediction_h)
        """Return source data averaged over the requested prediction time step."""
        horizon_h = self.prediction_horizon_h
        prediction_at_simulation_time_step = self.data[state.time_id: np.where(state.time_vector_for_prediction == state.time + horizon_h*3600)[0][0]]
        prediction = self.adjust_prediction_to_timestep(prediction_at_simulation_time_step, time_step_prediction_h)
        return prediction

    @classmethod
    def from_component_data(
        cls,
        name: str,
        read_component: str,
        prediction_horizon_h: float,
        variable_to_predict: str = None,
        **kwargs
    ):
        return cls(name = name,
                   data_source = 'component data',
                   prediction_horizon_h = prediction_horizon_h,
                   read_component = read_component,
                   variable_to_predict = variable_to_predict,
                    **kwargs)

    @classmethod
    def from_external_data(
        cls,
        name: str,
        variable_to_predict: str,
        prediction_horizon_h: float,
        time_alignment: TimeAlignment,
        df: pd.DataFrame | pd.Series,
        var_type: VariableType = "energy",
        var_unit: VariableUnit = 'kWh',
        column_name: str | None = None,
        **kwargs
    ):
        if isinstance(df, pd.DataFrame):
            raw = df[column_name]
        elif isinstance(df, pd.Series):
            raw = df
        else:
            raise TypeError('The input "df" provided should be either a pandas Series or DataFrame.')
        ts_data = TimeSeriesData(
                    raw = raw,
                    time_alignment = time_alignment,
                    var_type = var_type,
                    var_unit = var_unit)

        return cls(name = name, 
                   variable_to_predict = variable_to_predict,
                   data_source = 'external data',
                   ts_data = ts_data,
                   **kwargs)

    def resample_data(self, time_step_h: float, simulation_end_h: float, simulation_start_datetime: datetime):
        if self.ts_data is not None:
            self.ts_data.resample(
                time_step_h=time_step_h, 
                simulation_end_h=simulation_end_h, 
                simulation_start_datetime=simulation_start_datetime)

    

class MLBasedPredictor(Predictor):
    """
    A predictor class that uses an Artificial Neural Network (ANN) to make predictions.

    This class inherits from the Predictor base class and implements an ANN-based
    prediction model. The predictor uses historical sensor data to train the ANN
    and make predictions about future values, using past data plus the hour of the day 
    as exogenous variable.

    Parameters
    ----------
    prediction_horizon_h : float
        The amount of time into the future to predict, in [h].
    sensor_name : str
        The name of the sensor whose values are being predicted.
    window_size_h : float, optional
        The length of past time  to use as input features. Defaults to 144. [h]
    retrain_interval_h : float, optional
        The interval of time that passes between model retraining. Defaults to 24. [h]
    min_sample_size_h : float, optional
        The minimum length of time required to train the model. Defaults to 24. [h]
    **ann_kwargs
        Additional keyword arguments to pass to the MLPRegressor.

    Attributes
    ----------
    buffer : deque
        A buffer to store recent sensor values.
    time_buffer : deque
        A buffer to store timestamps corresponding to sensor values.
    step_counter : int
        A counter to keep track of the number of steps.
    model : MLPRegressor
        The ANN model used for prediction.
    is_trained : bool
        A flag indicating whether the model has been trained.
    """
    def __init__(
        self,
        prediction_horizon_h: float,
        sensor_name: str,
        name: str = None,
        model_type: Literal["ann", "tree"] = "tree",   # 'ann' or 'tree'
        window_size_h: float = 24,
        buffer_size_h: float = 144,
        retrain_interval_h: float = 50,
        min_sample_size_h: float = 200,
        **model_kwargs
    ):
        """
        Initialize the ANNBasedPredictor.

        Parameters
        ----------
        prediction_horizon_h : float
            The number of hours into the future to predict.
        sensor_name : str
            The name of the sensor whose values are being predicted.
        name : str, optional
            The name of this predictor. Defaults to sensor_name if not provided.
        window_size_h : float, optional
            The length of past time steps to use as input features. Defaults to 24.
        retrain_interval_h : float, optional
            The interval of time between model retraining. Defaults to 50.
        min_sample_size_h : float, optional
            The minimum length of time required to train the model. Defaults to 200.
        **ann_kwargs
            Additional keyword arguments to pass to the MLPRegressor.
        """

        if name is None:
            name = sensor_name

        super().__init__(name=name, variable_to_predict=sensor_name, prediction_horizon_h=prediction_horizon_h)

        self.model_type = model_type

        self.prediction_horizon = None

        self.sensor_name = sensor_name
        self.sensor = None

        self.window_size_h = window_size_h
        self.window_size = None

        self.buffer_size_h = buffer_size_h
        self.buffer_size = None

        self.retrain_interval_h = retrain_interval_h
        self.retrain_interval = None

        self.min_sample_size_h = min_sample_size_h
        self.min_sample_size = None

        self.buffer = deque(maxlen=5000)
        self.time_buffer = deque(maxlen=5000)

        self.step_counter = 0
        self.is_trained = False

        # --- Model selection ---
        if self.model_type == "ann":
            self.model = MLPRegressor(**model_kwargs)
            self.x_scaler = StandardScaler()
            self.y_scaler = StandardScaler()
        elif self.model_type == "tree":
            self.model = MultiOutputRegressor(HistGradientBoostingRegressor(**model_kwargs))
            self.x_scaler = None
            self.y_scaler = None
        elif self.model_type == "rf":
            self.model = MultiOutputRegressor(RandomForestRegressor(**model_kwargs))
            self.x_scaler = None
            self.y_scaler = None
        elif self.model_type == "et":
            self.model = MultiOutputRegressor(ExtraTreesRegressor(**model_kwargs))
            self.x_scaler = None
            self.y_scaler = None
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        # Consistency check
        if self.min_sample_size_h < self.window_size_h + self.prediction_horizon_h:
            raise ValueError("min_sample_size must be >= window + horizon")

    # ------------------------------------------------------------------

    def initialize(self, ctx):
        self.step_counter = 0

        dt = ctx.state.time_step

        self.window_size = int(self.window_size_h * 3600 // dt)
        self.retrain_interval = int(self.retrain_interval_h * 3600 // dt)
        self.min_sample_size = int(self.min_sample_size_h * 3600 // dt)
        self.prediction_horizon = int(self.prediction_horizon_h * 3600 // dt)
        self.buffer_size = int(self.buffer_size_h * 3600 // dt)

        self.sensor = ctx.environment.sensors[self.sensor_name]

        super().initialize(ctx)

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def update(self, time_s):
        self.buffer.append(self.sensor.get_measurement())
        self.time_buffer.append(time_s)

        self.step_counter += 1

        if (
            len(self.buffer) >= self.min_sample_size
            and self.step_counter % self.retrain_interval == 0
        ):
            self._train()

    # ------------------------------------------------------------------

    def _prepare_data(self):
        values = np.array(self.buffer)[-self.buffer_size:]
        times = list(self.time_buffer)[-self.buffer_size:]

        X, Y = [], []

        for i in range(len(values) - self.window_size - self.prediction_horizon):
            lag_part = values[i : i + self.window_size]

            future_times = [
                times[i + self.window_size + k]
                for k in range(self.prediction_horizon)
            ]

            future_time_features = []
            for t in future_times:
                sin_h, cos_h = self._encode_hour(t)
                future_time_features.extend([sin_h, cos_h])

            features = np.concatenate([lag_part, future_time_features])

            target = values[
                i + self.window_size : i + self.window_size + self.prediction_horizon
            ]

            X.append(features)
            Y.append(target)

        return np.array(X), np.array(Y)

    # ------------------------------------------------------------------

    def _train(self):
        X, Y = self._prepare_data()

        if len(X) == 0:
            return

        # Shuffle
        idx = np.random.permutation(len(X))
        X = X[idx]
        Y = Y[idx]

        # --- ANN ---
        if self.model_type == "ann":
            X_scaled = self.x_scaler.fit_transform(X)
            Y_scaled = self.y_scaler.fit_transform(Y)

            self.model.fit(X_scaled, Y_scaled)

        # --- TREE ---
        else:
            self.model.fit(X, Y)

        self.is_trained = True

    # ------------------------------------------------------------------

    def predict(self, state: SimulationState, time_step_prediction_h: float | None = None):

        super().predict(state, time_step_prediction_h)

        self.update(state.time)

        # fallback
        if not self.is_trained:
            last = self.buffer[-1] if len(self.buffer) else 0
            return np.full(self.prediction_horizon, last)

        latest_window = np.array(self.buffer)[-self.window_size:]

        future_times = [
            state.time + k * state.time_step
            for k in range(self.prediction_horizon)
        ]

        future_time_features = []
        for t in future_times:
            sin_h, cos_h = self._encode_hour(t)
            future_time_features.extend([sin_h, cos_h])

        features = np.concatenate([latest_window, future_time_features]).reshape(1, -1)

        # --- ANN ---
        if self.model_type == "ann":
            features_scaled = self.x_scaler.transform(features)
            pred_scaled = self.model.predict(features_scaled)
            pred = self.y_scaler.inverse_transform(pred_scaled)[0]

        # --- TREE ---
        else:
            pred = self.model.predict(features)[0]

        # enforce non-negativity
        pred = np.maximum(pred, 0)

        pred = self.adjust_prediction_to_timestep(pred, time_step_prediction_h)

        return pred

    # ------------------------------------------------------------------

    def _encode_hour(self, time):
        hour = (time / 3600) % 24
        return (
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
        )



class AutocorrPredictor(Predictor):
    """
    Autocorrelation-based predictor.

    This predictor forecasts future values based on the autocorrelation
    of past values at user-specified lags.

    Parameters
    ----------
    sensor_name : str
        Name of the sensor whose values are being predicted.
    prediction_horizon_h : float
        Number of hours to predict into the future.
    lags_h : list of float
        List of lags to use in hours. Example: [1, 24, 168] for 1h, 24h, 1 week.
    """
    def __init__(
        self,
        sensor_name: str,
        prediction_horizon_h: float,
        lags_h: list,
        name: str = None
    ):
        if name is None:
            name = sensor_name
        super().__init__(name=name, variable_to_predict=sensor_name, prediction_horizon_h=prediction_horizon_h)

        self.sensor_name = sensor_name
        self.lags_h = lags_h

        # Internal
        self.buffer = deque(maxlen=10000)  # store past values
        self.time_buffer = deque(maxlen=10000)
        self.prediction_horizon = None
        self.lags_steps = None
        self.sensor = None

    # ---------------- Initialization ----------------
    def initialize(self, ctx):
        dt = ctx.state.time_step  # seconds per simulation step
        self.sensor = ctx.environment.sensors[self.sensor_name]
        self.prediction_horizon = int(self.prediction_horizon_h * 3600 // dt)
        # convert user-specified lags in hours to steps
        self.lags_steps = [int(lag_h * 3600 // dt) for lag_h in self.lags_h]
        super().initialize(ctx)

    # ---------------- Update ----------------
    def update(self, time_s):
        """Append new measurement."""
        self.buffer.append(self.sensor.get_measurement())
        self.time_buffer.append(time_s)

    # ---------------- Predict ----------------
    def predict(self, state, time_step_prediction_h: float | None = None):
        """
        Predict future values using weighted average based on autocorrelation.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (provides current time).
        time_step_prediction_h : float | None, optional
           Time step for prediction in hours. If None, uses the time step from the simulation state.

        Returns
        -------
        np.ndarray
            Predicted values for each step in the horizon.
        """
        super().predict(state, time_step_prediction_h)

        # append latest measurement
        self.update(state.time)

        # fallback if not enough data
        max_lag = max(self.lags_steps)
        if len(self.buffer) < max_lag:
            # repeat last known value
            last_val = self.buffer[-1] if self.buffer else 0
            return np.full(self.prediction_horizon, last_val)

        # Simple approach: for each horizon step, predict as average of past lags
        pred = np.zeros(self.prediction_horizon)
        buffer_array = np.array(self.buffer)
        for h in range(self.prediction_horizon):
            values = []
            for lag in self.lags_steps:
                idx = -lag + h  # shift by horizon step
                if idx < 0:
                    values.append(buffer_array[idx])
            pred[h] = np.mean(values)

        # enforce non-negativity
        pred = np.maximum(pred, 0)

        pred = self.adjust_prediction_to_timestep(pred, time_step_prediction_h)

        return pred


class ProfileARPredictor(Predictor):
    """
    Predictor based on:
    - Average weekly profile
    - Autoregressive residual correction

    Parameters
    ----------
    prediction_horizon_h : float
    sensor_name : str
    residual_lags_h : list of float
        Lags (in hours) for residual AR model (e.g. [1, 24])
    """

    def __init__(
        self,
        prediction_horizon_h: float,
        sensor_name: str,
        residual_lags_h: list = [1, 24],
        name: str = None,
        buffer_size_h: float = 24 * 14,  # 2 weeks default
    ):
        if name is None:
            name = sensor_name

        super().__init__(name=name, variable_to_predict=sensor_name, prediction_horizon_h=prediction_horizon_h)

        self.sensor_name = sensor_name
        self.residual_lags_h = residual_lags_h
        self.buffer_size_h = buffer_size_h

        # Internal
        self.buffer = deque(maxlen=10000)
        self.time_buffer = deque(maxlen=10000)

        self.sensor = None
        self.prediction_horizon = None
        self.residual_lags = None
        self.buffer_size = None

        self.profile = None
        self.ar_coeffs = None

        self.is_trained = False

    # ------------------------------------------------------------------

    def initialize(self, ctx):
        dt = ctx.state.time_step

        self.sensor = ctx.environment.sensors[self.sensor_name]

        self.prediction_horizon = int(self.prediction_horizon_h * 3600 // dt)
        self.buffer_size = int(self.buffer_size_h * 3600 // dt)

        # convert residual lags to steps
        self.residual_lags = [
            int(lag_h * 3600 // dt) for lag_h in self.residual_lags_h
        ]
        super().initialize(ctx)

    # ------------------------------------------------------------------

    def update(self, time_s):
        self.buffer.append(self.sensor.get_measurement())
        self.time_buffer.append(time_s)

        if len(self.buffer) >= self.buffer_size:
            self._train()

    # ------------------------------------------------------------------

    def _train(self):
        values = np.array(self.buffer)[-self.buffer_size:]
        times = np.array(self.time_buffer)[-self.buffer_size:]

        dt = times[2] - times[1]
        steps_per_day = int(86400 // dt)

        # --- 1. Build weekly profile ---
        # index: (day_of_week, step_in_day)
        profile = {}

        for v, t in zip(values, times):
            day = int((t // 86400) % 7)
            step = int((t % 86400) // dt)

            profile.setdefault((day, step), []).append(v)

        # average
        self.profile = {
            k: np.mean(v_list) for k, v_list in profile.items()
        }

        # --- 2. Compute residuals ---
        residuals = []
        for v, t in zip(values, times):
            day = int((t // 86400) % 7)
            step = int((t % 86400) // dt)

            base = self.profile.get((day, step), 0)
            residuals.append(v - base)

        residuals = np.array(residuals)

        # --- 3. Fit AR model ---
        max_lag = max(self.residual_lags)

        X, Y = [], []

        for i in range(max_lag, len(residuals)):
            x = [residuals[i - lag] for lag in self.residual_lags]
            X.append(x)
            Y.append(residuals[i])

        X = np.array(X)
        Y = np.array(Y)

        if len(X) > 0:
            # least squares solution
            self.ar_coeffs = np.linalg.lstsq(X, Y, rcond=None)[0]
            self.is_trained = True

    # ------------------------------------------------------------------

    def predict(self, state, time_step_prediction_h: float | None = None):

        super().predict(state)

        self.update(state.time)

        # fallback
        if not self.is_trained:
            last = self.buffer[-1] if len(self.buffer) else 0
            return np.full(self.prediction_horizon, last)

        dt = state.time_step

        # prepare residual history
        residuals = []
        for v, t in zip(self.buffer, self.time_buffer):
            day = int((t // 86400) % 7)
            step = int((t % 86400) // dt)
            base = self.profile.get((day, step), 0)
            residuals.append(v - base)

        residuals = list(residuals)

        pred = []

        for k in range(self.prediction_horizon):
            t_future = state.time + k * dt

            day = int((t_future // 86400) % 7)
            step = int((t_future % 86400) // dt)

            base = self.profile.get((day, step), 0)

            # --- AR residual prediction ---
            r_pred = 0
            for coeff, lag in zip(self.ar_coeffs, self.residual_lags):
                idx = -lag
                if len(residuals) + idx >= 0:
                    r_pred += coeff * residuals[idx]

            # update residual history (recursive)
            residuals.append(r_pred)

            y_pred = base + r_pred
            pred.append(max(y_pred, 0))  # enforce non-negative

        pred = self.adjust_prediction_to_timestep(np.array(pred), time_step_prediction_h)
        return pred

        return 
