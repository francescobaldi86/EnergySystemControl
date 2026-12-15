"""
Predictors of future time-series values, used by controllers (MPC, RL, ...) to
anticipate e.g. weather, prices or demands over a fixed horizon.

Every predictor forecasts one or more variables over the fixed horizon
``prediction_horizon_h``, i.e. on the time interval (now, now + horizon], on
the simulation time-step grid or on a coarser grid that is an integer
multiple of it. ``predict(state, time_step_prediction_h)`` returns the
predictions as a numpy array in the units of the source data.

Time conventions: user-facing durations (``prediction_horizon_h``,
``time_step_prediction_h``, ``window_size_h``, ...) are given in hours `h`
and converted internally to seconds via multiplication by 3600; the
simulation state time and time step (``state.time``, ``state.time_step``) are
already in seconds `s`. Power and energy are expressed in `kW` and `kJ`.

Main classes provided by this module:

- ``Predictor``: abstract base class defining the common interface.
- ``OfflineForecastPredictor``: serves pre-computed forecast runs stored in a
  DataFrame with a (issue_time, valid_time) MultiIndex.
- ``DailyProfilePredictor``: repeats a fixed daily profile every day.
- ``PerfectTimeSeriesPredictor``: "perfect" predictions taken from component
  or external time-series data.
- ``MLBasedPredictor``: scikit-learn regressor (ANN or tree-based) trained
  online on the history of a sensor.
- ``AutocorrPredictor``: forecasts from lagged (autocorrelated) past values.
- ``ProfileARPredictor``: average weekly profile plus autoregressive residual
  correction.
"""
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

# Alignment methods for resampling a forecast run onto the target grid.
# Note: OfflineForecastPredictor._align_to_grid implements only "ffill" and
# "linear"; any other value (including "raise") raises ValueError.
AlignMethod = Literal["raise", "ffill", "linear"]
# ANN model variants (legacy alias; MLBasedPredictor selects its model via model_type)
ANNModelType = Literal["pure regressor", "regressor-classifier"]

class Predictor(ABC):
    """
    Abstract base class for all predictors.

    A predictor forecasts one or more variables over a horizon that is fixed at
    creation (``prediction_horizon_h``) and cannot be changed afterwards; the
    predictions cover the time interval (now, now + prediction_horizon_h].

    Units and conventions: the horizon and the optional prediction time step are
    user-facing durations in hours `h`, converted internally to seconds via
    multiplication by 3600; ``state.time`` and ``state.time_step`` are already
    in seconds `s`. The predicted values keep the units of the source data
    (forecast DataFrame columns, sensor measurements, profile columns), e.g.
    `kW` for power or `W/m^2` for irradiance.

    Subclasses must implement ``predict``; ``initialize`` and ``update`` are
    hooks called by the simulation loop.
    """

    variable_to_predict: str | None
    name : str

    def __init__(self, name: str, variable_to_predict: str, prediction_horizon_h: float):
        """
        Parameters
        ----------
        name : str
            Registry name of the predictor `-`.
        variable_to_predict : str or list of str
            Name(s) of the variable(s) to predict, as found in the source data
            (forecast DataFrame column, sensor name, profile column) `-`.
        prediction_horizon_h : float
            Fixed prediction horizon `h`, converted internally to seconds via
            * 3600. Must be positive. No default (required argument).

        Raises
        ------
        ValueError
            If ``prediction_horizon_h`` is not positive.
        """
        if prediction_horizon_h <= 0:
            raise ValueError(
                f"Predictor '{name}': 'prediction_horizon_h' must be positive, got {prediction_horizon_h}"
            )
        self.name = name
        self.variable_to_predict = variable_to_predict
        self._prediction_horizon_h = float(prediction_horizon_h)

    @property
    def prediction_horizon_h(self) -> float:
        """Fixed prediction horizon `h`, set at creation. Read-only."""
        return self._prediction_horizon_h

    def initialize(self, ctx):
        """
        Store the simulation time step for later use.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; ``ctx.state.time_step`` is the simulation
            time step `s`, stored as ``self.time_step_simulation`` `s`.
        """
        self.time_step_simulation = float(ctx.state.time_step)
        return None

    def update(self):
        """
        Hook called once per simulation step. The base implementation does
        nothing; subclasses override it to e.g. buffer new measurements.

        Returns
        -------
        None
        """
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
        Return predictions for the time interval (now, now + prediction_horizon_h].

        The horizon is fixed at creation and cannot be changed afterwards
        (see the read-only ``prediction_horizon_h`` property). Predictions are
        given on the simulation time-step grid unless ``time_step_prediction_h``
        requests a coarser (integer multiple) grid.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; provides ``time`` `s`, ``time_step`` `s`
            and ``simulation_start_datetime``.
        time_step_prediction_h : float, optional
            Prediction output time step `h` (converted internally to seconds via
            * 3600); must be >= the simulation time step and an integer multiple
            of it. Defaults to None, i.e. the simulation time step is used.

        Returns
        -------
        np.ndarray
            Predicted values. Subclasses return a numpy array of shape
            (n_steps,) for a single predicted variable or (n_steps, n_vars) for
            several variables, with n_steps = round(prediction_horizon_h * 3600
            / output_time_step_s). Values are in the units of the source data.
            The base implementation itself returns None.
        """
        return None

    def adjust_prediction_to_timestep(self, prediction_raw, time_step_prediction_h):
        """
        Aggregate a prediction computed on the simulation time grid to a coarser
        prediction time step.

        The prediction is split into consecutive bins of
        ``time_step_prediction_h / time_step_simulation`` samples and each bin is
        replaced by its mean (block averaging).

        Parameters
        ----------
        prediction_raw : np.ndarray
            Raw prediction on the simulation time grid: 1-D array of length
            n_steps, or 2-D array of shape (n_steps, n_vars).
        time_step_prediction_h : float or None
            Target prediction time step `h` (converted to seconds via * 3600).
            If None, ``prediction_raw`` is returned unchanged, i.e. the
            simulation time step is used.

        Returns
        -------
        np.ndarray
            The aggregated prediction, with the first dimension reduced to
            n_steps / samples_per_bin. Same units as ``prediction_raw``.

        Raises
        ------
        ValueError
            If ``time_step_prediction_h`` is not positive, is smaller than the
            simulation time step, or is not an integer multiple of it.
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
    that uses pre-computed forecast data stored in a DataFrame. At each call,
    the most recent forecast run issued at or before the current simulation time
    is selected (see ``_select_issue_time``) and its values are returned on the
    target grid (now, now + prediction_horizon_h]. If the native forecast
    resolution differs from the simulation time step, the selected run is
    resampled onto the target grid with the chosen alignment method (zero-order
    hold "ffill" or time-linear interpolation "linear").

    Parameters
    ----------
    name : str
        Name of the predictor `-`.
    forecast_df : pd.DataFrame
        DataFrame containing the forecast data, with a 2-level MultiIndex
        (issue_time, valid_time) — see ``issue_level``/``valid_level`` — and one
        column per predicted variable. Timestamps are pandas Timestamps; values
        are in the units of each variable (e.g. `W/m^2` for DHI/DNI irradiance).
        Use ``build_forecast_df`` to build it from a list of daily frames.
    variable_to_predict : str or list of str
        Column name(s) of ``forecast_df`` to predict `-`.
    prediction_horizon_h : float
        Fixed prediction horizon `h`, converted internally to seconds via
        * 3600. No default (required argument).
    issue_level : str, optional
        Name of the MultiIndex level that contains the issue times `-`.
        Defaults to "issue_time".
    valid_level : str, optional
        Name of the MultiIndex level that contains the valid times `-`.
        Defaults to "valid_time".
    align : AlignMethod, optional
        Alignment method used when the native forecast resolution differs from
        the simulation time step: "ffill" (forward fill / zero-order hold) or
        "linear" (time interpolation); any other value raises ValueError.
        Defaults to "ffill".

    Attributes
    ----------
    forecast_df : pd.DataFrame
        The DataFrame containing the forecast data (MultiIndex
        (issue_time, valid_time), columns = variables).
    issue_level : str
        The name of the level in the MultiIndex that contains the issue times.
    valid_level : str
        The name of the level in the MultiIndex that contains the valid times.
    align : AlignMethod
        The alignment method used when aligning the forecast data to the target
        grid.
    dt_native_s : float
        Native resolution of the forecast valid times `s`, computed as the median
        difference between consecutive valid times of ``forecast_df``.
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
            The current time (simulation start datetime + elapsed time).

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
        Return predictions from (now, now + prediction_horizon_h] on a dt grid.

        The horizon is the one fixed at creation (``prediction_horizon_h`` `h`).
        The most recent forecast run issued at or before ``now`` is selected and
        resampled onto the target grid if its native resolution differs from the
        simulation time step.

        Parameters
        ----------
        state : SimulationState
            The current state of the simulation (instance of the SimulationState
            class); uses ``state.time`` `s`, ``state.time_step`` `s` and
            ``state.simulation_start_datetime`` to build "now" and the target
            grid.
        time_step_prediction_h : float, optional
            Prediction output time step `h`; must be an integer multiple of the
            simulation time step. Defaults to None, in which case the
            simulation time step is used.

        Returns
        -------
        np.ndarray
            Predictions for ``variable_to_predict`` over the horizon, with shape
            (n_steps,) if a single variable is predicted, else (n_steps, n_vars),
            where n_steps = round(prediction_horizon_h * 3600 /
            output_time_step_s). Values are in the units of the corresponding
            ``forecast_df`` columns (e.g. `W/m^2` for irradiance).

        Raises
        ------
        KeyError
            If any of the specified variables are missing in the forecast DataFrame.
        ValueError
            If the forecast run does not cover the requested horizon with the
            specified time step.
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
            return pred.values  # By default, pred is a pandas Series
        pred = self.adjust_prediction_to_timestep(pred.values, time_step_prediction_h)  # Returns a numpy array

        return pred


    
    def _align_to_grid(
        self,
        series_df: pd.DataFrame,
        target_index: pd.DatetimeIndex,
        method: str,
    ) -> pd.DataFrame:

        """
        Aligns a time series DataFrame to a target datetime index using specified alignment method.

        Parameters
        ----------
        series_df : pd.DataFrame
            The input time series DataFrame to be aligned. Must have a monotonic
            datetime index; values in the units of the predicted variables.
        target_index : pd.DatetimeIndex
            The target datetime index to which the series will be aligned.
        method : str
            The alignment method to use. Supported methods are:
            - "ffill": Forward fill (zero-order hold) to align the series.
            - "linear": Linear (time-based) interpolation to align the series.

            Any other value (including "raise", although it is part of the
            ``AlignMethod`` literal) is not implemented here.

        Returns
        -------
        pd.DataFrame
            The aligned DataFrame with the target datetime index.

        Raises
        ------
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
        Concatenate daily forecast frames into a MultiIndex forecast DataFrame.

        Each daily frame must contain:
        - a column 'issue_time' (same for all rows in that frame)
        - a column 'valid_time'
        - variable columns e.g. DHI/DNI

        Parameters
        ----------
        daily_frames : list of pd.DataFrame
            One DataFrame per forecast issue (run), each with 'issue_time' and
            'valid_time' columns plus one column per variable; the values are
            in the units of each variable (e.g. `W/m^2` for DHI/DNI).

        Returns
        -------
        pd.DataFrame
            DataFrame indexed by the sorted MultiIndex ("issue_time",
            "valid_time") with the variable columns. Suitable as ``forecast_df``
            for ``OfflineForecastPredictor``.
        """
        df = pd.concat(daily_frames, ignore_index=True)
        df["issue_time"] = pd.to_datetime(df["issue_time"])
        df["valid_time"] = pd.to_datetime(df["valid_time"])
        df = df.set_index(["issue_time", "valid_time"]).sort_index()
        return df


class DailyProfilePredictor(Predictor):
    """
    Generic predictor based on a fixed daily profile, repeated every day.

    This class implements a generic predictor that does the
    prediction based on a fixed daily profile. Very simple, but kind of useful
    especially for testing.

    The daily profile is repeated once over the whole simulation + prediction
    margin (at `initialize`, or lazily on the first `predict` call), so each
    `predict` call is just an array slice instead of re-concatenating and
    re-indexing the profile at every time step.

    The profile index is expressed in hours within the day `h` (it must start
    at 0.0 and cover at least up to 23.0 h, at most 24.0 h; it is converted to
    seconds internally via index * 3600). The simulation time step must divide
    24 h (86400 s). Profile values are in the units of the predicted variables
    (e.g. `kW` for a power profile).
    """
    profile: pd.DataFrame
    original_frequency: float

    def __init__(self, name: str, variable_to_predict: str, profile: pd.DataFrame, prediction_horizon_h: float = 24.0):
        """
        Parameters
        ----------
        name : str
            Name of the predictor `-`.
        variable_to_predict : str or list of str
            Column name(s) of ``profile`` to predict `-`.
        profile : pd.DataFrame
            Daily profile: index in hours within the day `h` (must start at 0.0
            and span at least to 23.0 h, at most 24.0 h; converted internally to
            seconds via * 3600), one column per variable; values in the units of
            the variable (e.g. `kW` for power).
        prediction_horizon_h : float, optional
            Fixed prediction horizon `h`. Defaults to 24.0 (one full day, since
            the profile repeats daily).

        Raises
        ------
        AssertionError
            If the profile index does not start at 0.0 h or does not cover at
            least up to 23.0 h (see ``check_raw_profile``).
        KeyError
            If ``variable_to_predict`` is not among the profile columns.
        """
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
        """
        Build the repeated-profile cache over the whole simulation + prediction margin.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; uses ``ctx.state.simulation_start_datetime``,
            ``ctx.state.time_vector_for_prediction`` `s` and ``ctx.state.time_step`` `s`.
        """
        super().initialize(ctx)
        state = ctx.state
        if state.simulation_start_datetime is not None and state.time_vector_for_prediction is not None and len(state.time_vector_for_prediction) > 0:
            end = state.simulation_start_datetime + pd.Timedelta(seconds=float(state.time_vector_for_prediction[-1]))
            self._ensure_cache(state.simulation_start_datetime, end, state.time_step)

    def _build_day_tile(self, dt_s: float):
        """
        Resample the daily profile on one day at the simulation time step.

        Parameters
        ----------
        dt_s : float
            Simulation time step `s`; must divide 24 h (86400 s).

        Returns
        -------
        tile : np.ndarray
            Profile values on the day grid, shape (n_steps_per_day, n_vars),
            in the units of the profile columns.
        n_day : int
            Number of simulation steps per day (86400 / dt_s).

        Raises
        ------
        ValueError
            If ``dt_s`` does not divide 86400 s.
        """
        dt_s = float(dt_s)
        if abs(86400.0 % dt_s) > 1e-6:
            raise ValueError(f"Simulation time step ({dt_s} s) must divide 24 h (86400 s) for DailyProfilePredictor.")
        n_day = int(round(86400.0 / dt_s))
        day_grid = np.arange(n_day) * dt_s  # seconds within one day
        tile = self.profile.reindex(day_grid, method='ffill').to_numpy(dtype=float)
        return tile, n_day

    def _ensure_cache(self, now: pd.Timestamp, end: pd.Timestamp, dt_s: float):
        """
        Extend the cached repeated profile so that it covers [now, end] at dt_s.

        The cache is anchored at the midnight of ``now`` (the profile repeats
        daily, so any midnight works) and rebuilt if the time step changes.

        Parameters
        ----------
        now : pd.Timestamp
            Current time; the cache start is anchored at its midnight.
        end : pd.Timestamp
            Last time that must be covered by the cache.
        dt_s : float
            Simulation time step `s`.
        """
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
        Return predictions from (now, now + prediction_horizon_h] on a dt grid.

        The predictions are slices of the daily profile repeated over the
        covered horizon (see the class docstring).

        Parameters
        ----------
        state : SimulationState
            The current state of the simulation; uses
            ``state.simulation_start_datetime``, ``state.time`` `s` and
            ``state.time_step`` `s`.
        time_step_prediction_h : float | None, optional
            Prediction output time step `h`; must be an integer multiple of the
            simulation time step. If None, the simulation time step is used.

        Returns
        -------
        np.ndarray
            Predictions for the requested variable(s) over the horizon, shape
            (n_steps,) for a single variable or (n_steps, n_vars) for several,
            with n_steps = int(prediction_horizon_h * 3600 / state.time_step)
            (or fewer steps on the coarser grid if ``time_step_prediction_h`` is
            given). Values are in the units of the profile column.

        Raises
        ------
        ValueError
            If ``state.simulation_start_datetime`` is not set.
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
        """
        Assert that the raw profile is expressed in hours within the day and
        covers (almost) a full day: index min == 0.0 h and 23.0 h <= index max <=
        24.0 h.

        Parameters
        ----------
        profile : pd.DataFrame
            The raw daily profile, before conversion of the index to seconds.
        """
        assert profile.index.min() == 0.0
        assert profile.index.max() <= 24.0
        assert profile.index.max() >= 23.0


class PerfectTimeSeriesPredictor(Predictor):
    """
    "Perfect" predictor: returns the actual future values of a time series.

    The source data are either the time series recorded by a component during
    the simulation (``data_source="component data"``, read from
    ``ctx.environment.components[read_component].ts.data`` at ``initialize``)
    or external data provided at creation (``data_source="external data"``,
    wrapped in a ``TimeSeriesData`` and resampled onto the simulation grid via
    ``resample_data``). Since the data are the ground truth, the predictions
    are exact up to the resampling.

    The internal data array is indexed by simulation time step; energy-type
    variables are converted by ``TimeSeriesData.resample`` to the equivalent
    average power over the time step `kW` (energy `kWh` divided by the time
    step in hours), consistently with the package convention of power in `kW`.

    Attributes
    ----------
    data_source : str
        Either "component data" or "external data".
    """
    data_source: str
    def __init__(self, name: str, data_source: str, prediction_horizon_h: float, ts_data: TimeSeriesData | None = None, read_component: str | None = None, variable_to_predict: str = None):
        """
        Parameters
        ----------
        name : str
            Name of the predictor `-`.
        data_source : str
            Source of the future data: "component data" (requires
            ``read_component``) or "external data" (requires ``ts_data``).
            Any other value raises KeyError at ``initialize``.
        prediction_horizon_h : float
            Fixed prediction horizon `h`, converted internally to seconds via
            * 3600. No default (required argument).
        ts_data : TimeSeriesData, optional
            External time series (raw data + ``time_alignment``, ``var_type``,
            ``var_unit``); used when ``data_source="external data"``. Resample
            it onto the simulation grid with ``resample_data`` before
            ``initialize``. Defaults to None.
        read_component : str, optional
            Name of the component in ``ctx.environment.components`` whose
            ``ts.data`` array is predicted; used when ``data_source="component
            data"``. Defaults to None.
        variable_to_predict : str, optional
            Name of the variable to predict `-`. Defaults to None; the
            prediction then slices the whole data array (all columns if the
            data array is 2-D).
        """
        super().__init__(name = name, variable_to_predict=variable_to_predict, prediction_horizon_h=prediction_horizon_h)
        self.data_source = data_source
        self.ts_data = ts_data
        self.read_component = read_component

    def initialize(self, ctx):
        """
        Resolve the data source and store the data array in ``self.data``.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; for "component data",
            ``ctx.environment.components[self.read_component].ts.data`` is used,
            for "external data" ``self.ts_data.data``.

        Raises
        ------
        KeyError
            If ``data_source`` is neither "component data" nor "external data".
        """
        match self.data_source:
            case 'component data':
                self.data = ctx.environment.components[self.read_component].ts.data
            case 'external data':
                self.data = self.ts_data.data
            case _:
                raise KeyError(f'Data source {self.data_source} not among the admissible options: ["component data", "external data"]')
        super().initialize(ctx)

    def _get_n_variables(self) -> int:
        """
        Number of variables in the prediction output: all columns if the data
        array is 2-D, else len(safe_to_list(variable_to_predict)).
        """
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
        """
        Return the source data over (now, now + prediction_horizon_h], averaged
        over the requested prediction time step.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; uses ``state.time_id``, ``state.time`` `s`,
            ``state.time_step`` `s` and ``state.time_vector_for_prediction`` `s`.
        time_step_prediction_h : float, optional
            Prediction output time step `h`; must be an integer multiple of the
            simulation time step. Defaults to None (simulation time step).

        Returns
        -------
        np.ndarray
            Future values from the source data, shape (n_steps,) for 1-D data or
            (n_steps, n_vars) for 2-D data, in the units of the source data
            (e.g. `kW` for energy data after resampling).
        """
        super().predict(state, time_step_prediction_h)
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
        """
        Build a predictor that reads the time series recorded by a simulated component.

        Parameters
        ----------
        name : str
            Name of the predictor `-`.
        read_component : str
            Name of the component in the environment whose ``ts.data`` array is
            predicted `-`.
        prediction_horizon_h : float
            Fixed prediction horizon `h`. No default (required argument).
        variable_to_predict : str, optional
            Name of the variable to predict `-`. Defaults to None.
        **kwargs
            Forwarded to ``PerfectTimeSeriesPredictor.__init__``.

        Returns
        -------
        PerfectTimeSeriesPredictor
            A predictor with ``data_source="component data"``.
        """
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
        """
        Build a predictor from an external time series (e.g. measured data).

        Parameters
        ----------
        name : str
            Name of the predictor `-`.
        variable_to_predict : str
            Name of the variable to predict `-`.
        prediction_horizon_h : float
            Fixed prediction horizon `h`. Note: as written, this argument is
            accepted here but NOT forwarded to the constructor (which declares
            it as required), so a direct call raises TypeError for the missing
            argument — flagged as a likely bug.
        time_alignment : TimeAlignment
            How the raw data are aligned to the simulation start: "datetime"
            (full timestamp match), "yearly" (month/day/time, year ignored) or
            "daily" (time of day only) `-`.
        df : pd.DataFrame or pd.Series
            Raw time series with a DatetimeIndex; values in ``var_unit``.
        var_type : VariableType, optional
            One of 'energy', 'power', 'volume', 'mass', 'temperature', ...
            Defaults to "energy".
        var_unit : VariableUnit, optional
            Unit of the raw values, e.g. 'kWh', 'Wh', 'kW', 'W', 'C', 'K'.
            Defaults to 'kWh'. When resampled, energy values are converted to
            the equivalent average power `kW` over the simulation time step.
        column_name : str, optional
            Column to extract when ``df`` is a DataFrame. Defaults to None
            (``df[column_name]`` must then select a single column; a Series is
            used as-is).
        **kwargs
            Forwarded to ``PerfectTimeSeriesPredictor.__init__``.

        Returns
        -------
        PerfectTimeSeriesPredictor
            A predictor with ``data_source="external data"`` whose ``ts_data``
            wraps ``df``.

        Raises
        ------
        TypeError
            If ``df`` is neither a pandas Series nor a DataFrame.
        """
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
        """
        Resample the external time series onto the simulation time grid.

        Must be called (for ``data_source="external data"``) before
        ``initialize`` so that ``self.ts_data.data`` is available.

        Parameters
        ----------
        time_step_h : float
            Simulation time step `h` (converted to seconds internally).
        simulation_end_h : float
            Simulation end `h`; the raw data are repeated if they are shorter.
        simulation_start_datetime : datetime
            Simulation start datetime, used for the time alignment of the raw data.
        """
        if self.ts_data is not None:
            self.ts_data.resample(
                time_step_h=time_step_h, 
                simulation_end_h=simulation_end_h, 
                simulation_start_datetime=simulation_start_datetime)

    

class MLBasedPredictor(Predictor):
    """
    A predictor class that uses a machine-learning regressor to make predictions.

    This class inherits from the Predictor base class and implements a
    model-based predictor. The model is trained online on the history of a
    sensor: sliding windows of the past ``window_size_h`` measurements, plus the
    hour of the day of the target steps (sin/cos encoded) as exogenous features,
    are used to predict the sensor value over the next ``prediction_horizon_h``.
    Retraining happens every ``retrain_interval_h`` once at least
    ``min_sample_size_h`` of history is buffered. Available models
    (``model_type``): "ann" (MLPRegressor, with standard scaling of inputs and
    targets), "tree" (HistGradientBoostingRegressor wrapped in
    MultiOutputRegressor) — the type hint lists only these two, but the code
    also accepts "rf" (RandomForestRegressor) and "et" (ExtraTreesRegressor).

    Until the model is trained, ``predict`` falls back to repeating the last
    measurement; predictions are always clipped to be non-negative.

    Parameters
    ----------
    prediction_horizon_h : float
        Fixed prediction horizon `h`, converted to a number of simulation steps
        at ``initialize`` via int(prediction_horizon_h * 3600 // dt). No
        default (required argument).
    sensor_name : str
        Name of the sensor in ``ctx.environment.sensors`` whose measurements are
        predicted; also used as ``variable_to_predict`` `-`.
    name : str, optional
        Name of the predictor `-`. Defaults to ``sensor_name``.
    model_type : str, optional
        Regressor to use: "ann" or "tree" (per the type hint); "rf" and "et"
        are also accepted by the code. Defaults to "tree".
    window_size_h : float, optional
        Length of the past window used as input features `h`. Defaults to 24.
    buffer_size_h : float, optional
        Maximum length of history `h` used to build the training set
        (converted to steps at ``initialize``). Defaults to 144.
    retrain_interval_h : float, optional
        Interval between retraining events `h`. Defaults to 50.
    min_sample_size_h : float, optional
        Minimum amount of buffered history `h` required before training; must
        satisfy ``min_sample_size_h >= window_size_h + prediction_horizon_h``.
        Defaults to 200.
    **model_kwargs
        Additional keyword arguments forwarded to the underlying scikit-learn
        regressor (e.g. ``hidden_layer_sizes``, ``max_iter`` for "ann").

    Attributes
    ----------
    buffer : deque
        Recent sensor measurements (maxlen 5000), in the units of the sensor.
    time_buffer : deque
        Timestamps `s` of the buffered measurements (maxlen 5000).
    step_counter : int
        Number of ``update`` calls since initialization.
    model : sklearn regressor
        The underlying model (MLPRegressor or a MultiOutputRegressor).
    is_trained : bool
        Whether the model has been trained at least once.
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
        Initialize the ML-based predictor.

        See the class docstring for the full parameter documentation.

        Raises
        ------
        ValueError
            If ``model_type`` is unknown, or if
            ``min_sample_size_h < window_size_h + prediction_horizon_h``.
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
        """
        Convert the hour-based settings to simulation steps and fetch the sensor.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; ``ctx.state.time_step`` is the simulation
            time step `s` (dt) used for the conversions
            (int(setting_h * 3600 // dt)), and
            ``ctx.environment.sensors[self.sensor_name]`` is the sensor whose
            measurements are predicted.
        """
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
        """
        Append the current sensor measurement to the buffers and retrain if due.

        Retraining happens when at least ``min_sample_size`` samples are buffered
        and ``step_counter`` is a multiple of ``retrain_interval`` (both in
        simulation steps).

        Parameters
        ----------
        time_s : float
            Current simulation time `s`.
        """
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
        """
        Build the training set (X, Y) from the buffered history.

        Each sample uses the last ``window_size`` measurements plus the sin/cos
        encoding of the hour of each future target step as features, and the
        ``prediction_horizon`` future measurements as targets.

        Returns
        -------
        X : np.ndarray
            Feature matrix, shape (n_samples, window_size + 2 * prediction_horizon).
        Y : np.ndarray
            Target matrix, shape (n_samples, prediction_horizon), in the units
            of the sensor.
        """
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
        """
        Fit the model on the buffered data (shuffled) and set ``is_trained``.

        For ``model_type="ann"``, inputs and targets are standard-scaled before
        fitting; for the tree-based models the raw values are used.
        """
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
        """
        Return the ML prediction over (now, now + prediction_horizon_h].

        Parameters
        ----------
        state : SimulationState
            Current simulation state; uses ``state.time`` `s` and
            ``state.time_step`` `s`.
        time_step_prediction_h : float, optional
            Prediction output time step `h`; must be an integer multiple of the
            simulation time step. Defaults to None (simulation time step).

        Returns
        -------
        np.ndarray
            Predicted sensor values, shape (n_steps,) (fewer steps on a coarser
            grid if ``time_step_prediction_h`` is given), clipped to be
            non-negative, in the units of the sensor measurement. If the model
            is not trained yet, the last measurement (0 if the buffer is empty)
            is repeated over the whole horizon.
        """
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
        """
        Return the (sin, cos) encoding of the hour of the day `-`.

        Parameters
        ----------
        time : float
            Time in seconds `s`; the hour is computed as (time / 3600) % 24.
        """
        hour = (time / 3600) % 24
        return (
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
        )



class AutocorrPredictor(Predictor):
    """
    Autocorrelation-based predictor.

    This predictor forecasts future values based on the autocorrelation of past
    values at user-specified lags: each horizon step h is predicted as the mean
    of the buffered values at positions (h - lag) for all configured lags.
    Until enough history is available, the last measurement is repeated;
    predictions are clipped to be non-negative.

    Parameters
    ----------
    sensor_name : str
        Name of the sensor in ``ctx.environment.sensors`` whose values are
        predicted; also used as ``variable_to_predict`` `-`.
    prediction_horizon_h : float
        Fixed prediction horizon `h`, converted to a number of simulation steps
        at ``initialize`` via int(prediction_horizon_h * 3600 // dt). No
        default (required argument).
    lags_h : list of float
        Lags `h` of past values used for the forecast. Example: [1, 24, 168] for
        1 h, 24 h, 1 week; converted to steps at ``initialize``.
    name : str, optional
        Name of the predictor `-`. Defaults to ``sensor_name``.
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
        """
        Fetch the sensor and convert the horizon and the lags from hours to steps.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; ``ctx.state.time_step`` is the simulation
            time step `s` (dt) and ``ctx.environment.sensors[sensor_name]`` the
            sensor whose measurements are predicted.
        """
        dt = ctx.state.time_step  # seconds per simulation step
        self.sensor = ctx.environment.sensors[self.sensor_name]
        self.prediction_horizon = int(self.prediction_horizon_h * 3600 // dt)
        # convert user-specified lags in hours to steps
        self.lags_steps = [int(lag_h * 3600 // dt) for lag_h in self.lags_h]
        super().initialize(ctx)

    # ---------------- Update ----------------
    def update(self, time_s):
        """
        Append the new measurement and its timestamp to the buffers.

        Parameters
        ----------
        time_s : float
            Current simulation time `s`.
        """
        self.buffer.append(self.sensor.get_measurement())
        self.time_buffer.append(time_s)

    # ---------------- Predict ----------------
    def predict(self, state, time_step_prediction_h: float | None = None):
        """
        Predict future values as the mean of the past values at the given lags.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; provides the current time ``state.time``
            `s` and the time step ``state.time_step`` `s`.
        time_step_prediction_h : float | None, optional
            Prediction output time step `h`; must be an integer multiple of the
            simulation time step. If None, the simulation time step is used.

        Returns
        -------
        np.ndarray
            Predicted values for each step in the horizon, shape (n_steps,),
            clipped to be non-negative, in the units of the sensor measurement.
            If not enough history is buffered, the last measurement (0 if the
            buffer is empty) is repeated over the whole horizon.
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
    - an average weekly profile (mean value per (day-of-week, step-in-day))
    - an autoregressive (AR) correction on the residuals at user-specified lags,
      fitted by least squares.

    The model is (re)trained whenever the buffer reaches ``buffer_size_h`` of
    history. Until trained, ``predict`` falls back to repeating the last
    measurement; predictions are clipped to be non-negative.

    Parameters
    ----------
    prediction_horizon_h : float
        Fixed prediction horizon `h`, converted to a number of simulation steps
        at ``initialize`` via int(prediction_horizon_h * 3600 // dt). No
        default (required argument).
    sensor_name : str
        Name of the sensor in ``ctx.environment.sensors`` whose values are
        predicted; also used as ``variable_to_predict`` `-`.
    residual_lags_h : list of float, optional
        Lags `h` for the residual AR model (e.g. [1, 24] for 1 h and 1 day);
        converted to steps at ``initialize``. Defaults to [1, 24].
    name : str, optional
        Name of the predictor `-`. Defaults to ``sensor_name``.
    buffer_size_h : float, optional
        Length of history `h` used to build the weekly profile and fit the AR
        model (converted to steps at ``initialize``). Defaults to 336
        (24 * 14, i.e. 2 weeks).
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
        """
        Fetch the sensor and convert horizon, buffer size and residual lags from
        hours to simulation steps.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; ``ctx.state.time_step`` is the simulation
            time step `s` (dt) and ``ctx.environment.sensors[sensor_name]`` the
            sensor whose measurements are predicted.
        """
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
        """
        Append the new measurement and retrain once the buffer is full.

        Parameters
        ----------
        time_s : float
            Current simulation time `s`.
        """
        self.buffer.append(self.sensor.get_measurement())
        self.time_buffer.append(time_s)

        if len(self.buffer) >= self.buffer_size:
            self._train()

    # ------------------------------------------------------------------

    def _train(self):
        """
        Build the weekly profile and fit the AR residual model by least squares.

        The profile maps (day_of_week, step_in_day) to the mean buffered value;
        the residuals (value - profile) are then regressed on their own values at
        ``residual_lags``. Sets ``is_trained`` when at least one AR sample
        exists.
        """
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
        """
        Return the weekly-profile + AR-residual prediction over
        (now, now + prediction_horizon_h].

        Parameters
        ----------
        state : SimulationState
            Current simulation state; uses ``state.time`` `s` and
            ``state.time_step`` `s`.
        time_step_prediction_h : float, optional
            Prediction output time step `h`; must be an integer multiple of the
            simulation time step. Defaults to None (simulation time step).

        Returns
        -------
        np.ndarray
            Predicted values, shape (n_steps,), clipped to be non-negative, in
            the units of the sensor measurement. If the model is not trained
            yet, the last measurement (0 if the buffer is empty) is repeated
            over the whole horizon.
        """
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
