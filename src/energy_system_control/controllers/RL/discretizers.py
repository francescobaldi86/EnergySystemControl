"""Discretization utilities for the tabular reinforcement-learning controllers.

This module turns the raw observations and predictions of an
:class:`~energy_system_control.controllers.RL.RLcontrollers.RLControllerTabular`
into the discrete state tuple used as key of the agents' Q-table:

- :class:`TemporalAggregator` -- reduce a 1D time series (e.g. a forecast over
  the prediction horizon) to a fixed number of blocks via "mean", "sum" or "max".
- :class:`Discretizer` -- map scalar or vector values onto ``n_bins`` uniform
  bins between ``vmin`` and ``vmax``.
- :class:`StateDiscretizer` -- build the discrete RL state tuple from the
  controller's ``obs`` and ``predictions`` dicts using a per-variable config dict.

All quantities are expressed in the internal units of the package (SI units,
with power in [kW] and energy in [kJ]), so e.g. temperatures are in [K] and
powers in [kW].
"""
import numpy as np

class TemporalAggregator:
    """Reduce a 1D array of consecutive values (e.g. a forecast time series) to
    ``n_blocks`` aggregated values, one per block.

    The array is split into ``n_blocks`` consecutive blocks of ``n // n_blocks``
    elements each (the last block also takes any remainder), and each block is
    reduced with ``agg_func``. If the array has fewer elements than ``n_blocks``,
    it is returned unchanged.
    """

    def __init__(self, n_blocks: int, agg_func: str = "mean"):
        """
        Parameters
        ----------
        n_blocks : int
            Number of time blocks to reduce the series to [-].
        agg_func : str, optional
            Aggregation function applied to each block: "mean", "sum" or "max" [-].
            Defaults to "mean".
        """
        self.n_blocks = n_blocks
        self.agg_func = agg_func

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Aggregate a 1D array into ``n_blocks`` values.

        Parameters
        ----------
        values : np.ndarray
            1D array of values to aggregate, in the unit of the underlying
            variable (e.g. [kW] for a power forecast).

        Returns
        -------
        np.ndarray
            Array of length ``min(n_blocks, len(values))`` with the aggregated
            block values, in the same unit as ``values``.

        Raises
        ------
        ValueError
            If ``values`` is not 1D, or if ``agg_func`` is not "mean", "sum" or "max".
        """

        if values.ndim != 1:
            raise ValueError("TemporalAggregator only supports 1D arrays")
        n = len(values)
        if n < self.n_blocks:
            return values  # If there are fewer values than blocks, just return the original values
        else:
            block_size = n // self.n_blocks
            reduced = []


            for i in range(min(self.n_blocks, n)):  # in case n < n_blocks  
                start = i * block_size
                end = (i + 1) * block_size if i < self.n_blocks - 1 else n
                block = values[start:end]

                if self.agg_func == "mean":
                    reduced.append(np.mean(block))
                elif self.agg_func == "sum":
                    reduced.append(np.sum(block))
                elif self.agg_func == "max":
                    reduced.append(np.max(block))
                else:
                    raise ValueError(f"Unknown aggregation: {self.agg_func}")

            return np.array(reduced)
    

class Discretizer:
    """Map scalar or vector values onto ``n_bins`` uniform bins between ``vmin``
    and ``vmax``.

    Bin edges are ``np.linspace(vmin, vmax, n_bins + 1)``; input values are first
    clipped to ``[vmin, vmax]``, then assigned to a bin with ``np.digitize`` (bin 0
    for ``vmin``, bin ``n_bins - 1`` for ``vmax``). If a ``temporal_aggregator`` is
    given, array-valued inputs are first reduced over time with it, so each
    aggregated value yields one bin index.
    """

    def __init__(
        self,
        vmin: float,
        vmax: float,
        n_bins: int,
        temporal_aggregator: TemporalAggregator | None = None,
    ):
        """
        Parameters
        ----------
        vmin : float
            Lower bound of the first bin, in the unit of the discretized variable
            (e.g. [K] for a temperature, [kW] for a power, [-] for a SOC).
        vmax : float
            Upper bound of the last bin, in the same unit as ``vmin``. Must be
            greater than ``vmin``.
        n_bins : int
            Number of uniform bins [-]. Must be >= 1.
        temporal_aggregator : TemporalAggregator, optional
            If provided, array-valued inputs (e.g. forecasts over the prediction
            horizon) are first aggregated over time with this object before
            discretization. Defaults to None (no aggregation).
        """

        self.vmin = vmin
        self.vmax = vmax
        self.n_bins = n_bins
        self.temporal_aggregator = temporal_aggregator
        self.bin_edges = np.linspace(vmin, vmax, n_bins + 1)

    def _digitize(self, values: np.ndarray) -> np.ndarray:
        """Clip ``values`` to [vmin, vmax] and return their bin indices (int array)."""

        values = np.clip(values, self.vmin, self.vmax)
        bin_idx = np.digitize(values, self.bin_edges) - 1
        return np.minimum(bin_idx, self.n_bins - 1)

    def discretize(self, value) -> np.ndarray:
        """Discretize a scalar or an array of values.

        Parameters
        ----------
        value : float or int or np.ndarray
            Value(s) to discretize, in the unit of the discretized variable
            (e.g. [K], [kW], [-]). Arrays are optionally reduced over time with
            ``temporal_aggregator`` first.

        Returns
        -------
        np.ndarray
            Array of bin indices in ``[0, n_bins - 1]`` [-], one per input value
            (or per aggregated block).
        """

        if isinstance(value, np.ndarray):
            if self.temporal_aggregator:  # If there is a temporal aggregator, we use it
                values = self.temporal_aggregator.transform(value)
            else:
                values = value
        else: # In case it's a float or int
            values = np.array([value])

        return self._digitize(values)

    
class StateDiscretizer:
    """Build the discrete RL state tuple from the controller's observations and
    predictions.

    Each variable appearing in the controller's ``obs`` must either have an entry
    in the ``config`` dict (and is then discretized) or be an integer (and is then
    appended to the state as-is). Every variable appearing in ``predictions`` must
    have a config entry.
    """

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : dict
            Mapping of variable name (a key of the controller's ``sensors`` or
            ``predictors`` dicts, i.e. the name under which the observation or
            prediction appears in ``obs`` / ``predictions``) to a dict with keys:

            - "min" : float -- lower bound of the first bin, in the unit of the
              variable (e.g. [K] for a temperature, [kW] for a power, [-] for a SOC).
            - "max" : float -- upper bound of the last bin, same unit as "min".
            - "bins" : int -- number of uniform bins [-].
            - "temporal" : optional dict {"n_blocks": int, "agg": "mean"|"sum"|"max"}
              -- if present, array-valued predictions (e.g. a forecast over the
              prediction horizon) are first aggregated into "n_blocks" values
              with aggregation "agg" (defaults to "mean") and then discretized.

            Example::

                {'storage tank temperature': {"min": C2K(30), "max": C2K(80), "bins": 10},
                 'pv_forecast': {"min": 0, "max": 5, "bins": 5,
                                 "temporal": {"n_blocks": 3, "agg": "mean"}}}
        """

        self.discretizers = {}

        for var, cfg in config.items():
            aggregator = None

            if "temporal" in cfg:
                aggregator = TemporalAggregator(
                    n_blocks=cfg["temporal"]["n_blocks"],
                    agg_func=cfg["temporal"].get("agg", "mean"),
                )

            self.discretizers[var] = Discretizer(
                vmin=cfg["min"],
                vmax=cfg["max"],
                n_bins=cfg["bins"],
                temporal_aggregator=aggregator,
            )

    def transform(self, obs: dict = {}, predictions: dict = {}) -> tuple:
        """Discretize observations and predictions into the RL state tuple.

        Observations are processed first, then predictions; within each dict the
        insertion order is preserved. Values are clipped to the configured
        [min, max] range before discretization.

        Parameters
        ----------
        obs : dict, optional
            Observations, mapping variable name to its current value in internal
            units (temperatures [K], powers [kW], SOC [-]). Integer values without
            a config entry are appended to the state unchanged. Defaults to {}.
        predictions : dict, optional
            Predictions, mapping variable name to a scalar or 1D array (e.g. a
            forecast over the prediction horizon) in internal units. Every
            prediction variable must have a config entry. Defaults to {}.

        Returns
        -------
        tuple
            Tuple of bin indices (int, in ``[0, bins-1]`` per variable) forming the
            discrete RL state used as Q-table key.

        Raises
        ------
        ValueError
            If a non-integer observation or any prediction variable has no
            discretizer configured.
        """

        state = []
        for var, value in obs.items():
            if var in self.discretizers.keys():
                values = self.discretizers[var].discretize(value)
                state.extend(values.tolist())
            else:
                if isinstance(value, int):
                    state.extend([value])
                else:
                    raise ValueError(f'Observed variable {var} is not an integer and no discretizer was provided')
        for var, value in predictions.items():
            if var in self.discretizers.keys():
                values = self.discretizers[var].discretize(value)
                state.extend(values.tolist())
            else:
                raise ValueError(f'Prediction variable {var} is not an integer and no discretizer was provided')
        return tuple(state)