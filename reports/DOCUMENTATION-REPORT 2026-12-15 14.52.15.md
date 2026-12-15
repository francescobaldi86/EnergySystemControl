# Documentation Report — esc-amanuensis pass over components, sensors, predictors, controllers

**Date:** 2026-12-15 14.52.15
**Scope:** every class under `src/energy_system_control/components/`, `src/energy_system_control/sensors/`, `src/energy_system_control/controllers/` (including `controllers/RL/` and `controllers/predictors.py`).
**Goal (user request):** for each class, the docstring must be (1) complete and clear enough for a reader to understand the class, (2) consistent with the `__init__` signature, (3) document every input parameter with its **unit** and **default value** (if present).

## Baseline (before)

AST audit of the four areas: **107 classes**, of which only 41 had a class docstring and 21 an `__init__` docstring; 94 classes had `__init__` parameters not documented at all. Several existing docstrings were wrong (parameter names not matching the signature, wrong defaults, copy-pasted text — e.g. `ResistanceHeater` described as a heat pump, `Battery`/`Inverter` class docstrings "The inverter is a component").

## What was done

Docstrings only — no executable code, signature, default, import, or test was changed. Work was split across 10 parallel file groups (base components; composite; controlled components; explicit components; grids+storage; sensors; predictors; basic controllers; MPC; RL). **26 files changed, +6435 / -657 lines**, all docstring/comment text.

Standard applied (NumPy style, matching the pre-existing convention in `heat_pumps.py`):

- module-level docstring at the top of every file (role + main classes);
- class docstring for every class: purpose, physical/mathematical model, units, sign convention (flow positive entering the component), assumptions/limits;
- a `Parameters` section (in the `__init__` docstring, per repo convention) documenting **every** `__init__` parameter with type, **unit** (kW, kJ, kWh, K, °C→K via `C2K`, L, m, h, s, W/m², deg, EUR/kWh, [-], …), and "Defaults to X." for every defaulted parameter, including internal unit conversions (×3600, C2K, /1000);
- public methods (`step`, `get_action`, `predict`, …) got summary + Parameters/Returns/Raises where non-trivial.

## Verification (all actually run)

1. **Code-unchanged check:** for each of the 26 changed files, the AST with all bare string statements (docstrings) stripped was compared against `HEAD`. Result: **25/26 identical**. The only real difference is in `controllers/predictors.py` and is exactly the **pre-existing uncommitted user change** (`return pred.values` → `return pred` near `OfflineForecastPredictor.predict`, present in `git diff` before this task started; it was explicitly preserved).
2. **Import check:** `import energy_system_control` plus all 26 modified modules import cleanly with the conda env `EnergySystemControl-dev`.
3. **Coverage check (re-run of the AST audit):** 107/107 classes now have a class docstring; 107/107 classes have every `__init__` parameter documented (the remaining `**kwargs`/`**model_kwargs` entries are documented in standard NumPy kwargs style, without a colon).
4. **Tests:** `python -m pytest tests/unit` → **429 passed, 2 failed, 14 skipped** (49.8 s).
   - `tests/unit/predictors/test_base_predictors.py::TestOfflineForecastPredictor::test_OfflineForecastPredictor_predict` — fails because of the **pre-existing uncommitted code change** in `predictors.py` (test expects a `pd.Series`, code now returns an ndarray). Not caused by docstrings.
   - `tests/unit/controllers/test_ddqn_verification.py::TestQLearningVsDDQN::test_ql_vs_ddqn_similarity` — stochastic RL comparison, mean ΔT ≈ 13.4–14.0 K vs threshold 10 K (value varies run to run). Docstring-only changes cannot affect it (AST-verified); pre-existing/flaky.
   - Skipped: 3 slow RL tests (`--runslow`), 1 slow ML test, 6 known-bug skips in `test_results.py`, plus the offline-predictor network test.

## Open questions / code issues flagged by the docstrings (documented as-is, NOT fixed — amanuensis never changes code)

- `SensorWithMemory.lookback_time`: old comment says hours, but it is compared against `state.time` in seconds — possible latent bug.
- `ChargeControllerWithEngine.min_time_on_h`: compared against seconds without /3600 (unlike sibling controllers) — possible bug.
- `PerfectTimeSeriesPredictor.from_external_data` accepts `prediction_horizon_h` but does not forward it to the constructor — direct call raises `TypeError`.
- `AnaerobicDigesterFromData` calls a non-existent `AnaerobicDigester.from_data`; `Demand.initialize` uses undefined `self.seed`; `ConstantPowerDemand.step` calls `_apply_uncertainty` with a missing argument; `HeatPump.COP` calls `get_efficiency()` without the required `state` argument; `SARSAAgent`/`SARSAController` have signature mismatches that raise `TypeError` on direct instantiation; `QLearningController` default `exploration_policy={}` raises `KeyError` unless a policy with `'type'` is given.
- Unit notes documented in place: MPC `energy_battery` is in kWh (not kJ) as implemented; `cost_of_temperature_violation` effectively acts as EUR/K per step; MPC `horizon` is in hours although the `ValueError` message says "horizon_steps"; grid port sign convention (positive on the grid port = feed-in/sold) documented per tests.
- `HeatPumpLorentzEfficiency` `Wdot_design` branch computes `eta_lorentz = COP_design * Carnot_COP` (multiplication) while the physical relation implies division — possible bug, docstring states the physical definition.

## Notes

- No commits were made; all changes are uncommitted working-tree edits, as required.
- The pre-existing uncommitted modification in `controllers/predictors.py` was preserved byte-for-byte.
- `reports/` is the established location per `docs/AI_DEVELOPMENT_GUIDELINES.md` §12.
