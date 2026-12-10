# Report: Demand Ratio Sensor Implementation

**Date:** 2026-12-09 17:25:19
**Skill:** esc-programmer

---

## 1. What was done

Implemented a new `DemandRatioSensor` class in `src/energy_system_control/sensors/sensors.py` and exported it from the package's public API (`__init__.py`). The sensor computes the **demand ratio**: cumulative hot-water energy consumed so far in the current calendar day, divided by a reference daily consumption value. It supports four reference modes as requested:

| Mode | Description |
|---|---|
| `custom` | User provides a fixed `reference_value_kWh` |
| `iea` | Reads `DHW_profiles_IEA.csv` from the package `data/` folder, sums the column for the given IEA profile (`S`, `M`, `L`, etc.) |
| `previous_day` | Uses the total consumption of the previous calendar day (tracked internally) |
| `past_average` | Uses the running average of all completed days so far |

Also added `tests/unit/controllers/test_demand_ratio_sensor.py` with 10 tests covering all four modes plus validation error paths.

## 2. Why it was done

The demand ratio is a useful state variable for RL controllers managing hot water generation: it tells the agent how much of the day's expected demand has already been consumed, enabling anticipatory behavior (e.g., pre-heating before peak demand). The article referenced by the user defines it as "the ratio of consumption up to the current time of today, over the total consumption of previous day."

## 3. How it was done

- **Base class:** `DemandRatioSensor` extends `ComponentSensor`, following the same pattern as `HotWaterDemandSensor` — it resolves the demand component's fluid port and reads mass flow + temperatures to compute instantaneous thermal power (`mdot * cp * (T_hot - T_cold)`).
- **Energy integration:** On each `measure()` call, power (kW) is multiplied by `state.time_step / 3600` to get energy (kWh) for that step, accumulated into `_cumulative_today_kWh`.
- **Day-boundary detection:** Uses `state.simulation_start_datetime + state.time` to compute the current calendar day index. When the day changes, the completed day's total is appended to `_daily_totals_kWh` and the cumulative counter resets. Falls back to `time // 86400` if no start datetime is set.
- **IEA mode:** Uses `importlib.resources.files("energy_system_control.data")` to locate `DHW_profiles_IEA.csv` (same pattern as `HotWaterDemand.from_iea`). Each row is a 15-min slot in kWh, so the daily total is the column sum (e.g., M = 5.845 kWh, S = 2.1 kWh, L = 11.55 kWh).
- **Dynamic modes:** `previous_day` uses the last entry in `_daily_totals_kWh`; `past_average` uses the mean. Before the first day completes, both fall back to 1.0 kWh to avoid division by zero (ratio will be 0 until demand accumulates).
- **Validation:** Constructor validates that `reference_mode` is one of the four allowed values, that `custom` mode has a positive `reference_value_kWh`, and that `iea` mode has a profile that exists in the CSV.

### Key design decisions

- The sensor computes power directly from the port (same formula as `HotWaterDemandSensor`) rather than wrapping another sensor, keeping it self-contained.
- Day boundaries are based on calendar days (midnight-to-midnight) using the simulation start datetime, not on 24-hour blocks from t=0. This matches the article's "end of day" semantics.
- Division-by-zero is guarded: if the reference is 0 or unavailable, the ratio is set to 0.0.

### Limitations (explicit)

- The IEA CSV currently contains only profiles `S`, `M`, `L` (not `XS` or `XL`). Requesting `XS` or `XL` will raise a clear `ValueError` listing available profiles.
- The sensor assumes the demand component has a fluid port with `mass` flow and temperature — same assumption as `HotWaterDemandSensor`.
- For `previous_day` and `past_average` modes, the reference is unavailable (falls back to 1.0) until at least one full day has completed.

## 4. Verification

- 10 new tests pass: custom mode (validation + full simulation), IEA mode (profile loading for S/M, invalid profile, missing profile, full simulation), previous_day and past_average modes (3-day simulation, daily totals tracked, ratios finite and non-negative), invalid mode rejection.
- 60 existing RL/DDQN unit tests pass — no regressions.

## 5. References

- IEA SHC Task 26 / DHW profiles: `src/energy_system_control/data/DHW_profiles_IEA.csv` (package data file).
- Heat flow formula: Q = mdot * cp * deltaT, using `WATER.cp` from `energy_system_control.constants` — consistent with `HotWaterDemandSensor.measure()`.
- `importlib.resources.files` pattern: same as `HotWaterDemand.from_iea()` in `demands.py`.
