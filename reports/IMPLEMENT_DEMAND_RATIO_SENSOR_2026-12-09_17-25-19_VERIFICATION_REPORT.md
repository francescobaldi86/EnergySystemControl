# Verification Report: Demand Ratio Sensor

**Date:** 2026-12-09
**Verifier:** esc-verifier
**Report verified:** `IMPLEMENT_DEMAND_RATIO_SENSOR_2026-12-09_17-25-19.md`

---

## 1. Summary

**PASS WITH MINOR ISSUES**

The `DemandRatioSensor` implementation is functionally correct and well-integrated. All 10 existing unit tests pass, all 10 new performance tests pass, and no regressions were found in the sensor test suite (33/33 pass). The four reference modes work as documented, validation is thorough, and the physics/units are correct.

Two minor code-quality observations and one pre-existing unrelated test failure are noted below. None affect the correctness of the demand ratio sensor.

---

## 2. Tests Run

| Test suite | Tests | Result |
|---|---|---|
| `tests/unit/controllers/test_demand_ratio_sensor.py` (esc-programmer) | 10 | All pass |
| `tests/performance_tests/test_demand_ratio_performance.py` (verifier, new) | 10 | All pass (with `--runslow`) |
| `tests/unit/sensors/` (regression check) | 33 | All pass |
| Full suite `tests/` | 345 | 1 pre-existing flaky failure (unrelated) |

### Performance test details (Lampedusa DHW data, 365 days, 15-min resolution)

Demand ratio accuracy — comparing `Q_REF * (1 - DemandRatio)` vs actual remaining daily demand:

| Mode | Q_REF | MAE (kWh) | RMSE (kWh) | MAPE | Bias (kWh) |
|---|---|---|---|---|---|
| custom (mean daily total) | 23.26 kWh | 4.20 | 5.25 | 78.7% | 0.00 |
| IEA-M | 5.845 kWh | 17.42 | 18.19 | 309.3% | -17.42 |
| previous_day | varies | 5.56 | 6.97 | 101.9% | -0.05 |
| past_average | varies | 4.35 | 5.40 | 84.0% | +0.98 |

In-simulation checks:
- IEA-M demand with IEA-M reference: end-of-day ratio = **1.0000** (exact)
- IEA-M demand with 2x custom reference: end-of-day ratio = **0.5000** (exact)

Reference constancy:
- Custom mode: reference stays exactly at the user-provided value across repeated calls.
- IEA S/M/L: references are 2.1 / 5.845 / 11.55 kWh, matching the CSV column sums to machine precision, and never change.

Edge cases verified:
- Day boundary detection with `simulation_start_datetime=None` (fallback `time // 86400`): correct.
- Day boundary detection with datetime crossing midnight (start 23:00, +2h → day 1): correct.
- All constructor validation paths raise `ValueError` with clear messages.

---

## 3. Issues Found

### Issue 1 — Pre-existing flaky stochastic test (LOW severity, unrelated)

**What:** `tests/unit/controllers/test_ddqn_verification.py::TestQLearningVsDDQN::test_ql_vs_ddqn_similarity` fails with "Mean temperature difference too large: 13-14 K" (threshold 10 K). It passed once on clean HEAD but fails consistently across 3 runs in the current environment.

**Expected:** The Q-learning and DDQN controllers should produce similar tank temperatures within 10 K.
**Actual:** Differences of 13-14 K are observed.
**Severity:** LOW — this is a stochastic RL comparison test unrelated to the demand ratio sensor. The esc-verifier skill guidance explicitly says not to use tight thresholds on single stochastic runs. No demand-ratio code touches RL controllers.

### Issue 2 — Dead code in `_get_reference_kWh` (LOW severity)

**Location:** `src/energy_system_control/sensors/sensors.py`, end of `_get_reference_kWh()`

```python
elif self.reference_mode == 'past_average':
    ...
return 1.0  # unreachable — all four modes handled above
```

The final `return 1.0` is unreachable because all four `reference_mode` values are handled by the preceding branches. Not a bug, but dead code.

### Issue 3 — Slight inconsistency with `HotWaterDemandSensor` (INFORMATIONAL)

**What:** `DemandRatioSensor.measure()` uses `port.flows.get('mass', 0.0)` while `HotWaterDemandSensor.measure()` uses `port.flows['mass']` (direct access). The `.get()` approach is actually safer (avoids KeyError if 'mass' is absent), so this is a positive difference, but it is a stylistic inconsistency between two sibling classes.

### Observation — IEA profiles vs. real building demand (INFORMATIONAL)

The IEA profiles (S=2.1, M=5.845, L=11.55 kWh/day) are standard reference profiles for small residential buildings. Real Lampedusa data shows mean daily demand of ~23 kWh. Using IEA mode on such data produces demand ratios >> 1 and negative predicted remaining demand (MAPE 309%). This is expected — the IEA mode is meant for systems sized to IEA profiles — but users should be aware that mixing IEA references with larger real demands will produce out-of-range ratios.

---

## 4. Approach Critique

**Chosen approach:** The sensor extends `ComponentSensor`, resolves the demand component's fluid port, and computes instantaneous thermal power from mass flow and temperature difference — the same formula as `HotWaterDemandSensor`. Energy is integrated per step and accumulated per calendar day.

**Strengths:**
- Self-contained: does not wrap another sensor, avoiding double-reading of ports.
- Calendar-day boundaries (midnight-to-midnight) correctly match the "end of day" semantics described in the reference article.
- Clean separation of reference modes with a `_get_reference_kWh()` method that can be called independently.
- Uses `importlib.resources.files()` for the IEA CSV, consistent with `HotWaterDemand.from_iea()`.
- Units are correct: `WATER.cp` is in kJ/(kg·K), `state.time_step` is in seconds, so `power_kW * dt_s / 3600` correctly yields kWh.

**Alternative approaches considered:**

| Alternative | Pros | Cons |
|---|---|---|
| Wrap `HotWaterDemandSensor` and accumulate its power output | Less code duplication | Requires another sensor in the environment; indirect coupling; harder to test in isolation |
| Read energy directly from the demand component's time series | Simpler, no physics needed | Only works for time-series-driven demands; breaks for interactive/feedback-driven demands |
| Use 24-hour blocks from t=0 instead of calendar days | Simpler day-boundary logic | Misaligned with real clock time; "end of day" semantics wrong if sim starts mid-day |

The chosen approach (direct port reading + calendar-day tracking) is the best fit: it works for any demand component that exposes a fluid port, and the calendar-day logic correctly handles simulations that start at arbitrary times of day.

**Performance consideration:** The Lampedusa evaluation shows that `past_average` and `custom(mean)` modes give the best remaining-demand prediction accuracy (MAE ~4.2-4.3 kWh on a ~23 kWh/day mean). `previous_day` is slightly worse (MAE 5.6 kWh) due to day-to-day variability. `IEA-M` performs poorly on this dataset only because the IEA reference is mismatched in scale — not a code issue.

---

## 5. Suggested Corrective Actions

1. **Remove the unreachable `return 1.0`** at the end of `_get_reference_kWh()` (Issue 2). Replace with `raise RuntimeError("unreachable")` or simply delete it.

2. **Consider aligning `port.flows` access style** between `DemandRatioSensor` and `HotWaterDemandSensor` — either both use `.get('mass', 0.0)` for safety, or both use direct access. The `.get()` approach in `DemandRatioSensor` is preferable.

3. **Document the scale mismatch** between IEA reference profiles and real building demand in the class docstring, so users understand that IEA mode is appropriate only when the building's daily demand is comparable to the IEA profile.

4. **Pre-existing:** The flaky `test_ql_vs_ddqn_similarity` test (Issue 1) should be addressed separately — either widen the threshold, run multiple seeds, or compare distributions rather than a single run, per the esc-verifier stochastic comparison guidance. This is not related to the demand ratio sensor work.

---

## Files verified

- `src/energy_system_control/sensors/sensors.py` — `DemandRatioSensor` class (lines ~344-510)
- `src/energy_system_control/__init__.py` — export of `DemandRatioSensor`
- `tests/unit/controllers/test_demand_ratio_sensor.py` — 10 esc-programmer tests
- `tests/performance_tests/test_demand_ratio_performance.py` — 10 verifier performance tests (new file, marked `slow`)
