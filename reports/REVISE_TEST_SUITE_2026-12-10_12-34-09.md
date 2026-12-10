# Report: Revise Testing Approach — Slow Markers + Sensor Coverage Gaps

**Date:** 2026-12-10 12:34:09
**Skill:** esc-programmer

---

## 1. What was done

### 1a. Slow test markers (>10s execution time)

Ran the full test suite with `--durations=0` to measure per-test execution time. Identified 6 tests exceeding 10 seconds and marked them with `@pytest.mark.slow` so they are skipped by default (consistent with the existing `--runslow` mechanism in `conftest.py`):

| Test | Duration | File |
|---|---|---|
| `test_RL_HybridDHW_application_TandP_with_minimum_switch_time_hour_HiFi_model` | 56.2s | `tests/unit/controllers/test_rl_controller.py` |
| `test_RL_HybridDHW_application_TandP_with_minimum_switch_time_SOC` | 52.7s | `tests/unit/controllers/test_rl_controller.py` |
| `test_MPC_perfect_vs_HybridAR_predictors` | 28.5s | `tests/unit/controllers/test_mpc_controller.py` |
| `test_MPC_HybridDHW_application` | 17.9s | `tests/unit/controllers/test_mpc_controller.py` |
| `test_biogas_3` | 12.8s | `tests/full_examples/test_biogas.py` |
| `test_MPC_with_hybrid_AR_predictors` | 10.9s | `tests/unit/controllers/test_mpc_controller.py` |

Added `import pytest` to `test_biogas.py` (was missing).

### 1b. Test file relocation

Moved `tests/unit/controllers/test_demand_ratio_sensor.py` → `tests/unit/sensors/test_demand_ratio_sensor.py` (it tests sensors, not controllers).

### 1c. New gap-coverage tests

Created `tests/unit/sensors/test_sensor_base_and_gaps.py` with 16 new tests covering previously untested code paths in `sensors.py`:

| Area | Tests added |
|---|---|
| `HeatPowerSensor` direct (init + in-simulation heat flow) | 2 |
| `PowerSensor.scale_factor` (stored + default) | 2 |
| `PowerSensor.measure()` at `time_id==0` returns 0.0 | 1 |
| `PowerSensor.measure()` at `time_id>0` reads port flow | 1 |
| `PortSensor` with `Port` object (not string) | 1 |
| `ComponentSensor._get_component()` KeyError path | 1 |
| `Sensor.reset()` sets measurement to None | 1 |
| `DemandRatioSensor.reset()` clears all state | 1 |
| `DemandRatioSensor._get_current_day()` fallback (no datetime) | 1 |
| `DemandRatioSensor._get_current_day()` midnight crossing with datetime | 1 |
| `DemandRatioSensor.measure()` raises on None power | 1 |
| `DemandRatioSensor.measure()` raises on missing source sensor | 1 |
| `HotWaterDemandRatioSensor` previous_day in simulation | 1 |
| `HotWaterDemandRatioSensor` past_average in simulation | 1 |

---

## 2. Why it was done

- **Slow tests blocking CI:** 6 tests taking 10-56s each made the default test run unnecessarily slow. Marking them `slow` lets developers run a fast subset by default and the full suite on demand via `--runslow`.
- **Misplaced test file:** `test_demand_ratio_sensor.py` lived under `controllers/` despite testing sensor classes — misleading for future maintainers.
- **Coverage gaps in sensors.py:** Several public classes and parameters (`HeatPowerSensor`, `PowerSensor.scale_factor`, `time_id==0` behavior) had zero direct test coverage. Edge cases like `None` power, missing source sensor, day-boundary fallback, and `reset()` were untested.

---

## 3. How it was done

### Test timing methodology
Ran `python -m pytest tests/ --durations=0 -q` to get per-test call durations. Used the 10s threshold as specified.

### Slow marker convention
The package already has a `--runslow` option in `tests/conftest.py` that skips tests marked `@pytest.mark.slow`. Applied this existing convention to the 6 slow tests.

### New test design
New tests in `test_sensor_base_and_gaps.py` use lightweight mock environments (simple classes with `ports`/`sensors`/`components` dicts) where possible to avoid full simulation overhead, and real simulations only where needed (HeatPowerSensor, HotWaterDemandRatioSensor dynamic modes).

### Test results
- **186 passed, 10 skipped** in the fast subset (sensors + components + core + selected controllers + full_examples + io) — 11.15s total
- **80 passed** in sensors + performance tests with `--runslow` — 2.98s
- **4 passed** in biogas full examples with `--runslow` — 19.88s
- Slow tests correctly skipped without `--runslow`, correctly executed with it

---

## 4. Coverage analysis: sensors.py

### Before
| Class | Tests | Gaps |
|---|---|---|
| `Sensor` (ABC) | indirect | `reset()`, `initialize()` not directly tested |
| `PortSensor` | indirect | Port object constructor not tested |
| `ComponentSensor` | indirect | `_get_component()` error path not tested |
| `FlowTemperatureSensor` | 3 | OK |
| `PowerSensor` | 4 (via ElectricPowerSensor) | `scale_factor`, `time_id==0` not tested |
| `ElectricPowerSensor` | 4 | OK |
| `HeatPowerSensor` | 0 direct | No init or measurement test |
| `SOCSensor` | 4 | OK |
| `TankTemperatureSensor` | 5 | OK |
| `HotWaterDemandSensor` | 5 | OK |
| `SensorWithMemory` | 12 | OK |
| `DemandRatioSensor` | 21 (in wrong dir) | reset, day fallback, None power, missing sensor |
| `HotWaterDemandRatioSensor` | (in the 21) | dynamic modes in simulation |

### After
All identified gaps are now covered. Sensor test count went from 54 to 70.

---

## 5. Remaining observations (not addressed)

- **`test_ddqn_verification.py::test_ql_vs_ddqn_similarity`** is a pre-existing flaky stochastic test (fails ~13-14 K vs 10 K threshold). Not addressed here — it needs a separate fix (wider threshold, multi-seed, or distribution comparison).
- **Other source files** (`controllers/`, `components/`, `sim/`, `core/`) have their own test files but were not exhaustively audited in this pass. A similar coverage audit for those modules would be a natural follow-up.
- **5 tests in `test_results.py`** are skipped due to a known bug (`_get_cumulated_result_with_sign` uses `.loc` on numpy arrays). Pre-existing, not addressed.

---

## Files changed

- `tests/unit/controllers/test_rl_controller.py` — 2 `@pytest.mark.slow` decorators
- `tests/unit/controllers/test_mpc_controller.py` — 3 `@pytest.mark.slow` decorators
- `tests/full_examples/test_biogas.py` — `import pytest` + 1 `@pytest.mark.slow`
- `tests/unit/controllers/test_demand_ratio_sensor.py` → `tests/unit/sensors/test_demand_ratio_sensor.py` (moved)
- `tests/unit/sensors/test_sensor_base_and_gaps.py` — new file, 16 tests
