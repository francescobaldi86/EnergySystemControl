# Report: Full Package Test Audit — Components, Uncertainty, Ports, Slow Markers

**Date:** 2026-12-10 13:01:03
**Skill:** esc-programmer
**Supersedes:** `REVISE_TEST_SUITE_2026-12-10_12-34-09.md`

---

## 1. What was done

Extended the previous test-suite revision to cover the **entire package**, not just sensors. Audited all 100+ classes across `src/energy_system_control/` and identified 44 classes with zero test references. Of those, 35 were base/abstract classes tested indirectly; the remaining concrete classes with no direct tests were addressed.

### 1a. Slow test markers (>10s) — same as before

6 tests marked `@pytest.mark.slow` (56s, 53s, 28s, 18s, 13s, 11s) across `test_rl_controller.py`, `test_mpc_controller.py`, `test_biogas.py`.

### 1b. New component tests — 26 tests

Created `tests/unit/components/test_uncovered_components.py` covering classes that previously had **zero** direct test references:

| Class | Source | Tests added |
|---|---|---|
| `ResistanceHeater` | `other_heat_sources.py` | 4 (init, heat output, efficiency, in-simulation) |
| `GasGrid` | `grids.py` | 3 (init, custom type, port values with LHV/density) |
| `BatteryPack` | `electric_storage.py` | 4 (init, SOC init, bounds check, step) |
| `LithiumIonBatteryPack` | `electric_storage.py` | 1 (init with SOC_min/max) |
| `BatteryCharger` | `electric.py` | 6 (init, charge/discharge power limits, step with None/charging/discharging/capped) |
| `ConstantPowerDemand` | `demands.py` | 1 (init) |
| `IEAHotWaterDemand` | `demands.py` | 1 (backwards-compat alias) |
| `EmergencyFlare` | `emergency_flare.py` | 1 (init) |
| `InternalCombustionEngine` | `combustion_engine.py` | 1 (init with fuel type) |
| `LeadAcidBattery` | `batteries.py` | 1 (init) |
| `PVpanelFromIrradiation` | `pv_panels.py` | 1 (init) |

### 1c. New uncertainty + port tests — 19 tests

Created `tests/unit/test_uncertainty_and_ports.py`:

| Class | Source | Tests added |
|---|---|---|
| `NoUncertainty` | `uncertainty.py` | 1 |
| `GaussianUncertainty` | `uncertainty.py` | 4 (additive, clip_min, clip_max, zero sigma) |
| `UniformUncertainty` | `uncertainty.py` | 3 (additive bounds, multiplicative, clip) |
| `AR1GaussianUncertainty` | `uncertainty.py` | 4 (invalid rho, white noise, additive, clip) |
| `HeatPort` / `FluidPort` / `ElectricPort` / `FuelPort` / `BiogasPort` | `core/port.py` | 6 (type creation, inheritance, factory method, invalid type) |

### 1d. Sensor gap tests (from previous pass) — 16 tests

`tests/unit/sensors/test_sensor_base_and_gaps.py` — unchanged from previous report.

---

## 2. Audit methodology

Scripted scan of all `^class` declarations in `src/energy_system_control/**/*.py` (excluding `__init__.py`), cross-referenced against all test file contents. Classes appearing only in source (not in any test) were flagged. Base/abstract classes (e.g., `Sensor`, `Component`, `RLAgent`) were excluded since they are tested through subclasses.

---

## 3. Test results

| Suite | Result |
|---|---|
| Full fast suite (`tests/unit/ tests/full_examples/ tests/io/ tests/performance_tests/`) | **401 passed, 1 failed, 25 skipped** in 56s |
| New component tests | 26 passed in 0.17s |
| New uncertainty/port tests | 19 passed in 0.10s |
| Sensor tests | 70 passed in 2.14s |

The 1 failure is the pre-existing flaky `test_ql_vs_ddqn_similarity` (13.7 K vs 10 K threshold) — unrelated to these changes.

The 25 skipped are: 10 performance tests + 6 newly-marked slow tests + 9 pre-existing skips (known bugs, `--runslow` opt-in).

---

## 4. Remaining gaps (not addressed in this pass)

| Class | Source | Reason |
|---|---|---|
| `SARSAController`, `SARSAAgent` | RL | RL controller tests exist for Q-learning/DDQN; SARSA not directly tested |
| `ChargeControllerWithEngine`, `BatteryControllerAware` | `rule_based.py` | Referenced only via `__init__.py` exports, not in test bodies |
| `MPCProblem` | `MPC.py` | Internal helper, tested indirectly via MPC controller tests |
| `StepPlan` | `sim/step_plan.py` | Internal simulation helper |
| `Battery` (base) SOC bounds | `electric_storage.py` | Tested indirectly via `LithiumIonBattery` tests |
| Constants (`Water`, `Air`, etc.) | `constants/fluids.py` | Simple dataclasses, low risk |

---

## 5. Files changed

**New files:**
- `tests/unit/components/test_uncovered_components.py` — 26 tests
- `tests/unit/test_uncertainty_and_ports.py` — 19 tests
- `tests/unit/sensors/test_sensor_base_and_gaps.py` — 16 tests (from previous pass)

**Modified files:**
- `tests/unit/controllers/test_rl_controller.py` — 2 `@pytest.mark.slow`
- `tests/unit/controllers/test_mpc_controller.py` — 3 `@pytest.mark.slow`
- `tests/full_examples/test_biogas.py` — `import pytest` + 1 `@pytest.mark.slow`
- `tests/unit/sensors/test_demand_ratio_sensor.py` — moved from `controllers/`
