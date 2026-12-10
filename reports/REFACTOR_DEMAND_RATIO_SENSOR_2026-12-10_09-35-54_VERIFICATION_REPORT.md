# Verification Report: Refactored DemandRatioSensor / HotWaterDemandRatioSensor

**Date:** 2026-12-10
**Verifier:** esc-verifier
**Report verified:** `REFACTOR_DEMAND_RATIO_SENSOR_2026-12-10_09-35-54.md`

---

## 1. Summary

**PASS WITH ONE TEST ISSUE**

The refactored class hierarchy works correctly. The two changes made since the esc-programmer implementation are both improvements, but one of them broke an existing test's error-message expectation. All functionality is correct; only a test regex needs updating.

---

## 2. Tests Run

| Suite | Tests | Result |
|---|---|---|
| `tests/unit/controllers/test_demand_ratio_sensor.py` | 21 | 20 pass, 1 fail (stale regex) |
| `tests/performance_tests/test_demand_ratio_performance.py` | 10 | All pass (with `--runslow`) |
| `tests/unit/sensors/` (regression) | 33 | All pass |

Manual verification checks all pass:
- `None` power from source sensor now raises `ValueError` (confirmed in source)
- Invalid IEA profile (`'XXL'`) rejected early with clear message
- Valid profiles S/M/L load correctly (2.1 / 5.845 / 11.55 kWh)
- Generic `DemandRatioSensor` still rejects `iea` mode

---

## 3. Issues Found

### Issue 1 — Stale test expectation for IEA invalid profile error message (LOW severity)

**Location:** `tests/unit/controllers/test_demand_ratio_sensor.py`, `test_iea_invalid_profile`

**What changed:** The user added a `valid_iea_profiles = {'S', 'M', 'L'}` pre-check in `HotWaterDemandRatioSensor.__init__` that fires before `_load_iea_daily_total()`. This means an invalid profile like `'XXL'` now raises:

```
ValueError: iea_profile must be one of {'L', 'M', 'S'}, got 'XXL'
```

instead of the previous:

```
ValueError: IEA profile 'XXL' not found in DHW_profiles_IEA.csv. Available profiles: ['S', 'M', 'L']
```

**Test expectation:** `pytest.raises(ValueError, match="not found")` — the regex `"not found"` no longer matches the new message.

**Expected:** Test should match the new (arguably better) error message.
**Actual:** Test fails with `AssertionError: Regex pattern did not match`.
**Severity:** LOW — the new behavior is actually an improvement (fails faster, clearer message listing valid profiles). The test regex just needs updating from `"not found"` to `"must be one of"`.

### Observation — `None` power now raises instead of defaulting to 0.0 (INFORMATIONAL)

**What changed:** In `DemandRatioSensor.measure()`, the `None` check for `power_kW` was changed from `power_kW = 0.0` to `raise ValueError(...)`. This is a stricter, safer behavior — a `None` measurement from the source sensor indicates a real problem that should not be silently masked.

---

## 4. Approach Critique

Both changes are improvements over the original esc-programmer implementation:

1. **Early IEA profile validation** (`valid_iea_profiles` set): Catches invalid profiles at construction time with a hardcoded list, before touching the filesystem. The old code only discovered invalid profiles when reading the CSV. The new approach is faster and the error message is arguably clearer. The only downside is that the valid profile list is now duplicated (hardcoded set + CSV columns); if new profiles are added to the CSV, the set must be updated too. A more maintainable approach would be to validate against the CSV columns directly (as `_load_iea_daily_total` already does).

2. **`None` power raises `ValueError`**: Correct defensive behavior. Silently treating `None` as 0.0 could mask sensor failures and produce misleading demand ratios.

The overall two-level hierarchy (generic `DemandRatioSensor` wrapping any source sensor + `HotWaterDemandRatioSensor` with IEA mode and type validation) is well-designed: composition over inheritance for the source sensor, a clean validation hook, and eager IEA resolution at construction time.

---

## 5. Suggested Corrective Actions

1. **Update the test regex** in `test_iea_invalid_profile` from `match="not found"` to `match="must be one of"` (or simply `match="iea_profile"`) to match the new error message.

2. **Consider removing the hardcoded `valid_iea_profiles` set** and relying solely on `_load_iea_daily_total()`'s CSV column check — this avoids duplication and automatically supports any profiles added to the CSV in the future. The error message from the CSV check (`"IEA profile 'XXL' not found in DHW_profiles_IEA.csv. Available profiles: ['S', 'M', 'L']"`) is equally clear.

---

## Files verified

- `src/energy_system_control/sensors/sensors.py` — `DemandRatioSensor` and `HotWaterDemandRatioSensor` (as provided by user)
- `tests/unit/controllers/test_demand_ratio_sensor.py` — 21 tests
- `tests/performance_tests/test_demand_ratio_performance.py` — 10 tests
- `tests/unit/sensors/` — 33 regression tests
