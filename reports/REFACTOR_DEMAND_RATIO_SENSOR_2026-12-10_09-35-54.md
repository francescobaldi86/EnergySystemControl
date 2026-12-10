# Report: Refactor DemandRatioSensor into Generic + HotWater-Specific Hierarchy

**Date:** 2026-12-10 09:35:54
**Skill:** esc-programmer
**Trigger:** esc-verifier report on `IMPLEMENT_DEMAND_RATIO_SENSOR_2026-12-09_17-25-19.md` + user feedback

---

## 1. What was done

Refactored the monolithic `DemandRatioSensor` into a two-level class hierarchy:

| Class | Extends | Source | Modes |
|---|---|---|---|
| `DemandRatioSensor` | `Sensor` | Any sensor (by name) reporting power in kW | `custom`, `previous_day`, `past_average` |
| `HotWaterDemandRatioSensor` | `DemandRatioSensor` | Must be `HotWaterDemandSensor` or `HeatPowerSensor` | `custom`, `iea`, `previous_day`, `past_average` |

Key changes:
- `DemandRatioSensor` no longer extends `ComponentSensor` — it wraps a **source sensor by name** (`source_sensor_name`), following the same pattern as `SensorWithMemory`. This makes it applicable to any demand type (heat, electricity, etc.).
- The `iea` mode was moved out of the generic class into `HotWaterDemandRatioSensor`, since IEA DHW profiles only exist for hot-water demand.
- `HotWaterDemandRatioSensor._validate_source_sensor()` enforces at resolution time that the source sensor is a `HotWaterDemandSensor` or `HeatPowerSensor`, raising `TypeError` otherwise.
- `HeatPowerSensor` was also exported from `__init__.py` (it existed in the module but was not in the public API).
- All tests rewritten: 21 unit tests + 10 performance tests, all passing.

## 2. Why it was done

The original implementation hard-coded the sensor to read directly from a hot-water demand component's fluid port, computing power from mass flow and temperatures. This was:
- Not reusable for other demand types (e.g., electrical demand measured by a `PowerSensor`).
- Mixing generic demand-ratio logic with DHW-specific concerns (IEA profiles).

The refactor separates concerns: the generic sensor integrates any power signal over calendar days and computes a ratio; the DHW-specific subclass adds IEA reference profiles and validates the sensor type.

## 3. How it was done

### Design decisions

- **Composition over direct port access**: `DemandRatioSensor` wraps a source sensor via `source_sensor_name` (resolved through `environment.resolve_sensor()`), exactly like `SensorWithMemory`. This avoids duplicating the power computation and works with any sensor that reports kW.
- **`_validate_source_sensor` hook**: The generic class defines a no-op hook; the subclass overrides it to check `isinstance(sensor, (HotWaterDemandSensor, HeatPowerSensor))`. Validation happens in `_resolve_refs` so errors surface at simulation initialization, not mid-run.
- **IEA mode via eager resolution**: `HotWaterDemandRatioSensor.__init__` resolves the IEA profile to a kWh value at construction time (so invalid profiles fail immediately), then delegates to the parent with `reference_mode='custom'` and overrides `self.reference_mode = 'iea'`. The `_get_reference_kWh()` override in the subclass handles `'iea'` alongside `'custom'`.
- **Units unchanged**: source sensor returns kW, `state.time_step` is in seconds, so `power_kW * dt_s / 3600` = kWh. Reference values are in kWh. Calendar-day boundaries use the same logic as before.

### Files touched

- `src/energy_system_control/sensors/sensors.py` — replaced old `DemandRatioSensor`, added `HotWaterDemandRatioSensor`
- `src/energy_system_control/__init__.py` — exports `DemandRatioSensor`, `HotWaterDemandRatioSensor`, `HeatPowerSensor`
- `tests/unit/controllers/test_demand_ratio_sensor.py` — rewritten (21 tests)
- `tests/performance_tests/test_demand_ratio_performance.py` — updated to new API (10 tests)

### Test results

- 21 unit tests pass (validation, generic with HeatPowerSensor, DHW simulation, IEA modes, type rejection)
- 10 performance tests pass (reference constancy, Lampedusa accuracy comparison, in-simulation ratio checks)
- 33 sensor tests pass (no regressions)
- 65 combined fast tests pass (sensors + demand ratio + rule-based + performance)

### Limitations

- The generic `DemandRatioSensor` assumes the source sensor reports **power in kW**. If a source sensor reports a different quantity, the reference value must be in the corresponding integrated units.
- `HotWaterDemandRatioSensor` accepts `HotWaterDemandSensor` and `HeatPowerSensor` as valid sources. Note that `HeatPowerSensor` measures total enthalpy flow (not net delta-T), so ratios will differ numerically from the `HotWaterDemandSensor` case.
- IEA CSV contains only profiles S, M, L. Requesting XS or XL raises `ValueError`.

## 4. References

- `SensorWithMemory` pattern for wrapping a source sensor by name (`sensors.py`)
- `environment.resolve_sensor()` in `core/base_environment.py:95`
- IEA SHC Task 26 DHW profiles: `src/energy_system_control/data/DHW_profiles_IEA.csv`
- `HotWaterDemand.from_iea()` for the `importlib.resources.files()` pattern
