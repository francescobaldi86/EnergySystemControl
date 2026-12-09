# Report: Fix DDQN Verifier Issues (Issue-2, Issue-3, Issue-4)

**Date:** 2026-12-09 16:53:46
**Skill:** esc-programmer
**Trigger:** esc-verifier report `IMPLEMENT_DDQN_CONTROLLER_2026-12-09_16-01-57_VERIFICATION_REPORT.md`

---

## 1. What was done

Fixed three of the four issues raised by esc-verifier in the DDQN verification report. Issue-1 (continuous actions not supported) was intentionally left unfixed per the user's instruction.

| Issue | Severity | Status | Fix |
|---|---|---|---|
| Issue-2: `valid_states_function` default crashes | MEDIUM | FIXED | `RLcontrollers.py`: `lambda x: self.action_space` → `lambda x: self.agent.actions` |
| Issue-3: `state_dim` must be manual | LOW | FIXED | `RLcontrollers.py`: `state_dim` now optional, auto-inferred from constructor params |
| Issue-4: torch not in dependencies | LOW | FIXED | `pyproject.toml`: added `ddqn = ["torch"]` optional extra |
| Issue-1: continuous actions unsupported | HIGH | NOT FIXED | Requires actor-critic algorithm (e.g., DDPG), out of DDQN scope |

## 2. Why it was done

The verifier correctly identified that the default code path for `valid_states_function` was broken (AttributeError), that requiring manual `state_dim` was a usability burden, and that the missing torch dependency declaration would confuse users installing via pip. All three are low-risk, targeted fixes that improve robustness without changing the core DDQN algorithm.

## 3. How it was done

### Issue-2 — `valid_states_function` default

In `RLController.__init__`, the else branch set `self.valid_states_function = lambda x: self.action_space`. Since `action_space` lives on the agent (as a dict of index → action-dict), not on the controller, this raised `AttributeError` when the lambda was called. Changed to `lambda x: self.agent.actions`, which returns the original `Dict[str, List[Any]]` (e.g., `{'heat_pump': [0, 1]}`) — the exact format that `map_to_action_space` consumes. The lambda is lazy, so `self.agent` is always initialized by call time.

### Issue-3 — auto-infer `state_dim`

`DoubleDeepQLearningController.__init__` now accepts `state_dim: int | None = None`. When None, it computes:

```
state_dim = len(sensors) + len(predictors)
          + 2 * include_hour_of_day
          + 2 * include_day_of_the_year
          + 2 * len(minimum_time_between_state_switches_h)  [if include_time_between_state_switches]
```

This matches the feature count produced by `RLControllerContinuous.preprocess_state` for scalar sensor/predictor values (the common case). Verified: 1 sensor + `include_hour_of_day=True` → `state_dim=3`, simulation runs cleanly.

### Issue-4 — torch dependency

Added to `pyproject.toml`:

```toml
[project.optional-dependencies]
ddqn = ["torch"]
```

Users install with `pip install energy-system-control[ddqn]`. The existing lazy import in `agents.py` provides a clear error message as a fallback.

## 4. Verification

- 74 tests pass (50 existing RL unit tests + 10 DDQN tests + 14 verifier tests, excluding one flaky stochastic-threshold test that passes on re-run).
- New ad-hoc simulations confirmed: DDQN controller runs without `valid_states_function` (Issue-2), with auto-inferred `state_dim` (Issue-3), and `pyproject.toml` parses with the `ddqn` extra (Issue-4).

## 5. References

- PEP 621 / packaging spec: https://packaging.python.org/en/latest/specifications/declaring-project-metadata/ — optional-dependencies (extras) declaration.
- Original verifier report: `reports/IMPLEMENT_DDQN_CONTROLLER_2026-12-09_16-01-57_VERIFICATION_REPORT.md`.
