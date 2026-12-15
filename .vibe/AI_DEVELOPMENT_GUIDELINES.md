EnergySystemControl --- AI Development Guidelines
Purpose: Shared technical reference for AI agents and skills working on the energy_system_control Python package.

Status: Living document. Update it when the package architecture, public interfaces, conventions, or modelling assumptions change.

1. Project identity and scope
EnergySystemControl is a Python package for modelling and simulating energy systems. It uses an object-oriented design and supports the development and evaluation of energy-system components and control strategies.

The package covers, among other areas:

Thermal, electrical, and fluid systems.
Physical components, storage units, grids, and buses.
Sensors, predictors, and controllers.
Dynamic simulation and time-stepped state evolution.
Control strategies, including rule-based control, model-predictive control (MPC), and reinforcement learning (RL).
Simulation and, where applicable, interfaces to real-time or hardware-connected systems.
The package is a scientific and engineering codebase. Correct Python execution is necessary but does not, by itself, establish that a model is physically or numerically correct.

1.1 Main development objectives
When changing the package, prioritize:

Correctness of physical models and simulation behaviour.
Compatibility with the existing architecture and public API.
Numerical robustness and predictable timestep behaviour.
Maintainability, readability, and usability.
Computational efficiency, measured on representative workloads.
Adequate automated testing and documentation.
Do not optimize one objective at the expense of another without explaining the trade-off.

2. Repository layout and codebase discovery
The package uses a src layout. The expected source and test roots are:

energy_system_control/
├── pyproject.toml
├── src/
│   └── energy_system_control/
│       ├── __init__.py
│       ├── components/
│       ├── controllers/
│       ├── constants/
│       └── ...
├── tests/
├── docs/
├── reports/
└── .vibe/
    ├── AI_DEVELOPMENT_GUIDELINES.md   (this document)
    ├── agents/
    └── skills/

This is an indicative overview, not an exhaustive or authoritative inventory of every module. The checked-out repository is the source of truth.

2.1 Before making a change
Do not infer class names, method signatures, constructor arguments, attributes, or module locations from this document or from task descriptions.

Inspect the actual code. For a non-trivial change:

Inspect the repository status and identify pre-existing user changes.
Inspect the relevant source files in full.
Trace parent classes, inherited interfaces, collaborators, and callers.
Inspect comparable implementations elsewhere in the package.
Inspect relevant tests, fixtures, examples, and documentation.
Inspect energy_system_control/__init__.py when public exports may be affected.
Inspect pyproject.toml when dependencies, packaging, or test configuration may be affected.
Use repository search and file-navigation tools rather than relying only on files already open in the editor.

2.2 Architecture must be discovered, not invented
The directory names above provide orientation only. Do not create a new architectural layer, base class, abstraction, or naming convention merely because it seems conventional.

Prefer consistency with established package patterns. If the existing architecture appears inadequate for the requested change, explain the problem and propose the smallest reasonable architectural improvement before implementing a broad refactor.

3. General Python and object-oriented design
Follow the existing Python version and project configuration in pyproject.toml.
Follow established naming, formatting, typing, documentation, and error-handling conventions.
Prefer clear, cohesive classes and functions with well-defined responsibilities.
Reuse existing interfaces and abstractions where they genuinely fit.
Avoid duplicated logic, unnecessary inheritance, speculative abstractions, and excessive indirection.
Keep public interfaces small and consistent.
Use type hints in accordance with the conventions already present in the package.
Document public classes, methods, parameters, units, return values, and relevant assumptions.
Raise informative exceptions for invalid inputs or unsupported operations. Do not silently hide errors.
Avoid breaking changes to public APIs unless the user explicitly requests them or they are necessary to fulfil the task. Explain any unavoidable incompatibility.
Do not add a dependency when the standard library or an existing project dependency is sufficient.
Do not perform unrelated cleanup or broad refactoring as part of a focused feature or bug fix.

4. Physical and scientific modelling
Physical correctness is a first-class requirement.

4.1 Units and dimensional consistency
For every physical quantity introduced or modified:

Identify its unit.
Follow the units and conventions used by the surrounding code.
Distinguish power from energy, temperature from temperature difference, and flow rate from accumulated quantity.
Check dimensional consistency in equations and conversions.
Make conversions explicit where ambiguity is possible.
Document units in names, docstrings, or parameter descriptions when they are not obvious from established conventions.
Do not assume that a numerical value is expressed in SI units without checking the relevant implementation and documentation.

As a general rule for the package:

Internal variables and states always use SI units, with the exception of power and energy that are expressed in kW and kJ instead of W and J
Input parameters are adapted to the most convenient units for the user.
4.2 Conservation laws and physical limits
Where applicable, check:

Energy and mass conservation.
Electrical power balance and sign conventions.
Charge and discharge limits.
Storage capacity and state-of-charge bounds.
Temperature, pressure, flow, and power operating limits.
Efficiency definitions and losses.
Boundary conditions and behaviour at zero or limiting inputs.
A test should not merely confirm that an output is positive or within a broad range if a stronger analytical or physical expectation can be established.

For components, be aware that the convention is that a flow is positive when it enters the component, and negative when it leaves the component.

4.3 Modelling assumptions and external references
Do not invent empirical correlations, parameter values, component characteristics, or physical assumptions.

When introducing a non-trivial modelling assumption:

Explain why it is needed.
State its validity range and limitations, where known.
Identify the source or derivation when one is available.
Distinguish documented facts from engineering assumptions or approximations.
Do not fabricate citations. If a reliable source has not been consulted, say so.

4.4 Numerical behaviour
Consider:

Numerical stability and integration method.
Sensitivity to timestep size.
Floating-point precision and accumulation error.
Initial conditions and state transitions.
Behaviour at discontinuities and switching events.
Whether the model is intended to be continuous-time, discrete-time, or an approximation of one by the other.
Do not assume that results at different timesteps must be identical. Define the expected degree of agreement based on the model equations, integration method, and input aggregation.

5. Simulation time, state, and execution
Simulation time and real-world time are not interchangeable.

Before changing time handling, inspect the existing simulation and real-time abstractions and preserve their intended distinction.

In particular:

Determine whether a value represents absolute time, elapsed time, a timestep duration, or a timestep index.
Check whether time is represented as a float, integer index, datetime, or another type.
Respect the package's existing time-step conventions.
Avoid mixing wall-clock time with simulation time.
Use monotonic clocks for measuring elapsed real execution time where appropriate; do not use wall-clock timestamps for duration measurement.
Check state-update ordering and whether a component reads current-step or next-step values.
Consider whether a controller's requested action and a component's executed action can differ.
Check that repeated calls, variable timesteps, and boundary conditions do not cause unintended state updates.
Do not change the simulation scheduling or update sequence without tracing the consequences for connected components and controllers.

6. Performance and numerical computing
Performance matters, particularly in repeated simulation loops, but optimization must be evidence-based.

6.1 General principles
Identify hot paths before optimizing.
Prefer algorithmic improvements over micro-optimizations.
Avoid unnecessary object creation, repeated conversions, and redundant calculations in frequently executed code.
Use NumPy efficiently where it fits the problem and the existing architecture.
Avoid converting efficient array operations into Python loops without a measured reason.
Avoid vectorizing code when doing so makes stateful or event-driven logic less clear without a meaningful performance gain.
Consider memory allocation and data-copying costs, not only execution time.
Preserve numerical behaviour and documented interfaces unless a change is explicitly intended.
6.2 Simulation data
Where the existing implementation uses NumPy arrays, registries, ports, sensors, or preallocated simulation-data structures, understand those mechanisms before changing them.

Avoid introducing pandas operations or other high-overhead abstractions into timestep-level hot paths without profiling evidence and a clear justification.

Respect existing data types and precision choices. Do not change array dtypes casually: quantify the effects on accuracy, memory, and speed.

6.3 Benchmarking
For performance-related changes:

Define a representative workload.
Measure the baseline.
Measure the modified implementation under equivalent conditions.
Repeat measurements where runtime variability is material.
Report the environment, workload, and relevant results.
Check that the optimization has not changed physical or functional behaviour.
Do not claim an optimization is faster based only on code inspection.

7. Controllers and control algorithms
Controllers must be understood in the context of the system they control.

When modifying a controller:

Inspect the controller interface and how actions are requested and applied.
Identify the state and measurements available to the controller.
Check units, sampling intervals, prediction horizons, and timing assumptions.
Distinguish controller decisions from component-level constraints and executed actions.
Consider actuator limitations, switching constraints, saturation, and safety limits.
Check behaviour when measurements or predictions are missing, delayed, or invalid.
Preserve the distinction between deterministic and stochastic behaviour.
For MPC, RL, and other optimization-based approaches, document relevant assumptions, objective terms, constraints, state/action definitions, and solver or algorithm limitations.

For stochastic algorithms, tests should generally use controlled random seeds and evaluate distributions or robust qualitative behaviour rather than demanding identical results from every run.

Do not add arbitrary reward shaping, preferred operating bands, or hidden control heuristics unless they are part of the user's requirements or are explicitly proposed and accepted.

8. Testing strategy
Use the project's existing test framework and conventions. Where the project uses pytest, follow its established fixtures, markers, and configuration.

Testing should be layered according to the change.

8.1 Unit tests
Test individual classes and methods, including:

Normal operating conditions.
Boundary conditions.
Invalid inputs and error handling.
Default parameter paths.
State transitions.
Relevant physical constraints.
Prefer testing through public interfaces. Direct tests of internal methods are appropriate when they contain important independent logic and testing only through the public API would be unnecessarily cumbersome.

8.2 Analytical and physical reference tests
Whenever possible, use independently derived reference results.

Examples include:

Thermal storage energy balances.
Battery state-of-charge evolution.
Electrical power balances.
Idealized heat transfer.
Zero-input and zero-loss cases.
Known limiting behaviour.
Do not simply reproduce the implementation's calculation in the test. That can reproduce the same error twice.

Document the assumptions, units, expected values, and tolerances.

8.3 Timestep and numerical tests
When relevant, test more than one timestep size.

Check whether the model behaves consistently with its mathematical formulation and numerical method. Investigate unexpected timestep sensitivity, numerical drift, and accumulated errors.

Do not require exact timestep invariance unless the model and input assumptions justify it.

8.4 Integration and regression tests
Check interactions with relevant components, controllers, and the simulation environment.

When fixing a bug, add a regression test that reproduces the original failure and verifies the corrected behaviour.

Run the relevant existing tests to detect regressions. For significant changes, run the full test suite.

8.5 Test quality
Use pytest.approx or an appropriate numerical comparison for floating-point values.
Choose tolerances based on numerical and physical considerations, not convenience.
Keep tests focused and understandable.
Avoid tests that merely duplicate implementation details.
Do not weaken or delete a valid test just to make a change pass.
Do not create large numbers of low-value tests to satisfy a numerical target for test count or coverage.
9. Dependencies, packaging, and public API
When adding or changing dependencies:

Inspect pyproject.toml.
Determine whether the dependency belongs in core dependencies or an optional extra.
Avoid unnecessary dependency growth.
Consider compatibility with the project's supported Python versions and platforms.
When adding public functionality:

Determine whether it should be exported from energy_system_control/__init__.py.
Follow existing import and export conventions.
Check whether examples or documentation need updating.
Consider backward compatibility and downstream users.
Do not assume that every internal class should become part of the public API.

10. Git and change safety
The repository may contain work in progress from the user or other contributors.

Before editing:

Inspect git status.
Identify changes that existed before the task.
Do not overwrite, discard, or reformat unrelated user modifications.
Keep changes focused and reviewable.
Unless explicitly requested:

Do not commit or push.
Do not change branches.
Do not rebase, reset, or rewrite Git history.
Do not run destructive cleanup commands.
Do not overwrite files outside the scope of the task.
Before reporting completion, inspect the resulting diff and ensure that only intended changes were made.

11. AI development workflow
The orchestrating agent and specialist skills must use this document as shared guidance.

11.1 Plan before implementation
For code changes, first:

Restate the requested outcome and identify ambiguities.
Inspect the relevant code and dependencies.
Identify the files likely to change.
Describe the proposed approach and important design decisions.
Identify testing and verification requirements.
For small, unambiguous changes, the plan can be brief. For architectural changes, explain the alternatives and trade-offs.

Ask the user for clarification when a material requirement cannot safely be inferred. Do not silently invent requirements.

11.2 Separate responsibilities
Programmer: modifies production code and implementation documentation.
Test creator: creates or updates tests; does not modify production code.
Verifier: independently reviews and tests the implementation; does not fix production code.
The permissions of the currently active phase take precedence. Permission to edit source code during implementation does not carry over to testing or verification.

11.3 Iterative correction
For a full development task:

Implement the change.
Create or update tests.
Verify the implementation and tests.
If verification finds actionable defects, return them to the programmer.
Re-run relevant tests and verification after corrections.
Use a maximum of three correction cycles unless the user authorizes further work. If the problem remains unresolved, stop and report the blocker.

Do not weaken tests or change requirements merely to obtain a passing result.

11.4 Match the workflow to the request
Do not run the full pipeline mechanically for every interaction.

New features, bug fixes, and refactoring: implementation, testing, verification.
Test creation only: test creation and verification, without production-code changes.
Code review or verification only: verification and reporting.
Explanations or architectural discussions: inspect and explain; do not modify files unless requested.
Performance optimization: include representative benchmarks and correctness checks.
11.5 Report honestly
Distinguish clearly between:

Changes actually made.
Commands and tests actually run.
Tests that passed, failed, or were not run.
Assumptions and limitations.
Issues that remain unresolved.
Never claim that code was executed, tests passed, performance improved, or references were consulted unless this actually happened.

12. Documentation and reporting
Documentation should explain how to use and understand the package, not merely repeat the implementation.

Update relevant documentation when a change affects:

Public APIs.
Component behaviour or configuration.
Units or modelling assumptions.
Controller interfaces or supported algorithms.
Installation or dependencies.
Examples and expected workflows.
For substantial development tasks, produce a concise Markdown report in reports/, following the naming convention established by the development workflow.

Reports should explain the change, rationale, implementation, tests, verification outcome, limitations, and relevant references. Keep reports proportional to the complexity of the task. Do not create a formal report for every trivial edit unless requested.

13. How to use this document
All EnergySystemControl development agents and skills must:

Read and follow this document before performing relevant work.
Treat the checked-out source code as authoritative for actual implementation details.
Use this document for shared conventions and engineering principles.
Report conflicts between these guidelines and the existing codebase rather than silently choosing one.
Propose updates to this document when a lasting project-wide convention changes.
This document is a guide, not a substitute for inspecting the code. It must not be used to infer APIs, class names, numerical parameters, or implementation details that have not been verified in the repository.

14. Maintaining these guidelines
Update this file when a decision becomes a stable project-wide convention.

Avoid documenting temporary implementation details or duplicating every module's documentation here. Module-specific behaviour belongs in source docstrings and relevant technical documentation.

When changing a convention, update the affected tests, documentation, agent instructions, and skills as necessary so that they remain consistent.