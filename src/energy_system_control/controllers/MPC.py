"""
Model-predictive control (MPC) controllers for EnergySystemControl.

This module provides a generic receding-horizon linear MPC base controller, a
ready-to-use MILP controller for hybrid domestic hot water (DHW) systems with
PV, battery and grid, and the container that holds the cvxpy problem.

Main classes:
    - MPCController: generic linear-MILP MPC base controller.
    - MPCController_HybridDHW: MILP controller for a hybrid DHW system (heat
      pump or resistance heater, hot-water storage, PV panels, inverter,
      battery, electricity grid).
    - MPCProblem: dataclass bundling the cvxpy variables, parameters,
      constraints and the cp.Problem of an MPC problem.
"""

from __future__ import annotations
from dataclasses import dataclass
from abc import abstractmethod
from typing import Dict, Any, Sequence, Optional, Tuple, Literal, List
import numpy as np
import pandas as pd
import cvxpy as cp
import math
from energy_system_control.controllers.base import Controller
from energy_system_control.controllers.predictors import Predictor
from energy_system_control.core.base_classes import InitContext
from energy_system_control import HotWaterDemand, HotWaterStorage, ElectricityDemand, PVpanel, Battery, Inverter, ColdWaterGrid, HeatPump, ResistanceHeater, ColdWaterGrid, ElectricityGrid, Inverter, ResistanceHeater
from energy_system_control.sim.state import SimulationState
from energy_system_control.helpers import find_object_of_type
from energy_system_control.constants import WATER
from energy_system_control.helpers import calculate_solar_angles, calculate_effective_irradiance


# Names of the cvxpy solvers accepted for the MILP solve: "OSQP" or "HIGHS"
SolverName = Literal["OSQP", "HIGHS"]

class MPCController(Controller):
    """
    Generic linear MPC base controller (receding horizon).

    At each simulation step the controller updates the cvxpy problem parameters
    from the current state and the predictions, solves the (MI)LP over the
    prediction horizon with the chosen solver, applies the first action to the
    controlled components, and shifts the horizon forward. In this implementation
    the concrete hook to override is `_compute_action(state)` (abstract in
    Controller), together with `update_problem_parameters(state)` to refresh the
    cvxpy parameter values.

    Units: internal states use SI units, with power in [kW] (see
    docs/AI_DEVELOPMENT_GUIDELINES.md §4.1); temperatures are in [K]. The
    exact units of the decision variables are defined by the subclass problem
    (see MPCController_HybridDHW for the DHW formulation). Sign convention: a
    flow is positive when it enters the component/system, negative when it
    leaves it.

    Subclasses must implement:
      - get_model(...)
      - get_current_state(...)
      - get_disturbance_forecast(...)  (or return None)
      - build_stage_constraints(...)
      - build_objective(...)
      - action_from_u0(...)

    Speed options (see OVERALL_PACKAGE_CODE_REVIEW_REPORT.md §1.4):
      - warm_start: after each solve, the solution is stored and shifted by one (or k) step to
        warm-start the next solve, instead of starting from scratch every step.
      - solve_every_k_steps: solve only every k simulation steps and hold the planned actions
        in between (the full-horizon action trajectory of the last solve is kept in
        `_action_plan` and served step by step).
      - lp_solver + fix_binaries: build an LP twin of the problem where the binary variables
        are parameters pinned to the shifted previous solution; when a previous solution
        exists, the LP twin is solved with `lp_solver` (e.g. OSQP, much faster than a MILP)
        instead of the MILP.
    """


    def __init__(
        self,
        name: str,
        controlled_components: List[str],
        sensors: Dict[str, str],
        predictors: Dict[str, str],
        horizon: float,
        solver: SolverName = "HIGHS",
        minimum_time_off_h: dict = {},
        minimum_time_on_h: dict = {},
        warm_start: bool = True,
        solve_every_k_steps: int = 1,
        lp_solver: str | None = None,
        fix_binaries: bool = False,
    ):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        controlled_components : List[str]
            Names of the controlled components; the action returned by
            `get_action` is a dict keyed by these names.
        sensors : Dict[str, str]
            Maps an observation variable name to the name of the sensor that
            provides it, e.g. {"temperature_storage": "tank_sensor"}.
        predictors : Dict[str, str]
            Maps a prediction variable name to the name of the predictor that
            provides it, e.g. {"pv_power": "pv_predictor"}.
        horizon : float
            Prediction/optimization horizon [h]. The number of optimization
            steps is int(horizon // optimization_time_step_h), where the time
            step is defined by the subclass problem. Must be > 0 (a ValueError
            is raised otherwise).
        solver : SolverName, optional
            cvxpy solver used to solve the MILP: "OSQP" or "HIGHS".
            Defaults to "HIGHS".
        minimum_time_off_h : dict, optional
            Maps component name to the minimum time that component must remain
            OFF before it can be switched ON again [h]; converted internally to
            seconds (multiplied by 3600) by the base Controller. Defaults to
            {} (no constraint).
        minimum_time_on_h : dict, optional
            Maps component name to the minimum time that component must remain
            ON before it can be switched OFF again [h]; converted internally to
            seconds (multiplied by 3600). Defaults to {} (no constraint).
        warm_start : bool, optional
            If True, after each solve the solution is stored and shifted by one
            (or k) step to warm-start the next solve. Defaults to True.
        solve_every_k_steps : int, optional
            Solve the problem only every k simulation steps and hold the
            planned actions in between; must be >= 1. Defaults to 1 (solve at
            every step).
        lp_solver : str | None, optional
            Name of an LP solver (e.g. "OSQP") used for the LP twin of the
            problem when `fix_binaries` is True; None disables the LP twin.
            Defaults to None.
        fix_binaries : bool, optional
            If True and an `lp_solver` is set and a previous solution exists,
            the binary variables are pinned to the shifted previous solution
            and the LP twin is solved instead of the MILP. Defaults to False.
        """
        super().__init__(
            name = name, 
            controlled_components = controlled_components, 
            sensors = sensors, 
            predictors = predictors,
            minimum_time_off_h = minimum_time_off_h,
            minimum_time_on_h = minimum_time_on_h)
        if horizon <= 0:
            raise ValueError("horizon_steps must be > 0")
        if solve_every_k_steps < 1:
            raise ValueError("solve_every_k_steps must be >= 1")
        self.horizon = horizon 
        self.solver = solver
        self.warm_start = warm_start
        self.solve_every_k_steps = int(solve_every_k_steps)
        self.lp_solver = lp_solver
        self.fix_binaries = fix_binaries
        # State for the speed options: shifted previous solution (warm start), held action
        # plan (solve every k steps), and solve counters for introspection
        self._previous_solution: Dict[str, np.ndarray] | None = None
        self._action_plan: Dict[str, np.ndarray] | None = None
        self._plan_time_id: int | None = None
        self.solve_count: int = 0
        self.lp_solve_count: int = 0
        self.last_solve_mode: str | None = None

    def initialize(self, ctx: InitContext):
        """Initialize the controller (controlled components, sensors, predictors).
        Subclasses extend this to build the optimization problem."""
        super().initialize(ctx)

    def update_problem_parameters(self, state: SimulationState):
        """Hook: refresh the cp.Parameter values from the current state/predictions.
        Subclasses override this; the base implementation does nothing.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time and time_step in [s], time_id as
            integer step index).
        """
        return None

    def get_action(self, state, **kwargs):
        """
        Return the action for the current simulation step.

        When `solve_every_k_steps` > 1, the planned actions of the last solve
        are held and served step by step from `_action_plan` (after
        `check_dynamic_limitations`); otherwise the problem is re-solved via
        `_compute_action` and the full-horizon action plan of the new solve is
        stored in `_action_plan`.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time and time_step in [s], time_id as
            integer step index).

        Returns
        -------
        dict
            Action dictionary mapping each controlled component name to its
            action value (e.g. a 0/1 on/off status).
        """
        # When solving every k steps, hold the planned actions of the last solve in between
        if (self._action_plan is not None and self._plan_time_id is not None
                and 0 < state.time_id - self._plan_time_id < self.solve_every_k_steps):
            idx = state.time_id - self._plan_time_id
            action = {name: (values[idx] if idx < len(values) else values[-1])
                      for name, values in self._action_plan.items()}
            action = self.check_dynamic_limitations(state, action)
            self.previous_action = action
            return action
        action = super().get_action(state, **kwargs)
        print(f'Solving MPC problem at time {state.simulation_start_datetime + pd.Timedelta(seconds=state.time)}')
        self._plan_time_id = state.time_id
        self._action_plan = self._extract_action_plan()
        return action

    def _extract_action_plan(self) -> Dict[str, np.ndarray] | None:
        """Hook: full-horizon action trajectory from the last solve, as {component_name: values}.
        Default: no plan (i.e. solve at every step)."""
        return None

    @staticmethod
    def _shift_value(prev, shift: int):
        """Shift a solution vector by `shift` steps: drop the first entries, repeat the last."""
        prev = np.asarray(prev, dtype=float)
        if prev.ndim == 0:
            return float(prev)
        if len(prev) > 1 and shift > 0:
            shift = min(shift, len(prev) - 1)
            return np.concatenate([prev[shift:], np.repeat(prev[-1:], shift, axis=0)])
        return prev.copy()

    @staticmethod
    def _as_var_value(var, shifted):
        """Coerce a shifted previous-solution value to the dtype cvxpy expects when
        assigning a variable value (boolean variables need boolean values)."""
        # cvxpy requires boolean variables to be assigned boolean values
        if getattr(var, 'attributes', {}).get('boolean'):
            return np.round(np.asarray(shifted, dtype=float)).astype(bool)
        return shifted

    def _apply_warm_start(self, shift: int = 1):
        """Seed every variable with the shifted previous solution (used as initial point)."""
        if self._previous_solution is None:
            return
        for name, var in self.problem.variables.items():
            prev = self._previous_solution.get(name)
            if prev is None:
                continue
            var.value = self._as_var_value(var, self._shift_value(prev, shift))

    def _store_solution(self, problem=None):
        """Store a copy of the current values of all variables of `problem`
        (default: the MILP) into `_previous_solution`, for the next warm start."""
        problem = problem if problem is not None else self.problem
        self._previous_solution = {name: np.array(var.value, copy=True)
                                   for name, var in problem.variables.items()
                                   if var.value is not None}

    def _solve_problem(self, state, solver=None):
        """Update parameters, warm-start from the shifted previous solution, solve the MILP,
        and store the solution for the next warm start."""
        self.update_problem_parameters(state)
        shift = max(1, state.time_id - self._plan_time_id) if self._plan_time_id is not None else 1
        if self.warm_start:
            self._apply_warm_start(shift)
        self.problem.problem.solve(solver if solver is not None else self.solver, warm_start=self.warm_start)
        if self.problem.problem.status not in {'optimal', 'optimal_inaccurate'}:
            raise ValueError(f'The optimisation solver could not find an optimal solution at time step {state.time_id} at simulation time {state.time}')
        self.solve_count += 1
        self.last_solve_mode = 'milp'
        if self.warm_start:
            self._store_solution()


class MPCController_HybridDHW(MPCController):
    """
    This class extends the MPCController class to provide an helpful framework for an MPC Controller of a system
    that implements a Hybrid DHW system. Components are:
    - Heat source (compulsory, Boiler or heat pump)
    - Heat demand (compulsory)
    - PV panels (compulsory)
    - Inverter (compulsory)
    - Grid (compulsory)
    - Battery (optional)
    - Thermal solar panels (optional)

    The controller solves, at each optimization step, a MILP over
    TIME_HORIZON = int(horizon // time_step_h) steps. Decision variables (all
    vectors of length TIME_HORIZON):
      - temperature_hot_water_storage [K]
      - energy_battery [kWh] (battery energy; the capacity is taken as
        max_capacity [kJ] / 3600, and power [kW] integrated over a step [h])
      - power_from_grid, power_to_grid, power_to_battery, power_from_battery,
        power_heat_pump, power_resistance [kW]
      - status_heat_pump, status_resistance [-] (boolean, 0/1 on/off)
      - slack_temperature [K] (comfort violation, penalized in the objective)

    Sign convention: power variables are positive when the power flows into
    the system bus; `power_from_grid` > 0 means buying electricity from the
    grid, `power_to_grid` > 0 means selling to it.

    Objective (minimized, evaluated per optimization step, i.e. not scaled by
    time_step_h): ENERGY_COST [EUR/kWh] * sum(power_from_grid)
    - ENERGY_VALUE [EUR/kWh] * sum(power_to_grid)
    + COST_OF_TEMPERATURE_VIOLATION * sum(slack_temperature).

    Main constraints: electrical power balance at the bus, thermal-storage
    temperature dynamics (with convective losses) and battery energy dynamics,
    storage-temperature limits (hard upper bound temperature_max, comfort
    lower bound temperature_comfort relaxed by slack_temperature), battery SOC
    bounds and charge/discharge power limits, and a terminal SOC constraint.
    """

    def __init__(self,
                    name: str,
                    horizon: float,
                    time_step_h: float,
                    heat_pump_name: str,
                    storage_temperature_sensor: str | None = None,
                    battery_SOC_sensor: str | None = None,
                    PV_power_predictor_name: str | None = None,
                    heat_demand_predictor_name: str | None = None,
                    electricity_demand_predictor_name: str | None = None,
                    temperature_comfort: float = 40,
                    temperature_max: float = 80,
                    bounds_SOC: Tuple[float, float] = (0.3, 0.9),
                    cost_of_temperature_violation: float = 1000.0,
                    minimum_time_off_h: float | None = None,
                    minimum_time_on_h: float | None = None,
                    pv_power_prediction_type: str = 'PV power',
                    warm_start: bool = True,
                    solve_every_k_steps: int = 1,
                    lp_solver: str | None = None,
                    fix_binaries: bool = False
                    ):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        horizon : float
            Prediction/optimization horizon [h]; the number of optimization
            steps is int(horizon // time_step_h). Must be > 0.
        time_step_h : float
            Time step of the optimization problem [h]; the simulation state
            and the predictions are sampled every time_step_h hours inside
            the problem.
        heat_pump_name : str
            Name of the controlled heat pump component; the action sent to it
            is its on/off status (0/1 [-]).
        storage_temperature_sensor : str | None, optional
            Name of the sensor measuring the hot-water storage temperature [K].
            If None, the initial storage-temperature parameter defaults to
            323.15 K (50 °C). Defaults to None.
        battery_SOC_sensor : str | None, optional
            Name of the sensor measuring the battery state of charge [-].
            If None, the initial SOC parameter defaults to 0.5. Defaults to
            None.
        PV_power_predictor_name : str | None, optional
            Name of the predictor for the PV power; compulsory if a PV panel is
            present. Defaults to None.
        heat_demand_predictor_name : str | None, optional
            Name of the predictor for the DHW heat demand [kW]; compulsory if a
            heat demand is present. Defaults to None.
        electricity_demand_predictor_name : str | None, optional
            Name of the predictor for the electricity demand [kW]; compulsory if
            an electricity demand is present. Defaults to None.
        temperature_comfort : float, optional
            Lower comfort bound of the storage temperature [°C], converted
            internally to kelvin (+ 273.15); the storage temperature may go
            below it only by paying the slack variable. Defaults to 40.
        temperature_max : float, optional
            Hard upper bound of the storage temperature [°C], converted
            internally to kelvin (+ 273.15). Defaults to 80.
        bounds_SOC : Tuple[float, float], optional
            (min, max) bounds of the battery state of charge [-], used for
            the battery energy limits. Defaults to (0.3, 0.9).
        cost_of_temperature_violation : float, optional
            Cost coefficient of the temperature-comfort slack in the
            objective; the slack is in [K], so the coefficient acts as [EUR/K]
            per optimization step. Defaults to 1000.0.
        minimum_time_off_h : float | None, optional
            Minimum time the heat pump must remain OFF before it can be
            switched ON again [h]; converted internally to seconds (multiplied
            by 3600) by the base Controller. Defaults to None (no constraint).
        minimum_time_on_h : float | None, optional
            Minimum time the heat pump must remain ON before it can be
            switched OFF again [h]; converted internally to seconds (multiplied
            by 3600). Defaults to None (no constraint).
        pv_power_prediction_type : str, optional
            Interpretation of the PV predictor output: 'PV power' (the
            predictor returns the PV power [kW] directly) or 'Solar radiation'
            (the predictor returns two columns, direct normal and diffuse
            horizontal irradiance [W/m^2], converted to PV power [kW] via the
            plane-of-array irradiation and the panel installed power [kW]).
            Defaults to 'PV power'.
        warm_start : bool, optional
            If True, warm-start each solve from the shifted previous solution.
            Defaults to True.
        solve_every_k_steps : int, optional
            Solve the problem only every k simulation steps and hold the planned
            actions in between; must be >= 1. Defaults to 1.
        lp_solver : str | None, optional
            Name of an LP solver (e.g. "OSQP") used for the LP twin of the
            problem when `fix_binaries` is True; None disables the LP twin.
            Defaults to None.
        fix_binaries : bool, optional
            If True and an `lp_solver` is set and a previous solution exists,
            the binary statuses are pinned to the shifted previous solution and
            the LP twin is solved instead of the MILP. Defaults to False.
        """
        self.PV_power_predictor_name = PV_power_predictor_name
        self.PV_power_prediction_type = pv_power_prediction_type
        self.heat_demand_predictor_name = heat_demand_predictor_name
        self.electricity_demand_predictor_name = electricity_demand_predictor_name
        sensors = {"temperature_storage": storage_temperature_sensor, "soc_battery": battery_SOC_sensor}
        sensors = {k: v for k, v in sensors.items() if v is not None}
        predictors = {"pv_power": PV_power_predictor_name, "heat_demand": heat_demand_predictor_name, "electricity_demand": electricity_demand_predictor_name}
        predictors = {k: v for k, v in predictors.items() if v is not None}
        self.bounds_SOC = bounds_SOC
        self.bounds_temperature = (temperature_comfort + 273.15, temperature_max + 273.15)
        self.cost_of_temperature_violation = cost_of_temperature_violation
        self.optimization_time_step_h = time_step_h
        if minimum_time_off_h is not None:
            minimum_time_off_h = {heat_pump_name: minimum_time_off_h}
        else:
            minimum_time_off_h = {}
        if minimum_time_on_h is not None:
            minimum_time_on_h = {heat_pump_name: minimum_time_on_h}
        else:
            minimum_time_on_h = {}
        super().__init__(
            name = name,
            controlled_components = [heat_pump_name],
            sensors = sensors,
            predictors = predictors,
            horizon = horizon,
            solver = cp.HIGHS,
            minimum_time_off_h=minimum_time_off_h,
            minimum_time_on_h=minimum_time_on_h,
            warm_start = warm_start,
            solve_every_k_steps = solve_every_k_steps,
            lp_solver = lp_solver,
            fix_binaries = fix_binaries)
        
    def load_controlled_components(self, components):
        """
        Resolve the system components from the environment and check the
        consistency between predictors and components.

        Raises
        ------
        BaseException
            If a PV panel, heat demand or electricity demand is present but the
            corresponding predictor name was not provided.
        """
        self.heat_pump = find_object_of_type(HeatPump, components)
        self.pv_panel = find_object_of_type(PVpanel, components)
        self.battery = find_object_of_type(Battery, components)
        self.inverter = find_object_of_type(Inverter, components)
        self.electricity_grid = find_object_of_type(ElectricityGrid, components)
        self.water_grid = find_object_of_type(ColdWaterGrid, components)
        self.hot_water_storage = find_object_of_type(HotWaterStorage, components)
        self.resistance_heater = find_object_of_type(ResistanceHeater, components)
        self.dhw_demand = find_object_of_type(HotWaterDemand, components)
        self.electricity_demand = find_object_of_type(ElectricityDemand, components)
        self.controlled_components = {}
        if self.heat_pump is not None:
            self.controlled_components[self.heat_pump.name] = self.heat_pump
        if self.resistance_heater is not None:
            self.controlled_components[self.resistance_heater.name] = self.resistance_heater
        # Check consistency between predictors and components
        if self.pv_panel and self.PV_power_predictor_name is None:
            raise(BaseException, 'PV panel is present but no PV predictor is provided')
        if self.dhw_demand and self.heat_demand_predictor_name is None:
            raise(BaseException, 'Heat demand is present but no heat demand predictor is provided')
        if self.electricity_demand and self.electricity_demand_predictor_name is None:
            raise(BaseException, 'Electricity demand is present but no electricity demand predictor is provided')
        
    def initialize(self, ctx: InitContext):
        """
        Build the MILP (and the LP twin if `lp_solver` is set) from the
        components' ratings, connect the predictors, read the first
        observation, and perform the first parameter update from the initial
        state.
        """
        super().initialize(ctx)
        # The optimization problem is initialized at the beginning, and then updated using parameters
        # Connecting to the predictors:
        self.PV_power_predictor = ctx.environment.predictors[self.PV_power_predictor_name] if self.PV_power_predictor_name is not None else None
        self.heat_demand_predictor = ctx.environment.predictors[self.heat_demand_predictor_name] if self.heat_demand_predictor_name is not None else None
        self.electricity_demand_predictor = ctx.environment.predictors[self.electricity_demand_predictor_name] if self.electricity_demand_predictor_name is not None else None
        self.predictors = [self.PV_power_predictor, self.heat_demand_predictor, self.electricity_demand_predictor]
        self.predictors = [predictor for predictor in self.predictors if predictor is not None]
        # Getting first obs
        self.get_obs(ctx.environment, ctx.state)
        # Calculating first parameters
        TIME_HORIZON = int(self.horizon // (self.optimization_time_step_h))
        constant_parameters = {
            'DISPERSION_COEFFICIENT': self.hot_water_storage.convection_coefficient_losses,
            'DISPERSION_SURFACE': self.hot_water_storage.surface,
            'HEAT_CAPACITY_WATER': WATER.cp / 3600,
            'MASS_STORAGE': self.hot_water_storage.volume * WATER.rho,
            'EFFICIENCY_EES_CHA': self.battery.charger.efficiency_charge * self.inverter.converter.efficiency,
            'EFFICIENCY_EES_DIS': self.battery.charger.efficiency_discharge * self.inverter.converter.efficiency,
            'POWER_HP_TH': self.heat_pump.Qdot_design if self.heat_pump else 0.0,
            'POWER_HP_EL': self.heat_pump.Qdot_design / self.heat_pump.COP_design if self.heat_pump else 0.0,
            'POWER_RESISTANCE_EL': self.resistance_heater.power if self.resistance_heater else 0.0,
            'POWER_RESISTANCE_TH': self.resistance_heater.power if self.resistance_heater else 0.0,
            'ENERGY_COST': self.electricity_grid.cost_of_energy_purchased,
            'ENERGY_VALUE': self.electricity_grid.value_of_energy_sold,
            'POWER_BATTERY_MAX_CHA': abs(self.battery.charger.max_charging_power),
            'POWER_BATTERY_MAX_DIS': abs(self.battery.charger.max_discharging_power),
            'ENERGY_BATTERY_MAX': self.battery.battery_pack.max_capacity * self.bounds_SOC[1] / 3600 if self.battery else 0.0,
            'ENERGY_BATTERY_MIN': self.battery.battery_pack.max_capacity * self.bounds_SOC[0] / 3600 if self.battery else 0.0,
            'CAPACITY_BATTERY': self.battery.battery_pack.max_capacity / 3600 if self.battery else 0.0,
            'TEMPERATURE_STORAGE_MAX': self.bounds_temperature[1],
            'TEMPERATURE_STORAGE_MIN': self.bounds_temperature[0],
            'COST_OF_TEMPERATURE_VIOLATION': self.cost_of_temperature_violation
        }
        variable_parameters = {
            'POWER_PV': cp.Parameter(TIME_HORIZON),
            'EL_DEMAND': cp.Parameter(TIME_HORIZON),
            'TH_DEMAND': cp.Parameter(TIME_HORIZON),
            'TEMPERATURE_STORAGE_0': cp.Parameter(),
            'SOC_0': cp.Parameter(),
            'B_TES': cp.Parameter(TIME_HORIZON-1)
        }
        # Matrices and vectors for thermal storage temperature update
        A_TES = np.zeros(shape=[TIME_HORIZON-1,TIME_HORIZON])
        A_TES_main = np.array([constant_parameters['DISPERSION_COEFFICIENT'] * constant_parameters['DISPERSION_SURFACE'] * self.optimization_time_step_h / (constant_parameters['MASS_STORAGE'] * WATER.cp) - 1] * TIME_HORIZON)
        A_TES_above = np.array([1] * (TIME_HORIZON-1))
        A_TES = np.diag(A_TES_main) + np.diag(A_TES_above, k=1)
        constant_parameters['A_TES'] = A_TES = A_TES[:-1, :]
        constant_parameters['B1_TES'] = self.optimization_time_step_h / (constant_parameters['MASS_STORAGE'] * constant_parameters['HEAT_CAPACITY_WATER'])

        # Matrices and vectors for electrical storage energy update
        A_EES = np.zeros(shape=[TIME_HORIZON-1,TIME_HORIZON])
        A_EES = np.diag(np.ones(TIME_HORIZON-1), k=1) - np.diag(np.ones(TIME_HORIZON)) 
        constant_parameters['A_EES'] = A_EES = A_EES[:-1, :]
        constant_parameters['B1_EES_CHA'] = self.optimization_time_step_h * constant_parameters['EFFICIENCY_EES_CHA']
        constant_parameters['B1_EES_DIS'] = self.optimization_time_step_h / constant_parameters['EFFICIENCY_EES_DIS']

        # MILP problem: the on/off statuses are boolean variables
        self.problem = self._build_problem(cp.Variable(TIME_HORIZON, boolean=True),
                                           cp.Variable(TIME_HORIZON, boolean=True),
                                           constant_parameters, variable_parameters)
        if self.lp_solver is not None:
            # LP twin: same model, but the statuses are parameters that can be pinned to a
            # fixed schedule, so an LP solver (e.g. OSQP) can be used instead of the MILP
            self.lp_problem = self._build_problem(cp.Parameter(TIME_HORIZON, nonneg=True),
                                                  cp.Parameter(TIME_HORIZON, nonneg=True),
                                                  constant_parameters, variable_parameters)
        else:
            self.lp_problem = None

        # Update problem parameters, with values available at start
        self.update_problem_parameters(state = ctx.state)

    def _build_problem(self, status_hp, status_res, constant_parameters, variable_parameters):
        """Build the cvxpy problem. `status_hp`/`status_res` are either boolean Variables (MILP)
        or Parameters (LP twin); everything else is shared between the two.

        Decision variables (vectors of length TIME_HORIZON = int(horizon // time_step_h)):
        temperature_hot_water_storage [K], energy_battery [kWh], power_from_grid,
        power_to_grid, power_to_battery, power_from_battery, power_heat_pump,
        power_resistance [kW], status_heat_pump / status_resistance (boolean [-]),
        slack_temperature [K].

        Objective (minimized): ENERGY_COST [EUR/kWh] * sum(power_from_grid)
        - ENERGY_VALUE [EUR/kWh] * sum(power_to_grid)
        + COST_OF_TEMPERATURE_VIOLATION * sum(slack_temperature).

        Constraints: bus power balance, thermal-storage temperature dynamics with
        losses, battery energy dynamics, storage-temperature upper bound and
        comfort lower bound (relaxed by slack_temperature), battery SOC bounds,
        charge/discharge power limits, non-negativity of powers and slack, and a
        terminal battery SOC constraint.
        """
        TIME_HORIZON = int(self.horizon // self.optimization_time_step_h)
        problem = MPCProblem()
        problem.constant_parameters = constant_parameters
        problem.variable_parameters = variable_parameters
        problem.variables = {
            'temperature_hot_water_storage': cp.Variable(TIME_HORIZON),
            'energy_battery': cp.Variable(TIME_HORIZON),
            'power_from_grid': cp.Variable(TIME_HORIZON),
            'power_to_grid': cp.Variable(TIME_HORIZON),
            'power_to_battery': cp.Variable(TIME_HORIZON),
            'power_from_battery': cp.Variable(TIME_HORIZON),
            'power_heat_pump': cp.Variable(TIME_HORIZON),
            'status_heat_pump': status_hp,
            'power_resistance': cp.Variable(TIME_HORIZON),
            'status_resistance': status_res,
            'slack_temperature': cp.Variable(TIME_HORIZON)}
        A_TES = constant_parameters['A_TES']
        A_EES = constant_parameters['A_EES']
        constraints = [
            problem.variables['power_heat_pump'] == status_hp * constant_parameters['POWER_HP_EL'],
            problem.variables['power_resistance'] == status_res * constant_parameters['POWER_RESISTANCE_EL'],
            problem.variables['power_from_grid'] + variable_parameters['POWER_PV'] + problem.variables['power_from_battery'] - problem.variables['power_to_grid'] - variable_parameters['EL_DEMAND'] - problem.variables['power_to_battery'] - problem.variables['power_heat_pump'] - problem.variables['power_resistance'] == 0,
            problem.variables['temperature_hot_water_storage'][0] == variable_parameters['TEMPERATURE_STORAGE_0'],
            problem.variables['energy_battery'][0] == variable_parameters['SOC_0'] * constant_parameters['CAPACITY_BATTERY'],
            A_TES @ problem.variables['temperature_hot_water_storage'] - status_hp[:-1] * constant_parameters['POWER_HP_TH'] * constant_parameters['B1_TES'] - status_res[:-1] * constant_parameters['POWER_RESISTANCE_TH'] * constant_parameters['B1_TES'] + variable_parameters['B_TES'] == 0,
            A_EES @ problem.variables['energy_battery'] - problem.variables['power_to_battery'][:-1] * constant_parameters['B1_EES_CHA'] + problem.variables['power_from_battery'][:-1] * constant_parameters['B1_EES_DIS'] == 0,
            problem.variables['temperature_hot_water_storage'] <= constant_parameters['TEMPERATURE_STORAGE_MAX'],
            problem.variables['temperature_hot_water_storage'] >= constant_parameters['TEMPERATURE_STORAGE_MIN'] - problem.variables['slack_temperature'],
            problem.variables['temperature_hot_water_storage'][0] >= variable_parameters['TEMPERATURE_STORAGE_0'],
            problem.variables['energy_battery'] <= constant_parameters['ENERGY_BATTERY_MAX'],
            problem.variables['energy_battery'] >= constant_parameters['ENERGY_BATTERY_MIN'],
            problem.variables['energy_battery'][-1] >= variable_parameters['SOC_0'] * constant_parameters['ENERGY_BATTERY_MAX'],
            problem.variables['power_to_battery'] <= constant_parameters['POWER_BATTERY_MAX_CHA'],
            problem.variables['power_from_battery'] <= constant_parameters['POWER_BATTERY_MAX_DIS'],
            problem.variables['power_to_battery'] >= 0,
            problem.variables['power_from_battery'] >= 0,
            problem.variables['power_to_grid'] >= 0,
            problem.variables['power_from_grid'] >= 0,
            problem.variables['slack_temperature'] >= 0,
        ]
        objective = cp.Minimize(constant_parameters['ENERGY_COST'] * np.ones([1,TIME_HORIZON]) @ problem.variables['power_from_grid'] - constant_parameters['ENERGY_VALUE']*np.ones([1,TIME_HORIZON]) @ problem.variables['power_to_grid'] + constant_parameters['COST_OF_TEMPERATURE_VIOLATION'] * cp.sum(problem.variables['slack_temperature']))
        problem.problem = cp.Problem(objective, constraints)
        return problem
    
    def _compute_action(self, state):
        """
        Solve the MPC problem for the current state and return the first-step action.

        The on/off statuses of the heat pump and of the resistance heater are
        read from the first entry of the optimal status variables and must be
        integer (checked up to an absolute tolerance of 1e-5).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time and time_step in [s], time_id as
            integer step index).

        Returns
        -------
        dict
            {component_name: 0/1} for each controlled component that is present
            (heat pump and/or resistance heater).

        Raises
        ------
        ValueError
            If the solver did not find an optimal solution, or if a status
            variable is not integer.
        """
        action = {}
        if self.fix_binaries and self.lp_problem is not None and self._previous_solution is not None:
            self._solve_lp_relaxed(state)
        else:
            self._solve_problem(state)

        if self.heat_pump:
            temp = self.problem.variables['status_heat_pump'].value[0]
            temp_rounded = round(temp,0)
            if math.isclose(temp, temp_rounded, abs_tol=1e-5):
                action[self.heat_pump.name] = int(temp_rounded)
            else:
                raise ValueError(f'The heat pump status is not an integer at time step {state.time_id} at simulation time {state.time}. Optimal heat pump status is {temp}')
        if self.resistance_heater:
            temp = self.problem.variables['status_resistance'].value[0]
            temp_rounded = round(temp,0)
            if math.isclose(temp, temp_rounded, abs_tol=1e-5):
                action[self.resistance_heater.name] = int(temp_rounded)
            else:
                raise ValueError(f'The resistance status is not an integer at time step {state.time_id} at simulation time {state.time}. Optimal resistance status is {temp}')
        self.previous_action = action
        return action

    def _solve_lp_relaxed(self, state):
        """LP relaxation path: pin the binary statuses to the shifted previous solution and solve
        the LP twin with `lp_solver` (e.g. OSQP), which is much faster than solving the MILP."""
        shift = max(1, state.time_id - self._plan_time_id) if self._plan_time_id is not None else 1
        for key in ('status_heat_pump', 'status_resistance'):
            prev = self._previous_solution.get(key)
            if prev is None:
                continue
            pinned = np.clip(np.round(self._shift_value(prev, shift)), 0.0, 1.0)
            self.lp_problem.variables[key].value = pinned
            # keep the MILP problem's variables consistent for action extraction / plan
            self.problem.variables[key].value = self._as_var_value(self.problem.variables[key], pinned)
        self.update_problem_parameters(state)
        self.lp_problem.problem.solve(self.lp_solver, warm_start=self.warm_start)
        if self.lp_problem.problem.status not in {'optimal', 'optimal_inaccurate'}:
            raise ValueError(f'The LP relaxation solver could not find an optimal solution at time step {state.time_id} at simulation time {state.time}')
        self.solve_count += 1
        self.lp_solve_count += 1
        self.last_solve_mode = 'lp'
        if self.warm_start:
            self._store_solution(self.lp_problem)

    def _extract_action_plan(self):
        """Full-horizon on/off action plan {component_name: int array} from the last
        solve, used to hold the actions between solves when
        `solve_every_k_steps` > 1; returns None if no status was solved."""
        plan = {}
        variables = self.problem.variables
        if self.heat_pump is not None and variables['status_heat_pump'].value is not None:
            plan[self.heat_pump.name] = np.round(np.asarray(variables['status_heat_pump'].value, dtype=float)).astype(int)
        if self.resistance_heater is not None and variables['status_resistance'].value is not None:
            plan[self.resistance_heater.name] = np.round(np.asarray(variables['status_resistance'].value, dtype=float)).astype(int)
        return plan or None
    
    def get_obs(self, environment, state) -> Dict[str, Any]:
        """
        Read the configured sensors into `self.obs` and return the observation
        dict (keys: 'temperature_storage' [K] and/or 'soc_battery' [-],
        depending on which sensors were provided).
        """
        self.obs = {}
        for var_name, sensor in self.sensors.items():
            if sensor:
                self.obs[var_name] = sensor.get_measurement()
        return self.obs


    def update_problem_parameters(self, state: SimulationState):
        """
        Refresh the cvxpy parameter values from the current observations and
        predictions: TH_DEMAND and EL_DEMAND [kW], POWER_PV [kW],
        TEMPERATURE_STORAGE_0 [K], SOC_0 [-], and the derived B_TES [K]
        (heat-demand term of the storage-temperature dynamics).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (time and time_step in [s], time_id as
            integer step index).
        """
        # Method that updates problem parameters depending on the current state of the simulation
        param = self.problem.variable_parameters
        # Prediction of future heat demand
        prediction_required_size = param['TH_DEMAND'].size
        param['TH_DEMAND'].value = self.safe_predict(self.heat_demand_predictor, state, prediction_required_size)
        param['EL_DEMAND'].value = self.safe_predict(self.electricity_demand_predictor, state, prediction_required_size)
        param['TEMPERATURE_STORAGE_0'].value = self.obs['temperature_storage'] if 'temperature_storage' in self.obs.keys() else 273.15+50
        param['SOC_0'].value = self.obs['soc_battery'] if 'soc_battery' in self.obs.keys() else 0.5
        param['B_TES'].value = param['TH_DEMAND'].value[:-1] * self.problem.constant_parameters['B1_TES']

        pv_related_prediction = self.safe_predict(self.PV_power_predictor, state, prediction_required_size)
        match self.PV_power_prediction_type:
            case 'PV power':
                param['POWER_PV'].value = pv_related_prediction
            case 'Solar radiation':
                current_datetime = state.simulation_start_datetime + pd.Timedelta(seconds = state.time)
                prediction_index = pd.DatetimeIndex(data = current_datetime + np.array([pd.Timedelta(hours = n * self.optimization_time_step_h) for n in range(pv_related_prediction.shape[0])]))
                solar_zenith, solar_azimuth = calculate_solar_angles(self.pv_panel.latitude, self.pv_panel.longitude, prediction_index)
                poa_irradiation = calculate_effective_irradiance(
                    solar_zenith, 
                    solar_azimuth, 
                    self.pv_panel.tilt_rad, 
                    self.pv_panel.azimuth_rad, 
                    pv_related_prediction[:, 0],
                    pv_related_prediction[:, 1])
                param['POWER_PV'].value = poa_irradiation / 1000 * self.pv_panel.installed_power
                
    
    def safe_predict(self, predictor: Predictor | None, state: SimulationState, prediction_required_size: int):
        """
        Return `predictor.predict(state, optimization_time_step_h)` truncated to
        `prediction_required_size` entries.

        If no predictor is given, or the prediction cannot be truncated, a zero
        array of length int(horizon // (state.time_step/3600)) (truncated to the
        required size) is returned, i.e. no demand/PV is assumed.

        Parameters
        ----------
        predictor : Predictor | None
            The predictor to query; None means "no prediction available".
        state : SimulationState
            Current simulation state (time_step in [s]).
        prediction_required_size : int
            Number of horizon steps for which the prediction is needed [-].

        Returns
        -------
        np.ndarray
            Prediction values, truncated to `prediction_required_size` entries.
        """
        if predictor:  # If no predictor is loaded, it takes "None" value
            pred = predictor.predict(state, self.optimization_time_step_h)
            try:
                pred = pred[:prediction_required_size]
            except (IndexError, TypeError):
                pred = np.zeros(int(self.horizon // (state.time_step/3600)))[:prediction_required_size]
            return pred    
        else:  # If there is no predictor, we interpret it as that there is no demand
            return np.zeros(int(self.horizon // (state.time_step/3600)))[:prediction_required_size]

@dataclass
class MPCProblem:
    """
    Container for a cvxpy MPC problem: decision variables, constant and variable
    parameters, constraints, and the cp.Problem itself.

    After `problem.solve(...)`, the solver outcome is available as
    `problem.problem.status` ('optimal' or 'optimal_inaccurate' are accepted by
    MPCController) and the optimal values of the decision variables in
    `problem.variables[name].value`.

    Attributes
    ----------
    constraints : List | None
        List of cvxpy constraints of the problem.
    variables : Dict[str, cp.Variable] | None
        Decision variables, keyed by name (see
        MPCController_HybridDHW._build_problem for the names and units).
    constant_parameters : Dict[str, float] | None
        Scalar constants of the problem (component ratings, efficiencies,
        prices, cost coefficients...).
    variable_parameters : Dict[str, cp.Parameter] | None
        cvxpy Parameters refreshed at each step from the state and the
        predictions (e.g. POWER_PV, EL_DEMAND, TH_DEMAND [kW],
        TEMPERATURE_STORAGE_0 [K], SOC_0 [-], B_TES [K]).
    problem : cp.Problem | None
        The cvxpy Problem (objective + constraints) that is solved.
    """
    constraints: List | None = None
    variables: Dict[str, cp.Variable] | None = None
    constant_parameters: Dict[str, float] | None = None
    variable_parameters: Dict[str, cp.Parameter] | None = None
    problem: cp.Problem | None = None
