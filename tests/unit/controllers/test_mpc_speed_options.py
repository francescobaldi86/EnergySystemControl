# Tests for the MPC speed options: warm start + shifted solution, solve every k steps
# with held actions, and the LP relaxation path (OSQP) with pinned binaries.
import os

import numpy as np
import pytest

import energy_system_control as esc
from energy_system_control.controllers.MPC import MPCController, MPCController_HybridDHW
from energy_system_control.controllers.predictors import PerfectTimeSeriesPredictor

__HERE__ = os.path.dirname(os.path.realpath(__file__))
__TEST__ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

SIM_HOURS = 6


@pytest.fixture
def components():
    return [
        esc.HotWaterDemand.from_iea(name="demand_DHW", reference_temperature=40, profile_name='M'),
        esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
        esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45, convection_coefficient_losses=0.0),
        esc.ElectricityGrid(name='electric_grid', cost_of_electricity_purchased=0.24, value_of_electricity_sold=0.06),
        esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        esc.PVpanelFromPVGISData(name='pv_panels', data_path=os.path.join(__TEST__, 'DATA'), filename='pvgis_data.csv', rescale_factor=3.0, time_alignment='yearly'),
        esc.LithiumIonBattery(name='battery', capacity=2.0, SOC_0=0.5),
        esc.Inverter(name='inverter')
    ]


@pytest.fixture
def sensors():
    return [
        esc.TankTemperatureSensor('storage_tank_temperature_sensor', 'hot_water_storage'),
        esc.SOCSensor('battery_SOC_sensor', 'battery'),
        esc.ElectricPowerSensor('PV_power_sensor', 'inverter_PV_input_port'),
    ]


@pytest.fixture
def predictors():
    return [
        PerfectTimeSeriesPredictor(name='pv_power_predictor', data_source='component data', read_component='pv_panels', prediction_horizon_h=24),
        PerfectTimeSeriesPredictor(name='dhw_demand_predictor', data_source='component data', read_component='demand_DHW', prediction_horizon_h=24),
    ]


CONNECTIONS = [
    ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
    ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
    ('heat_pump_electricity_input_port', 'inverter_AC_output_port'),
    ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
    ('inverter_PV_input_port', 'pv_panels_electricity_port'),
    ('inverter_grid_input_port', 'electric_grid_electricity_port'),
    ('inverter_ESS_port', 'battery_electricity_port')
]


def run_short_sim(components, sensors, predictors, controller):
    env = esc.Environment(components=components, controllers=[controller], sensors=sensors,
                          connections=CONNECTIONS, predictors=predictors)
    sim_config = esc.SimulationConfig(simulation_end_h=SIM_HOURS, time_step_h=1.0)
    sim = esc.Simulator(env, sim_config)
    results = sim.run()
    return env, results


def make_controller(**kwargs):
    return MPCController_HybridDHW('MPC_controller',
                                   heat_pump_name='heat_pump',
                                   storage_temperature_sensor='storage_tank_temperature_sensor',
                                   battery_SOC_sensor='battery_SOC_sensor',
                                   PV_power_predictor_name='pv_power_predictor',
                                   heat_demand_predictor_name='dhw_demand_predictor',
                                   time_step_h=1.0,
                                   horizon=24,
                                   **kwargs)


def test_shift_value():
    v = np.arange(5.0)
    assert np.allclose(MPCController._shift_value(v, 1), [1, 2, 3, 4, 4])
    assert np.allclose(MPCController._shift_value(v, 2), [2, 3, 4, 4, 4])
    assert np.allclose(MPCController._shift_value(v, 10), [4, 4, 4, 4, 4])  # shift capped at len-1
    assert np.allclose(MPCController._shift_value(v, 0), v)
    assert MPCController._shift_value(3.0, 1) == 3.0  # scalar passes through


def test_solve_every_k_steps_validation():
    with pytest.raises(ValueError):
        make_controller(solve_every_k_steps=0)


def test_warm_start_solves_every_step_by_default(components, sensors, predictors):
    controller = make_controller()
    env, results = run_short_sim(components, sensors, predictors, controller)
    ctrl = env.controllers['MPC_controller']
    assert ctrl.solve_count == SIM_HOURS          # one MILP solve per step
    assert ctrl.lp_solve_count == 0
    assert ctrl.last_solve_mode == 'milp'
    # warm start stored the last solution, for every variable
    assert ctrl._previous_solution is not None
    assert set(ctrl._previous_solution) == set(ctrl.problem.variables)
    assert ctrl._action_plan is not None
    assert set(ctrl._action_plan) == {'heat_pump'}


def test_solve_every_k_steps_holds_actions(components, sensors, predictors):
    controller = make_controller(solve_every_k_steps=3)
    env, results = run_short_sim(components, sensors, predictors, controller)
    ctrl = env.controllers['MPC_controller']
    # 6 steps, solve every 3 -> solves at time_id 0 and 3 only
    assert ctrl.solve_count == 2
    assert ctrl._plan_time_id == 3
    # held actions come from the plan and are valid on/off statuses
    df_ports, df_controllers, df_sensors = results.to_dataframe()
    assert len(df_controllers) == SIM_HOURS
    mpc_cols = [c for c in df_controllers.columns if c.startswith('MPC_controller')]
    actions = np.unique(df_controllers[mpc_cols].dropna().values)
    assert set(actions) <= {0, 1}


def test_lp_relaxation_path_with_osqp(components, sensors, predictors):
    controller = make_controller(lp_solver='OSQP', fix_binaries=True)
    env, results = run_short_sim(components, sensors, predictors, controller)
    ctrl = env.controllers['MPC_controller']
    assert ctrl.lp_problem is not None
    # first step solves the MILP (no previous solution yet), the rest use the LP twin
    assert ctrl.solve_count == SIM_HOURS
    assert ctrl.lp_solve_count == SIM_HOURS - 1
    assert ctrl.last_solve_mode == 'lp'
    # pinned binaries are valid statuses and the warm-started LP solution is stored
    assert set(np.unique(ctrl._previous_solution['status_heat_pump'])) <= {0.0, 1.0}
    df_ports, df_controllers, df_sensors = results.to_dataframe()
    mpc_cols = [c for c in df_controllers.columns if c.startswith('MPC_controller')]
    actions = np.unique(df_controllers[mpc_cols].dropna().values)
    assert set(actions) <= {0, 1}


def test_lp_path_combined_with_solve_every_k(components, sensors, predictors):
    controller = make_controller(solve_every_k_steps=2, lp_solver='OSQP', fix_binaries=True)
    env, results = run_short_sim(components, sensors, predictors, controller)
    ctrl = env.controllers['MPC_controller']
    # 6 steps, solve every 2 -> solves at time_id 0, 2, 4; first is MILP, then LP
    assert ctrl.solve_count == 3
    assert ctrl.lp_solve_count == 2
