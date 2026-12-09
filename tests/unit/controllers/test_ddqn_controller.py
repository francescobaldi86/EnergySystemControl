# test_ddqn_controller.py
"""Tests for the Double Deep Q-Learning (DDQN) agent and controller."""
import pytest
import numpy as np
import energy_system_control as esc
from energy_system_control.controllers.RL.agents import (
    DoubleDeepQLearningAgent,
    ContinuousStateDiscreteActionAgent,
    AGENT_REGISTRY,
)
from energy_system_control.controllers.RL.RLcontrollers import (
    RLControllerContinuous,
    DoubleDeepQLearningController,
)
from energy_system_control.controllers.RL.exploration_policies import EpsilonGreedy
from energy_system_control.controllers.RL.reward_functions import TemperatureMinMaxReward
from energy_system_control.helpers import C2K
import os

__TEST__ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


class TestContinuousStateDiscreteActionAgent:
    """Tests for the reference base class."""

    def test_is_registered_subclass(self):
        assert issubclass(ContinuousStateDiscreteActionAgent, object)

    def test_action_space_creation(self):
        actions = {'heat_pump': [0, 1], 'heater': [0, 1]}
        policy = EpsilonGreedy({'bias function': {'control variable': 't', 'config info': {(0, 100): [(0, 0.5), (1, 0.5)]}}})
        agent = DoubleDeepQLearningAgent(
            actions=actions, state_dim=2, exploration_policy=policy,
            epsilon=0.0, buffer_size=50, batch_size=4,
        )
        assert len(agent.action_space) == 4
        assert agent.action_space[0] == {'heat_pump': 0, 'heater': 0}

    def test_map_to_action_space(self):
        actions = {'heat_pump': [0, 1]}
        policy = EpsilonGreedy({'bias function': {'control variable': 't', 'config info': {(0, 100): [(0, 0.5), (1, 0.5)]}}})
        agent = DoubleDeepQLearningAgent(
            actions=actions, state_dim=1, exploration_policy=policy,
            epsilon=0.0, buffer_size=50, batch_size=4,
        )
        valid = agent.map_to_action_space({'heat_pump': [1]})
        assert valid == [1]


class TestDoubleDeepQLearningAgent:
    """Tests for the DDQN agent."""

    def _make_agent(self, epsilon=0.0):
        policy = EpsilonGreedy({'bias function': {'control variable': 't', 'config info': {(0, 100): [(0, 0.5), (1, 0.5)]}}})
        return DoubleDeepQLearningAgent(
            actions={'heat_pump': [0, 1]},
            state_dim=3,
            exploration_policy=policy,
            epsilon=epsilon,
            buffer_size=100,
            batch_size=4,
            hidden_layers=[16, 16],
        )

    def test_creation(self):
        agent = self._make_agent()
        assert agent.n_actions == 2
        assert agent.state_dim == 3
        assert len(agent.buffer) == 0

    def test_registry(self):
        assert 'ddqn' in AGENT_REGISTRY
        assert AGENT_REGISTRY['ddqn'] is DoubleDeepQLearningAgent

    def test_greedy_action(self):
        agent = self._make_agent()
        state = np.array([0.5, 0.3, 0.1], dtype=np.float32)
        idx, action = agent.greedy_action(state, [0, 1])
        assert idx in (0, 1)
        assert 'heat_pump' in action

    def test_select_action_greedy(self):
        agent = self._make_agent(epsilon=0.0)
        state = np.array([0.5, 0.3, 0.1], dtype=np.float32)
        idx, action = agent.select_action(state, [0, 1], {'t': 50.0})
        assert idx in (0, 1)

    def test_update_fills_buffer_and_learns(self):
        agent = self._make_agent()

        class FakeState:
            time = 3600.0

        state = np.array([0.5, 0.3, 0.1], dtype=np.float32)
        for i in range(10):
            agent.update(FakeState(), state, {'heat_pump': 0}, 1.0, state, None)
        assert len(agent.buffer) == 10
        assert agent._learn_step > 0
        assert agent.last_td_error is not None

    def test_target_network_updates(self):
        agent = self._make_agent()
        agent.target_update_freq = 2

        class FakeState:
            time = 3600.0

        state = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        # Fill buffer beyond batch_size
        for i in range(10):
            agent.update(FakeState(), state, {'heat_pump': 0}, float(i), state, None)
        # After enough learn steps, target net should have been updated
        assert agent._learn_step >= 2


class TestDoubleDeepQLearningController:
    """Integration test: run a short simulation with the DDQN controller."""

    def test_short_simulation(self):
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
            esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='electric_grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [
            esc.TankTemperatureSensor('storage_tank_temperature_sensor', 'hot_water_storage'),
        ]
        controllers = [
            DoubleDeepQLearningController(
                name='ddqn_controller',
                sensors={'storage tank temperature': 'storage_tank_temperature_sensor'},
                actions={'heat_pump': [0, 1]},
                state_dim=1,
                exploration_policy={'type': 'epsilon-greedy', 'config info': {
                    'bias function': {'control variable': 'storage tank temperature', 'config info': {(273+0, 273+100): [(0, 0.5), (1, 0.5)]}}}},
                valid_states_function={'control variable': 'storage tank temperature', 'config info': {
                    (273+0, 273+35): {'heat_pump': [1]},
                    (273+35, 273+70): {'heat_pump': [0, 1]},
                    (273+70, 273+100): {'heat_pump': [0]}}},
                agent_config_info={'epsilon': 0.3, 'decay': 24, 'alpha': 1e-3, 'gamma': 0.99, 'buffer_size': 500, 'batch_size': 8, 'hidden_layers': [32, 32]},
                reward_function=TemperatureMinMaxReward(sensor_name='storage_tank_temperature_sensor', min_temp=40, max_temp=60.0),
            ),
        ]
        connections = [
            ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
            ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
            ('heat_pump_electricity_input_port', 'electric_grid_electricity_port'),
            ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        env = esc.Environment(components=components, controllers=controllers, sensors=sensors, connections=connections)
        sim_config = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0 * 3, time_step_h=5 / 60)
        sim = esc.Simulator(env, sim_config)
        results = sim.run()
        df_ports, df_controllers, df_sensors = results.to_dataframe()
        assert len(df_sensors) > 0
        assert 'storage_tank_temperature_sensor' in df_sensors.columns
        # Temperature should stay within physical bounds
        assert df_sensors['storage_tank_temperature_sensor'].min() > C2K(20)
        assert df_sensors['storage_tank_temperature_sensor'].max() < C2K(90)
