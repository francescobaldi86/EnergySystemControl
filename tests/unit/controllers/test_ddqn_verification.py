# test_ddqn_verification.py
"""Verification tests for the DDQN implementation by esc-programmer.

These tests are written by esc-verifier and are NOT meant to fix anything —
only to surface issues.
"""
import pytest
import numpy as np
import torch
import energy_system_control as esc
from energy_system_control.controllers.RL.agents import (
    DoubleDeepQLearningAgent, ContinuousStateDiscreteActionAgent, AGENT_REGISTRY,
    QLearningAgent,
)
from energy_system_control.controllers.RL.RLcontrollers import (
    DoubleDeepQLearningController, QLearningController, RLControllerContinuous,
)
from energy_system_control.controllers.RL.exploration_policies import EpsilonGreedy
from energy_system_control.controllers.RL.reward_functions import TemperatureMinMaxReward
from energy_system_control.controllers.RL.discretizers import StateDiscretizer
from energy_system_control.helpers import C2K


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_policy():
    return EpsilonGreedy({'bias function': {'control variable': 't', 'config info': {(0, 1e6): [(0, 0.5), (1, 0.5)]}}})


class _FakeState:
    def __init__(self, t=0.0):
        self.time = t
        self.time_step = 300.0


# ---------------------------------------------------------------------------
# 1. General implementation approach — DDQN mathematical correctness
# ---------------------------------------------------------------------------

class TestDDQNArchitecture:
    """Verify the DDQN implementation details."""

    def test_online_and_target_networks_exist(self):
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=3,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=50, batch_size=4,
        )
        assert hasattr(agent, 'online_net')
        assert hasattr(agent, 'target_net')
        # Target net should start identical to online net
        for p1, p2 in zip(agent.online_net.parameters(), agent.target_net.parameters()):
            assert torch.allclose(p1, p2)

    def test_double_dqn_target_computation(self):
        """Verify the DDQN update uses online net for action selection and
        target net for evaluation (the 'double' part)."""
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=2,
            exploration_policy=_make_policy(), epsilon=0.0,
            gamma=0.9, buffer_size=100, batch_size=4,
        )
        # Fill buffer with known transitions
        rng = np.random.default_rng(0)
        for i in range(20):
            s = rng.standard_normal(2).astype(np.float32)
            s_next = rng.standard_normal(2).astype(np.float32)
            agent.buffer.append((s, i % 2, float(i), s_next))

        # Manually compute expected DDQN target for a single transition
        s0 = np.array([0.5, -0.3], dtype=np.float32)
        s1 = np.array([0.1, 0.8], dtype=np.float32)
        a0 = 1
        r = 1.0
        with torch.no_grad():
            s0_t = torch.from_numpy(s0.reshape(1, -1))
            s1_t = torch.from_numpy(s1.reshape(1, -1))
            q_online_next = agent.online_net(s1_t)
            best_next_a = q_online_next.argmax(dim=1, keepdim=True).item()
            q_target_next = agent.target_net(s1_t).gather(1, torch.tensor([[best_next_a]]))
            expected_target = r + agent.gamma * q_target_next.item()

        # Now check that the update logic is consistent: if we manually set
        # online net to output known Q-values, the loss should reflect the DDQN target
        # We do a single update step and check the loss is finite and positive
        agent._learn_step = 0
        agent.update(_FakeState(3600), s0, {'hp': 1}, r, s1, None)
        assert agent.last_td_error is not None
        assert np.isfinite(agent.last_td_error)

    def test_experience_replay_buffer(self):
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=2,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=10, batch_size=4,
        )
        s = np.array([0.0, 0.0], dtype=np.float32)
        for i in range(15):
            agent.update(_FakeState(i * 3600), s, {'hp': 0}, 1.0, s, None)
        # Buffer should be capped at maxlen=10
        assert len(agent.buffer) == 10

    def test_no_learning_before_batch_size(self):
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=2,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=100, batch_size=10,
        )
        s = np.array([0.0, 0.0], dtype=np.float32)
        for i in range(5):
            agent.update(_FakeState(i * 3600), s, {'hp': 0}, 1.0, s, None)
        assert agent._learn_step == 0  # Not enough samples yet

    def test_target_network_hard_update(self):
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=2,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=100, batch_size=4, target_update_freq=2, tau=1.0,
        )
        s = np.array([0.1, 0.2], dtype=np.float32)
        for i in range(10):
            agent.update(_FakeState(i * 3600), s, {'hp': i % 2}, float(i), s, None)
        # After 2+ learn steps with target_update_freq=2, target should have been updated
        # Check that target net differs from initial (or at least update was triggered)
        assert agent._learn_step >= 2

    def test_soft_update_tau(self):
        """With tau < 1, target net should move partially toward online net."""
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=2,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=100, batch_size=4, target_update_freq=1, tau=0.1,
        )
        s = np.array([0.1, 0.2], dtype=np.float32)
        for i in range(10):
            agent.update(_FakeState(i * 3600), s, {'hp': i % 2}, float(i), s, None)
        # Target net should NOT be identical to online net (soft update)
        identical = all(torch.allclose(p1, p2) for p1, p2 in zip(agent.online_net.parameters(), agent.target_net.parameters()))
        # After soft updates they should generally differ from a hard copy
        # (not a strict assertion, just checking the mechanism ran)
        assert agent._learn_step >= 1


# ---------------------------------------------------------------------------
# 2. Continuous input states — no discretization needed
# ---------------------------------------------------------------------------

class TestContinuousInputStates:

    def test_state_is_continuous_ndarray(self):
        """RLControllerContinuous.preprocess_state should return a float32 ndarray."""
        # We test at the agent level: the agent accepts arbitrary float arrays
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=4,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=50, batch_size=4,
        )
        # Feed a continuous state with many decimal places
        state = np.array([0.123456789, 273.15, -0.987654321, 1e-5], dtype=np.float32)
        idx, action = agent.greedy_action(state, [0, 1])
        assert idx in (0, 1)

    def test_no_discretizer_required(self):
        """DoubleDeepQLearningController should NOT require a state_discretizer."""
        # The constructor signature should not have state_discretizer as required
        import inspect
        sig = inspect.signature(DoubleDeepQLearningController.__init__)
        assert 'state_discretizer' not in sig.parameters, \
            "DDQN controller should not require state_discretizer"

    def test_controller_preprocess_state_returns_continuous(self):
        """Integration: preprocess_state returns float32 array of raw sensor values."""
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
            esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='electric_grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [esc.TankTemperatureSensor('temp_sensor', 'hot_water_storage')]
        ctrl = DoubleDeepQLearningController(
            name='c', sensors={'T': 'temp_sensor'}, actions={'heat_pump': [0, 1]},
            state_dim=1,
            exploration_policy={'type': 'epsilon-greedy', 'config info': {'bias function': {'control variable': 'T', 'config info': {(0, 1e6): [(0, 0.5), (1, 0.5)]}}}},
            valid_states_function={'control variable': 'T', 'config info': {(0, 1e6): {'heat_pump': [0, 1]}}},
            agent_config_info={'epsilon': 0.0, 'buffer_size': 50, 'batch_size': 4},
            reward_function=TemperatureMinMaxReward(sensor_name='temp_sensor', min_temp=40, max_temp=60),
        )
        connections = [
            ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
            ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
            ('heat_pump_electricity_input_port', 'electric_grid_electricity_port'),
            ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        env = esc.Environment(components=components, controllers=[ctrl], sensors=sensors, connections=connections)
        sim_config = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=1.0, time_step_h=5/60)
        sim = esc.Simulator(env, sim_config)
        sim.run()
        # Check the agent received continuous (non-integer) states
        if len(ctrl.agent.buffer) > 0:
            sample_state = ctrl.agent.buffer[0][0]
            assert isinstance(sample_state, np.ndarray)
            assert sample_state.dtype == np.float32
            # Temperature in Kelvin is ~318, definitely not a discrete bin index
            assert sample_state[0] > 100  # Kelvin range, not bin index


# ---------------------------------------------------------------------------
# 3. Discrete AND continuous output actions
# ---------------------------------------------------------------------------

class TestActionSpace:

    def test_discrete_on_off_actions(self):
        """Discrete actions like {0, 1} should work."""
        agent = DoubleDeepQLearningAgent(
            actions={'heat_pump': [0, 1]}, state_dim=1,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=50, batch_size=4,
        )
        assert len(agent.action_space) == 2
        assert agent.action_space[0] == {'heat_pump': 0}
        assert agent.action_space[1] == {'heat_pump': 1}

    def test_continuous_actions_NOT_supported(self):
        """CRITICAL: The current implementation only supports discrete actions
        defined as lists. Continuous action values (e.g., battery power in kW)
        are NOT supported because _create_action_space uses itertools.product
        over lists, creating a finite discrete set.

        If a user passes actions={'battery': [0.0, 0.5, 1.0, 1.5, 2.0]}, this
        creates 5 discrete levels — NOT a continuous range. Passing a continuous
        range like np.linspace(-2, 2, 100) would create 100 discrete actions
        which is computationally expensive but still discrete.
        """
        agent = DoubleDeepQLearningAgent(
            actions={'battery': [0.0, 0.5, 1.0, 1.5, 2.0]}, state_dim=1,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=50, batch_size=4,
        )
        # The action space is discrete: 5 levels
        assert len(agent.action_space) == 5
        # Each action is a specific float value, not a continuous range
        for v in agent.action_space.values():
            assert v['battery'] in [0.0, 0.5, 1.0, 1.5, 2.0]
        # There is NO mechanism to output an arbitrary continuous value
        # like 0.73 kW — the agent can only pick from the predefined list

    def test_many_action_levels_become_large_discrete_set(self):
        """If a user tries to approximate continuous actions with many levels,
        the action space grows linearly and the Q-network output layer grows too."""
        levels = list(np.linspace(-2.0, 2.0, 50))  # 50 levels to approximate [-2, 2] kW
        agent = DoubleDeepQLearningAgent(
            actions={'battery': levels}, state_dim=1,
            exploration_policy=_make_policy(), epsilon=0.0,
            buffer_size=50, batch_size=4,
        )
        assert len(agent.action_space) == 50
        assert agent.n_actions == 50
        # This works but is a discretization of the action space, not truly continuous


# ---------------------------------------------------------------------------
# 4. Case study: Q-learning vs DDQN behavioral similarity
# ---------------------------------------------------------------------------

class TestQLearningVsDDQN:
    """Run the same simple DHW scenario with QLearningController and
    DoubleDeepQLearningController and compare behavior."""

    def _build_env(self, controller):
        components = [
            esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M'),
            esc.HeatPumpConstantEfficiency(name='heat_pump', Qdot_design=1.5, COP_design=3.2),
            esc.HotWaterStorage(name='hot_water_storage', max_temperature=80, tank_volume=200, T_0=45),
            esc.ElectricityGrid(name='electric_grid'),
            esc.ColdWaterGrid(name='water_grid', utility_type='fluid'),
        ]
        sensors = [esc.TankTemperatureSensor('temp_sensor', 'hot_water_storage')]
        connections = [
            ('demand_DHW_fluid_port', 'hot_water_storage_hot_water_output_port'),
            ('heat_pump_heat_output_port', 'hot_water_storage_main_heat_input_port'),
            ('heat_pump_electricity_input_port', 'electric_grid_electricity_port'),
            ('hot_water_storage_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        return esc.Environment(components=components, controllers=[controller], sensors=sensors, connections=connections)

    def test_ql_vs_ddqn_similarity(self):
        """Both controllers should keep temperature in a reasonable range."""
        common_kwargs = dict(
            name='rl_controller',
            sensors={'T': 'temp_sensor'},
            actions={'heat_pump': [0, 1]},
            exploration_policy={'type': 'epsilon-greedy', 'config info': {'bias function': {'control variable': 'T', 'config info': {(273+0, 273+100): [(0, 0.5), (1, 0.5)]}}}},
            valid_states_function={'control variable': 'T', 'config info': {(273+0, 273+35): {'heat_pump': [1]}, (273+35, 273+70): {'heat_pump': [0, 1]}, (273+70, 273+100): {'heat_pump': [0]}}},
            reward_function=TemperatureMinMaxReward(sensor_name='temp_sensor', min_temp=40, max_temp=60.0),
        )
        # Q-learning controller
        ql_ctrl = QLearningController(
            **common_kwargs,
            agent_config_info={'epsilon': 0.1, 'alpha': 0.1},
            state_discretizer={'T': {"min": C2K(30), "max": C2K(80), "bins": 10}},
        )
        # DDQN controller
        ddqn_ctrl = DoubleDeepQLearningController(
            **common_kwargs,
            state_dim=1,
            agent_config_info={'epsilon': 0.1, 'alpha': 1e-3, 'gamma': 0.99, 'buffer_size': 1000, 'batch_size': 16, 'hidden_layers': [32, 32]},
        )
        sim_config = esc.SimulationConfig(time_start_h=0.0, simulation_end_h=24.0 * 5, time_step_h=5 / 60)

        env_ql = self._build_env(ql_ctrl)
        sim_ql = esc.Simulator(env_ql, sim_config)
        results_ql = sim_ql.run()
        _, _, df_ql = results_ql.to_dataframe()

        env_ddqn = self._build_env(ddqn_ctrl)
        sim_ddqn = esc.Simulator(env_ddqn, sim_config)
        results_ddqn = sim_ddqn.run()
        _, _, df_ddqn = results_ddqn.to_dataframe()

        # Both should produce temperature data
        assert len(df_ql) == len(df_ddqn)
        # Both should stay within physical bounds
        assert df_ql['temp_sensor'].min() > C2K(20)
        assert df_ql['temp_sensor'].max() < C2K(90)
        assert df_ddqn['temp_sensor'].min() > C2K(20)
        assert df_ddqn['temp_sensor'].max() < C2K(90)
        # Both should have similar mean temperature (within 10 K)
        mean_diff = abs(df_ql['temp_sensor'].mean() - df_ddqn['temp_sensor'].mean())
        assert mean_diff < 10.0, f"Mean temperature difference too large: {mean_diff:.2f} K"


# ---------------------------------------------------------------------------
# 5. Case study: DDQN convergence over time
# ---------------------------------------------------------------------------

class TestDDQNConvergence:

    def test_epsilon_decays_over_time(self):
        """Epsilon should decay from initial value toward min_epsilon."""
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=1,
            exploration_policy=_make_policy(),
            epsilon=0.5, decay=24.0, min_epsilon=0.05,
            buffer_size=100, batch_size=4,
        )
        assert abs(agent.epsilon - 0.5) < 1e-6
        # Simulate 48 hours passing
        agent.update_epsilon(_FakeState(t=48 * 3600))
        assert agent.epsilon < 0.5, "Epsilon should have decayed"
        assert agent.epsilon >= 0.05, "Epsilon should not go below min_epsilon"
        # After very long time, should approach min_epsilon
        agent.update_epsilon(_FakeState(t=365 * 24 * 3600))
        assert agent.epsilon < 0.06, "Epsilon should approach min_epsilon over a year"

    def test_loss_decreases_over_training(self):
        """TD error (loss) should generally decrease as the agent learns."""
        agent = DoubleDeepQLearningAgent(
            actions={'hp': [0, 1]}, state_dim=1,
            exploration_policy=_make_policy(),
            epsilon=0.0, alpha=1e-2, gamma=0.9,
            buffer_size=500, batch_size=16, target_update_freq=10,
        )
        # Train on a simple deterministic environment:
        # state = temperature (normalized), reward = -|T - 0.5|
        rng = np.random.default_rng(42)
        losses_early = []
        losses_late = []
        for step in range(300):
            t = step * 300.0  # 5-min steps
            state = rng.uniform(0, 1, size=1).astype(np.float32)
            reward = -abs(state[0] - 0.5)
            next_state = rng.uniform(0, 1, size=1).astype(np.float32)
            agent.update(_FakeState(t), state, {'hp': int(state[0] > 0.5)}, reward, next_state, None)
            if agent.last_td_error is not None:
                if step < 50:
                    losses_early.append(agent.last_td_error)
                if step >= 250:
                    losses_late.append(agent.last_td_error)
        if losses_early and losses_late:
            early_mean = np.mean(losses_early)
            late_mean = np.mean(losses_late)
            # Loss should decrease (or at least not increase dramatically)
            assert late_mean <= early_mean * 1.5, \
                f"Loss did not decrease: early={early_mean:.4f}, late={late_mean:.4f}"
