from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
from itertools import product
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import random
from energy_system_control.controllers.RL.exploration_policies import ExplorationPolicy
from energy_system_control.sim.state import SimulationState

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


class RLAgent(ABC):
    @abstractmethod
    def select_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    def update(self, state, action, reward, next_state, next_action):
        pass

    def make_agent(agent_info):
        agent_type = agent_info['type']
        agent_actions = agent_info['actions']
        agent_config_info = agent_info['config info']
        try:
            return AGENT_REGISTRY[agent_type](agent_actions, **agent_config_info)
        except KeyError:
            raise ValueError(f"Unknown agent type: {agent_type}")






class DiscreteActionRLAgent(RLAgent):
    def __init__(self, actions: Dict[str, List[Any]], alpha: float, gamma: float, epsilon: float, decay: float, min_epsilon: float, exploration_policy: ExplorationPolicy | None = None):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_0 = epsilon
        self.decay = decay  # It's to be understood as the characteristic time of the exponential decay. Hence, a value of 1000 means that the epsilon will decay to 1/e of its initial value after 1000 hours.
        self.min_epsilon = min_epsilon
        self._create_action_space()
        self.q_table = defaultdict(lambda: np.zeros(len(self.action_space)))

        self.last_reward = None
        self.last_td_error = None
        self.rng = np.random.default_rng()
        if exploration_policy:
            self.exploration_policy = exploration_policy
        else:
            self.exploration_policy = lambda state, valid_actions: self.rng.choice(valid_actions)

    def _create_action_space(self):
        # Implementation for creating action space
        for comp, values in self.actions.items():  # First check that the input is valid
            if not isinstance(values, list):
                raise ValueError(f"Actions for {comp} must be a list")
        keys = list(self.actions.keys())
        values = list(self.actions.values())
        combinations = product(*values)
        self.action_space = {i: dict(zip(keys, combo)) for i, combo in enumerate(combinations)}

    def map_to_action_space(self, valid_actions):
        output = []
        for action_id, action_info in self.action_space.items():
            keep_action = True
            for comp, valid_actions_comp in valid_actions.items():
                if action_info[comp] not in valid_actions_comp:
                    keep_action = False
                    break
            if keep_action:
                output.append(action_id)
        return output

    def select_action(self, state, valid_actions, obs):
        if self.rng.random() < self.epsilon:
            idx = int(self.exploration_policy.select_action(state, valid_actions, obs))
            return idx, self.action_space[idx]
        else:
            return self.greedy_action(state, valid_actions)

    def greedy_action(self, state, valid_actions=None):
        q_values = self.q_table[state]
        if valid_actions is None:
            idx = self.rng.choice(np.flatnonzero(q_values == q_values.max()))
            return self.action_space[idx]
        valid_indices = list(valid_actions)
        permitted_q_values = q_values[valid_actions]
        # map valid actions to indices
        best_local_idxs = np.flatnonzero(permitted_q_values == permitted_q_values.max())
        best_global_idxs = [valid_indices[i] for i in best_local_idxs]
        idx = self.rng.choice(best_global_idxs)
        return idx, self.action_space[idx]
    
    def update(self, state: SimulationState):
        if self.decay:
            self.epsilon = self.min_epsilon + (self.epsilon_0 - self.min_epsilon) * np.exp(-(state.time/3600) / self.decay)

    def activate_visited_states_tracker(self):
        self.visited_states = defaultdict(lambda: np.zeros(len(self.action_space)))

    def get_agent_data(self):
        df = pd.DataFrame(index = self.q_table.keys())
        temp = [v for _, v in self.action_space.items()]
        q_value_columns = [f'Q-value {comp}: {state}' for x in temp for comp, state in x.items()]
        df.loc[:, q_value_columns] = np.array([x for x in self.q_table.values()])
        if getattr(self, "visited_states", None):
            visied_columns = [f'Visits to {comp}: {state}' for x in temp for comp, state in x.items()]
            df.loc[:, visied_columns] = np.array([x for x in self.visited_states.values()])
        df.sort_index(ascending=True, inplace=True)
        return df



class QLearningAgent(DiscreteActionRLAgent):

    def __init__(self, actions, exploration_policy: ExplorationPolicy | None = None, alpha: float = 0.1, gamma: float = 0.99, epsilon : float = 0.1, decay: float | None = None, min_epsilon: float = 0.0):
        super().__init__(actions, alpha, gamma, epsilon, decay, min_epsilon, exploration_policy)

    def update(self, state, last_state, last_action, current_reward, next_state, next_action=None):
        # a_idx = self.action_space.index(last_action)
        super().update(state)
        a_idx = next(k for k, v in self.action_space.items() if v == last_action)
        best_next = np.max(self.q_table[next_state])
        td_target = current_reward + self.gamma * best_next
        td_error = td_target - self.q_table[last_state][a_idx]
        self.q_table[last_state][a_idx] += self.alpha * td_error
        if getattr(self, "visited_states", None) is not None:
            self.visited_states[last_state][a_idx] += 1
        self.last_td_error = td_error
        self.last_reward = current_reward
        self.exploration_policy.update()
        

class SARSAAgent(DiscreteActionRLAgent):
    def __init__(self, actions, exploration_policy: ExplorationPolicy, alpha=0.1, gamma=0.9):
        super().__init__(actions, exploration_policy, alpha, gamma)
    
    def update(self, state, last_state, last_action, current_reward, next_state, next_action):
        # a_idx = self.action_space.index(last_action)
        # next_a_idx = self.action_space.index(next_action)
        super().update(state)
        a_idx = next(k for k, v in self.action_space.items() if v == last_action)
        next_a_idx = next(k for k, v in self.action_space.items() if v == next_action)
        td_target = current_reward + self.gamma * self.q_table[next_state][next_a_idx]
        td_error = td_target - self.q_table[last_state][a_idx]
        self.q_table[last_state][a_idx] += self.alpha * td_error
        if getattr(self, "visited_states", None) is not None:
            self.visited_states[last_state][a_idx] += 1
        self.last_td_error = td_error
        self.last_reward = current_reward



class ContinuousStateDiscreteActionAgent(RLAgent):
    """Reference base class for RL agents that operate on continuous state
    vectors (e.g. raw sensor readings) but produce discrete actions.

    This class handles the action-space construction (Cartesian product of
    per-component action lists), epsilon decay, and exploration-policy wiring.
    Subclasses must implement the state-dependent value estimation and the
    learning update (``update``).
    """

    def __init__(self, actions: Dict[str, List[Any]], alpha: float, gamma: float,
                 epsilon: float, decay: float | None, min_epsilon: float,
                 exploration_policy: ExplorationPolicy | None = None):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_0 = epsilon
        self.decay = decay
        self.min_epsilon = min_epsilon
        self._create_action_space()
        self.last_reward = None
        self.last_td_error = None
        self.rng = np.random.default_rng()
        if exploration_policy:
            self.exploration_policy = exploration_policy
        else:
            self.exploration_policy = lambda state, valid_actions: self.rng.choice(valid_actions)

    def _create_action_space(self):
        for comp, values in self.actions.items():
            if not isinstance(values, list):
                raise ValueError(f"Actions for {comp} must be a list")
        keys = list(self.actions.keys())
        values = list(self.actions.values())
        combinations = product(*values)
        self.action_space = {i: dict(zip(keys, combo)) for i, combo in enumerate(combinations)}

    def map_to_action_space(self, valid_actions):
        output = []
        for action_id, action_info in self.action_space.items():
            keep_action = True
            for comp, valid_actions_comp in valid_actions.items():
                if action_info[comp] not in valid_actions_comp:
                    keep_action = False
                    break
            if keep_action:
                output.append(action_id)
        return output

    def select_action(self, state, valid_actions, obs):
        """Epsilon-greedy action selection.

        With probability ``epsilon`` a random valid action is chosen via the
        exploration policy; otherwise the greedy action (highest estimated
        Q-value) is returned.
        """
        if self.rng.random() < self.epsilon:
            idx = int(self.exploration_policy.select_action(state, valid_actions, obs))
            return idx, self.action_space[idx]
        else:
            return self.greedy_action(state, valid_actions)

    @abstractmethod
    def greedy_action(self, state, valid_actions=None):
        """Return ``(idx, action_dict)`` for the action with the highest
        estimated value among ``valid_actions`` (or all actions if None)."""
        raise NotImplementedError

    def update_epsilon(self, state: SimulationState):
        if self.decay:
            self.epsilon = self.min_epsilon + (self.epsilon_0 - self.min_epsilon) * np.exp(-(state.time / 3600) / self.decay)

    @abstractmethod
    def update(self, state, last_state, last_action, current_reward, next_state, next_action=None):
        raise NotImplementedError

    def activate_visited_states_tracker(self):
        pass  # Continuous-state agents do not track visited discrete states

    def get_agent_data(self):
        return pd.DataFrame()


class _DQNNetwork(nn.Module):
    """Simple fully-connected Q-network."""

    def __init__(self, state_dim: int, n_actions: int, hidden_layers: List[int] | None = None):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = [64, 64]
        layers = []
        prev = state_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DoubleDeepQLearningAgent(ContinuousStateDiscreteActionAgent):
    """Double Deep Q-Network (DDQN) agent.

    Uses two neural networks — an *online* network for action selection and a
    *target* network for bootstrapped value estimation — to mitigate the
    overestimation bias of vanilla DQN.  Experience is stored in a replay
    buffer and learning happens on random minibatches.

    Reference: van Hasselt, Guez & Silver (2016), "Deep Reinforcement Learning
    with Double Q-learning", AAAI.
    """

    def __init__(self, actions: Dict[str, List[Any]],
                 state_dim: int,
                 exploration_policy: ExplorationPolicy | None = None,
                 alpha: float = 1e-3,          # learning rate
                 gamma: float = 0.99,
                 epsilon: float = 0.1,
                 decay: float | None = None,
                 min_epsilon: float = 0.0,
                 hidden_layers: List[int] | None = None,
                 buffer_size: int = 10000,
                 batch_size: int = 32,
                 target_update_freq: int = 100,  # in learning steps
                 tau: float = 1.0,               # 1.0 = hard update
                 ):
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for DoubleDeepQLearningAgent. "
                "Install it with: pip install torch"
            )
        super().__init__(actions, alpha, gamma, epsilon, decay, min_epsilon, exploration_policy)
        self.state_dim = state_dim
        self.n_actions = len(self.action_space)
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.tau = tau
        self._learn_step = 0

        self.online_net = _DQNNetwork(state_dim, self.n_actions, hidden_layers)
        self.target_net = _DQNNetwork(state_dim, self.n_actions, hidden_layers)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=alpha)
        self.loss_fn = nn.MSELoss()
        self.buffer = deque(maxlen=buffer_size)
        self.torch_rng = torch.Generator()
        self.torch_rng.manual_seed(42)

    def _to_tensor(self, state) -> torch.Tensor:
        arr = np.asarray(state, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return torch.from_numpy(arr)

    def greedy_action(self, state, valid_actions=None):
        with torch.no_grad():
            s = self._to_tensor(state)
            q_values = self.online_net(s).squeeze(0).numpy()
        if valid_actions is None:
            idx = int(np.argmax(q_values))
            return idx, self.action_space[idx]
        valid_indices = list(valid_actions)
        permitted_q = q_values[valid_indices]
        best_local = int(np.argmax(permitted_q))
        idx = valid_indices[best_local]
        return idx, self.action_space[idx]

    def _action_to_index(self, action_dict) -> int:
        for k, v in self.action_space.items():
            if v == action_dict:
                return k
        raise ValueError(f"Action {action_dict} not found in action space")

    def update(self, state: SimulationState, last_state, last_action,
               current_reward, next_state, next_action=None):
        """Store transition and perform a DDQN learning step."""
        self.update_epsilon(state)

        last_action_idx = self._action_to_index(last_action)
        self.buffer.append((np.asarray(last_state, dtype=np.float32),
                            last_action_idx,
                            float(current_reward),
                            np.asarray(next_state, dtype=np.float32)))

        if len(self.buffer) < self.batch_size:
            return

        batch = random.sample(self.buffer, self.batch_size)
        states_b, actions_b, rewards_b, next_states_b = zip(*batch)

        states_t = torch.from_numpy(np.stack(states_b))
        actions_t = torch.tensor(actions_b, dtype=torch.long).unsqueeze(1)
        rewards_t = torch.tensor(rewards_b, dtype=torch.float32).unsqueeze(1)
        next_states_t = torch.from_numpy(np.stack(next_states_b))

        # Q(s, a) from online network
        q_values = self.online_net(states_t).gather(1, actions_t)

        with torch.no_grad():
            # Double DQN: online net selects the best next action …
            next_actions = self.online_net(next_states_t).argmax(dim=1, keepdim=True)
            # … target net evaluates it
            next_q = self.target_net(next_states_t).gather(1, next_actions)
            td_target = rewards_t + self.gamma * next_q

        loss = self.loss_fn(q_values, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._learn_step += 1
        self.last_td_error = loss.item()
        self.last_reward = float(current_reward)

        # Target network update
        if self._learn_step % self.target_update_freq == 0:
            if self.tau >= 1.0:
                self.target_net.load_state_dict(self.online_net.state_dict())
            else:
                for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                    tp.data.mul_(1 - self.tau).add_(op.data, alpha=self.tau)

        if hasattr(self.exploration_policy, 'update'):
            self.exploration_policy.update()


AGENT_REGISTRY = {
    "q_learning": QLearningAgent,
    "sarsa": SARSAAgent,
    "ddqn": DoubleDeepQLearningAgent,
}



