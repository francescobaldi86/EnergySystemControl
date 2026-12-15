"""Reinforcement-learning agents for the EnergySystemControl RL controllers.

All agents share the same interface: ``select_action(state, valid_actions, obs)``
returns ``(index, action_dict)`` and ``update(...)`` performs the learning step.
The action space is always discrete: it is built as the Cartesian product of the
per-component action lists given in ``actions``.

- :class:`RLAgent` -- abstract base class and ``make_agent`` factory.
- :class:`DiscreteActionRLAgent` -- base for tabular agents with a Q-table.
- :class:`QLearningAgent` -- off-policy tabular Q-learning.
- :class:`SARSAAgent` -- on-policy tabular SARSA.
- :class:`ContinuousStateDiscreteActionAgent` -- base for continuous-state agents.
- :class:`DoubleDeepQLearningAgent` -- Double DQN agent (requires PyTorch).
- :class:`_DQNNetwork` -- fully-connected Q-network used by the DDQN agent.

``AGENT_REGISTRY`` maps the ``'type'`` strings used in the agent config dicts
(``'q_learning'``, ``'sarsa'``, ``'ddqn'``) to the agent classes. Agent states use
the internal units of the package (temperatures [K], powers [kW]); simulation
times are in [s].
"""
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
    """Abstract base class for RL agents.

    Subclasses implement ``select_action`` and ``update``. Use :meth:`make_agent`
    to build an agent from a config dict.
    """

    @abstractmethod
    def select_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Select an action for the given state (abstract).

        Note: the concrete agents use the richer signature
        ``select_action(state, valid_actions, obs)``; see
        :class:`DiscreteActionRLAgent` and :class:`ContinuousStateDiscreteActionAgent`.
        """

        pass

    @abstractmethod
    def update(self, state, action, reward, next_state, next_action):
        """Update the agent's knowledge from a transition (abstract).

        Concrete signatures (see subclasses): ``update(state, last_state,
        last_action, current_reward, next_state, next_action=None)``.
        """

        pass

    def make_agent(agent_info):
        """Factory: build an agent from a config dict.

        Parameters
        ----------
        agent_info : dict
            Config dict with keys:

            - ``'type'`` : str -- agent type, must be a key of ``AGENT_REGISTRY``
              (``'q_learning'``, ``'sarsa'``, ``'ddqn'``).
            - ``'actions'`` : Dict[str, List[Any]] -- per-component list of allowed
              action values [-].
            - ``'config info'`` : dict -- keyword arguments for the agent
              constructor (e.g. ``'epsilon'`` [-], ``'decay'`` [h], ``'alpha'`` [-],
              ``'gamma'`` [-], ``'min_epsilon'`` [-], ``'exploration_policy'``;
              for DDQN also ``'state_dim'`` [-], ``'hidden_layers'``, ``'buffer_size'`` [-],
              ``'batch_size'`` [-], ``'target_update_freq'`` [-], ``'tau'`` [-]).

        Returns
        -------
        RLAgent
            The instantiated agent.

        Raises
        ------
        ValueError
            If ``'type'`` is not in ``AGENT_REGISTRY``.
        """

        agent_type = agent_info['type']
        agent_actions = agent_info['actions']
        agent_config_info = agent_info['config info']
        try:
            return AGENT_REGISTRY[agent_type](agent_actions, **agent_config_info)
        except KeyError:
            raise ValueError(f"Unknown agent type: {agent_type}")






class DiscreteActionRLAgent(RLAgent):
    """Base class for tabular agents with a discrete action space and a Q-table.

    The action space is the Cartesian product of the per-component action lists:
    ``action_space`` maps an integer index to a ``{component: value}`` dict, and
    ``q_table`` maps a discrete state tuple to a numpy array of Q-values, one per
    action index. Exploration is epsilon-greedy: with probability ``epsilon`` an
    action is drawn via the ``exploration_policy``, otherwise the greedy action is
    taken (ties broken randomly). ``epsilon`` decays exponentially with the
    simulation time (see ``update``).
    """

    def __init__(self, actions: Dict[str, List[Any]], alpha: float, gamma: float, epsilon: float, decay: float, min_epsilon: float, exploration_policy: ExplorationPolicy | None = None):
        """
        Parameters
        ----------
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values for that
            component [-]. Each value must be a list, else ``ValueError`` is raised.
        alpha : float
            Learning rate [-], in [0, 1].
        gamma : float
            Discount factor [-], in [0, 1].
        epsilon : float
            Initial exploration probability [-], in [0, 1].
        decay : float
            Characteristic time of the exponential decay of ``epsilon`` [h]:
            ``epsilon(t) = min_epsilon + (epsilon_0 - min_epsilon) * exp(-(t/3600)/decay)``
            with ``t`` the simulation time in [s]. If falsy (None or 0), the decay is
            disabled and ``epsilon`` stays constant.
        min_epsilon : float
            Lower bound of ``epsilon`` during the decay [-].
        exploration_policy : ExplorationPolicy, optional
            Policy used to draw an action during exploration, called as
            ``select_action(state, valid_actions, obs)``. If None, a uniformly random
            valid action is chosen. Defaults to None.
        """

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
        """Epsilon-greedy action selection.

        With probability ``epsilon`` the action is drawn with the
        ``exploration_policy`` (exploration); otherwise the greedy action (highest
        Q-value among the valid ones) is returned.

        Parameters
        ----------
        state : tuple
            Discrete RL state (Q-table key).
        valid_actions : list of int
            Indices of the currently valid actions [-].
        obs : dict
            Current observations, in internal units (passed to the exploration policy).

        Returns
        -------
        idx : int
            Index of the chosen action in ``action_space`` [-].
        action : dict
            The chosen action, ``{component: value}``.
        """

        if self.rng.random() < self.epsilon:
            idx = int(self.exploration_policy.select_action(state, valid_actions, obs))
            return idx, self.action_space[idx]
        else:
            return self.greedy_action(state, valid_actions)

    def greedy_action(self, state, valid_actions=None):
        """Return ``(idx, action)`` with the highest Q-value among ``valid_actions``.

        Ties are broken randomly. If ``valid_actions`` is None, all actions are
        considered.
        """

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
        """Decay ``epsilon`` based on the simulation time.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; ``state.time`` in [s] is converted to [h]
            internally for the exponential decay.
        """

        if self.decay:
            self.epsilon = self.min_epsilon + (self.epsilon_0 - self.min_epsilon) * np.exp(-(state.time/3600) / self.decay)

    def activate_visited_states_tracker(self):
        """Activate the ``visited_states`` counter (one entry per state/action pair)."""

        self.visited_states = defaultdict(lambda: np.zeros(len(self.action_space)))

    def get_agent_data(self):
        """Return the Q-table as a pandas DataFrame.

        Rows are indexed by the discrete state tuples; columns are
        ``'Q-value {component}: {value}'`` per action entry, plus
        ``'Visits to {component}: {value}'`` columns if the visited-states tracker
        is active.

        Returns
        -------
        pd.DataFrame
            The Q-table (and visit counts, if tracked), sorted by state.
        """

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
    """Tabular off-policy Q-learning agent.

    Update rule: ``Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))``;
    ``next_action`` is not needed (off-policy).
    """


    def __init__(self, actions, exploration_policy: ExplorationPolicy | None = None, alpha: float = 0.1, gamma: float = 0.99, epsilon : float = 0.1, decay: float | None = None, min_epsilon: float = 0.0):
        """
        Parameters
        ----------
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values [-].
        exploration_policy : ExplorationPolicy, optional
            Policy used during exploration, called as
            ``select_action(state, valid_actions, obs)``. Defaults to None
            (uniformly random valid action).
        alpha : float, optional
            Learning rate [-]. Defaults to 0.1.
        gamma : float, optional
            Discount factor [-]. Defaults to 0.99.
        epsilon : float, optional
            Initial exploration probability [-]. Defaults to 0.1.
        decay : float, optional
            Characteristic time of the exponential epsilon decay [h]; None disables
            the decay. Defaults to None.
        min_epsilon : float, optional
            Lower bound of epsilon [-]. Defaults to 0.0.
        """

        super().__init__(actions, alpha, gamma, epsilon, decay, min_epsilon, exploration_policy)

    def update(self, state, last_state, last_action, current_reward, next_state, next_action=None):
        """Perform one Q-learning update and decay epsilon.

        TD target: ``r + gamma * max_a' Q(next_state, a')`` (off-policy,
        ``next_action`` is ignored). Also increments the visited-state counter if
        active and calls ``exploration_policy.update()``.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in [s], used for the epsilon
            decay).
        last_state : tuple
            Discrete state at the previous step (Q-table key).
        last_action : dict
            Action taken at the previous step, ``{component: value}``.
        current_reward : float
            Reward observed after taking ``last_action`` [-].
        next_state : tuple
            Discrete state at the current step (Q-table key).
        next_action : dict, optional
            Not used by Q-learning. Defaults to None.
        """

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
    """Tabular on-policy SARSA agent.

    Update rule: ``Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a))`` where ``a'``
    is the actually selected next action (``next_action`` is required).
    """

    def __init__(self, actions, exploration_policy: ExplorationPolicy, alpha=0.1, gamma=0.9):
        """
        Parameters
        ----------
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values [-].
        exploration_policy : ExplorationPolicy
            Policy used during exploration.
        alpha : float, optional
            Learning rate [-]. Defaults to 0.1.
        gamma : float, optional
            Discount factor [-]. Defaults to 0.9.

        Note
        ----
        The ``super().__init__`` call in this constructor passes its arguments
        positionally in an order that does not match
        :class:`DiscreteActionRLAgent.__init__`, so instantiating
        :class:`SARSAAgent` directly currently raises a ``TypeError``.
        """

        super().__init__(actions, exploration_policy, alpha, gamma)
    
    def update(self, state, last_state, last_action, current_reward, next_state, next_action):
        """Perform one SARSA update and decay epsilon.

        TD target: ``r + gamma * Q(next_state, next_action)`` (on-policy:
        ``next_action`` must be the action actually selected for ``next_state``).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in [s]).
        last_state : tuple
            Discrete state at the previous step (Q-table key).
        last_action : dict
            Action taken at the previous step, ``{component: value}``.
        current_reward : float
            Reward observed after taking ``last_action`` [-].
        next_state : tuple
            Discrete state at the current step (Q-table key).
        next_action : dict
            Action selected for ``next_state`` (required by SARSA).
        """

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
    Subclasses must implement the state-dependent value estimation
    (``greedy_action``) and the learning update (``update``).
    """

    def __init__(self, actions: Dict[str, List[Any]], alpha: float, gamma: float,
                 epsilon: float, decay: float | None, min_epsilon: float,
                 exploration_policy: ExplorationPolicy | None = None):
        """
        Parameters
        ----------
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values [-].
        alpha : float
            Learning rate [-], in [0, 1].
        gamma : float
            Discount factor [-], in [0, 1].
        epsilon : float
            Initial exploration probability [-], in [0, 1].
        decay : float
            Characteristic time of the exponential epsilon decay [h]; if falsy
            (None or 0), the decay is disabled. See ``update_epsilon``.
        min_epsilon : float
            Lower bound of ``epsilon`` during the decay [-].
        exploration_policy : ExplorationPolicy, optional
            Policy used to draw an action during exploration, called as
            ``select_action(state, valid_actions, obs)``. If None, a uniformly random
            valid action is chosen. Defaults to None.
        """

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
        """Build ``self.action_space``: dict mapping an index to a ``{component: value}``
        dict (Cartesian product of the per-component action lists)."""

        for comp, values in self.actions.items():
            if not isinstance(values, list):
                raise ValueError(f"Actions for {comp} must be a list")
        keys = list(self.actions.keys())
        values = list(self.actions.values())
        combinations = product(*values)
        self.action_space = {i: dict(zip(keys, combo)) for i, combo in enumerate(combinations)}

    def map_to_action_space(self, valid_actions):
        """Map per-component valid action lists to action-space indices.

        Parameters
        ----------
        valid_actions : dict
            Mapping of component name to the list of currently valid action values [-].

        Returns
        -------
        list of int
            Indices in ``self.action_space`` whose component values are all within
            ``valid_actions``.
        """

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

        Parameters
        ----------
        state : np.ndarray
            Continuous state vector, in internal units.
        valid_actions : list of int
            Indices of the currently valid actions in the action space [-].
        obs : dict
            Current observations, in internal units (passed to the exploration policy).

        Returns
        -------
        idx : int
            Index of the chosen action in ``action_space`` [-].
        action : dict
            The chosen action, ``{component: value}``.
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
        """Decay ``epsilon`` exponentially with the simulation time.

        ``epsilon(t) = min_epsilon + (epsilon_0 - min_epsilon) * exp(-(t/3600)/decay)``
        with ``t`` in [s] and ``decay`` in [h]; disabled if ``decay`` is falsy.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; ``state.time`` in [s].
        """

        if self.decay:
            self.epsilon = self.min_epsilon + (self.epsilon_0 - self.min_epsilon) * np.exp(-(state.time / 3600) / self.decay)

    @abstractmethod
    def update(self, state, last_state, last_action, current_reward, next_state, next_action=None):
        """Abstract learning update; subclasses implement the TD update.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in [s]).
        last_state : np.ndarray
            Continuous state vector at the previous step.
        last_action : dict
            Action taken at the previous step, ``{component: value}``.
        current_reward : float
            Reward observed after taking ``last_action`` [-].
        next_state : np.ndarray
            Continuous state vector at the current step.
        next_action : dict, optional
            Action selected for ``next_state`` (needed by on-policy algorithms).
            Defaults to None.
        """
        raise NotImplementedError

    def activate_visited_states_tracker(self):
        """No-op for continuous-state agents (visited discrete states are not tracked)."""

        pass  # Continuous-state agents do not track visited discrete states

    def get_agent_data(self):
        """Return an empty DataFrame (continuous-state agents keep no Q-table)."""

        return pd.DataFrame()


class _DQNNetwork(nn.Module):
    """Simple fully-connected Q-network.

    Maps a state vector to one Q-value per action: a sequence of
    ``nn.Linear`` + ``nn.ReLU`` hidden layers followed by a linear output layer.
    """

    def __init__(self, state_dim: int, n_actions: int, hidden_layers: List[int] | None = None):
        """
        Parameters
        ----------
        state_dim : int
            Size of the input state vector [-].
        n_actions : int
            Number of discrete actions, i.e. size of the output Q-value vector [-].
        hidden_layers : List[int], optional
            Number of units of each hidden layer [-]. Defaults to None, which uses
            [64, 64].
        """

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
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Batch of state vectors, shape ``(batch_size, state_dim)``.

        Returns
        -------
        torch.Tensor
            Q-values for each action, shape ``(batch_size, n_actions)``.
        """

        return self.net(x)


class DoubleDeepQLearningAgent(ContinuousStateDiscreteActionAgent):
    """Double Deep Q-Network (DDQN) agent.

    Uses two neural networks -- an *online* network for action selection and a
    *target* network for bootstrapped value estimation -- to mitigate the
    overestimation bias of vanilla DQN. Experience is stored in a replay buffer
    and learning happens on random minibatches.

    TD target: ``r + gamma * Q_target(s', argmax_a Q_online(s', a))``.

    Reference: van Hasselt, Guez & Silver (2016), "Deep Reinforcement Learning
    with Double Q-learning", AAAI.

    Requires PyTorch (raises ``ImportError`` at construction if it is not
    installed).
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
        """
        Parameters
        ----------
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values [-]; the
            action space is their Cartesian product.
        state_dim : int
            Dimension of the continuous state vector [-]; must match the length of
            the vector produced by the controller's ``preprocess_state``.
        exploration_policy : ExplorationPolicy, optional
            Policy used during exploration. Defaults to None (uniformly random
            valid action).
        alpha : float, optional
            Learning rate of the Adam optimizer [-]. Defaults to 1e-3.
        gamma : float, optional
            Discount factor [-]. Defaults to 0.99.
        epsilon : float, optional
            Initial exploration probability [-]. Defaults to 0.1.
        decay : float, optional
            Characteristic time of the exponential epsilon decay [h]; None disables
            the decay. Defaults to None.
        min_epsilon : float, optional
            Lower bound of epsilon [-]. Defaults to 0.0.
        hidden_layers : List[int], optional
            Units per hidden layer of both networks [-]. Defaults to None, which
            uses [64, 64].
        buffer_size : int, optional
            Maximum number of transitions kept in the replay buffer [-]. Defaults
            to 10000.
        batch_size : int, optional
            Minibatch size sampled from the replay buffer at each learning step [-].
            Learning starts only once the buffer holds at least ``batch_size``
            transitions. Defaults to 32.
        target_update_freq : int, optional
            Period of the target-network update, in learning steps [-]. Defaults
            to 100.
        tau : float, optional
            Soft-update coefficient [-] in [0, 1]; ``tau = 1.0`` (the default) means
            a hard copy of the online weights into the target network.

        Raises
        ------
        ImportError
            If PyTorch is not installed.
        """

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
        """Convert a state (array-like) to a float32 tensor; 1D input becomes shape ``(1, state_dim)``."""

        arr = np.asarray(state, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return torch.from_numpy(arr)

    def greedy_action(self, state, valid_actions=None):
        """Return ``(idx, action)`` with the highest online-net Q-value among the valid actions.

        Parameters
        ----------
        state : np.ndarray
            Continuous state vector.
        valid_actions : list of int, optional
            Valid action indices [-]; if None, all actions are considered.

        Returns
        -------
        idx : int
            Index in ``action_space`` [-].
        action : dict
            The chosen action, ``{component: value}``.
        """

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
        """Return the action-space index of ``action_dict``.

        Raises
        ------
        ValueError
            If ``action_dict`` is not in the action space.
        """

        for k, v in self.action_space.items():
            if v == action_dict:
                return k
        raise ValueError(f"Action {action_dict} not found in action space")

    def update(self, state: SimulationState, last_state, last_action,
               current_reward, next_state, next_action=None):
        """Store the transition in the replay buffer and perform a DDQN learning step.

        The TD target is ``r + gamma * Q_target(next_state, argmax_a Q_online(next_state, a))``
        (Double DQN). Learning starts once the buffer holds at least ``batch_size``
        transitions; the target network is updated every ``target_update_freq``
        learning steps (hard copy if ``tau >= 1``, soft update otherwise).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in [s], used for the epsilon
            decay).
        last_state : np.ndarray
            Continuous state vector at the previous step.
        last_action : dict
            Action taken at the previous step, ``{component: value}``.
        current_reward : float
            Reward observed after taking ``last_action`` [-].
        next_state : np.ndarray
            Continuous state vector at the current step.
        next_action : dict, optional
            Not used (off-policy). Defaults to None.
        """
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


# Registry of the available agent types, keyed by the 'type' string used in the
# agent config dicts, e.g. {'type': 'q_learning', 'actions': {...}, 'config info': {...}}.
AGENT_REGISTRY = {
    "q_learning": QLearningAgent,
    "sarsa": SARSAAgent,
    "ddqn": DoubleDeepQLearningAgent,
}



