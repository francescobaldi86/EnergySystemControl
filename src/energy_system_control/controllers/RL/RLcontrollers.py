"""Reinforcement-learning controllers.

Controllers in this module drive one or more controlled components by choosing,
at each simulation step, a discrete action (e.g. on/off) for each of them. At
every step the controller reads its sensors (``obs``) and predictors
(``predictions``), computes a reward, lets the agent update its knowledge and
select a new action, and can enforce optional minimum switching times.

- :class:`ValidStatesFunction` -- maps an observed variable to the valid actions per component.
- :class:`RLController` -- abstract base controller (agent/reward/policy wiring).
- :class:`RLControllerTabular` -- base for tabular agents (discretized state tuple as Q-table key).
- :class:`QLearningController` -- tabular Q-learning controller (off-policy).
- :class:`SARSAController` -- tabular SARSA controller (on-policy).
- :class:`RLControllerContinuous` -- base for continuous-state agents (raw state vector).
- :class:`DoubleDeepQLearningController` -- Double DQN controller (requires PyTorch).

Observation and prediction values use the internal units of the package
(temperatures `K`, powers `kW`); simulation times are in `s`. The ``sensors`` and
``predictors`` dicts map a *variable name* (used as key in ``obs`` /
``predictions``, in the state-discretizer config, in the valid-states function
and in the bias function) to the name of the sensor / predictor in the
environment.
"""
from abc import abstractmethod
from typing import Any, Dict, Literal, List, Tuple
import numpy as np
from numpy import sin, cos, pi
from energy_system_control.controllers.base import Controller  # or move Controller to core/model.py
from energy_system_control.core.base_classes import InitContext
from energy_system_control.controllers.RL.reward_functions import RewardFunction
from energy_system_control.controllers.RL.agents import RLAgent, DoubleDeepQLearningAgent
from energy_system_control.controllers.RL.exploration_policies import ExplorationPolicy
from energy_system_control.controllers.RL.discretizers import StateDiscretizer, Discretizer
from energy_system_control.sim.state import SimulationState

# Agent type strings accepted in the 'type' key of agent config dicts and by RLController.from_config.
RLType = Literal["q_learning", "sarsa", "dqn", "deep_sarsa", "ddqn"]

class ValidStatesFunction():
    """Map the current value of one observation to the valid actions per component.

    The config defines half-open intervals ``(lower, upper]`` of the observed
    variable; depending on which interval the current value falls into, a
    different set of valid actions is returned. Used by the controller to restrict
    the agent's action space (e.g. force the heat pump on when the tank is cold).
    """

    
    def __init__(self, control_variable: str, config_info: Dict[Tuple, Dict]):
        """
        Parameters
        ----------
        control_variable : str
            Key of the controller's ``obs`` dict (i.e. a key of its ``sensors`` dict)
            whose value is compared against the interval bounds.
        config_info : Dict[Tuple, Dict]
            Mapping of ``(lower, upper]`` bounds of the observed value -- in the unit
            of that observation, e.g. `K` for a temperature -- to a dict
            ``{component_name: [valid action values]}`` `-`. An interval matches when
            ``lower < value <= upper``.

        Raises
        ------
        KeyError
            If an interval is not a list/tuple of length 2.
        ValueError
            If the valid actions of an interval are not a dict.
        """

        self.control_variable = control_variable
        self.info = config_info
        for bounds, valid_actions in self.info.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 :
                raise KeyError(f'Config information about the RL exploration policy for interval {bounds} is not correct.')
            if not isinstance(valid_actions, dict):
                raise ValueError(f'The valid actions provided for the interval {bounds} are not correct. Provided values are {valid_actions}')
    
    def get_valid_states(self, obs):
        """Return the valid actions for the current observation values.

        Parameters
        ----------
        obs : dict
            Current observations in internal units; ``obs[self.control_variable]``
            (e.g. a temperature in `K`) selects the interval.

        Returns
        -------
        dict
            ``{component_name: [valid action values]}`` for the matching interval.

        Raises
        ------
        ValueError
            If the observed value is not in any configured interval.
        """

        value = obs[self.control_variable]
        for bounds, valid_actions in self.info.items():
            if value > bounds[0] and value <= bounds[1]:
                return {k: v for k, v in valid_actions.items()}
                # return valid_actions
        raise ValueError(f'The value {value} is not in any of the intervals provided in the config information.')
    
    def __call__(self, state):
        """Alias for :meth:`get_valid_states` (makes the object callable)."""

        return self.get_valid_states(state)


class RLController(Controller):
    """Abstract base class for reinforcement-learning controllers.

    At each step the controller (i) reads sensors and predictors, (ii) computes the
    reward from the current :class:`SimulationState`, (iii) calls
    ``run_and_update_agent``, which updates the agent and selects the next action,
    and (iv) applies the optional minimum-switching-time constraints. The selected
    action is a dict ``{component_name: action_value}``.

    The ``sensors`` and ``predictors`` dicts map a *variable name* to the name of
    the sensor / predictor in the environment; the variable name is the key used in
    ``self.obs`` / ``self.predictions`` and in the configs of the state discretizer,
    the valid-states function and the exploration policy's bias function.
    Observation values use internal units (temperatures `K`, powers `kW`).
    """

    def __init__(
        self,
        name,
        controlled_components,
        sensors: Dict[str, str],
        agent: RLAgent | Dict,
        reward_function: RewardFunction | Dict,
        exploration_policy: ExplorationPolicy | Dict = {'type': 'epsilon-greedy', 'config_info': {}},
        valid_states_function: ValidStatesFunction | Dict | None =  None,
        predictors: Dict[str, str] = {},
        prediction_horizon: int = 1
    ):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        controlled_components : list of str
            Names of the controlled components.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name; the variable name is
            the key used in ``self.obs`` and in the other config dicts.
        agent : RLAgent or dict
            Either an agent instance or a config dict with keys ``'type'`` (see
            ``RLType``), ``'actions'`` (Dict[str, List[Any]]) and ``'config info'``
            (dict of agent constructor kwargs). Note: the exploration policy is
            injected into ``agent['config info']``, so in practice a dict must be
            passed.
        reward_function : RewardFunction or dict
            A reward function instance, or a config dict interpreted by
            :meth:`RewardFunction.make_reward` (keys ``'type'``, optional ``'kwargs'``
            or ``'components'``).
        exploration_policy : ExplorationPolicy or dict, optional
            An exploration policy instance or a config dict ``{'type': ..., 'config info': ...}``
            (see :meth:`ExplorationPolicy.make_exploration_policy`). It is injected
            into the agent's ``'config info'`` under ``'exploration_policy'``.
            Defaults to ``{'type': 'epsilon-greedy', 'config_info': {}}``.
        valid_states_function : ValidStatesFunction or dict or None, optional
            Restricts the valid actions based on an observed variable; a dict
            ``{'control variable': str, 'config info': Dict[Tuple, Dict]}`` is
            converted to a :class:`ValidStatesFunction`. If None (or empty), all
            agent actions are always valid. Defaults to None.
        predictors : Dict[str, str], optional
            Mapping of prediction variable name to predictor name; the predictions are
            appended to the state given to the agent. Defaults to {}.
        prediction_horizon : int, optional
            Prediction horizon `-`, stored as ``self.horizon``. Defaults to 1.
        """

        super().__init__(name, controlled_components, sensors, predictors=predictors)
        self.reward_function = reward_function if isinstance(reward_function, RewardFunction) else RewardFunction.make_reward(reward_function)
        if valid_states_function:
            self.valid_states_function = valid_states_function if isinstance(valid_states_function, ValidStatesFunction) else ValidStatesFunction(valid_states_function['control variable'], valid_states_function['config info'])
        else:
            self.valid_states_function = lambda x: self.agent.actions
        agent['config info']['exploration_policy'] = exploration_policy if isinstance(exploration_policy, ExplorationPolicy) else ExplorationPolicy.make_exploration_policy(exploration_policy)
        self.agent = agent
        self.horizon = prediction_horizon

    def initialize(self, ctx: InitContext):
        """Initialize the controller and, if needed, build the agent from its config dict.

        Parameters
        ----------
        ctx : InitContext
            Initialization context with the environment (components, sensors,
            predictors, controllers).
        """

        super().initialize(ctx)
        self.last_state = None
        self.last_action = None
        # Initialize agent if needed
        if not isinstance(self.agent, RLAgent):
            self.agent = RLAgent.make_agent(self.agent)
        # Initialize reward function if needed
        self.reward_function.initialize(ctx)
    
    def preprocess_state(self) -> List[float]:
        """Build the state given to the agent: sensor measurements followed by predictions.

        Returns
        -------
        list of float
            ``list(self.obs.values()) + list(self.predictions.values())``, in internal
            units (temperatures `K`, powers `kW`).
        """

        # Transforms the state and prediction in a numpy array or similar structure that can be fed to the agent
        sensor_measurements = list(self.obs.values()) 
        predictions = list(self.predictions.values())
        return sensor_measurements + predictions

    @abstractmethod
    def run_and_update_agent(state, RL_state, reward):
        """Run the agent and update it with the new state (abstract).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        RL_state
            State representation fed to the agent (discrete tuple or continuous vector).
        reward : float
            Reward computed for the current step `-`.

        Returns
        -------
        idx : int
            Index of the selected action in the agent's action space `-`.
        action : dict
            The selected action ``{component: value}``.
        """
        raise NotImplementedError
        
    @classmethod
    def from_config(
        cls,
        name,
        controlled_components,
        sensors,
        agent_type: RLType,
        agent_kwargs: dict,
        reward_function,
    ):
        """Build a controller from config-like arguments.

        Note: the agent is built with ``RLAgent.make_agent(agent_type, **agent_kwargs)``,
        but ``make_agent`` expects a single config dict as its first argument, so
        this classmethod only works if the arguments match that calling convention.

        Parameters
        ----------
        name : str
            Name of the controller.
        controlled_components : list of str
            Names of the controlled components.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name.
        agent_type : RLType
            Agent type string (see ``RLType``).
        agent_kwargs : dict
            Keyword arguments for the agent.
        reward_function : RewardFunction or dict
            Reward function instance or config dict.

        Returns
        -------
        RLController
            The instantiated controller.
        """

        agent = RLAgent.make_agent(agent_type, **agent_kwargs)

        return cls(
            name=name,
            controlled_components=controlled_components,
            sensors=sensors,
            agent=agent,
            reward_function=reward_function,
        )
    

class RLControllerTabular(RLController):
    """Base class for RL controllers with tabular agents (discretized state).

    The state given to the agent is the discrete tuple produced by the
    ``state_discretizer`` from ``obs`` and ``predictions`` (plus optional time
    features), used as Q-table key. Optional minimum switching times restrict how
    often each component may change its action.
    """

    def __init__(self,
                name: str,
                agent: RLAgent | Dict,
                sensors: Dict[str, str],
                predictors: Dict[str, str],
                actions: Dict[str, List[Any]],
                reward_function: RewardFunction | Dict, 
                exploration_policy: ExplorationPolicy | Dict,
                valid_states_function: ValidStatesFunction | Dict,
                state_discretizer: StateDiscretizer | Dict,
                include_hour_of_day: bool = False,
                include_day_of_the_year: bool = False,
                minimum_time_between_state_switches_h: Dict[str, float] | None = None,
                include_time_between_state_switches: bool = False,
                keep_track_of_visited_states: bool = False,
                ):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        agent : RLAgent or dict
            Agent instance or config dict (keys ``'type'``, ``'config info'``); the
            ``actions`` dict is injected into it under ``'actions'``.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name; the variable names
            must match the keys of the ``state_discretizer`` config.
        predictors : Dict[str, str]
            Mapping of prediction variable name to predictor name; the variable names
            must match the keys of the ``state_discretizer`` config.
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values `-`; its
            keys define the controlled components.
        reward_function : RewardFunction or dict
            Reward function instance or config dict (see
            :meth:`RewardFunction.make_reward`).
        exploration_policy : ExplorationPolicy or dict
            Exploration policy instance or config dict (see
            :meth:`ExplorationPolicy.make_exploration_policy`).
        valid_states_function : ValidStatesFunction or dict
            Valid-states function instance or config dict ``{'control variable': str,
            'config info': Dict[Tuple, Dict]}``.
        state_discretizer : StateDiscretizer or dict
            Discretizer instance, or config dict mapping variable name to
            ``{"min": ..., "max": ..., "bins": ..., "temporal": optional}``; min/max
            are in the unit of the variable (`K`, `kW`, `-`).
        include_hour_of_day : bool, optional
            If True, add sin/cos of the hour of day (dimensionless `-`, computed from
            ``state.time`` `s`) to the discretized state. Defaults to False.
        include_day_of_the_year : bool, optional
            If True, add sin/cos of the day of the year `-` to the discretized state.
            Defaults to False.
        minimum_time_between_state_switches_h : Dict[str, float], optional
            Minimum time between two action switches of each component `h`, converted
            internally to seconds (multiplied by 3600). If None, no constraint is
            applied. Defaults to None.
        include_time_between_state_switches : bool, optional
            If True (and minimum switching times are set), add the time since the last
            switch `s` and the current mode `-` of each constrained component to the
            discretized state. Defaults to False.
        keep_track_of_visited_states : bool, optional
            If True, activate the agent's visited-state counter. Defaults to False.
        """

        controlled_components = list(actions.keys())
        self.state_discretizer = state_discretizer if isinstance(state_discretizer, StateDiscretizer) else StateDiscretizer(state_discretizer)
        if isinstance(agent, dict):
            agent['actions'] = actions
        self.minimum_time_between_state_switches = {k: v * 3600 for k, v in minimum_time_between_state_switches_h.items()} if minimum_time_between_state_switches_h is not None else None
        self.include_hour_of_day = include_hour_of_day
        self.include_day_of_the_year = include_day_of_the_year
        self.include_time_between_state_switches = include_time_between_state_switches
        self.keep_track_of_visited_states = keep_track_of_visited_states
        super().__init__(name = name, controlled_components=controlled_components, sensors=sensors, agent = agent, predictors=predictors, reward_function=reward_function, exploration_policy = exploration_policy, valid_states_function=valid_states_function)
        
    def initialize(self, ctx):
        """Initialize the controller; add the time-feature discretizers if enabled.

        Parameters
        ----------
        ctx : InitContext
            Initialization context.
        """

        super().initialize(ctx)
        if self.minimum_time_between_state_switches is not None:
            self.last_switch_time = {k: -3600 for k in self.controlled_component_names if k in self.minimum_time_between_state_switches.keys()}
            self.current_mode = {k: 0 for k in self.controlled_component_names if k in self.minimum_time_between_state_switches.keys()}
            if self.include_time_between_state_switches:
                for component_name in self.minimum_time_between_state_switches.keys():
                    self.state_discretizer.discretizers[f'Time_since_last_switch_{component_name}'] = Discretizer(
                        vmin = 0.0,
                        vmax = self.minimum_time_between_state_switches[component_name] + 3600,
                        n_bins = 10
                    )
        if self.include_hour_of_day:
            self.state_discretizer.discretizers[f'Hour of day (sin)'] = Discretizer(vmin = -1.0, vmax = 1.0, n_bins = 10)
            self.state_discretizer.discretizers[f'Hour of day (cos)'] = Discretizer(vmin = -1.0, vmax = 1.0, n_bins = 10)
        if self.include_day_of_the_year:
            self.state_discretizer.discretizers[f'Day of year (sin)'] = Discretizer(vmin = -1.0, vmax = 1.0, n_bins = 10)
            self.state_discretizer.discretizers[f'Day of year (cos)'] = Discretizer(vmin = -1.0, vmax = 1.0, n_bins = 10)
        if self.keep_track_of_visited_states:
            self.agent.activate_visited_states_tracker()  # Activates the state tracker

    def preprocess_state(self, state: SimulationState):
        """Build the discrete RL state tuple.

        Adds the optional time features (time since last switch `s` and current mode
        `-` per constrained component, sin/cos of the hour of day and of the day of
        the year `-`) to ``self.obs``, then applies the ``state_discretizer`` to
        ``obs`` and ``predictions``.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).

        Returns
        -------
        tuple
            Discrete state tuple (bin indices), used as Q-table key.
        """

        if self.include_time_between_state_switches:
            for component, last_switch_time in self.last_switch_time.items():
                self.obs[f'Time_since_last_switch_{component}'] = state.time - last_switch_time
                self.obs[f'Current mode_{component}'] = int(self.current_mode[component])
        if self.include_hour_of_day:
            self.obs[f'Hour of day (sin)'] = sin(2 * pi * state.time / 86400)
            self.obs[f'Hour of day (cos)'] = cos(2 * pi * state.time / 86400)
        if self.include_day_of_the_year:
            self.obs[f'Day of year (sin)'] = sin(2 * pi * state.time / (365*86400))
            self.obs[f'Day of year (cos)'] = cos(2 * pi * state.time / (365*86400))
        return self.state_discretizer.transform(obs = self.obs, predictions=self.predictions)
    
    def update_switch_state(self, action, current_time):
        """Record a switch of the component actions, if minimum switching times are set.

        Parameters
        ----------
        action : dict
            The action just selected, ``{component: value}``.
        current_time : float
            Current simulation time `s`.
        """

        if self.minimum_time_between_state_switches is not None:
            for component_name, action in action.items():
                if action != self.current_mode[component_name]:
                    self.current_mode[component_name] = action
                    self.last_switch_time[component_name] = current_time

    def get_valid_states_based_on_minimum_switch_time(self, state: SimulationState, valid_actions):
        """Restrict the valid actions of components whose minimum switch time has not elapsed.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        valid_actions : dict
            Currently valid actions, ``{component: [values]}``.

        Returns
        -------
        dict
            ``valid_actions`` with the constrained components limited to their current
            mode while ``time_since_last_switch < minimum_time_between_state_switches`` `s`.
        """

        if self.minimum_time_between_state_switches is not None:
            for component, minimum_switch_time in self.minimum_time_between_state_switches.items():
                time_since_last_switch = state.time - self.last_switch_time[component]
                if time_since_last_switch < minimum_switch_time:
                    valid_actions[component] = [self.current_mode[component]]
        return valid_actions
    
    def _compute_action(self, state: SimulationState):
        """Compute the action for the current step: preprocess the state, compute the
        reward, and run/update the agent.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).

        Returns
        -------
        dict
            The selected action ``{component: value}``.
        """

        RL_state = self.preprocess_state(state)
        reward = self.reward_function.compute(state)
        idx, action = self.run_and_update_agent(state, RL_state, reward)
        self.update_switch_state(action, state.time)
        self.last_state = RL_state
        self.previous_action = action
        if state.time > 3600*24*50:
            pass
        return action


    def select_action(self, state: SimulationState, RL_state: tuple):
        """Select an action for the discretized state, respecting the valid-states
        function and the minimum-switching-time constraints.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        RL_state : tuple
            Discretized state at the current step.

        Returns
        -------
        idx : int
            Index of the selected action in the agent's action space `-`.
        action : dict
            The selected action ``{component: value}``.
        """

        valid_actions_temp = self.valid_states_function(self.obs)
        valid_actions_temp = self.get_valid_states_based_on_minimum_switch_time(state, valid_actions_temp)
        valid_actions = self.agent.map_to_action_space(valid_actions_temp)
        idx, action = self.agent.select_action(RL_state, valid_actions, self.obs)
        return idx, action



class QLearningController(RLControllerTabular):
    """Tabular Q-learning controller (off-policy).

    Builds a ``'q_learning'`` agent from ``agent_config_info``; at each step the
    agent is updated with the previous transition (``next_action=None``) and then
    selects the new action.
    """

    def __init__(self,
                name: str,
                sensors: Dict[str, str],
                actions: Dict[str, List[Any]],
                reward_function: RewardFunction | Dict, 
                state_discretizer: StateDiscretizer | Dict,
                exploration_policy: ExplorationPolicy | Dict = {},
                valid_states_function: ValidStatesFunction | Dict = {},
                include_hour_of_day: bool = False,
                include_day_of_the_year: bool = False,
                include_time_between_state_switches: bool = False,
                agent_config_info: Dict = {},
                minimum_time_between_state_switches_h: Dict[str, float] | None = None,
                predictors: Dict[str, str] = {},
                keep_track_of_visited_states: bool = False,):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name; the names must match
            the keys of the ``state_discretizer`` config.
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values `-`; the
            keys define the controlled components.
        reward_function : RewardFunction or dict
            Reward function instance or config dict (see :meth:`RewardFunction.make_reward`).
        state_discretizer : StateDiscretizer or dict
            Discretizer instance, or config dict ``{variable: {"min", "max", "bins",
            "temporal"?}}``; min/max are in the unit of the variable (`K`, `kW`, `-`).
        exploration_policy : ExplorationPolicy or dict, optional
            Policy instance or config dict ``{'type': 'epsilon-greedy', 'config info': {...}}``.
            Note: the default ``{}`` has no ``'type'`` key and is rejected by
            ``make_exploration_policy`` (KeyError), so an explicit policy dict must be
            passed in practice. Defaults to {}.
        valid_states_function : ValidStatesFunction or dict, optional
            Instance or config dict ``{'control variable': str, 'config info': ...}``;
            if empty/None, all actions are valid. Defaults to {}.
        include_hour_of_day : bool, optional
            Add sin/cos of the hour of day to the state `-`. Defaults to False.
        include_day_of_the_year : bool, optional
            Add sin/cos of the day of the year to the state `-`. Defaults to False.
        include_time_between_state_switches : bool, optional
            Add the time since the last switch `s` and the current mode `-` per
            constrained component to the state. Defaults to False.
        agent_config_info : Dict, optional
            Keyword arguments for :class:`QLearningAgent`, e.g. ``'epsilon'`` `-`,
            ``'decay'`` `h` or None, ``'alpha'`` `-`, ``'gamma'`` `-`, ``'min_epsilon'`` `-`.
            Defaults to {} (the agent defaults are used).
        minimum_time_between_state_switches_h : Dict[str, float], optional
            Minimum time between action switches per component `h`, converted to `s`
            internally (multiplied by 3600). Defaults to None.
        predictors : Dict[str, str], optional
            Mapping of prediction variable name to predictor name. Defaults to {}.
        keep_track_of_visited_states : bool, optional
            Activate the agent's visited-state counter. Defaults to False.
        """

        super().__init__(name = name, 
                         agent = {'type': "q_learning", 'config info': agent_config_info},
                         sensors=sensors, 
                         predictors=predictors, 
                         actions=actions, 
                         reward_function=reward_function, 
                         exploration_policy=exploration_policy,
                         valid_states_function = valid_states_function, 
                         include_day_of_the_year = include_day_of_the_year,
                         include_hour_of_day = include_hour_of_day,
                         include_time_between_state_switches = include_time_between_state_switches,
                         state_discretizer=state_discretizer,
                         minimum_time_between_state_switches_h=minimum_time_between_state_switches_h,
                         keep_track_of_visited_states = keep_track_of_visited_states)

    def run_and_update_agent(self, state: SimulationState, RL_state: tuple, reward: float) -> dict:
        """Update the Q-learning agent with the previous transition, then select the new action.

        The update is off-policy (``next_action=None``): TD target
        ``r + gamma * max_a' Q(next_state, a')``.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        RL_state : tuple
            Discretized state at the current step.
        reward : float
            Reward computed for the current step `-`.

        Returns
        -------
        idx : int
            Index of the selected action in the agent's action space `-`.
        action : dict
            The selected action ``{component: value}``.
        """

        if self.last_state is not None and self.previous_action is not None:
            self.agent.update(
                state = state,
                last_state = self.last_state, 
                last_action = self.previous_action, 
                current_reward = reward,
                next_state = RL_state,
                next_action = None) # In Q-learning the next action is not needed for the update)
        idx, action = self.select_action(state, RL_state)
        self.update_switch_state(action, state.time)
        self.last_state = RL_state
        self.previous_action = action
        return idx, action
        
    

    
class SARSAController(RLControllerTabular):
    """Tabular SARSA controller (on-policy).

    At each step the new action is selected first and then used in the agent update
    (``next_action`` = the selected action), giving the on-policy TD target
    ``r + gamma * Q(next_state, next_action)``.
    """

    def __init__(self,
                name: str,
                sensors: Dict[str, str],
                predictors: Dict[str, str],
                actions: Dict[str, List[Any]],
                reward_function: RewardFunction, 
                state_discretizer: StateDiscretizer,
                include_hour_of_day: bool = False,
                include_day_of_the_year: bool = False,
                include_time_between_state_switches: bool = False,
                minimum_time_between_state_switches_h: Dict[str, float] | None = None,
                keep_track_of_visited_states: bool = False,
                agent_kwargs: dict = {}):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name.
        predictors : Dict[str, str]
            Mapping of prediction variable name to predictor name.
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values `-`.
        reward_function : RewardFunction
            The reward function.
        state_discretizer : StateDiscretizer
            The state discretizer.
        include_hour_of_day : bool, optional
            Add sin/cos of the hour of day to the state `-`. Defaults to False.
        include_day_of_the_year : bool, optional
            Add sin/cos of the day of the year to the state `-`. Defaults to False.
        include_time_between_state_switches : bool, optional
            Add the time since the last switch `s` and the current mode `-` per
            constrained component to the state. Defaults to False.
        minimum_time_between_state_switches_h : Dict[str, float], optional
            Minimum time between action switches per component `h`, converted to `s`
            internally. Defaults to None.
        keep_track_of_visited_states : bool, optional
            Activate the visited-state counter. Defaults to False.
        agent_kwargs : dict, optional
            Keyword arguments for the SARSA agent. Defaults to {}.

        Note
        ----
        This constructor forwards ``agent_type`` and ``agent_kwargs`` to
        :class:`RLControllerTabular`, which does not accept them, so instantiating
        :class:`SARSAController` currently raises a ``TypeError``.
        """

        super().__init__(name = name, 
                         sensors=sensors, 
                         predictors=predictors, 
                         actions=actions, 
                         reward_function=reward_function, 
                         state_discretizer=state_discretizer, 
                         include_day_of_the_year = include_day_of_the_year,
                         include_hour_of_day = include_hour_of_day,
                         include_time_between_state_switches = include_time_between_state_switches,
                         minimum_time_between_state_switches_h=minimum_time_between_state_switches_h,
                         keep_track_of_visited_states = keep_track_of_visited_states,
                         agent_type="sarsa", 
                         agent_kwargs=agent_kwargs)

    def run_and_update_agent(self, state: SimulationState, RL_state: tuple, reward: float) -> dict:
        """Select the new action first, then update the SARSA agent with it (on-policy).

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        RL_state : tuple
            Discretized state at the current step.
        reward : float
            Reward computed for the current step `-`.

        Returns
        -------
        idx : int
            Index of the selected action in the agent's action space `-`.
        action : dict
            The selected action ``{component: value}``.
        """

        idx, action = self.select_action(state, RL_state)
        if self.last_state is not None and self.previous_action is not None:
            self.agent.update(
                state = state,
                last_state = self.last_state,
                last_action = self.previous_action,
                current_reward = reward,
                next_state = RL_state,
                next_action = action) # In SARSA the next action is needed for the update)
        return idx, action


class RLControllerContinuous(RLController):
    """Generic RL controller for agents that work with **continuous** state
    vectors (raw sensor / predictor values) and discrete actions.

    This is the continuous-state counterpart of :class:`RLControllerTabular`.
    Instead of discretizing the state, it passes a plain ``numpy`` array of
    sensor measurements and predictions (plus optional time features) directly
    to the agent.
    """

    def __init__(self,
                name: str,
                agent: RLAgent | Dict,
                sensors: Dict[str, str],
                predictors: Dict[str, str],
                actions: Dict[str, List[Any]],
                reward_function: RewardFunction | Dict,
                exploration_policy: ExplorationPolicy | Dict,
                valid_states_function: ValidStatesFunction | Dict,
                include_hour_of_day: bool = False,
                include_day_of_the_year: bool = False,
                minimum_time_between_state_switches_h: Dict[str, float] | None = None,
                include_time_between_state_switches: bool = False,
                ):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        agent : RLAgent or dict
            Continuous-state agent instance or config dict; the ``actions`` dict is
            injected into it under ``'actions'``.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name.
        predictors : Dict[str, str]
            Mapping of prediction variable name to predictor name.
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values `-`; the
            keys define the controlled components.
        reward_function : RewardFunction or dict
            Reward function instance or config dict (see :meth:`RewardFunction.make_reward`).
        exploration_policy : ExplorationPolicy or dict
            Exploration policy instance or config dict.
        valid_states_function : ValidStatesFunction or dict
            Instance or config dict ``{'control variable': str, 'config info': ...}``.
        include_hour_of_day : bool, optional
            Append sin/cos of the hour of day `-` to the state vector. Defaults to False.
        include_day_of_the_year : bool, optional
            Append sin/cos of the day of the year `-` to the state vector. Defaults to False.
        minimum_time_between_state_switches_h : Dict[str, float], optional
            Minimum time between action switches per component `h`, converted to `s`
            internally (multiplied by 3600). Defaults to None.
        include_time_between_state_switches : bool, optional
            Append the time since the last switch `s` and the current mode `-` per
            constrained component to the state vector. Defaults to False.
        """

        controlled_components = list(actions.keys())
        if isinstance(agent, dict):
            agent['actions'] = actions
        self.minimum_time_between_state_switches = {k: v * 3600 for k, v in minimum_time_between_state_switches_h.items()} if minimum_time_between_state_switches_h is not None else None
        self.include_hour_of_day = include_hour_of_day
        self.include_day_of_the_year = include_day_of_the_year
        self.include_time_between_state_switches = include_time_between_state_switches
        super().__init__(name=name, 
                         controlled_components=controlled_components, 
                         sensors=sensors, 
                         agent=agent, 
                         predictors=predictors, 
                         reward_function=reward_function, 
                         exploration_policy=exploration_policy, 
                         valid_states_function=valid_states_function)

    def initialize(self, ctx):
        """Initialize the controller and the switch-time tracking.

        Parameters
        ----------
        ctx : InitContext
            Initialization context.
        """

        super().initialize(ctx)
        if self.minimum_time_between_state_switches is not None:
            self.last_switch_time = {k: -3600 for k in self.controlled_component_names if k in self.minimum_time_between_state_switches.keys()}
            self.current_mode = {k: 0 for k in self.controlled_component_names if k in self.minimum_time_between_state_switches.keys()}

    def preprocess_state(self, state: SimulationState) -> np.ndarray:
        """Build the continuous state vector.

        Concatenates, in this order: the flattened sensor observations, the optional
        time features (time since last switch `s` and current mode `-` per constrained
        component, sin/cos of the hour of day and of the day of the year `-`), and the
        flattened predictions.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).

        Returns
        -------
        np.ndarray
            1D float32 array of the state features, in internal units (temperatures
            `K`, powers `kW`).
        """
        features: List[float] = []
        for var, value in self.obs.items():
            if isinstance(value, np.ndarray):
                features.extend(value.flatten().tolist())
            else:
                features.append(float(value))
        if self.include_time_between_state_switches and self.minimum_time_between_state_switches is not None:
            for component, last_switch_time in self.last_switch_time.items():
                features.append(float(state.time - last_switch_time))
                features.append(float(int(self.current_mode[component])))
        if self.include_hour_of_day:
            features.append(sin(2 * pi * state.time / 86400))
            features.append(cos(2 * pi * state.time / 86400))
        if self.include_day_of_the_year:
            features.append(sin(2 * pi * state.time / (365 * 86400)))
            features.append(cos(2 * pi * state.time / (365 * 86400)))
        for var, value in self.predictions.items():
            if isinstance(value, np.ndarray):
                features.extend(value.flatten().tolist())
            else:
                features.append(float(value))
        return np.array(features, dtype=np.float32)

    def update_switch_state(self, action, current_time):
        """Record a switch of the component actions, if minimum switching times are set.

        Parameters
        ----------
        action : dict
            The action just selected, ``{component: value}``.
        current_time : float
            Current simulation time `s`.
        """

        if self.minimum_time_between_state_switches is not None:
            for component_name, action_value in action.items():
                if action_value != self.current_mode[component_name]:
                    self.current_mode[component_name] = action_value
                    self.last_switch_time[component_name] = current_time

    def get_valid_states_based_on_minimum_switch_time(self, state: SimulationState, valid_actions):
        """Restrict the valid actions of components whose minimum switch time has not elapsed.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        valid_actions : dict
            Currently valid actions, ``{component: [values]}``.

        Returns
        -------
        dict
            ``valid_actions`` with the constrained components limited to their current
            mode while ``time_since_last_switch < minimum_time_between_state_switches`` `s`.
        """

        if self.minimum_time_between_state_switches is not None:
            for component, minimum_switch_time in self.minimum_time_between_state_switches.items():
                time_since_last_switch = state.time - self.last_switch_time[component]
                if time_since_last_switch < minimum_switch_time:
                    valid_actions[component] = [self.current_mode[component]]
        return valid_actions

    def _compute_action(self, state: SimulationState):
        """Compute the action for the current step with the continuous-state agent:
        build the state vector, compute the reward, run/update the agent.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).

        Returns
        -------
        dict
            The selected action ``{component: value}``.
        """

        RL_state = self.preprocess_state(state)
        reward = self.reward_function.compute(state)
        idx, action = self.run_and_update_agent(state, RL_state, reward)
        self.update_switch_state(action, state.time)
        self.last_state = RL_state
        self.previous_action = action
        return action

    def select_action(self, state: SimulationState, RL_state):
        """Select an action for the continuous state vector, respecting the valid-states
        function and the minimum-switching-time constraints.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        RL_state : np.ndarray
            Continuous state vector at the current step.

        Returns
        -------
        idx : int
            Index of the selected action in the agent's action space `-`.
        action : dict
            The selected action ``{component: value}``.
        """

        valid_actions_temp = self.valid_states_function(self.obs)
        valid_actions_temp = self.get_valid_states_based_on_minimum_switch_time(state, valid_actions_temp)
        valid_actions = self.agent.map_to_action_space(valid_actions_temp)
        idx, action = self.agent.select_action(RL_state, valid_actions, self.obs)
        return idx, action


class DoubleDeepQLearningController(RLControllerContinuous):
    """Controller that uses a Double Deep Q-Network (DDQN) agent.

    Mirrors :class:`QLearningController` but operates on continuous state vectors
    (raw sensor / predictor values plus optional time features) instead of
    discretized states.
    """

    def __init__(self,
                name: str,
                sensors: Dict[str, str],
                actions: Dict[str, List[Any]],
                reward_function: RewardFunction | Dict,
                state_dim: int | None = None,
                exploration_policy: ExplorationPolicy | Dict = {},
                valid_states_function: ValidStatesFunction | Dict = {},
                include_hour_of_day: bool = False,
                include_day_of_the_year: bool = False,
                include_time_between_state_switches: bool = False,
                agent_config_info: Dict = {},
                minimum_time_between_state_switches_h: Dict[str, float] | None = None,
                predictors: Dict[str, str] = {},
                ):
        """
        Parameters
        ----------
        name : str
            Name of the controller.
        sensors : Dict[str, str]
            Mapping of observation variable name to sensor name.
        actions : Dict[str, List[Any]]
            Mapping of component name to the list of allowed action values `-`; the
            keys define the controlled components.
        reward_function : RewardFunction or dict
            Reward function instance or config dict (see :meth:`RewardFunction.make_reward`).
        state_dim : int, optional
            Dimension of the continuous state vector `-`. If None, it is inferred in
            ``initialize`` from the sensor measurement sizes, the predictor prediction
            sizes and the enabled time features. Defaults to None.
        exploration_policy : ExplorationPolicy or dict, optional
            Policy instance or config dict ``{'type': 'epsilon-greedy', 'config info': {...}}``;
            the default ``{}`` lacks the ``'type'`` key, so an explicit dict must be
            passed in practice. Defaults to {}.
        valid_states_function : ValidStatesFunction or dict, optional
            Instance or config dict; empty/None means all actions are valid.
            Defaults to {}.
        include_hour_of_day : bool, optional
            Append sin/cos of the hour of day `-` to the state vector. Defaults to False.
        include_day_of_the_year : bool, optional
            Append sin/cos of the day of the year `-` to the state vector. Defaults to False.
        include_time_between_state_switches : bool, optional
            Append the time since the last switch `s` and the current mode `-` per
            constrained component to the state vector. Defaults to False.
        agent_config_info : Dict, optional
            Keyword arguments for :class:`DoubleDeepQLearningAgent` (``'state_dim'`` is
            added automatically), e.g. ``'epsilon'`` `-`, ``'decay'`` `h`, ``'alpha'`` `-`
            (learning rate), ``'gamma'`` `-`, ``'min_epsilon'`` `-`, ``'hidden_layers'``
            [list of int], ``'buffer_size'`` `-`, ``'batch_size'`` `-`,
            ``'target_update_freq'`` `-`, ``'tau'`` `-`. Defaults to {}.
        minimum_time_between_state_switches_h : Dict[str, float], optional
            Minimum time between action switches per component `h`, converted to `s`
            internally (multiplied by 3600). Defaults to None.
        predictors : Dict[str, str], optional
            Mapping of prediction variable name to predictor name. Defaults to {}.
        """

        self.state_dim = state_dim
        agent_config = {'type': 'ddqn', 'config info': {**agent_config_info, 'state_dim': state_dim}}
        super().__init__(name=name,
                         agent=agent_config,
                         sensors=sensors,
                         predictors=predictors,
                         actions=actions,
                         reward_function=reward_function,
                         exploration_policy=exploration_policy,
                         valid_states_function=valid_states_function,
                         include_day_of_the_year=include_day_of_the_year,
                         include_hour_of_day=include_hour_of_day,
                         include_time_between_state_switches=include_time_between_state_switches,
                         minimum_time_between_state_switches_h=minimum_time_between_state_switches_h)

    def initialize(self, ctx: InitContext):
        """Infer ``state_dim`` if not given, then initialize the controller.

        The state dimension is computed as the sum of the measurement sizes of the
        sensors, the prediction sizes of the predictors, plus 2 for each enabled
        sin/cos time feature and 2 per switch-time-constrained component.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; sensors and predictors are resolved from
            ``ctx.environment``.
        """

        if self.state_dim is None:
            # Auto-infer the state dimension from sensors, predictors, and time features.
            # Each sensor contributes its measurement size; each predictor contributes
            # its prediction size over the controller's prediction horizon.
            self.state_dim = 0
            for sensor_name in self.sensor_names.values():
                self.state_dim += ctx.environment.sensors[sensor_name].get_measurement_size()
            for predictor_name in self.predictor_names.values():
                self.state_dim += ctx.environment.predictors[predictor_name].get_prediction_size()
            if self.include_hour_of_day:
                self.state_dim += 2  # sin + cos
            if self.include_day_of_the_year:
                self.state_dim += 2  # sin + cos
            if self.include_time_between_state_switches and self.minimum_time_between_state_switches:
                self.state_dim += 2 * len(self.minimum_time_between_state_switches)  # time_since + mode per component
            # The DQN network input size is needed when the agent is created:
            # inject the inferred dimension into the agent configuration
            if isinstance(self.agent, dict):
                self.agent['config info']['state_dim'] = self.state_dim
        super().initialize(ctx)

    def run_and_update_agent(self, state: SimulationState, RL_state, reward: float):
        """Update the DDQN agent with the previous transition (off-policy), then select the new action.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).
        RL_state : np.ndarray
            Continuous state vector at the current step.
        reward : float
            Reward computed for the current step `-`.

        Returns
        -------
        idx : int
            Index of the selected action in the agent's action space `-`.
        action : dict
            The selected action ``{component: value}``.
        """

        if self.last_state is not None and self.previous_action is not None:
            self.agent.update(
                state=state,
                last_state=self.last_state,
                last_action=self.previous_action,
                current_reward=reward,
                next_state=RL_state,
                next_action=None)  # DDQN is off-policy: next action not needed
        idx, action = self.select_action(state, RL_state)
        self.update_switch_state(action, state.time)
        self.last_state = RL_state
        self.previous_action = action
        return idx, action