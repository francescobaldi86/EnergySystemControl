"""Exploration policies for the reinforcement-learning agents.

An exploration policy is used by an agent only when the epsilon-greedy
exploration branch is taken: it chooses among the *valid* action indices that
the agent passes in. Policies can be built from config dicts with
:meth:`ExplorationPolicy.make_exploration_policy`.

- :class:`ExplorationPolicy` -- abstract base class (``select_action``, ``update``).
- :class:`BiasFunction` -- maps an observed variable value to action probabilities.
- :class:`EpsilonGreedy` -- random choice among the valid actions, uniform or biased.

``EXPLORATION_POLICY_REGISTRY`` maps the ``'type'`` strings used in the policy
config dicts (currently only ``'epsilon-greedy'``) to the policy classes.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
import numpy as np

class ExplorationPolicy(ABC):
    """Abstract base class for exploration policies.

    An exploration policy is called by the agent only when the exploration branch
    is taken (random draw below ``epsilon``); it must return one of the currently
    valid action indices. ``update`` is an optional hook called by the agent after
    each learning step (e.g. for decay schedules).
    """


    def __init__(self, config_info):
        """
        Parameters
        ----------
        config_info : dict
            Policy-specific configuration [-]. For :class:`EpsilonGreedy` it may
            contain a ``'bias function'`` entry (see :class:`EpsilonGreedy`).
        """

        self.rng = np.random.default_rng()
        self.config_info = config_info

    @abstractmethod
    def select_action(self, agent, state, obs):
        """Select an action index among the valid ones (exploration step).

        Called by the agents as ``select_action(state, valid_actions, obs)``.
        Note: the parameter names in this abstract signature are historical;
        concrete policies and callers use ``(state, valid_actions, obs)``.

        Parameters
        ----------
        state : tuple or np.ndarray
            Current RL state (discrete tuple for tabular agents, continuous
            vector for deep agents).
        valid_actions : list of int
            Indices of the currently admissible actions in the agent's action
            space [-].
        obs : dict
            Current observations, mapping variable name to value in internal
            units (e.g. temperatures [K], powers [kW]).

        Returns
        -------
        int
            Index of the chosen action; must be one of ``valid_actions``.
        """
        pass

    def update(self, *args, **kwargs):
        """Optional hook called by the agent after each learning update.

        Used for decay schedules, counters, etc. The base implementation does
        nothing.
        """
        pass

    def make_exploration_policy(exporation_policy_info):
        """Factory: build an exploration policy from a config dict.

        Parameters
        ----------
        exporation_policy_info : dict
            Config dict with keys ``'type'`` (must be a key of
            ``EXPLORATION_POLICY_REGISTRY``, currently only ``'epsilon-greedy'``)
            and ``'config info'`` (dict passed to the policy constructor).

        Returns
        -------
        ExplorationPolicy
            The instantiated policy.

        Raises
        ------
        KeyError
            If ``'type'`` is missing.
        ValueError
            If ``'type'`` is not in the registry.
        """

        exporation_policy_type = exporation_policy_info['type']
        exporation_policy_config_info = exporation_policy_info['config info']
        try:
            return EXPLORATION_POLICY_REGISTRY[exporation_policy_type](exporation_policy_config_info)
        except KeyError:
            raise ValueError(f"Unknown agent type: {exporation_policy_type}")


class BiasFunction():
    """State-dependent probability bias over the valid actions.

    Maps the current value of one observed variable to a probability distribution
    over action values, given as ``(action_value, probability)`` pairs per interval
    of the observed variable. Intervals are half-open ``(lower, upper]``. The
    probabilities are renormalized over the actions that are currently valid.
    """

    def __init__(self, sensor_name: str | None = None, config_info: Dict[Tuple, Dict] | None = None):
        """
        Parameters
        ----------
        sensor_name : str, optional
            Key of the controller's ``obs`` dict whose value selects the interval
            (e.g. ``'storage tank temperature'``). The bounds in ``config_info``
            are expressed in the unit of that observation (e.g. [K] for a
            temperature).
        config_info : Dict[Tuple, list], optional
            Mapping of ``(lower, upper]`` bounds of the observed value (in the unit
            of the observation) to a list of ``(action_value, probability)`` pairs,
            one per action of the controlled component [-]. The probabilities of
            the matching interval are renormalized to sum to 1 over the valid
            actions.

        Raises
        ------
        KeyError
            If an interval is not a list/tuple of length 2.
        ValueError
            If the probabilities for an interval are not a list/tuple.
        """

        self.sensor_name = sensor_name
        self.info = config_info
        for bounds, probs in self.info.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2 :
                raise KeyError(f'Config information about the RL exploration policy for interval {bounds} is not correct.')
            if not isinstance(probs, (list, tuple)):
                raise ValueError(f'The probabilities provided for the interval {bounds} are not correct. Provided values are {probs}')
    
    def get_bias(self, valid_actions, obs):
        """Return normalized probabilities for ``valid_actions`` based on ``obs``.

        Parameters
        ----------
        valid_actions : list of int
            Indices of the currently valid actions in the agent's action space [-].
        obs : dict
            Current observations in internal units; ``obs[self.sensor_name]``
            selects the interval.

        Returns
        -------
        list of float
            Probability for each entry of ``valid_actions``, summing to 1 [-].
            Returns ``[1.0]`` if only one action is valid.

        Raises
        ------
        ValueError
            If the observed value falls outside all configured intervals.
        """

        value = obs[self.sensor_name]
        if len(valid_actions) == 1:
            return [1.0]
        else:
            for bounds, probs in self.info.items():
                if value > bounds[0] and value <= bounds[1]:
                    probs = [v for k, v in probs if k in valid_actions]
                    return [p / sum(probs) for p in probs]
            raise ValueError(f'The value {value} is not in any of the intervals provided in the config information.')

    @classmethod
    def make_bias_function(cls, control_variable, config_info):
        """Factory: build a :class:`BiasFunction` from a control variable and a config.

        Parameters
        ----------
        control_variable : str
            Key of the ``obs`` dict used to select the interval.
        config_info : Dict[Tuple, list]
            Interval-to-probabilities mapping, see :class:`BiasFunction`.

        Returns
        -------
        BiasFunction
            The instantiated bias function.
        """

        return cls(control_variable, config_info)


class EpsilonGreedy(ExplorationPolicy):
    """Exploration policy that picks a random valid action.

    If ``config_info`` contains a ``'bias function'`` entry, the random choice is
    biased according to the corresponding :class:`BiasFunction`; if ``config_info``
    is ``None``, the choice is uniform over the valid actions. Note: with an empty
    (non-None) ``config_info`` and no ``'bias function'`` entry, ``bias_function``
    stays ``None`` and ``select_action`` raises ``AttributeError`` when the
    exploration branch is taken, so a bias function should always be provided.
    """

    def __init__(self, config_info: dict):
        """
        Parameters
        ----------
        config_info : dict
            Configuration dict [-]. Recognized key:

            - ``'bias function'`` : dict with keys ``'control variable'`` (str, key
              of the ``obs`` dict) and ``'config info'`` (Dict[Tuple, list] mapping
              ``(lower, upper]`` bounds of the observed value, in the unit of the
              observation e.g. [K], to ``(action_value, probability)`` pairs).
        """

        super().__init__(config_info)
        if 'bias function' in config_info.keys():
            self.bias_function = BiasFunction(config_info['bias function']['control variable'], config_info['bias function']['config info'])
        else:
            self.bias_function = None

    def select_action(self, state, valid_actions, obs):
        """Draw a valid action index at random, with biased or uniform probabilities.

        Parameters
        ----------
        state : tuple or np.ndarray
            Current RL state.
        valid_actions : list of int
            Indices of the currently valid actions in the agent's action space [-].
        obs : dict
            Current observations, in internal units (temperatures [K], powers [kW]).

        Returns
        -------
        int
            The chosen action index (an element of ``valid_actions``).
        """

        if self.config_info is None:
            probs = [1/len(valid_actions) for k in valid_actions]
        else:
            probs = self.bias_function.get_bias(valid_actions, obs)
        return self.rng.choice(valid_actions, p = probs)
        


# Registry of the available exploration policies, keyed by the 'type' string used
# in the policy config dicts, e.g. {'type': 'epsilon-greedy', 'config info': {...}}.
EXPLORATION_POLICY_REGISTRY = {
    "epsilon-greedy": EpsilonGreedy,
}