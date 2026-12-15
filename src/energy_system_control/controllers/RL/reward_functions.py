"""Reward functions for the reinforcement-learning controllers.

A :class:`RewardFunction` maps the current :class:`SimulationState` to a scalar
reward signal (dimensionless [-], or [EUR] for the cost-based rewards; higher is
better). Concrete rewards can be summed with :class:`CompositeReward` and built
from config dicts with :meth:`RewardFunction.make_reward`.

- :class:`RewardFunction` -- abstract base class and factory (``make_reward``).
- :class:`CompositeReward` -- sum of several reward functions.
- :class:`TemperatureTrackingReward` -- penalize the squared deviation from a target temperature.
- :class:`TemperatureMinMaxReward` -- penalize temperatures outside a [min, max] band.
- :class:`ComponentCostReward` -- penalize the operating cost of one controlled component.
- :class:`EnergyCostReward` -- penalize the energy cost of several components (grids, storage).

``REWARD_REGISTRY`` maps the ``'type'`` strings used in reward config dicts to
the reward classes. Sign convention for energy exchanges: a positive sensor
reading means energy purchased (flow entering the component), a negative reading
means energy sold / fed in.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from energy_system_control.core.base_classes import InitContext
from energy_system_control.helpers import C2K
from energy_system_control.sim.state import SimulationState

class RewardFunction(ABC):
    """Abstract base class for reward functions in reinforcement learning.

    Reward functions define the objective for the RL agent to optimize: they
    compute a scalar reward signal from the current simulation state. Higher
    rewards are better.

    Attributes
    ----------
    required_observations : set
        Observation keys required by this reward function.
    required_actions : set
        Action keys required by this reward function.
    """
    required_observations: set = set()
    required_actions: set = set()

    @abstractmethod
    def compute(self, state: SimulationState) -> float:
        """Compute the reward signal.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` and ``state.time_step`` in [s]).

        Returns
        -------
        float
            The computed reward value [-] (or [EUR] for the cost-based rewards).
        """
        pass

    def initialize(self, ctx: InitContext):
        """Initialize the reward function with the environment context.

        Called once before the simulation starts, e.g. to resolve sensor and
        component references.

        Parameters
        ----------
        ctx : InitContext
            Initialization context containing the environment, with its
            components, sensors, controllers and predictors.
        """
        pass

    def validate(self, obs_keys: set, action_keys: set):
        """Check that the required observations and actions are available.

        Parameters
        ----------
        obs_keys : set
            Available observation keys.
        action_keys : set
            Available action keys.

        Raises
        ------
        ValueError
            If required observations or actions are missing.
        """
        missing_obs = self.required_observations - obs_keys
        missing_actions = self.required_actions - action_keys

        if missing_obs:
            raise ValueError(f"Missing observations: {missing_obs}")
        if missing_actions:
            raise ValueError(f"Missing actions: {missing_actions}")
    
    def make_reward(config: dict):
        """Factory: create a reward function from a config dict.

        Parameters
        ----------
        config : dict
            Configuration dict with keys:

            - ``'type'`` : str -- reward type, must be a key of ``REWARD_REGISTRY``
              (``'temperature_tracking'``, ``'temperature_minmax'``,
              ``'energy_cost'``, ``'energy_cost_component'``) or ``'composite'``.
            - ``'kwargs'`` : dict, optional -- keyword arguments passed to the
              reward class constructor.
            - ``'components'`` : list of dict, optional -- sub-configs, used only
              when ``'type' == 'composite'``.

        Returns
        -------
        RewardFunction
            The instantiated reward function.

        Raises
        ------
        KeyError
            If ``'type'`` is not in ``REWARD_REGISTRY``.
        """
        if config["type"] == "composite":
            return CompositeReward([
                CompositeReward.make_reward(sub) for sub in config["components"]
            ])

        cls = REWARD_REGISTRY[config["type"]]
        return cls(**config.get("kwargs", {}))
        
class CompositeReward(RewardFunction):
    """Combine multiple reward functions into a single additive reward.

    The composite reward is the sum of the individual reward signals; the
    required observations and actions are the union of the components'
    requirements.

    Attributes
    ----------
    rewards : list
        List of :class:`RewardFunction` instances to combine.
    """
    def __init__(self, rewards: list):
        """
        Parameters
        ----------
        rewards : list of RewardFunction
            The reward functions to combine; their ``compute`` outputs are summed.
        """
        self.rewards = rewards

        # aggregate requirements
        self.required_observations = set().union(
            *(r.required_observations for r in rewards)
        )
        self.required_actions = set().union(
            *(r.required_actions for r in rewards)
        )

    def initialize(self, ctx: InitContext):
        """Initialize all component reward functions.

        Parameters
        ----------
        ctx : InitContext
            Initialization context.
        """
        for r in self.rewards:
            r.initialize(ctx)

    def compute(self, state: SimulationState) -> float:
        """Compute the composite reward as the sum of the component rewards.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` and ``state.time_step`` in [s]).

        Returns
        -------
        float
            Sum of all component reward values [-] (or [EUR] if cost-based).
        """
        return sum(r.compute(state) for r in self.rewards)
    
    def make_reward(config: dict) -> RewardFunction:
        """Factory: create a single reward function from a config dict.

        Parameters
        ----------
        config : dict
            Configuration dict with keys ``'type'`` (must be a key of
            ``REWARD_REGISTRY``) and optional ``'kwargs'`` (keyword arguments for
            the reward class constructor).

        Returns
        -------
        RewardFunction
            The instantiated reward function.

        Raises
        ------
        KeyError
            If ``'type'`` is not in ``REWARD_REGISTRY``.
        """
        cls = REWARD_REGISTRY[config["type"]]
        return cls(**config.get("kwargs", {}))



class TemperatureTrackingReward(RewardFunction):
    """Reward for tracking a target temperature.

    Reward = ``-weight * (T_measured - T_target)**2``: negative and proportional
    to the squared temperature error. Temperatures are handled in [K]; the reward
    has units of [K^2] scaled by the dimensionless ``weight``.

    Attributes
    ----------
    target : float
        Target temperature in [K] (converted from °C via ``C2K``).
    weight : float
        Dimensionless penalty weight [-].
    sensor_name : str
        Name of the temperature sensor to monitor.
    sensor : Sensor
        Reference to the temperature sensor, resolved in ``initialize``.
    """

    def __init__(self, sensor_name: str, target: float, weight: float = 1.0):
        """
        Parameters
        ----------
        sensor_name : str
            Name of the temperature sensor in the environment; its measurement is
            in [K].
        target : float
            Target temperature [°C], converted internally to [K] via ``C2K``.
        weight : float, optional
            Dimensionless penalty weight [-]. Defaults to 1.0.
        """
        self.target = C2K(target)
        self.weight = weight
        self.sensor_name = sensor_name

    def initialize(self, ctx: InitContext):
        """Resolve the temperature sensor reference.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; the sensor is taken from
            ``ctx.environment.sensors[self.sensor_name]``.
        """
        self.sensor = ctx.environment.sensors[self.sensor_name]

    def compute(self, state: SimulationState) -> float:
        """Compute the temperature-tracking reward.

        Reward = ``-weight * (T_measured [K] - target [K])**2``.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (not used directly; the sensor holds the
            current measurement).

        Returns
        -------
        float
            Reward value, <= 0 (zero only when the temperature equals the target).
        """
        error = self.sensor.get_measurement() - self.target
        return -self.weight * error**2

class TemperatureMinMaxReward(RewardFunction):
    """Reward for keeping a temperature within a [min, max] band.

    Zero while the measured temperature is inside the band; otherwise negative
    and proportional to the squared violation. The reward is multiplied by
    ``time_step / 3600`` (time step in [s] converted to [h]) so that it scales like
    an energy term and the balance between rewards does not depend on the
    simulation time step.

    Attributes
    ----------
    min_temp : float
        Lower allowed temperature in [K] (converted from °C via ``C2K``).
    max_temp : float
        Upper allowed temperature in [K] (converted from °C via ``C2K``).
    weight : float
        Dimensionless penalty weight [-].
    sensor_name : str
        Name of the temperature sensor to monitor.
    sensor : Sensor
        Reference to the temperature sensor, resolved in ``initialize``.
    """
    def __init__(self, sensor_name: str, min_temp: float, max_temp: float, weight: float = 1.0):
        """
        Parameters
        ----------
        sensor_name : str
            Name of the temperature sensor in the environment; its measurement is
            in [K].
        min_temp : float
            Minimum allowed temperature [°C], converted internally to [K] via ``C2K``.
        max_temp : float
            Maximum allowed temperature [°C], converted internally to [K] via ``C2K``.
        weight : float, optional
            Dimensionless penalty weight [-]. Defaults to 1.0.
        """
        self.min_temp = C2K(min_temp)
        self.max_temp = C2K(max_temp)
        self.weight = weight
        self.sensor_name = sensor_name

    def initialize(self, ctx: InitContext):
        """Resolve the temperature sensor reference.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; the sensor is taken from
            ``ctx.environment.sensors[self.sensor_name]``.
        """
        self.sensor = ctx.environment.sensors[self.sensor_name]

    def compute(self, state: SimulationState) -> float:
        """Compute the min/max band reward.

        Reward = ``-weight * time_step/3600 * (max(T - max_temp, 0) + max(min_temp - T, 0))**2``
        with ``T`` in [K] and ``time_step`` in [s] (the factor ``time_step/3600``
        converts the time step to [h]).

        Parameters
        ----------
        state : SimulationState
            Current simulation state; ``state.time_step`` in [s].

        Returns
        -------
        float
            Reward value, <= 0 (zero when the temperature is within the band).
        """
        temperature = self.sensor.get_measurement()
        error_max = max(temperature - self.max_temp, 0)
        error_min = max(self.min_temp - temperature, 0)
        reward = -self.weight * state.time_step / 3_600 * (error_max + error_min)**2  # We multiply by the time step for coherence with energy-related rewards. This way, the balance between rewards does not depend on the time step
        return reward

class ComponentCostReward(RewardFunction):
    """Reward penalizing the operating cost of one controlled component.

    Reward = ``-weight * energy_cost_per_kWh * default_power_kW * action_value * time_step/3600``
    (in [EUR] per step), where ``action_value`` is the component's entry of the
    controller's ``last_action`` (dimensionless, e.g. 0/1 or a fraction of the
    nominal power). Returns 0 while no action has been taken yet.

    Attributes
    ----------
    default_power_kW : float
        Default (nominal) power rating of the component [kW].
    energy_cost_per_kWh : float
        Energy price [EUR/kWh].
    weight : float
        Dimensionless penalty weight [-].
    controller_name : str
        Name of the controller managing the component.
    controlled_component_name : str
        Name of the controlled component.
    controller : Controller
        Reference to the controller, resolved in ``initialize``.
    """
    default_power_kW: float
    energy_cost_per_kWh: float
    
    def __init__(self, default_power_kW: float, energy_cost_per_kWh: float, controller_name: str, controlled_component_name: str, weight: float = 1):
        """
        Parameters
        ----------
        default_power_kW : float
            Default (nominal) power rating of the controlled component [kW].
        energy_cost_per_kWh : float
            Price of the energy used by the component [EUR/kWh].
        controller_name : str
            Name of the controller in the environment whose ``last_action`` is read.
        controlled_component_name : str
            Name of the controlled component; selects the entry of ``last_action``
            used in the reward.
        weight : float, optional
            Dimensionless penalty weight [-]. Defaults to 1.
        """
        self.default_power_kW = default_power_kW
        self.energy_cost_per_kWh = energy_cost_per_kWh
        self.weight = weight
        self.controlled_component_name = controlled_component_name
        self.controller_name = controller_name

    def initialize(self, ctx: InitContext):
        """Resolve the controller reference.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; the controller is taken from
            ``ctx.environment.controllers[self.controller_name]``.
        """
        self.controller = ctx.environment.controllers[self.controller_name]
    
    def compute(self, state: SimulationState) -> float:
        """Compute the component operating-cost reward.

        Reward = ``-weight * energy_cost_per_kWh [EUR/kWh] * default_power_kW [kW]
        * action_value [-] * time_step [s] / 3600``, i.e. [EUR] for the step
        (kW * h = kWh). Returns 0 if the controller has not taken any action yet.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; ``state.time_step`` in [s].

        Returns
        -------
        float
            Reward value in [EUR], <= 0.
        """
        if self.controller.last_action is None:
            return 0
        else:
            reward = -self.weight * self.energy_cost_per_kWh * self.default_power_kW * self.controller.last_action[self.controlled_component_name] * state.time_step / 3600
            return reward
    

class EnergyCostReward(RewardFunction):
    """Reward penalizing the total energy cost of several energy components.

    For each cost component, the energy exchange measured by its power sensor is
    charged at the component's purchase price when positive (energy bought /
    entering the component) and credited at the feed-in revenue when negative
    (energy sold). Reward = ``-total_cost`` in [EUR] per step.

    Attributes
    ----------
    required_observations : set
        Contains ``'energy_exchange'``.
    cost_components_raw : list of dict
        The cost component specifications as passed to the constructor.
    cost_components : list of dict
        Resolved entries (sensor, purchase cost, feed-in revenue), built in
        ``initialize``.
    """
    required_observations = {"energy_exchange"}

    def __init__(self, cost_components: List[Dict[str, Any]]):
        """
        Parameters
        ----------
        cost_components : List[Dict[str, Any]]
            List of cost component specifications [-]. Each dict must contain:

            - ``'component'`` : str -- name of a component exposing
              ``cost_of_energy_purchased`` and ``value_of_energy_sold`` (e.g. an
              ``ElectricityGrid``), with prices in [EUR/kWh].
            - ``'sensor'`` : str -- name of a power sensor on that component
              measuring the energy exchange in [kW]; positive = purchase (energy
              entering the component), negative = feed-in (energy sold).

            Example: ``[{'component': 'electric_grid', 'sensor': 'grid_power_sensor'}]``

        Raises
        ------
        ValueError
            If any entry is missing the ``'component'`` or ``'sensor'`` key.
        """
        # The cost_components is a list of dicts, each dict specifying a component of the cost, e.g.:
        # [{"component": "electricity_grid", "sensor": "grid_power_sensor"]]
        for component in cost_components:
            if "component" not in component or "sensor" not in component:
                raise ValueError("Each cost component must have 'component' and 'sensor' keys")
        self.cost_components_raw = cost_components
        self.cost_components = None  # to be actualized in initialize

    def initialize(self, ctx: InitContext):
        """Resolve the sensor references and the purchase/feed-in prices of all components.

        Parameters
        ----------
        ctx : InitContext
            Initialization context; sensors are taken from
            ``ctx.environment.sensors``, prices from
            ``ctx.environment.components[...].cost_of_energy_purchased`` and
            ``ctx.environment.components[...].value_of_energy_sold`` [EUR/kWh].
        """
        self.cost_components = []
        for comp in self.cost_components_raw:
            self.cost_components.append({
                "sensor": ctx.environment.sensors[comp["sensor"]],
                "purchase_cost": ctx.environment.components[comp['component']].cost_of_energy_purchased,
                "feed_in_revenue": ctx.environment.components[comp['component']].value_of_energy_sold
            })

    def compute(self, state: SimulationState) -> float:
        """Compute the total energy-cost reward.

        For each component: ``energy_exchange [kW] * price [EUR/kWh] * time_step [s] / 3600``
        (kW * h = kWh, so each term is in [EUR]); purchases (positive exchange) use
        ``purchase_cost``, feed-in (negative exchange) uses ``feed_in_revenue``.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; ``state.time_step`` in [s].

        Returns
        -------
        float
            Reward = ``-total_cost`` in [EUR], <= 0 for net purchases.
        """
        total_cost = 0.0
        for comp in self.cost_components:
            energy_exchange = comp["sensor"].get_measurement()  # positive for purchase, negative for feed-in
            if energy_exchange > 0:  # purchasing energy
                total_cost += energy_exchange * comp["purchase_cost"] * state.time_step / 3_600 # EUR/kWh * kW * s * h/s 
            else:  # selling energy
                total_cost += energy_exchange * comp["feed_in_revenue"] * state.time_step / 3_600  # note that energy_exchange is negative here
        return -total_cost

# Registry of the available reward functions, keyed by the 'type' string used in
# the reward config dicts, e.g. {'type': 'temperature_minmax', 'kwargs': {...}}.
REWARD_REGISTRY = {
    "temperature_tracking": TemperatureTrackingReward,
    "energy_cost": EnergyCostReward,
    "energy_cost_component": ComponentCostReward,
    "temperature_minmax": TemperatureMinMaxReward,
}

