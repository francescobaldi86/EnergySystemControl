# Controllers

## Base (`controllers/base.py`)

::: energy_system_control.controllers.base.Controller
::: energy_system_control.controllers.base.HeaterControllerWithBandwidth
::: energy_system_control.controllers.base.ChargeController

## Rule-based (`controllers/rule_based.py`)

::: energy_system_control.controllers.rule_based.HeatPumpRuleBasedController
::: energy_system_control.controllers.rule_based.EngineRuleBasedController
::: energy_system_control.controllers.rule_based.ChargeControllerWithEngine
::: energy_system_control.controllers.rule_based.BatteryControllerAware
::: energy_system_control.controllers.rule_based.EngineOnOffController
::: energy_system_control.controllers.rule_based.BiogasEngineRuleBasedController
::: energy_system_control.controllers.rule_based.ModulatingFlareController

## Model-predictive control (`controllers/MPC.py`)

::: energy_system_control.controllers.MPC.MPCController
::: energy_system_control.controllers.MPC.MPCController_HybridDHW
::: energy_system_control.controllers.MPC.MPCProblem

## Reinforcement learning

### Controllers (`controllers/RL/RLcontrollers.py`)

::: energy_system_control.controllers.RL.RLcontrollers.ValidStatesFunction
::: energy_system_control.controllers.RL.RLcontrollers.RLController
::: energy_system_control.controllers.RL.RLcontrollers.RLControllerTabular
::: energy_system_control.controllers.RL.RLcontrollers.QLearningController
::: energy_system_control.controllers.RL.RLcontrollers.SARSAController
::: energy_system_control.controllers.RL.RLcontrollers.RLControllerContinuous
::: energy_system_control.controllers.RL.RLcontrollers.DoubleDeepQLearningController

### Agents (`controllers/RL/agents.py`)

::: energy_system_control.controllers.RL.agents.RLAgent
::: energy_system_control.controllers.RL.agents.DiscreteActionRLAgent
::: energy_system_control.controllers.RL.agents.QLearningAgent
::: energy_system_control.controllers.RL.agents.SARSAAgent
::: energy_system_control.controllers.RL.agents.ContinuousStateDiscreteActionAgent
::: energy_system_control.controllers.RL.agents.DoubleDeepQLearningAgent

### Discretizers (`controllers/RL/discretizers.py`)

::: energy_system_control.controllers.RL.discretizers.Discretizer
::: energy_system_control.controllers.RL.discretizers.StateDiscretizer
::: energy_system_control.controllers.RL.discretizers.TemporalAggregator

### Exploration policies (`controllers/RL/exploration_policies.py`)

::: energy_system_control.controllers.RL.exploration_policies.ExplorationPolicy
::: energy_system_control.controllers.RL.exploration_policies.EpsilonGreedy
::: energy_system_control.controllers.RL.exploration_policies.BiasFunction

### Reward functions (`controllers/RL/reward_functions.py`)

::: energy_system_control.controllers.RL.reward_functions.RewardFunction
::: energy_system_control.controllers.RL.reward_functions.CompositeReward
::: energy_system_control.controllers.RL.reward_functions.TemperatureTrackingReward
::: energy_system_control.controllers.RL.reward_functions.TemperatureMinMaxReward
::: energy_system_control.controllers.RL.reward_functions.ComponentCostReward
::: energy_system_control.controllers.RL.reward_functions.EnergyCostReward
