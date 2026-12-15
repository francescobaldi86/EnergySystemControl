"""
Rule-based controllers for energy_system_control.

This module collects ready-to-use rule-based control strategies:

- :class:`HeatPumpRuleBasedController`: bandwidth control of a heat pump
  combined with PV-based activation.
- :class:`EngineRuleBasedController`: on/off control of an internal combustion
  engine based on the net power deficit and the battery SOC.
- :class:`ChargeControllerWithEngine`: unified control of an engine and of a
  battery charger.
- :class:`BatteryControllerAware`: battery charge/discharge from the PV,
  demand and engine power balance, with limits on charge/discharge reversals.
- :class:`EngineOnOffController`: hysteresis on/off control of an engine based
  on the electricity demand and the biogas storage SOC.
- :class:`BiogasEngineRuleBasedController`: system controller for a hybrid
  PV/engine/battery/biogas system with a modulating engine load.
- :class:`ModulatingFlareController`: proportional control of an emergency
  flare based on the biogas storage SOC.

Unit conventions: powers are in `kW`, energies in `kJ`, simulation time in
`s` (inputs given in `h` are converted multiplying by 3600), temperatures read
from sensors in `K` (inputs in `°C` are converted with C2K), SOCs and load
factors are dimensionless `-`. Actions returned by :meth:`Controller.get_action`
are dictionaries mapping component names to dimensionless on/off commands
(1.0/0.0) or to powers `kW`, positive when the flow enters the controlled
component and negative when it leaves it.
"""
from energy_system_control.controllers.base import HeaterControllerWithBandwidth
from energy_system_control.sim.state import SimulationState
from energy_system_control.helpers import *
from energy_system_control.controllers.base import Controller
from energy_system_control.core.base_classes import InitContext

class HeatPumpRuleBasedController(HeaterControllerWithBandwidth):
    """
    Rule-based heat-pump controller that combines temperature and PV control.

    The controller first applies the bandwidth logic from
    :class:`HeaterControllerWithBandwidth` to keep the storage temperature near
    the comfort temperature. It then activates the heat pump whenever measured
    PV power is at least ``power_PV_activation`` and the storage temperature is
    below ``max_storage_temperature_for_activation``. This PV-based activation
    overrides the inherited bandwidth action, allowing available PV power to be
    used for heating while the storage remains below its safety limit.

    The action returned by :meth:`get_action` is a dictionary
    ``{controlled_component: 1 | 0 | previous action}``, i.e. a dimensionless
    on/off command `-`.

    Parameters
    ----------
    name : str
        Name of the controller `-`.
    controlled_component : str
        Name of the heat pump or heater controlled by this controller.
    temperature_sensor : str
        Name of the sensor measuring the storage temperature; the reading is
        expected in `K` and is stored under the variable 'Storage temperature'.
    PV_power_sensor : str
        Name of the sensor measuring the available PV power `kW`, stored
        under the variable 'PV power'.
    temperature_comfort : float
        Target storage temperature `°C`, converted internally to kelvin via
        C2K.
    temperature_bandwidth : float
        Allowed temperature bandwidth `K` above ``temperature_comfort`` (a
        temperature difference, numerically equal in °C; not converted).
    power_PV_activation : float
        Minimum PV power `kW` required for PV-based heat-pump activation.
    max_storage_temperature_for_activation : float, optional
        Maximum storage temperature `°C` for PV-based activation, converted
        internally to kelvin via C2K. Defaults to 60.
    minimum_time_off_h : float, optional
        Minimum time the heat pump must stay OFF before being turned ON again
        `h`, converted to `s` multiplying by 3600. Defaults to None (no
        limitation).
    minimum_time_on_h : float, optional
        Minimum time the heat pump must stay ON before being turned OFF again
        `h`, converted to `s` multiplying by 3600. Defaults to None (no
        limitation).
    """
    def __init__(self, name, 
                 controlled_component: str, 
                 temperature_sensor: str, 
                 PV_power_sensor: str, 
                 temperature_comfort: float, 
                 temperature_bandwidth: float, 
                 power_PV_activation: float, 
                 max_storage_temperature_for_activation: float = 60,
                 minimum_time_off_h: float | None = None,
                 minimum_time_on_h: float | None = None):
                 
        super().__init__(name, 
                         controlled_component, 
                         temperature_sensor, 
                         temperature_comfort, 
                         temperature_bandwidth,
                         minimum_time_off_h=minimum_time_off_h,
                         minimum_time_on_h=minimum_time_on_h)
                         
        self.sensor_names.update({'PV power': PV_power_sensor})
        self.max_storage_temperature_for_activation = C2K(max_storage_temperature_for_activation)
        self.power_PV_activation = power_PV_activation
        self.PV_power_sensor_name = PV_power_sensor

    def _compute_action(self, state = SimulationState):
        """
        Compute the heat-pump action combining the bandwidth logic with the PV activation.

        The PV-based external input (1 if the measured PV power `kW` is at
        least ``power_PV_activation`` and the storage temperature `K` is below
        ``max_storage_temperature_for_activation``, else 0) is forwarded to
        :meth:`HeaterControllerWithBandwidth._compute_action`.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        dict
            ``{controlled_component: 1 | 0 | previous action}``.
        """
        # The principle of this controller is: 
        # - It tries to keep the temperature within limits, thus working as a "standard" bandwidth controller
        # - However, it also measures the power 
        power_PV = self.obs['PV power']
        if power_PV >= self.power_PV_activation and self.obs['Storage temperature'] < self.max_storage_temperature_for_activation:
            external_input = 1
        else:
            external_input = 0
        action = super()._compute_action(state, external_input)
        self.previous_action = action
        return action

class EngineRuleBasedController(Controller):
    """
    calcola il deficit di potenza elettrica come la differenza tra la domanda e la produzione di potenza fotovoltaica, entramnbi letti come valori positivi
    se il deficit supera una certa soglia allora il motore si accende. la soglia di è necessaria per evitare di avviare il motore nel caso di bassissimi valori del deficit
    si introduce anche un tempo minimo di accensione 

    In English: rule-based on/off controller for an internal combustion engine.
    The engine is turned ON when the net power deficit
    ``demand - PV_power`` `kW` is at least ``net_power_activation`` `kW` and
    the battery SOC `-` is at most ``min_soc_activation`` `-`; once started,
    it stays ON for at least ``min_time_on_h`` hours.

    The action returned by :meth:`get_action` is
    ``{controlled_component: 1.0 | 0.0}``, a dimensionless on/off command `-`.
    """
    def __init__(self, name: str, 
                controlled_component: str, 
                electricity_demand_sensor: str, 
                pv_power_sensor: str,
                battery_soc_sensor: str, 
                net_power_activation: float,
                min_soc_activation: float = 0.2,
                min_time_on_h: float = 1.0): 
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        controlled_component : str
            Name of the controlled engine component.
        electricity_demand_sensor : str
            Name of the sensor reading the electricity demand `kW`, stored
            under the variable 'demand' (the absolute value is used).
        pv_power_sensor : str
            Name of the sensor reading the PV power `kW`, stored under the
            variable 'PV_power' (the absolute value is used).
        battery_soc_sensor : str
            Name of the sensor reading the battery SOC `-`, stored under the
            variable 'battery_SOC'.
        net_power_activation : float
            Minimum net power deficit `kW` required to start the engine.
        min_soc_activation : float, optional
            Maximum battery SOC `-` allowing engine activation. Defaults to
            0.2.
        min_time_on_h : float, optional
            Minimum time the engine must stay ON once started `h` (the
            elapsed time ``state.time - last_activation_time`` `s` is
            converted to `h` dividing by 3600). Defaults to 1.0.
        """
        super().__init__(name=name,
                         controlled_components=[controlled_component],
                         sensors={'demand': electricity_demand_sensor,
                                  'PV_power': pv_power_sensor,
                                  'battery_SOC': battery_soc_sensor})
        
        self.controlled_component = controlled_component
        self.electricity_demand_sensor = electricity_demand_sensor
        self.min_soc_activation = min_soc_activation
        self.pv_power_sensor = pv_power_sensor
            
        self.net_power_activation = net_power_activation
        self.min_time_on_h = min_time_on_h
            
        self.last_activation_time = -float('inf')
        self.engine_is_running = False
        self.previous_action = 0.0

    def _compute_action(self, state: SimulationState):
        """
        Compute the engine on/off action from the net deficit and the battery SOC.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).

        Returns
        -------
        dict
            ``{controlled_component: 1.0 | 0.0}``, a dimensionless on/off
            command `-`.
        """
        # Valori dai sensori (ora attesi entrambi come positivi in modulo)
        demand = abs(self.obs['demand'])      
        pv_power = abs(self.obs['PV_power'])
        soc = self.obs['battery_SOC']  
        
        # Deficit netto: potenza richiesta non coperta dal fotovoltaico
        net_deficit = demand - pv_power
        
        # 1. Determinazione azione teorica: il motore si accende quando il deficit è alto e quando la batteria è al di sotto della soglia stabilita
        if net_deficit >= self.net_power_activation and soc <= self.min_soc_activation:
            desired_action = 1.0
        else:
            desired_action = 0.0
            
        # 2. Logica tempo minimo di accensione (override)
        if self.engine_is_running:
            time_elapsed = (state.time - self.last_activation_time)/3600
            if time_elapsed < self.min_time_on_h:
                action = 1.0
            else:
                action = desired_action
                if action == 0.0:
                    self.engine_is_running = False
        else:
            action = desired_action
            if action == 1.0:
                self.engine_is_running = True
                self.last_activation_time = state.time
                
        self.previous_action = action
        return {self.controlled_component: action}

class ChargeControllerWithEngine(Controller):
    """
    Controllore unificato che gestisce sia il motore a combustione interna sia la batteria.
    Calcola prima l'azione del motore e aggiorna il bilancio di potenza netto per la batteria.

    In English: unified controller that manages both an internal combustion
    engine and a battery. It first computes the engine action and then updates
    the net power balance for the battery.

    The engine follows the same on/off logic as
    :class:`EngineRuleBasedController`: it starts when the net deficit
    ``demand - PV_power`` `kW` is at least ``net_power_activation`` `kW` and
    the battery SOC `-` is at most ``min_soc_activation`` `-`, and it stays ON
    for at least ``min_time_on_h``. The battery charger action is then the net
    power balance ``PV_power + engine_p_el_design * engine_action - demand``
    `kW`.

    The action returned by :meth:`get_action` is a dictionary
    ``{engine_name: 1.0 | 0.0, '<battery_name>_charger': net_balance `kW`}``;
    the charger action is positive when charging (power entering the battery).
    """
    def __init__(self, name: str, 
                 battery_name: str, 
                 engine_name: str, 
                 battery_soc_sensor: str, 
                 electricity_demand_sensor: str, 
                 pv_power_sensor: str,
                 net_power_activation: float,
                 engine_p_el_design: float,
                 min_soc_activation: float = 0.2,
                 min_time_on_h: float = 1.0): 
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        battery_name : str
            Name of the battery; its charger is assumed to be named
            ``'<battery_name>_charger'``.
        engine_name : str
            Name of the controlled engine component.
        battery_soc_sensor : str
            Name of the sensor reading the battery SOC `-`, stored under the
            variable 'battery_SOC'.
        electricity_demand_sensor : str
            Name of the sensor reading the electricity demand `kW`, stored
            under the variable 'demand' (the absolute value is used).
        pv_power_sensor : str
            Name of the sensor reading the PV power `kW`, stored under the
            variable 'PV_power' (the absolute value is used).
        net_power_activation : float
            Minimum net power deficit `kW` required to start the engine.
        engine_p_el_design : float
            Design electric power of the engine `kW`.
        min_soc_activation : float, optional
            Maximum battery SOC `-` allowing engine activation. Defaults to
            0.2.
        min_time_on_h : float, optional
            Minimum time the engine must stay ON once started `h`. Note: in
            this class the elapsed time ``state.time - last_activation_time``
            (in `s`) is compared directly against this parameter. Defaults to
            1.0.
        """
        # Creiamo il nome del caricatore internamente
        self.battery_charger_name = f"{battery_name}_charger"
        self.engine_name = engine_name
        self.battery_name = battery_name
        
        super().__init__(name=name,
                         controlled_components=[self.battery_charger_name, self.engine_name],
                         sensors={'demand': electricity_demand_sensor,
                                  'PV_power': pv_power_sensor,
                                  'battery_SOC': battery_soc_sensor})
        
        self.net_power_activation = net_power_activation
        self.min_soc_activation = min_soc_activation
        self.min_time_on_h = min_time_on_h
        self.engine_p_el_design = engine_p_el_design
            
        self.last_activation_time = -float('inf')
        self.is_running = False

    def _compute_action(self, state: SimulationState):
        """
        Compute the engine on/off action and the battery charger power balance.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time`` in `s`).

        Returns
        -------
        dict
            ``{engine_name: 1.0 | 0.0, battery_charger_name: net_balance
            `kW`}``; the charger action is positive when charging.
        """
        demand = abs(self.obs['demand'])      
        pv_power = abs(self.obs['PV_power'])
        soc = self.obs['battery_SOC']  
        
        net_deficit = demand - pv_power
        
        # 1. Logica di accensione del Motore
        if net_deficit >= self.net_power_activation and soc <= self.min_soc_activation:
            desired_engine_action = 1.0
        else:
            desired_engine_action = 0.0
            
        if self.is_running:
            if (state.time - self.last_activation_time) < self.min_time_on_h:
                engine_action = 1.0
            else:
                engine_action = desired_engine_action
                if engine_action == 0.0:
                    self.is_running = False
        else:
            engine_action = desired_engine_action
            if engine_action == 1.0:
                self.is_running = True
                self.last_activation_time = state.time

        # 2. Logica di carica/scarica della Batteria
        engine_power = self.engine_p_el_design * engine_action
        net_balance = pv_power + engine_power - demand
        
        return {
            self.engine_name: engine_action,
            self.battery_charger_name: net_balance
        }


class BatteryControllerAware(Controller):
    """
    Controllore della batteria che calcola l'azione leggendo la potenza dal fotovoltaico, 
    la domanda elettrica e la potenza generata dal motore a combustione.
    Include un limitatore dinamico custom per evitare inversioni repentine tra carica e scarica.

    In English: battery controller that computes the action by reading the PV
    power, the electricity demand and the power generated by the internal
    combustion engine, with a custom dynamic limiter to avoid sudden
    charge/discharge reversals.

    The raw charger action is the net balance
    ``PV_power + engine_power - demand`` `kW` (absolute values of the sensor
    readings are used); positive means charging. The overridden
    :meth:`check_dynamic_limitations` blocks a switch from charge to discharge
    (or vice versa) until the current mode has lasted at least
    ``min_time_charge_h`` / ``min_time_discharge_h``; while blocked, the
    charger action is set to 0.0 `kW`.

    The action returned by :meth:`get_action` is
    ``{'<controlled_component>_charger': power `kW`}``, positive when
    charging (power entering the battery).
    """
    def __init__(self, name: str, 
                 controlled_component: str, 
                 soc_sensor: str, 
                 demand_sensor: str, 
                 pv_sensor: str, 
                 engine_sensor: str,
                 min_time_charge_h: float = 0.0,      # Nuovo parametro
                 min_time_discharge_h: float = 0.0):  # Nuovo parametro
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        controlled_component : str
            Name of the controlled battery; its charger is assumed to be named
            ``'<controlled_component>_charger'``.
        soc_sensor : str
            Name of the sensor reading the battery SOC `-`, stored under the
            variable 'SOC'.
        demand_sensor : str
            Name of the sensor reading the electricity demand `kW`, stored
            under the variable 'demand' (the absolute value is used).
        pv_sensor : str
            Name of the sensor reading the PV power `kW`, stored under the
            variable 'PV_power' (the absolute value is used).
        engine_sensor : str
            Name of the sensor reading the engine electric power `kW`, stored
            under the variable 'engine_power' (the absolute value is used).
        min_time_charge_h : float, optional
            Minimum duration of a charging phase before switching to discharge
            `h`, converted to `s` multiplying by 3600. Defaults to 0.0 (no
            limit).
        min_time_discharge_h : float, optional
            Minimum duration of a discharging phase before switching to charge
            `h`, converted to `s` multiplying by 3600. Defaults to 0.0 (no
            limit).
        """
        self.controlled_charger = f"{controlled_component}_charger"
        
        super().__init__(name=name,
                         controlled_components=[controlled_component, self.controlled_charger],
                         sensors={'SOC': soc_sensor, 
                                  'demand': demand_sensor, 
                                  'PV_power': pv_sensor, 
                                  'engine_power': engine_sensor})
        
        self.controlled_component = controlled_component
        
        # Conversione dei tempi in secondi
        self.min_time_charge = min_time_charge_h * 3600
        self.min_time_discharge = min_time_discharge_h * 3600
        
        # Variabili di memoria per lo stato continuo
        self.current_mode = 0  # 1 = Carica, -1 = Scarica, 0 = Iniziale
        self.time_in_current_mode = 0.0

    def _compute_action(self, state: SimulationState):
        """
        Compute the charger power as the net balance PV + engine - demand.

        Returns
        -------
        dict
            ``{'<controlled_component>_charger': net_balance `kW`}``,
            positive when charging.
        """
        demand = abs(self.obs['demand'])
        pv_power = abs(self.obs['PV_power'])
        engine_power = abs(self.obs['engine_power']) 
        
        # Bilancio netto per la batteria
        net_balance = pv_power + engine_power - demand
        
        return {self.controlled_charger: net_balance}

    def check_dynamic_limitations(self, state: SimulationState, action: dict):
        """
        Block charge/discharge reversals that happen before the minimum mode duration.

        Parameters
        ----------
        state : SimulationState
            Current simulation state (``state.time_step`` in `s`).
        action : dict
            Raw action dictionary.

        Returns
        -------
        dict
            Action dictionary with the charger power possibly set to 0.0 `kW`.
        """
        proposed_power = action[self.controlled_charger]
        
        # 1. Analisi della volontà teorica (in che modalità vorrebbe entrare il sistema)
        proposed_mode = 0
        if proposed_power > 0:
            proposed_mode = 1
        elif proposed_power < 0:
            proposed_mode = -1

        # 2. Controllo dei vincoli temporali di inversione
        if proposed_mode == 1 and self.current_mode == -1:
            # Vuole invertire da scarica a carica
            if self.time_in_current_mode < self.min_time_discharge:
                proposed_power = 0.0  # Azione non permessa: mettiamo la batteria in pausa
                proposed_mode = -1    # Manteniamo la memoria del ciclo di scarica in corso
                
        elif proposed_mode == -1 and self.current_mode == 1:
            # Vuole invertire da carica a scarica
            if self.time_in_current_mode < self.min_time_charge:
                proposed_power = 0.0  
                proposed_mode = 1     
        
        # 3. Aggiornamento timer (sfruttando state.time_step come in base.py) e modalità
        if proposed_mode != self.current_mode and proposed_mode != 0:
            # Se è un'inversione permessa o la primissima attivazione, salviamo il nuovo stato
            self.current_mode = proposed_mode
            self.time_in_current_mode = state.time_step 
        else:
            # Se siamo nella stessa modalità (o in pausa forzata che eredita il segno precedente), il tempo avanza
            self.time_in_current_mode += state.time_step
            
        action[self.controlled_charger] = proposed_power
        return action

class EngineOnOffController(Controller):
    """
    Hysteresis on/off controller for an engine fed by a biogas storage.

    The engine is turned ON when the electricity demand `kW` is positive and
    the biogas storage SOC `-` is at least ``biogas_soc_on_threshold``; once
    running, it is turned OFF when the SOC falls to
    ``biogas_soc_off_threshold`` or below.

    The action returned by :meth:`get_action` is ``{engine_name: 1.0 | 0.0}``,
    a dimensionless on/off command `-`.
    """
    def __init__(self, name: str, engine_name: str, demand_sensor: str, storage_sensor: str, 
                 biogas_soc_on_threshold: float = 0.80, biogas_soc_off_threshold: float = 0.20):
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        engine_name : str
            Name of the controlled engine component.
        demand_sensor : str
            Name of the sensor reading the electricity demand `kW`, stored
            under the variable 'demand' (the absolute value is used).
        storage_sensor : str
            Name of the sensor reading the biogas storage SOC `-`, stored
            under the variable 'biogas_SOC'.
        biogas_soc_on_threshold : float, optional
            Biogas SOC `-` at or above which the engine is started. Defaults
            to 0.80.
        biogas_soc_off_threshold : float, optional
            Biogas SOC `-` at or below which the running engine is stopped.
            Defaults to 0.20.
        """
        super().__init__(name=name,
                         controlled_components=[engine_name],
                         sensors={'demand': demand_sensor,
                                  'biogas_SOC': storage_sensor})
        self.engine_name = engine_name
        self.biogas_soc_on_threshold = biogas_soc_on_threshold
        self.biogas_soc_off_threshold = biogas_soc_off_threshold
        self.engine_is_running = False  # Memoria dello stato del motore

    def _compute_action(self, state):
        """
        Compute the engine on/off action from the demand and the biogas SOC hysteresis.

        Returns
        -------
        dict
            ``{engine_name: 1.0 | 0.0}``, a dimensionless on/off command `-`.
        """
        demand = abs(self.obs['demand'])
        biogas_soc = self.obs['biogas_SOC']
        
        if not self.engine_is_running:
            if demand > 0 and biogas_soc >= self.biogas_soc_on_threshold:
                self.engine_is_running = True
        else:
            if biogas_soc <= self.biogas_soc_off_threshold:
                self.engine_is_running = False
                
        action = 1.0 if self.engine_is_running else 0.0
        return {self.engine_name: action}

from energy_system_control.controllers.base import Controller
from energy_system_control.sim.state import SimulationState

class BiogasEngineRuleBasedController(Controller):
    """
    System controller for a hybrid system composed of the following components:
    * An inverter
    * An engine
    * A battery
    * PV panel(s)
    * One or more electricity demands
    
    The controller is meant for a case where biogas is available, and is based on the following logic:
    * If the battery SOC is below a certain threshold, the engine is turned on.
    * The engine uses biogas if available, if not it uses any other fuel
    * When the SOC of the biogas storage is above a certain threshold, the engine is turned on to avoid methane emisssions

    The engine load is modulated between ``min_engine_load_factor`` and 1.0
    (fractions of ``engine_p_el_design`` `-`) following the net deficit
    ``total_demand - total_PV_power`` `kW`, where the total demand also
    includes the heat-pump electric demand ``hp_action * hp_p_el_design`` `kW`
    read from ``state.control_actions``. Minimum ON/OFF times of the engine are
    enforced through the base class dynamic limitations.

    The action returned by :meth:`get_action` is a dictionary
    ``{engine_name: load_factor `-` in [min_engine_load_factor, 1.0] or 0.0,
    '<battery_name>_charger': net_balance `kW`}``; the charger action is
    positive when charging (power entering the battery).
    """
    def __init__(self, name: str, 
                 battery_name: str, 
                 engine_name: str, 
                 battery_soc_sensor: str, 
                 biogas_soc_sensor: str,
                 electricity_demand_sensor: str,
                 #hp_demand_sensor: str,
                 pv_power_sensors: Dict[str, str],
                 net_power_activation: float,
                 engine_p_el_design: float,
                 hp_component_name: str,
                 hp_p_el_design: float,
                 min_battery_soc_activation: float = 0.2,
                 maximum_battery_soc: float = 0.95,          # SOC desiderato per la batteria in ricarica
                 min_engine_load_factor: float = 0.15,     # Carico minimo tecnico (es. 15% di P_el_design)
                 biogas_soc_on_threshold: float = 0.8,
                 biogas_soc_off_threshold: float = 0.2,
                 min_time_on_h: float = 1.0,
                 min_time_off_h: float = 0.0): 
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        battery_name : str
            Name of the battery; its charger is assumed to be named
            ``'<battery_name>_charger'``.
        engine_name : str
            Name of the controlled engine component.
        battery_soc_sensor : str
            Name of the sensor reading the battery SOC `-`, stored under the
            variable 'battery_SOC'.
        biogas_soc_sensor : str
            Name of the sensor reading the biogas storage SOC `-`, stored
            under the variable 'biogas_SOC'.
        electricity_demand_sensor : str
            Name of the sensor reading the electricity demand `kW`, stored
            under the variable 'electricity_demand' (the absolute value is
            used).
        pv_power_sensors : dict of str to str
            Dictionary mapping a label to the name of a PV power sensor; each
            sensor reads a power `kW` and is stored under the variable
            'PV_power_<label>' (absolute values are summed).
        net_power_activation : float
            Minimum net power deficit `kW` required to start the engine.
        engine_p_el_design : float
            Design electric power of the engine `kW`.
        hp_component_name : str
            Name of the heat pump component whose current action is read from
            ``state.control_actions`` to estimate its electric demand.
        hp_p_el_design : float
            Electric power absorbed by the heat pump at full load `kW`.
        min_battery_soc_activation : float, optional
            Battery SOC `-` at or below which the engine is started. Defaults
            to 0.2.
        maximum_battery_soc : float, optional
            Target battery SOC `-` used for the charging term of the modulated
            load. Defaults to 0.95.
        min_engine_load_factor : float, optional
            Minimum engine load as a fraction of ``engine_p_el_design`` `-`;
            also used as minimum load by the base class ON/OFF limitations.
            Defaults to 0.15.
        biogas_soc_on_threshold : float, optional
            Biogas storage SOC `-` required to start the engine. Defaults to
            0.8.
        biogas_soc_off_threshold : float, optional
            Biogas storage SOC `-` at or below which the running engine is
            stopped. Defaults to 0.2.
        min_time_on_h : float, optional
            Minimum time the engine must stay ON before being turned OFF again
            `h`, converted to `s` multiplying by 3600. Defaults to 1.0.
        min_time_off_h : float, optional
            Minimum time the engine must stay OFF before being turned ON again
            `h`, converted to `s` multiplying by 3600. Defaults to 0.0.
        """
        self.battery_charger_name = f"{battery_name}_charger"
        sensors = {'electricity_demand': electricity_demand_sensor, 'battery_SOC': battery_soc_sensor, 'biogas_SOC': biogas_soc_sensor}
        for value_name, sensor_name in pv_power_sensors.items():
            sensors.update({f'PV_power_{value_name}': sensor_name})
        
        super().__init__(name=name,
                         controlled_components=[self.battery_charger_name, engine_name],
                         sensors=sensors,
                         minimum_time_off_h={engine_name: min_time_off_h},
                         minimum_time_on_h={engine_name: min_time_on_h},
                         minimum_load = {engine_name: min_engine_load_factor})
        
        self.battery_name = battery_name
        self.engine_name = engine_name
        self.hp_component_name = hp_component_name
        self.hp_p_el_design = hp_p_el_design
        
        self.net_power_activation = net_power_activation
        self.min_battery_soc_activation = min_battery_soc_activation
        self.target_battery_soc = maximum_battery_soc
        self.min_engine_load_factor = min_engine_load_factor
        self.biogas_soc_on_threshold = biogas_soc_on_threshold
        self.biogas_soc_off_threshold = biogas_soc_off_threshold
        
        self.engine_p_el_design = engine_p_el_design
        self.engine_is_running = False

    def initialize(self, ctx: InitContext):
        """
        Bind components/sensors and additionally read the charger power limits.

        Parameters
        ----------
        ctx : InitContext
            Initialization context providing access to the environment; the
            maximum charging/discharging powers `kW` of the battery charger
            are read from ``ctx.environment.components``.
        """
        super().initialize(ctx)
        # Reads data from the battery charger and discharger
        self.max_battery_charging_power = ctx.environment.components[self.battery_charger_name].max_charging_power
        self.max_battery_discharging_power = ctx.environment.components[self.battery_charger_name].max_discharging_power

    def _compute_modulated_load(self, net_deficit: float, battery_soc: float) -> float:
        """
        Calcola il fattore di carico parziale alfa compreso tra [min_engine_load_factor, 1.0]

        In English: compute the partial load factor alpha in
        [min_engine_load_factor, 1.0] from the net deficit `kW` and the
        battery SOC `-`, adding a charging term proportional to the SOC error
        when the SOC is below the target.
        """
        # following the instantaneous net deficit
        required_power = max(0.0, net_deficit)
        
        # battery charging: adding power proportional to the SOC error if below target
        if battery_soc < self.target_battery_soc:
            soc_error = (self.target_battery_soc - battery_soc) / self.target_battery_soc
            required_power += self.max_battery_charging_power * soc_error
            
        # load factor: converting required power to a load factor between min_engine_load_factor and 1.0
        load_factor = required_power / self.engine_p_el_design
        return min(max(load_factor, self.min_engine_load_factor), 1.0)

    def _compute_action(self, state: SimulationState, **kwargs):
        """
        Compute the desired (theoretical) action before dynamic limitations.

        Parameters
        ----------
        state : SimulationState
            Current simulation state; ``state.control_actions`` provides the
            current action of the heat pump component.
        **kwargs
            Extra keyword arguments (unused).

        Returns
        -------
        dict
            ``{engine_name: load_factor `-` or 0.0, battery_charger_name:
            previous charger action `kW`}``.
        """
        # read sensors and calculate net_deficit
        electricity_demand = abs(self.obs.get('electricity_demand', 0.0))
        hp_action = state.control_actions.get(self.hp_component_name, 0.0)
        hp_demand = hp_action * self.hp_p_el_design
        total_demand = electricity_demand + hp_demand 

        total_pv_power = sum([abs(self.obs[x]) for x in self.obs.keys() if "PV_power" in x])

        battery_soc = self.obs['battery_SOC']  
        biogas_soc = self.obs['biogas_SOC']
        
        net_deficit = total_demand - total_pv_power

        # engine on/off logic with power modulation
        if not self.engine_is_running:
            # start-up conditions
            if (net_deficit >= self.net_power_activation and 
                battery_soc <= self.min_battery_soc_activation and 
                biogas_soc >= self.biogas_soc_on_threshold):
                engine_action = self._compute_modulated_load(net_deficit, battery_soc)
            else:
                engine_action = 0.0
        else:
            # shut-down and maintenance conditions
            if biogas_soc <= self.biogas_soc_off_threshold:
                engine_action = 0.0
            elif net_deficit < self.net_power_activation and battery_soc >= self.target_battery_soc:
                engine_action = 0.0
            else:
                engine_action = self._compute_modulated_load(net_deficit, battery_soc)
            
        # preparation of the desired (theoretical) action
        action = {
            self.engine_name: engine_action,
            self.battery_charger_name: self.previous_action.get(self.battery_charger_name, 0.0)
        }
        
        return action

    def get_action(self, state: SimulationState, **kwargs):
        """
        Compute the final action: dynamic limitations are applied to the
        desired action, the engine state is updated, and the battery charger
        action is set to the net power balance `kW` using the limited engine
        action.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.
        **kwargs
            Extra keyword arguments forwarded to :meth:`_compute_action`.

        Returns
        -------
        dict
            ``{engine_name: load_factor `-` in [min_engine_load_factor, 1.0]
            or 0.0, battery_charger_name: net_balance `kW`}``, the charger
            action being positive when charging. The dictionary is also stored
            in ``self.previous_action``.
        """
        # calculate the desired theoretical action
        desired_action = self._compute_action(state, **kwargs)
        
        # apply dynamic limitations (minimum ON/OFF times)
        limited_action = self.check_dynamic_limitations(state, desired_action)
        
        # extract the final engine action post-limitations
        final_engine_action = limited_action[self.engine_name]
        
        # update engine state based on the actual action
        self.engine_is_running = (final_engine_action > 0.0)

        # calculate the final battery output
        electricity_demand = abs(self.obs.get('electricity_demand', 0.0))
        hp_action = state.control_actions.get(self.hp_component_name, 0.0)
        hp_demand = hp_action * self.hp_p_el_design
        total_demand = electricity_demand + hp_demand 
        
        total_pv_power = sum([abs(self.obs[x]) for x in self.obs.keys() if "PV_power" in x])

        # update balance for the battery controller using the limited action
        engine_power = self.engine_p_el_design * final_engine_action
        net_balance = total_pv_power + engine_power - total_demand
        
        limited_action[self.battery_charger_name] = net_balance
        
        # save and return the final action
        self.previous_action = limited_action
        return limited_action

class ModulatingFlareController(Controller):
    """
    Controller for an emergency flare that modulates its opening based on the SOC of a biogas storage unit.
    The flare opens proportionally to the amount by which the SOC exceeds a defined activation threshold, 
    using a proportional gain to determine the degree of opening. The flare remains closed when the SOC is 
    below the activation threshold.

    The control law is ``action = min(1.0, max(0.0, Kp * (SOC - soc_activation)))``.

    The action returned by :meth:`get_action` is ``{flare_name: opening `-`}``,
    a dimensionless valve opening in [0.0, 1.0].
    """
    def __init__(self, name: str, flare_name: str, biogas_soc_sensor: str, 
                 soc_activation: float = 0.98, Kp: float = 50.0):
        """
        Parameters
        ----------
        name : str
            Name of the controller `-`.
        flare_name : str
            Name of the emergency flare component controlled by this
            controller.
        biogas_soc_sensor : str
            Name of the sensor that reads the SOC `-` of the BiogasStorage,
            stored under the variable 'biogas_SOC'.
        soc_activation : float, optional
            SOC threshold `-` above which the flare begins to open. Defaults
            to 0.98.
        Kp : float, optional
            Proportional gain `-`. With Kp=50, a +2% error (i.e., SOC=1.00)
            opens the valve to 100% (1.0). Defaults to 50.0.
        """
        super().__init__(name=name,
                         controlled_components=[flare_name],
                         sensors={'biogas_SOC': biogas_soc_sensor})
        self.flare_name = flare_name
        self.soc_activation = soc_activation
        self.Kp = Kp

    def _compute_action(self, state: SimulationState):
        """
        Compute the flare opening as a proportional response to the SOC excess.

        Returns
        -------
        dict
            ``{flare_name: opening `-`}`` in [0.0, 1.0]; 0.0 when the SOC is at
            or below ``soc_activation``.
        """
        soc = self.obs['biogas_SOC']
        
        if soc <= self.soc_activation:
            action = 0.0
        else:
            # calculate the error as the difference between current SOC and activation threshold
            error = soc - self.soc_activation
            
            # calculate the action using proportional control
            action = error * self.Kp
            
            # limit the action to the range [0.0, 1.0] for safety
            action = min(1.0, max(0.0, action))
                
        return {self.flare_name: action}