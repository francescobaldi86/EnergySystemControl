"""
Controlled electrical components.

Provides:
- BatteryCharger: controllable power interface between an external electric port and a battery pack.
"""
from energy_system_control.components.base import ControlledComponent
from energy_system_control.sim.state import SimulationState
from energy_system_control.components.storage_units.electric_storage import BatteryPack, LithiumIonBatteryPack

class BatteryCharger(ControlledComponent):
    """
    Controllable charger/discharger interfacing a battery pack with an external electric port.

    The component has two electricity ports: the "main" port (``main_port_name``) facing the
    external system (e.g. the grid) and an internal port (``<name>_port``) facing the battery
    pack. The control action is a power request [kW]: positive values charge the battery
    (power drawn from the main port), negative values discharge it (power delivered to the
    main port), and the realized power is capped by the state-of-charge-dependent limits of
    ``get_maximum_charge_power`` and ``get_maximum_discharge_power``.

    Sign convention: a flow is positive when it enters the component and negative when it
    leaves it. During charging the main-port flow is positive (power absorbed from the
    external side) and the internal-port flow is negative (power delivered to the battery,
    equal to the drawn power times ``efficiency_charge``); during discharging the signs are
    reversed and the power drawn from the battery equals the delivered power divided by
    ``efficiency_discharge``.
    """

    def __init__(self, name, 
                 main_port_name: str, 
                 max_charging_power: float, 
                 max_discharging_power: float,
                 battery_pack: BatteryPack, 
                 efficiency_charge: float = 0.95, 
                 efficiency_discharge: float = 0.97):
        """
        Parameters
        ----------
        name : str
            Name of the component; the internal battery-side port is named ``<name>_port``.
        main_port_name : str
            Name of the electricity port facing the external system (e.g. the grid bus).
        max_charging_power : float
            Maximum charging power that can be drawn from the main port [kW].
        max_discharging_power : float
            Maximum discharging power that can be delivered to the main port [kW].
        battery_pack : BatteryPack
            Battery pack connected to the internal port; its SOC is used to taper the
            charge/discharge power limits (see ``get_maximum_charge_power`` and
            ``get_maximum_discharge_power``).
        efficiency_charge : float, optional
            Charging efficiency [-], i.e. the fraction of the power drawn from the main
            port that is delivered to the battery. Defaults to 0.95.
        efficiency_discharge : float, optional
            Discharging efficiency [-], i.e. the fraction of the power drawn from the
            battery that is delivered to the main port. Defaults to 0.97.
        """
        self.efficiency_charge = efficiency_charge
        self.efficiency_discharge = efficiency_discharge
        self.max_charging_power = max_charging_power
        self.max_discharging_power = max_discharging_power
        self.internal_port_name = f'{name}_port'
        self.main_port_name = main_port_name
        self.battery_pack = battery_pack
        super().__init__(name = name,
                         ports_info = {self.internal_port_name: 'electricity', self.main_port_name: 'electricity'})
        
    def step(self, state: SimulationState, action):
        """
        Compute the electricity flows of both ports for the current time step.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.
        action : float or None
            Requested power [kW]: positive charges the battery, negative discharges it;
            the realized power is capped to ``get_maximum_charge_power`` /
            ``get_maximum_discharge_power``. If None, all electricity flows are set to 0.0.
        """
        if action is None:
            for port in self.ports.values():
                port.flows['electricity'] = 0.0
        elif action >= 0:
            charging_power = min(action, self.get_maximum_charge_power())
            self.ports[self.main_port_name].flows['electricity'] = charging_power
            self.ports[self.internal_port_name].flows['electricity'] = -charging_power * self.efficiency_charge
        else:
            discharging_power = max(action, -self.get_maximum_discharge_power())
            self.ports[self.main_port_name].flows['electricity'] = discharging_power
            self.ports[self.internal_port_name].flows['electricity'] = -discharging_power / self.efficiency_discharge

    def get_maximum_charge_power(self):
        """
        Maximum charging power [kW] at the current state of charge.

        For a LithiumIonBatteryPack, the limit is the constant ``max_charging_power``
        while SOC < SOC_max, then decreases linearly to zero as SOC goes from SOC_max to
        1.0: ``max_charging_power * (1.0 - SOC) / (1.0 - SOC_max)``. For any other battery
        pack the limit is the constant ``max_charging_power``.

        Returns
        -------
        float
            Maximum charging power [kW].
        """
        # In a lithium-ion battery, we assume that the maximum charging power is constant between SOC_min and SOC_max, and then decreases linearly to zero between SOC_max and 1.0
        if isinstance(self.battery_pack, LithiumIonBatteryPack):
            SOC = self.battery_pack.SOC
            SOC_max = self.battery_pack.SOC_max 
            if SOC < SOC_max:
                return self.max_charging_power
            else:
                return self.max_charging_power * (1.0 - SOC) / (1.0 - SOC_max)
        else:  # If it's not lithium-ion, we assume constant max charging power
            return self.max_charging_power
    
    def get_maximum_discharge_power(self):
        """
        Maximum discharging power [kW] at the current state of charge.

        For a LithiumIonBatteryPack, the limit is the constant ``max_discharging_power``
        while SOC > SOC_min, then decreases linearly to zero as SOC goes from SOC_min to
        0.0: ``max_discharging_power * SOC / SOC_min``. For any other battery pack the
        limit is the constant ``max_discharging_power``.

        Returns
        -------
        float
            Maximum discharging power [kW].
        """
        # In a lithium-ion battery, we assume that the maximum discharging power is constant between SOC_min and SOC_max, and then decreases linearly to zero between SOC_min and 0.0
        if isinstance(self.battery_pack, LithiumIonBatteryPack):
            SOC = self.battery_pack.SOC
            SOC_min = self.battery_pack.SOC_min
            if SOC > SOC_min:
                return self.max_discharging_power
            else:
                return self.max_discharging_power * SOC / SOC_min
        else:  # If it's not lithium-ion, we assume constant max discharging power
            return self.max_discharging_power