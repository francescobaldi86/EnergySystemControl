"""
Electric storage units: battery packs.

Main classes:
- BatteryPack: simple battery pack model based on an energy capacity and a state of charge (SOC).
- LithiumIonBatteryPack: battery pack with minimum/maximum SOC bounds (extends BatteryPack).
"""

from energy_system_control.components.base import StorageUnit
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext

class BatteryPack(StorageUnit):
    """
    Simple electric battery pack.

    The stored energy is E = SOC * max_capacity, with max_capacity `kJ` obtained from
    the user-provided capacity `kWh` multiplying by 3600, and SOC dimensionless `-`.
    The single port '<name>_electricity_port' carries the 'electricity' flow `kW`:
    positive when power enters the component (charging), negative when it leaves
    (discharging).
    """
    port_name: str
    self_discharge_rate: float
    max_capacity: float
    SOC_0: float
    SOC: float
    def __init__(self, name, capacity: float, SOC_0: float = 0.5, self_discharge_rate: float = 0.0):
        """
        Model of a simple electric battery pack.

        The stored energy is E = SOC * max_capacity `kJ`, with max_capacity obtained
        from the user-provided capacity `kWh` multiplying by 3600. SOC is dimensionless
        `-`. Sign convention: a positive 'electricity' flow `kW` on the port (power
        entering the component) charges the battery, a negative flow discharges it.

        Parameters
        ----------
        name : str
            Name of the component.
        capacity : float
            Design maximum energy capacity of the battery `kWh`; converted internally
            to `kJ` multiplying by 3600 (stored in max_capacity).
        SOC_0 : float, optional
            Battery state of charge `-` at simulation start. Defaults to 0.5.
        self_discharge_rate : float, optional
            Battery self-discharge rate [1/h], i.e. the fraction of the current charge
            lost per hour; converted internally to [1/s] dividing by 3600.
            Defaults to 0.0 (no self-discharge).
        """
        self.SOC_0 = SOC_0
        self.SOC = None
        self.max_capacity = capacity * 3600  # Energy capacity, in kJ
        self.self_discharge_rate = self_discharge_rate / 3600  # Provided
        self.port_name = f'{name}_electricity_port'
        super().__init__(name, {self.port_name: 'electricity'})
    
    def check_storage_state(self):
        """
        Check that the SOC is within [0, 1].

        Raises
        ------
        ValueError
            If SOC > 1.0 or SOC < 0.0.
        """
        if self.SOC > 1.0:
            raise ValueError(f'Storage unit {self.name} has storage level higher than maximum allowed at time step {self.time}. Observed SOC is {self.SOC} while max value is 1.0')
        elif self.SOC < 0.0:
            raise ValueError(f'Storage unit {self.name} has storage level lower than minimum allowed at time step {self.time}. Observed SOC is {self.SOC} while min value is 0.0')
    
    def verify_connected_components(self):
        """Not implemented for BatteryPack; always raises NotImplementedError."""
        raise(NotImplementedError)

    def initialize(self, ctx: InitContext):
        """
        Initialize the battery at simulation start by setting SOC = SOC_0 `-`.

        Parameters
        ----------
        ctx : InitContext
            Initialization context.
        """
        self.SOC = self.SOC_0
    
    def step(self, state: SimulationState, action):
        """
        Update the state of charge over one time step.

        SOC += electricity_flow `kW` * time_step `s` / max_capacity `kJ`, minus the
        self-discharge. Sign convention: a positive 'electricity' flow on the port
        (power entering the component) charges the battery, a negative flow discharges
        it. Only charging/discharging losses are considered (the losses are lumped in
        the port flow by the connected components).

        Parameters
        ----------
        state : SimulationState
            Current simulation state; `state.time_step` is the time step `s`.
        action : optional
            Not used.

        Raises
        ------
        ValueError
            If the SOC at the start of the step is outside [0, 1] (see check_storage_state).
        """
        # Just considering charging/discharging losses
        self.check_storage_state()
        self.SOC += self.ports[self.port_name].flows['electricity'] * state.time_step / self.max_capacity
        self.SOC -= self.SOC * self.self_discharge_rate / 3600 * self.max_capacity * state.time_step # The self discharge is input in fraction of current capacity per hour
        
    def get_maximum_charge_power(self):
        """Return the maximum charging power of the pack `kW` (attribute max_charging_power)."""
        return self.max_charging_power
    
    def get_maximum_discharge_power(self):
        """Return the maximum discharging power of the pack `kW` (attribute max_discharging_power)."""
        return self.max_discharging_power
    

class LithiumIonBatteryPack(BatteryPack):
    """
    Lithium-ion battery pack: a BatteryPack with minimum and maximum SOC bounds
    (SOC_min, SOC_max `-`) used by the connected charger/controller to limit the
    operating range of the battery.
    """
    SOC_min: float
    SOC_max: float
    def __init__(self, name, capacity: float, SOC_0: float = 0.5, SOC_min: float = 0.3, SOC_max: float = 0.9, self_discharge_rate: float = 0.025/30/24):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        capacity : float
            Design maximum energy capacity of the battery `kWh`; converted internally
            to `kJ` multiplying by 3600 (stored in max_capacity).
        SOC_0 : float, optional
            Battery state of charge `-` at simulation start. Defaults to 0.5.
        SOC_min : float, optional
            Minimum allowed state of charge `-` (lower operating bound). Defaults to 0.3.
        SOC_max : float, optional
            Maximum allowed state of charge `-` (upper operating bound). Defaults to 0.9.
        self_discharge_rate : float, optional
            Battery self-discharge rate [1/h], i.e. the fraction of the current charge
            lost per hour; converted internally to [1/s] dividing by 3600.
            Defaults to 0.025/30/24 (2.5% of charge lost per month, expressed in [1/h]).
        """
        super().__init__(name, capacity, SOC_0, self_discharge_rate)
        self.SOC_min = SOC_min
        self.SOC_max = SOC_max