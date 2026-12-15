"""
Biogas storage units.

Main classes:
- BiogasStorage: biogas storage tracking separate CH4 and CO2 mass balances, with
  one input port (from the digester), one output port (to the engine/boiler) and
  one flare port for the discharge of excess gas.
"""

from energy_system_control.components.base import StorageUnit
from energy_system_control.helpers import *
from energy_system_control.core.base_classes import InitContext
from energy_system_control.constants import METHANE, CARBON_DIOXIDE
from energy_system_control.sim.state import SimulationState

class BiogasStorage(StorageUnit):
    """
    Biogas storage with separate CH4 and CO2 mass balances.

    Ports (all of type 'biogas'): '<name>_input' (gas entering from the digester),
    '<name>_output' (gas to the engine/boiler) and '<name>_flare_output' (excess gas
    flared). Sign convention: on the input port a positive 'mass' flow [kg/s] is gas
    entering the storage; on the output/flare ports the withdrawn gas appears as a
    negative 'chemical_energy' flow [kW], converted to a mass flow via the current
    biogas LHV [kJ/kg].

    The gas mixture properties (density [kg/m3], LHV [kJ/kg], methane fraction [-])
    are computed from the current CH4/CO2 composition using the METHANE and
    CARBON_DIOXIDE constants (rho [kg/m3], MW [kg/kmol], LHV [kJ/kg]). The state of
    charge is SOC = stored gas volume / capacity [-].
    """

    def __init__(self, name: str, capacity: float, initial_soc: float = 0.0, initial_methane_fraction: float = 0.5):
        """
        Biogas storage with CH4 and CO2 mass balances,
        equipped with an output port for the engine and one for the discharge of the excess gas.

        Parameters
        ----------
        name : str
            Name of the component.
        capacity : float
            Volumetric capacity of the storage [m3]. Must be positive.
        initial_soc : float, optional
            Initial state of charge [-], i.e. fraction of the volumetric capacity filled
            with gas at simulation start (SOC = stored volume / capacity). Must be
            between 0 and 1. Defaults to 0.0.
        initial_methane_fraction : float, optional
            Initial methane fraction of the biogas in the storage [vol/vol, i.e. mol/mol].
            Must be between 0 and 1. Defaults to 0.5.

        Raises
        ------
        ValueError
            If capacity <= 0, or if initial_soc or initial_methane_fraction are not
            within [0, 1].
        """

        
        # 1. INPUT VALIDATION
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        if not 0.0 <= initial_soc <= 1.0:
            raise ValueError("initial_soc must be between 0 and 1.")
        if not 0.0 <= initial_methane_fraction <= 1.0:
            raise ValueError("initial_methane_fraction must be between 0 and 1.")

        self.capacity = float(capacity)
        self.SOC_0 = float(initial_soc)
        self.SOC = float(initial_soc)

        # 2. DEFINIZIONE DELLE PORTE
        self.input_port_name = f"{name}_input"
        self.output_port_name = f"{name}_output"
        self.flare_port_name = f"{name}_flare_output"

        # REGISTRAZIONE DELLE 3 PORTE NELLA CLASSE MADRE
        super().__init__(name, {
            self.input_port_name: "biogas", 
            self.output_port_name: "biogas",
            self.flare_port_name: "biogas"
        })

        # 3. INITIAL GAS COMPOSITION
        x_ch4 = float(initial_methane_fraction)
        x_co2 = 1.0 - x_ch4

        self._initial_density = (x_ch4 * METHANE.rho + x_co2 * CARBON_DIOXIDE.rho)

        # 4. INITIAL MASS CALCULATION
        initial_volume = self.SOC_0 * self.capacity
        initial_total_mass = (initial_volume * self._initial_density)

        mean_molecular_weight = (x_ch4 * METHANE.MW + x_co2 * CARBON_DIOXIDE.MW)
        if mean_molecular_weight > 0:
            initial_ch4_mass_fraction = (x_ch4 * METHANE.MW / mean_molecular_weight)
        else:
            initial_ch4_mass_fraction = 0.0

        self.ch4_mass = (initial_total_mass * initial_ch4_mass_fraction)
        self.co2_mass = (initial_total_mass - self.ch4_mass)


    # --- PROPERTIES ---

    @property
    def total_mass(self) -> float:
        """Total mass of gas stored in the storage (CH4 + CO2) [kg]."""
        return self.ch4_mass + self.co2_mass

    @property
    def methane_mass_fraction(self) -> float:
        """Methane mass fraction of the stored biogas [kg/kg, -]."""
        if self.total_mass <= 0:
            return 0.0
        return self.ch4_mass / self.total_mass

    @property
    def methane_fraction(self) -> float:
        """Methane mole (volume) fraction of the stored biogas [mol/mol, -]."""
        n_ch4 = self.ch4_mass / METHANE.MW
        n_co2 = self.co2_mass / CARBON_DIOXIDE.MW
        total_moles = n_ch4 + n_co2
        if total_moles <= 0:
            return 0.0
        return n_ch4 / total_moles

    @property
    def biogas_density(self) -> float:
        """Density of the stored biogas mixture [kg/m3]."""
        if self.total_mass <= 0:
            return (0.5 * METHANE.rho + 0.5 * CARBON_DIOXIDE.rho)
        x_ch4 = self.methane_fraction
        x_co2 = 1.0 - x_ch4
        return (x_ch4 * METHANE.rho + x_co2 * CARBON_DIOXIDE.rho)

    @property
    def biogas_LHV(self) -> float:
        """Lower heating value of the stored biogas [kJ/kg]."""
        return (self.methane_mass_fraction * METHANE.LHV)

    @property
    def volume_m3(self) -> float:
        """Volume occupied by the stored gas at the current density [m3]."""
        density = self.biogas_density
        if density <= 0:
            return 0.0
        return self.total_mass / density


    # --- PORT UPDATE & INITIALIZATION ---

    def _update_output_port(self):
        """Propaga le proprietà del gas su ENTRAMBE le porte di uscita."""
        for p_name in [self.output_port_name, self.flare_port_name]:
            if p_name in self.ports:
                port = self.ports[p_name]
                port.methane_fraction = self.methane_fraction
                port.LHV = self.biogas_LHV
                port.density = self.biogas_density

    def initialize(self, ctx: InitContext):
        """
        Initialize the storage: update SOC and propagate the gas properties
        (methane_fraction, LHV, density) to the output and flare ports.

        Parameters
        ----------
        ctx : InitContext
            Initialization context.
        """
        self._update_soc()
        self._update_output_port()
        super().initialize(ctx)
        self._update_output_port()

    def set_inherited_port_values(self, state: SimulationState):
        """
        Propagate the current gas properties to the output and flare ports.

        Parameters
        ----------
        state : SimulationState
            Current simulation state.

        Returns
        -------
        dict
            For each of the output and flare ports:
            {port_name: {'methane_fraction': [-], 'LHV': [kJ/kg], 'density': [kg/m3]}}.
        """
        self._update_output_port()
        output = {}
        # Segnala all'ambiente le proprietà per entrambe le porte (Motore e Torcia)
        for p_name in [self.output_port_name, self.flare_port_name]:
            if p_name in self.ports:
                output[p_name] = {
                    'methane_fraction': self.methane_fraction,
                    'LHV': self.biogas_LHV,
                    'density': self.biogas_density
                }
        return output

    def _update_soc(self):
        """Update SOC as the stored gas volume divided by the capacity, clipped to [0, 1] [-]."""
        if self.capacity <= 0:
            self.SOC = 0.0
            return
        self.SOC = min(1.0, max(0.0, self.volume_m3 / self.capacity))


    # --- SIMULATION STEP ---

    def step(self, state, action=None):
        """
        Advance the CH4/CO2 mass balances by one time step.

        With dt = state.time_step [s]: gas enters through the input port (positive
        'mass' flow [kg/s], composition given by the port's methane_fraction [-]) and
        leaves through the output and flare ports, where the withdrawal is specified as
        a chemical power (negative 'chemical_energy' flow [kW]) converted to a mass
        flow [kg/s] via the current biogas LHV [kJ/kg]. The outlet mass is capped so
        the stored mass cannot become negative. SOC is updated at the end as the
        stored volume / capacity [-].

        Parameters
        ----------
        state : SimulationState
            Current simulation state; `state.time_step` is the time step [s].
        action : optional
            Not used.

        Raises
        ------
        ValueError
            If state.time_step is negative.
        """
        dt = state.time_step
        if dt < 0:
            raise ValueError("time_step cannot be negative.")

        input_port = self.ports.get(self.input_port_name)
        output_port = self.ports.get(self.output_port_name)
        flare_port = self.ports.get(self.flare_port_name)

        w_ch4_current = self.methane_mass_fraction
        lhv_current = self.biogas_LHV

        # A. GAS INLET (Dal digestore)
        mass_flow_in = max(0.0, input_port.flows.get("mass", 0.0) or 0.0)
        x_ch4_in = getattr(input_port, "methane_fraction", 0.0)
        x_ch4_in = min(1.0, max(0.0, x_ch4_in))
        x_co2_in = 1.0 - x_ch4_in

        mean_mw_in = (x_ch4_in * METHANE.MW + x_co2_in * CARBON_DIOXIDE.MW)
        if mean_mw_in > 0:
            w_ch4_in = (x_ch4_in * METHANE.MW / mean_mw_in)
        else:
            w_ch4_in = 0.0

        delta_mass_in = mass_flow_in * dt

        # B. GAS OUTLET (Somma prelievi: Motore + Torcia)
        chem_energy_engine = (output_port.flows.get("chemical_energy", 0.0) or 0.0) if output_port else 0.0
        chem_energy_flare = (flare_port.flows.get("chemical_energy", 0.0) or 0.0) if flare_port else 0.0
        
        total_energy_flow_out = max(0.0, -chem_energy_engine) + max(0.0, -chem_energy_flare)
        
        if lhv_current > 0:
            mass_flow_out = total_energy_flow_out / lhv_current
        else:
            mass_flow_out = 0.0

        delta_mass_out = min(mass_flow_out * dt, self.total_mass)

        # C. MASS BALANCES UPDATE
        self.ch4_mass += (delta_mass_in * w_ch4_in) - (delta_mass_out * w_ch4_current)
        self.co2_mass += (delta_mass_in * (1.0 - w_ch4_in)) - (delta_mass_out * (1.0 - w_ch4_current))
        
        self._update_soc()