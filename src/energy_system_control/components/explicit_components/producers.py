"""
Explicit producer components: constant-power producers and anaerobic digester.

This module implements the production side of the explicit components, i.e.
the components that inject energy into the system at every simulation step.
Following the package sign convention, a flow is positive when it enters the
component and negative when it leaves it; producers therefore write negative
flows on their port (the produced energy leaves the component).

Classes
-------
Producer
    Base class for all producers (port creation).
ConstantPowerProducer
    Producer with a constant power value.
AnaerobicDigester
    Biogas producer with constant or time-series biogas rate and methane
    fraction, with CSV/DataFrame constructors.
AnaerobicDigesterFromData
    Backwards-compatible alias constructing an AnaerobicDigester from data
    files.
"""
import pandas as pd
import os
from datetime import datetime
import numpy as np

from energy_system_control.components.base import ExplicitComponent
from energy_system_control.sim.state import SimulationState
from energy_system_control.constants.fluids import Methane, CarbonDioxide
from energy_system_control.core.base_classes import TimeSeriesData
from energy_system_control.helpers import TimeAlignment, VolumeFlowUnits
from energy_system_control.core.base_classes import InitContext


class Producer(ExplicitComponent):
    """
    Base class for producer components.

    A producer is an explicit component with a single port named
    '<name>_<production_type>_port' of type 'production_type'. Sign convention:
    a flow is positive when it enters the component, negative when it leaves;
    producers write negative flows (the produced energy leaves the component).
    """
    port_name: str
    production_type: str
    def __init__(self, name: str, production_type: str):
        """
        Parameters
        ----------
        name : str
            Name of the component; the port is named
            '<name>_<production_type>_port'.
        production_type : str
            Type of the produced flow (e.g. 'electricity', 'biogas'); also the
            port type and the flow layer written at each step.
        """
        self.production_type = production_type
        self.port_name = f'{name}_{self.production_type}_port'
        super().__init__(name, {self.port_name: self.production_type})


class ConstantPowerProducer(Producer):
    """
    Producer with a constant power value.

    At each step the port flow is set to -power `kW`, i.e. negative because
    the produced energy leaves the component (package sign convention).
    """
    def __init__(self, name: str, production_type: str, power: float):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        production_type : str
            Type of the produced flow (e.g. 'electricity').
        power : float
            Constant produced power `kW`, as a positive magnitude; the flow
            written on the port is -power `kW`.
        """
        super().__init__(name, production_type)
        self.power = power  # 
    
    def step(self, state: SimulationState, action = None): 
        """
        Write the produced power on the port: flows[production_type] =
        -power `kW` (negative = leaving the component). action is not used.
        """
        self.ports[self.port_name].flows[self.production_type] = -self.power  # Since it is a producer, the net energy flow is always negative

class AnaerobicDigester(Producer):
    """
    Model of an anaerobic digester producing biogas.

    The digester produces a biogas flow with a given methane fraction. The
    production is either constant (constant_biogas_rate,
    constant_methane_fraction) or driven by time series (biogas_rate_ts_data,
    methane_fraction_ts_data). The port is a BiogasPort with layers 'mass',
    'volume' and 'chemical_energy', and attributes LHV, density and
    methane_fraction.

    Internal state and port flows use SI units, with power in kW and energy in
    kJ: biogas_rate [m³/s], mass_flow `kg/s`, chemical_power `kW`,
    biogas_LHV `kJ/kg`, biogas_density [kg/m³]. At each step the flows written
    on the port are negative (the produced biogas leaves the component):
    flows['mass'] = -mass_flow, flows['volume'] = -biogas_rate,
    flows['chemical_energy'] = -chemical_power.

    Biogas properties are computed from the methane volume fraction x_ch4:
    density = x_ch4*rho_CH4 + (1-x_ch4)*rho_CO2 [kg/m³], methane mass fraction
    = x_ch4*rho_CH4/density `-`, LHV = methane mass fraction * Methane.LHV
    `kJ/kg`.
    """
    biogas_rate: float
    constant_biogas_rate: float
    biogas_rate_data: np.array
    biogas_rate_ts_data: TimeSeriesData
    methane_fraction: float
    constant_methane_fraction: float
    methane_fraction_data: np.array
    methane_fraction_ts_data: TimeSeriesData

    def __init__(self,
                 name: str,
                 constant_biogas_rate: float | None = None,
                 constant_methane_fraction: float | None = None,
                 biogas_rate_ts_data: TimeSeriesData | None = None,
                 methane_fraction_ts_data: TimeSeriesData | None = None):
        """
        The class can be instantiated directly with constant production values,
        from already prepared time series, or constructed using one of the
        alternative constructors:

            AnaerobicDigester(name, constant_biogas_rate=..., constant_methane_fraction=...)
            AnaerobicDigester(name, biogas_rate_ts_data=..., methane_fraction_ts_data=...)
            AnaerobicDigester.from_csv(name, path)
            AnaerobicDigester.from_dataframe(name, df)

        Parameters
        ----------
        name : str
            Name of the component.
        constant_biogas_rate : float | None, optional
            Constant biogas volume flow [L/h], converted internally to m³/s
            (divided by 3600 and by 1000). Used when biogas_rate_ts_data is
            not provided. Defaults to None.
        constant_methane_fraction : float | None, optional
            Constant methane volume fraction of the biogas produced `-`
            (vol/vol), must be between 0 and 1. Used when
            methane_fraction_ts_data is not provided. Defaults to None.
        biogas_rate_ts_data : TimeSeriesData | None, optional
            Time series of the biogas volume flow; use var_type='volume_flow'
            with var_unit in VolumeFlowUnits ('l/h', 'm3/h', 'l/s', 'm3/s'),
            converted to m³/s at resampling. If provided, the digester
            production is data-driven. Defaults to None.
        methane_fraction_ts_data : TimeSeriesData | None, optional
            Time series of the methane fraction of the biogas produced `-`
            (var_type='adimensional'). Defaults to None.

        Notes
        -----
        For each quantity, the constant value and the time series cannot both
        be defined (checked at initialize()).
        """
        super().__init__(name, "biogas")

        self.constant_biogas_rate = constant_biogas_rate
        if self.constant_biogas_rate is not None:
             self.constant_biogas_rate = self.constant_biogas_rate / 3_600 / 1_000  # Internal data are always expressed in SI Units, hence conversion happens between l/h to m3/s
        self.biogas_rate_ts_data = biogas_rate_ts_data

        self.constant_methane_fraction = constant_methane_fraction
        self.methane_fraction_ts_data = methane_fraction_ts_data

    def create_ports(self):
        # 1. Chiama il metodo originale per creare materialmente la porta
        ports = super().create_ports()   
        return ports

    @property
    def biogas_density(self) -> float:
        """Biogas density [kg/m³] from the methane volume fraction (ideal-mixture rule)."""
        x_ch4 = self.methane_fraction
        x_co2 = 1.0 - x_ch4
        return (x_ch4 * Methane.rho + x_co2 * CarbonDioxide.rho)

    @property
    def methane_mass_fraction(self) -> float:
        """Methane mass fraction `-` of the biogas."""
        return (self.methane_fraction * Methane.rho) / self.biogas_density

    @property
    def biogas_LHV(self) -> float:
        """Biogas lower heating value `kJ/kg` (methane mass fraction times Methane.LHV)."""
        return (self.methane_mass_fraction * Methane.LHV)

    @property
    def biogas_rate_m3_h(self) -> float:
      """Biogas volume flow [m³/h] (internal value in m³/s times 3600)."""
      # Conversione corretta: da m^3/h a m^3/s (diviso per 3600)
      return self.biogas_rate * 3600.0

    @property
    def biogas_rate_l_h(self) -> float:
     """Biogas volume flow [L/h] (internal value in m³/s times 3600*1000)."""
     # Moltiplichiamo i m^3/h per 1000
     return self.biogas_rate * 3600.0 * 1000.0

    @property
    def mass_flow(self) -> float:
         """Biogas mass flow `kg/s` (volume flow times density)."""
         # Ora possiamo usare la proprietà corretta
         return self.biogas_rate * self.biogas_density
    
    @property
    def chemical_power(self) -> float:
        """Biogas chemical power `kW` (mass flow `kg/s` times LHV `kJ/kg`)."""
        return self.mass_flow * self.biogas_LHV

    def initialize(self, init_context: InitContext):
        """
        Build the biogas-rate and methane-fraction arrays over the simulation
        time vector (from the time series if provided, otherwise by repeating
        the constant value), validate that the methane fraction lies within
        [0, 1], and initialize the current biogas_rate [m³/s] and
        methane_fraction `-` to the first values.
        """
        super().initialize(init_context)
        # Saving the actual used data for the biogas generation
        if self.biogas_rate_ts_data is not None:
            self.biogas_rate_data = self.biogas_rate_ts_data.data
            if self.constant_biogas_rate is not None:
                raise Warning("biogas_rate and biogas_rate_ts_data cannot be both defined at the same time")
        else:
            self.biogas_rate_data = np.array([self.constant_biogas_rate] * len(init_context.state.time_vector))
        # Saving the actual used data for the biogas generation
        if self.methane_fraction_ts_data is not None:
            self.methane_fraction_data = self.methane_fraction_ts_data.data
            if self.constant_methane_fraction is not None:
                raise Warning("methane_fraction and methane_fraction_ts_data cannot be both defined at the same time")
        else:
            self.methane_fraction_data = np.array([self.constant_methane_fraction] * len(init_context.state.time_vector))
        
        # Check on values
        if (sum(self.methane_fraction_data < 0) + sum(self.methane_fraction_data > 1)) > 0:
            raise ValueError("methane_fraction must be between 0 and 1")
        if sum(self.methane_fraction_data < 0) > 0:
            raise ValueError("biogas_rate must be >= 0") 

        # Initializing
        self.biogas_rate = self.biogas_rate_data[0]
        self.methane_fraction = self.methane_fraction_data[0]

    def step(self, state, action=None):
        """
        Update the production at the current time step and write the port
        flows.

        Sets methane_fraction `-` and biogas_rate [m³/s] from the data arrays
        at state.time_id, updates the port attributes (methane_fraction `-`,
        LHV `kJ/kg`, density [kg/m³]) and writes the negative flows of the
        produced biogas: flows['mass'] = -mass_flow `kg/s`, flows['volume'] =
        -biogas_rate [m³/s], flows['chemical_energy'] = -chemical_power `kW`
        (negative = leaving the component). action is not used.
        """
        self.methane_fraction = self.methane_fraction_data[state.time_id]
        self.biogas_rate = self.biogas_rate_data[state.time_id]

        port = self.ports[self.port_name]
        port.methane_fraction = self.methane_fraction
        port.LHV = self.biogas_LHV
        port.density = self.biogas_density

        port.flows["mass"] = -self.mass_flow
        port.flows["volume"] = -self.biogas_rate
        port.flows["chemical_energy"] = -self.chemical_power

    def set_inherited_port_values(self, state: SimulationState):
        """
        Propagate the thermodynamic properties of the produced biogas (methane
        fraction `-`, LHV `kJ/kg`, density `kg/m3`) to the downstream
        connected port (e.g. a BiogasStorage), both as port attributes and as
        a nested dictionary {port_name: {'methane_fraction', 'LHV',
        'density'}}.

        Propaga le caratteristiche termodinamiche del biogas generato (frazione di metano, 
        potere calorifico inferiore e densità) alla porta connessa a valle (es. BiogasStorage).
        """
        port = self.ports[self.port_name]
        
        # Aggiornamento locale (opzionale ma consigliato per consistenza)
        port.methane_fraction = self.methane_fraction
        port.LHV = self.biogas_LHV
        port.density = self.biogas_density
        
        # Restituzione nel nuovo formato dizionario annidato
        return {
            self.port_name: {
                'methane_fraction': self.methane_fraction,
                'LHV': self.biogas_LHV,
                'density': self.biogas_density
            }
        }

    @classmethod
    def from_csv(cls,
                 name: str,
                 path: str | None = None,
                 time_alignment: TimeAlignment = "yearly",
                 date_format: str = "%Y%m%d:%H%M",
                 rescale_factor: float = 1.0,
                 volume_flow_unit: VolumeFlowUnits = 'l/h',
                 volume_flow_column_name: str = "Produzione biogas[L/h]",
                 methane_fraction_column_name: str = "contenuto metano in biogas prodotto",
                 **kwargs):
        """
        Create an AnaerobicDigester object from a CSV file.

        The file must be semicolon-separated (';') with '.' as decimal
        separator; the first column is used as the datetime index, parsed
        with date_format and set as UTC, then sorted.

        Parameters
        ----------
        name : str
            Name of the component.
        path : str | None, optional
            Path to the CSV file. Defaults to None (a ValueError is raised if
            not provided).
        time_alignment : TimeAlignment, optional
            How the data timestamps are aligned to the simulation start:
            'datetime' (exact timestamp), 'yearly' (month/day/time, year
            ignored), 'daily' (time of day only). Defaults to "yearly".
        date_format : str, optional
            strftime format of the datetime index in the CSV file. Defaults to
            "%Y%m%d:%H%M".
        rescale_factor : float, optional
            Dimensionless factor `-` multiplying the biogas volume flow data.
            Defaults to 1.0.
        volume_flow_unit : VolumeFlowUnits, optional
            Unit of the biogas volume flow column, one of 'l/h', 'm3/h',
            'l/s', 'm3/s'. Defaults to 'l/h'.
        volume_flow_column_name : str, optional
            Name of the column containing the biogas volume flow.
            Defaults to "Produzione biogas[L/h]".
        methane_fraction_column_name : str, optional
            Name of the column containing the methane fraction `-` of the
            biogas produced. Defaults to "contenuto metano in biogas
            prodotto".
        **kwargs
            Additional arguments passed to AnaerobicDigester.

        Returns
        -------
        AnaerobicDigester
            The constructed digester object.
        """
        if path is None:
            raise ValueError("'path' or both 'data_path' and 'filename' must be provided")
        # reading the csv file in pure text format, without any parsing of the index as datetime
        data = pd.read_csv(path, sep=";", decimal=".", index_col=0)
        # we force the index to be a datetime object
        data["time"] = pd.to_datetime(data.index, format=date_format, utc=True)
        data = data.set_index("time").sort_index()

        return cls.from_dataframe(
            name=name,
            df=data,
            time_alignment=time_alignment,
            rescale_factor=rescale_factor,
            volume_flow_unit = volume_flow_unit,
            volume_flow_column_name=volume_flow_column_name,
            methane_fraction_column_name=methane_fraction_column_name,
            **kwargs)

    @classmethod
    def from_dataframe(cls,
                       name: str,
                       df: pd.DataFrame,
                       time_alignment: TimeAlignment = "yearly",
                       rescale_factor: float = 1.0,
                       volume_flow_unit: VolumeFlowUnits = "l/h",
                       volume_flow_column_name: str = "Produzione biogas[L/h]",
                       methane_fraction_column_name: str = "contenuto metano in biogas prodotto",
                       **kwargs):
        """
        Create an AnaerobicDigester object from a pandas DataFrame.

        Parameters
        ----------
        name : str
            Name of the component.
        df : pd.DataFrame
            Pandas DataFrame containing the data, indexed by datetime, with
            one column for the biogas volume flow and one for the methane
            fraction.
        time_alignment : TimeAlignment, optional
            How the data timestamps are aligned to the simulation start:
            'datetime' (exact timestamp), 'yearly' (month/day/time, year
            ignored), 'daily' (time of day only). Defaults to "yearly".
        rescale_factor : float, optional
            Dimensionless factor `-` multiplying the biogas volume flow data.
            Defaults to 1.0.
        volume_flow_unit : VolumeFlowUnits, optional
            Unit of the biogas volume flow column, one of 'l/h', 'm3/h',
            'l/s', 'm3/s'. Defaults to "l/h".
        volume_flow_column_name : str, optional
            Name of the column containing the biogas volume flow.
            Defaults to "Produzione biogas[L/h]".
        methane_fraction_column_name : str, optional
            Name of the column containing the methane fraction `-` of the
            biogas produced. Defaults to "contenuto metano in biogas
            prodotto".
        **kwargs
            Additional arguments passed to AnaerobicDigester.

        Returns
        -------
        AnaerobicDigester
            The constructed digester object (the volume flow series is stored
            with var_type='volume_flow' and the methane fraction series with
            var_type='adimensional').
        """
        data_volume_flow = df[volume_flow_column_name] * rescale_factor
        data_methane_fraction = df[methane_fraction_column_name]

        # Time series of the biogas volume flow, in L/h
        volume_flow_data = TimeSeriesData(
            raw=data_volume_flow,
            var_type="volume_flow",
            var_unit=volume_flow_unit,
            time_alignment=time_alignment,
        )

        # Time series of the methane fraction of the biogas produced
        methane_fraction_data = TimeSeriesData(
            raw=data_methane_fraction,
            var_type="adimensional",
            var_unit="adimensional",
            time_alignment=time_alignment,
        )

        return cls(
            name=name,
            biogas_rate_ts_data=volume_flow_data,
            methane_fraction_ts_data=methane_fraction_data,
            **kwargs)


    def resample_data(self, time_step_h: float, simulation_end_h: float, simulation_start_datetime: datetime | None = None):
        """
        Resample the biogas-rate and methane-fraction time series (if present)
        to the simulation grid.

        Parameters
        ----------
        time_step_h : float
            Simulation time step `h`.
        simulation_end_h : float
            End of the simulation `h` (used to repeat/trim the input data).
        simulation_start_datetime : datetime | None, optional
            Start datetime of the simulation, used for time alignment.
            Defaults to None.
        """
        if self.biogas_rate_ts_data is not None:
            self.biogas_rate_ts_data.resample(
                time_step_h=time_step_h,
                simulation_end_h=simulation_end_h,
                simulation_start_datetime=simulation_start_datetime)
        if self.methane_fraction_ts_data is not None:
            self.methane_fraction_ts_data.resample(
                time_step_h=time_step_h,
                simulation_end_h=simulation_end_h,
                simulation_start_datetime=simulation_start_datetime)

class AnaerobicDigesterFromData(AnaerobicDigester):
    """
    Backwards-compatible alias constructing an AnaerobicDigester from data
    files, forwarding name, data_path and filename to the file-based
    constructor of AnaerobicDigester.

    Parameters
    ----------
    name : str
        Name of the component.
    data_path : str
        Path to the directory containing the data file.
    filename : str
        Name of the data file.
    **kwargs
        Additional arguments passed to the AnaerobicDigester file-based
        constructor (e.g. time_alignment, date_format, rescale_factor,
        volume_flow_unit, column names).

    Notes
    -----
    The constructor calls AnaerobicDigester.from_data(); in the current
    codebase the file-based constructors are from_csv and from_dataframe.
    """

    def __init__(self,
                 name: str,
                 data_path: str,
                 filename: str,
                 **kwargs):
        obj = AnaerobicDigester.from_data(
            name=name,
            data_path=data_path,
            filename=filename,
            **kwargs,
        )
        self.__dict__.update(obj.__dict__)
