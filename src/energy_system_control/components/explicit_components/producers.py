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
    port_name: str
    production_type: str
    def __init__(self, name: str, production_type: str):
        self.production_type = production_type
        self.port_name = f'{name}_{self.production_type}_port'
        super().__init__(name, {self.port_name: self.production_type})


class ConstantPowerProducer(Producer):
    def __init__(self, name: str, production_type: str, power: float):
        super().__init__(name, production_type)
        self.power = power  # 
    
    def step(self, state: SimulationState, action = None): 
        self.ports[self.port_name].flows[self.production_type] = -self.power  # Since it is a producer, the net energy flow is always negative

class AnaerobicDigester(Producer):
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
        Model of an anaerobic digester.

        The class can be instantiated directly with constant production values,
        from already prepared time series, or constructed using one of the
        alternative constructors:

            AnaerobicDigester(name, biogas_rate, methane_fraction)
            AnaerobicDigester(name, biogas_rate_ts_data=..., methane_fraction_data=...)
            AnaerobicDigester.from_csv(name, path)
            AnaerobicDigester.from_dataframe(name, df)
            AnaerobicDigester.from_data(name, data_path, filename)

        Parameters
        ----------
        name : str
            Name of the component
        biogas_rate : float [l/h]
            Constant production rate of the digester, in [l/h]. Used when no
            volume_flow_data is provided. Defaults to 0.
        methane_fraction : float [-]
            Constant methane fraction of the biogas produced, in [vol/vol]. Must be
            between 0 and 1. When methane_fraction_data is provided, it is
            overwritten at each time step. Defaults to 0.
        biogas_rate_ts_data : TimeSeriesData | None
            Time series of the biogas volume flow, in [L/h]. If provided, the
            digester production is data-driven. Defaults to None.
        methane_fraction_ts_data : TimeSeriesData | None
            Time series of the methane fraction of the biogas produced, in
            [vol/vol]. Defaults to None.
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
        x_ch4 = self.methane_fraction
        x_co2 = 1.0 - x_ch4
        return (x_ch4 * Methane.rho + x_co2 * CarbonDioxide.rho)

    @property
    def methane_mass_fraction(self) -> float:
        return (self.methane_fraction * Methane.rho) / self.biogas_density

    @property
    def biogas_LHV(self) -> float:
        return (self.methane_mass_fraction * Methane.LHV)

    @property
    def biogas_rate_m3_h(self) -> float:
      """Biogas volume flow [m³/s]."""
      # Conversione corretta: da m^3/h a m^3/s (diviso per 3600)
      return self.biogas_rate * 3600.0

    @property
    def biogas_rate_l_h(self) -> float:
     """Biogas volume flow [L/h]."""
     # Moltiplichiamo i m^3/h per 1000
     return self.biogas_rate * 3600.0 * 1000.0

    @property
    def mass_flow(self) -> float:
         # Ora possiamo usare la proprietà corretta
         return self.biogas_rate * self.biogas_density
    
    @property
    def chemical_power(self) -> float:
        return self.mass_flow * self.biogas_LHV

    def initialize(self, init_context: InitContext):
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

        Parameters
        ----------
        name : str
            Name of the component
        path : str,
            Path to the csv file.
        time_alignment : TimeAlignment, optional
            Time alignment of the data. Default is "yearly".
        date_format : str, optional
            Format of the datetime index in the csv file. Default is "%Y%m%d:%H%M".
        rescale_factor : float, optional
            Factor to rescale the volume flow data. Default is 1.0.
        volume_flow_column_name : str, optional
            Name of the column containing the biogas volume flow, in [L/h].
        methane_fraction_column_name : str, optional
            Name of the column containing the methane fraction of the biogas produced.
        **kwargs
            Additional arguments passed to AnaerobicDigester.

        Returns
        -------
        AnaerobicDigester object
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
            Name of the component
        df : pd.DataFrame
            Pandas DataFrame containing the data, indexed by datetime
        time_alignment : TimeAlignment, optional
            Time alignment of the data. Default is "yearly".
        rescale_factor : float, optional
            Factor to rescale the volume flow data. Default is 1.0.
        volume_flow_unit: str, optional
            Unit of measurement of the data for the volume flow. Defaults to [l/h]
        volume_flow_column_name : str, optional
            Name of the column containing the biogas volume flow.
        methane_fraction_column_name : str, optional
            Name of the column containing the methane fraction of the biogas produced.
        **kwargs
            Additional arguments passed to AnaerobicDigester.

        Returns
        -------
        AnaerobicDigester object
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
    """Backwards-compatible alias for AnaerobicDigester.from_data()."""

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
