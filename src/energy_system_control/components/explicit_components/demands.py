"""
Explicit demand components: constant-power and time-series energy demands.

This module implements the demand side of the explicit components, i.e. the
components that impose a load on the system at every simulation step. The load
can be a constant power or a time series, of type 'electricity' or 'fluid'
(hot water). Following the package sign convention, a flow is positive when it
enters the component and negative when it leaves it.

Classes
-------
Demand
    Base class for all demands (port creation and uncertainty handling).
ConstantPowerDemand
    Demand with a constant power value.
TimeSeriesDemand
    Demand driven by a TimeSeriesData object, with CSV/DataFrame constructors.
ElectricityDemand
    Electricity demand from a time series.
HotWaterDemand
    Domestic hot water demand from a time series, with an IEA profile
    constructor.
IEAHotWaterDemand
    Backwards-compatible alias for HotWaterDemand.from_iea().
"""
from energy_system_control.sim.state import SimulationState
from energy_system_control.components.base import ExplicitComponent
from energy_system_control.helpers import *
from energy_system_control.constants import WATER
from energy_system_control.uncertainty import UncertaintyModel, NoUncertainty
from energy_system_control.core.base_classes import TimeSeriesData
import os, yaml
import numpy as np
from importlib.resources import files
from typing import List, Dict, Literal
from datetime import datetime

class Demand(ExplicitComponent):
    """
    Base class for demand components.

    A demand is an explicit component with a single port named
    '<name>_<demand_type>_port' of type 'demand_type'. At each simulation step
    the subclass writes the demanded flow on that port. Sign convention: a
    flow is positive when it enters the component, negative when it leaves.
    An optional uncertainty model can perturb the demanded value at each step.
    """
    port_name: str
    demand_type: DemandType
    uncertainty_model: float
    uncertainty_seed: int
    def __init__(self, name: str, demand_type: str, uncertainty_model: UncertaintyModel = NoUncertainty, uncertainty_seed: int | None = None):
        """
        Parameters
        ----------
        name : str
            Name of the component; the port is named
            '<name>_<demand_type>_port'.
        demand_type : str
            Type of the demand, one of DemandType ('electricity', 'fluid'). It
            is also used as the port type and as the flow layer written at
            each step.
        uncertainty_model : UncertaintyModel, optional
            Model used to perturb the demand value at each step (e.g.
            GaussianUncertainty). Defaults to NoUncertainty, which returns the
            value unchanged.
        uncertainty_seed : int | None, optional
            Seed of the random number generator used by the uncertainty model.
            Defaults to None, in which case the seed is read from the
            initialization context at initialize().
        """
        self.demand_type = demand_type
        self.port_name = f'{name}_{self.demand_type}_port'
        self.uncertainty_model = uncertainty_model
        self.uncertainty_seed = uncertainty_seed
        super().__init__(name, {self.port_name: self.demand_type})

    def initialize(self, ctx) -> None:
        """
        Initialize the component; if an uncertainty model is set, create a
        reproducible random number generator from the context seed.
        """
        # Create reproducible RNG per component.
        super().initialize(ctx)
        if self.uncertainty_model is not NoUncertainty:
            if not hasattr(ctx, "seed"):
                raise(KeyError, 'The context information should include the seed for the uncertainty model')
            else:
                self.uncertainty_seed = ctx.seed
                self._rng = np.random.default_rng(self.seed)

    def _apply_uncertainty(self, value: float, time_id: int) -> float:
        """Apply the uncertainty model to a value at the given time index."""
        return self.uncertainty_model.apply(value, rng=self._rng)


class ConstantPowerDemand(Demand):
    """
    Demand with a constant power value.

    At each step the (possibly uncertainty-perturbed) constant power is
    written on the demand port.
    """
    def __init__(self, name: str, demand_type: str, power: float, **kwargs):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        demand_type : str
            Type of the demand, one of DemandType ('electricity', 'fluid').
        power : float
            Constant power of the demand [kW]. Since it is a demand, the
            power is always negative (withdrawal from the system).
        **kwargs
            Additional arguments passed to Demand (uncertainty_model,
            uncertainty_seed).
        """
        super().__init__(name, demand_type, **kwargs)
        self.power = power  # Since it is a demand, the power is always negative
    
    def step(self, state: SimulationState, action = None):
        """
        Write the constant demand power on the port flow [kW]
        (uncertainty-perturbed). action is not used: demands are not
        controlled.
        """
        self.ports[self.port_name].flow[self.demand_type] = self._apply_uncertainty(self.power)


class TimeSeriesDemand(Demand):
    """
    Demand driven by a time series.

    The demand profile is stored in a TimeSeriesData object. At initialization
    the raw series is resampled to the simulation time grid (see
    resample_data) and multiplied by rescale_factor. For var_type='energy' the
    resampled data are converted to a power [kW] (energy per interval divided
    by the interval duration); for var_type='power' they are converted to [kW]
    when the unit is not already 'k'-prefixed (e.g. 'W').

    demand_type can be left to None when the class attribute demand_type is
    set by a subclass (e.g. ElectricityDemand, HotWaterDemand).
    """

    demand_type: DemandType | None = None

    def __init__(self, 
                 name: str, 
                 ts_data: TimeSeriesData, 
                 demand_type: str | None = None, 
                 rescale_factor: float = 1.0, 
                 uncertainty_model: UncertaintyModel = NoUncertainty, 
                 uncertainty_seed: int | None = None):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        ts_data : TimeSeriesData
            Time series of the demand: raw (pd.Series with DatetimeIndex),
            var_type (e.g. 'energy' or 'power'), var_unit (e.g. 'kWh', 'Wh',
            'kW', 'W') and time_alignment ('datetime', 'yearly' or 'daily').
            After resampling, data is a power in [kW].
        demand_type : str | None, optional
            Type of the demand, one of DemandType ('electricity', 'fluid'). If
            None, the class attribute demand_type is used; a ValueError is
            raised if neither is set. Defaults to None.
        rescale_factor : float, optional
            Dimensionless factor [-] multiplying the resampled data.
            Defaults to 1.0.
        uncertainty_model : UncertaintyModel, optional
            Model used to perturb the demand value at each step. Defaults to
            NoUncertainty (value unchanged).
        uncertainty_seed : int | None, optional
            Seed of the random number generator used by the uncertainty model.
            Defaults to None.
        """
        self.ts = ts_data
        self.rescale_factor = rescale_factor
        if demand_type is None:
            demand_type = self.demand_type  # This can be specified when a sublcass is used
        if demand_type is None:
            raise ValueError("demand_type must be specified for a TimeSeriesDemand object")
        super().__init__(name, demand_type, uncertainty_model, uncertainty_seed)

    @classmethod
    def from_csv(cls,
                    name: str,
                    demand_type: str | None = None,
                    time_alignment: TimeAlignment | None = None,
                    path: str | None = None,
                    column_name: str | None = None,
                    var_type: VariableType = "energy", 
                    var_unit: VariableUnit = 'kWh',
                    rescale_factor: float = 1.0,
                    date_format: str | None = None,
                    **kwargs
                    ):
        """
        Create a TimeSeriesDemand object from a CSV file.

        The file must be semicolon-separated (';') with '.' as decimal
        separator and a header row; the first column is used as the datetime
        index, parsed with date_format (or automatically if None).

        Parameters
        ----------
        name : str
            Name of the component.
        demand_type : str | None, optional
            Type of the demand, one of DemandType ('electricity', 'fluid').
            Defaults to None (taken from the subclass attribute if set).
        time_alignment : TimeAlignment | None, optional
            How the data timestamps are aligned to the simulation start:
            'datetime' (exact timestamp), 'yearly' (month/day/time, year
            ignored), 'daily' (time of day only). Defaults to None (no
            alignment, valid when no simulation start datetime is used).
        path : str | None, optional
            Path to the CSV file. Defaults to None (must then be provided).
        column_name : str | None, optional
            Name of the column containing the demand data. Defaults to None
            (must then be provided).
        var_type : VariableType, optional
            Type of the variable in the file, e.g. 'energy' or 'power'.
            Defaults to "energy".
        var_unit : VariableUnit, optional
            Unit of the variable, compatible with var_type (e.g. 'kWh', 'Wh',
            'MWh' for energy; 'W', 'kW', 'MW' for power). Defaults to 'kWh'.
        rescale_factor : float, optional
            Dimensionless factor [-] used to rescale the data. Defaults to 1.0.
        date_format : str | None, optional
            strftime format of the datetime index in the file (e.g.
            '%Y-%m-%d %H:%M:%S'). Defaults to None (pandas automatic parsing).
        **kwargs
            Additional arguments passed to TimeSeriesDemand (e.g.
            uncertainty_model, uncertainty_seed).

        Returns
        -------
        TimeSeriesDemand
            The constructed demand object.
        """
        import warnings
        
        # reading the csv file in the pure text format, without any parsing of the index as datetime
        raw_df = pd.read_csv(
            path, 
            sep=";", 
            decimal='.', 
            index_col=0, 
            header=0
        )
        # we force the index to be a datetime object, ignoring any warnings about parsing dates
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if date_format:
                raw_df.index = pd.to_datetime(raw_df.index, format=date_format)
            else:
                raw_df.index = pd.to_datetime(raw_df.index)
                
        ts_data = TimeSeriesData(
                    raw = raw_df[column_name],
                    time_alignment = time_alignment,
                    var_type = var_type,
                    var_unit = var_unit)
                    
        return cls(name = name, 
                    ts_data = ts_data,
                    demand_type = demand_type, 
                    rescale_factor = rescale_factor,
                    **kwargs)

    @classmethod
    def from_dataframe(cls,
                    name: str,
                    df: pd.DataFrame | pd.Series, 
                    time_alignment: TimeAlignment,
                    demand_type: str | None = None,
                    column_name: str | None = None,
                    var_type: VariableType = "energy", 
                    var_unit: VariableUnit = 'kWh',
                    rescale_factor: float = 1.0,
                    **kwargs
                    ):
        """
        Create a TimeSeriesDemand object from a pandas DataFrame or Series.

        Parameters
        ----------
        name : str
            Name of the component.
        df : pd.DataFrame | pd.Series
            Data with a DatetimeIndex; if a DataFrame, column_name selects the
            demand column.
        time_alignment : TimeAlignment
            How the data timestamps are aligned to the simulation start:
            'datetime' (exact timestamp), 'yearly' (month/day/time, year
            ignored), 'daily' (time of day only).
        demand_type : str | None, optional
            Type of the demand, one of DemandType ('electricity', 'fluid').
            Defaults to None (taken from the subclass attribute if set).
        column_name : str | None, optional
            Name of the column of df containing the demand data. Not required
            if df is a Series. Defaults to None.
        var_type : VariableType, optional
            Type of the variable, e.g. 'energy' or 'power'. Defaults to
            "energy".
        var_unit : VariableUnit, optional
            Unit of the variable, compatible with var_type (e.g. 'kWh', 'Wh',
            'MWh' for energy; 'W', 'kW', 'MW' for power). Defaults to 'kWh'.
        rescale_factor : float, optional
            Dimensionless factor [-] used to rescale the data. Defaults to 1.0.
        **kwargs
            Additional arguments passed to TimeSeriesDemand (e.g.
            uncertainty_model, uncertainty_seed).

        Returns
        -------
        TimeSeriesDemand
            The constructed demand object.

        Raises
        ------
        TypeError
            If df is neither a pandas DataFrame nor a Series.
        """
        if isinstance(df, pd.DataFrame):
            raw = df[column_name]
        elif isinstance(df, pd.Series):
            raw = df
        else:
            raise TypeError('The input "df" provided should be either a pandas Series or DataFrame.')
        ts_data = TimeSeriesData(
                    raw = raw,
                    time_alignment = time_alignment,
                    var_type = var_type,
                    var_unit = var_unit)
        return cls(name = name, 
                    ts_data = ts_data,
                    demand_type = demand_type,  
                    rescale_factor = rescale_factor,
                    **kwargs)
    

    def resample_data(self, time_step_h: float, simulation_end_h: float, simulation_start_datetime: datetime):
        """
        Resample the time series to the simulation grid and apply the rescale
        factor.

        Parameters
        ----------
        time_step_h : float
            Simulation time step [h].
        simulation_end_h : float
            End of the simulation [h] (used to repeat/trim the input data).
        simulation_start_datetime : datetime
            Start datetime of the simulation, used for time alignment.
        """
        self.ts.resample(
            time_step_h=time_step_h, 
            simulation_end_h=simulation_end_h, 
            simulation_start_datetime=simulation_start_datetime)
        self.ts.data = self.ts.data * self.rescale_factor
    

class ElectricityDemand(TimeSeriesDemand):
    """
    Electricity demand component based on a time series.

    The demand_type is fixed to 'electricity'. The class can be instantiated
    directly from an already prepared time series, or constructed using one of
    the alternative constructors:

        ElectricityDemand(name, ts_data)
        ElectricityDemand.from_csv(name, path, column_name, ...)
        ElectricityDemand.from_dataframe(name, df, time_alignment, ...)
    """

    demand_type = "electricity"

    def __init__(
        self,
        name: str,
        ts_data: TimeSeriesData,
        rescale_factor: float = 1.0,
        **kwargs,
    ):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        ts_data : TimeSeriesData
            Electricity demand time series; after resampling the data are a
            power in [kW] (var_type='energy' in [kWh] is divided by the time
            step duration; var_type='power' in [W] is converted to [kW]).
        rescale_factor : float, optional
            Dimensionless factor [-] multiplying the resampled data.
            Defaults to 1.0.
        **kwargs
            Additional arguments passed to TimeSeriesDemand (e.g.
            uncertainty_model, uncertainty_seed).
        """
        super().__init__(
            name=name,
            ts_data=ts_data,
            rescale_factor=rescale_factor,
            **kwargs,
        )

    def step(self, state: SimulationState, action = None):
        """
        Write the electricity demand of the current time step on the port:
        flows['electricity'] = ts.data[state.time_id] [kW] (positive =
        entering the component). action is not used.
        """
        temp_kW = self.ts.data[state.time_id]  # This calculates the required power in kW (note: time step is in [s], read value in [kWh], hence the 3600)
        self.ports[self.port_name].flows['electricity'] = temp_kW  # Value in kJ


class HotWaterDemand(TimeSeriesDemand):
    """
    Hot water (domestic hot water) demand component based on a time series.

    The demand_type is fixed to 'fluid' and the port is a FluidPort (layers
    'mass' and 'heat', with temperature T). At each step the required thermal
    power [kW] is read from the time series and converted into a hot-water
    mass flow, using the reference temperature T_ref and the cold-water
    temperature from the environmental data.

    The class can be instantiated directly from an already prepared time
    series, or constructed using one of the alternative constructors:

        HotWaterDemand(name, ts_data)
        HotWaterDemand.from_csv(name, path, column_name, ...)
        HotWaterDemand.from_dataframe(name, df, time_alignment, ...)
        HotWaterDemand.from_iea(name, profile_name)
    """

    demand_type = "fluid"

    def __init__(
        self,
        name: str,
        ts_data: TimeSeriesData,
        reference_temperature: float = 40,
        rescale_factor: float = 1.0,
        **kwargs,
    ):
        """
        Parameters
        ----------
        name : str
            Name of the component.
        ts_data : TimeSeriesData
            Hot water demand time series; after resampling the data are a
            thermal power in [kW] (var_type='energy' in [kWh] is divided by
            the time step duration).
        reference_temperature : float, optional
            Reference temperature of the delivered hot water [°C], converted
            internally to kelvin via C2K (stored as self.T_ref [K]).
            Defaults to 40.
        rescale_factor : float, optional
            Dimensionless factor [-] multiplying the resampled data.
            Defaults to 1.0.
        **kwargs
            Additional arguments passed to TimeSeriesDemand (e.g.
            uncertainty_model, uncertainty_seed).
        """
        self.T_ref = C2K(reference_temperature)

        super().__init__(
            name=name,
            ts_data=ts_data,
            rescale_factor=rescale_factor,
            **kwargs,
        )

    def step(self, state: SimulationState, action = None):
        """
        Compute and write the hot water mass and heat flows of this step.

        The theoretical hot-water mass flow is mdot = Qdot / (cp_w *
        (T_ref - T_cold)) [kg/s], with Qdot the demanded power [kW] read from
        the resampled time series at state.time_id, cp_w = WATER.cp
        [kJ/(kg·K)], T_ref [K] the reference temperature and T_cold [K] the
        cold-water temperature from state.environmental_data. If the port
        temperature T_hot [K] is above T_ref, the actual mass flow is reduced
        to mdot * (T_ref - T_cold) / (T_hot - T_cold). The port flows are then
        set to flows['mass'] = mdot [kg/s] and flows['heat'] = mdot * cp_w *
        T_hot [kW], both positive (flows are positive when they ENTER the
        component, i.e. hot water drawn by the demand). action is not used.
        """
        T_cold_water = state.environmental_data.temperature_cold_water
        T_hot_water = self.ports[self.port_name].T 
        demand_kW = self.ts.data[state.time_id]  # This calculates the required power in kW (note: time step is in [s], read value in [kWh], hence the 3600)
        if demand_kW > 0:
            pass
        mdot_dhw_th = demand_kW / WATER.cp / (self.T_ref - T_cold_water)  # Theroetical hot water mass flow, in kg/s
        if T_hot_water > self.T_ref:
            mdot = mdot_dhw_th * (self.T_ref - T_cold_water) / (T_hot_water - T_cold_water)  # Actual hot water mass flow, in kg/s
        else:
            mdot = mdot_dhw_th
        Qdot = mdot * WATER.cp * T_hot_water  # Enthalpy flow output, in kW
        # Remember: flows are POSITIVE if they ENTER the component
        self.ports[self.port_name].flows['heat'] = Qdot
        self.ports[self.port_name].flows['mass'] = mdot
    
    @classmethod
    def from_iea(
        cls,
        name: str,
        profile_name: str,
        reference_temperature: float = 40,
        var_unit: str = "kWh",
        rescale_factor: float = 1.0,
        **kwargs,
    ):
        """
        Create a HotWaterDemand from one of the IEA domestic hot water
        profiles packaged with the library.

        The data file is 'dhw_profiles_iea.csv' in
        energy_system_control.data: semicolon-separated, first column the
        time of day ('HH:MM'), with columns 'S', 'M' and 'L' giving the
        energy demand per 15-minute interval. It is loaded with
        time_alignment='daily' and var_type='energy'.

        Parameters
        ----------
        name : str
            Name of the component.
        profile_name : str
            Column of the data file to use as the profile: 'S', 'M' or 'L'.
        reference_temperature : float, optional
            Reference temperature of the delivered hot water [°C], converted
            to kelvin via C2K. Defaults to 40.
        var_unit : str, optional
            Unit of the profile data. Defaults to "kWh".
        rescale_factor : float, optional
            Dimensionless factor [-] multiplying the resampled data.
            Defaults to 1.0.
        **kwargs
            Additional arguments passed to HotWaterDemand (e.g.
            uncertainty_model, uncertainty_seed).

        Returns
        -------
        HotWaterDemand
            The constructed demand object.
        """
        path = files(
            "energy_system_control.data"
        ) / "dhw_profiles_iea.csv"

        return cls.from_csv(
            name=name,
            time_alignment='daily',
            path = path,
            column_name=profile_name,
            reference_temperature=reference_temperature,
            var_unit=var_unit,
            rescale_factor=rescale_factor,
            **kwargs,
        )


class IEAHotWaterDemand(HotWaterDemand):
    """
    Backwards-compatible alias for HotWaterDemand.from_iea().

    Parameters
    ----------
    name : str
        Name of the component.
    reference_temperature : float, optional
        Reference temperature of the delivered hot water [°C], converted to
        kelvin via C2K. Defaults to 40.
    profile_name : str, optional
        IEA profile column to use: 'S', 'M' or 'L'. Defaults to 'M'.
    **kwargs
        Additional arguments passed to HotWaterDemand.from_iea().
    """

    def __init__(self, name: str, reference_temperature: float = 40, profile_name: str = 'M', **kwargs):
        obj = HotWaterDemand.from_iea(
            name=name,
            profile_name=profile_name,
            reference_temperature=reference_temperature,
            **kwargs,
        )
        self.__dict__.update(obj.__dict__)