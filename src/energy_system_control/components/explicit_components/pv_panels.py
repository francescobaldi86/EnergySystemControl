"""
Explicit PV panel components.

This module implements photovoltaic generators as explicit producer components
(production_type 'electricity'). The produced power can come from a power time
series (measured data), from a local CSV file, from the PVGIS online API, or be
computed on the fly from solar irradiation. Following the package sign
convention, a flow is positive when it enters the component and negative when
it leaves it; PV panels write negative flows (the generated electricity leaves
the component).

Classes
-------
PVpanel
    PV panel driven by a power time series.
PVpanelFromData
    PV panel loading the power time series from a CSV file.
PVpanelFromPVGISData
    PV panel preset for CSV files exported by PVGIS.
PVpanelFromPVGIS
    PV panel querying the PVGIS API for the power time series.
PVpanelFromIrradiation
    PV panel computing the power from solar irradiation and solar position.
"""
from energy_system_control.core.base_classes import TimeSeriesData
from energy_system_control.components.explicit_components.producers import Producer
from energy_system_control.helpers import *
from energy_system_control.sim.state import SimulationState
import os, requests
import numpy as np
import pandas as pd
from typing import Literal

class PVpanel(Producer):
    """
    PV panel producing electricity from a power time series.

    The port is an ElectricPort ('electricity' layer). At each step the flow
    is set to flows['electricity'] = -ts.data[state.time_id] `kW`, i.e.
    negative because the generated electricity leaves the component. The time
    series must have var_type='power'; at resampling, units not starting with
    'k' (e.g. 'W', 'MW') are converted to `kW`.
    """
    ts: TimeSeriesData
    def __init__(self, name: str, ts: TimeSeriesData):
        """
        Parameters
        ----------
        name : str
            Name of the component; the port is named
            '<name>_electricity_port'.
        ts : TimeSeriesData
            Power production time series (var_type='power'), with var_unit
            'W' or 'kW' (converted to `kW` at resampling) and a
            time_alignment ('datetime', 'yearly' or 'daily').
        """
        super().__init__(name, 'electricity')
        self.ts = ts

    def step(self, state: SimulationState, action = None):
        """
        Write the generated power of the current step: flows['electricity'] =
        -ts.data[state.time_id] `kW` (negative = leaving the component).
        action is not used.
        """
        self.ports[self.port_name].flows['electricity'] = -self.ts.data[state.time_id]

    def resample_data(self, time_step_h: float, simulation_end_h: float, simulation_start_datetime: datetime | None = None):
        """
        Resample the power time series to the simulation grid (no-op if ts is
        None, as for PVpanelFromIrradiation).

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
        if self.ts is not None:  # In the case of the PV from irradiation data, self.ts is None
            self.ts.resample(time_step_h=time_step_h, simulation_end_h=simulation_end_h, simulation_start_datetime=simulation_start_datetime)


class PVpanelFromData(PVpanel):
    """
    PV panel model that reads the power production from a data file.

    The file is read as a semicolon-separated (';') CSV with '.' as decimal
    separator; the first column is the datetime index (parsed with
    date_format), the data column is column_name, and skipfooter rows at the
    end of the file are skipped (needed for PVGIS exports, which have an
    11-line footer).

    Parameters
    ----------
    name : str
        Name of the PV panel.
    time_alignment : TimeAlignment
        How the data timestamps are aligned to the simulation start:
        'datetime' (exact timestamp), 'yearly' (month/day/time, year
        ignored), 'daily' (time of day only).
    data_path : str
        Path to the directory containing the data file.
    filename : str
        Name of the data file.
    column_name : str, optional
        Name of the column in the data file containing the power data.
        Defaults to 'P'.
    date_format : str, optional
        strftime format of the datetime index in the data file. Defaults to
        '%Y%m%d:%H%M'.
    skipfooter : int, optional
        Number of rows to skip at the end of the data file. Defaults to 0.
    var_unit : Literal['kW', 'W'], optional
        Unit of the power data in the data file [W or kW]; converted to `kW`
        at resampling. Defaults to 'W'.
    rescale_factor : float | None, optional
        Dimensionless factor `-` multiplying the power data; applied only if
        not None. Defaults to None.
    """
    def __init__(self, 
                 name: str,
                 time_alignment: TimeAlignment,
                 data_path: str, 
                 filename: str, 
                 column_name: str = 'P', 
                 date_format: str = '%Y%m%d:%H%M', 
                 skipfooter: int = 0, 
                 var_unit: Literal['kW', 'W'] = 'W', 
                 rescale_factor: float | None = None):
        temp = pd.read_csv(os.path.join(data_path, filename), sep = ";", decimal = '.', skipfooter = skipfooter, engine='python', index_col = 0)
        temp['time'] = pd.to_datetime(temp.index, format=date_format, utc=False)
        temp = temp.set_index('time')
        temp = temp[column_name]
        if rescale_factor:
            temp *= rescale_factor
        ts = TimeSeriesData(
            raw = temp,
            var_type = 'power',
            var_unit = var_unit,
            time_alignment = time_alignment,
        )
        super().__init__(name, ts)


class PVpanelFromPVGISData(PVpanelFromData):
    """
    PV panel preset for hourly CSV files exported by the PVGIS tool
    (seriescalc): power column 'P' [W], datetime index in format
    '%Y%m%d:%H%M', and the 11-line PVGIS footer skipped.

    Parameters
    ----------
    name : str
        Name of the PV panel.
    data_path : str
        Path to the directory containing the PVGIS CSV file.
    filename : str
        Name of the PVGIS CSV file.
    rescale_factor : float | None, optional
        Dimensionless factor `-` multiplying the power data. Defaults to
        None.
    time_alignment : TimeAlignment, optional
        How the data timestamps are aligned to the simulation start:
        'datetime', 'yearly' or 'daily'. Defaults to 'yearly'.
    """
    def __init__(self, name: str, data_path: str, filename: str, rescale_factor: float | None = None, time_alignment: TimeAlignment = 'yearly'):
        super().__init__(name, time_alignment = time_alignment, data_path=data_path, filename=filename, column_name = 'P', date_format = '%Y%m%d:%H%M', skipfooter=11, var_unit = 'W', rescale_factor=rescale_factor)


class PVpanelFromPVGIS(PVpanel):
    """
    PV panel whose power time series is retrieved online from the PVGIS API
    (v5.3 seriescalc, hourly AC power 'P' in [W]) for the given location and
    years, then stored in a TimeSeriesData with var_type='power', var_unit='W'
    (converted to `kW` at resampling).
    """
    def __init__(self, name: str, installed_power: float, latitude: float, longitude: float, tilt: float, azimuth: float, loss: float = 14, years: list[int] = [2023], time_alignment: TimeAlignment = 'yearly'):
        """
        Reads data from PVGIS for the selected location.

        Parameters
        ----------
        name : str
            Name of the PV panel.
        installed_power : float
            Installed peak power of the PV system `kW` (PVGIS 'peakpower',
            in kWp).
        latitude : float
            Latitude `deg`, south is negative.
        longitude : float
            Longitude `deg`, west is negative.
        tilt : float
            Inclination angle `deg` from the horizontal plane of the (fixed)
            PV system ("angle" on PVGIS).
        azimuth : float
            Orientation (azimuth) angle `deg` of the (fixed) PV system,
            0=south, 90=west, -90=east ("aspect" on PVGIS).
        loss : float, optional
            System losses `%` applied by PVGIS to the raw electric power
            generated. Defaults to 14.
        years : list[int], optional
            Years to be loaded from PVGIS; the first and last entries are
            used as startyear/endyear of the request. Defaults to [2023].
        time_alignment : TimeAlignment, optional
            How the hourly data are aligned to the simulation start:
            'datetime', 'yearly' or 'daily'. Defaults to 'yearly'.
        """
        self.latitude = latitude
        self.longitude = longitude
        self.tilt = tilt
        self.azimuth = azimuth
        self.loss = loss
        self.years = years
        self.installed_power = installed_power
        ts = TimeSeriesData(
            raw = self.pvgis_api_call(),
            var_type = 'power',
            var_unit = 'W',
            time_alignment = time_alignment
        )
        super().__init__(name, ts)

    def pvgis_api_call(self):
        """
        Query the PVGIS v5.3 seriescalc API for the hourly AC power.

        Returns
        -------
        pd.Series
            Hourly power 'P' [W] indexed by datetime (format
            '%Y%m%d:%H%M').
        """
        url_base = f"https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?"
        pvgis_params = dict(
            lat = self.latitude,
            lon = self.longitude,
            peakpower = self.installed_power,
            loss = self.loss,
            angle = self.tilt,
            aspect = self.azimuth,
            startyear = self.years[0],
            endyear = self.years[-1],
            pvcalculation = 1,
            outputformat = 'json')
        params = "&".join([f'{key}={value}' for key, value in pvgis_params.items()])
        url_pvcalc = f'{url_base}&{params}'
        temp = pd.DataFrame(requests.get(url_pvcalc).json()['outputs']['hourly'])
        temp['time'] = pd.to_datetime(temp['time'], format="%Y%m%d:%H%M", utc=False)
        temp = temp.set_index('time')
        return temp['P']
        # row_json = json.loads(response.text)   
        #https://re.jrc.ec.europa.eu/api/PVcalc?lat=45&lon=8&peakpower=1&loss=14


class PVpanelFromIrradiation(PVpanel):
    """
    PV panel model that calculates the power output from solar irradiation.

    At each step the solar zenith and azimuth are computed with pvlib for the
    panel location at the current simulation datetime; the plane-of-array
    irradiance is POA = DNI*cos(theta) + DHI*(1+cos(tilt))/2 `W/m^2`, with DNI
    and DHI the direct and diffuse irradiation `W/m^2` from the environmental
    data and theta the angle of incidence (negative projections clipped to
    zero). The DC power is then P = POA/1000 * installed_power `kW`, i.e. a
    linear scaling with respect to the standard test condition 1000 W/m^2 (no
    temperature or performance-ratio derating). The flow is written as
    flows['electricity'] = -P `kW` (negative = leaving the component). No
    external time series is used (ts is None).
    """

    def __init__(self, name: str, tilt: float, azimuth: float, installed_power: float, latitude: float, longitude: float):
        """
        Parameters
        ----------
        name : str
            Name of the PV panel.
        tilt : float
            Tilt angle of the panel `deg` from the horizontal (0 = horizontal).
        azimuth : float
            Azimuth angle of the panel `deg` (0 = south, 90 = west,
            -90 = east).
        installed_power : float
            Installed nominal power of the panel at standard test conditions
            (1000 W/m^2) `kW`.
        latitude : float
            Latitude of the panel location `deg`, north positive.
        longitude : float
            Longitude of the panel location `deg`, east positive.
        """
        super().__init__(name, ts=None)  # no external time series
        self.tilt_deg = tilt
        self.azimuth_deg = azimuth
        self.tilt_rad = np.radians(tilt)
        self.azimuth_rad = np.radians(azimuth)
        self.installed_power = installed_power
        self.latitude = latitude
        self.longitude = longitude

    @property
    def tilt(self, unit: str = 'deg') -> float:
        """
        Tilt angle of the panel.

        Parameters
        ----------
        unit : str, optional
            'deg' for degrees or 'rad' for radians. Defaults to 'deg'.

        Returns
        -------
        float
            Tilt angle in the requested unit [deg or rad].
        """
        match unit:
            case 'deg':
                return self.tilt_deg
            case 'rad':
                return self.tilt_rad
            case _:
                raise ValueError(f'The unit for the tilt should be either rad or deg. {unit} was provided.')
            

    def step(self, state: SimulationState, action=None):
        """
        Compute the PV power from irradiation and write it on the port.

        Uses state.environmental_data.direct_irradiation and
        diffuse_irradiation `W/m^2` and the solar position at
        state.simulation_start_datetime + state.time `s`. Writes
        flows['electricity'] = -power_output `kW` (negative = leaving the
        component). action is not used.
        """
        env_data = state.environmental_data
        current_datetime = state.simulation_start_datetime + pd.Timedelta(seconds=state.time)
        solar_zenith, solar_azimuth = calculate_solar_angles(self.latitude, self.longitude, current_datetime)
        # Incidence angle
        poa_irradiation = calculate_effective_irradiance(solar_zenith, solar_azimuth, self.tilt_rad, self.azimuth_rad, env_data.direct_irradiation, env_data.diffuse_irradiation)
        # DC power
        power_output = poa_irradiation / 1000 * self.installed_power
        # Update PV port
        self.ports[self.port_name].flows['electricity'] = -power_output
