import pandas as pd
from energy_system_control.components.explicit_components.pv_panels import PVpanelFromPVGIS
from energy_system_control.helpers import TimeAlignment


class PVpanelFromPVGISLocalTime(PVpanelFromPVGIS):
    """
    Pannelli fotovoltaici da PVGIS con gli orari portati all'ora locale (introdotto per test_10).

    SOSTITUISCE (solo per test_10) la lettura degli orari in PVpanelFromPVGIS.pvgis_api_call
    (pv_panels.py): PVGIS restituisce la serie oraria in UTC, ma la libreria la legge come se fosse
    nell'ora della simulazione. I profili del rifugio (consumi elettrici, GPL, ACS) sono in ora locale
    (CEST in estate, UTC+2): senza correzione il fotovoltaico risulta anticipato di 2 ore rispetto ai carichi.

    Qui gli orari vengono convertiti da UTC al fuso 'timezone' (di default Europe/Rome, con il passaggio
    automatico tra ora solare e ora legale). I passaggi di ora legale creano un'ora doppia (fine ottobre) e
    un'ora mancante (fine marzo): l'ora doppia viene tolta e quella mancante interpolata, in modo che la
    serie resti oraria e regolare come richiesto dal ricampionamento della libreria.

    Parameters
    ----------
    Gli stessi di PVpanelFromPVGIS, piu':
    timezone : str, optional
        Fuso orario IANA dell'ora della simulazione. Defaults to 'Europe/Rome'.
    """

    def __init__(self, name: str, installed_power: float, latitude: float, longitude: float, tilt: float,
                 azimuth: float, loss: float = 14, years: list[int] = [2023],
                 time_alignment: TimeAlignment = 'yearly', timezone: str = 'Europe/Rome'):
        self.timezone = timezone
        super().__init__(name, installed_power=installed_power, latitude=latitude, longitude=longitude,
                         tilt=tilt, azimuth=azimuth, loss=loss, years=years, time_alignment=time_alignment)

    def pvgis_api_call(self):
        serie_utc = super().pvgis_api_call()
        return self.utc_to_local(serie_utc, self.timezone)

    @staticmethod
    def utc_to_local(serie_utc: pd.Series, timezone: str = 'Europe/Rome') -> pd.Series:
        """Converte una serie oraria con indice UTC (senza fuso) nell'ora locale (senza fuso), regolare."""
        s = serie_utc.copy()
        passo = pd.Timedelta(hours=1)
        periodo = serie_utc.index[-1] - serie_utc.index[0] + passo
        nuovo_indice = s.index.tz_localize('UTC').tz_convert(timezone).tz_localize(None)
        # le ultime ore (notte del 31/12) finiscono nell'anno successivo: si riportano all'inizio della
        # serie, altrimenti con time_alignment='yearly' il 1 gennaio comparirebbe due volte
        oltre = nuovo_indice > serie_utc.index[-1]
        nuovo_indice = nuovo_indice.where(~oltre, nuovo_indice - periodo)
        s.index = nuovo_indice
        s = s.sort_index()
        s = s[~s.index.duplicated(keep='first')]                    # ora doppia di fine ottobre
        indice_regolare = pd.date_range(s.index[0], s.index[-1], freq=passo)
        s = s.reindex(indice_regolare).interpolate(limit_direction='both')   # ora mancante di fine marzo
        s.index.name = serie_utc.index.name
        return s
