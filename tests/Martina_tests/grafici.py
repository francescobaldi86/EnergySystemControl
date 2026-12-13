import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PLOT_DIR = Path("grafici_stagionali")
PLOT_DIR.mkdir(exist_ok=True)
SIM_YEAR = 2025
ACS_MIN_COMFORT = 40.0
SEASONS = {"Inverno": 1,"Primavera": 4,"Estate": 7,"Autunno": 10}

def find_column(df, candidates):

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    for candidate in candidates:
        matches = [c for c in df.columns
                   if candidate.lower() in str(c).lower()]
        if matches:
            return matches[0]

    print(f" colonna non trovata. Cercate: {candidates}")
    return None

def prepare_time(df):
    """
    Converte l'indice temporale in datetime.
    Assume che la simulazione inizi il 1 gennaio 2025.
    """
    df = df.copy()

    if isinstance(df.index, pd.DatetimeIndex):
        df["_datetime"] = df.index

    else:
        time_values = pd.to_numeric(pd.Index(df.index), errors="coerce")

        if np.isnan(time_values).any():
            raise ValueError("Indice temporale non riconosciuto. " "Controllare df.index.")

        max_time = np.max(time_values)

        if max_time > 10_000_000:
            # Indice espresso in secondi
            hours = time_values / 3600

        elif max_time > 100_000:
            # Indice espresso come numero di step (1 minuto)
            hours = time_values / 60

        else:
            # Indice espresso in ore
            hours = time_values

        start_date = pd.Timestamp(f"{SIM_YEAR}-01-01")

        df["_datetime"] = (
            start_date + pd.to_timedelta(hours, unit="h")
        )
    return df

def get_two_days(df, month):
    """Estrae i primi due giorni del mese e crea l'asse X in ore."""

    start = pd.Timestamp(f"{SIM_YEAR}-{month:02d}-01")
    end = start + pd.Timedelta(days=2)

    mask = ((df["_datetime"] >= start) & (df["_datetime"] < end))

    selected = df.loc[mask].copy()

    if selected.empty:
        print(f"Nessun dato disponibile per il mese {month}")
        return None

    selected["hours"] = (selected["_datetime"] - start).dt.total_seconds() / 3600

    return selected

def plot_line(ax, df, column, label, absolute=False):
    
    """Aggiunge una curva al grafico."""

    if column is None:
        return

    values = pd.to_numeric(df[column], errors="coerce")

    ax.plot(df["hours"], values, label=label, linewidth=1.2)


def plot_season(df_ports, df_sensors, season, month):

    ports = prepare_time(df_ports)
    sensors = prepare_time(df_sensors)

    ports_2days = get_two_days(ports, month)
    sensors_2days = get_two_days(sensors, month)

    if ports_2days is None or sensors_2days is None:
        return

    # GRAFICO 1 - UTILIZZO DEI TRE FORNELLI

    fig, ax = plt.subplots(figsize=(13, 5))

    stove_columns = [(["induction_stove_heat_output_port:heat"],"Fornello a induzione"),(["biogas_stove_heat_output_port:heat"],"Fornello a biogas"),
                     (["gas_stove_heat_output_port:heat"],"Fornello a gas")]

    for candidates, label in stove_columns:
        col = find_column(df_ports, candidates)
        plot_line(ax, ports_2days, col, label)

    ax.set_title(f"{season} - Utilizzo dei tre fornelli")
    ax.set_xlabel("Tempo [ore]")
    ax.set_ylabel("Potenza termica [kW]")
    ax.set_xlim(0, 48)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{season}_01_fornelli.png", dpi=300)
    plt.close(fig)

    # GRAFICO 2 - BILANCIO ELETTRICO

    fig, ax = plt.subplots(figsize=(13, 5))

    electric_columns = [(["pv_panel_electricity_port:electricity"],"Produzione fotovoltaica"),
                        (["inverter_grid_input_port:electricity"],"Scambio con la rete"),
                        (["heat_pump_electricity_input_port:electricity"],"Consumo pompa di calore"),
                        (["induction_stove_electricity_input_port:electricity"],"Consumo fornello a induzione"),
                        (["electricity_demand_electricity_port:electricity"],"Consumo elettrico domestico")]

    for candidates, label in electric_columns:
        col = find_column(df_ports, candidates)
        plot_line(ax, ports_2days, col, label)

    ax.set_title(f"{season} - Bilancio elettrico")
    ax.set_xlabel("Tempo [ore]")
    ax.set_ylabel("Potenza elettrica [kW]")
    ax.set_xlim(0, 48)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{season}_02_elettricita.png", dpi=300)
    plt.close(fig)

    # GRAFICO 3 - ACQUA CALDA SANITARIA

    fig, ax1 = plt.subplots(figsize=(13, 5))

    # Domanda ACS
    dhw_col = find_column(df_ports,["hot_water_demand_fluid_port:heat"])

    # Potenza termica pompa di calore
    hp_col = find_column(df_ports,["heat_pump_heat_output_port:heat"])

    plot_line(ax1, ports_2days, dhw_col, "Domanda ACS")
    plot_line(ax1, ports_2days, hp_col, "Potenza termica pompa di calore")

    ax1.set_xlabel("Tempo [ore]")
    ax1.set_ylabel("Potenza termica [kW]")
    ax1.set_xlim(0, 48)
    ax1.grid(True, alpha=0.3)

    # Temperatura accumulo
    temp_col = find_column(df_sensors,["hot_water_storage_sensor"])

    ax2 = ax1.twinx()

    if temp_col is not None:
        temperature_K = pd.to_numeric(sensors_2days[temp_col], errors="coerce")

        temperature_C = temperature_K - 273.15

        ax2.plot(sensors_2days["hours"],temperature_C,color="red",label="Temperatura accumulo")

    # Limite minimo comfort
    ax2.axhline(ACS_MIN_COMFORT,color="red",linestyle="--",label=f"Limite minimo comfort ({ACS_MIN_COMFORT} °C)")

    ax2.set_ylabel("Temperatura [°C]")

    ax1.set_title(f"{season} - Acqua calda sanitaria")

    # Legenda unica per entrambi gli assi
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{season}_03_ACS.png", dpi=300)
    plt.close(fig)

    # GRAFICO 4 - SISTEMA BIOGAS

    fig, ax1 = plt.subplots(figsize=(13, 5))

    # Produzione biodigestore
    production_col = find_column(df_ports,["anaerobic_digester_biogas_port:chemical_energy"])

    # Consumo fornello a biogas
    consumption_col = find_column( df_ports,["biogas_stove_biogas_input_port:chemical_energy"])

    plot_line(ax1, ports_2days, production_col,"Produzione biodigestore")

    plot_line(ax1, ports_2days, consumption_col,"Consumo fornello a biogas")

    ax1.set_xlabel("Tempo [ore]")
    ax1.set_ylabel("Flusso / potenza secondo la porta")
    ax1.set_xlim(0, 48)
    ax1.grid(True, alpha=0.3)

    # SOC accumulo
    soc_col = find_column(df_sensors,["biogas_storage_SOC_sensor"])

    ax2 = ax1.twinx()

    if soc_col is not None:
        soc = pd.to_numeric(sensors_2days[soc_col], errors="coerce")

        if soc.max() <= 1.0:
            soc = soc * 100

        ax2.plot(sensors_2days["hours"],soc,color="green",label="SOC accumulo")

    ax2.set_ylabel("Stato di carica [%]")
    ax2.set_ylim(0, 100)

    ax1.set_title(f"{season} - Produzione e consumo biogas")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{season}_04_biogas.png", dpi=300)
    plt.close(fig)


    print(f"Grafici generati: {season}")


def calculate_monthly_energy(df, column, timestep_hours):
    """
    Calcola l'energia mensile in kWh integrando la potenza.
    Assume che i valori della colonna siano espressi in kW.
    """

    if column is None:
        return None

    values = pd.to_numeric(df[column], errors="coerce")
    energy = values * timestep_hours
    monthly_energy = energy.groupby(df["_datetime"].dt.month).sum()
    return monthly_energy.reindex(range(1, 13), fill_value=0)


def get_timestep_hours(df):
    """
    Determina automaticamente il timestep medio in ore.
    """

    differences = df["_datetime"].diff().dt.total_seconds() / 3600

    timestep = differences.median()

    if pd.isna(timestep) or timestep <= 0:
        raise ValueError("Impossibile determinare il timestep.")

    return timestep


def generate_annual_energy_plot(df_ports, df_sensors=None):
    ports = prepare_time(df_ports)
    timestep = get_timestep_hours(ports)

    # Individuazione delle colonne

    pv_col = find_column(df_ports,["pv_panel_electricity_port:electricity","inverter_PV_input_port_0:electricity"])

    hp_electric_col = find_column(df_ports,["heat_pump_electricity_input_port:electricity"])
    hp_thermal_col = find_column(df_ports,["heat_pump_heat_output_port:heat"])
    digester_col = find_column(df_ports,["anaerobic_digester_biogas_port:chemical_energy"])

    # Calcolo energia annuale cumulata

    fig, ax = plt.subplots(figsize=(15, 6))

    columns = [(pv_col, "Produzione fotovoltaica"),(hp_electric_col, "Consumo elettrico pompa di calore"),
               (hp_thermal_col, "Produzione termica pompa di calore"),(digester_col, "Produzione biodigestore")]

    for col, label in columns:
        if col is None:
            continue

        values = pd.to_numeric(ports[col], errors="coerce")
        cumulative_energy = (values.fillna(0) * timestep).cumsum()

        ax.plot(ports["_datetime"],cumulative_energy,label=label,linewidth=1.3)

    ax.set_title("Bilancio energetico annuale")
    ax.set_xlabel("Mese")
    ax.set_ylabel("Energia cumulata [kWh]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig( PLOT_DIR / "05_bilancio_energetico_annuale.png",dpi=300)
    plt.close(fig)
    print("Grafico energetico annuale generato.")

def generate_monthly_stoves_histogram(df_ports):
    ports = prepare_time(df_ports)
    timestep = get_timestep_hours(ports)
    stove_columns = [(["induction_stove_heat_output_port:heat"],"Fornello a induzione"),
                     (["biogas_stove_heat_output_port:heat"],"Fornello a biogas"),
                     (["gas_stove_heat_output_port:heat"],"Fornello a gas")]

    monthly_data = {}
    for candidates, label in stove_columns:
        col = find_column(df_ports, candidates)

        if col is not None:
            monthly_data[label] = calculate_monthly_energy(ports, col, timestep)

    monthly_df = pd.DataFrame(monthly_data)
    fig, ax = plt.subplots(figsize=(13, 6))
    monthly_df.plot(kind="bar",ax=ax,width=0.8)

    ax.set_title("Consumo energetico mensile dei fornelli")
    ax.set_xlabel("Mese")
    ax.set_ylabel("Energia termica [kWh]")
    ax.set_xticklabels(
        ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu",
         "Lug", "Ago", "Set", "Ott", "Nov", "Dic"],rotation=0)

    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "06_istogramma_mensile_stoves.png",dpi=300)
    plt.close(fig)
    print("Istogramma mensile stoves generato.")

def generate_monthly_electricity_histogram(df_ports):

    ports = prepare_time(df_ports)

    timestep = get_timestep_hours(ports)

    electric_columns = [
        (["pv_panel_electricity_port:electricity","inverter_PV_input_port_0:electricity"],"Produzione fotovoltaica"),
        (["inverter_grid_input_port:electricity"],"Scambio con la rete"),
        (["heat_pump_electricity_input_port:electricity"],"Consumo pompa di calore"),
        (["induction_stove_electricity_input_port:electricity"],"Consumo fornello a induzione"),
        (["electricity_demand_electricity_port:electricity"],"Consumo elettrico domestico")]

    monthly_data = {}

    for candidates, label in electric_columns:

        col = find_column(df_ports, candidates)

        if col is not None:
            monthly_data[label] = calculate_monthly_energy(ports, col, timestep)

    monthly_df = pd.DataFrame(monthly_data)
    fig, ax = plt.subplots(figsize=(15, 6))
    monthly_df.plot(kind="bar",ax=ax,width=0.8)
    ax.set_title("Bilancio elettrico mensile")
    ax.set_xlabel("Mese")
    ax.set_ylabel("Energia elettrica [kWh]")

    ax.set_xticklabels(["Gen", "Feb", "Mar", "Apr", "Mag", "Giu",
                        "Lug", "Ago", "Set", "Ott", "Nov", "Dic"], rotation=0)

    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "07_istogramma_mensile_elettricita.png",dpi=300)
    plt.close(fig)
    print("Istogramma mensile elettricità generato.")


def generate_additional_plots(df_ports, df_sensors):
    generate_annual_energy_plot(df_ports, df_sensors)
    generate_monthly_stoves_histogram(df_ports)
    generate_monthly_electricity_histogram(df_ports)
    
def generate_seasonal_plots(df_ports, df_sensors):

    for season, month in SEASONS.items():
        print(f"Generazione grafici {season}...")
        plot_season(df_ports,df_sensors,season,month)

    generate_annual_energy_plot(df_ports, df_sensors)
    generate_monthly_stoves_histogram(df_ports)
    generate_monthly_electricity_histogram(df_ports)

    print("\nFINE GENERAZIONE")
    print("Cartella:", PLOT_DIR.resolve())

    for file in sorted(PLOT_DIR.glob("*.png")):
        print(file.name)