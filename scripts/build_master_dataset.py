
from pathlib import Path
import pandas as pd
import pycountry

# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"

START = pd.Timestamp("2020-01-01")
END = pd.Timestamp("2025-12-01")

CLIMATE_FILE = PROCESSED / "climate_country_monthly.csv"
MAPPING_FILE = PROCESSED / "country_name_iso3_mapping_audit.csv"

WHO_COVID_FILE = RAW / "who" / "WHO-COVID-19-global-data.csv"
WHO_HOSP_FILE = RAW / "who" / "WHO-COVID-19-global-hosp-icu-data.csv"
WHO_VAX_FILE = RAW / "who" / "COV_VAC_UPTAKE_2024.csv"

WB_FILE = (
    RAW / "worldbank" /
    "c7191966-313e-4c5b-8d4d-b79cb6c9bd52_Data.csv"
)

# Indicadores del Banco Mundial
WB_INDICATORS = {
    "SP.POP.TOTL": "wb_population",
    "EN.POP.DNST": "wb_population_density",
    "SP.URB.TOTL.IN.ZS": "wb_urban_population_pct",
    "NY.GDP.PCAP.PP.KD": "wb_gdp_per_capita_ppp",
    "SP.DYN.LE00.IN": "wb_life_expectancy",
    "SH.XPD.CHEX.GD.ZS": "wb_health_expenditure_pct_gdp",
}

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def normalize_code(value):
    if pd.isna(value):
        return None
    return str(value).strip().upper()


def iso2_to_iso3(value):
    code = normalize_code(value)

    if not code:
        return None

    # Convención utilizada para Kosovo, no ISO oficial.
    if code == "XK":
        return "XKX"

    country = pycountry.countries.get(alpha_2=code)
    return country.alpha_3 if country else None


def month_start(series):
    return pd.to_datetime(series, errors="coerce").dt.to_period(
        "M"
    ).dt.to_timestamp()


def last_monthly_values(df, date_col, value_cols):
    """Último valor no ausente de cada variable dentro de cada mes."""
    df = df.copy()
    df["month_date"] = month_start(df[date_col])
    df = df.dropna(subset=["month_date"])
    df = df.sort_values(date_col)

    return (
        df.groupby(["iso3", "month_date"], as_index=False)[value_cols]
        .last()
    )


# ============================================================
# 1. MAPEO Y PAÍSES COMUNES
# ============================================================

print("1/7 - Calculando países comunes...")

mapping = pd.read_csv(MAPPING_FILE)
mapping["iso3"] = mapping["iso3"].map(normalize_code)

cru_codes = set(mapping["iso3"].dropna())

who_codes = pd.read_csv(
    WHO_COVID_FILE,
    usecols=["Country_code"]
)
who_codes["iso3"] = who_codes["Country_code"].map(iso2_to_iso3)
who_iso3 = set(who_codes["iso3"].dropna())

wb_codes = pd.read_csv(
    WB_FILE,
    usecols=["Country Code"]
)
wb_iso3 = set(
    wb_codes["Country Code"].dropna().map(normalize_code)
)

common_codes = sorted(cru_codes & who_iso3 & wb_iso3)

if len(common_codes) != 192:
    raise ValueError(
        f"Se esperaban 192 códigos comunes, pero se han encontrado "
        f"{len(common_codes)}. Revisa los archivos de entrada."
    )

print(f"Países y territorios comunes: {len(common_codes)}")


# ============================================================
# 2. BASE CLIMÁTICA MENSUAL
# ============================================================

print("2/7 - Preparando clima...")

climate = pd.read_csv(CLIMATE_FILE)

climate = climate.merge(
    mapping[["country", "iso3"]],
    on="country",
    how="left",
    validate="many_to_one"
)

climate["date"] = pd.to_datetime(climate["date"], errors="coerce")

climate = climate[
    climate["iso3"].isin(common_codes)
    & climate["date"].between(START, END)
].copy()

climate_columns = [
    "tmp", "tmn", "tmx", "pre", "dtr",
    "vap", "cld", "wet", "frs", "pet"
]

climate = climate[
    ["iso3", "country", "date"] + climate_columns
].rename(columns={"country": "country_cru"})

if climate.duplicated(["iso3", "date"]).any():
    raise ValueError("Hay duplicados ISO3-fecha en la base climática.")

master = climate.copy()
master["year"] = master["date"].dt.year
master["month"] = master["date"].dt.month


# ============================================================
# 3. OMS: CASOS Y FALLECIMIENTOS
# ============================================================

print("3/7 - Procesando COVID-19 de la OMS...")

covid = pd.read_csv(WHO_COVID_FILE)

covid["iso3"] = covid["Country_code"].map(iso2_to_iso3)
covid["Date_reported"] = pd.to_datetime(
    covid["Date_reported"], errors="coerce"
)
covid["month_date"] = month_start(covid["Date_reported"])

covid = covid[
    covid["iso3"].isin(common_codes)
    & covid["month_date"].between(START, END)
].copy()

for col in ["New_cases", "New_deaths"]:
    covid[col] = pd.to_numeric(covid[col], errors="coerce")

covid_monthly = (
    covid.groupby(["iso3", "month_date"], as_index=False)
    .agg(
        who_new_cases=("New_cases", lambda x: x.sum(min_count=1)),
        who_new_deaths=("New_deaths", lambda x: x.sum(min_count=1)),
    )
)

master = master.merge(
    covid_monthly,
    left_on=["iso3", "date"],
    right_on=["iso3", "month_date"],
    how="left",
    validate="one_to_one"
).drop(columns=["month_date"])


# ============================================================
# 4. OMS: HOSPITALIZACIONES Y UCI
# ============================================================

print("4/7 - Procesando hospitalizaciones y UCI...")

hosp = pd.read_csv(WHO_HOSP_FILE)

hosp["iso3"] = hosp["Country_code"].map(normalize_code)
hosp["Date_reported"] = pd.to_datetime(
    hosp["Date_reported"], errors="coerce"
)

hosp_columns = [
    "Covid_new_hospitalizations_last_7days",
    "Covid_new_icu_admissions_last_7days",
    "Covid_new_hospitalizations_last_28days",
    "Covid_new_icu_admissions_last_28days",
]

for col in hosp_columns:
    hosp[col] = pd.to_numeric(hosp[col], errors="coerce")

hosp = hosp[
    hosp["iso3"].isin(common_codes)
    & hosp["Date_reported"].between(START, END + pd.offsets.MonthEnd(0))
].copy()

hosp_monthly = last_monthly_values(
    hosp,
    "Date_reported",
    hosp_columns
)

hosp_monthly = hosp_monthly.rename(columns={
    "Covid_new_hospitalizations_last_7days": "who_hospitalizations_7d_last",
    "Covid_new_icu_admissions_last_7days": "who_icu_admissions_7d_last",
    "Covid_new_hospitalizations_last_28days": "who_hospitalizations_28d_last",
    "Covid_new_icu_admissions_last_28days": "who_icu_admissions_28d_last",
})

master = master.merge(
    hosp_monthly,
    left_on=["iso3", "date"],
    right_on=["iso3", "month_date"],
    how="left",
    validate="one_to_one"
).drop(columns=["month_date"])


# ============================================================
# 5. BANCO MUNDIAL: INDICADORES ANUALES
# ============================================================

print("5/7 - Procesando Banco Mundial...")

wb = pd.read_csv(WB_FILE)

wb = wb[
    wb["Country Code"].isin(common_codes)
    & wb["Series Code"].isin(WB_INDICATORS)
].copy()

year_columns = [
    col for col in wb.columns
    if col[:4].isdigit() and "[YR" in col
]

wb_long = wb.melt(
    id_vars=["Country Code", "Series Code"],
    value_vars=year_columns,
    var_name="year_label",
    value_name="value"
)

wb_long["year"] = wb_long["year_label"].str[:4].astype(int)
wb_long["value"] = pd.to_numeric(wb_long["value"], errors="coerce")

wb_long = wb_long[
    wb_long["year"].between(2020, 2025)
].copy()

wb_long["variable"] = wb_long["Series Code"].map(WB_INDICATORS)

wb_wide = (
    wb_long.pivot_table(
        index=["Country Code", "year"],
        columns="variable",
        values="value",
        aggfunc="first"
    )
    .reset_index()
    .rename(columns={"Country Code": "iso3"})
)

master = master.merge(
    wb_wide,
    on=["iso3", "year"],
    how="left",
    validate="many_to_one"
)


# ============================================================
# 6. OMS: VACUNACIÓN
# ============================================================

print("6/7 - Procesando vacunación...")

vax = pd.read_csv(WHO_VAX_FILE)

vax = vax[
    vax["GROUP"].astype(str).str.lower().eq("all")
].copy()

vax["iso3"] = vax["COUNTRY"].map(normalize_code)
vax["DATE"] = pd.to_datetime(vax["DATE"], errors="coerce")

vax["COVID_VACCINE_ADM_1D"] = pd.to_numeric(
    vax["COVID_VACCINE_ADM_1D"], errors="coerce"
)

vax["month_date"] = month_start(vax["DATE"])

vax = vax[
    vax["iso3"].isin(common_codes)
    & vax["month_date"].between(START, END)
].copy()

vax_monthly = (
    vax.sort_values("DATE")
    .groupby(["iso3", "month_date"], as_index=False)
    .agg(
        who_vaccine_adm_1d_all=("COVID_VACCINE_ADM_1D", "last"),
        vaccination_observation_date=("DATE", "last"),
    )
)

master = master.merge(
    vax_monthly,
    left_on=["iso3", "date"],
    right_on=["iso3", "month_date"],
    how="left",
    validate="one_to_one"
).drop(columns=["month_date"])


# ============================================================
# 7. VALIDACIÓN Y EXPORTACIÓN
# ============================================================

print("7/7 - Validando y exportando...")

master = master.sort_values(["iso3", "date"]).reset_index(drop=True)

if master.duplicated(["iso3", "year", "month"]).any():
    raise ValueError("El dataset maestro contiene claves duplicadas.")

expected_rows = len(common_codes) * 72

if len(master) != expected_rows:
    raise ValueError(
        f"Se esperaban {expected_rows} filas y hay {len(master)}."
    )

# Informe de calidad
report_lines = [
    "INFORME DE CALIDAD - DATASET MAESTRO MENSUAL",
    "=" * 55,
    f"Países y territorios: {master['iso3'].nunique()}",
    f"Filas: {len(master)}",
    f"Fecha inicial: {master['date'].min()}",
    f"Fecha final: {master['date'].max()}",
    f"Duplicados ISO3-año-mes: "
    f"{master.duplicated(['iso3', 'year', 'month']).sum()}",
    "",
    "VALORES AUSENTES POR VARIABLE",
    "-" * 55,
]

for col in master.columns:
    missing_pct = master[col].isna().mean() * 100
    report_lines.append(f"{col}: {missing_pct:.2f}%")

report_lines.extend([
    "",
    "COBERTURA POR FUENTE",
    "-" * 55,
])

source_groups = {
    "Clima": climate,
    "OMS COVID": covid_monthly,
    "OMS hospitalizaciones/UCI": hosp_monthly,
    "Banco Mundial": wb_wide,
    "OMS vacunación": vax_monthly,
}

for name, df in source_groups.items():
    report_lines.append(
        f"{name}: {df['iso3'].nunique()} códigos; "
        f"{len(df)} registros"
    )

report_lines.extend([
    "",
    "NOTAS METODOLÓGICAS",
    "-" * 55,
    "- Casos y fallecimientos: suma de reportes semanales por mes.",
    "- Hospitalizaciones y UCI: último valor semanal no ausente del mes.",
    "- Banco Mundial: frecuencia anual; valor asociado a los meses del año.",
    "- Vacunación: observaciones trimestrales, sin forward-fill.",
    "- Los valores ausentes no se interpolan ni se sustituyen por cero.",
    "- Date_reported representa fecha de reporte, no fecha de infección.",
])

(PROCESSED / "master_quality_report.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# Cobertura por país
coverage = (
    master.groupby(["iso3", "country_cru"], as_index=False)
    .agg(
        months=("date", "count"),
        months_with_cases=("who_new_cases", "count"),
        months_with_deaths=("who_new_deaths", "count"),
        months_with_hospitalizations=(
            "who_hospitalizations_7d_last", "count"
        ),
        months_with_climate=("tmp", "count"),
        months_with_wb_population=("wb_population", "count"),
        months_with_vaccination=(
            "who_vaccine_adm_1d_all", "count"
        ),
    )
)

master.to_csv(
    PROCESSED / "master_monthly.csv",
    index=False,
    encoding="utf-8-sig"
)

master.to_parquet(
    PROCESSED / "master_monthly.parquet",
    index=False
)

coverage.to_csv(
    PROCESSED / "master_country_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nIntegración completada.")
print(f"Países: {master['iso3'].nunique()}")
print(f"Filas: {len(master)}")
print(f"Columnas: {len(master.columns)}")
print(f"CSV: {PROCESSED / 'master_monthly.csv'}")
print(f"Parquet: {PROCESSED / 'master_monthly.parquet'}")
print(f"Informe: {PROCESSED / 'master_quality_report.txt'}")
