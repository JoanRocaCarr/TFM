
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

files = {
    "clima": ROOT / "data/processed/climate_country_monthly.csv",
    "covid": ROOT / "data/raw/who/WHO-COVID-19-global-data.csv",
    "hospital": ROOT / "data/raw/who/WHO-COVID-19-global-hosp-icu-data.csv",
    "vacunacion": ROOT / "data/raw/who/COV_VAC_UPTAKE_2024.csv",
    "worldbank": ROOT / "data/raw/worldbank/c7191966-313e-4c5b-8d4d-b79cb6c9bd52_Data.csv",
}

# 1. CLIMA
clima = pd.read_csv(files["clima"])

print("\n========== CLIMA ==========")
print("Filas:", len(clima))
print("Países/territorios:", clima["country"].nunique())
print("Fechas:", clima["date"].min(), "->", clima["date"].max())
print("Países/territorios de ejemplo:")
print(sorted(clima["country"].dropna().unique())[:40])
print("\nPorcentaje de valores ausentes:")
print((clima.isna().mean() * 100).round(2).to_string())

# 2. OMS COVID
covid = pd.read_csv(files["covid"])

print("\n========== OMS COVID ==========")
print("Filas:", len(covid))
print("Códigos de país distintos:", covid["Country_code"].nunique())
print("Fechas:", covid["Date_reported"].min(), "->", covid["Date_reported"].max())
print("Códigos de ejemplo:")
print(sorted(covid["Country_code"].dropna().unique())[:30])

# 3. OMS HOSPITALIZACIONES
hospital = pd.read_csv(files["hospital"])

print("\n========== OMS HOSPITALIZACIONES ==========")
print("Filas:", len(hospital))
print("Códigos de país distintos:", hospital["Country_code"].nunique())
print("Valores ausentes (%):")
print((hospital.isna().mean() * 100).round(2).to_string())

# 4. OMS VACUNACIÓN
vac = pd.read_csv(files["vacunacion"])

print("\n========== OMS VACUNACIÓN ==========")
print("Filas del grupo all:", len(vac[vac["GROUP"] == "all"]))
print("Fechas del grupo all:")
print(sorted(vac.loc[vac["GROUP"] == "all", "DATE"].dropna().unique()))
print("Ejemplos del grupo all:")
print(vac[vac["GROUP"] == "all"].head(10).to_string(index=False))

# 5. BANCO MUNDIAL
wb = pd.read_csv(files["worldbank"])

print("\n========== BANCO MUNDIAL ==========")
print("Filas:", len(wb))
print("Países/códigos distintos:", wb["Country Code"].nunique())
print("Indicadores:")
print(sorted(wb["Series Code"].dropna().unique()))
print("Columnas de años:")
print([c for c in wb.columns if "[YR" in c])

print("\n========== DIAGNÓSTICO COMPLETADO ==========")
