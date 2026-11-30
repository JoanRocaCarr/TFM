
from pathlib import Path
import pandas as pd
import pycountry
import unicodedata

ROOT = Path(__file__).resolve().parents[1]

CLIMATE = ROOT / "data/processed/climate_country_monthly.csv"
WHO_COVID = ROOT / "data/raw/who/WHO-COVID-19-global-data.csv"
WHO_HOSP = ROOT / "data/raw/who/WHO-COVID-19-global-hosp-icu-data.csv"
WHO_VAC = ROOT / "data/raw/who/COV_VAC_UPTAKE_2024.csv"
WB = ROOT / "data/raw/worldbank/c7191966-313e-4c5b-8d4d-b79cb6c9bd52_Data.csv"

OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

# Equivalencias explícitas para nombres particulares de CRU.
# Se revisarán los nombres que no se puedan identificar.
ALIASES = {
    "Bosnia-Herzegovinia": "BIH",
    "Ivory_Coast": "CIV",
    "Ivory Coast": "CIV",
    "Swaziland": "SWZ",
    "Turkey": "TUR",
    "Macedonia": "MKD",

    "Brunei": "BRN",
    "Central African Rep": "CAF",
    "DR Congo": "COD",
    "East Timor": "TLS",
    "Faeroes": "FRO",
    "Macau": "MAC",
    "Russia": "RUS",
    "Sao Tome + Principe": "STP",
    "St Kitts and Nevis": "KNA",
    "Vanatu": "VUT",
    "Puerto Rica": "PRI",
    "Reunion": "REU",

    "Kosovo": "XKX",
}

def normalize_name(value):
    value = str(value).strip().replace("_", " ")
    return " ".join(value.split())

def resolve_country(name):
    original = str(name).strip()

    if original in ALIASES:
        return ALIASES[original], "manual_alias"

    cleaned = normalize_name(original)

    try:
        country = pycountry.countries.lookup(cleaned)
        return country.alpha_3, "pycountry_lookup"
    except LookupError:
        return None, "unmatched"

# 1. Inventario de nombres CRU
climate = pd.read_csv(CLIMATE, usecols=["country"])

counts = (
    climate["country"]
    .value_counts(dropna=False)
    .rename_axis("country")
    .reset_index(name="monthly_records")
)

rows = []

for name in counts["country"]:
    if pd.isna(name):
        iso3, method = None, "missing_name"
    else:
        iso3, method = resolve_country(name)

    rows.append({
        "country": name,
        "iso3": iso3,
        "mapping_method": method,
    })

mapping = pd.DataFrame(rows)
mapping = counts.merge(mapping, on="country", how="left")

mapping.to_csv(
    OUT / "country_name_iso3_mapping_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Validación de códigos ISO2 de OMS COVID
covid = pd.read_csv(WHO_COVID, usecols=["Country_code"])

iso2_rows = []

for code in sorted(covid["Country_code"].dropna().unique()):
    country = pycountry.countries.get(alpha_2=str(code).upper())
    iso2_rows.append({
        "iso2": code,
        "iso3": country.alpha_3 if country else None,
        "valid": country is not None,
    })

pd.DataFrame(iso2_rows).to_csv(
    OUT / "who_iso2_iso3_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# 3. Validación de códigos ISO3 de OMS hospitalizaciones y vacunación
codes = set()

hospital = pd.read_csv(WHO_HOSP, usecols=["Country_code"])
codes.update(hospital["Country_code"].dropna().astype(str).str.upper())

vac = pd.read_csv(WHO_VAC, usecols=["COUNTRY"])
codes.update(vac["COUNTRY"].dropna().astype(str).str.upper())

# 4. Validación de códigos ISO3 de Banco Mundial
wb = pd.read_csv(WB, usecols=["Country Code"])
codes.update(wb["Country Code"].dropna().astype(str).str.upper())

iso3_rows = []

for code in sorted(codes):
    country = pycountry.countries.get(alpha_3=code)
    iso3_rows.append({
        "iso3": code,
        "country_name": country.name if country else None,
        "valid": country is not None,
    })

pd.DataFrame(iso3_rows).to_csv(
    OUT / "iso3_source_codes_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# 5. Resumen
print("\n========== AUDITORÍA DE PAÍSES ==========")
print("Territorios climáticos:", len(mapping))
print("\nMétodos de correspondencia:")
print(mapping["mapping_method"].value_counts().to_string())

unmatched = mapping[mapping["iso3"].isna()]

print("\nTerritorios climáticos sin ISO3:", len(unmatched))
print(unmatched[["country", "monthly_records"]].to_string(index=False))

print("\nCódigos ISO2 OMS no reconocidos:")
print(
    pd.DataFrame(iso2_rows)
    .query("valid == False")["iso2"]
    .tolist()
)

print("\nCódigos ISO3 no reconocidos:")
print(
    pd.DataFrame(iso3_rows)
    .query("valid == False")["iso3"]
    .tolist()
)

print("\nArchivos de auditoría generados en data/processed/")
print(" - country_name_iso3_mapping_audit.csv")
print(" - who_iso2_iso3_audit.csv")
print(" - iso3_source_codes_audit.csv")
