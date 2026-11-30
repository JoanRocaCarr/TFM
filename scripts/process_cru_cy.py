# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 20:46:37 2026

@author: Joan
"""


from pathlib import Path
from collections import defaultdict
import re

import pandas as pd


# ---------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "cru_cy_4.10"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_CSV = OUTPUT_DIR / "climate_country_monthly.csv"
OUTPUT_PARQUET = OUTPUT_DIR / "climate_country_monthly.parquet"
OUTPUT_REPORT = OUTPUT_DIR / "climate_processing_report.txt"

# Se detectan automáticamente las carpetas de variables.
# Estas son las variables esperadas en CRU-CY.
EXPECTED_VARIABLES = {
    "cld", "dtr", "frs", "pet", "pre",
    "tmn", "tmp", "tmx", "vap", "wet"
}

MISSING_VALUES = {-999.0, -9999.0, -999.9}


# ---------------------------------------------------------
# FUNCIONES
# ---------------------------------------------------------

def identify_file(path):
    """
    Extrae país y variable del nombre de archivo:
    crucy.v4.10.1901.2025.Spain.tmp.per
    """
    match = re.match(
        r"^crucy\.v4\.10\.\d{4}\.\d{4}\.(.+)\.([a-z]{3})\.per$",
        path.name,
        flags=re.IGNORECASE
    )

    if not match:
        return None, None

    country = match.group(1).replace("_", " ").strip()
    variable = match.group(2).lower()

    return country, variable


def parse_per_file(path):
    """
    Lee las filas anuales de un archivo .per.
    Extrae año y los doce valores mensuales.
    Ignora las columnas estacionales y anuales.
    """
    monthly_data = {}

    with path.open("r", encoding="latin-1") as file:
        for line in file:
            tokens = line.split()

            if len(tokens) < 13:
                continue

            # Las filas de datos comienzan con un año.
            if not re.fullmatch(r"\d{4}", tokens[0]):
                continue

            year = int(tokens[0])

            if not 1901 <= year <= 2025:
                continue

            try:
                values = [
                    float(value.replace("D", "E").replace("d", "e"))
                    for value in tokens[1:13]
                ]
            except ValueError:
                continue

            if len(values) != 12:
                continue

            for month, value in enumerate(values, start=1):
                if value in MISSING_VALUES:
                    value = float("nan")

                date = f"{year:04d}-{month:02d}-01"
                monthly_data[date] = value

    return monthly_data


# ---------------------------------------------------------
# PROCESAMIENTO
# ---------------------------------------------------------

def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"No se encuentra la carpeta de datos: {RAW_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clave: (país, fecha). Valor: variables climáticas.
    records = defaultdict(dict)

    processed_files = 0
    failed_files = []
    files_by_variable = defaultdict(int)
    countries_by_variable = defaultdict(set)

    per_files = sorted(RAW_DIR.rglob("*.per"))

    print(f"Archivos .per encontrados: {len(per_files)}")

    for index, path in enumerate(per_files, start=1):
        country, variable = identify_file(path)

        if country is None:
            failed_files.append(
                f"{path}: nombre de archivo no reconocido"
            )
            continue

        # Excluir el agregado global "all".
        if country.lower() == "all":
            continue

        try:
            monthly_data = parse_per_file(path)

            if not monthly_data:
                failed_files.append(
                    f"{path}: no se encontraron datos mensuales"
                )
                continue

            for date, value in monthly_data.items():
                records[(country, date)][variable] = value

            processed_files += 1
            files_by_variable[variable] += 1
            countries_by_variable[variable].add(country)

        except Exception as error:
            failed_files.append(f"{path}: {error}")

        if index % 100 == 0 or index == len(per_files):
            print(f"Procesados {index}/{len(per_files)} archivos")

    if not records:
        raise RuntimeError(
            "No se han podido extraer registros. "
            "Hay que revisar el formato de los archivos .per."
        )

    # Crear una tabla con una fila por país y mes.
    rows = []

    for (country, date), values in records.items():
        row = {
            "country": country,
            "date": date,
            **values
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Completar las columnas esperadas, aunque alguna variable falte.
    for variable in sorted(EXPECTED_VARIABLES):
        if variable not in df.columns:
            df[variable] = float("nan")

    # Tipos y orden.
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    columns = [
        "country", "date", "year", "month",
        "tmp", "tmn", "tmx", "pre", "dtr",
        "vap", "cld", "wet", "frs", "pet"
    ]

    df = df[columns]
    df = df.sort_values(["country", "date"])
    df = df.drop_duplicates(
        subset=["country", "date"],
        keep="last"
    ).reset_index(drop=True)

    # Exportar CSV.
    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
        float_format="%.4f"
    )

    # Exportar Parquet si está instalado pyarrow o fastparquet.
    parquet_status = "No generado: instala pyarrow para habilitarlo."

    try:
        df.to_parquet(OUTPUT_PARQUET, index=False)
        parquet_status = f"Generado: {OUTPUT_PARQUET}"
    except (ImportError, ModuleNotFoundError):
        pass

    # Diagnóstico de cobertura.
    countries = sorted(df["country"].unique())
    variables_found = sorted(
        set(files_by_variable.keys())
    )

    expected_combinations = {
        (country, variable)
        for country in countries
        for variable in EXPECTED_VARIABLES
    }

    available_combinations = {
        (country, variable)
        for variable, country_set in countries_by_variable.items()
        for country in country_set
    }

    missing_combinations = sorted(
        expected_combinations - available_combinations
    )

    report = [
        "INFORME DE PROCESAMIENTO CRU-CY 4.10",
        "=" * 45,
        f"Archivos .per encontrados: {len(per_files)}",
        f"Archivos procesados correctamente: {processed_files}",
        f"Países/territorios incluidos: {len(countries)}",
        f"Registros país-mes: {len(df)}",
        f"Fecha inicial: {df['date'].min().date()}",
        f"Fecha final: {df['date'].max().date()}",
        f"Variables encontradas: {', '.join(variables_found)}",
        "",
        "Archivos procesados por variable:"
    ]

    for variable in sorted(EXPECTED_VARIABLES):
        report.append(
            f"  {variable}: {files_by_variable[variable]}"
        )

    report.extend([
        "",
        f"Combinaciones país-variable ausentes: "
        f"{len(missing_combinations)}"
    ])

    for country, variable in missing_combinations:
        report.append(f"  {country}: {variable}")

    report.extend([
        "",
        f"Errores de lectura: {len(failed_files)}"
    ])

    report.extend(f"  {error}" for error in failed_files)
    report.extend([
        "",
        f"CSV: {OUTPUT_CSV}",
        f"Parquet: {parquet_status}"
    ])

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nPROCESAMIENTO FINALIZADO")
    print(f"Países/territorios: {len(countries)}")
    print(f"Registros país-mes: {len(df)}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Parquet: {parquet_status}")
    print(f"Informe: {OUTPUT_REPORT}")

    if failed_files or missing_combinations:
        print(
            "\nATENCIÓN: revisa el informe para comprobar "
            "los archivos o variables ausentes."
        )


if __name__ == "__main__":
    main()
