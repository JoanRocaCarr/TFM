# Dades del projecte

Les dades d'origen no es distribueixen dins del repositori. Abans de descarregar-les o compartir-les, comprova les condicions d'ús, citació i redistribució de cada proveïdor.

## OMS — COVID-19

- Pàgina oficial: <https://data.who.int/dashboards/covid19/data>
- Fitxer setmanal utilitzat pel codi: enllaç `WHO-COVID-19-global-data.csv` de la pàgina oficial.
- Destinació local: `data/raw/who/who_covid19.csv`.
- El script desa la URL, la data UTC, mida, columnes i SHA-256 a `data/raw/metadata/source_manifest.json`.

La OMS informa que des d'agost de 2023 ja no exigeix notificació diària i que actualitza setmanalment les sèries; les observacions històriques poden ser corregides retrospectivament. Els recomptes depenen de les definicions, la detecció, les proves i les pràctiques de notificació. No tractis automàticament una observació absent com un zero.

## World Bank — World Development Indicators

- Catàleg: <https://databank.worldbank.org/source/world-development-indicators>
- API v2: <https://api.worldbank.org/v2/>
- Destinació local: `data/raw/worldbank/`.

Indicadors configurats a `configs/sources.yaml`:

| Codi WDI | Nom local | Unitat / interpretació |
|---|---|---|
| `SP.POP.TOTL` | `population` | Nombre de persones |
| `NY.GDP.PCAP.CD` | `gdp_per_capita_usd` | PIB per càpita, USD corrents |
| `SH.XPD.CHEX.GD.ZS` | `health_expenditure_pct_gdp` | Despesa sanitària, % del PIB |
| `SH.XPD.CHEX.PC.CD` | `health_expenditure_per_capita_usd` | Despesa sanitària per càpita, USD corrents |

L'API pot retornar valors absents per a alguns països/anys. Les dades anuals s'uneixen al panell setmanal per país i any després d'aplicar un retard conservador d'un any (configurable a `configs/sources.yaml`). No s'interpolen ni s'han de descriure com a mesures setmanals.

## Clima — proveïdor pendent de concretar

El TFM esmenta variables climàtiques i NOAA com a possible recurs, però el repositori original no identifica un conjunt descarregable, endpoint, producte, resolució o llicència. Per tant, el codi no tria un proveïdor per compte de l'autor.

El fitxer harmonitzat opcional ha d'estar a `data/raw/climate/climate_weekly.csv` i tenir com a mínim:

```text
iso3,year,week,temperature_mean,humidity_mean
ESP,2020,1,8.4,71.2
```

La fila anterior és **només un exemple de format**, no una observació real ni una dada recomanada per al model. Temperatura en graus Celsius, humitat relativa en percentatge i setmana/any ISO. Una sola observació per país-setmana. Documenta la font original, l'agregació espacial i temporal, unitats, cobertura, data de descàrrega, checksum i llicència.

## Dades per a transfer learning

El repositori no inclou sèries de grip A, grip espanyola o hantavirus. Quan estiguin disponibles, harmonitza-les al mateix esquema país-setmana i desa-les a les rutes definides a `configs/transfer.yaml`. La compatibilitat de variables, unitats i objectiu ha de ser justificada abans de transferir pesos.

## Privacitat i versionat

Les dades es mantenen fora de Git. No hi afegeixis dades personals, dades amb llicència incompatible o arxius que no es puguin redistribuir. Els fitxers de dades locals estan exclosos per `.gitignore`.
