# Diccionari de dades

El conjunt de dades principal és un panell setmanal per país. Les denominacions locals poden variar respecte als fitxers originals; el preprocessament les normalitza.

| Variable | Origen | Freqüència | Descripció / unitat |
|---|---|---|---|
| `iso3` | OMS / ISO-3166 | Per país | Codi ISO alfa-3 |
| `country` | OMS | Per país | Nom de país retornat per l'OMS |
| `who_region` | OMS | Per país | Regió OMS (AFRO, AMRO, SEARO, EURO, EMRO, WPRO) |
| `week_start` | Derivada | Setmanal | Dilluns de la setmana ISO |
| `year`, `week` | Derivada | Setmanal | Any i setmana ISO |
| `new_cases` | OMS COVID-19 | Setmanal | Nous casos reportats durant la setmana |
| `new_deaths` | OMS COVID-19 | Setmanal | Noves morts reportades durant la setmana |
| `cumulative_cases` | OMS COVID-19 | Setmanal | Últim recompte acumulat disponible dins de la setmana |
| `cumulative_deaths` | OMS COVID-19 | Setmanal | Últim recompte acumulat disponible dins de la setmana |
| `population` | World Bank WDI `SP.POP.TOTL` | Anual, retardada un any i alineada a setmana | Població total del país |
| `gdp_per_capita_usd` | World Bank WDI `NY.GDP.PCAP.CD` | Anual, retardada un any i alineada a setmana | PIB per càpita en USD corrents |
| `health_expenditure_pct_gdp` | World Bank WDI `SH.XPD.CHEX.GD.ZS` | Anual, retardada un any i alineada a setmana | Despesa sanitària com a percentatge del PIB |
| `health_expenditure_per_capita_usd` | World Bank WDI `SH.XPD.CHEX.PC.CD` | Anual, retardada un any i alineada a setmana | Despesa sanitària per càpita en USD corrents |
| `temperature_mean` | Fitxer climàtic harmonitzat | Setmanal | Temperatura mitjana en °C; proveïdor pendent |
| `humidity_mean` | Fitxer climàtic harmonitzat | Setmanal | Humitat relativa mitjana en %; proveïdor pendent |
| `*_ma4` | Derivada | Setmanal | Mitjana mòbil retrospectiva de quatre setmanes, inclosa la setmana actual |
| `*_lag1`, `*_lag2`, `*_lag3` | Derivada | Setmanal | Retards d'una, dues i tres setmanes |
| `future_deaths_per_100k_4w` | Derivada | Setmanal | Proxy provisional: morts reportades en les quatre setmanes posteriors dividides per la població de la setmana d'origen i multiplicades per 100.000 |

## Tractament de valors absents i revisions

Les setmanes no observades s'incorporen com a files amb valors epidemiològics absents. No s'interpreten com a zero. Les correccions negatives reportades per l'OMS es conserven i es quantifiquen a l'informe de qualitat; no es trunquen automàticament.

Els indicadors del World Bank són anuals i s'uneixen per `iso3` i `year` després d'aplicar el retard conservador configurat (un any per defecte). La seva presència en cada fila setmanal no implica que s'hagi mesurat cada setmana.

## Objectiu provisional

Per al país \(c\) i la setmana \(t\):

\[
Y_{c,t}=\frac{D_{c,t+1}+D_{c,t+2}+D_{c,t+3}+D_{c,t+4}}{P_{c,t}}\times100\,000.
\]

L'objectiu només es calcula si les quatre setmanes futures tenen morts reportades vàlides i la població és positiva. És un proxy de mortalitat reportada futura, no una escala clínica de gravetat.
