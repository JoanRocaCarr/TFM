# Predicció de la gravetat de brots epidèmics

Projecte de recerca del TFM de Joan Roca Carreira. El repositori implementa un pipeline reproduïble per preparar sèries epidemiològiques país-setmana, integrar indicadors socioeconòmics i dades climàtiques opcionals, entrenar models predictius i avaluar-ne la generalització temporal i geogràfica.

> **Abast metodològic actual:** el repositori utilitza dades de COVID-19 de l'OMS com a domini font. La variable objectiu configurada és un *proxy* experimental de mortalitat reportada futura a quatre setmanes per 100.000 habitants; no és una escala clínica de gravetat ni una definició epidemiològica universal. Cal validar-la amb la direcció del TFM abans d'interpretar-ne els resultats.

> **Dades no incloses:** no es versionen dades brutes, dades processades, models entrenats ni resultats experimentals. Tampoc s'inclouen sèries climàtiques ni conjunts de grip A, grip espanyola o hantavirus. La integració d'aquestes fonts està preparada mitjançant un contracte de dades, però no es poden calcular ni reportar resultats per a aquests dominis fins que s'hi incorporin dades compatibles.

## Estructura

```text
.
├── configs/                 # Fonts, objectiu, models i transfer learning
├── data/
│   ├── raw/                 # Dades d'origen (no versionades)
│   ├── interim/
│   └── processed/           # Panell país-setmana i informes de qualitat
├── docs/                    # Diccionari i decisions metodològiques
├── notebooks/               # Anàlisi reproduïble en format .ipynb
├── scripts/                 # Punts d'entrada de línia de comandes
├── src/epipred/             # Codi del pipeline
├── tests/                   # Proves unitàries
├── models/                  # Checkpoints i pipelines entrenats (no versionats)
├── results/                 # Mètriques, prediccions i fragments TikZ generats
└── TFM_Joan_Roca_Carreira_UOC.tex
```

## Requisits i instal·lació

Es recomana Python 3.11 en un entorn virtual.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Si només es volen executar els scripts i no les notebooks, `pip install -e .` instal·la les dependències principals. Per a CUDA, instal·la la distribució de PyTorch adequada al maquinari des de la [pàgina oficial de PyTorch](https://pytorch.org/get-started/locally/).

## Execució completa

Executa les ordres des de l'arrel del repositori.

### 1. Descarregar les dades epidemiològiques OMS

```bash
python scripts/download_who.py
```

El script descarrega el fitxer setmanal enllaçat actualment des de la pàgina de dades de la [WHO COVID-19 dashboard](https://data.who.int/dashboards/covid19/data) i en registra la URL, la data de descàrrega, la mida i el SHA-256 a `data/raw/metadata/source_manifest.json`.

La OMS adverteix que les sèries poden revisar-se retrospectivament i que la detecció, les definicions de cas, les proves i les pràctiques de notificació varien per país i període. Una setmana absent es manté com a valor absent: **no es converteix en zero**.

### 2. Descarregar indicadors del World Bank

```bash
python scripts/download_worldbank.py
```

Es consulten els indicadors WDI configurats a `configs/sources.yaml` a través de l'API v2: població, PIB per càpita i despesa sanitària. El codi gestiona la paginació de l'API i exclou registres agregats sense codi ISO3.

### 3. Afegir dades climàtiques (opcional fins a concretar el proveïdor)

Desa `data/raw/climate/climate_weekly.csv` amb, com a mínim, aquestes columnes:

| Columna | Tipus | Definició / unitat |
|---|---|---|
| `iso3` | text | Codi de país ISO 3166-1 alpha-3 |
| `year` | enter | Any ISO |
| `week` | enter | Setmana ISO, de l'1 al 53 |
| `temperature_mean` | numèric | Temperatura mitjana setmanal en °C |
| `humidity_mean` | numèric | Humitat relativa mitjana setmanal en % |

Una fila ha de representar un únic país i setmana. No combinis resolucions diferents sense documentar l'agregació. Registra a `data/README.md` el proveïdor, l'URL, la data de descàrrega, les variables, les unitats, la cobertura geogràfica/temporal i la llicència. El TFM encara no fixa aquest proveïdor; per això el pipeline no descarrega automàticament dades climàtiques.

### 4. Construir el panell país-setmana

```bash
python scripts/build_dataset.py
```

Genera:

- `data/processed/country_weekly.csv`
- `data/processed/data_quality_report.json`

Revisa el report de qualitat abans de continuar. Les setmanes absents no s'imputen a zero i les correccions negatives de la font es conserven. Els indicadors WDI anuals s'alineen amb un retard conservador d'un any (configurable a `configs/sources.yaml`) per reduir la disponibilitat retrospectiva d'informació; no es converteixen en mesures setmanals reals.

### 5. Entrenar i avaluar models baseline

```bash
python scripts/train_baselines.py
```

S'entrenen Random Forest i XGBoost. S'executen tres protocols: holdout temporal (anys configurats), validació creuada temporal en el període d'entrenament i LORO (*Leave-One-WHO-Region-Out*). L'ajust d'hiperparàmetres només utilitza el període d'entrenament. La validació temporal inclou un *purge gap* igual a l'horitzó de l'objectiu per evitar solapament d'etiquetes.

Per ometre LORO (menys cost computacional):

```bash
python scripts/train_baselines.py --skip-loro
```

### 6. Entrenar LSTM i Transformer

```bash
python scripts/train_deep_learning.py
```

Per executar també els folds geogràfics LORO:

```bash
python scripts/train_deep_learning.py --loro
```

La construcció de seqüències es fa dins de cada país i només admet setmanes consecutives. La imputació i l'escalat s'ajusten amb les dades d'entrenament, mai amb test. S'aplica early stopping a una validació temporal interna.

### 7. Interpretabilitat SHAP

```bash
python scripts/run_shap.py
```

Genera explicacions Tree SHAP per Random Forest i XGBoost, i Gradient SHAP per LSTM i Transformer quan els checkpoints corresponents existeixen. Les explicacions profundes agreguen les contribucions al llarg de la finestra temporal sumant-les per predictor; aquesta decisió queda indicada als fitxers generats.

### 8. Transfer learning entre malalties

```bash
python scripts/train_transfer_learning.py
```

Aquest pas requereix abans els checkpoints COVID-19 i CSV harmonitzats de cada malaltia objectiu. Configura els fitxers i els anys d'entrenament/test a `configs/transfer.yaml`. Cada domini ha de compartir exactament els noms i l'ordre dels predictors amb el domini font; el programa bloqueja la transferència quan no coincideixen. Compara `scratch`, `frozen_encoder` i `full_finetuning`.

### 9. Actualitzar les figures TikZ de la memòria

```bash
python scripts/export_tikz_figures.py
```

Després de cada execució experimental, aquest script exporta fragments PGFPlots/TikZ a `results/figures/tikz/`. La memòria TeX els incorpora automàticament. Si encara no hi ha resultats reals, les figures empíriques mostren un avís explícit en lloc de dades fictícies.

## Notebooks

Les notebooks es troben a `notebooks/` i cobreixen ingesta, EDA, models baseline, deep learning i interpretabilitat/transfer learning. Es poden obrir amb JupyterLab:

```bash
jupyter lab
```

Executa-les en ordre i des de l'arrel del repositori. Les notebooks no contenen resultats precomputats ni dades fictícies.

## Definició de l'objectiu: limitació que cal resoldre al TFM

`configs/target.yaml` implementa provisionalment:

\[
Y_{c,t}=\frac{\sum_{h=1}^{4}D_{c,t+h}}{P_{c,t}}\times 100\,000,
\]

on \(D_{c,t+h}\) són les morts reportades a les quatre setmanes ISO posteriors per al país \(c\), i \(P_{c,t}\) és la població anual disponible a la setmana d'origen. L'etiqueta només es calcula quan existeixen les quatre setmanes futures i una població positiva.

Aquesta variable és una mesura de mortalitat reportada futura, no una mesura directa de la gravetat clínica d'un brot. La seva idoneïtat, la finestra de predicció, la població de referència i les variables admissibles s'han d'aprovar i justificar abans d'interpretar els resultats.

## Sortides generades

| Directori | Contingut |
|---|---|
| `data/processed/` | Panell harmonitzat i informe de qualitat |
| `models/` | Models `.joblib`, checkpoints `.pt` i preprocessadors |
| `results/metrics/` | Mètriques, prediccions, historial d'entrenament i importàncies |
| `results/figures/shap/` | Sortides SHAP i dades per a les figures |
| `results/figures/tikz/` | Fragments TikZ/PGFPlots per a la memòria |

Aquests fitxers es generen localment i estan exclosos de Git mitjançant `.gitignore`.

## Tests i qualitat del codi

```bash
pytest
python -m compileall -q src scripts tests
```

GitHub Actions executa les proves unitàries en cada push i pull request.

## Reproducibilitat i precaucions

- Llavor aleatòria per defecte: `42`.
- Les particions temporals s'ordenen per setmanes ISO i purguen quatre setmanes abans de cada validació, segons l'horitzó provisional.
- LORO utilitza les regions OMS presents a les dades. Si en falta alguna, cal explicar la cobertura real; no s'ha d'afirmar que s'han validat sis regions si no és així.
- Les dades d'origen poden tenir revisions, absències i canvis de definició. La data de descàrrega i el checksum permeten identificar la versió analitzada.
- Les dades climàtiques, els conjunts de grip A, grip espanyola i hantavirus no s'han proporcionat. No s'han generat observacions ni mètriques per a aquests dominis.
- No es poden publicar conclusions de rendiment fins que les execucions amb dades reals hagin finalitzat i s'hagin revisat les mètriques, les exclusions i la cobertura.

## Fonts de dades i documentació

- WHO, *COVID-19 dashboard data*: <https://data.who.int/dashboards/covid19/data>
- World Bank, *World Development Indicators*: <https://databank.worldbank.org/source/world-development-indicators>
- World Bank, *Indicators API v2*: <https://datahelpdesk.worldbank.org/knowledgebase/articles/889392>
- Diccionari de dades: [`docs/data_dictionary.md`](docs/data_dictionary.md)
- Decisions metodològiques: [`docs/methodology_decisions.md`](docs/methodology_decisions.md)
