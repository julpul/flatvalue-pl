# FlatValue PL

[![CI](https://github.com/julpul/flatvalue-pl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/julpul/flatvalue-pl/actions/workflows/ci.yml)

Wycena mieszkań w polskich miastach: model ML (LightGBM) wystawiony przez
FastAPI, z interfejsem w Streamlit, śledzeniem eksperymentów w MLflow
i pipeline'em retreningu, który promuje lepszy model przez pull request.

Projekt zaliczeniowy z przedmiotu SUML (PJATK).

> **Status:** szkielet repozytorium (T01) + pobieranie danych i EDA (T02).
> Pozostałe moduły w `src/flatvalue/` są placeholderami – każdy ma w
> docstringu numer taska, w którym powstaje.

## Wymagania

- [uv](https://docs.astral.sh/uv/getting-started/installation/) – zarządza
  Pythonem 3.11 i zależnościami (sam pobierze właściwą wersję Pythona)
- `make`
- Docker z Docker Compose – do `make up`
- token Kaggle – do `make data` (tylko do pierwszego pobrania i regeneracji –
  patrz „Przechowywanie surowych danych”)
- `git-lfs` – do odczytu surowych danych z repo (po `make install`:
  `git lfs install`)
- tylko macOS: `brew install libomp` – LightGBM nie dołącza biblioteki OpenMP
  do swojego pakietu i bez niej nie da się go zaimportować

## Quickstart

```bash
git clone https://github.com/julpul/flatvalue-pl.git && cd flatvalue-pl
cp .env.example .env    # uzupełnij KAGGLE_USERNAME i KAGGLE_KEY
make install            # .venv z uv.lock + hooki pre-commit
make test               # sanity check
```

## Komendy `make`

| Komenda | Co robi | Dostępne od |
| --- | --- | --- |
| `make install` | tworzy `.venv` z `uv.lock` (ze wszystkimi extras) i instaluje hooki pre-commit | T01 |
| `make lint` | `ruff check`, `black --check`, `pylint src --fail-under=8` | T01 |
| `make format` | automatyczne poprawki: `ruff --fix` + `black` | T01 |
| `make test` | `pytest` z raportem pokrycia | T01 |
| `make data` | pobiera surowe dane z Kaggle do `data/raw/` | T02 |
| `make batches` | dzieli `features.parquet` na miesięczne partie `data/batches/` + `manifest.json` | T08 |
| `make release BATCH=2024-02` | kopiuje partię do `data/incoming/`, jakby właśnie przyszła | T08 |
| `make train` | trenuje LightGBM + Optuna, loguje run do MLflow | T11 |
| `make retrain BATCH=2024-01` | pipeline retreningu dla jednej partii miesięcznej | T19 |
| `make up` | `docker compose up --build`: MLflow (5000), API (8000), UI (8501) | T05 |
| `make down` | zatrzymuje stack; dane MLflow zostają w wolumenie | T05 |

Komendy oznaczone późniejszym taskiem już istnieją, ale do czasu jego
zmergowania kończą się komunikatem „not implemented yet”.

## Pobieranie danych (T02)

`make data` pobiera miesięczne pliki **sprzedażowe** `apartments_pl_YYYY_MM.csv`
(08.2023–06.2024, 11 plików) z zbioru
[Apartment Prices in Poland](https://www.kaggle.com/datasets/krzysztofjamroz/apartment-prices-in-poland)
(Krzysztof Jamroz, licencja **Apache 2.0**) do katalogu `data/raw/`. Komenda
jest idempotentna – istniejące pliki są pomijane, więc ponowne uruchomienie
niczego nie pobiera.

```bash
make data    # = uv run python -m flatvalue.data.download
```

### Konfiguracja tokenu Kaggle

1. Wygeneruj token: kaggle.com → Settings → API → „Create New Token”.
2. `cp .env.example .env` i uzupełnij `KAGGLE_USERNAME` oraz `KAGGLE_KEY`.

Skrypt automatycznie ładuje `.env`; zmienne z powłoki/CI mają priorytet.
Obsługiwane źródła poświadczeń (kolejność zgodna z Kaggle CLI): para
`KAGGLE_USERNAME` + `KAGGLE_KEY` (ew. `kaggle.json`) oraz, dla kaggle ≥ 2.x,
`KAGGLE_API_TOKEN`. Zbiór danych można nadpisać zmienną `KAGGLE_DATASET`.
Sekrety trafiają wyłącznie do `.env` (git-ignorowany), nigdy do kodu.

### Przechowywanie surowych danych (decyzja)

Licencja zbioru (**Apache 2.0**) zezwala na redystrybucję, więc surowe pliki
`data/raw/*.csv` są przechowywane w repozytorium przez **Git LFS**
(reguła w `.gitattributes`):

- świeży klon działa **bez tokenu Kaggle** (przenośność – T23: prowadzący
  uruchamia projekt na czystej maszynie),
- hook `check-added-large-files` (limit 1 MB) pozostaje zielony, bo do git
  trafiają wskaźniki LFS, nie pliki.

`make data` pozostaje ścieżką **bootstrap/regeneracji** – dla maszyn bez
git-lfs albo gdy autor zbioru opublikuje nową wersję plików na Kaggle.
Po pierwszym pobraniu pliki należy dopisać do repo (`git add data/raw/`).
Wszystkie dane zgenerowane (`interim`, `processed`, `batches`, …) pozostają
poza repo (`.gitignore`).

## Przetwarzanie danych

Czyszczenie surowych plików miesięcznych (T06) realizuje reguły R1–R9 z EDA
(`notebooks/01_eda.ipynb`, sekcja 9): deduplikację tego samego ogłoszenia
między miesiącami (po kolumnie `id`, zostaje najwcześniejszy miesiąc), twarde filtry zakresów (`configs/data.yaml` - lustra
kontraktu danych, testy pilnują synchronizacji), filtr plausiblejności ceny
za m2 (tylko do czyszczenia, nigdy do modelu) oraz białą listę miast.
Każda reguła loguje liczbę odrzuconych rekordów:

```bash
python -m flatvalue.data.clean   # data/raw/*.csv -> data/interim/clean.parquet
```

Inżynieria cech (T07) przepuszcza dane przez jedno źródło prawdy
`build_features` (`src/flatvalue/data/features.py`): kolumny, typy i
kolejność dokładnie jak w kontrakcie, a braki niekrytyczne (R8) dopełnia
medianami per miasto. Mediany liczymy raz, na miesiącach treningowych
z `configs/train.yaml`, i zapisujemy do `data/processed/imputation.json`.
API (T12) wczyta ten plik i wywoła tę samą funkcję dla jednego mieszkania:

```bash
python -m flatvalue.data.features   # data/interim/clean.parquet -> data/processed/features.parquet
```

Partie miesięczne (T08) symulują napływ nowych danych. `make batches` zapisuje
każdy miesiąc osobno (`data/batches/YYYY-MM.parquet`) i `manifest.json`
z liczbą rekordów i hashem SHA-256 każdej partii. **Wersja danych** to skrót
z hashy partii w oknie treningowym (`window` w `configs/train.yaml`): te same
pliki dają zawsze tę samą wersję, a każdy run treningowy loguje ją do MLflow.
`make release BATCH=2024-02` kopiuje partię do `data/incoming/`, jakby
właśnie przyszła, i od niej startuje pipeline retreningu (T19):

```bash
make batches                  # 11 partii, 92 967 rekordów, wersja danych w logu
make release BATCH=2024-02    # data/batches/2024-02.parquet -> data/incoming/
```

## Uruchomienie w Dockerze

```bash
make up                 # = docker compose up --build
```

| Serwis | Adres | Healthcheck | Obraz |
| --- | --- | --- | --- |
| MLflow (tracking + Model Registry) | <http://localhost:5000> | `/health` | `docker/mlflow.Dockerfile` |
| API (FastAPI) | <http://localhost:8000/docs> | `/health` | `docker/api.Dockerfile` |
| UI (Streamlit) | <http://localhost:8501> | `/_stcore/health` | `docker/ui.Dockerfile` |

- Kolejność startu: `api` czeka, aż `mlflow` będzie zdrowy, a `ui` – aż `api`.
- MLflow trzyma backend (SQLite) i artefakty w wolumenie `mlflow-data`, więc
  dane przetrwają `make down` / `docker compose down`. Usuwa je dopiero
  `docker compose down -v`.
- Porty i adresy serwisów są w `.env` (`MLFLOW_PORT`, `API_PORT`, `UI_PORT`,
  `DOCKER_MLFLOW_TRACKING_URI`, `DOCKER_API_URL`). Każda zmienna ma wartość
  domyślną, więc świeży klon startuje bez pliku `.env`. Do kontenerów nie
  trafia cały `.env` – tylko zmienne wymienione w `docker-compose.yml`, więc
  token Kaggle zostaje na hoście.
- **macOS:** port 5000 zajmuje AirPlay Receiver. Ustaw `MLFLOW_PORT=5050`
  i `MLFLOW_TRACKING_URI=http://localhost:5050` w `.env` (albo wyłącz
  AirPlay Receiver w ustawieniach systemu).
- Obrazy bazują na `python:3.11-slim` i instalują wersje z `uv.lock`, ale
  tylko to, czego potrzebuje dany serwis: MLflow – sam `mlflow`; API – web
  stack, MLflow, LightGBM i SHAP (bez optuny, evidently, pandery); UI –
  Streamlit, requests, plotly i pydantic. Rozmiary (`docker image ls`):
  api ≈ 1,4 GB, mlflow ≈ 1,1 GB, ui ≈ 0,9 GB.

## API (T12)

Serwis FastAPI (`make up`, albo lokalnie
`uv run uvicorn flatvalue.app.api.main:app --port 8000`):

- `POST /predict` - przyjmuje `ApartmentFeatures`, zwraca `PredictionResponse`;
  dane spoza kontraktu to 422,
- `GET /model-info` - nazwa i wersja modelu, alias, wersja danych, metryki,
- `GET /health` - healthcheck; Swagger z przykładowym requestem pod `/docs`.

Model ładuje klasa wybrana zmienną `FLATVALUE_MODEL_LOADER` (domyślnie `stub` –
stała cena, działa bez wytrenowanego modelu; `mlflow` – wczytuje alias
`champion` z Model Registry, podłączenie po T14). Warstwa API nie zawiera
logiki ML: request przechodzi przez tę samą funkcję `build_features` (T07),
która buduje cechy treningowe, a mediany imputacji czytane są z
`data/processed/imputation.json` (ścieżkę nadpisuje `FLATVALUE_IMPUTATION_STATS`).

Rozkład ceny (T15) jedzie w odpowiedzi `/predict`: `base_price_pln` plus
`contributions` – wkład każdej cechy w PLN, posortowany po wartości
bezwzględnej. Suma wkładów + wartość bazowa = predykcja (dokładność do 1 PLN,
pilnuje tego test), a `TreeExplainer` liczy wkłady poniżej 500 ms dla jednego
mieszkania (`flatvalue/model/explain.py`, użyteczne też poza API).

Każda odpowiedź `/predict` ma `request_id` i trafia do logu predykcji (T17):
JSONL z timestampem, wejściem, ceną oraz wersją modelu i danych, więc każdą
odpowiedź można później odtworzyć. Plik: `data/predictions.jsonl`, ścieżkę
(albo wyłączenie logu) ustawia `FLATVALUE_PREDICTION_LOG`; w Dockerze log leży
na wolumenie `prediction-logs`. Uszkodzony log nie wysypuje predykcji.

## Struktura repozytorium

```text
src/flatvalue/
  data/         download, clean, features, split, validate
  model/        train_baseline, train, evaluate, registry, explain
  monitoring/   drift
  pipeline/     retrain
  app/api/      main, schemas, model_loader      (FastAPI)
  app/ui/       streamlit_app                    (Streamlit)
configs/        automl.yaml, train.yaml, champion.yaml
tests/          testy pytest
notebooks/      01_eda.ipynb (EDA + reguły czyszczenia dla T06)
docker/         Dockerfile'e serwisów (mlflow, api, ui); stack w docker-compose.yml
scripts/github/ jednorazowy bootstrap milestone'ów i issues
data/           raw/ = CSV przez Git LFS; reszta lokalna (.gitignore)
docs/           data_contract.md (kontrakt danych i API) + examples/*.json
```

Warstwy zależą od siebie tylko w jedną stronę: `data` → `model` → `app`.
`monitoring` i `pipeline` korzystają z `data` i `model`. Warstwa `app` nie
zawiera logiki ML, a UI rozmawia z API wyłącznie po HTTP.

## Decyzje techniczne

**Python 3.11.** PyCaret 3.3.2 (ostatnie stabilne wydanie) wspiera Pythona
3.9–3.11. Wersja jest przypięta w `.python-version` i w `requires-python`.

**uv + lockfile.** Zależności bezpośrednie są przypięte co do wersji
w `pyproject.toml`, a całe drzewo w `uv.lock`. `make install` odtwarza
identyczne środowisko na każdej maszynie.

**PyCaret trzyma w ryzach resztę stacku.** PyCaret 3.3.2 wymaga
`numpy<1.27`, `pandas<2.2`, `scipy<=1.11.4`, `matplotlib<3.8` i (przez
`sktime`) `scikit-learn` 1.4.x. Zamiast osobnego środowiska dla baseline'u
cały projekt używa tych wersji – jedno środowisko i jeden lockfile są
prostsze niż dwa. Z tymi pinami MLflow, Evidently, Pandera, SHAP i Streamlit
instalują się i działają obok siebie (sprawdzone uruchomieniem każdej
z bibliotek, nie tylko resolverem). Bez pinu `pycaret==3.3.2` resolver po cichu
wybiera PyCaret 2.2.2 albo wersję alfa 4.0 – dlatego pin zostaje.

Dwie pułapki, których metadane pakietów nie zgłaszają:

- `pyarrow` 26+ wymaga NumPy 2 dopiero przy imporcie, więc przypinamy
  `pyarrow==25.0.1` (ostatnia wersja działająca z NumPy 1.26);
- `scikit-plot` (zależność PyCaret) importuje `six`, ale go nie deklaruje,
  więc `six` jest dopisany do extras `automl`.

**OpenMP dla LightGBM.** Na macOS trzeba doinstalować `libomp` (patrz
Wymagania). W obrazach `python:3.11-slim` odpowiednikiem jest pakiet
systemowy `libgomp1`.

**Extras.** Rdzeń (`dependencies`) wystarcza do danych, treningu i API.
`ui` dokłada Streamlit, `automl` dokłada PyCaret. Obrazy Dockera instalują
tylko to, czego potrzebuje dany serwis.

**Język.** Kod, komentarze, docstringi i commity po angielsku; README
i dokumentacja w `docs/` po polsku.

## Współpraca

Branche, commity, review i Definition of Done: [CONTRIBUTING.md](CONTRIBUTING.md).
