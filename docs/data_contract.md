# Kontrakt danych i API (T03)

Jedno miejsce, które opisuje, jak wyglądają dane po przetworzeniu oraz co
przyjmuje i zwraca API. Na tym kontrakcie pracują równolegle:

| Task | Co bierze z kontraktu |
| --- | --- |
| T06 – czyszczenie | zakresy z tabeli kolumn (wiersze spoza zakresu odpadają) |
| T07 – cechy | dokładna lista i kolejność kolumn `feature` |
| T09 – walidacja (Pandera) | typy, zakresy, dozwolone miasta |
| T12 – FastAPI | `ApartmentFeatures`, `PredictionResponse`, `ModelInfo`, `HealthResponse` |
| T13/T16 – Streamlit | pola formularza, zakresy, etykiety, przykładowe odpowiedzi |

**Źródło prawdy w kodzie:**

- `src/flatvalue/data/contract.py` – kolumny, typy, zakresy, lista miast,
  etykiety po polsku (warstwa `data`, więc może z niej korzystać każdy),
- `src/flatvalue/app/api/schemas.py` – schematy Pydantic API; zakresy pól
  są importowane z `contract.py`, nie przepisane ręcznie.

Zmiana kontraktu = PR, który zmienia jednocześnie `contract.py`, ten dokument
i (jeśli trzeba) przykłady w `docs/examples/`. Testy
(`tests/test_contract.py`, `tests/test_schemas.py`) pilnują, żeby dokument,
przykłady i kod się nie rozjechały.

## Target i wyciek targetu (decyzja)

**Target = `price`, całkowita cena oferty w PLN.**

- Cena za m² (`price / square_meters`) jest liczona z targetu, więc **nie może
  być cechą** – model „znałby” odpowiedź. Używamy jej wyłącznie w T06 do
  wykrywania outlierów (reguły R4/R5 z notebooka EDA). W kodzie pilnuje tego
  `FORBIDDEN_FEATURES`.
- Rozważaliśmy target = cena/m² i wynik × metraż. Odrzucone, bo wkłady SHAP
  (T15) mają być w PLN: przy targecie w PLN wartości SHAP są od razu w PLN
  i sumują się do ceny, bez przeliczania przez metraż.
- Rozkład ceny jest prawoskośny; ewentualny trening na `log(price)` to decyzja
  wewnętrzna T11 – kontrakt (wejście/wyjście w PLN) się nie zmienia.

## Kolumny przetworzonych danych

Plik `data/processed/features.parquet` (T07) ma dokładnie te kolumny,
w tej kolejności. Żadna kolumna nie ma braków (`NaN`) – T07 uzupełnia je
w udokumentowany sposób. Rola: `key` – identyfikuje partię, nie jest cechą;
`feature` – wejście modelu; `target` – wartość przewidywana.

| # | Kolumna | Typ (pandas) | Rola | Zakres / wartości | Jednostka | Źródło w surowych danych |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `month` | `string` | key | `YYYY-MM`, 2023-08 … 2024-06 | – | nazwa pliku `apartments_pl_YYYY_MM.csv` |
| 2 | `city` | `category` | feature | 15 miast, patrz niżej | – | `city` |
| 3 | `square_meters` | `float64` | feature | 15 – 500 | m² | `squareMeters` |
| 4 | `rooms` | `int64` | feature | 1 – 10 | – | `rooms` |
| 5 | `floor` | `int64` | feature | 0 – 100 (0 = parter) | – | `floor` |
| 6 | `floor_count` | `int64` | feature | 1 – 100 | – | `floorCount` |
| 7 | `building_age` | `int64` | feature | 0 – (bieżący rok − 1850) | lata | rok oferty − `buildYear`, ujemne → 0 (sprzedaż z rynku pierwotnego) |
| 8 | `centre_distance` | `float64` | feature | 0 – 50 | km | `centreDistance` |
| 9 | `school_distance` | `float64` | feature | 0 – 10 | km | `schoolDistance` |
| 10 | `clinic_distance` | `float64` | feature | 0 – 10 | km | `clinicDistance` |
| 11 | `post_office_distance` | `float64` | feature | 0 – 10 | km | `postOfficeDistance` |
| 12 | `kindergarten_distance` | `float64` | feature | 0 – 10 | km | `kindergartenDistance` |
| 13 | `restaurant_distance` | `float64` | feature | 0 – 10 | km | `restaurantDistance` |
| 14 | `college_distance` | `float64` | feature | 0 – 10 | km | `collegeDistance` |
| 15 | `pharmacy_distance` | `float64` | feature | 0 – 10 | km | `pharmacyDistance` |
| 16 | `has_parking_space` | `bool` | feature | `True` / `False` | – | `hasParkingSpace` (`yes` → True, `no`/brak → False) |
| 17 | `has_balcony` | `bool` | feature | `True` / `False` | – | `hasBalcony` (jw.) |
| 18 | `has_elevator` | `bool` | feature | `True` / `False` | – | `hasElevator` (jw.) |
| 19 | `price` | `float64` | target | > 0 i ≤ 30 000 000 | PLN | `price` |

Zakresy metrażu, pokoi, pięter, roku budowy i ceny to progi R2, R3 i R6
z notebooka EDA (`notebooks/01_eda.ipynb`, sekcja 9). Zakresy odległości są
progami sanity (wartość spoza nich to błąd danych); T09 może je zawęzić na
podstawie rzeczywistych rozkładów, ale nie poszerzyć bez zmiany kontraktu.

**Miasta** (`city`, wartości jak w surowych danych, bez polskich znaków):
`bialystok`, `bydgoszcz`, `czestochowa`, `gdansk`, `gdynia`, `katowice`,
`krakow`, `lodz`, `lublin`, `poznan`, `radom`, `rzeszow`, `szczecin`,
`warszawa`, `wroclaw`. Nazwy do wyświetlenia w UI: `CITY_LABELS`
w `contract.py`.

### Surowe kolumny poza kontraktem

| Kolumna surowa | Dlaczego jej nie ma |
| --- | --- |
| `id` | identyfikator oferty – potrzebny tylko w T06 do deduplikacji |
| `price` / `squareMeters` (cena za m²) | wyciek targetu, patrz wyżej |
| `latitude`, `longitude` | użytkownik ich nie zna; lokalizację niosą `city` i odległości |
| `poiCount` | użytkownik go nie zna, a informację niosą odległości do POI |
| `type`, `ownership`, `buildingMaterial`, `condition` | spoza zakresu formularza z propozycji; `condition` i `buildingMaterial` mają dużo braków |
| `hasSecurity`, `hasStorageRoom` | spoza zakresu formularza z propozycji (winda/balkon/parking) |

Dodanie którejś z nich jako cechy to zmiana kontraktu (PR jak wyżej).

## API

Schematy Pydantic w `src/flatvalue/app/api/schemas.py`. Nieznane pola
w requeście są odrzucane (`extra="forbid"`), więc literówka w UI kończy się
błędem 422, a nie cichym pominięciem pola.

### `POST /predict` – wejście: `ApartmentFeatures`

| Pole | Typ | Wymagane | Zakres |
| --- | --- | --- | --- |
| `city` | string (enum miast) | tak | 15 miast |
| `square_meters` | float | tak | 15 – 500 |
| `rooms` | int | tak | 1 – 10 |
| `floor` | int | tak | 0 – 100, nie wyżej niż `floor_count` |
| `floor_count` | int \| null | nie | 1 – 100 |
| `build_year` | int | tak | 1850 – bieżący rok |
| `centre_distance` | float | tak | 0 – 50 km |
| `school_distance`, `clinic_distance`, `post_office_distance`, `kindergarten_distance`, `restaurant_distance`, `college_distance`, `pharmacy_distance` | float \| null | nie | 0 – 10 km |
| `has_parking_space`, `has_balcony`, `has_elevator` | bool | tak | – |

API przyjmuje `build_year`, a nie `building_age` – użytkownik zna rok budowy.
Cechy liczy ta sama funkcja co przy treningu (T07): `building_age` = bieżący
rok − `build_year`, a brakujące pola opcjonalne uzupełnia tak samo jak braki
w danych treningowych.

Przykłady: [`examples/predict_request.json`](examples/predict_request.json)
(wszystkie pola) i
[`examples/predict_request_minimal.json`](examples/predict_request_minimal.json)
(tylko wymagane).

### `POST /predict` – wyjście: `PredictionResponse`

| Pole | Typ | Opis |
| --- | --- | --- |
| `price_pln` | float > 0 | wycena w PLN |
| `model_version` | string | wersja modelu w MLflow Model Registry |
| `data_version` | string | hash danych treningowych (T08) |
| `base_price_pln` | float \| null | wartość bazowa SHAP (średnia predykcja); null do T15 |
| `contributions` | lista `{feature, value}` | wkłady SHAP w PLN, posortowane malejąco po wartości bezwzględnej; pusta do T15 |

`feature` musi być nazwą cechy z kontraktu. `base_price_pln` + suma
`value` = `price_pln` (przykład poniżej pokazuje 8 największych wkładów,
pozostałe są pomijalne). Przykład:
[`examples/predict_response.json`](examples/predict_response.json).

### `GET /model-info` – wyjście: `ModelInfo`

`model_name`, `model_version`, `alias` (np. `champion`), `data_version`,
`metrics` (słownik nazwa → wartość, np. `mae`, `mape`). Przykład:
[`examples/model_info_response.json`](examples/model_info_response.json).

### `GET /health` – wyjście: `HealthResponse`

`{"status": "ok", "model_loaded": true}`.

## Mockowanie API (T13)

Dopóki T12 nie jest zmergowany, UI może zwracać zawartość
`docs/examples/predict_response.json` zamiast wołać API. Plik jest
walidowany przez testy, więc mock zawsze pasuje do prawdziwego schematu.
