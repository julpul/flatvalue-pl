# Start w projekcie

Dla osoby, która widzi ten kod pierwszy raz. Czytanie zajmuje około 10 minut,
a po drodze uruchomisz wszystko, co już działa.

## 1. Co budujemy

Użytkownik wpisuje parametry mieszkania (miasto, metraż, piętro…), a aplikacja
podaje szacowaną cenę i pokazuje, co ją podniosło, a co obniżyło.

Co miesiąc przychodzą nowe ogłoszenia. Trenujemy wtedy nowy model i porównujemy
go z obecnym. Jeśli jest lepszy, wchodzi do użycia przez pull request.

## 2. Droga danych

```text
Kaggle (11 plików CSV, po jednym na miesiąc)
   │  download.py    pobiera pliki
   ▼
data/raw/*.csv                        195 568 wierszy, oferty się powtarzają
   │  clean.py       usuwa powtórki i błędne wiersze
   ▼
data/interim/clean.parquet            92 967 ofert, każda raz
   │  features.py    uzupełnia braki, liczy wiek budynku
   ▼
data/processed/features.parquet       te same oferty, 19 kolumn z kontraktu
   │  split.py       dzieli na miesiące                        (T08)
   ▼
trening → MLflow → API → interfejs                             (T10–T16)
```

Każdy krok czyta plik poprzedniego i zapisuje własny, więc można je uruchamiać
i sprawdzać osobno.

## 3. Uruchom to u siebie

```bash
make install     # środowisko i hooki gita
make test        # wszystkie testy mają przejść
```

Pobierz dane. `make data` wymaga tokenu Kaggle, ale ten sam zbiór można pobrać
bez konta:

```bash
curl -L -o /tmp/mieszkania.zip https://www.kaggle.com/api/v1/datasets/download/krzysztofjamroz/apartment-prices-in-poland
unzip /tmp/mieszkania.zip 'apartments_pl_*.csv' -d data/raw
```

> Nie commituj tych plików bez zainstalowanego `git-lfs`. Trafiłyby do repo
> jako zwykłe duże pliki.

Uruchom oba gotowe kroki i obejrzyj wynik:

```bash
uv run python -m flatvalue.data.clean
uv run python -m flatvalue.data.features
uv run python -c "import pandas as pd; print(pd.read_parquet('data/processed/features.parquet').head(3).T)"
```

Pierwsza komenda powinna skończyć się na **92967 rows kept**.

Aplikacja w Dockerze (na razie tylko strony powitalne):

```bash
cp .env.example .env    # na Macu ustaw MLFLOW_PORT=5001, port 5000 zajmuje AirPlay
make up
```

Interfejs: <http://localhost:8501>, API: <http://localhost:8000/docs>,
MLflow: <http://localhost:5001>. Zatrzymanie: `docker compose down`.

## 4. Co gdzie jest

Są dwa katalogi `data`: `src/flatvalue/data/` to **kod**, a `data/` to **pliki
z danymi**.

| Miejsce | Co tam jest | Stan |
| --- | --- | --- |
| `src/flatvalue/data/contract.py` | lista kolumn, typów i dozwolonych zakresów | gotowe |
| `src/flatvalue/data/download.py` | pobieranie z Kaggle | gotowe |
| `src/flatvalue/data/clean.py` | czyszczenie | gotowe |
| `src/flatvalue/data/features.py` | przygotowanie kolumn dla modelu | gotowe |
| `src/flatvalue/data/split.py` | podział na miesiące | T08 |
| `src/flatvalue/data/validate.py` | kontrola nowej partii danych | T09 |
| `src/flatvalue/model/` | trening, porównanie modeli, wyjaśnienia | T10, T11, T14, T15 |
| `src/flatvalue/app/api/schemas.py` | co API przyjmuje i zwraca | gotowe |
| `src/flatvalue/app/api/main.py` | API; jest `/health`, nie ma `/predict` | T12 |
| `src/flatvalue/app/ui/` | strona dla użytkownika | T13, T16 |
| `src/flatvalue/monitoring/`, `pipeline/` | wykrywanie zmian w danych, retrening | T18, T19 |
| `configs/*.yaml` | progi i ustawienia, żeby nie wpisywać ich w kodzie | |
| `tests/` | testy, plik `test_X.py` sprawdza `X.py` | |

Plik z numerem taska to na razie sam opis, co ma w nim powstać.

## 5. Trzy pliki, które warto zrozumieć

Każdy moduł czytaj **od dołu**: `main()` pokazuje kolejność kroków, a funkcje
wyżej to szczegóły.

### `contract.py`: zasady

Jedna lista `COLUMNS`. Każda kolumna ma nazwę, typ, zakres i rolę: `key`
(miesiąc), `feature` (wejście modelu) albo `target` (cena, którą zgadujemy).
Czyszczenie, API i interfejs korzystają z tych samych zakresów.

### `clean.py`: czyszczenie

Zacznij od funkcji `clean()`. To kilka filtrów, jeden po drugim:

1. `dedupe_across_months`: ta sama oferta (`id`) zostaje tylko raz,
2. `drop_missing_critical`: odpadają wiersze bez miasta, ceny, metrażu lub pokoi,
3. `drop_out_of_range`: odpadają wartości spoza zakresu, np. metraż 5 m²,
4. `apply_city_whitelist`: zostaje 15 znanych miast,
5. `drop_price_per_sqm_outliers`: odpada nierealna cena za metr.

W obecnych danych wiersze usuwa tylko pierwszy filtr. Pozostałe chronią przed
błędami w przyszłych plikach.

### `features.py`: kolumny dla modelu

Ma dwa kroki:

1. `fit_imputation` liczy mediany dla każdego miasta, tylko z miesięcy
   treningowych, i zapisuje je do `data/processed/imputation.json`.
2. `build_features` uzupełnia nimi braki i układa kolumny zgodnie z kontraktem.

Mediany są zapisane, bo API dostaje **jedno** mieszkanie. Gdy użytkownik nie
poda liczby pięter, nie ma z czego policzyć mediany.

## 6. Pojęcia

| Pojęcie | Znaczenie u nas |
| --- | --- |
| cecha (*feature*) | kolumna, na podstawie której model zgaduje cenę |
| target | to, co model zgaduje, czyli `price` |
| wyciek danych (*leakage*) | model podczas nauki widzi coś, co zdradza odpowiedź, np. cenę za m² albo ofertę z miesiąca testowego; wyniki wyglądają wtedy świetnie, ale są fałszywe |
| podział czasowy | uczymy na 08–12.2023, sprawdzamy na 01.2024, bo w życiu też wyceniamy przyszłe oferty |
| MAE | średnia pomyłka modelu w złotych |
| baseline | prosty pierwszy wynik, który właściwy model ma pobić |
| champion / challenger | model w użyciu / nowy kandydat |
| drift | nowe dane wyraźnie różnią się od treningowych |
| SHAP | o ile złotych każda cecha podniosła lub obniżyła cenę |
| MLflow | dziennik treningów i magazyn modeli |

## 7. Jak zrobić task

```bash
git switch main && git pull
git switch -c feat/T08-batches
# kod + testy
make format && make lint && make test
git add <pliki> && git commit -m "feat(data): split data into monthly batches (T08)"
git push -u origin feat/T08-batches
gh pr create
```

Zasady zespołu są w [CONTRIBUTING.md](../CONTRIBUTING.md), a lista zadań
w [issues](https://github.com/julpul/flatvalue-pl/issues).

### Jak sprawdzać cudzy PR

Zielone CI znaczy tylko, że przeszły testy napisane przez autora. Zapytaj też:

1. Czy kod był uruchomiony na prawdziwych danych? Jakie wyszły liczby?
2. Czy spełnia każdy punkt z issue? Niezaznaczony punkt to pytanie do autora.
3. Czy coś z przyszłości albo cena nie trafia do cech modelu?
4. Czy zadziała też dla jednego zapytania z API?
5. Czy umiem w dwóch zdaniach powiedzieć, co robi? Jeśli nie, poproś
   o wyjaśnienie albo uproszczenie.

## 8. Dobry pierwszy task: T08

Mały, potrzebny do treningu i pozwala przejść przez cały przepływ danych.
Pracujesz w `src/flatvalue/data/split.py`:

1. Wczytaj `data/processed/features.parquet`.
2. Zapisz osobny plik dla każdego miesiąca: `data/batches/2023-08.parquet` itd.
   (podpowiedź: `frame.groupby("month")`). Ma ich być 11.
3. Zapisz `data/batches/manifest.json`: dla każdego miesiąca liczba wierszy
   i skrót SHA-256 pliku (podpowiedź: `hashlib.sha256`).
4. Policz wersję danych: jeden skrót ze skrótów miesięcy treningowych. Okno
   czyta gotowa funkcja `load_training_window` z `features.py`.
5. Dodaj `simulate_new_batch`, które kopiuje wybrany miesiąc do `data/incoming/`
   i udaje, że właśnie przyszły nowe dane.
6. Napisz testy na małej tabeli, wzorując się na `tests/test_features.py`.

Kontrola: suma wierszy w manifeście to 92 967, a drugie uruchomienie daje tę
samą wersję danych.

## Sprawdź się

Jeśli umiesz odpowiedzieć, możesz śmiało prowadzić PR-y:

1. Dlaczego powtórki usuwamy po `id`, a nie po całym wierszu?
2. Dlaczego cena za m² nie może być cechą modelu?
3. Dlaczego mediany liczymy tylko z miesięcy treningowych?
4. Gdzie zmienisz maksymalny metraż i co jeszcze trzeba wtedy poprawić?

<details>
<summary>Odpowiedzi</summary>

1. Sprzedający zmieniają cenę, więc to samo mieszkanie wyglądałoby jak nowe
   i mogłoby trafić i do treningu, i do testu.
2. Jest policzona z ceny, czyli z odpowiedzi. Przy wycenie nowego mieszkania
   jej nie znamy.
3. Inaczej informacje z późniejszych miesięcy przeciekłyby do treningu,
   a wynik testu byłby zawyżony.
4. W `contract.py` (`AREA_BOUNDS`), a razem z nim w `configs/data.yaml`
   i `docs/data_contract.md`. O rozjechanym configu przypomni test.

</details>
