# Zasady pracy

Jeden task = jedno issue = jeden branch = jeden PR.

## Przepływ

1. Weź issue swojego taska (`T01`–`T28`) i załóż branch od aktualnego `main`.
2. Pracuj lokalnie; `make lint` i `make test` muszą przechodzić przed pushem
   (pre-commit odpala lint przy każdym commicie).
3. Otwórz PR do `main`, wklej acceptance criteria z issue i odhacz je w opisie.
4. Merge po 1 approve i zielonym CI, najpóźniej w dniu terminu taska.

`main` jest chroniony: nie pushujemy do niego bezpośrednio.

## Konwencje

| Co | Konwencja | Przykład |
| --- | --- | --- |
| Branch | `feat/T<nr>-<opis>`, `fix/T<nr>-<opis>`, `promote/<partia>` | `feat/T12-fastapi`, `fix/T06-dedup`, `promote/2024-01` |
| Commit | [Conventional Commits](https://www.conventionalcommits.org/) z ID taska | `feat(api): add /predict endpoint (T12)` |
| Tag | `v0.1`–`v0.4` na koniec milestone'ów M1–M4, `v1.0.0` na release | `v0.1` |

- Kod, nazwy, komentarze, docstringi i commity: po angielsku.
- README i dokumenty w `docs/`: po polsku.
- Docstringi w stylu Google; każda publiczna funkcja, klasa i moduł ma docstring.
- Konfiguracja w `configs/*.yaml` i `.env`, nigdy w kodzie. Żadnych ścieżek absolutnych.
- Sekrety (token Kaggle) tylko w `.env`; w repo jest wyłącznie `.env.example`.

## Review

- PR Franka i Kacpra zatwierdza Julian.
- PR Juliana zatwierdza Franek.

## Definition of Done

- Wszystkie acceptance criteria z issue odhaczone w opisie PR.
- CI zielony: ruff, black, pylint ≥ 8, pytest.
- Nowy kod ma testy i docstringi; README zaktualizowane, jeśli zmienia się sposób uruchomienia.
- 1 approve.
- Zmergowane do `main` najpóźniej w dniu terminu.

## Zależności

Wersje są przypięte w `pyproject.toml`, a pełne drzewo w `uv.lock`.

```bash
uv add <pakiet>==<wersja>           # zależność runtime
uv add --group dev <pakiet>==<wersja>  # narzędzie deweloperskie
```

Commituj `pyproject.toml` razem z `uv.lock`. Nie podbijaj `numpy`, `pandas`,
`scikit-learn`, `scipy` ani `matplotlib` w oderwaniu od PyCaret – patrz
„Decyzje techniczne” w README.
