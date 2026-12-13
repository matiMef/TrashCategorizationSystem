# Plan eksperymentów treningowych (warianty danych i walidacji)

## 1. Cel i założenia
Celem eksperymentów jest zbadanie wpływu kolejności podawania danych, ich przeplatania oraz doboru zbioru walidacyjnego na skuteczność lekkiego detektora przeznaczonego na urządzenie brzegowe.

* **Model bazowy:** `LittleYOLO` (`yolo11n`, wejście `640x640 px`)
* **Zbiory danych:**
  * `TACO` — detekcja wieloobiektowa na złożonym tle (rzeczywiste prostokąty ograniczające).
  * `Waste Classification` — obrazy pojedynczych odpadów (etykieta pełnokadrowa `0.5 0.5 1.0 1.0`).
* **Ujednolicony słownik klas (6 frakcji):** `Bio`, `Glass`, `Metal`, `Other`, `Paper_Cardboard`, `Plastic`.
* **Zbiór testowy (wspólny dla wszystkich wariantów):** niezależny podzbiór `TACO test` (dodatkowo opcjonalna weryfikacja na `Waste test`).

---

## 2. Zestawienie wariantów

| Wariant | Strategia treningu | Budżet epok | Zbiór walidacyjny (`val`) | Badane zjawisko |
| :--- | :--- | :--- | :--- | :--- |
| **W1** | Tylko `TACO` | `40` | `TACO val` | Punkt odniesienia (*baseline*) trenowany wyłącznie na rzeczywistych ramkach. |
| **W2** | `Waste` $\rightarrow$ `TACO` | `15 + 25` | `Waste val` $\rightarrow$ `TACO val` | Wpływ wstępnego uczenia cech materiałowych przed dostrojeniem lokalizacji ramek. |
| **W3** | `TACO` $\rightarrow$ `Waste` | `25 + 15` | `TACO val` $\rightarrow$ `Waste val` | Kontrola negatywna: wpływ kończenia treningu na etykietach pełnokadrowych na regresję ramek (*catastrophic forgetting*). |
| **W4** | Przeplatany: `(2× TACO + 1× Waste) × 10` | `30` (`10` cykli) | Naprzemiennie `TACO val` / `Waste val` | Równomierne odświeżanie cech materiałowych bez utraty precyzji lokalizacji. |
| **W5** | Łączony (`TACO + Waste` w każdej epoce) | `40` | Mieszany (`TACO val + Waste val`) | Wpływ mieszanego zbioru walidacyjnego na wybór wag `best.pt`. |
| **W6** | `Waste` $\rightarrow$ `TACO` (rozszerzony) | `20 + 40` | `Waste val` $\rightarrow$ `TACO val` | Wpływ wydłużonego pre-treningu cech materiałowych (`20` epok) oraz pełnego budżetu dostrajania lokalizacji (`40` epok) względem W2. |

---

## 3. Procedura uruchomienia

*(Uwaga: komendy uruchamiamy z poziomu katalogu `module-ml`. Ultralytics zapisuje wyniki w `runs/detect/runs/little/train-...` — przed każdym krokiem `eval` oraz kolejnym etapem dotrenowywania należy podstawić dokładny numer katalogu z zakończonego przebiegu.)*

### Wariant W1 — Tylko `TACO`
```bash
py main.py --step train --model little --dataset taco --epochs 40
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-3/weights/best.pt
```

### Wariant W2 — `Waste` $\rightarrow$ `TACO`
```bash
py main.py --step train --model little --dataset waste --epochs 15
py main.py --step train --model little --dataset taco --weights runs/detect/runs/little/train-4/weights/best.pt --epochs 25
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-5/weights/best.pt
```

### Wariant W3 — `TACO` $\rightarrow$ `Waste`
```bash
py main.py --step train --model little --dataset taco --epochs 25
py main.py --step train --model little --dataset waste --weights runs/detect/runs/little/train-6/weights/best.pt --epochs 15
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-7/weights/best.pt
```

### Wariant W4 — Trening przeplatany `(2× TACO + 1× Waste) × 10`
Trening realizowany jest przez dedykowany moduł `train/interleaved.py`, który wyłącza rozgrzewkę (`warmup_epochs=0`) od 2. cyklu, utrzymuje kosinusowy spadek `lr0`, opóźnia wyłączenie augmentacji *Mosaic* do ostatnich cykli oraz zapisuje najlepszy checkpoint wyłącznie na podstawie walidacji na `TACO val` (`best_interleaved.pt`).

Uruchomienie (bezpośrednio jako moduł lub przez `main.py` po dodaniu kroku `--step interleaved`):
```bash
py -m train.interleaved
# lub po podpięciu w main.py:
py main.py --step interleaved --cycles 9 --batch 16
```

Ewaluacja końcowych wag na wspólnym zbiorze testowym (zarówno najlepszego modelu po fazie `TACO`, jak i wag po ostatnim bloku `Waste`):
```bash
py main.py --step eval --model little --dataset taco --weights runs/interleaved/best_interleaved.pt
```

### Wariant W5 — Trening łączony + mieszana walidacja
Konfiguracja `data/data_mixed.yaml`:
```yaml
train:
  - data/yolo_taco/images/train
  - data/yolo_waste/images/train
val:
  - data/yolo_taco/images/val
  - data/yolo_waste/images/val
test: data/yolo_taco/images/test
nc: 6
names:
  0: Bio
  1: Glass
  2: Metal
  3: Other
  4: Paper_Cardboard
  5: Plastic
```

Uruchomienie:
```bash
py main.py --step train --model little --dataset mixed --epochs 40
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-8/weights/best.pt
```

### Wariant W6 — `Waste` $\rightarrow$ `TACO` (rozszerzony: `20 + 40` epok)
Rozszerzenie najskuteczniejszej strategii W2 poprzez wydłużenie wstępnego uczenia cech materiałowych na `Waste` do `20` epok oraz zapewnienie pełnego budżetu `40` epok na dostrojenie lokalizacji prostokątów na `TACO` (analogicznie do W1).

```bash
py main.py --step train --model little --dataset waste --epochs 20
py main.py --step train --model little --dataset taco --weights runs/detect/runs/little/train-9/weights/best.pt --epochs 40
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-10/weights/best.pt
```
*(Przed uruchomieniem kroku 2 i 3 podstaw dokładne numery katalogów `train-...` wypisane w konsoli po zakończeniu każdego etapu.)*

---

## 4. Zbierane metryki i kryteria oceny

Po każdym przebiegu rejestrujemy wyniki z `TACO test`:
1. **Jakość detekcji i klasyfikacji:** `mAP50`, `mAP50-95`, `Precision`, `Recall` (ogólne oraz per klasa).
2. **Analiza błędów:** macierze pomyłek (`confusion_matrix_normalized.png`) — w szczególności mylenie frakcji `Plastic`, `Glass` i `Metal` oraz tendencja do zawyżania rozmiaru ramek w wariantach W3 i W5.
3. **Wydajność:** średni czas inferencji (`inference_ms`) oraz rozmiar pliku wag (`.pt`).

Najlepszy wariant z zestawienia W1–W6 zostanie przyjęty jako konfiguracja docelowa do eksportu (`ONNX` $\rightarrow$ `RKNN`) i testów na płytce Radxa ROCK 5C oraz porównania z modelem serwerowym (`BigYOLO`).