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

---

## 3. Procedura uruchomienia

*(Uwaga: Ultralytics numeruje katalogi wynikowe `runs/little/train`, `train2`, `train3` itd. Przed każdym krokiem `eval` należy podstawić właściwą ścieżkę do wag zapisanych w poprzednim kroku.)*

### Wariant W1 — Tylko `TACO`
```bash
py main.py --step train --model little --dataset taco --epochs 40
py main.py --step eval --model little --dataset taco --weights runs/little/train/weights/best.pt
```

### Wariant W2 — `Waste` $\rightarrow$ `TACO`
```bash
py main.py --step train --model little --dataset waste --epochs 15
py main.py --step train --model little --dataset taco --weights runs/little/train2/weights/best.pt --epochs 25
py main.py --step eval --model little --dataset taco --weights runs/little/train3/weights/best.pt
```

### Wariant W3 — `TACO` $\rightarrow$ `Waste`
```bash
py main.py --step train --model little --dataset taco --epochs 25
py main.py --step train --model little --dataset waste --weights runs/little/train4/weights/best.pt --epochs 15
py main.py --step eval --model little --dataset taco --weights runs/little/train5/weights/best.pt
```

### Wariant W4 — Trening przeplatany `(2× TACO + 1× Waste) × 10`
W krótkich cyklach wyłączamy rozgrzewkę (`warmup_epochs=0`) od 2. iteracji oraz przekazujemy `last.pt`, aby zachować ciągłość optymalizacji między blokami.

```python
from pathlib import Path
from models.littleYOLO import LittleYOLO

weights = "yolo11n.pt"
taco_yaml = Path("data/yolo_taco/data.yaml")
waste_yaml = Path("data/yolo_waste/data.yaml")

for cycle in range(1, 11):  # 10 cykli = 30 epok (dla szybszego wariantu: range(1, 6))
    warmup = 3 if cycle == 1 else 0
    lr = 0.01 if cycle == 1 else 0.002

    res_taco = LittleYOLO(weights=weights, imgsz=640).train(
        data_yaml=taco_yaml,
        epochs=2,
        project="runs/interleaved",
        name=f"c{cycle:02d}_taco",
        warmup_epochs=warmup,
        lr0=lr,
    )
    weights = str(Path(res_taco.save_dir) / "weights" / "last.pt")

    res_waste = LittleYOLO(weights=weights, imgsz=640).train(
        data_yaml=waste_yaml,
        epochs=1,
        project="runs/interleaved",
        name=f"c{cycle:02d}_waste",
        warmup_epochs=0,
        lr0=0.002,
    )
    weights = str(Path(res_waste.save_dir) / "weights" / "last.pt")
```

Ewaluacja końcowych wag na wspólnym zbiorze testowym:
```bash
py main.py --step eval --model little --dataset taco --weights runs/interleaved/c10_waste/weights/last.pt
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
py main.py --step eval --model little --dataset taco --weights runs/little/train6/weights/best.pt
```

---

## 4. Zbierane metryki i kryteria oceny

Po każdym przebiegu rejestrujemy wyniki z `TACO test`:
1. **Jakość detekcji i klasyfikacji:** `mAP50`, `mAP50-95`, `Precision`, `Recall` (ogólne oraz per klasa).
2. **Analiza błędów:** macierze pomyłek (`confusion_matrix_normalized.png`) — w szczególności mylenie frakcji `Plastic`, `Glass` i `Metal` oraz tendencja do zawyżania rozmiaru ramek w wariantach W3 i W5.
3. **Wydajność:** średni czas inferencji (`inference_ms`) oraz rozmiar pliku wag (`.pt`).

Najlepszy wariant z zestawienia W1–W5 zostanie przyjęty jako konfiguracja docelowa do eksportu (`ONNX` $\rightarrow$ `RKNN`) i testów na płytce Radxa ROCK 5C oraz porównania z modelem serwerowym (`BigYOLO`).