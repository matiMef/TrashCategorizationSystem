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

---

# Podsumowanie eksperymentów treningowych W1–W6 i kierunki dalszych badań

## 1. Pełne zestawienie wyników eksperymentów W1–W6 (`TACO test` — 223 obrazy, 586 instancji)

Model bazowy: `LittleYOLO` (`yolo11n`, wejście `640×640 px`, `2,60M` parametrów, `6,4 GFLOPs`, rozmiar pliku wag: `5,5 MB`).

| Wariant | Strategia treningu i budżet epok | Katalogi (`train` / `eval`) | Zbiór walidacyjny (`val`) | `mAP50` (`TACO test`) | `mAP50-95` (`TACO test`) | `Precision` | `Recall` | Inferencja (`test`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **W1** (`Baseline`) | Tylko `TACO` (`40` ep.) | `little/train-3` | `TACO val` | **`0,2568`** | **`0,1683`** | **`0,3712`** | **`0,2991`** | `2,99 ms` |
| **W2** (`Waste → TACO`) | `Waste` (`15` ep.) $\rightarrow$ `TACO` (`25` ep.) | `train-4` $\rightarrow$ `train-5` | `Waste val` $\rightarrow$ `TACO val` | **`0,2203`** | **`0,1550`** | `0,2778` | `0,2639` | `3,03 ms` |
| **W6** (`Waste → TACO` rozsz.) | `Waste` (`20` ep.) $\rightarrow$ `TACO` (`40` ep.) | `train-9` $\rightarrow$ `train-10` / `val-6` | `Waste val` $\rightarrow$ `TACO val` | **`0,2151`** | **`0,1505`** | `0,2491` | `0,2831` | **`2,78 ms`** |
| **W5** (`Łączony + mieszany val`) | `TACO + Waste` w każdej epoce (`40` ep.) | `little/train-8` / `val-7` | `TACO val + Waste val` | **`0,1769`** | **`0,1178`** | `0,2787` | `0,2736` | `3,40 ms` |
| **W4** (`Przeplatany`) | `(2× TACO + 1× Waste) × 10` (`30` ep.)* | `interleaved/c01–c09` | Naprzemiennie (`best` z `TACO val`) | **`0,0843`** | **`0,0521`** | `0,4885` | `0,1719` | `3,58 ms` |
| **W3** (`TACO → Waste`, kontrola) | `TACO` (`25` ep.) $\rightarrow$ `Waste` (`15` ep.) | `train-6` $\rightarrow$ `train-7` | `TACO val` $\rightarrow$ `Waste val` | **`0,00004`** | **`0,000004`** | `0,0021` | `0,0036` | `2,96 ms` |

*\*Wariant W4 został przerwany w 9. z 10 zaplanowanych cykli z powodu błędu alokacji pamięci RAM (`MemoryError`) podczas walidacji.*

### Wyniki w rozbiciu na klasy (`TACO test`)

| Klasa (inst. w `test`) | W1 (`TACO 40`)<br>P / R / **mAP50** / mAP50-95 | W2 (`15 → 25`)<br>P / R / **mAP50** / mAP50-95 | W6 (`20 → 40`)<br>P / R / **mAP50** / mAP50-95 | W5 (`Mixed 40`)<br>P / R / **mAP50** / mAP50-95 | W4 (`Interleaved`)<br>P / R / **mAP50** / mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plastic** (364) | 0,530 / 0,495 / **0,464** / 0,321 | 0,484 / 0,503 / **0,452** / 0,313 | 0,428 / 0,511 / **0,430** / 0,304 | 0,353 / **0,525** / **0,391** / 0,264 | 0,189 / 0,547 / **0,281** / 0,175 |
| **Paper_Cardboard** (81) | 0,417 / 0,346 / **0,298** / 0,222 | 0,309 / 0,395 / **0,323** / 0,248 | 0,316 / 0,407 / **0,315** / 0,236 | 0,244 / 0,370 / **0,253** / 0,170 | 0,138 / 0,123 / **0,0853** / 0,0506 |
| **Metal** (74) | 0,351 / 0,297 / **0,253** / 0,191 | 0,260 / 0,351 / **0,224** / 0,142 | 0,308 / 0,351 / **0,266** / 0,187 | 0,222 / 0,338 / **0,181** / 0,117 | 0,116 / 0,189 / **0,0510** / 0,0328 |
| **Glass** (10) | **0,328** / **0,200** / **0,188** / **0,0747** | 0,000 / 0,000 / **0,0218** / 0,0181 | 0,0681 / 0,100 / **0,0232** / 0,00779 | 0,0752 / 0,100 / **0,0296** / 0,0218 | 1,000 / 0,000 / **0,0019** / 0,0012 |
| **Other** (57) | 0,231 / 0,158 / **0,0817** / 0,0318 | 0,336 / 0,0702 / **0,0806** / 0,0534 | 0,126 / 0,0457 / **0,0412** / 0,0182 | **0,499** / 0,0351 / **0,0298** / 0,0162 | 1,000 / 0,000 / **0,0023** / 0,0010 |
| **Bio** (0 w `test`) | *brak instancji* | *brak instancji* | *brak instancji* | *brak instancji* | *brak instancji* |

---

## 2. Diagnoza problemów wariantów W1–W6 i potencjalne metody naprawy

### Wariant W1 (`Baseline` — tylko `TACO`, 40 epok)
* **Zidentyfikowane problemy:**
  * Mała liczebność zbioru treningowego (`1 036` obrazów) oraz silne niezbalansowanie klas (`Plastic` stanowi 62,1% instancji testowych, natomiast `Bio` ma 0 instancji w `test` i zaledwie 3 w `val`, a `Glass` tylko 10 w `test`).
  * Niska czułość (`Recall = 0,2991`) wynikająca z trudności w detekcji małych, zniekształconych i częściowo zasłoniętych odpadów w złożonym tle środowiskowym przy wejściu `640×640 px`.
* **Jak można to naprawić:**
  * Zastosowanie silniejszej augmentacji dedykowanej małym obiektom (*Copy-Paste*, *MixUp*, skalowanie wielorozdzielcze `multi_scale`), nadpróbkowanie (*oversampling*) rzadkich klas (`Glass`, `Bio`, `Other`) oraz podniesienie rozdzielczości wejściowej obrazu.

### Warianty W2 i W6 (`Waste → TACO`: `15+25` oraz `20+40` epok)
* **Zidentyfikowane problemy:**
  * **Zatrucie regresji ramek priorami pełnokadrowymi:** Podczas pre-treningu na `Waste` głowica detekcyjna `Detect` uczy się przewidywać ramki o wymiarach `0.5 0.5 1.0 1.0` (`box_loss` spada w `train-9` do `0,0205`). Po przejściu na `TACO` model doznaje szoku gradientowego (w 1. epoce `train-10` `box_loss = 3,684`, `cls_loss = 7,72`) i przez większość treningu musi oduczać się generowania zbyt dużych ramek, co obniża precyzję (`0,2491` w W6 wobec `0,3712` w W1).
  * **Nadmierne dopasowanie do jednorodnego tła `Waste`:** Filtry wyuczone na wyizolowanych obiektach tracą zdolność odróżniania przezroczystego szkła (`Glass`) na tle trawy czy asfaltu (spadek `mAP50` dla `Glass` z `0,188` do `0,0232`).
* **Jak można to naprawić:**
  * Transfer wyłącznie wag szkieletu (*backbone*, warstwy `0–10`) z re-inicjalizacją głowicy detekcyjnej (`Detect`) przed treningiem na `TACO`, lub zastąpienie pre-treningu detekcyjnego na `Waste` klasycznym pre-treningiem klasyfikacyjnym (*ImageNet-style classification* na wycinkach obiektów) bez narzucania sztucznych prostokątów `1.0 × 1.0`.

### Wariant W3 (`TACO → Waste`, 25 + 15 epok — kontrola negatywna)
* **Zidentyfikowane problemy:**
  * **Katastroficzne zapominanie (*catastrophic forgetting*) lokalizacji:** Zakończenie treningu na 15 epokach zbioru `Waste` całkowicie nadpisuje wagi odpowiedzialne za lokalizację małych obiektów. Model zaczyna obejmować ramką cały kadr, przez co wskaźnik $\text{IoU}$ z rzeczywistymi obiektami na `TACO test` spada poniżej progu `0,50` (`mAP50 = 0,00004`).
* **Jak można to naprawić:**
  * Wariant potwierdził hipotezę badawczą jako kontrola negatywna — w praktyce nigdy nie należy kończyć dostrajania detektora na zbiorze pozbawionym rzeczywistych prostokątów ograniczających.

### Wariant W4 (`Trening przeplatany`: `(2× TACO + 1× Waste) × 10`)
* **Zidentyfikowane problemy:**
  * **Resetowanie stanu optymalizatora i harmonogramu uczenia:** Wywoływanie treningu w krótkich, 1–2 epokowych blokach powoduje niestabilność gradientów (`mAP50` na `TACO val` oscyluje w granicach `0,035–0,066`) oraz nie pozwala na płynne wygaszenie augmentacji *Mosaic* przed ewaluacją.
  * **Wyciek pamięci RAM (`MemoryError`):** Wielokrotna inicjalizacja wielowątkowych procesów `DataLoader` (`workers=8`) w pętli pod systemem Windows doprowadziła do wyczerpania pamięci operacyjnej w 9. cyklu.
* **Jak można to naprawić:**
  * Zamiast pętli zewnętrznej uruchamiającej osobne sesje `train()`, przeplatanie powinno odbywać się na poziomie pojedynczego *batcha* wewnątrz jednego ciągłego procesu treningowego (z ważonym samplerem i jawnym zwalnianiem pamięci `gc.collect()` / `torch.cuda.empty_cache()`).

### Wariant W5 (`Trening łączony` + mieszana walidacja, 40 epok)
* **Zidentyfikowane problemy:**
  * **Asymetria liczebności (`10 : 1`) w batchach:** `Waste` stanowi 91,0% zbioru treningowego (`10 500` z `11 536` obrazów), przez co 9 na 10 kroków optymalizacji uczy sieć regresji pełnokadrowej `0.5 0.5 1.0 1.0`, degradując precyzję lokalizacji (`0,2787`).
  * **Zafałszowany wybór `best.pt` (*validation selection bias*):** Ponieważ 78,7% instancji w mieszanym zbiorze `val` pochodzi z łatwego zbioru `Waste val` (`2 250` z `2 858` instancji), metryka `fitness` wybiera wagi optymalne dla `Waste`, a nie dla rzeczywistych scen z `TACO`.
* **Jak można to naprawić:**
  * Zastosowanie zbalansowanego próbkowania (*WeightedRandomSampler*, np. proporcja `1:1` między `TACO` a `Waste` w każdym batchu), wyzerowanie wagi straty lokalizacji (`box_loss = 0`, `dfl_loss = 0`) dla próbek pochodzących z `Waste` (uczenie na nich wyłącznie klasyfikacji `cls_loss`) oraz ograniczenie zbioru walidacyjnego wyłącznie do `TACO val`.

---

## 3. Synteza problemu i uzasadnienie nowych kierunków badań

### Dlaczego łączne trenowanie `TACO` i `Waste` w jednym modelu detekcyjnym zawiodło?
Przeprowadzone eksperymenty jednoznacznie wykazują, że **zbiory `TACO` i `Waste` oddziałują na siebie negatywnie na poziomie zadania lokalizacji (regresji ramek)**, ponieważ reprezentują dwie sprzeczne definicje obiektu:
* `TACO` uczy sieć **wykrywania małych obiektów na złożonym tle** (*gdzie znajduje się odpad?*),
* `Waste` uczy sieć **rozpoznawania faktury materiału na obiekcie wypełniającym cały kadr** (*z czego wykonany jest odpad?*), narzucając jednocześnie fałszywą informację geometryczną (`0.5 0.5 1.0 1.0`).

Próba pogodzenia obu tych sygnałów w pojedynczej głowicy detekcyjnej prowadzi do konfliktu gradientów: poprawa rozpoznawania cech materiałowych (`Metal`, `Paper_Cardboard`) odbywa się kosztem pogorszenia precyzji wyznaczania prostokątów ograniczających.

### Trzy główne kierunki poprawy skuteczności systemu

1. **Zwiększenie rozdzielczości wejściowej obrazu (`imgsz`):**
   * Zdjęcia w zbiorze `TACO` mają wysoką rozdzielczość natywną (często powyżej `2000×3000 px`), natomiast pojedyncze odpady zajmują ułamek procenta powierzchni kadru. Skalowanie w dół do `640×640 px` powoduje utratę drobnych detali krawędzi i faktury (szczególnie dla przezroczystego szkła i małych elementów plastikowych). Zwiększenie rozdzielczości wejściowej (np. do `1024×1024 px` lub `1280×1280 px`) bezpośrednio poprawi odwzorowanie małych obiektów i wskaźnik `Recall`.
2. **Wykorzystanie pojemniejszych architektur (`YOLO11l` oraz porównanie z `YOLO26l`):**
   * Lekki model `YOLO11n` (`2,6M` parametrów) ma ograniczoną pojemność reprezentacyjną do jednoczesnego modelowania złożonego tła środowiskowego i subtelnych różnic materiałowych. Przejście na wariant `YOLO11l` (znacznie głębszy szkielet ekstrakcji cech) oraz zestawienie go z nowszą generacją `YOLO26l` pozwoli ocenić górny pułap dokładności dla wariantu serwerowego (`BigYOLO`) oraz zbadać wpływ ulepszeń architektonicznych nowszej generacji na detekcję drobnych obiektów.
3. **Rozdzielenie detektora i klasyfikatora (architektura dwuetapowa):**
   * Zamiast zmuszać jeden model do jednoczesnego uczenia się lokalizacji na `TACO` i klasyfikacji materiałowej na `Waste`, oba zadania należy rozdzielić na dwa wyspecjalizowane komponenty:
     * **Etap 1 — Detektor jednoklasowy (`trash` / obiekt odpadu):** trenowany wyłącznie na rzeczywistych ramkach ze zbioru `TACO` (gdzie celem jest maksymalizacja `Recall` i precyzji lokalizacji $\text{IoU}$, niezależnie od frakcji odpadu).
     * **Etap 2 — Klasyfikator frakcji (6 klas):** trenowany na wyciętych prostokątach ograniczających (*crops*) ze zbioru `TACO` połączonych ze zbiorem `Waste` (gdzie pełnokadrowy charakter obrazów `Waste` jest w pełni naturalny i spójny z wycinkami z detektora).

---

## 4. Następny krok badawczy: plan dalszych eksperymentów

Dalsze badania zostały podzielone na trzy kolejne etapy, pozwalające odizolować wpływ rozdzielczości wejściowej, rozdzielenia zadań detekcji i klasyfikacji oraz pojemności modelu na skuteczność systemu:

### Etap 1: Weryfikacja wyższej rozdzielczości wejściowej (`1024×1024 px`) dla `W1` i `W2`
W pierwszej kolejności dla kluczowych wariantów jednofazowych (**W1** oraz **W2**) zbadany zostanie wpływ zwiększenia rozdzielczości obrazu wejściowego z bazowych `640×640 px` do `1024×1024 px` (`--imgsz 1024`) na tym samym modelu `yolo11n`:
* **Cel:** sprawdzenie, czy większa gęstość map cech poprawi lokalizację i rozpoznawanie małych obiektów na złożonym tle w zbiorze `TACO test` (szczególnie klas `Glass` i `Other`).
* **Ocena:** porównanie metryk `mAP50`, `mAP50-95`, `Precision`, `Recall` oraz czasu inferencji względem bazowych przebiegów w rozdzielczości `640×640 px`.

### Etap 2: Rozdzielenie detektora i klasyfikatora na identycznym modelu (`yolo11n`)
Następnym krokiem jest **rozdzielenie detektora i klasyfikatora oraz zbadanie tego podejścia na identycznej rodzinie architektur (`yolo11n`)**, aby wyeliminować negatywne wzajemne oddziaływanie zbiorów `Waste` i `TACO` oraz zachować pełną porównywalność z wariantami `W1–W6`:
1. **Przygotowanie izolowanych zbiorów danych:** utworzenie jednoklasowej wersji `TACO` (`0: Trash`) oraz wydzielonych zbiorów klasyfikacyjnych (`cls_waste` oraz `cls_waste_taco`) bez naruszania oryginalnych plików i podziału `TACO test`.
2. **Trening detektora jednoklasowego (`LittleYOLO-Det`):** wytrenowanie modelu `yolo11n` (`nc = 1`) na `TACO` przez `40` epok (zarówno w `640×640 px`, jak i w `1024×1024 px`).
3. **Trening klasyfikatora materiałowego (`LittleYOLO-Cls`):** wytrenowanie modelu `yolo11n-cls` (`224×224 px`) na czystym zbiorze `Waste`, a w wariancie rozszerzonym także na zbiorze `Waste` wzbogaconym o wycinki obiektów (*crops*) z `TACO train/val`.
4. **Ewaluacja potoku dwuetapowego na `TACO test`:** połączenie ramek z detektora z predykcjami klas z klasyfikatora i wyznaczenie dokładnie tych samych metryk (`mAP50`, `mAP50-95`, `Precision`, `Recall` oraz łącznego czasu inferencji `det + cls`) w celu bezpośredniego porównania z **W1**.

### Etap 3: Porównanie większych modeli (`YOLO11l` oraz `YOLO26l`) z `YOLO11n`
Na koniec **3 najlepsze podejścia** wyłonione z powyższych eksperymentów zostaną wykorzystane do porównania z większymi architekturami detekcyjnymi — **`YOLO11l`** oraz nowszym modelem **`YOLO26l`** — względem lekkiego modelu brzegowego **`YOLO11n`**, w celu oceny kompromisu między wzrostem dokładności (`mAP50`, `mAP50-95`) a czasem inferencji.

---

# Badania treningu — część druga

## 1. Weryfikacja wyższej rozdzielczości wejściowej (`1024×1024 px`)

Pierwszy etap drugiej części badań sprawdza wpływ zwiększenia rozdzielczości obrazu wejściowego z bazowych `640×640 px` do `1024×1024 px` (`--imgsz 1024`) na modelu `LittleYOLO` (`yolo11n`).

### Test 1: Wariant W1 — Tylko `TACO` (`40` epok, `1024×1024 px`)
*(Katalog wyjściowy treningu: `runs/detect/runs/little/train-11`, ewaluacja: `val-8`)*

```bash
py main.py --step train --model little --dataset taco --epochs 40 --imgsz 1024
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-11/weights/best.pt --imgsz 1024
```

### Test 2: Wariant W2 — `Waste` (`15` epok) $\rightarrow$ `TACO` (`25` epok, `1024×1024 px`)
*(Katalogi wyjściowe treningu: etap 1 w `train-12`, etap 2 w `train-13`, ewaluacja: `val-9`)*

```bash
py main.py --step train --model little --dataset waste --epochs 15 --imgsz 1024
py main.py --step train --model little --dataset taco --weights runs/detect/runs/little/train-12/weights/best.pt --epochs 25 --imgsz 1024
py main.py --step eval --model little --dataset taco --weights runs/detect/runs/little/train-13/weights/best.pt --imgsz 1024
```

### Test 3: Wariant W3 — `TACO` (`25` epok) $\rightarrow$ `Waste` (`15` epok, `1024×1024 px`) *(pominięty)*
Wariant został celowo pominięty — wyniki **W2 @ 1024 px** (`mAP50 = 0,2256` wobec `0,2671` dla **W1 @ 1024 px**) potwierdziły, że również w wyższej rozdzielczości etykiety pełnokadrowe ze zbioru `Waste` (`0.5 0.5 1.0 1.0`) degradują precyzję lokalizacji na `TACO`.

---

## 2. Architektura dwuetapowa: rozdzielenie detektora (`TACO`) i klasyfikatora (`Waste`)

Drugi etap badań rozdziela zadanie na dwa wyspecjalizowane modele rodziny `YOLO11n` zapisywane w osobnym katalogu `runs/twostage` (bez modyfikacji dotychczasowych zbiorów `data/yolo_taco` i `data/yolo_waste`):

- **Detektor jednoklasowy (`yolo11n`, `nc = 1`):** lokalizuje wszystkie odpady na obrazie jako jedną klasę `0: Trash`.
- **Klasyfikator materiałowy (`yolo11n-cls`, `nc = 6`):** przypisuje wyciętym obiektom (`224×224 px`) jedną z sześciu frakcji (`Bio`, `Glass`, `Metal`, `Other`, `Paper_Cardboard`, `Plastic`).

### Krok 1: Przygotowanie odizolowanych zbiorów danych

Utworzenie zbioru detekcyjnego `data/yolo_taco_1cls` oraz zbiorów klasyfikacyjnych `data/cls_waste` (wyłącznie `Waste`) i `data/cls_waste_taco` (`Waste` oraz wycinki obiektów ze zbiorów `TACO train/val`, bez naruszania zbioru `TACO test`):

```bash
py main.py --step prepare-twostage
```

### Krok 2: Trening bazowego klasyfikatora materiałowego (`yolo11n-cls`, `224×224 px`, `30` epok)

Trening bazowego klasyfikatora na zbiorze `data/cls_waste` (`30` epok, `batch = 32`, zapis w `runs/classify/runs/twostage/cls_cls_waste`):

```bash
py main.py --step train-cls --cls-data data/cls_waste --epochs 30 --batch 32
```

### Krok 3: Potok dwuetapowy w rozdzielczości bazowej (`640×640 px`, detektor `40` epok, klasyfikator `Waste`)

Trening detektora jednoklasowego na `TACO` w rozdzielczości `640×640 px` (`40` epok, zapis w `runs/detect/runs/twostage/det_1cls_640`) oraz ewaluacja połączonego potoku z klasyfikatorem bazowym `cls_cls_waste` na zbiorze `TACO test`:

```bash
py main.py --step train-det-1cls --epochs 40 --imgsz 640 --batch 16
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_640/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste/weights/best.pt --imgsz 640
```

### Krok 4: Potok dwuetapowy w wyższej rozdzielczości (`1024×1024 px`, detektor `40` epok, klasyfikator `Waste`)

Trening detektora jednoklasowego w rozdzielczości `1024×1024 px` (`40` epok, zapis w `runs/detect/runs/twostage/det_1cls_1024`) oraz ewaluacja połączonego potoku z klasyfikatorem bazowym `cls_cls_waste` na zbiorze `TACO test`:

```bash
py main.py --step train-det-1cls --epochs 40 --imgsz 1024 --batch 16
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1024/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste/weights/best.pt --imgsz 1024
```

### Krok 5 *(wariant rozszerzony)*: Klasyfikator douczony na wycinkach z `TACO` (`Waste + TACO crops`, `30` epok) + detektor `1024×1024 px` (`40` epok)

Trening klasyfikatora na połączonym zbiorze `data/cls_waste_taco` (`30` epok, zapis w `runs/classify/runs/twostage/cls_cls_waste_taco`) oraz ewaluacja w połączeniu z detektorem `det_1cls_1024` z Kroku 4 na zbiorze `TACO test`:

```bash
py main.py --step train-cls --cls-data data/cls_waste_taco --epochs 30 --batch 32
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1024/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste_taco/weights/best.pt --cls-data data/cls_waste_taco --imgsz 1024
```

### Krok 6: Wydłużenie treningu detektora w `1024×1024 px` do `60` epok (`cls_cls_waste_taco`)

Wydłużenie treningu detektora jednoklasowego w rozdzielczości `1024×1024 px` do `60` epok (zapis w `runs/detect/runs/twostage/det_1cls_1024-2`) oraz ewaluacja potoku z klasyfikatorem `cls_cls_waste_taco` (`30` epok) na zbiorze `TACO test`:

```bash
py main.py --step train-det-1cls --epochs 60 --imgsz 1024 --batch 16
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1024-2/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste_taco/weights/best.pt --imgsz 1024
```

### Krok 7: Potok dwuetapowy w maksymalnej rozdzielczości (`1280×1280 px`, detektor `60` epok, klasyfikator `cls_cls_waste_taco` `30` epok)

Trening detektora jednoklasowego w rozdzielczości `1280×1280 px` (`60` epok, zapis w `runs/detect/runs/twostage/det_1cls_1280`) oraz ewaluacja połączonego potoku z klasyfikatorem `cls_cls_waste_taco` (`30` epok) na zbiorze `TACO test`:

```bash
py main.py --step train-det-1cls --epochs 60 --imgsz 1280 --batch 16
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1280/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste_taco/weights/best.pt --cls-data data/cls_waste_taco --imgsz 1280
```

### Krok 8 *(eksperyment z liczbą epok klasyfikatora)*: Trening klasyfikatora `Waste + TACO crops` przez `40` epok (`cls_cls_waste_taco-2`)

Trening klasyfikatora na zbiorze `data/cls_waste_taco` wydłużony do `40` epok (zapis w `runs/classify/runs/twostage/cls_cls_waste_taco-2`) oraz ewaluacja w połączeniu z detektorem `det_1cls_1280` na zbiorze `TACO test`:

```bash
py main.py --step train-cls --cls-data data/cls_waste_taco --epochs 40 --batch 32
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1280/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste_taco-2/weights/best.pt --cls-data data/cls_waste_taco --imgsz 1280
```

### Krok 9 *(eksperyment z liczbą epok klasyfikatora)*: Trening klasyfikatora `Waste + TACO crops` przez `60` epok (`cls_cls_waste_taco-3`)

Trening klasyfikatora na zbiorze `data/cls_waste_taco` wydłużony do `60` epok (zapis w `runs/classify/runs/twostage/cls_cls_waste_taco-3`) oraz ewaluacja w połączeniu z detektorem `det_1cls_1280` na zbiorze `TACO test`:

```bash
py main.py --step train-cls --cls-data data/cls_waste_taco --epochs 60 --batch 32
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1280/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste_taco-3/weights/best.pt --cls-data data/cls_waste_taco --imgsz 1280
```

### Krok 10 *(weryfikacja powtarzalności)*: Replikacja treningu klasyfikatora `Waste + TACO crops` dla `30` epok (`cls_cls_waste_taco-4`)

Powtórzenie treningu klasyfikatora na zbiorze `data/cls_waste_taco` dla `30` epok (zapis w `runs/classify/runs/twostage/cls_cls_waste_taco-4`) oraz ponowna ewaluacja z detektorem `det_1cls_1280` w celu potwierdzenia odtwarzalności procedury:

```bash
py main.py --step train-cls --cls-data data/cls_waste_taco --epochs 30 --batch 32
py main.py --step eval-twostage --det-weights runs/detect/runs/twostage/det_1cls_1280/weights/best.pt --cls-weights runs/classify/runs/twostage/cls_cls_waste_taco-4/weights/best.pt --cls-data data/cls_waste_taco --imgsz 1280
```
---

### Wyniki ewaluacji architektury dwuetapowej na zbiorze testowym TACO

| Krok | Detektor (`imgsz` / epoki) | Klasyfikator (zbiór / epoki) | `mAP50` | `mAP50-95` | `Precision` | `Recall` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **3** | `640 px` / `40 ep.` | `Waste` / `30 ep.` | `0.1304` | `0.0912` | `0.3184` | `0.1394` |
| **4** | `1024 px` / `40 ep.` | `Waste` / `30 ep.` | `0.1315` | `0.1019` | `0.3308` | `0.1565` |
| **5** | `1024 px` / `40 ep.` | `Waste + TACO` / `30 ep.` | `0.2808` | `0.2160` | `0.4516` | `0.2960` |
| **6** | `1024 px` / `60 ep.` | `Waste + TACO` / `30 ep.` | `0.2792` | `0.2069` | `0.4891` | `0.3144` |
| **7/10** | **`1280 px` / `60 ep.`** | **`Waste + TACO` / `30 ep.`** | **`0.3238`** | **`0.2473`** | `0.3828` | **`0.4021`** |
| **8** | `1280 px` / `60 ep.` | `Waste + TACO` / `40 ep.` | `0.3077` | `0.2352` | **`0.5274`** | `0.2904` |
| **9** | `1280 px` / `60 ep.` | `Waste + TACO` / `60 ep.` | `0.2946` | `0.2186` | `0.3766` | `0.3838` |

### Analiza rezultatów i dobór wariantów do dalszych badań

* **Poprawa względem modelu bazowego `TACO`:** Zastosowanie architektury dwuetapowej pozwoliło poprawić wynik bazowy uzyskany bezpośrednio na zbiorze `TACO`, osiągając maksymalnie **`mAP50 = 0.3238`** oraz **`mAP50-95 = 0.2473`**.
* **Rozdzielczość `1280 px` oraz punkt przeuczenia detektora (`40–60` epok):** Najbardziej obiecujące rezultaty uzyskano dla potoku dwuetapowego pracującego w rozdzielczości **`imgsz = 1280`** oraz przy treningu w zakresie **`40–60` epok**, gdzie większy rozmiar obrazu wejściowego wyraźnie poprawia lokalizację drobnych odpadów w złożonym tle. Analiza przebiegu uczenia wskazuje jednak, że **około `50.` epoki model detekcyjny zaczyna się przeuczać** — najlepsze wagi walidacyjne zapisywane są przed końcem 60-epokowego cyklu, a dalsze wydłużanie treningu nie przekłada się na poprawę generalizacji.
* **Optymalne douczanie klasyfikatora (`30` epok, `--batch 32`):** Przeprowadzone eksperymenty wykazały, że douczanie klasyfikatora przez **`30` epok przy `--batch 32`** na zbiorze wzbogaconym o wycinki z `TACO` (`Waste + TACO`) daje najlepsze rezultaty (`mAP50 = 0.3238`, w pełni potwierdzone podczas replikacji w Kroku 10). Wydłużenie treningu klasyfikatora do **`40` epok** (`mAP50 = 0.3077`) oraz **`60` epok** (`mAP50 = 0.2946`) powoduje **przeuczenie** — model nadmiernie dopasowuje się do próbek treningowych i traci skuteczność na trudnych obiektach ze zbioru testowego `TACO`.
* **Warianty wytypowane do dalszych porównań:** Oprócz najlepszego wariantu **dwuetapowego (`Two-Stage`, `1280 px`, klasyfikator `30` epok)**, za wartościowe punkty odniesienia uznano również wariant trenowany na **samym zbiorze `TACO`** oraz wariant **`W2` (`Waste + TACO`)** — mimo że `W2` osiągnął gorszy wynik, jego zestawienie pozwoli ocenić różnicę między wspólnym treningiem jednoetapowym a rozdzieleniem detekcji i klasyfikacji.

Wyniki uzyskane dla powyższych wariantów na lekkim modelu bazowym zostaną w kolejnym etapie badań porównane z **większymi modelami** z rodziny YOLO, aby zweryfikować wpływ większej pojemności sieci na skuteczność detekcji oraz odporność na przeuczenie, zostaną również zweryfikowane pod kątem douczania zbiorem UavVaste.

### Wyniki najlepszych modeli (warianty wybrane do kolejnych eksperymentów)

| Wariant / Krok | Opis konfiguracji | `mAP50` | `mAP50-95` | `Precision` | `Recall` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **W1** (`Baseline`) | Jednoetapowy: tylko `TACO` (`640 px`, `40 ep.`) | `0.2568` | `0.1683` | `0.3712` | `0.2991` |
| **W2** (`Waste → TACO`) | Jednoetapowy: `Waste` (`15 ep.`) $\rightarrow$ `TACO` (`25 ep.`, `640 px`) | `0.2203` | `0.1550` | `0.2778` | `0.2639` |
| **Two-Stage (Krok 7)** | Detektor `1280 px` (`60 ep.`) + klasyfikator `Waste + TACO` (`30 ep.`) | **`0.3238`** | **`0.2473`** | `0.3828` | **`0.4021`** |
| **Two-Stage (Krok 8)** | Detektor `1280 px` (`60 ep.`) + klasyfikator `Waste + TACO` (`40 ep.`) | `0.3077` | `0.2352` | **`0.5274`** | `0.2904` |