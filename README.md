# Felügyelet nélküli ipari hibadetektálás

**Molnár Barnabás (B4R87N)** – Mély gépi tanulás, féléves projekt

A modellek **csak hibátlan** termékek képeiből tanulnak, és meg kell találniuk – hőtérképpel ki is jelölniük – a hibás
darabokat (karc, repedés, hiányzó rész, szennyeződés). Három megközelítést hasonlítunk össze azonos pipeline-on:

| Módszer | Típus | Lényeg |
|---|---|---|
| PCA-rekonstrukció | hagyományos | lineáris altér a hibátlan képekre; a rekonstrukciós hiba jelöli a hibát |
| Konvolúciós autoenkóder | mélytanulás (a semmiből) | MSE/SSIM veszteség, zajszűrő változat; rekonstrukciós hiba |
| PatchCore | transzfer tanulás | ImageNet-en előtanított Wide ResNet-50 patch-jellemzői + memóriabank + legközelebbi szomszéd |

**Adat:** MVTec AD (`bottle`, `hazelnut`, `carpet`, `screw`). Egy saját, telefonnal fotózott adathalmazhoz a protokoll
és az előkészítő kód kész (`docs/sajat_adathalmaz.md`, `src/prepare_own.py`), a fotózás nem készült el.
**Kiértékelés:** kép- és pixelszintű AUROC, AUPRO, F1. A teszthalmazt hibatípusonként rétegezve kettévágjuk:
a **validációs** felén történik a hiperparaméter-keresés (Optuna) és a küszöbválasztás, a **teszt** felén csak a végső mérés.

## Futtatás Kaggle-ön (T4 GPU)

1. `notebooks/ipari_hibadetektalas.ipynb` importálása Kaggle Notebookba; Settings: *Accelerator: GPU T4*, *Internet: on*
   (telefonos azonosítás kell hozzá).
2. **Save Version → Save & Run All (Commit)**. Így a futás a háttérben megy, a böngésző bezárható; az interaktív
   (draft) session ezzel szemben leáll, ha nincs nyitva a böngésző. A notebook letölti a repót és a négy MVTec-kategóriát.
3. Kb. 3 óra, a nagy része a hangolás. Az eredmény a verzió *Output* fülén: `results.zip` (összesítő táblák, ábrák,
   Optuna-próbák, futási napló).

## Futtatás saját gépen

```bash
pip install -r requirements.txt
python -m src.run --root data/mvtec --category bottle hazelnut --method pca autoencoder patchcore   # alapbeállítás
python -m src.hpo --root data/mvtec --category bottle --method autoencoder --trials 15                # Optuna, validáción
python -m src.run --root data/mvtec --category bottle --method autoencoder --tuned                    # hangolt futás
python -m src.run --root data/mvtec --category bottle --method patchcore --params '{"pretrained": false}' --tag random_init
python -m src.prepare_own --category cookie                                                           # saját képek -> MVTec-formátum
python -m src.analyze --root data/mvtec --root data/own                                               # táblázatok + ábrák
python -m pytest -q                                                                                   # tesztek mesterséges adaton (CPU, <1 perc)
```

## Mappák

```
src/
  data.py            MVTec-formátumú betöltés, rétegzett validáció/teszt felosztás, gyorsítótár
  methods/pca.py     PCA-rekonstrukció
  methods/autoencoder.py   konvolúciós autoenkóder, SSIM
  methods/patchcore.py     előtanított jellemzők, mohó magkészlet, kNN
  metrics.py         AUROC, AUPRO, F1 (validáción választott küszöbbel)
  run.py             egy kísérlet: tanítás + kiértékelés + mentés + naplózás
  hpo.py             Optuna-keresés (TPE, pruning), csak a validáción
  analyze.py         összesítő táblázatok és ábrák -> results/summary/
  prepare_own.py     saját fotók átalakítása
  synthetic.py       mesterséges adathalmaz a tesztekhez
tests/               pytest
notebooks/           a teljes futás Kaggle-ön, kimenetekkel
docs/dokumentacio.md a dokumentáció forrása (a .docx ebből készül)
docs/sajat_adathalmaz.md   fotózási protokoll
results/  (futáskor jön létre)  metrics.json, predictions.npz kísérletenként; runs.csv napló; hpo/; summary/
```

## Követelmény → hol van

| Követelmény | Hol |
|---|---|
| Irodalom (1 oldal), probléma (1 oldal) | `docs/dokumentacio.md` 1.1–1.2 |
| Adatforrás és gyűjtési stratégia | `docs/dokumentacio.md` 2., `docs/sajat_adathalmaz.md`, `src/prepare_own.py` |
| Működő pipeline alapmodellre | `src/run.py`, `src/methods/`, notebook |
| Értékelési mérőszámok | `src/metrics.py` (AUROC, AUPRO, F1, veszteséggörbe) |
| Hiperparaméter-optimalizálás | `src/hpo.py` (Optuna), ablációk a notebook 4. részében |
| Változtatások dokumentálása | automatikus napló: `results/runs.csv`, `results/hpo/*/trials.csv` |
| Eredmények, tanulságok | `results/summary/report.md` + `docs/dokumentacio.md` 5–7. |

## Adat és licenc

MVTec AD – Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2019). *MVTec AD – A Comprehensive Real-World Dataset for
Unsupervised Anomaly Detection.* CVPR. Licenc: CC BY-NC-SA 4.0, csak oktatási/kutatási célra; az adat nincs a repóban.
