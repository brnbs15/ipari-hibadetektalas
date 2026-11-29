# Felügyelet nélküli ipari hibadetektálás: hagyományos módszer, autoenkóder és transzfer tanulás összehasonlítása

**Molnár Barnabás (B4R87N)**
Mély gépi tanulás – féléves projekt, 2026 ősz

---

## 1. Témaválasztás és tervezés

### 1.1 A probléma

Ipari gyártósorokon a minőségellenőrzés sokszor még kézzel megy: valaki nézi a terméket, és keresi a karcot, repedést,
szennyeződést. Ez lassú, fárasztó, és a kihagyott hiba drága (reklamáció, visszahívás). Felügyelt osztályozással
nehéz megoldani, mert hibás példa alig van, a hibatípusok nem ismertek előre, és pixelpontos maszkot rajzolni nagyon
munkaigényes.

A megoldás **felügyelet nélküli anomáliadetektálás**: a modell csak hibátlan képekből tanul, és ami ettől eltér,
azt jelöli. Képenként kap egy pontszámot (hibás-e) és egy hőtérképet (hol a hiba).

A projektben három módszert hasonlítok össze:

1. **PCA-rekonstrukció** – hagyományos, lineáris;
2. **konvolúciós autoenkóder** – mélytanulás, a semmiből tanítva;
3. **PatchCore** – ImageNet-ről átvett jellemzők, nem kell tanítani.

Fő kérdések:
- Mennyivel jobb a mély reprezentáció a lineárisnál?
- A saját tanítású vagy az átvitt (ImageNet) jellemzők működnek-e jobban?
- Mit ad hozzá a hiperparaméter-hangolás?
- Melyik tervezési döntés (előtanítás, memóriabank ritkítása, veszteségfüggvény) mennyit számít?

### 1.2 Szakirodalom

Az ipari anomáliadetektálásban a standard benchmark az **MVTec AD** (Bergmann et al., 2019a): 15 kategória, csak
hibátlan képek a tanítóhalmazban, 73-féle valós hiba pixelmaszkkal a tesztben. A legtöbb cikk ezen méri magát.

A **rekonstrukciós** megközelítés lényege, hogy a modell megtanulja visszaállítani a hibátlan képet, és ahol nagy az
eltérés, ott hiba van. A PCA ennek a lineáris változata; a konvolúciós autoenkóder a nemlineáris. Bergmann et al.
(2019b) SSIM-veszteséggel javított az MSE-hez képest, Vincent et al. (2008) zajszűrő trükkel. Az autoenkóderek
ismert baja, hogy néha a hibát is visszaállítják (Gong et al., 2019). GAN-os változatok is vannak (AnoGAN,
GANomaly), de ezeket nem implementáltam.

Az utóbbi évek legjobb eredményei az **előtanított jellemzőkből** jönnek: nem tanítanak új hálót, hanem egy
ImageNet-es CNN köztes rétegeinek kimenetét használják. A SPADE (Cohen & Hoshen, 2020) kNN-t néz a jellemzőkön,
a PaDiM (Defard et al., 2021) Gauss-eloszlást illeszt. A **PatchCore** (Roth et al., 2022) az összes tanító
patch jellemzőjét memóriabankba gyűjti, coreset-tel ritkítja, és kNN-távolsággal pontoz — MVTec-en kb. 99%
kép-AUROC-ot ér el.

A hiperparaméter-kereséshez **Optunát** használtam (Akiba et al., 2019), TPE mintavételezővel.

A projektem újdonsága, hogy a három módszert azonos pipeline-on, *a teszttől elválasztott validáción* hangolva
hasonlítom össze (a cikkekben gyakran a teszten választják a beállításokat), és a döntési küszöböt is a
validáción választom, így a közölt F1 a valós üzemi helyzetet modellezi.

---

## 2. Adatok

### 2.1 MVTec AD
- Forrás: <https://www.mvtec.com/company/research/datasets/mvtec-ad>, licenc CC BY-NC-SA 4.0 (oktatási/kutatási cél).
- Kiválasztott kategóriák (4): `bottle` (tárgy, könnyű), `hazelnut` (szerves tárgy, változó forma),
  `carpet` (textúra), `screw` (kis tárgy, apró hibák – az irodalom szerint az egyik legnehezebb).
- A képek 900×900 (bottle), illetve 1024×1024 (a többi) felbontásúak, egységes háttér előtt, ipari kamerával készültek. A tanítóhalmazban
  csak hibátlan (`good`) kép van, a tesztben hibátlan és hibás vegyesen, a hibás képekhez pixelmaszkkal.

Darabszámok a felosztás után (hibátlan / hibás):

| Kategória | Tanító | Validáció | Teszt | Hibatípusok |
|---|---|---|---|---|
| bottle | 209 / 0 | 8 / 25 | 12 / 38 | broken_large, broken_small, contamination |
| carpet | 280 / 0 | 11 / 37 | 17 / 52 | color, cut, hole, metal_contamination, thread |
| hazelnut | 391 / 0 | 16 / 28 | 24 / 42 | crack, cut, hole, print |
| screw | 320 / 0 | 16 / 48 | 25 / 71 | manipulated_front, scratch_head, scratch_neck, thread_side, thread_top |

A kategóriákat úgy választottam, hogy különböző nehézségeket fedjenek le: a `bottle` felülnézetből, mindig azonos
helyzetben látszik; a `hazelnut` forgatva, változó alakkal; a `carpet` textúra, ahol a hiba bárhol lehet; a `screw`
pedig véletlen irányban fekszik, és a hibák (pl. sérült menet) nagyon kicsik.

- Példaképek hibákkal és hibamaszkokkal az 5.4 fejezet ábráin láthatók.

### 2.2 Saját adathalmaz
A saját fotós adathalmazhoz elkészült a fotózási protokoll (`docs/sajat_adathalmaz.md`: termék, háttér, megvilágítás,
darabszámok) és az előkészítő kód (`src/prepare_own.py`: vágás, átméretezés, MVTec-formátumba rendezés), a pipeline
pedig változtatás nélkül fut rajta (`--root data/own`). A fotózásra végül nem jutott idő, ezért a kiértékelés csak
az MVTec AD-n történt; ez a továbbfejlesztési lehetőségek között szerepel.

### 2.3 Felosztás és adatszivárgás elleni védelem
Az MVTec-ben nincs validációs halmaz, hibás képek csak a tesztben vannak. Ha a hiperparamétereket a teszten
választanánk, az eredmény túl optimista lenne. Ezért a tesztet **hibatípusonként rétegezve** kettévágjuk:
40% validáció (hangolás, döntési küszöb), 60% teszt (csak a végső számok). A felosztás seedelt és mentett
(`results/splits/`). A rétegzés azért kell, mert hibatípusonként csak 15–25 kép van, és egy sima véletlen vágásnál
előfordulhatna, hogy egy hibatípus kimarad a validációból. Az ár az, hogy a validáció kicsi (33–64 kép), így a
hangolás célfüggvénye zajos; ezt az eredményeknél figyelembe kell venni. Minden kép 256×256-ra kerül; a módszerek ebből a saját bemeneti méretükre méreteznek, a
hőtérképeket pedig visszaskálázzuk 256×256-ra, így a maszkokkal pixelre pontosan összevethetők.

---

## 3. Módszerek és pipeline

![A teljes feldolgozási lánc. A három módszer ugyanazt a be- és kimenetet használja, csak a hibatérkép előállítása különbözik.](fig_pipeline.png)

A kód felépítése: `src/data.py` (betöltés, felosztás), `src/methods/` (a három módszer közös `AnomalyDetector`
interfésszel), `src/metrics.py` (mérőszámok), `src/run.py` (egy kísérlet futtatása és naplózása), `src/hpo.py`
(Optuna-hangolás), `src/analyze.py` (táblázatok, ábrák). A futtatás a `notebooks/` alatti notebookból egy lépésben
indítható.

### 3.1 PCA-rekonstrukció (hagyományos)
Lekicsinyített (alap: 64×64), sorvektorrá lapított képek; a variancia 95%-át megtartó főkomponensek; a hibatérkép a
pixelenkénti négyzetes rekonstrukciós hiba.

### 3.2 Konvolúciós autoenkóder
Kódoló: 4 lépcső (4×4-es, 2-es lépésközű konvolúció + 3×3 konvolúció, BatchNorm, LeakyReLU), 128→8×8; teljesen
összekötött szűk keresztmetszet (alap: 128 dimenziós látens vektor); tükörszimmetrikus dekódoló, szigmoid kimenet.
Bemenet 128×128, csatornaszámok 32→64→128→256, összesen kb. 6,6 millió paraméter. Adam (lr = 10⁻³),
koszinuszos tanulási ráta, 16-os köteg, 60 epoch. Változatok: MSE / SSIM / MSE+SSIM veszteség, MSE vagy SSIM alapú
hibatérkép, zajszűrő mód, tükrözéses adatbővítés.

### 3.3 PatchCore (transzfer tanulás)
Fagyasztott, ImageNet-en előtanított Wide ResNet-50-2; a `layer2` és `layer3` kimenete 3×3-as helyi átlagolás után
közös felbontásra hozva és összefűzve (1536 dimenziós patch-leíró, 28×28 patch/kép). Memóriabank: az összes tanító
patch, mohó magkészlettel 10%-ra ritkítva (véletlen vetítéssel gyorsítva). Pontszám: a legközelebbi memóriabeli
szomszéd euklideszi távolsága.

A gerinchálózat (kb. 69 millió paraméter) nem tanul, csak jellemzőt számol; a „tanítás” itt a memóriabank
felépítése. A `bottle` 209 tanítóképe például 209 × 784 = 163 856 patch-leírót ad, ebből a magkészlet 16 385-öt tart
meg. A mohó magkészlet minden lépésben azt a pontot veszi fel, amelyik a legtávolabb van a már kiválasztottaktól, így
a ritka, de normális mintázatok is bent maradnak (a véletlen mintavétel ezeket elhagyhatja – ezt az abláció méri).

### 3.4 Közös utófeldolgozás
A térképeket 256×256-ra skálázzuk és Gauss-szűrővel simítjuk (σ = 4); a képpontszám a térkép maximuma.

---

## 4. Értékelési mérőszámok
- **Kép szintű AUROC** – a fő mérőszám: küszöbtől független szétválasztó képesség.
- **Pixel szintű AUROC** és **AUPRO** (FPR ≤ 30%) – a lokalizáció minősége.
- **F1, pontosság, felidézés** a *validáción* választott (max F1) küszöbbel – a valós üzemi működés modellje.
  Összehasonlításképp a teszten utólag választott küszöb F1-ét is közöljük (`f1_oracle`), hogy látszódjon a
  küszöbválasztás okozta veszteség.
- Futási idő: tanítás [s], következtetés [ms/kép].
- Az autoenkódernél a tanítási veszteség (MSE / 1−SSIM) görbéje.

---

## 5. Kísérletek és eredmények

A kísérletek Kaggle Notebookban futottak (NVIDIA T4 GPU), minden szám a teszthalmazon mért érték.

### 5.1 Alapbeállítások

| Kategória | Módszer | Kép-AUROC | Pixel-AUROC | AUPRO | F1 | Tanítás [s] | Következtetés [ms/kép] |
|---|---|---|---|---|---|---|---|
| bottle | PCA | 0,974 | 0,944 | 0,824 | **0,973** | 0,8 | 7,6 |
| bottle | Autoenkóder | 0,914 | 0,924 | 0,747 | 0,873 | 31,2 | 6,7 |
| bottle | PatchCore | **1,000** | **0,987** | **0,943** | **0,973** | 30,7 | 26,2 |
| carpet | PCA | 0,748 | 0,860 | 0,750 | 0,857 | 0,7 | 7,0 |
| carpet | Autoenkóder | 0,713 | 0,849 | 0,587 | 0,845 | 39,6 | 6,7 |
| carpet | PatchCore | **0,924** | **0,987** | **0,918** | **0,887** | 53,9 | 31,1 |
| hazelnut | PCA | 0,908 | 0,983 | 0,874 | 0,860 | 0,9 | 7,9 |
| hazelnut | Autoenkóder | 0,939 | 0,982 | 0,860 | 0,854 | 54,8 | 6,8 |
| hazelnut | PatchCore | **1,000** | **0,990** | **0,907** | **1,000** | 103,2 | 39,1 |
| screw | PCA | 0,620 | 0,960 | 0,831 | 0,843 | 0,7 | 6,9 |
| screw | Autoenkóder | 0,684 | **0,979** | **0,902** | 0,779 | 44,8 | 6,7 |
| screw | PatchCore | **0,831** | 0,964 | 0,815 | **0,886** | 69,8 | 33,2 |
| **átlag** | PCA | 0,812 | 0,936 | 0,820 | 0,883 | | |
| **átlag** | Autoenkóder | 0,813 | 0,933 | 0,774 | 0,838 | | |
| **átlag** | PatchCore | **0,939** | **0,982** | **0,896** | **0,936** | | |

Megfigyelések:
- **A PatchCore minden kategóriában a legjobb kép szinten** (átlag 0,939), két kategóriában hibátlanul választja
  szét a képeket – úgy, hogy egyetlen súlyát sem tanítottuk. Az ImageNet-en tanult jellemzők a gyártási hibák
  felismeréséhez is jók.
- **A PCA meglepően erős, ahol a tárgy mindig ugyanott van** (bottle: 0,974), viszont a véletlen irányú csavarnál
  (0,620) és a textúránál (0,748) gyenge: a lineáris modell a tárgy helyzetét is „megtanulja”, ezért egy
  elforgatott, de hibátlan csavar is anomáliának tűnik neki (lásd 5.4).
- **Az autoenkóder kép szinten átlagban ugyanott van, mint a PCA** (0,813 vs. 0,812). A szőnyegen a leggyengébb
  (AUPRO 0,587): a szűk keresztmetszet miatt a finom textúrát elmosva rekonstruálja (5.4).
- **Lokalizációban a csavarnál az alap autoenkóder a legjobb** (pixel-AUROC 0,979, AUPRO 0,902), jobb az alap
  PatchCore-nál. A PatchCore alapbeállításának 28×28-as jellemzőtérképe az apró menethibákhoz durva; az
  autoenkóder pixelenként hasonlít. (A hangolás után ez megfordul, lásd 5.2.)
- **Az F1-et óvatosan kell olvasni.** A teszthalmazban 64–76% hibás kép van, ezért a „mindent hibásnak jelölök”
  triviális döntés is 0,78–0,86 F1-et ér el. A csavarnál az autoenkóder F1-e (0,779) ez alatt van: a validáción
  választott küszöb a teszten nem vált be. Ezért a fő mérőszám a küszöbtől független AUROC.
- **Sebesség:** a PCA és az autoenkóder ~7 ms/kép, a PatchCore 26–39 ms/kép (a memóriabankban való
  legközelebbi-szomszéd keresés miatt); mindhárom bőven elég gyors egy gyártósori ellenőrzéshez.

![Az autoenkóder tanítási vesztesége (logaritmikus skála). A hangolt bottle-modell SSIM-veszteséggel tanul, ezért a görbéje nem vethető össze a többivel.](abrak/fig_ae_loss.png)

Az autoenkóder tanulása stabil: a veszteség az első 5–10 epochban meredeken esik, utána lassan csökken, a
koszinuszos tanulási ráta miatt a végén ellaposodik. A hangolt carpet-modell kb. 20 epochig egy platón marad,
és csak utána tanul tovább; ennél a modellnél erős a bemeneti zaj (σ ≈ 0,16, zajszűrő tanítás).

**Futásról futásra való szórás.** A PCA és a PatchCore determinisztikus (ugyanaz a szám minden futásban), az
autoenkóder viszont nem: a GPU-s konvolúciók nem determinisztikus összegzése miatt három független futásban az alap
kép-AUROC bottle-on 0,888 / 0,886 / 0,914, carpet-en 0,727 / 0,693 / 0,713, screw-n 0,708 / 0,667 / 0,684 lett.
Az autoenkódernél tehát a kb. 0,03-nál kisebb különbségek a zajon belül vannak.

### 5.2 Hiperparaméter-optimalizálás
Keresési terek (`src/hpo.py`):

| Módszer | Paraméterek | Próbák |
|---|---|---|
| PCA | méret {32, 48, 64, 96}, megtartott variancia 0,70–0,99, szürkeárnyalat, σ 0–8 | 40 |
| Autoenkóder | látens dim. {32…512}, csatornák {16, 32, 64}, veszteség, hibatérkép, zaj 0–0,2, tükrözés, tanulási ráta 1e-4–3e-3 (log), σ | 15 |
| PatchCore | gerinc {ResNet-18, WRN-50-2}, rétegek {layer2+layer3, layer2, layer3}, helyi átlagolás {1, 3, 5}, coreset-arány {1, 5, 10%}, k {1, 3, 9}, méret {224, 256}, σ | 15 |

Cél: a validációs kép- és pixel-AUROC átlaga. Az első próba mindig az alapbeállítás. Minden keresés (kategória ×
módszer) legfeljebb 10 percig fut; ha addig nem fut le minden próba, a keresés a már kész próbák legjobbjával áll
meg. Az első teljes futásban a PatchCore-tér a `layer1+layer2` rétegpárt (64×64-es jellemzőtérkép, négyszer annyi
patch) és a 25%-os magkészletet is tartalmazta; ezekkel a mohó magkészlet-választás annyira lelassult, hogy a
`hazelnut` keresése egy óra alatt sem végzett, ezért ezeket kivettem.

| Kategória | Módszer | Próbák (leállított) | Val. cél: alap → legjobb | Teszt kép-AUROC: alap → hangolt | Teszt AUPRO: alap → hangolt |
|---|---|---|---|---|---|
| bottle | PCA | 40 (0) | 0,973 → 0,983 | 0,974 → 0,943 (−0,031) | 0,824 → 0,850 |
| bottle | Autoenkóder | 12 (2) | 0,959 → 0,985 | 0,914 → 0,998 (+0,083) | 0,747 → 0,911 |
| bottle | PatchCore | 15 (0) | 0,991 → 0,994 | 1,000 → 1,000 (+0,000) | 0,943 → 0,965 |
| carpet | PCA | 40 (0) | 0,754 → 0,803 | 0,748 → 0,764 (+0,016) | 0,750 → 0,810 |
| carpet | Autoenkóder | 9 (2) | 0,722 → 0,757 | 0,713 → 0,705 (−0,008) | 0,587 → 0,602 |
| carpet | PatchCore | 15 (0) | 0,958 → 0,987 | 0,924 → 0,994 (+0,070) | 0,918 → 0,967 |
| hazelnut | PCA | 40 (0) | 0,955 → 0,973 | 0,908 → 0,923 (+0,015) | 0,874 → 0,844 |
| hazelnut | Autoenkóder | 7 (1) | 0,980 → 0,990 | 0,939 → 0,932 (−0,008) | 0,860 → 0,896 |
| hazelnut | PatchCore | 11 (0) | 0,994 → 0,994 | 1,000 → 1,000 (+0,000) | 0,907 → 0,916 |
| screw | PCA | 40 (0) | 0,896 → 0,941 | 0,620 → 0,750 (+0,130) | 0,831 → 0,900 |
| screw | Autoenkóder | 9 (2) | 0,930 → 0,930 | 0,684 → 0,696 (+0,012) | 0,902 → 0,902 |
| screw | PatchCore | 13 (0) | 0,871 → 0,967 | 0,831 → 0,944 (+0,113) | 0,815 → 0,942 |

![Teszt kép-AUROC az alapbeállítással (üres kör) és a validáción hangolt beállítással (teli kör).](abrak/fig_default_vs_tuned.png)

![Az Optuna-keresések: minden pont egy próba validációs célértéke, a vonal az addigi legjobb. A szürke x a menet közben leállított (pruned) autoenkóder-próbák.](abrak/fig_hpo_history.png)

Megfigyelések:
- **A legnagyobb nyereség a PatchCore-on van**, ahol a kiindulás is a legjobb volt: screw 0,831 → 0,944,
  carpet 0,924 → 0,994. A nyertes beállítások jellegzetesek: a csavarnál és az üvegnél a `layer2` önmagában,
  256-os bemenettel (32×32-es, finomabb jellemzőtérkép), a csavarnál és a mogyorónál k = 9 szomszéd. A szőnyegnél
  az 1%-os magkészlet nyert, ami ráadásul a tanítást 54 s-ról 7 s-ra gyorsította – a textúra annyira ismétlődő,
  hogy a patch-ek 1%-a is lefedi.
- **A hangolás után a csavar lokalizációjában is a PatchCore lett a legjobb** (AUPRO 0,815 → 0,942), vagyis az
  5.1-ben látott hátránya a túl durva alapfelbontásból jött, nem a módszerből.
- **A PCA a csavaron javult a legtöbbet** (0,620 → 0,750, 96×96-os bemenet és 98,5%-os variancia), de így is messze
  van a PatchCore-tól.
- **Az autoenkódernél a bottle javult látványosan** (0,914 → 0,998; SSIM-veszteség és -hibatérkép, 512 dimenziós
  látens tér, 64 csatorna). A többi kategóriában a változás a futások közti szóráson belül van. Az időkorlát
  miatt itt csak 7–12 próba futott le, így ez a keresés volt a legkevésbé alapos.
- **A validációs javulás nem mindig jelent teszt-javulást.** A PCA bottle-on a validáción 0,973 → 0,983-ra javult,
  a teszten viszont 0,974 → 0,943-ra romlott. A 33 képes validációra a 40 próba „rátanult”: ez a kis validációs
  halmazon végzett hangolás túlilleszkedése. Négy esetben (PCA bottle, autoenkóder carpet és hazelnut, PCA
  hazelnut AUPRO) romlott valamelyik tesztmérőszám, a többi nyolc esetben javult vagy változatlan maradt.

A hangolt beállításokkal a végső eredmény:

| Kategória | Módszer | Kép-AUROC | Pixel-AUROC | AUPRO | F1 | Tanítás [s] | Következtetés [ms/kép] |
|---|---|---|---|---|---|---|---|
| bottle | PCA | 0,943 | 0,960 | 0,850 | 0,914 | 0,5 | 8,5 |
| bottle | Autoenkóder | 0,998 | 0,968 | 0,911 | 0,974 | 69,4 | 16,6 |
| bottle | PatchCore | **1,000** | **0,990** | **0,965** | **0,987** | 50,6 | 21,0 |
| carpet | PCA | 0,764 | 0,915 | 0,810 | 0,828 | 0,3 | 7,9 |
| carpet | Autoenkóder | 0,705 | 0,799 | 0,602 | 0,840 | 39,0 | 6,4 |
| carpet | PatchCore | **0,994** | **0,991** | **0,967** | **0,962** | 6,8 | 12,9 |
| hazelnut | PCA | 0,923 | 0,971 | 0,844 | 0,911 | 2,0 | 6,5 |
| hazelnut | Autoenkóder | 0,932 | 0,989 | 0,896 | 0,875 | 53,9 | 14,8 |
| hazelnut | PatchCore | **1,000** | **0,993** | **0,916** | **1,000** | 103,1 | 39,0 |
| screw | PCA | 0,750 | 0,979 | 0,900 | 0,839 | 1,4 | 7,0 |
| screw | Autoenkóder | 0,696 | 0,979 | 0,902 | 0,830 | 44,8 | 7,5 |
| screw | PatchCore | **0,944** | **0,991** | **0,942** | **0,913** | 116,3 | 26,7 |
| **átlag** | PCA | 0,845 | 0,956 | 0,851 | 0,873 | | |
| **átlag** | Autoenkóder | 0,833 | 0,934 | 0,828 | 0,880 | | |
| **átlag** | PatchCore | **0,985** | **0,991** | **0,948** | **0,965** | | |

![Teszt kép-AUROC kategóriánként, a hangolt beállításokkal.](abrak/fig_mvtec_image_auroc.png)

A hangolt PatchCore átlagos kép-AUROC-ja (0,985) közel van a cikkben mind a 15 kategóriára közölt kb.
0,99-hez; itt a hangolás és a küszöbválasztás sem a teszten történt.

### 5.3 Ablációk
Az ablációkban egyszerre egy tényezőt változtattam az alapbeállításhoz képest, két kategórián: a mogyorón
(ahol minden módszer jól működik) és a csavaron (a legnehezebb).

| Változtatás | Módszer | hazelnut kép-AUROC | hazelnut AUPRO | screw kép-AUROC | screw AUPRO | Tanítás [s] (h / s) |
|---|---|---|---|---|---|---|
| *alapbeállítás* | PatchCore | 1,000 | 0,907 | 0,831 | 0,815 | 103 / 70 |
| ImageNet-előtanítás nélkül | PatchCore | 0,807 | 0,741 | **0,070** | 0,220 | 104 / 70 |
| véletlen magkészlet (10%) | PatchCore | 1,000 | 0,900 | 0,784 | 0,823 | 2,5 / 2,0 |
| 1%-os mohó magkészlet | PatchCore | 1,000 | 0,908 | 0,829 | 0,727 | 12,7 / 8,9 |
| ResNet-18 gerinc | PatchCore | 1,000 | 0,903 | **0,949** | **0,959** | 102 / 69 |
| *alapbeállítás* | Autoenkóder | 0,939 | 0,860 | 0,684 | 0,902 | 55 / 45 |
| SSIM-veszteség és -hibatérkép | Autoenkóder | 0,943 | 0,901 | 0,611 | 0,879 | 64 / 52 |
| zajszűrő (σ = 0,1) | Autoenkóder | 0,938 | 0,868 | 0,743 | 0,901 | 56 / 46 |
| 512 dimenziós látens tér | Autoenkóder | 0,931 | 0,851 | 0,700 | 0,891 | 63 / 51 |

- **Az ImageNet-előtanítás a PatchCore lényege.** Véletlen súlyokkal a mogyorón 1,000 → 0,807-re esik, a csavaron
  pedig 0,070-re – ez nem egyszerűen gyenge, hanem fordított rangsor: a hibás csavarok átlagosan „normálisabbnak”
  tűnnek a hibátlanoknál. Valószínű magyarázat, hogy a véletlen jellemzők főleg a csavar helyzetét és körvonalát
  kódolják, nem a hibát. A
  transzfer tanulás tehát nem kényelmi megoldás, hanem a teljesítmény forrása.
- **A mohó magkészlet a csavarnál számít** (véletlen mintavétellel 0,831 → 0,784), a mogyorónál nem. Közben a
  mohó kiválasztás adja a PatchCore tanítási idejének szinte egészét (70 s vs. 2 s).
- **Az 1%-os memóriabank** a kép szintű döntést nem rontja, de a csavar lokalizációját igen (AUPRO 0,815 → 0,727):
  a ritka, apró részletek kiesnek a bankból.
- **A kisebb ResNet-18 a csavaron sokkal jobb** (0,831 → 0,949, AUPRO 0,959), a mogyorón ugyanolyan. A sekélyebb,
  kevesebb csatornás (384 vs. 1536 dimenziós) jellemző kevésbé „szemantikus”, jobban megőrzi a kis, helyi
  eltéréseket. Ez egybevág a hangolás eredményével, ahol a csavarnál szintén a sekélyebb `layer2` nyert.
- **Autoenkóder:** a zajszűrő változat a csavaron segít (0,684 → 0,743), az SSIM a mogyorón javítja a lokalizációt
  (AUPRO 0,860 → 0,901), a csavaron viszont ront; a nagyobb látens tér nem számít. Ezek a különbségek nagyrészt a
  futások közti szórás (≈ 0,03) nagyságrendjébe esnek, kivéve a zajszűrést és az SSIM-et a csavaron.

### 5.4 Minőségi elemzés

![Hőtérképek a csavar kategórián (hangolt beállítások). Oszlopok: bemenet, valódi hibamaszk, a három módszer hibatérképe a képre vetítve.](abrak/fig_maps_mvtec_screw.png)

A csavaron jól látszik, miért gyenge a két rekonstrukciós módszer: a PCA és az autoenkóder térképe szinte minden
képen a csavar fejének peremét és a menet körvonalát emeli ki – vagyis azt, ahol a csavar helyzete eltér az
„átlagos” csavarétól –, a valódi hibát (pl. sérült hegy, karcos fej) alig. A PatchCore a hibás régiót jelöli (a
sérült csúcsot, a karcos fejet), igaz, a hibátlan csavaron is erős választ ad a fej és a szár mentén, ami a hamis
riasztások forrása.

![Az autoenkóder rekonstrukciói a szőnyegen: bemenet, rekonstrukció és hibatérkép.](abrak/fig_recon_mvtec_carpet.png)

A szőnyegen az autoenkóder egy elmosott, csíkos „átlagszőnyeget” rekonstruál, a szövés részleteit nem. Emiatt a
hibátlan területen is mindenhol van rekonstrukciós hiba (zajos háttér a hibatérképen). A színhibák (sötét folt)
így is kiugranak, a szerkezeti hibák (vágás, lyuk) viszont alig különülnek el a háttérzajtól. Ez magyarázza,
hogy az autoenkóder a szőnyegen a leggyengébb (AUPRO 0,60).

![Pontosság és sebesség: teszt kép-AUROC a következtetési idő függvényében (hangolt beállítások).](abrak/fig_speed.png)

---

## 6. Változtatások naplója és legjobb gyakorlatok
Minden futás automatikusan bekerül a `results/runs.csv`-be (időpont, paraméterek, mérőszámok); az Optuna-próbák
a `results/hpo/*/trials.csv`-be.

A fejlesztés fő lépései (a git-történet alapján):

| # | Változtatás | Miért | Eredmény |
|---|---|---|---|
| 1 | Projektváz: függőségek, `ruff`, `pytest` | egységes kódstílus, gyors ellenőrzés | – |
| 2 | MVTec-betöltő, rétegzett validáció/teszt vágás, gyorsítótár | ne a teszten hangoljak; a képek újraolvasása lassú | a betöltés másodpercekre csökkent |
| 3 | Három módszer közös interfésszel (`fit` / `anomaly_maps`) | azonos utófeldolgozás és mérés mindháromra | a módszerek felcserélhetők |
| 4 | Mérőszámok (AUROC, AUPRO, F1) és automatikus naplózás (`runs.csv`) | minden futás visszakereshető legyen | – |
| 5 | Optuna-hangolás, csak validáción, SQLite-tárolással | megszakadt keresés folytatható legyen | – |
| 6 | Összesítő szkript: táblázatok, ábrák | a doksi ábrái egy paranccsal előálljanak | – |
| 7 | Mesterséges mini-adathalmaz és tesztek | a pipeline GPU és MVTec nélkül is ellenőrizhető | a tesztek CPU-n pár mp alatt futnak |
| 8 | Notebook, MVTec automatikus letöltése | a kézi letöltés és feltöltés sok idő volt | egy gombos futtatás |
| 9 | Colab → Kaggle | elfogyott az ingyenes Colab GPU-kvóta | heti 30 óra T4 GPU |
| 10 | HPO: hibák (CUDA OOM) elkapása próbánként | egy túl nagy memóriaigényű próba az egész keresést leállította | a hibás próba kimarad, a keresés megy tovább |
| 11 | Hiányzó hangolt paraméter esetén kihagyás összeomlás helyett | egy megszakadt hangolás miatt a többi futás se készült el | részleges eredmény is használható |
| 12 | Interaktív futtatás helyett háttér-futtatás (Kaggle „Save & Run All”) | az interaktív session a böngésző bezárása után leállt, a fájlok elvesztek | a futás böngésző nélkül is végigmegy |
| 13 | Hangolás: 10 perces időkorlát keresésenként, szűkebb PatchCore-tér | a `hazelnut` PatchCore-keresése egy óra alatt sem végzett (lásd 5.2) | kiszámítható, néhány órás teljes futás |

Legjobb gyakorlatok (amit a projekt során bevált):
- a hangolást a teszttől elválasztott validáción kell végezni; a küszöböt is ott kell választani;
- minden véletlenforrás seedelve, a felosztás mentve → a futások megismételhetők;
- az első Optuna-próba mindig az alapbeállítás, így a hangolás sosem lehet rosszabb a kiindulásnál (validáción);
- hosszú GPU-futásnál a részeredményeket menet közben menteni kell (SQLite, `runs.csv`), és egy próba hibája ne
  állítsa le az egészet;
- kis, mesterséges adaton futó tesztekkel a hibák nagy része még a drága GPU-futás előtt kiderül;
- a hangolás eredményét a teszten is ellenőrizni kell: kis validáción a sok próba túlilleszthet (PCA bottle);
- nem determinisztikus módszernél (autoenkóder) több futás kell, mielőtt egy kis különbségből következtetünk;
- hosszú keresésnél kell időkorlát, és a keresési teret a rendelkezésre álló számítási kerethez kell igazítani;
- érdemes egy-egy tényezőt külön is mérni (abláció) – a csavarnál így derült ki, hogy a kisebb gerinc jobb.

---

## 7. Tanulságok
- **Mely technikák javították a teljesítményt?**
  - *Transzfer tanulás.* Az ImageNet-en előtanított jellemzők (PatchCore) tanítás nélkül is messze a legjobbak
    (alap átlag kép-AUROC 0,939 a két rekonstrukciós módszer 0,81-ével szemben); előtanítás nélkül a módszer
    összeomlik (csavar: 0,070).
  - *A jellemzők felbontásának igazítása a hibák méretéhez.* A csavar apró hibáinál a sekélyebb, finomabb
    felbontású jellemzők (`layer2` 256-os bemenettel, vagy a ResNet-18) 0,83-ról 0,94–0,95-re javítottak.
  - *Hiperparaméter-hangolás* a PatchCore-nál és a PCA-nál a nehéz kategóriákban sokat hozott (screw: +0,11 és
    +0,13), az autoenkódernél a bottle-on (SSIM-veszteség: +0,08).
  - *Mohó magkészlet* a véletlen mintavétel helyett (csavar: 0,784 → 0,831), illetve a textúránál az 1%-os bank,
    ami jobb és hétszer gyorsabb is.
  - *Zajszűrő tanítás* az autoenkódernél a csavaron (0,684 → 0,743).
  - Ami nem vált be: a nagyobb látens tér, és a PCA bottle-on a hangolás (túlilleszkedés a validációra).
- **Milyen nehézségek merültek fel?**
  - *Számítási erőforrás.* A teljes kísérletsor (alapfutások, három módszer hangolása négy kategórián, ablációk)
    több óra GPU-időt igényel. Az ingyenes Colab-kvóta elfogyott, ezért Kaggle-re költöztem, ahol az első
    interaktív futás a böngésző bezárása után leállt; háttér-futtatással ment végig.
  - *Memória.* A nagy memóriaigényű PatchCore-beállítások (nagy felbontású jellemzőtérkép, nagy memóriabank)
    kifogyhatnak a GPU-memóriából; ezeket a hangolás hibás próbaként kezeli és kihagyja.
  - *Kicsi validációs halmaz.* Kategóriánként 33–64 kép, így két beállítás közti 0,01-es különbség a validáción
    nagyrészt zaj; a hangolás eredményét ezért a teszten külön ellenőrzöm.
  - *Az F1 félrevezető lehet* a hibás képek magas aránya miatt (lásd 5.1).
  - *Futási idő.* Az első teljes futásban a PatchCore-keresés egy-egy drága beállítása (64×64-es jellemzőtérkép,
    nagy memóriabank) annyira lassú volt, hogy a futás nem végzett volna időben; időkorláttal és szűkebb
    keresési térrel lett kiszámítható (kb. 2 óra a teljes kísérletsor).
  - *Nem determinisztikus GPU-tanítás.* Az autoenkóder ugyanazzal a seeddel is futásonként ±0,02–0,03-mal mást ad.
- **Hogyan lehetne továbbfejleszteni?**
  - saját fotós adathalmaz elkészítése és a hangolt beállítások átvihetőségének vizsgálata;
  - mesterséges hibák generálása tanításhoz (DRAEM), GAN-alapú adatbővítés;
  - a hangolás nagyobb validációs halmazon, vagy keresztvalidációval a validáción belül, hogy kevésbé illesszen túl;
  - a PatchCore hamis riasztásainak csökkentése (a hibátlan csavaron is erős a válasz a fej környékén), pl.
    a tárgy forgatásának normalizálásával vagy forgatásos adatbővítéssel a memóriabankban;
  - mind a 15 MVTec-kategória, több seed a szórás becslésére;
  - gyorsabb magkészlet-választás (a PatchCore tanítási idejének szinte egészét ez adja), kvantálás, gyorsítás
    beágyazott eszközre.

---

## Hivatkozások
- Akçay, S., Atapour-Abarghouei, A., Breckon, T. P. (2018). GANomaly: Semi-Supervised Anomaly Detection via Adversarial Training. *ACCV*.
- Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD*.
- Batzner, K., Heckler, L., König, R. (2024). EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies. *WACV*.
- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2019a). MVTec AD – A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. *CVPR*.
- Bergmann, P., Löwe, S., Fauser, M., Sattlegger, D., Steger, C. (2019b). Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders. *VISAPP*.
- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2020). Uninformed Students: Student-Teacher Anomaly Detection with Discriminative Latent Embeddings. *CVPR*.
- Cohen, N., Hoshen, Y. (2020). Sub-Image Anomaly Detection with Deep Pyramid Correspondences. *arXiv:2005.02357*.
- Defard, T., Setkov, A., Loesch, A., Audigier, R. (2021). PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization. *ICPR Workshops*.
- Gong, D. et al. (2019). Memorizing Normality to Detect Anomaly: Memory-augmented Deep Autoencoder for Unsupervised Anomaly Detection. *ICCV*.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., Gehler, P. (2022). Towards Total Recall in Industrial Anomaly Detection. *CVPR*.
- Ruff, L. et al. (2018). Deep One-Class Classification. *ICML*.
- Schlegl, T., Seeböck, P., Waldstein, S. M., Schmidt-Erfurth, U., Langs, G. (2017). Unsupervised Anomaly Detection with Generative Adversarial Networks to Guide Marker Discovery. *IPMI*.
- Vincent, P., Larochelle, H., Bengio, Y., Manzagol, P.-A. (2008). Extracting and Composing Robust Features with Denoising Autoencoders. *ICML*.
- Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE Trans. Image Processing*.
- Zagoruyko, S., Komodakis, N. (2016). Wide Residual Networks. *BMVC*.
- Zavrtanik, V., Kristan, M., Skočaj, D. (2021). DRAEM – A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection. *ICCV*.
