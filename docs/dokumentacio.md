# Felügyelet nélküli ipari hibadetektálás: hagyományos módszer, autoenkóder és transzfer tanulás összehasonlítása

**Molnár Barnabás (B4R87N)**
Mély gépi tanulás – féléves projekt, 2026 ősz

> A `[[...]]` helyekre a Colab-futás után kerülnek a számok és ábrák.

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
- Mennyire vihetők át az eredmények saját fotós adatra?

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
hasonlítom össze (a cikkekben gyakran a teszten választják a beállításokat), és saját adaton is kipróbálom.

---

## 2. Adatok

### 2.1 MVTec AD
- Forrás: <https://www.mvtec.com/company/research/datasets/mvtec-ad>, licenc CC BY-NC-SA 4.0 (oktatási/kutatási cél).
- Kiválasztott kategóriák (4): `bottle` (tárgy, könnyű), `hazelnut` (szerves tárgy, változó forma),
  `carpet` (textúra), `screw` (kis tárgy, apró hibák – az irodalom szerint az egyik legnehezebb).
- Darabszámok: [[táblázat a notebook 1. cellájából: kategória × rész × hibatípus]]
- Példaképek: [[ábra]]

### 2.2 Saját adathalmaz
[[termék, darabszámok, fotózási körülmények – lásd docs/sajat_adathalmaz.md; példakép-tábla]]

### 2.3 Felosztás és adatszivárgás elleni védelem
Az MVTec-ben nincs validációs halmaz, hibás képek csak a tesztben vannak. Ha a hiperparamétereket a teszten
választanánk, az eredmény túl optimista lenne. Ezért a tesztet **hibatípusonként rétegezve** kettévágjuk:
40% validáció (hangolás, döntési küszöb), 60% teszt (csak a végső számok). A felosztás seedelt és mentett
(`results/splits/`). Minden kép 256×256-ra kerül; a módszerek ebből a saját bemeneti méretükre méreteznek, a
hőtérképeket pedig visszaskálázzuk 256×256-ra, így a maszkokkal pixelre pontosan összevethetők.

---

## 3. Módszerek és pipeline

[[folyamatábra: kép → előfeldolgozás → módszer (fit: csak hibátlan) → hőtérkép → Gauss-simítás → max = képpontszám
→ küszöb (validációról) → döntés]]

### 3.1 PCA-rekonstrukció (hagyományos)
Lekicsinyített (alap: 64×64), sorvektorrá lapított képek; a variancia 95%-át megtartó főkomponensek; a hibatérkép a
pixelenkénti négyzetes rekonstrukciós hiba.

### 3.2 Konvolúciós autoenkóder
Kódoló: 4 lépcső (4×4-es, 2-es lépésközű konvolúció + 3×3 konvolúció, BatchNorm, LeakyReLU), 128→8×8; teljesen
összekötött szűk keresztmetszet (alap: 128 dimenziós látens vektor); tükörszimmetrikus dekódoló, szigmoid kimenet.
Adam, koszinuszos tanulási ráta, 60 epoch. Változatok: MSE / SSIM / MSE+SSIM veszteség, MSE vagy SSIM alapú
hibatérkép, zajszűrő mód, tükrözéses adatbővítés.

### 3.3 PatchCore (transzfer tanulás)
Fagyasztott, ImageNet-en előtanított Wide ResNet-50-2; a `layer2` és `layer3` kimenete 3×3-as helyi átlagolás után
közös felbontásra hozva és összefűzve (1536 dimenziós patch-leíró, 28×28 patch/kép). Memóriabank: az összes tanító
patch, mohó magkészlettel 10%-ra ritkítva (véletlen vetítéssel gyorsítva). Pontszám: a legközelebbi memóriabeli
szomszéd euklideszi távolsága.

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

### 5.1 Alapbeállítások
[[táblázat: kép-AUROC, pixel-AUROC, AUPRO kategória × módszer; ábra: fig_mvtec_image_auroc.png]]

### 5.2 Hiperparaméter-optimalizálás
Keresési terek (`src/hpo.py`):

| Módszer | Paraméterek | Próbák |
|---|---|---|
| PCA | méret {32, 48, 64, 96}, megtartott variancia 0,70–0,99, szürkeárnyalat, σ 0–8 | 40 |
| Autoenkóder | látens dim. {32…512}, csatornák {16, 32, 64}, veszteség, hibatérkép, zaj 0–0,2, tükrözés, tanulási ráta 1e-4–3e-3 (log), σ | 15 |
| PatchCore | gerinc {ResNet-18, WRN-50-2}, rétegek, helyi átlagolás {1, 3, 5}, coreset-arány {1, 5, 10, 25%}, k {1, 3, 9}, méret, σ | 15 |

Cél: a validációs kép- és pixel-AUROC átlaga. Az első próba mindig az alapbeállítás.
[[hpo_summary táblázat; fig_hpo_history.png; fig_default_vs_tuned.png; a legfontosabb paraméterek]]

### 5.3 Ablációk
[[ablations táblázat: ImageNet-előtanítás nélkül, coreset-változatok, ResNet-18, SSIM, zajszűrő, nagy látens dim.]]

### 5.4 Minőségi elemzés
[[fig_maps_mvtec_*.png hőtérképek; fig_recon_*.png autoenkóder-rekonstrukciók; hibatípusonkénti AUROC;
jellegzetes hibás predikciók]]

### 5.5 Saját adathalmaz
[[alapbeállítás vs. MVTec-en hangolt beállítás a saját adaton; hőtérképek]]

---

## 6. Változtatások naplója és legjobb gyakorlatok
Minden futás automatikusan bekerül a `results/runs.csv`-be (időpont, paraméterek, mérőszámok); az Optuna-próbák
a `results/hpo/*/trials.csv`-be.

[[időrendi lista: mi változott, miért, mi lett az eredménye]]

Legjobb gyakorlatok (amit a projekt során bevált):
- a hangolást a teszttől elválasztott validáción kell végezni; a küszöböt is ott kell választani;
- minden véletlenforrás seedelve, a felosztás mentve → a futások megismételhetők;
- [[továbbiak az eredmények alapján]]

---

## 7. Tanulságok
- **Mely technikák javították a teljesítményt?** [[]]
- **Milyen nehézségek merültek fel?** pl. az MVTec AD automatikus letöltése nem működik; kicsi validációs halmaz →
  zajos hangolási cél; [[]]
- **Hogyan lehetne továbbfejleszteni?** pl. mesterséges hibák generálása (DRAEM), GAN-alapú adatbővítés,
  több kategória, maszkok a saját adathoz, kvantálás/gyorsítás beágyazott eszközre; [[]]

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
