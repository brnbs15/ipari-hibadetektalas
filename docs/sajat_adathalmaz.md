# Saját adathalmaz: gyűjtési protokoll

A cél egy kicsi, de **kontrolláltan gyűjtött** adathalmaz, amelyen megnézzük, hogy az MVTec AD laborképein
mért eredmények mennyire vihetők át egy otthoni, „gyártósor-szerű” helyzetre.

## Javasolt termék: keksz (`cookie`)

Az ok: olcsó, mindenhol kapható, egyforma darabok, és a hibák (törés, repedés, hiányzó darab, morzsa/folt)
természetesen és fokozatosan előállíthatók. A mogyoróhoz (MVTec `hazelnut`) hasonló, szerves, enyhén változó
tárgy, ezért van értelme kipróbálni rajta az ott hangolt hiperparamétereket.
(Más is jó: anyacsavar, gyufásdoboz, LEGO-elem, tabletta – a lényeg, hogy egyforma darabok legyenek.)

## Darabszámok

| Mappa | Darab | Megjegyzés |
|---|---|---|
| `good/` | 80–100 | hibátlan kekszek; ebből 75% tanító, 25% teszt |
| `broken/` | 15–20 | kettétört vagy letört sarkú |
| `crack/` | 15–20 | repedés, de egyben van |
| `stain/` | 10–15 | csokoládé- vagy kávéfolt, morzsa a felületen |

Legalább 2–3 hibatípus kell, hogy hibatípusonként is lehessen elemezni.

## Fotózás

1. **Állvány vagy fix pont**: a telefon mindig ugyanott, felülről, merőlegesen (pl. egy pohárra/könyvkupacra fektetve).
2. **Egyszínű, matt háttér** (fehér papír vagy karton), minden képen ugyanaz.
3. **Ugyanaz a fény**: lehetőleg nappali szórt fény vagy egy lámpa ugyanabból az irányból; vaku nélkül.
4. **Egy keksz egy képen, középen**, nagyjából ugyanakkora méretben. Kicsit eltolódhat és elfordulhat – ez szándékos,
   a valóságban sem tökéletes a pozicionálás (a dokumentációban leírható nehézség).
5. A hibás darabokat **ugyanígy** kell fotózni, különben a modell a hátteret vagy a fényt tanulja meg, nem a hibát.
6. Felbontás mindegy (a szkript 512×512-re vágja), JPG is jó.

Tipp: előbb fotózd le a hibátlanokat, aztán ugyanazokat a kekszeket törd el vagy koszold össze, és fotózd újra.
Így a hibás és a hibátlan képek ugyanazokból a darabokból készülnek. **De ugyanaz a darab ne kerüljön
hibátlanként a tanítóba és hibásként a tesztbe!** A legegyszerűbb, ha a hibásnak szánt darabokat hibátlanként
nem fotózod le.

## Mappaszerkezet

```
data/own_raw/cookie/good/IMG_0001.jpg ...
data/own_raw/cookie/broken/...
data/own_raw/cookie/crack/...
data/own_raw/cookie/stain/...
```

Colabban ugyanez a `MyDrive/hibadetektalas/own_raw/` alá kerül. Átalakítás MVTec-formátumra:
`python -m src.prepare_own --category cookie`

## Amit dokumentálni kell (a beadandóba)

- termék, darabszám hibatípusonként, a fotózás körülményei (telefon, fény, háttér, távolság)
- egy példakép-tábla (minden hibatípusból 1–2 kép)
- korlátok: kevés kép, nincs pixelszintű maszk (ezért ott csak kép szintű mérőszámot számolunk), egy fotós, egy helyszín
