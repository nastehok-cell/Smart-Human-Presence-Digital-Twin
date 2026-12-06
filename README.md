# Smart-Human-Presence-Digital-Twin

## Sensori

Sensori tunnistaa ihmiset YOLOv8:lla, muuntaa heidän lattiasijaintinsa backendin kartalle ja lähettää tiedon backendille Socket.IO:lla.

## Ennen aloitusta

- Python 3 ja verkkokamera (tai kaksi).
- Backendin pitää olla käynnissä, koska sensori hakee lattiakartan sieltä.

## 1. Asennus

```bash
python3 -m venv yolov8-env

source yolov8-env/bin/activate # Linux / macOS
yolov8-env\Scripts\activate # Windows

pip install -r sensor/requirements.txt
```

## 2. Asetukset

```bash
cp sensor/.env.example sensor/.env
```

Avaa `sensor/.env` ja tarkista ainakin `BACKEND_URL` (missä backend on) ja `CAMERA_INDICES` (kameroiden numerot, esim. `0,1`).

## Check-in-alue

Käyttäjä kirjautuu seisomalla yksin check-in-alueella. Backend tunnistaa alueella olevan henkilön kameran avulla.

Check-in-alue on oletuksena kartan keskellä. Sitä voi muuttaa `sensor/.env` -tiedostossa. Alue määritellään kartan koordinaateilla (`x,y`). Käynnistä sensori uudelleen muutosten jälkeen.


## 3. Kalibroi jokainen kamera (kerran per kameran paikka)

Kalibroinnissa sensori oppii, miten kameran kuva vastaa lattiakarttaa.

```bash
python sensor/calibrate.py --camera 0
python sensor/calibrate.py --camera 1     # vain jos käytössä on toinen kamera
```

Ikkunassa:

1. Klikkaa vähintään 4 kohtaa lattialta, kaukana toisistaan (esim. huoneen nurkat).
2. Kirjoita jokaisen klikkauksen jälkeen terminaaliin kyseisen kohdan sijainti kartalla muodossa `x,y`.
3. Paina `s` tallentaaksesi, `q` lopettaaksesi ja `r` aloittaaksesi alusta.

Kalibroi uudelleen aina, kun kameraa siirretään tai irrotetaan, sen numero muuttuu tai kartta muuttuu.

### Mistä x,y-koordinaatit saadaan

Koordinaatit ovat kartan yksiköitä, eivät kameran pikseleitä. Kartta on 1000 x 600 yksikköä:

- vasen yläkulma `(0,0)`
- oikea yläkulma `(1000,0)`
- vasen alakulma `(0,600)`
- oikea alakulma `(1000,600)`

Kirjoita jokaisen klikkauksen jälkeen terminaaliin klikkaamaasi kohtaa vastaavat kartan koordinaatit muodossa x,y (esim. 1000,600) ja paina Enter.

## 4. Käynnistys

```bash
python sensor/presence_sensor.py --preview
```

- Sensori odottaa backendin lupaa ja avaa sitten kamerat.
- `--preview` näyttää kameran kuvan, jossa ihmisten ympärillä on laatikot ja vyöhykkeiden rajat. Paina ikkunassa `q`, kun haluat lopettaa.
- Jos haluat testata ilman backendin lupasignaalia, lisää `--start-allowed`.

## Ilman kameraa

```bash
python sensor/fake_sensor.py
```

Se lähettää kartalle keksittyjä ihmisiä, mutta sillä ei voi testata check-iniä.