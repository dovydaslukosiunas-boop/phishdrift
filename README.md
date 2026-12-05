# phishdrift – 2 žingsnis: duomenų rinkimas ir paruošimas

Moduliai: `collector` (R1, R2, R17, R18, R20), `prepare` + `urlutil` (R3, R16, R19). Tik Python 3.10+ standartinė biblioteka.

## 1. Paruošimas (kartą)
1. Užsiregistruokite nemokamai https://auth.abuse.ch ir sukurkite **Auth-Key** (URLhaus).
2. Nustatykite aplinkos kintamąjį (NE kode, R17):
   - Windows (PowerShell): `setx URLHAUS_AUTH_KEY "jūsų_raktas"` (atidarykite naują langą)
   - Linux/macOS: `export URLHAUS_AUTH_KEY=jūsų_raktas`
3. Patikrinkite šaltinių adresus `phishdrift/config.py` pagal oficialius puslapius (openphish.com, urlhaus.abuse.ch, tranco-list.eu). Pastaba: OpenPhish viešo kanalo sąlygas perskaitykite; duomenų neplatinkite (R18).
4. Testai (be tinklo): `python -m pytest -q tests` – turi būti 8 praėję.

## 2. Pirmas paleidimas
    python -m phishdrift.cli collect
    python -m phishdrift.cli status

Kolektorius pats laikosi minimalių intervalų (OpenPhish 12 val., URLhaus 1 val. (eksportas generuojamas kas 5 min.), Tranco 24 val.) ir praleidžia per anksti paleistus ciklus.

## 3. Paleidimas pagal tvarkaraštį (kas 1 val. pakanka)
- Windows: Task Scheduler → nauja užduotis, kas 1 val., komanda `python -m phishdrift.cli collect`, darbo aplankas – šis katalogas.
- Linux: `0 * * * * cd /kelias/phishdrift && python3 -m phishdrift.cli collect`
Kompiuteris turi būti įjungtas; praleisti ciklai matomi `status` išvestyje (R20). Duomenys – `phishdrift.sqlite`.

## 4. Ataskaita
    python -m phishdrift.cli report
Rodo dublikatų ir klasių persidengimo šalinimą (R3); pavyzdžiai defanginti, be užklausos parametrų (R16, R19).

## Žinomi apribojimai
- Šaltinių adresai ir URLhaus prieigos sąlygos nepatikrinti gyvai (kūrimo aplinka negali jų pasiekti) – patikrinkite pirmo paleidimo žurnale.
- Tranco imtis – domenai (`https://domenas/`), ne realūs URL: šališkumo rizika aprašyta analitinėje dalyje.

## 5. Vertinimas (3 žingsnis)
    pip install -r requirements.txt
    python -m phishdrift.evaluate --out results --train-weeks 2
Greitam išbandymui: `--max-rows 50000`. Tik phishing šaltinis: `--mal-sources openphish`.
Rezultatai aplanke `results/`: `per_window.csv`, `pooled.csv`, `base_rate.csv` (R8), grafikai `*.png`, `run_meta.json` (R15).
`dataset_snapshot.csv.gz` talpina OpenPhish duomenis – NEPUBLIKUOTI (R18); į GitHub dėkite tik kodą (žr. `.gitignore`).

## 6. API paslauga ir perspėjimai (4 žingsnis)
    pip install -r requirements.txt
    python -m phishdrift.cli train --variant main --model xgb      # išsaugo models/model.joblib
    python -m phishdrift.cli serve                                  # http://127.0.0.1:8000/docs
Pavyzdys (PowerShell): `Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/check -ContentType "application/json" -Body '{"url":"https://example.com/"}'`

Telegram perspėjimai (paslaptys tik aplinkos kintamuosiuose, R17):
1. Telegram programoje parašykite @BotFather → `/newbot` → gausite žetoną.
2. Parašykite savo botui bet kokią žinutę, tada atidarykite `https://api.telegram.org/bot<ŽETONAS>/getUpdates` ir raskite `"chat":{"id":...}`.
3. `setx TELEGRAM_BOT_TOKEN "..."` ir `setx TELEGRAM_CHAT_ID "..."` (atidarykite naują PowerShell langą).
4. Patikra: `python -m phishdrift.cli alerts-test`.
Pasirinktinai (R14): `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_TO`. Slenkstį galima perrašyti: `PHISHDRIFT_THRESHOLD`.
Perspėjimai ribojami (≤1 žinutė per 1,1 s, ≤20 per minutę, tas pats serveris – ne dažniau kaip kas valandą), URL žinutėse defanginamas ir be užklausos parametrų.
Modelis `main` nevertina URL su IP vietoj domeno (atsakymas `unsupported`).

### Perspėjimai per Gmail (be Telegram)
1. Google paskyroje įjunkite dviejų žingsnių patvirtinimą, tada https://myaccount.google.com/apppasswords sukurkite **programos slaptažodį** (16 simbolių). Įprasto paskyros slaptažodžio nenaudokite.
2. PowerShell (naujas langas po `setx`):
   `setx SMTP_USER "jūsų.adresas@gmail.com"`
   `setx SMTP_PASSWORD "programos slaptažodis"`
   (SMTP_HOST pagal nutylėjimą smtp.gmail.com, gavėjas pagal nutylėjimą – tas pats adresas; kitam gavėjui nustatykite `ALERT_EMAIL_TO`.)
3. Patikra: `python -m phishdrift.cli alerts-test` – laiškas turi ateiti į gautus (patikrinkite ir šlamštą).
Slaptažodžio niekam nesiųskite ir į pokalbį neįklijuokite.

## 7. Eksperimento variantai (pakeista po `www.google.com` klaidingo teigiamo atvejo)
- `main` – tik URL su domenu (be IP), požymiai tik iš **registruoto domeno** (eTLD+1; `www.google.com` → `google.com`). Tai pagrindinis eksperimentas: Tranco yra registruoti domenai, todėl abiejų klasių požymiai skaičiuojami vienodai.
- `host` – ta pati imtis, bet požymiai iš viso serverio vardo (su subdomenais). Rodo šaltinio šališkumą: „yra subdomenas = kenkėjiškas“.
- `all` – visi URL ir visi požymiai (IP, prievadas, kelias). Rodo, kaip šaltinio artefaktai „pagerina“ rezultatus.
„Nematytas“ vertinimas (`*|new_domains`) ir grupinė kryžminė patikra dabar naudoja registruotą domeną. Naujas failas `results/domain_overlap.csv`.
Modelio API: `python -m phishdrift.cli train --variant main` (numatyta). Reikia `pip install -r requirements.txt` (tldextract).
