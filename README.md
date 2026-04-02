# LS2 Motorljudsanalys

Webbapp för avancerad ljudanalys av GM LS2 6.0L V8-motorer (C6 Corvette, Pontiac GTO, Trailblazer SS).

Ladda upp ett videoklipp eller ljudfil med motorljud och få en detaljerad diagnostik med frekvensspektrum, spektrogram och felanalys.

## Funktioner

- **Videouppladning** – Stöd för MP4, MOV, AVI, MKV, WebM samt rena ljudfiler (WAV, MP3, FLAC, OGG)
- **Automatisk ljudextraktion** – Extraherar ljudspåret från videofiler
- **FFT-frekvensanalys** – Identifierar dominanta frekvenser och harmoniska
- **Varvtalsuppskattning** – Beräknar RPM från tändfrekvensen
- **Feldiagnostik** – Detekterar:
  - Motorknack (rod knock)
  - Kolvslag (piston slap)
  - Ventiltågsfel (valve train)
  - Avgasläckor (exhaust leak)
  - Lagerljud (bearing noise)
  - Detonation (pre-ignition)
  - Feltändning (misfire)
- **Visualiseringar** – Frekvensspektrum, spektrogram och vågform med färgkodade markeringar

## Installation

```bash
pip install -r requirements.txt
```

FFmpeg krävs för videoextraktion:
```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

## Starta appen

```bash
python app.py
```

Öppna `http://localhost:5000` i webbläsaren.

## Teknikstack

- **Backend:** Python, Flask, librosa, scipy, numpy, matplotlib, moviepy
- **Frontend:** HTML, CSS, JavaScript (vanilla)
- **Analys:** FFT, bandpassfilter, autokorrelation, energikvotberäkning
