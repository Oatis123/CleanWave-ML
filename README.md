# CleanWave-ML

**Local voice dataset preparation pipeline**  
Turn raw audio and video into clean speech segments for **RVC**, **TTS**, and **voice cloning**.

No cloud. No hand-cutting. One command → ready `wavs/` + `metadata.csv`.

Language-agnostic: Whisper auto-detects the spoken language by default.

---

## Why it exists

RVC and TTS training need **clean** speech clips: little to no music, controlled noise, sensible durations, and (for TTS) transcripts.

CleanWave-ML automates the full chain:

| Before | After |
|--------|--------|
| Clips, streams, video, mixes | Mono WAV @ 22.05 kHz |
| Voice + music + noise | Isolated vocals |
| Long tracks | Segments ~1.5–10 s |
| No labels | `metadata.csv` (LJSpeech-style) |

Everything runs **locally** (CUDA when a GPU is available).

---

## Features

- **Video & audio** — FFmpeg extracts audio from `.mp4`, `.mkv`, `.webm`, and more
- **YouTube / Shorts** — paste a watch or Shorts URL; `yt-dlp` pulls best audio (long videos + Shorts)
- **Vocal isolation** — MDX-Net (`Kim_Vocal_2`) via `audio-separator`
- **Soft denoise + EQ** — light spectral denoise without killing highs or adding “box” tone
- **Neural enhance** — **DeepFilterNet3** on every segment (gentle timbre-preserving defaults)
- **Segmentation** — Silero VAD (speech / silence, padding)
- **Transcription** — Faster-Whisper with **automatic language detection**
- **Junk filter** — drops Whisper hallucinations and tiny fragments
- **VRAM-friendly** — models are unloaded after the full input set is processed
- **LJSpeech layout** — ready for TTS; WAVs work for RVC too

---

## Pipeline

```text
  input (file / folder / YouTube URL)
           │
           ▼  (YouTube → yt-dlp best audio)
   ┌───────────────┐
   │  Converter    │  FFmpeg / pydub → WAV, mono, loudnorm
   └───────┬───────┘
           ▼
   ┌───────────────┐
   │  Isolator     │  Kim_Vocal_2 (MDX-Net) — vocals without music
   └───────┬───────┘
           ▼
   ┌───────────────┐
   │  Denoiser     │  mild noisereduce + HPF / EQ
   └───────┬───────┘
           ▼
   ┌───────────────┐
   │  Segmenter    │  Silero VAD — 1.5–10 s chunks
   └───────┬───────┘
           ▼
   ┌───────────────┐
   │  Enhancer     │  DeepFilterNet3 — per segment
   └───────┬───────┘
           ▼
   ┌───────────────┐
   │  Transcriber  │  Faster-Whisper (language auto)
   └───────┬───────┘
           ▼
   output_dataset/wavs + metadata.csv
```

---

## Requirements

| Component | Recommendation |
|-----------|----------------|
| OS | Windows 11 / Linux |
| Python | **3.10+** (tested on 3.11) |
| GPU | NVIDIA + CUDA (optional; CPU fallback available) |
| VRAM | ~8 GB is comfortable (models load in sequence) |
| FFmpeg | on `PATH` (required for video) |

**Input formats**

- Audio: `.wav` `.mp3` `.flac` `.m4a` `.ogg`
- Video: `.mp4` `.mkv` `.avi` `.mov` `.webm` `.m4v` `.flv`
- YouTube: full videos and Shorts (`youtube.com/watch`, `/shorts/`, `youtu.be`) via `yt-dlp`

Place the isolation model under `models/` (default `Kim_Vocal_2.onnx`). That folder is **gitignored** — large weights are not committed. DeepFilterNet3 and Whisper download on first use.

---

## Install

```bash
git clone https://github.com/<you>/CleanWave-ML.git
cd CleanWave-ML

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** `deepfilternet` needs `numpy<2`. This is already pinned in `requirements.txt`.

---

## Quick start

### CLI

```bash
python -m cleanwave.cli -i path/to/audio_or_folder -o output_dataset -c config.yaml

# YouTube (long-form or Shorts) — downloads best audio, then runs the pipeline
python -m cleanwave.cli -i "https://www.youtube.com/watch?v=VIDEO_ID" -o output_dataset
python -m cleanwave.cli -i "https://www.youtube.com/shorts/VIDEO_ID" -o output_dataset
```

| Flag | Description | Default |
|------|-------------|---------|
| `-i` / `--input` | File, directory, or YouTube / Shorts URL | *required* |
| `-o` / `--output` | Dataset output path | `output_dataset` |
| `-c` / `--config` | YAML config | `config.yaml` |
| `--tmp` | Temp directory | `<parent>/.tmp` |

### `main.py`

Uses `config.yaml`, input folder `test/`, output `output_dataset/`:

```bash
python main.py
```

### Web UI

A local monochrome web interface (FastAPI + static frontend) that wraps the same
pipeline as the CLI — useful when you want to tweak settings and preview results without
touching the terminal.

```bash
pip install -r requirements.txt

# launch from the project root
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

**What the UI exposes (full CLI parity):**

| Area | Controls |
|------|----------|
| Input / Output | `-i` text field + drag-and-drop upload, **YouTube / Shorts** URL + **Fetch audio**, `-o` output dir, `--tmp` temp dir |
| Config | Live `config.yaml` editor (YAML), plus **Load** / **Save** (validated on save) |
| Run | One **Run pipeline** button; processing runs in a background thread with a live log and progress bar (YouTube URLs download first, then slice) |
| Results | `metadata.csv` table, sample dropdown + built-in audio player |

Everything runs locally — the UI just drives `cleanwave.Pipeline`, so model downloads,
VRAM handling, and outputs are identical to the CLI.

> **Note:** a system **FFmpeg** on `PATH` is still required for video/audio conversion, the same as for the CLI.

---

## Output dataset

```text
output_dataset/
├── wavs/
│   ├── sample_00001.wav
│   ├── sample_00002.wav
│   └── ...
└── metadata.csv
```

**`metadata.csv`** (delimiter `|`):

```text
audio_file|text|duration
wavs/sample_00001.wav|Hello, how are you today?|2.41
wavs/sample_00002.wav|The weather is perfect for a long walk.|3.18
```

**Append mode:** each run **adds** new `sample_NNNNN.wav` files and rows to the same `-o` folder. Numbering continues after the highest existing index (from `wavs/` + `metadata.csv`), so a second source never overwrites the first. To start clean, point `-o` at a new directory or delete the old dataset folder.

| Column | Meaning |
|--------|---------|
| `audio_file` | Relative path to the WAV |
| `text` | Whisper transcript |
| `duration` | Duration in seconds |

Final WAVs: **mono, 16-bit, 22050 Hz** (see `general.sample_rate`).

- **TTS** — LJSpeech / VITS-style layout  
- **RVC** — use `wavs/` as-is (resample to 40k/48k if your training stack needs it)

---

## Configuration

All settings live in [`config.yaml`](config.yaml).

### Sections

| Section | Controls |
|---------|----------|
| `general` | device, sample rates, channels |
| `isolator` | MDX model, overlap, batch |
| `denoiser` | spectral denoise strength, EQ, peak |
| `enhancer` | DeepFilterNet3, dry/wet, atten limit |
| `vad` | segment length, padding, threshold |
| `whisper` | model size, compute type, language |

### Soft voice defaults (current)

Defaults are tuned to **preserve timbre** for RVC/TTS:

```yaml
denoiser:
  prop_decrease: 0.22
  wet_mix: 0.5
  presence_gain_db: -1.0
  peak_db: -3.0

enhancer:
  model: "DeepFilterNet3"
  atten_lim_db: 7.0
  wet_mix: 0.72
  peak_db: -3.0

whisper:
  model_size: "medium"
  language: null
```

- **Cleaner / more aggressive:** raise `atten_lim_db` (or set `null`) and `enhancer.wet_mix`  
- **Softer / more natural:** lower `wet_mix` / `atten_lim_db`, or set `enhancer.enabled: false`  
- **Force a language:** set `whisper.language` to e.g. `"en"` or `"ru"` (default `null` = auto)

---

## Project layout

```text
CleanWave-ML/
├── app.py                # Web UI launcher
├── cleanwave/
│   ├── app.py            # FastAPI app + pipeline wiring
│   ├── static/           # Monochrome frontend (HTML/CSS/JS)
│   ├── cli.py
│   ├── config.py
│   ├── pipeline.py
│   └── modules/
│       ├── converter.py
│       ├── isolator.py
│       ├── denoiser.py
│       ├── enhancer.py
│       ├── segmenter.py
│       └── transcriber.py
├── models/
├── config.yaml
├── main.py
├── requirements.txt
└── README.md
```

---

## Models at a glance

| Stage | Tool | Type |
|-------|------|------|
| Music removal | **Kim_Vocal_2.onnx** (MDX-Net) | neural net |
| Light cleanup | **noisereduce** | spectral (non-NN) |
| Segment enhance | **DeepFilterNet3** | neural net |
| Segmentation | **Silero VAD** | neural net |
| Transcripts | **Faster-Whisper** (`medium` default) | neural net |

Fully **local** — no cloud APIs and no local LLM for text post-processing.

---

## Dataset quality tips

1. Cleaner sources produce better datasets (studio > noisy streams, but both work).  
2. For **RVC**, natural timbre beats sterile silence — avoid maxing out enhance.  
3. For **TTS**, skim `metadata.csv` and drop bad lines if needed.  
4. Whole folders are processed in one run; VRAM is freed **after the full set**.  
5. First Whisper / DeepFilterNet run downloads weights (disk space + network).

---

## Examples

```bash
python -m cleanwave.cli -i ./raw_clips -o ./my_voice_dataset

python -m cleanwave.cli -i ./interview.mp4 -o ./dataset_interview
```

---

## License & third-party models

This project depends on third-party libraries and pretrained models (PyTorch, audio-separator, DeepFilterNet, faster-whisper, Silero VAD, and others). Respect their licenses when redistributing datasets or models.

---

<p align="center">
  <b>CleanWave-ML</b> — from chaos to clean voice.<br/>
  <sub>Local · Multilingual · RVC · TTS · Voice Cloning</sub>
</p>
