```
████████╗██╗   ██╗███████╗    ███████╗████████╗ █████╗ ██████╗ ████████╗███████╗██████╗     ███╗   ███╗ ██████╗ ████████╗ ██████╗ ██████╗     ███╗   ██╗ ██████╗ ██╗███████╗███████╗
╚══██╔══╝██║   ██║██╔════╝    ██╔════╝╚══██╔══╝██╔══██╗██╔══██╗╚══██╔══╝██╔════╝██╔══██╗    ████╗ ████║██╔═══██╗╚══██╔══╝██╔═══██╗██╔══██╗    ████╗  ██║██╔═══██╗██║██╔════╝██╔════╝
   ██║   ██║   ██║███████╗    ███████╗   ██║   ███████║██████╔╝   ██║   █████╗  ██████╔╝    ██╔████╔██║██║   ██║   ██║   ██║   ██║██████╔╝    ██╔██╗ ██║██║   ██║██║█████╗  ███████╗
   ██║   ╚██╗ ██╔╝╚════██║    ╚════██║   ██║   ██╔══██║██╔══██╗   ██║   ██╔══╝  ██╔══██╗    ██║╚██╔╝██║██║   ██║   ██║   ██║   ██║██╔══██╗    ██║╚██╗██║██║   ██║██║██╔══╝  ╚════██║
   ██║    ╚████╔╝ ███████║    ███████║   ██║   ██║  ██║██║  ██║   ██║   ███████╗██║  ██║    ██║ ╚═╝ ██║╚██████╔╝   ██║   ╚██████╔╝██║  ██║    ██║ ╚████║╚██████╔╝██║███████╗███████║
   ╚═╝     ╚═══╝  ╚══════╝    ╚══════╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═╝    ╚═╝     ╚═╝ ╚═════╝    ╚═╝    ╚═════╝ ╚═╝  ╚═╝    ╚═╝  ╚═══╝ ╚═════╝ ╚═╝╚══════╝╚══════╝
```

# TVS Starter Motor Noise Preprocessing & Analysis Pipeline

**Industrial AI Acoustic Fault Detection System**  
A production-grade Python pipeline for preprocessing, analyzing, and visualizing audio data from TVS starter motors. This system automatically detects and segments dominant noise regions, extracts acoustic features, and generates diagnostic plots — enabling data-driven quality inspection and predictive maintenance.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Pipeline Steps](#pipeline-steps)
- [Outputs](#outputs)
- [Configuration](#configuration)
- [Requirements](#requirements)
- [Dataset Organization](#dataset-organization)
- [License](#license)

---

## 🔍 Overview

This project processes raw starter motor audio recordings (WAV files) through a multi-stage pipeline:

1. **Noise reduction** via spectral gating (preserving fault signatures)
2. **Peak region detection** using a sliding window with multi-metric scoring
3. **Smart segmentation** into 5-second clips capturing dominant acoustic activity
4. **Feature extraction** (MFCCs, spectral, and temporal features)
5. **Visualization** (waveform, spectrogram, FFT, energy timeline)
6. **Quality validation** and metadata logging

The pipeline is designed for industrial environments where consistent, repeatable audio preprocessing is required for downstream machine learning and statistical analysis.

---

## ✨ Features

- **8-class classification-ready** — Supports healthy, gear, yoke, background, return, siren, abnormal, and unknown noise categories
- **Automated noise reduction** — Light-touch spectral gating removes stationary background without distorting transient fault signatures
- **Intelligent peak detection** — Combines RMS energy, spectral flux, spectral entropy, and transient density for robust segment selection
- **Comprehensive feature extraction** — 13 MFCCs, spectral centroid/bandwidth/rolloff/flatness, zero-crossing rate, dominant harmonics
- **Quality validation** — Automatic rejection of silent, clipped, or corrupted clips
- **Full visualization suite** — Custom waveform, mel spectrogram, FFT spectrum, and energy timeline plots
- **Progress tracking** — Live `tqdm` progress bars and detailed logging
- **Production-ready** — Modular architecture, error handling, typed functions, and comprehensive logging

---

## 📁 Project Structure

```
├── dataset/                    # Raw input dataset (WAV files by class)
│   ├── healthy_noise/
│   ├── gear_noise/
│   ├── yoke_noise/
│   ├── bg_noise/
│   ├── return_noise/
│   ├── siren_noise/
│   ├── abnormal_noise/
│   └── unknown_noise/
│
├── processed_dataset/          # Output: 5-second peak clips (gitignored)
├── analysis_outputs/           # Visualization plots (gitignored)
├── metadata/                   # CSV feature data (gitignored)
├── logs/                       # Processing logs (gitignored)
│
├── preprocess.py               # Audio loading & noise reduction
├── peak_detector.py            # Sliding window peak detection
├── feature_extractor.py        # Acoustic feature extraction
├── visualize.py                # Plot generation suite
├── main.py                     # Pipeline orchestrator (entry point)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Ignored files and directories
└── README.md                   # This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.8
- pip (Python package installer)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/tvs-starter-motor-noise-pipeline.git
cd tvs-starter-motor-noise-pipeline

# Install dependencies
pip install -r requirements.txt
```

### Usage

```bash
python main.py
```

The pipeline will:
1. Automatically scan all class folders under `dataset/`
2. Create output directories for processed clips, plots, metadata, and logs
3. Process every WAV file with live progress bars
4. Generate cleaned 5-second peak clips, feature CSV, and analysis plots

---

## 🔬 Pipeline Steps

### STEP 1 — Audio Loading
- Reads WAV files from class folders
- Supports mono and stereo formats (stereo → mono via channel averaging)
- Resamples to 22.05 kHz (standard for industrial acoustics)
- Preserves original loudness characteristics

### STEP 2 — Environment Noise Reduction
- **Spectral gating** via `noisereduce` library
- Automatic stationary noise profile estimation from quietest portion of signal
- Conservative parameters optimized for defect preservation:
  - `prop_decrease=0.75` (moderate noise removal)
  - `n_std_thresh=1.3` (conservative threshold)

### STEP 3 — Peak Region Detection
- **5-second sliding window** across the signal
- Combined activity score using:
  - RMS Energy (weight: 0.35)
  - Spectral Flux (weight: 0.25)
  - Spectral Entropy, inverted (weight: 0.15)
  - Transient Density (weight: 0.25)
- Selects window with highest combined activity score

### STEP 4 — Smart Segmentation
- Cuts exactly one 5-second clip per recording
- Pads with silence if recording is shorter than 5 seconds
- Saves to `processed_dataset/{class_label}/`

### STEP 5 — Feature Extraction
Per clip, calculates:
| Feature | Description |
|---------|-------------|
| **RMS Energy** | Overall loudness |
| **Zero Crossing Rate** | Signal noisiness |
| **Spectral Centroid** | Spectral "brightness" center of mass |
| **Spectral Bandwidth** | Spectral spread |
| **Spectral Rolloff** | Frequency below which 85% energy lies |
| **Spectral Flatness** | Tonal vs noise-like (0=tonal, 1=noisy) |
| **MFCCs (13)** | Mel-frequency cepstral coefficients |
| **Peak Frequency** | Dominant spectral peak |
| **Dominant Harmonics** | Top 5 spectral peaks |

### STEP 6 — Visualization
Generates per clip:
- Waveform plot
- Mel Spectrogram (dB scale)
- FFT Spectrum with peak annotation
- Energy Timeline (RMS envelope)
- 4-panel Overview figure (combined diagnostic view)

### STEP 7 — Quality Validation & Logging
Rejects clips that are:
- **Too silent** (RMS < 1e-5)
- **Heavy clipping** (>2% samples at max amplitude)
- **Corrupted** (NaN, Inf, all zeros)
- **Extremely low SNR** (< 3 dB)

All results are logged to a CSV file in `metadata/feature_metadata.csv` and timestamped logs in `logs/`.

---

## 📊 Outputs

```
processed_dataset/          ← Cleaned 5-second clips (PCM 16-bit WAV)
├── healthy_noise/          → healthy_XXX_peak5s.wav
├── gear_noise/             → gear_XXX_peak5s.wav
└── ...

analysis_outputs/           ← Diagnostic plots (PNG)
└── {class_label}/
    ├── {label}_{filename}_overview.png
    ├── {label}_{filename}_waveform.png
    ├── {label}_{filename}_mel_spec.png
    ├── {label}_{filename}_fft.png
    └── {label}_{filename}_energy.png

metadata/
└── feature_metadata.csv    ← Complete feature dataset

logs/
└── pipeline_YYYYMMDD_HHMMSS.log
```

---

## ⚙️ Configuration

Key parameters adjustable in `main.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TARGET_SR` | 22050 Hz | Target sampling rate |
| `PROP_DECREASE` | 0.75 | Noise reduction strength (0–1) |
| `N_STD_THRESH` | 1.3 | Noise threshold conservativeness |
| `PEAK_DURATION_SEC` | 5.0 | Target clip duration (seconds) |
| `MIN_RMS_THRESHOLD` | 1e-5 | Minimum RMS for validation |
| `MAX_CLIPPING_RATIO` | 0.02 | Max allowed clipped samples |
| `MIN_SNR_DB` | 3.0 dB | Minimum acceptable SNR |

---

## 🛠️ Requirements

- **Python** ≥ 3.8
- **librosa** — Audio analysis
- **noisereduce** — Spectral gating noise reduction
- **scipy** — Scientific computing
- **numpy** — Numerical operations
- **pandas** — Data handling
- **soundfile** — WAV I/O
- **matplotlib** — Plotting
- **tqdm** — Progress bars

---

## 🗂️ Dataset Organization

Place WAV files in the `dataset/` directory, organized into class subfolders:

```
dataset/
├── healthy_noise/       # Normal operating motor sounds
├── gear_noise/          # Gear-related mechanical defects
├── yoke_noise/          # Yoke assembly noise signatures
├── bg_noise/            # Pure background/environment noise
├── return_noise/        # Starter motor return stroke
├── siren_noise/         # Siren-like tonal anomalies
├── abnormal_noise/      # General abnormal defect patterns
└── unknown_noise/       # Unclassified/unexpected sounds
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

> **Built for Industrial AI Acoustic Fault Detection** — © 2026
</｜｜DSML｜｜>
<task_progress>
- [x] Analyze project structure and identify unnecessary files/folders
- [x] Delete analysis_outputs/
- [x] Delete logs/
- [x] Delete metadata/
- [x] Delete processed_dataset/
- [x] Clean up empty/unnecessary folders in dataset/ (metadata subfolder)
- [x] Clean up any __pycache__ directories
- [x] Create .gitignore for generated files
- [x] Update README.md with proper project name and description
- [ ] Initialize git and make initial commit
</task_progress>
</write_to_file>