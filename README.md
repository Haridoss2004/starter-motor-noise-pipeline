# 🔊 Starter Motor Noise Preprocessing & Analysis Pipeline

> An Industrial AI pipeline for preprocessing, segmenting, analyzing, and visualizing starter motor acoustic signals for fault diagnosis and predictive maintenance.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success.svg)

---

# Overview

This project provides an end-to-end preprocessing pipeline for starter motor acoustic recordings.

The system automatically:

- Removes environmental noise
- Detects the dominant acoustic event
- Extracts a fixed 5-second fault segment
- Computes acoustic features
- Generates diagnostic visualizations
- Produces metadata for AI model training

The pipeline is designed for industrial quality inspection and predictive maintenance applications.

---

# Features

- Multi-class dataset support (8 classes)
- Automatic spectral noise reduction
- Intelligent peak region detection
- Fixed-length smart segmentation
- Rich acoustic feature extraction
- Automated quality validation
- Diagnostic visualization generation
- CSV metadata generation
- Modular and production-ready architecture

---

# Supported Classes

| Class | Description |
|--------|-------------|
| Healthy | Normal starter motor |
| Gear | Gear-related faults |
| Yoke | Yoke assembly defects |
| Background | Environmental noise |
| Return | Return mechanism sound |
| Siren | Tonal abnormality |
| Abnormal | Unknown abnormal behavior |
| Unknown | Unclassified recordings |

---

# Project Structure

```text
Starter_Motor_Pipeline/
│
├── dataset/
│   ├── healthy_noise/
│   ├── gear_noise/
│   ├── yoke_noise/
│   ├── bg_noise/
│   ├── return_noise/
│   ├── siren_noise/
│   ├── abnormal_noise/
│   └── unknown_noise/
│
├── processed_dataset/
├── analysis_outputs/
├── metadata/
├── logs/
│
├── preprocess.py
├── peak_detector.py
├── feature_extractor.py
├── visualize.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Processing Pipeline

```
Raw Audio (.wav)
        │
        ▼
Noise Reduction
        │
        ▼
Peak Detection
        │
        ▼
5 Second Segmentation
        │
        ▼
Feature Extraction
        │
        ▼
Quality Validation
        │
        ▼
Visualization
        │
        ▼
CSV Metadata
```

---

# Pipeline Stages

## 1. Audio Loading

- Reads WAV files
- Converts stereo to mono
- Resamples to 22.05 kHz
- Preserves original signal amplitude

---

## 2. Noise Reduction

Uses spectral gating to suppress stationary environmental noise while preserving transient fault signatures.

Parameters:

- prop_decrease = 0.75
- n_std_thresh = 1.3

---

## 3. Peak Detection

A sliding 5-second window searches for the most informative acoustic region.

Activity score combines:

- RMS Energy
- Spectral Flux
- Spectral Entropy
- Transient Density

---

## 4. Smart Segmentation

Extracts one dominant 5-second clip from every recording.

Short recordings are automatically padded.

---

## 5. Feature Extraction

Features include:

### Time Domain

- RMS Energy
- Zero Crossing Rate

### Frequency Domain

- Spectral Centroid
- Spectral Bandwidth
- Spectral Rolloff
- Spectral Flatness
- Peak Frequency
- Dominant Harmonics

### Cepstral Features

- 13 MFCC coefficients

---

## 6. Visualization

Automatically generates

- Waveform
- Mel Spectrogram
- FFT Spectrum
- RMS Energy Timeline
- Combined Diagnostic Overview

---

## 7. Validation

Rejects recordings that are

- Silent
- Clipped
- Corrupted
- Extremely noisy

---

# Outputs

```text
processed_dataset/
│
├── healthy_noise/
├── gear_noise/
├── ...

analysis_outputs/
│
├── waveform.png
├── spectrogram.png
├── fft.png
├── energy.png
└── overview.png

metadata/
│
└── feature_metadata.csv

logs/
│
└── pipeline.log
```

---

# Configuration

| Parameter | Default |
|-----------|---------|
| Target Sample Rate | 22050 Hz |
| Clip Length | 5 seconds |
| Noise Reduction | 0.75 |
| Threshold | 1.3 |
| Minimum RMS | 1e-5 |
| Maximum Clipping | 2% |
| Minimum SNR | 3 dB |

---

# Installation

Clone the repository

```bash
git clone https://github.com/Haridoss2004/starter-motor-noise-pipeline.git
```

Go into the project

```bash
cd starter-motor-noise-pipeline
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Run

```bash
python main.py
```

---

# Requirements

- Python 3.8+
- librosa
- numpy
- scipy
- pandas
- matplotlib
- soundfile
- tqdm
- noisereduce

Install everything using

```bash
pip install -r requirements.txt
```

---

# Dataset Format

```text
dataset/
│
├── healthy_noise/
├── gear_noise/
├── yoke_noise/
├── bg_noise/
├── return_noise/
├── siren_noise/
├── abnormal_noise/
└── unknown_noise/
```

Each folder should contain WAV recordings belonging to its respective class.

---

# Applications

- Predictive Maintenance
- Industrial Quality Inspection
- Starter Motor Fault Diagnosis
- AI Acoustic Monitoring
- Machine Learning Dataset Preparation
- Condition Monitoring

---

# Future Improvements

- Deep Learning Integration
- Real-time Streaming Analysis
- Automatic Fault Classification
- Dashboard Visualization
- Edge Device Deployment
- REST API Support

---

# License

Licensed under the MIT License.

---

# Author

**Haridoss P**

Electrical & Electronics Engineer

Industrial AI • Machine Learning • Signal Processing • Embedded Systems

---

⭐ If you found this project useful, consider giving it a star.
