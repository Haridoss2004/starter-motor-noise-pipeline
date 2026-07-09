"""
feature_extractor.py — Feature Analysis Module
================================================
Industrial motor sound feature extraction pipeline.

Extracts from each processed clip:
  - RMS Energy (overall & per-frame)
  - Zero Crossing Rate (ZCR)
  - Spectral Centroid
  - Spectral Bandwidth
  - Spectral Rolloff
  - MFCCs (13 coefficients)
  - Mel Spectrogram (dB)
  - Peak Frequency (dominant spectral peak)
  - Dominant Harmonics (top N spectral peaks)
  - Spectral Flatness (tonal vs noise-like)

All features are returned in a structured dictionary for downstream
CSV logging and analysis.
"""

import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_MFCC = 13                       # Number of MFCC coefficients
N_FFT = 2048                       # FFT size
HOP_LENGTH = 512                   # Frame hop length
N_MELS = 128                       # Number of mel bands
F_MIN = 0                          # Min frequency for mel filterbank
F_MAX = None                       # Max frequency (None = sr/2)
TOP_HARMONICS = 5                  # Number of dominant harmonics to report


# ---------------------------------------------------------------------------
# Feature Extraction — Single Clip
# ---------------------------------------------------------------------------
def extract_features(audio: np.ndarray, sr: int) -> dict:
    """
    Compute all acoustic/spectral features for a given audio clip.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal (float32, [-1.0, 1.0]).
    sr : int
        Sampling rate.

    Returns
    -------
    features : dict
        Dictionary with all extracted features (scalars + arrays).
    """
    if len(audio) == 0:
        logger.warning("  ⚠ Empty audio — returning default features")
        return _default_features()

    # Guard: ensure minimal length for STFT
    if len(audio) < N_FFT:
        logger.warning("  ⚠ Audio too short (%d samples), padding", len(audio))
        audio = np.pad(audio, (0, N_FFT - len(audio)), mode="constant")

    n_fft = min(N_FFT, len(audio))

    # -------------------------------------------------------------------
    # Time-domain features
    # -------------------------------------------------------------------
    rms_per_frame = librosa.feature.rms(y=audio, frame_length=n_fft,
                                        hop_length=HOP_LENGTH)[0]
    rms_overall = float(np.sqrt(np.mean(audio ** 2)))

    zcr_per_frame = librosa.feature.zero_crossing_rate(
        y=audio, frame_length=n_fft, hop_length=HOP_LENGTH)[0]
    zcr_mean = float(np.mean(zcr_per_frame))

    # -------------------------------------------------------------------
    # Spectral features
    # -------------------------------------------------------------------
    # Spectral centroid
    spectral_centroids = librosa.feature.spectral_centroid(
        y=audio, sr=sr, n_fft=n_fft, hop_length=HOP_LENGTH)[0]
    spectral_centroid_mean = float(np.mean(spectral_centroids))

    # Spectral bandwidth
    spectral_bandwidths = librosa.feature.spectral_bandwidth(
        y=audio, sr=sr, n_fft=n_fft, hop_length=HOP_LENGTH)[0]
    spectral_bandwidth_mean = float(np.mean(spectral_bandwidths))

    # Spectral rolloff (85% energy threshold)
    rolloffs = librosa.feature.spectral_rolloff(
        y=audio, sr=sr, roll_percent=0.85,
        n_fft=n_fft, hop_length=HOP_LENGTH)[0]
    spectral_rolloff_mean = float(np.mean(rolloffs))

    # Spectral flatness (tonality measure: 0 = tonal, 1 = noise-like)
    flatness_per_frame = librosa.feature.spectral_flatness(
        y=audio, n_fft=n_fft, hop_length=HOP_LENGTH)[0]
    spectral_flatness_mean = float(np.mean(flatness_per_frame))

    # -------------------------------------------------------------------
    # MFCCs
    # -------------------------------------------------------------------
    mfccs = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=N_MFCC,
        n_fft=n_fft, hop_length=HOP_LENGTH, n_mels=N_MELS,
        fmin=F_MIN, fmax=F_MAX,
    )
    # Return mean MFCCs across time
    mfccs_mean = mfccs.mean(axis=1).tolist()

    # -------------------------------------------------------------------
    # Mel spectrogram (dB scale)
    # -------------------------------------------------------------------
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft,
        hop_length=HOP_LENGTH, n_mels=N_MELS,
        fmin=F_MIN, fmax=F_MAX,
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # -------------------------------------------------------------------
    # Peak Frequency & Dominant Harmonics
    # -------------------------------------------------------------------
    # Compute averaged magnitude spectrum across time
    stft = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=HOP_LENGTH))
    magnitude_avg = np.mean(stft, axis=1)

    # Frequency bins
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Global peak frequency
    peak_bin = int(np.argmax(magnitude_avg))
    peak_frequency = float(freqs[peak_bin])

    # Dominant harmonics: find top N peaks (prominent spectral peaks)
    # Use scipy find_peaks for robust peak detection
    from scipy.signal import find_peaks
    peaks, properties = find_peaks(magnitude_avg, height=np.max(magnitude_avg) * 0.1,
                                   distance=5)
    if len(peaks) > 0:
        # Sort by height descending
        sorted_peak_idxs = np.argsort(properties["peak_heights"])[::-1][:TOP_HARMONICS]
        dominant_harmonics = [
            {
                "frequency": float(freqs[peaks[idx]]),
                "magnitude": float(properties["peak_heights"][idx]),
            }
            for idx in sorted_peak_idxs
        ]
    else:
        # Fallback: just take top magnitude bins
        top_bins = np.argsort(magnitude_avg)[::-1][:TOP_HARMONICS]
        dominant_harmonics = [
            {
                "frequency": float(freqs[b]),
                "magnitude": float(magnitude_avg[b]),
            }
            for b in top_bins
        ]

    # -------------------------------------------------------------------
    # Aggregate
    # -------------------------------------------------------------------
    features = {
        "rms_overall": rms_overall,
        "rms_mean_per_frame": float(np.mean(rms_per_frame)),
        "rms_std_per_frame": float(np.std(rms_per_frame)),
        "zcr_mean": zcr_mean,
        "zcr_std": float(np.std(zcr_per_frame)),
        "spectral_centroid_hz": spectral_centroid_mean,
        "spectral_bandwidth_hz": spectral_bandwidth_mean,
        "spectral_rolloff_hz": spectral_rolloff_mean,
        "spectral_flatness": spectral_flatness_mean,
        "peak_frequency_hz": peak_frequency,
        "dominant_harmonics": dominant_harmonics,
        "mfccs": mfccs_mean,
        "mel_spectrogram_db": mel_spec_db,          # 2D array
        "spectral_centroids": spectral_centroids,     # per-frame
        "rms_per_frame": rms_per_frame,               # per-frame
        "frame_times": librosa.frames_to_time(
            np.arange(len(rms_per_frame)),
            sr=sr, hop_length=HOP_LENGTH,
        ).tolist(),
    }

    return features


# ---------------------------------------------------------------------------
# Feature Extraction — Multiple Clips
# ---------------------------------------------------------------------------
def batch_extract_features(audio_list: list, sr_list: list,
                           filenames: list = None) -> list:
    """
    Extract features from a list of audio clips.

    Parameters
    ----------
    audio_list : list[np.ndarray]
        List of mono audio signals.
    sr_list : list[int]
        Sampling rates corresponding to each clip.
    filenames : list[str], optional
        Filename labels for each clip.

    Returns
    -------
    all_features : list[dict]
        List of feature dictionaries.
    """
    all_features = []
    for i, (audio, sr) in enumerate(zip(audio_list, sr_list)):
        label = filenames[i] if filenames else f"clip_{i:04d}"
        try:
            feats = extract_features(audio, sr)
            feats["filename"] = label
            all_features.append(feats)
        except Exception as exc:
            logger.error("  ✗ Feature extraction failed for %s: %s", label, exc)
            all_features.append(_default_features(label))

    return all_features


# ---------------------------------------------------------------------------
# Feature Summary for CSV (flattened)
# ---------------------------------------------------------------------------
def features_to_flat_dict(features: dict, prefix: str = "") -> dict:
    """
    Convert nested features dict to a flat dict suitable for CSV export.

    Parameters
    ----------
    features : dict
        Output from `extract_features`.
    prefix : str
        Optional prefix for keys.

    Returns
    -------
    flat : dict
        Keys are flattened (e.g. "mfcc_0", "mfcc_1", ...).
    """
    flat = {}

    # Scalar fields to include (skip arrays and lists of dicts)
    scalar_keys = [
        "rms_overall", "rms_mean_per_frame", "rms_std_per_frame",
        "zcr_mean", "zcr_std",
        "spectral_centroid_hz", "spectral_bandwidth_hz",
        "spectral_rolloff_hz", "spectral_flatness",
        "peak_frequency_hz",
    ]

    for key in scalar_keys:
        val = features.get(key, None)
        if val is not None:
            flat[f"{prefix}{key}"] = val
        else:
            flat[f"{prefix}{key}"] = ""

    # MFCCs (list of 13)
    mfccs = features.get("mfccs", [])
    for i, val in enumerate(mfccs):
        flat[f"{prefix}mfcc_{i}"] = val if val is not None else ""

    # Dominant harmonics (list of dicts)
    harmonics = features.get("dominant_harmonics", [])
    for i, h in enumerate(harmonics):
        flat[f"{prefix}harmonic_{i}_freq_hz"] = h.get("frequency", "")
        flat[f"{prefix}harmonic_{i}_mag"] = h.get("magnitude", "")

    # File path info if present
    if "filename" in features:
        flat[f"{prefix}filename"] = features["filename"]

    return flat


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
def _default_features(label: str = "unknown") -> dict:
    """Return safe default feature dict for failed extractions."""
    return {
        "filename": label,
        "rms_overall": 0.0,
        "rms_mean_per_frame": 0.0,
        "rms_std_per_frame": 0.0,
        "zcr_mean": 0.0,
        "zcr_std": 0.0,
        "spectral_centroid_hz": 0.0,
        "spectral_bandwidth_hz": 0.0,
        "spectral_rolloff_hz": 0.0,
        "spectral_flatness": 1.0,
        "peak_frequency_hz": 0.0,
        "dominant_harmonics": [],
        "mfccs": [0.0] * N_MFCC,
        "mel_spectrogram_db": np.zeros((N_MELS, 1)),
        "spectral_centroids": np.zeros(1),
        "rms_per_frame": np.zeros(1),
        "frame_times": [0.0],
    }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Synthetic test
    sr = 22050
    t = np.linspace(0, 3, 3 * sr, endpoint=False)
    # Pure tone + harmonics
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    audio += 0.25 * np.sin(2 * np.pi * 880 * t)
    audio += 0.125 * np.sin(2 * np.pi * 1320 * t)
    audio += 0.05 * np.random.randn(len(t))

    features = extract_features(audio, sr)
    flat = features_to_flat_dict(features)

    print("=== Scalar Features ===")
    for k, v in flat.items():
        if isinstance(v, (int, float)):
            print(f"  {k}: {v:.4f}")
    print(f"\n  MFCCs: {[f'{v:.3f}' for v in features['mfccs']]}")
    print(f"  Dominant harmonics: {features['dominant_harmonics']}")
    print(f"  Mel spec shape: {features['mel_spectrogram_db'].shape}")