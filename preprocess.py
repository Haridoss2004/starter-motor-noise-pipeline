"""
preprocess.py — Audio Loading & Environment Noise Reduction Module
===================================================================
Industrial motor sound preprocessing pipeline.
- Loads WAV files (mono/stereo)
- Converts stereo to mono
- Applies spectral gating noise reduction (light-touch)
- Preserves transient fault spikes and harmonic content
- Saves denoised WAV files with original loudness preserved
"""

import os
import warnings
import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
from scipy import signal as scipy_signal
import logging

# Suppress non-critical warnings for cleaner logs
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TARGET_SR = 22050          # Standard sampling rate for industrial acoustics
DENOISED_SUFFIX = "_denoised.wav"


# ---------------------------------------------------------------------------
# Audio Loader
# ---------------------------------------------------------------------------
def load_audio(file_path: str, target_sr: int = TARGET_SR) -> tuple:
    """
    Load WAV file. Stereo → mono conversion via channel averaging.
    
    Parameters
    ----------
    file_path : str
        Path to input WAV file.
    target_sr : int
        Target sampling rate for resampling.

    Returns
    -------
    audio : np.ndarray
        Mono audio signal (float32, range [-1.0, 1.0]).
    sr : int
        Actual sampling rate after loading.
    """
    try:
        # Load at native sampling rate first
        audio, sr = librosa.load(file_path, sr=None, mono=False)
    except Exception as exc:
        logger.error("Failed to load %s: %s", file_path, exc)
        raise

    # Handle multi-channel → mono via averaging
    if audio.ndim > 1:
        logger.info("  → Converting stereo (%d channels) to mono via averaging", audio.shape[0])
        audio = np.mean(audio, axis=0)

    # Resample if needed
    if sr != target_sr:
        logger.info("  → Resampling from %d Hz to %d Hz", sr, target_sr)
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Ensure float32 for downstream processing
    audio = audio.astype(np.float32)

    # Guard against silent/corrupted files
    if np.max(np.abs(audio)) < 1e-12:
        logger.warning("  ⚠ Silence or near-silence detected in %s", file_path)

    return audio, sr


# ---------------------------------------------------------------------------
# Stationary Noise Profile Estimation
# ---------------------------------------------------------------------------
def _estimate_noise_profile(audio: np.ndarray, sr: int,
                            noise_fraction: float = 0.05) -> np.ndarray:
    """
    Automatically estimate stationary background noise from the quietest
    portion of the signal.

    Strategy: take the first `noise_fraction` portion OR the segment with
    lowest RMS energy (whichever better represents stationary noise).

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    noise_fraction : float
        Fraction of the total signal length to use for noise estimation.

    Returns
    -------
    noise_sample : np.ndarray
        Estimated stationary noise segment.
    """
    n = len(audio)
    frame_len = int(0.025 * sr)    # 25 ms frame
    hop_len = int(0.010 * sr)      # 10 ms hop

    # Compute frame-wise RMS energy
    rms_frames = librosa.feature.rms(y=audio, frame_length=frame_len,
                                     hop_length=hop_len)[0]

    # Locate the frame window with lowest mean RMS
    window_size = max(1, int(noise_fraction * len(rms_frames)))
    if window_size >= len(rms_frames):
        window_size = len(rms_frames) // 2

    min_rms = float("inf")
    best_start = 0
    for i in range(len(rms_frames) - window_size + 1):
        window_avg = np.mean(rms_frames[i:i + window_size])
        if window_avg < min_rms:
            min_rms = window_avg
            best_start = i

    # Map frame index back to sample index
    start_sample = best_start * hop_len
    end_sample = start_sample + int(noise_fraction * len(audio))
    end_sample = min(end_sample, len(audio))

    noise_sample = audio[start_sample:end_sample]

    if len(noise_sample) < sr:  # Minimum 1 second
        noise_sample = audio[:int(noise_fraction * len(audio))]

    return noise_sample


# ---------------------------------------------------------------------------
# Light-Touch Spectral Gating Denoiser
# ---------------------------------------------------------------------------
def reduce_environment_noise(audio: np.ndarray, sr: int,
                             stationary: bool = True,
                             prop_decrease: float = 0.8,
                             n_std_thresh: float = 1.2) -> np.ndarray:
    """
    Apply non-aggressive spectral gating noise reduction.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    stationary : bool
        If True, estimate noise from stationary portions.  
        If False, use non-stationary (continuous) noise reduction.
    prop_decrease : float
        Proportion of noise to remove (0.0–1.0).  
        **0.8 keeps ~80% of noise removed while preserving transients.**
    n_std_thresh : float
        Number of standard deviations for noise threshold.  
        Lower = more aggressive; higher = more conservative.

    Returns
    -------
    denoised : np.ndarray
        Noise-reduced audio (same length, same dtype).
    """
    if stationary:
        # Automatic stationary noise estimation
        noise_clip = _estimate_noise_profile(audio, sr, noise_fraction=0.05)
    else:
        noise_clip = None   # Let noisereduce use continuous profiling

    try:
        # noisereduce >= 3.0 removed use_tensorflow parameter
        denoised = nr.reduce_noise(
            y=audio,
            sr=sr,
            y_noise=noise_clip,
            prop_decrease=prop_decrease,
            n_std_thresh_stationary=n_std_thresh,
            stationary=stationary,
        )
    except Exception as exc:
        logger.warning("  ⚠ Noise reduction failed (%s), returning original", exc)
        return audio

    # Clip to prevent overshoot (but keep original perceptual loudness)
    denoised = np.clip(denoised, -1.0, 1.0)

    return denoised.astype(np.float32)


# ---------------------------------------------------------------------------
# Denoise & Save Pipeline
# ---------------------------------------------------------------------------
def denoise_and_save(input_path: str, output_path: str,
                     target_sr: int = TARGET_SR,
                     prop_decrease: float = 0.8,
                     n_std_thresh: float = 1.2) -> dict:
    """
    Complete denoising pipeline for a single file.

    Parameters
    ----------
    input_path : str
        Source WAV path.
    output_path : str
        Destination for denoised WAV.
    target_sr : int
        Target sampling rate.
    prop_decrease : float
        Noise reduction strength (0.0–1.0).
    n_std_thresh : float
        Noise threshold conservativeness.

    Returns
    -------
    info : dict
        Metadata about the processed file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Step 1: Load
    audio, sr = load_audio(input_path, target_sr)

    info = {
        "original_path": input_path,
        "denoised_path": output_path,
        "duration_sec": len(audio) / sr,
        "sample_rate": sr,
        "original_samples": len(audio),
    }

    # Step 2: Denoise (light-touch)
    logger.info("  Applying spectral gating denoising (prop_decrease=%.2f, n_std=%.2f)",
                prop_decrease, n_std_thresh)

    denoised = reduce_environment_noise(
        audio, sr,
        stationary=True,
        prop_decrease=prop_decrease,
        n_std_thresh=n_std_thresh,
    )

    # Step 3: Save as high-quality WAV (PCM 16-bit)
    sf.write(output_path, denoised, sr, subtype="PCM_16")
    logger.info("  ✓ Saved denoised → %s", output_path)

    info["denoised_samples"] = len(denoised)
    info["denoised_shape"] = denoised.shape

    return info


# ---------------------------------------------------------------------------
# Convenience: Batch Process
# ---------------------------------------------------------------------------
def batch_denoise(input_dir: str, output_dir: str, **kwargs) -> list:
    """
    Process all WAV files in a directory and save denoised versions.

    Parameters
    ----------
    input_dir : str
        Source directory containing WAV files.
    output_dir : str
        Destination directory for denoised files.
    **kwargs
        Additional arguments passed to `denoise_and_save`.

    Returns
    -------
    results : list[dict]
        List of processing info dicts.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith(".wav"):
            continue

        in_path = os.path.join(input_dir, fname)
        base, _ = os.path.splitext(fname)
        out_fname = f"{base}{DENOISED_SUFFIX}"
        out_path = os.path.join(output_dir, out_fname)

        try:
            info = denoise_and_save(in_path, out_path, **kwargs)
            results.append(info)
        except Exception as exc:
            logger.error("  ✗ Failed %s: %s", fname, exc)

    return results


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    # Example usage
    results = batch_denoise(
        input_dir="dataset/healthy_noise",
        output_dir="processed_dataset/healthy_noise",
    )
    print(f"Processed {len(results)} files.")