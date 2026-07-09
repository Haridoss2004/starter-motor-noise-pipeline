"""
peak_detector.py — Peak Noise Region Detection Module
======================================================
Industrial motor sound peak detection using sliding window analysis.

Detection Strategy (sliding window):
  1. Compute RMS energy envelope over short frames.
  2. Compute spectral flux (rate of spectral change).
  3. Compute spectral entropy (randomness measure).
  4. Compute transient density (onset strength).
  5. Combine into a single activity score per frame.
  6. Slide a 5-second window across the signal and accumulate scores.
  7. Select the window with the highest combined activity score.

This captures the most diagnostically relevant segment containing
dominant fault signatures / noise patterns.
"""

import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FRAME_LENGTH = 2048          # samples per FFT frame
HOP_LENGTH = 512             # frame step (high temporal resolution)
PEAK_DURATION_SEC = 5.0      # target clip duration
RMS_WEIGHT = 0.35            # weight for RMS energy score
FLUX_WEIGHT = 0.25           # weight for spectral flux
ENTROPY_WEIGHT = 0.15        # weight for spectral entropy (inverted)
TRANSIENT_WEIGHT = 0.25      # weight for transient density


# ---------------------------------------------------------------------------
# Helper: frame index ↔ sample index (centre-aligned)
# ---------------------------------------------------------------------------
def _frame_to_sample(frame_idx: int, hop_length: int = HOP_LENGTH) -> int:
    """Convert frame index to approximate sample index."""
    return frame_idx * hop_length


# ---------------------------------------------------------------------------
# Score Components
# ---------------------------------------------------------------------------
def _compute_rms_score(audio: np.ndarray,
                       frame_length: int = FRAME_LENGTH,
                       hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Frame-wise RMS energy, normalised to [0, 1].

    Returns
    -------
    rms_score : np.ndarray (n_frames,)
    """
    rms = librosa.feature.rms(y=audio, frame_length=frame_length,
                              hop_length=hop_length)[0]

    # Avoid division by zero
    max_rms = np.max(rms)
    if max_rms > 0:
        rms_norm = rms / max_rms
    else:
        rms_norm = np.zeros_like(rms)

    return rms_norm


def _compute_spectral_flux(audio: np.ndarray, sr: int,
                           frame_length: int = FRAME_LENGTH,
                           hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Spectral flux (L2 norm of spectral magnitude differences).
    High flux → rapid changes → potentially fault transients.

    Returns
    -------
    flux_score : np.ndarray (n_frames,)
    """
    # Compute STFT magnitude
    D = np.abs(librosa.stft(audio, n_fft=frame_length, hop_length=hop_length))
    # L2 norm of difference between successive frames
    diff = np.diff(D, axis=1)
    flux = np.sqrt(np.sum(diff ** 2, axis=0))

    # Pad first frame (flux=0 for frame 0)
    flux = np.concatenate([[0.0], flux])

    # Normalise
    max_flux = np.max(flux)
    if max_flux > 0:
        flux_norm = flux / max_flux
    else:
        flux_norm = np.zeros_like(flux)

    return flux_norm


def _compute_spectral_entropy(audio: np.ndarray, sr: int,
                              frame_length: int = FRAME_LENGTH,
                              hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Normalised spectral entropy per frame.
    Low entropy → tonal / harmonic (desirable for industrial sound).
    We invert the score so that low entropy → high score.

    Returns
    -------
    entropy_score : np.ndarray (n_frames,)  Score ∈ [0, 1], higher = less random
    """
    D = np.abs(librosa.stft(audio, n_fft=frame_length, hop_length=hop_length))
    # Normalise to probability distribution per frame
    D_sum = np.sum(D, axis=0, keepdims=True)
    D_sum = np.where(D_sum == 0, 1e-12, D_sum)   # avoid divide-by-zero
    prob = D / D_sum

    # Shannon entropy per frame
    entropy = -np.sum(prob * np.log2(prob + 1e-12), axis=0)
    # Normalise by theoretical max (log2 of number of bins)
    n_bins = D.shape[0]
    max_entropy = np.log2(n_bins)
    if max_entropy > 0:
        entropy_norm = entropy / max_entropy   # 0 (tonal) → 1 (noise-like)
    else:
        entropy_norm = np.zeros_like(entropy)

    # Invert: low entropy (tonal) → high score
    entropy_score = 1.0 - entropy_norm

    return entropy_score


def _compute_transient_density(audio: np.ndarray, sr: int,
                               frame_length: int = FRAME_LENGTH,
                               hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Onset strength envelope → transient density estimate.
    Dense, strong onsets indicate percussive fault activity.

    Returns
    -------
    transient_score : np.ndarray (n_frames,)  Score ∈ [0, 1]
    """
    onset_env = librosa.onset.onset_strength(
        y=audio, sr=sr,
        hop_length=hop_length,
        aggregate=np.median,
    )

    # Normalise
    max_onset = np.max(onset_env)
    if max_onset > 0:
        onset_norm = onset_env / max_onset
    else:
        onset_norm = np.zeros_like(onset_env)

    # Resample onset strength to match frame count (may differ slightly)
    n_frames_expected = (len(audio) + hop_length - 1) // hop_length
    if len(onset_norm) != n_frames_expected:
        from scipy.interpolate import interp1d
        x_old = np.linspace(0, 1, len(onset_norm))
        x_new = np.linspace(0, 1, n_frames_expected)
        f_interp = interp1d(x_old, onset_norm, kind="linear",
                            bounds_error=False, fill_value=0.0)
        onset_norm = f_interp(x_new)

    return onset_norm


# ---------------------------------------------------------------------------
# Combined Activity Score
# ---------------------------------------------------------------------------
def compute_activity_score(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Combine RMS, spectral flux, inverse entropy, and transient density
    into a single per-frame activity score.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.

    Returns
    -------
    score : np.ndarray (n_frames,)
        Combined activity score ∈ [0, 1].
    """
    rms = _compute_rms_score(audio)
    flux = _compute_spectral_flux(audio, sr)
    entropy = _compute_spectral_entropy(audio, sr)
    transients = _compute_transient_density(audio, sr)

    # Ensure consistent length
    min_len = min(len(rms), len(flux), len(entropy), len(transients))
    rms = rms[:min_len]
    flux = flux[:min_len]
    entropy = entropy[:min_len]
    transients = transients[:min_len]

    score = (
        RMS_WEIGHT * rms +
        FLUX_WEIGHT * flux +
        ENTROPY_WEIGHT * entropy +
        TRANSIENT_WEIGHT * transients
    )

    # Final normalisation to [0, 1]
    max_score = np.max(score)
    if max_score > 0:
        score = score / max_score

    return score


# ---------------------------------------------------------------------------
# Peak Region Detection (Sliding 5-second Window)
# ---------------------------------------------------------------------------
def detect_peak_region(audio: np.ndarray, sr: int,
                       duration_sec: float = PEAK_DURATION_SEC) -> dict:
    """
    Find the most active `duration_sec`-long region in the audio.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    duration_sec : float
        Target window duration in seconds.

    Returns
    -------
    result : dict with keys:
        - "start_sample" : int   Start sample of the peak region
        - "end_sample"   : int   End sample (exclusive)
        - "start_time"   : float Start time in seconds
        - "end_time"     : float End time in seconds
        - "peak_score"   : float Normalised peak activity score
        - "is_short"     : bool  True if audio is shorter than target duration
    """
    total_samples = len(audio)
    total_duration = total_samples / sr

    # Rule: if audio is shorter than target, return whole signal
    if total_duration <= duration_sec:
        logger.info("  ℹ Audio too short (%.2f s ≤ %.2f s), using full signal",
                    total_duration, duration_sec)
        return {
            "start_sample": 0,
            "end_sample": total_samples,
            "start_time": 0.0,
            "end_time": total_duration,
            "peak_score": 1.0,      # assume best since it's all we have
            "is_short": True,
        }

    # Compute frame-wise activity score
    score = compute_activity_score(audio, sr)
    hop_length = HOP_LENGTH
    n_frames = len(score)

    # Number of frames that correspond to `duration_sec`
    window_frames = int(duration_sec * sr / hop_length)
    if window_frames < 1:
        window_frames = 1

    # Sliding window: find max accumulated score
    max_acc = -1.0
    best_start_frame = 0

    for i in range(n_frames - window_frames + 1):
        acc = np.sum(score[i:i + window_frames])
        if acc > max_acc:
            max_acc = acc
            best_start_frame = i

    # Convert to sample indices
    start_sample = _frame_to_sample(best_start_frame, hop_length)
    end_sample = start_sample + int(duration_sec * sr)
    end_sample = min(end_sample, total_samples)

    logger.info("  Peak region: [%.2f s → %.2f s] (score=%.4f)",
                start_sample / sr, end_sample / sr, max_acc)

    return {
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "start_time": round(start_sample / sr, 3),
        "end_time": round(end_sample / sr, 3),
        "peak_score": round(float(max_acc), 4),
        "is_short": False,
    }


# ---------------------------------------------------------------------------
# Extract Peak Segment
# ---------------------------------------------------------------------------
def extract_peak_segment(audio: np.ndarray, sr: int,
                         duration_sec: float = PEAK_DURATION_SEC,
                         pad_silence: bool = True) -> tuple:
    """
    Detect & extract the most active segment.

    Parameters
    ----------
    audio : np.ndarray
        Input mono audio.
    sr : int
        Sampling rate.
    duration_sec : float
        Target segment length in seconds.
    pad_silence : bool
        If True and audio is shorter than duration_sec, pad with zeros.

    Returns
    -------
    segment : np.ndarray
        Extracted (and possibly padded) segment.
    peak_info : dict
        Detection metadata.
    """
    peak_info = detect_peak_region(audio, sr, duration_sec)

    segment = audio[peak_info["start_sample"]:peak_info["end_sample"]]

    # Pad with silence if too short
    target_samples = int(duration_sec * sr)
    if len(segment) < target_samples and pad_silence:
        pad_len = target_samples - len(segment)
        segment = np.pad(segment, (0, pad_len), mode="constant",
                         constant_values=0.0)
        logger.info("  → Padded with %d samples of silence", pad_len)

    return segment, peak_info


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Test with a synthetic signal
    sr = 22050
    t = np.linspace(0, 10, 10 * sr, endpoint=False)
    # 5-second burst in the middle
    audio = 0.01 * np.random.randn(len(t))
    burst_start = int(2.5 * sr)
    burst_end = int(7.5 * sr)
    audio[burst_start:burst_end] += 0.5 * np.sin(2 * np.pi * 440 * t[burst_start:burst_end])
    audio[burst_start:burst_end] += 0.3 * np.random.randn(burst_end - burst_start)

    segment, info = extract_peak_segment(audio, sr)
    print(f"Peak info: {info}")
    print(f"Segment length: {len(segment)} samples ({len(segment)/sr:.2f} s)")