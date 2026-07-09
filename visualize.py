"""
visualize.py — Visualization Module
=====================================
Industrial motor sound analysis visualization suite.

Generates for each processed clip:
  1. Waveform plot (amplitude vs time)
  2. Mel spectrogram (frequency vs time, dB scale)
  3. FFT spectrum (magnitude vs frequency with peak annotation)
  4. Energy timeline (RMS energy envelope)
  5. Combined multi-panel overview figure

All plots are saved to `analysis_outputs/` organised by class.
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")                 # Non-interactive backend for batch processing
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DPI = 150                             # Figure resolution
FIG_SIZE_LARGE = (16, 10)             # Multi-panel figure size
FIG_SIZE_SINGLE = (12, 4)             # Single-panel figure size
CMAP_SPEC = "magma"                   # Colormap for spectrograms
SAVE_FORMAT = "png"                   # Image format


# ---------------------------------------------------------------------------
# Plotting Utilities
# ---------------------------------------------------------------------------
def _ensure_dir(dir_path: str) -> str:
    """Create directory if missing; return path."""
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def _sanitise_filename(name: str) -> str:
    """Replace problematic characters for filenames."""
    return name.replace(".wav", "").replace(" ", "_").replace("/", "_")


# ---------------------------------------------------------------------------
# Individual Plots
# ---------------------------------------------------------------------------
def plot_waveform(audio: np.ndarray, sr: int, title: str = "Waveform",
                  save_path: str = None) -> plt.Figure:
    """
    Plot time-domain waveform.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    title : str
        Plot title.
    save_path : str, optional
        If provided, save figure to this path.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    time = np.linspace(0, len(audio) / sr, num=len(audio))

    ax.plot(time, audio, color="steelblue", linewidth=0.6, alpha=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.set_xlim([0, len(audio) / sr])
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        logger.info("  ✓ Waveform saved → %s", save_path)
    plt.close(fig)
    return fig


def plot_mel_spectrogram(audio: np.ndarray, sr: int,
                         title: str = "Mel Spectrogram (dB)",
                         save_path: str = None) -> plt.Figure:
    """
    Plot mel-scaled spectrogram in dB scale.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    title : str
        Plot title.
    save_path : str, optional
        If provided, save figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128,
                                              n_fft=2048, hop_length=512)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    img = librosa.display.specshow(
        mel_db, sr=sr, x_axis="time", y_axis="mel",
        hop_length=512, cmap=CMAP_SPEC, ax=ax,
    )
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        logger.info("  ✓ Mel spectrogram saved → %s", save_path)
    plt.close(fig)
    return fig


def plot_fft_spectrum(audio: np.ndarray, sr: int,
                      title: str = "FFT Spectrum",
                      save_path: str = None,
                      peak_freq: float = None) -> plt.Figure:
    """
    Plot magnitude FFT spectrum with optional peak annotation.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    title : str
        Plot title.
    save_path : str, optional
        If provided, save figure.
    peak_freq : float, optional
        If provided, annotate the peak frequency.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    # Compute FFT
    n_fft = min(2048, len(audio))
    fft = np.fft.rfft(audio * np.hanning(len(audio)))
    magnitude = np.abs(fft)
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)

    # Limit to useful frequency range (0–8000 Hz typical for motor sounds)
    max_show_freq = min(8000, sr // 2)
    idx_limit = int(len(freqs) * (max_show_freq / (sr // 2)))
    idx_limit = min(idx_limit, len(freqs))

    ax.plot(freqs[:idx_limit], 20 * np.log10(magnitude[:idx_limit] + 1e-12),
            color="crimson", linewidth=0.8, alpha=0.9)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)
    ax.set_xlim([0, max_show_freq])
    ax.grid(True, alpha=0.3)

    # Annotate peak if provided
    if peak_freq is not None and peak_freq > 0 and peak_freq < max_show_freq:
        peak_idx = int(peak_freq / freqs[1]) if len(freqs) > 1 else 0
        peak_idx = min(peak_idx, len(magnitude) - 1)
        peak_mag = 20 * np.log10(magnitude[peak_idx] + 1e-12)
        ax.annotate(
            f"Peak: {peak_freq:.1f} Hz",
            xy=(peak_freq, peak_mag),
            xytext=(peak_freq * 1.3, peak_mag + 5),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="yellow",
                                  alpha=0.7),
        )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        logger.info("  ✓ FFT spectrum saved → %s", save_path)
    plt.close(fig)
    return fig


def plot_energy_timeline(audio: np.ndarray, sr: int,
                         title: str = "RMS Energy Timeline",
                         save_path: str = None,
                         peak_times: tuple = None) -> plt.Figure:
    """
    Plot RMS energy envelope over time. Optionally highlight detected
    peak region.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    title : str
        Plot title.
    save_path : str, optional
        If provided, save figure.
    peak_times : tuple (start_time, end_time), optional
        Highlight the selected peak region.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    # Compute RMS per frame
    hop_length = 512
    frame_length = 2048
    rms = librosa.feature.rms(y=audio, frame_length=frame_length,
                              hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr,
                                   hop_length=hop_length)

    ax.plot(times, rms, color="darkgreen", linewidth=1.0, alpha=0.8)
    ax.fill_between(times, rms, alpha=0.15, color="darkgreen")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS Energy")
    ax.set_title(title)
    ax.set_xlim([0, len(audio) / sr])
    ax.grid(True, alpha=0.3)

    # Highlight peak region
    if peak_times is not None:
        ax.axvspan(peak_times[0], peak_times[1], alpha=0.25,
                   color="orange", label="Peak region")
        ax.legend(fontsize=9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        logger.info("  ✓ Energy timeline saved → %s", save_path)
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Multi-Panel Overview
# ---------------------------------------------------------------------------
def plot_overview(audio: np.ndarray, sr: int, title_prefix: str = "",
                  save_path: str = None,
                  peak_start: float = None, peak_end: float = None,
                  peak_freq: float = None) -> plt.Figure:
    """
    4-panel overview: waveform, spectrogram, FFT, energy timeline.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    title_prefix : str
        Prefix for plot titles.
    save_path : str, optional
        If provided, save figure.
    peak_start, peak_end : float, optional
        Peak region times for highlighting.
    peak_freq : float, optional
        Peak frequency for FFT annotation.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(4, 1, figsize=FIG_SIZE_LARGE, sharex=False)

    time = np.linspace(0, len(audio) / sr, num=len(audio))

    # ---- Panel 1: Waveform ----
    axes[0].plot(time, audio, color="steelblue", linewidth=0.5, alpha=0.7)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"{title_prefix} — Waveform")
    axes[0].set_xlim([0, len(audio) / sr])
    axes[0].grid(True, alpha=0.2)
    if peak_start is not None and peak_end is not None:
        axes[0].axvspan(peak_start, peak_end, alpha=0.2, color="orange")

    # ---- Panel 2: Mel Spectrogram ----
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64,
                                              n_fft=2048, hop_length=512)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    img = librosa.display.specshow(
        mel_db, sr=sr, x_axis="time", y_axis="mel",
        hop_length=512, cmap=CMAP_SPEC, ax=axes[1],
    )
    axes[1].set_title(f"{title_prefix} — Mel Spectrogram (dB)")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    # ---- Panel 3: FFT Spectrum ----
    n_fft = min(2048, len(audio))
    fft = np.fft.rfft(audio * np.hanning(len(audio)))
    magnitude = np.abs(fft)
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
    max_freq = min(8000, sr // 2)
    idx_limit = min(int(len(freqs) * (max_freq / (sr // 2))), len(freqs))

    axes[2].plot(freqs[:idx_limit], 20 * np.log10(magnitude[:idx_limit] + 1e-12),
                 color="crimson", linewidth=0.6)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Magnitude (dB)")
    axes[2].set_title(f"{title_prefix} — FFT Spectrum")
    axes[2].set_xlim([0, max_freq])
    axes[2].grid(True, alpha=0.2)

    if peak_freq is not None and peak_freq > 0:
        peak_idx = min(int(peak_freq / freqs[1]), len(magnitude) - 1) if len(freqs) > 1 else 0
        peak_mag = 20 * np.log10(magnitude[peak_idx] + 1e-12)
        axes[2].axvline(peak_freq, color="red", linestyle="--", linewidth=0.8,
                        alpha=0.7)
        axes[2].annotate(f"{peak_freq:.1f} Hz", xy=(peak_freq, peak_mag),
                         fontsize=8, bbox=dict(boxstyle="round", fc="yellow",
                                                alpha=0.6))

    # ---- Panel 4: Energy Timeline ----
    hop_length = 512
    rms = librosa.feature.rms(y=audio, frame_length=2048,
                              hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr,
                                       hop_length=hop_length)
    axes[3].plot(rms_times, rms, color="darkgreen", linewidth=1.0)
    axes[3].fill_between(rms_times, rms, alpha=0.15, color="darkgreen")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("RMS Energy")
    axes[3].set_title(f"{title_prefix} — Energy Timeline")
    axes[3].set_xlim([0, len(audio) / sr])
    axes[3].grid(True, alpha=0.2)
    if peak_start is not None and peak_end is not None:
        axes[3].axvspan(peak_start, peak_end, alpha=0.25, color="orange")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("  ✓ Overview figure saved → %s", save_path)
    else:
        plt.close(fig)

    return fig


# ---------------------------------------------------------------------------
# Batch Visualisation
# ---------------------------------------------------------------------------
def generate_all_plots(audio: np.ndarray, sr: int, output_dir: str,
                       base_name: str, class_label: str = "",
                       peak_start: float = None, peak_end: float = None,
                       peak_freq: float = None) -> dict:
    """
    Generate all visualisation plots for a single audio clip.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.
    output_dir : str
        Root directory for plots (subfolders auto-created per class).
    base_name : str
        Base filename (without extension) for saving.
    class_label : str
        Class folder name.
    peak_start, peak_end : float, optional
        Peak region for highlighting.
    peak_freq : float, optional
        Dominant frequency for FFT annotation.

    Returns
    -------
    paths : dict
        Dictionary of generated file paths.
    """
    # Sanitise
    safe_name = _sanitise_filename(base_name)
    class_dir = _ensure_dir(os.path.join(output_dir, class_label)) if class_label else output_dir

    title_prefix = f"[{class_label}] {safe_name}" if class_label else safe_name

    paths = {}

    # 1. Overview (main diagnostic figure)
    overview_path = os.path.join(class_dir, f"{safe_name}_overview.{SAVE_FORMAT}")
    plot_overview(audio, sr, title_prefix=title_prefix,
                  save_path=overview_path,
                  peak_start=peak_start, peak_end=peak_end,
                  peak_freq=peak_freq)
    paths["overview"] = overview_path

    # 2. Waveform
    wf_path = os.path.join(class_dir, f"{safe_name}_waveform.{SAVE_FORMAT}")
    plot_waveform(audio, sr, title=f"{title_prefix} — Waveform",
                  save_path=wf_path)
    paths["waveform"] = wf_path

    # 3. Mel spectrogram
    spec_path = os.path.join(class_dir, f"{safe_name}_mel_spec.{SAVE_FORMAT}")
    plot_mel_spectrogram(audio, sr,
                         title=f"{title_prefix} — Mel Spectrogram (dB)",
                         save_path=spec_path)
    paths["mel_spectrogram"] = spec_path

    # 4. FFT spectrum
    fft_path = os.path.join(class_dir, f"{safe_name}_fft.{SAVE_FORMAT}")
    plot_fft_spectrum(audio, sr,
                      title=f"{title_prefix} — FFT Spectrum",
                      save_path=fft_path, peak_freq=peak_freq)
    paths["fft"] = fft_path

    # 5. Energy timeline
    energy_path = os.path.join(class_dir, f"{safe_name}_energy.{SAVE_FORMAT}")
    plot_energy_timeline(audio, sr,
                         title=f"{title_prefix} — Energy Timeline",
                         save_path=energy_path,
                         peak_times=(peak_start, peak_end) if peak_start else None)
    paths["energy"] = energy_path

    return paths


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Synthetic test signal
    sr = 22050
    t = np.linspace(0, 5, 5 * sr, endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    audio += 0.25 * np.sin(2 * np.pi * 880 * t)
    audio += 0.05 * np.random.randn(len(t))

    paths = generate_all_plots(
        audio, sr,
        output_dir="analysis_outputs",
        base_name="test_signal",
        class_label="test",
        peak_start=1.0, peak_end=6.0,
        peak_freq=440.0,
    )

    print("Generated plots:")
    for k, v in paths.items():
        print(f"  {k}: {v}")