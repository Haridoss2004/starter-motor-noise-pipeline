"""
main.py — Industrial Motor Sound Preprocessing & Analysis Pipeline
==================================================================
Orchestrates the complete pipeline:
  1. Environment noise reduction (spectral gating)
  2. Peak noise region detection (sliding window)
  3. Smart segmentation (5-second clips)
  4. Quality validation (reject silent/clipped/corrupted)
  5. Feature extraction (13 MFCCs, spectral, temporal)
  6. Visualisation (waveform, spectrogram, FFT, energy)
  7. Metadata logging (CSV + logs)

Usage:
    python main.py

The pipeline automatically:
  - Scans all class folders under dataset/
  - Creates processed_dataset/ and analysis_outputs/
  - Shows live tqdm progress bars
  - Handles errors gracefully
  - Produces production-ready outputs

Author: Industrial AI Acoustic Fault Detection System
Version: 1.0.0
"""

import os
import sys
import json
import csv
import time
import logging
import warnings
from datetime import datetime
from pathlib import Path
from collections import OrderedDict

import numpy as np
from tqdm import tqdm

# Suppress non-critical warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Local module imports
from preprocess import (
    load_audio,
    reduce_environment_noise,
    TARGET_SR,
    DENOISED_SUFFIX,
)
from peak_detector import extract_peak_segment, PEAK_DURATION_SEC
from feature_extractor import extract_features, features_to_flat_dict
from visualize import generate_all_plots

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

log_filename = os.path.join(
    LOG_DIR, f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(log_filename, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
DATASET_ROOT = "dataset"
PROCESSED_ROOT = "processed_dataset"
ANALYSIS_ROOT = "analysis_outputs"
METADATA_DIR = "metadata"

# Noise reduction parameters (light-touch)
PROP_DECREASE = 0.75       # Proportion of noise to remove (0.0–1.0)
N_STD_THRESH = 1.3         # Conservative noise threshold

# Quality validation thresholds
MIN_RMS_THRESHOLD = 1e-5   # RMS below this → too silent
MAX_CLIPPING_RATIO = 0.02  # >2% samples at ±1.0 → heavy clipping
MIN_SNR_DB = 3.0           # Minimum acceptable SNR

# CSV metadata
CSV_FILENAME = "feature_metadata.csv"


# ---------------------------------------------------------------------------
# Class labels (folder names)
# ---------------------------------------------------------------------------
CLASS_LABELS = [
    "healthy_noise",
    "gear_noise",
    "yoke_noise",
    "bg_noise",
    "return_noise",
    "siren_noise",
    "abnormal_noise",
    "unknown_noise",
]


# ---------------------------------------------------------------------------
# Quality Validation
# ---------------------------------------------------------------------------
def validate_clip(audio: np.ndarray, sr: int) -> dict:
    """
    Validate an audio clip for quality.

    Checks performed:
      1. Too silent (RMS below threshold)
      2. Heavy clipping (>X% samples at max amplitude)
      3. Corrupted (NaN, Inf, or all zeros)
      4. Extremely low SNR

    Parameters
    ----------
    audio : np.ndarray
        Mono audio signal.
    sr : int
        Sampling rate.

    Returns
    -------
    result : dict
        {"valid": bool, "reasons": list[str], "snr_db": float}
    """
    reasons = []
    valid = True

    # Check for NaN or Inf
    if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
        reasons.append("Corrupted signal (NaN or Inf)")
        valid = False

    # Check for all zeros
    if np.max(np.abs(audio)) < 1e-15:
        reasons.append("All zeros / silent")
        valid = False
        return {"valid": False, "reasons": reasons, "snr_db": 0.0}

    # RMS energy check
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < MIN_RMS_THRESHOLD:
        reasons.append(f"Too silent (RMS={rms:.2e} < {MIN_RMS_THRESHOLD:.2e})")
        valid = False

    # Clipping check
    clipping_ratio = np.mean(np.abs(audio) >= 0.999)
    if clipping_ratio > MAX_CLIPPING_RATIO:
        reasons.append(
            f"Heavy clipping ({clipping_ratio*100:.2f}% samples at max)"
        )
        valid = False

    # Simple SNR estimate (signal vs stationary noise floor)
    try:
        import librosa
        # Estimate noise floor from bottom 10th percentile of frame RMS
        hop_length = 512
        frame_length = 2048
        rms_frames = librosa.feature.rms(y=audio, frame_length=frame_length,
                                         hop_length=hop_length)[0]
        noise_floor = np.percentile(rms_frames, 10)
        if noise_floor > 0:
            snr_db = 20 * np.log10(rms / noise_floor)
        else:
            snr_db = 60.0  # extremely clean signal
        if snr_db < MIN_SNR_DB:
            reasons.append(f"Low SNR ({snr_db:.2f} dB < {MIN_SNR_DB} dB)")
            valid = False
    except Exception:
        snr_db = 0.0

    return {"valid": valid, "reasons": reasons, "snr_db": round(snr_db, 2)}


# ---------------------------------------------------------------------------
# Single File Processing Pipeline
# ---------------------------------------------------------------------------
def process_single_file(file_path: str, class_label: str,
                        output_dirs: dict) -> dict:
    """
    Complete preprocessing → segmentation → feature extraction → viz pipeline
    for a single WAV file.

    Parameters
    ----------
    file_path : str
        Absolute path to input WAV file.
    class_label : str
        Class label (folder name).
    output_dirs : dict
        Dictionary of output directories:
            {"processed": str, "analysis": str, "metadata": str}

    Returns
    -------
    result : dict
        Processing result with metadata or error info.
    """
    filename = os.path.basename(file_path)
    base_name, _ = os.path.splitext(filename)
    safe_name = base_name.replace(" ", "_")

    result = {
        "original_filename": filename,
        "class_label": class_label,
        "status": "pending",
    }

    try:
        # ---------------------------------------------------------------
        # STEP 1: Load audio (stereo → mono if needed)
        # ---------------------------------------------------------------
        logger.info("  Loading: %s", filename)
        audio, sr = load_audio(file_path, TARGET_SR)
        orig_duration = len(audio) / sr
        result["original_duration"] = round(orig_duration, 3)

        # ---------------------------------------------------------------
        # STEP 2: Environment noise reduction (spectral gating)
        # ---------------------------------------------------------------
        logger.info("  Denoising (light-touch): prop_decrease=%.2f", PROP_DECREASE)
        audio_denoised = reduce_environment_noise(
            audio, sr,
            stationary=True,
            prop_decrease=PROP_DECREASE,
            n_std_thresh=N_STD_THRESH,
        )

        # ---------------------------------------------------------------
        # STEP 3: Peak region detection (sliding 5-second window)
        # ---------------------------------------------------------------
        logger.info("  Detecting peak 5-second region...")
        peak_segment, peak_info = extract_peak_segment(
            audio_denoised, sr,
            duration_sec=PEAK_DURATION_SEC,
            pad_silence=True,
        )

        result["peak_start_time"] = peak_info["start_time"]
        result["peak_end_time"] = peak_info["end_time"]
        result["peak_score"] = peak_info["peak_score"]
        result["is_short_recording"] = peak_info["is_short"]

        # ---------------------------------------------------------------
        # STEP 4: Quality validation
        # ---------------------------------------------------------------
        logger.info("  Validating quality...")
        validation = validate_clip(peak_segment, sr)
        result["snr_db"] = validation["snr_db"]
        result["validation_valid"] = validation["valid"]
        result["validation_reasons"] = "; ".join(validation["reasons"])

        if not validation["valid"]:
            logger.warning("  ✗ Failed validation: %s", validation["reasons"])
            result["status"] = "rejected"
            result["file_path"] = ""
            return result

        # ---------------------------------------------------------------
        # STEP 5: Save processed 5-second clip
        # ---------------------------------------------------------------
        class_out_dir = os.path.join(output_dirs["processed"], class_label)
        os.makedirs(class_out_dir, exist_ok=True)
        out_filename = f"{safe_name}_peak5s.wav"
        out_path = os.path.join(class_out_dir, out_filename)

        import soundfile as sf
        sf.write(out_path, peak_segment, sr, subtype="PCM_16")
        result["file_path"] = out_path
        logger.info("  ✓ Saved peak clip → %s", out_path)

        # ---------------------------------------------------------------
        # STEP 6: Feature extraction
        # ---------------------------------------------------------------
        logger.info("  Extracting features...")
        features = extract_features(peak_segment, sr)
        result["rms"] = features["rms_overall"]
        result["peak_frequency_hz"] = features["peak_frequency_hz"]
        result["zcr_mean"] = features["zcr_mean"]
        result["spectral_centroid_hz"] = features["spectral_centroid_hz"]
        result["spectral_flatness"] = features["spectral_flatness"]

        # Store full features for CSV
        flat_features = features_to_flat_dict(features, prefix="feat_")
        for k, v in flat_features.items():
            result[f"feat_{k}"] = v

        # ---------------------------------------------------------------
        # STEP 7: Generate visualisations
        # ---------------------------------------------------------------
        logger.info("  Generating plots...")
        plot_paths = generate_all_plots(
            peak_segment, sr,
            output_dir=output_dirs["analysis"],
            base_name=f"{class_label}_{safe_name}",
            class_label=class_label,
            peak_start=0.0,
            peak_end=len(peak_segment) / sr,
            peak_freq=features["peak_frequency_hz"],
        )
        result["plot_overview"] = plot_paths.get("overview", "")
        result["plot_count"] = len(plot_paths)

        result["status"] = "success"
        logger.info("  ✓ Completed: %s", filename)

    except Exception as exc:
        logger.error("  ✗ Failed processing %s: %s", filename, exc, exc_info=True)
        result["status"] = "error"
        result["error"] = str(exc)
        result["file_path"] = ""

    return result


# ---------------------------------------------------------------------------
# Folder & Progress Automation
# ---------------------------------------------------------------------------
def auto_create_folders():
    """Create all required output folders if missing."""
    folders = [
        PROCESSED_ROOT,
        ANALYSIS_ROOT,
        METADATA_DIR,
        LOG_DIR,
    ]
    for label in CLASS_LABELS:
        folders.append(os.path.join(PROCESSED_ROOT, label))
        folders.append(os.path.join(ANALYSIS_ROOT, label))

    for folder in folders:
        os.makedirs(folder, exist_ok=True)

    logger.info("✓ Output folder structure verified/created")


def collect_wav_files(dataset_root: str) -> list:
    """
    Recursively collect all WAV files from dataset root.

    Returns
    -------
    files : list[tuple(path, class_label)]
    """
    all_files = []
    dataset_path = Path(dataset_root)

    if not dataset_path.exists():
        logger.error("Dataset root '%s' not found!", dataset_root)
        return []

    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        if label.startswith(".") or label.startswith("_"):
            continue

        for wav_file in sorted(class_dir.glob("*.wav")):
            all_files.append((str(wav_file), label))

    logger.info("Collected %d WAV files from %d classes",
                len(all_files), len(set(f[1] for f in all_files)))
    return all_files


# ---------------------------------------------------------------------------
# CSV Metadata Writer
# ---------------------------------------------------------------------------
def write_metadata_csv(results: list, output_dir: str):
    """
    Write results to CSV file.

    Parameters
    ----------
    results : list[dict]
        List of processing result dictionaries.
    output_dir : str
        Directory to write CSV to.
    """
    if not results:
        logger.warning("No results to write to CSV.")
        return

    # Flatten results, keeping only JSON-serialisable values
    flat_rows = []
    for r in results:
        row = {}
        for k, v in r.items():
            # Skip non-scalar values (arrays, dicts, None)
            if isinstance(v, (str, int, float, bool)) or v is None:
                row[k] = v if v is not None else ""
            elif isinstance(v, (np.integer,)):
                row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                row[k] = float(v)
            elif isinstance(v, list):
                row[k] = "; ".join(str(x) for x in v)
            else:
                row[k] = str(v)
        flat_rows.append(row)

    # Ensure consistent column order
    if flat_rows:
        # Ordered dict for consistent column ordering
        column_order = [
            "original_filename", "class_label", "status",
            "original_duration", "peak_start_time", "peak_end_time",
            "peak_score", "is_short_recording",
            "rms", "peak_frequency_hz", "zcr_mean",
            "spectral_centroid_hz", "spectral_flatness",
            "snr_db", "validation_valid", "validation_reasons",
            "file_path", "error",
        ]
        # Add any extra keys not in column_order
        all_keys = list(OrderedDict.fromkeys(
            column_order + [k for r in flat_rows for k in r.keys()]
        ))

        csv_path = os.path.join(output_dir, CSV_FILENAME)
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flat_rows)

        logger.info("✓ Metadata CSV written → %s (%d rows)", csv_path, len(flat_rows))
    else:
        logger.warning("No flat rows to write.")


# ---------------------------------------------------------------------------
# Processing Statistics
# ---------------------------------------------------------------------------
def print_statistics(results: list, elapsed: float):
    """Print summary statistics after pipeline run."""
    total = len(results)
    success = sum(1 for r in results if r.get("status") == "success")
    rejected = sum(1 for r in results if r.get("status") == "rejected")
    errors = sum(1 for r in results if r.get("status") == "error")

    print("\n" + "=" * 60)
    print("  PIPELINE PROCESSING SUMMARY")
    print("=" * 60)
    print(f"  Total files processed : {total}")
    print(f"  Successful            : {success}")
    print(f"  Rejected (quality)    : {rejected}")
    print(f"  Errors                : {errors}")
    print(f"  Total time            : {elapsed:.2f} s")
    print(f"  Avg time/file         : {elapsed/max(total, 1):.3f} s")
    print(f"  Acceptance rate       : {success/max(total, 1)*100:.1f}%")
    print("=" * 60)

    # Per-class breakdown
    if results:
        print("\n  Per-Class Breakdown:")
        print(f"  {'Class':<20} {'Total':>6} {'OK':>6} {'Rej':>6} {'Err':>6}")
        print("  " + "-" * 44)
        class_stats = {}
        for r in results:
            label = r.get("class_label", "unknown")
            if label not in class_stats:
                class_stats[label] = {"total": 0, "ok": 0, "rej": 0, "err": 0}
            class_stats[label]["total"] += 1
            if r.get("status") == "success":
                class_stats[label]["ok"] += 1
            elif r.get("status") == "rejected":
                class_stats[label]["rej"] += 1
            else:
                class_stats[label]["err"] += 1

        for label, stats in sorted(class_stats.items()):
            print(f"  {label:<20} {stats['total']:>6} {stats['ok']:>6} "
                  f"{stats['rej']:>6} {stats['err']:>6}")
        print()


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(dataset_root: str = DATASET_ROOT) -> list:
    """
    Execute the complete preprocessing & analysis pipeline.

    Parameters
    ----------
    dataset_root : str
        Path to dataset root directory.

    Returns
    -------
    results : list[dict]
        Processing results for all files.
    """
    logger.info("=" * 60)
    logger.info("  INDUSTRIAL MOTOR SOUND PREPROCESSING PIPELINE")
    logger.info("  Started: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 60)

    t_start = time.time()

    # Step 0: Auto-create output folder structure
    logger.info("\n[STEP 0] Creating output folder structure...")
    auto_create_folders()

    # Step 1: Collect all WAV files
    logger.info("\n[STEP 1] Scanning dataset...")
    all_files = collect_wav_files(dataset_root)
    if not all_files:
        logger.error("No WAV files found in '%s'. Aborting.", dataset_root)
        return []

    logger.info("Found %d files across classes.", len(all_files))

    # Output directories
    output_dirs = {
        "processed": PROCESSED_ROOT,
        "analysis": ANALYSIS_ROOT,
        "metadata": METADATA_DIR,
    }

    # Process each file with progress bar
    results = []
    pbar = tqdm(all_files, desc="Processing", unit="file", ncols=90,
                bar_format="{l_bar}{bar:30}| {n_fmt}/{total_fmt} "
                           "[{elapsed}<{remaining}, {rate_fmt}]")

    for file_path, class_label in pbar:
        pbar.set_postfix_str(f"{class_label}: {os.path.basename(file_path)[:30]}")

        result = process_single_file(file_path, class_label, output_dirs)
        result["class_label"] = class_label  # ensure consistency
        results.append(result)

        # Log per-file status
        status_icon = {"success": "✓", "rejected": "⚠", "error": "✗"}
        icon = status_icon.get(result.get("status"), "?")
        tqdm.write(f"  {icon} {class_label}/{os.path.basename(file_path)} "
                   f"→ {result.get('status', 'unknown')}")

    pbar.close()

    # Write metadata CSV
    logger.info("\n[STEP 7] Writing metadata CSV...")
    write_metadata_csv(results, output_dirs["metadata"])

    # Summary
    elapsed = time.time() - t_start
    logger.info("\n[COMPLETE] Pipeline finished in %.2f seconds.", elapsed)
    print_statistics(results, elapsed)

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║   Industrial Motor Sound Preprocessing & Analysis       ║
    ║   TVS Starter Motor Noise Dataset Pipeline              ║
    ╚══════════════════════════════════════════════════════════╝
    """)

    results = run_pipeline(dataset_root=DATASET_ROOT)

    sys.exit(0 if any(r.get("status") == "success" for r in results) else 1)