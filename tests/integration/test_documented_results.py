"""Check the published acquisition against the README at display precision."""

from pathlib import Path

import pandas as pd

from fluoroscopy.config import CLASSIFIER

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "outputs" / "tables"
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "")


def test_classifier_settings():
    """Keep the published Extra Trees parameters aligned with the active config."""
    for label, key in [
        ("Estimators", "n_estimators"),
        ("Minimum samples per leaf", "min_samples_leaf"),
        ("Random seed", "random_state"),
    ]:
        assert f"| {label} | {CLASSIFIER[key]} |" in README


def test_overall_results():
    """Use all ten predictions and the population standard deviation."""
    frames = pd.read_csv(TABLES / "frame_metrics.csv")
    assert sorted(frames.frame) == list(range(201, 292, 10))
    assert f"| Mean Dice | {frames.Dice.mean():.4f} |" in README
    assert f"| Dice standard deviation | {frames.Dice.std(ddof=0):.4f} |" in README
    assert f"| Mean IoU | {frames.IoU.mean():.4f} |" in README
    assert f"| Mean PSNR | {frames['PSNR (dB)'].mean():.2f} dB |" in README


def test_paired_results():
    """Match the nine-frame table by method name even if CSV rows move."""
    paired = pd.read_csv(TABLES / "paired_method_analysis.csv").set_index("method")
    ordered = paired.loc[["Classical", "Extra Trees threshold 0.5", "Extra Trees + tracing"]]
    assert ordered.frames.eq(9).all()
    for label in ["Dice", "IoU", "Precision", "Recall", "clDice", "HD95 (pixels)", "ASSD (pixels)"]:
        column = "mean_" + label.lower().replace(" (pixels)", "_px")
        digits = 2 if column.endswith("_px") else 4
        values = " | ".join(f"{value:.{digits}f}" for value in ordered[column])
        assert f"| {label} | {values} |" in README
