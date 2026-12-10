"""Short descriptive interpretations calculated from the displayed measurements."""
import numpy as np
import streamlit as st


def observation(text):
    """Keep interpretations visually secondary to the figure."""
    st.markdown("**Observation:** " + text)


def approach_observation(paired):
    classical = paired["Classical Approach"]
    learned = paired["Dice"]
    gain = (learned.mean() - classical.mean()) * 100
    wins = int((learned > classical).sum())
    return (
        f"The ML-based Approach achieves a higher Dice on {wins}/{len(paired)} common frames, "
        f"with a mean gain of {gain:+.2f} percentage points. "
        f"Its Dice ranges from {learned.min():.2%} to {learned.max():.2%} in this acquisition."
    )


def trial_observation(trials, method_column):
    valid = trials.dropna(subset=["Dice"])
    if valid.empty:
        return "No finite Dice scores are available for this comparison."
    best = valid.loc[valid["Dice"].idxmax()]
    worst = valid.loc[valid["Dice"].idxmin()]
    return (
        f"{best[method_column]} achieves the highest mean Dice ({best['Dice']:.2%}), "
        f"compared with {worst['Dice']:.2%} for {worst[method_column].lower()}. "
        "These scores compare the evaluated processing configurations on the studied acquisition."
    )


def span_observation(spans, selected_span):
    valid = spans.dropna(subset=["mean_dice", "minimum_dice"])
    if valid.empty:
        return "No finite Dice scores are available for the span sweep."
    best = valid.loc[valid["mean_dice"].idxmax()]
    selected = valid.loc[valid["span_px"] == selected_span]
    if selected.empty:
        return f"The highest mean Dice occurs at {best['span_px']:g} px ({best['mean_dice']:.2%})."
    row = selected.iloc[0]
    return (
        f"The selected {selected_span:g} px span gives {row['mean_dice']:.2%} mean Dice "
        f"and {row['minimum_dice']:.2%} minimum Dice. "
        f"The highest mean occurs at {best['span_px']:g} px ({best['mean_dice']:.2%}), "
        f"with a minimum of {best['minimum_dice']:.2%}; the selection balances average and worst-frame performance."
    )


def metric_observation(data, metric):
    valid = data[["frame", metric]].dropna()
    if valid.empty:
        return "No finite values are available."
    low = valid.loc[valid[metric].idxmin()]
    high = valid.loc[valid[metric].idxmax()]
    mean = valid[metric].mean()
    return (
        f"{metric} ranges from {low[metric]:.4g} (frame {int(low['frame'])}) "
        f"to {high[metric]:.4g} (frame {int(high['frame'])}), with a mean of {mean:.4g} "
        f"over {len(valid)} finite frame values. "
        + ("Higher values indicate greater agreement with the reference mask."
           if metric in {"Dice", "IoU"} else
           "Lower values indicate fewer pixel-level errors."
           if metric in {"SAD", "MAE", "SSE", "MSE"} else
           "Higher finite values indicate a higher signal-to-error ratio."
           if metric in {"PSNR (dB)", "SNR (dB)"} else "")
    ).strip()


def paired_observation(paired):
    valid = paired.dropna(subset=["mean_dice", "mean_cldice"])
    if valid.empty:
        return "No finite overlap and centerline scores are available."
    dice = valid.loc[valid["mean_dice"].idxmax()]
    center = valid.loc[valid["mean_cldice"].idxmax()]
    return (
        f"{dice['method']} has the highest mean Dice ({dice['mean_dice']:.2%}); "
        f"{center['method']} has the highest mean clDice ({center['mean_cldice']:.2%}). "
        "Dice measures foreground overlap, while clDice measures centerline agreement."
    )


def benchmark_observation(results):
    valid = results.loc[(results["reference_ms"] > 0) & (results["opencv_ms"] > 0)].copy()
    if valid.empty:
        return "No positive paired timings are available."
    ratios = valid["reference_ms"] / valid["opencv_ms"]
    fastest = int((ratios > 1).sum())
    best = ratios.idxmax()
    operation = valid.loc[best, "operation"]
    if ratios.loc[best] > 1:
        detail = f"The largest measured speedup is {ratios.loc[best]:.1f}× for {operation}."
    else:
        detail = "No measured operator is faster with OpenCV in this run."
    return (
        f"OpenCV is faster for {fastest}/{len(valid)} measured operators. {detail} "
        "These timings depend on the execution host and selected frame."
    )


def segmentation_observation(tables, frame, reference):
    comparison = tables.get("frame_comparison")
    if comparison is None:
        return "The panels compare the predicted instrument masks with the manual reference."
    rows = comparison.loc[comparison["frame"] == frame]
    if rows.empty:
        return "The panels compare the predicted instrument masks with the manual reference."
    row = rows.iloc[0]
    if reference:
        return "This frame is the classical background reference and is excluded from the paired comparison."
    return (
        f"On this frame, the ML-based Approach has {int(row['new_fp']):,} false-positive and "
        f"{int(row['new_fn']):,} missed foreground pixels, versus {int(row['baseline_fp']):,} "
        f"and {int(row['baseline_fn']):,} for the Classical Approach."
    )


def dataset_observation(mask):
    count = int(np.count_nonzero(mask == 0))
    return f"The white reference mask identifies {count:,} instrument pixels ({count / mask.size:.2%} of the image). The foreground occupies only a small fraction of the acquisition." if count / mask.size < 0.05 else f"The white reference mask identifies {count:,} instrument pixels ({count / mask.size:.2%} of the image)."
