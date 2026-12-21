"""Plain-language observations grounded in the displayed measurements."""
import numpy as np
import streamlit as st


def observation(text):
    """Keep interpretations visually secondary to the figure.

    Parameters
    ----------
    text : str
        Text displayed below the associated figure or table.
    """
    st.markdown(text)


def approach_observation(paired):
    """Compare mean Dice and count learned wins on the same frames.

    Parameters
    ----------
    paired : DataFrame
        Results on frames shared by the compared methods.

    Returns
    -------
    str
        Mean overlap and the number of frames won by the learned approach.
    """
    classical = paired["Classical Approach"]
    learned = paired["Dice"]
    gain = (learned.mean() - classical.mean()) * 100
    wins = int((learned > classical).sum())
    return (
        f"Mean Dice, which measures agreement with the reference mask, is "
        f"{classical.mean():.2%} for the Classical Approach and {learned.mean():.2%} for the ML-based Approach. "
        f"The difference is {gain:+.2f} percentage points, with the ML-based Approach scoring higher on "
        f"{wins} of the {len(paired)} common frames."
    )


def trial_observation(trials, method_column):
    """Summarize valid trial Dice scores using the supplied method column.

    Parameters
    ----------
    trials : DataFrame
        One row per preprocessing or segmentation trial.
    method_column : str
        Column identifying the trial method.

    Returns
    -------
    str
        Best and worst valid Dice results or a missing-data message.
    """
    valid = trials.dropna(subset=["Dice"])
    if valid.empty:
        return "No valid Dice scores are available for this comparison."
    best = valid.loc[valid["Dice"].idxmax()]
    worst = valid.loc[valid["Dice"].idxmin()]
    return (
        f"{best[method_column]} gives the highest mean Dice ({best['Dice']:.2%}), "
        f"compared with {worst['Dice']:.2%} for {worst[method_column]}. "
        "A higher Dice means the detected instrument matches the reference mask more closely."
    )


def span_observation(spans, selected_span):
    """Explain the selected span using measured overlap and false positive counts.

    Parameters
    ----------
    spans : DataFrame
        Measured overlap and error counts by component span.
    selected_span : int
        Minimum retained width or height in pixels.

    Returns
    -------
    str
        Comparison of the selected span with the highest mean Dice.
    """
    valid = spans.dropna(subset=["mean_dice", "minimum_dice"])
    if valid.empty:
        return "No valid Dice scores are available for this comparison."
    best = valid.loc[valid["mean_dice"].idxmax()]
    selected = valid.loc[valid["span_px"] == selected_span]
    if selected.empty:
        return f"The highest average Dice is {best['mean_dice']:.2%} at {best['span_px']:g} pixels."
    row = selected.iloc[0]
    return (
        f"At {selected_span:g} px, average Dice is {row['mean_dice']:.2%} and the lowest frame score is "
        f"{row['minimum_dice']:.2%}. At {best['span_px']:g} px, the average is {best['mean_dice']:.2%} "
        f"but the lowest score is {best['minimum_dice']:.2%}. "
        "The chosen setting balances average accuracy and performance on the hardest frame."
    )


def metric_observation(data, metric):
    """Describe finite per-frame measurements in the units of the selected metric.

    Parameters
    ----------
    data : DataFrame
        Observations for the displayed metric.
    metric : str
        Column to summarize across frames.

    Returns
    -------
    str
        Finite measurement range with frame IDs or a missing-data message.
    """
    valid = data[["frame", metric]].replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return "No finite values are available."
    low = valid.loc[valid[metric].idxmin()]
    high = valid.loc[valid[metric].idxmax()]
    if metric in {"Dice", "IoU"}:
        return (
            f"{metric} is lowest on frame {int(low['frame'])} ({low[metric]:.2%}) and highest on frame "
            f"{int(high['frame'])} ({high[metric]:.2%}). "
            "Higher scores mean the detected instrument overlaps the reference mask more closely."
        )
    if metric in {"SAD", "MAE", "SSE", "MSE"}:
        return (
            f"{metric} is lowest on frame {int(low['frame'])} ({low[metric]:.4g}) and highest on frame "
            f"{int(high['frame'])} ({high[metric]:.4g}). "
            "Lower values mean less pixel-level disagreement with the reference mask."
        )
    if metric in {"PSNR (dB)", "SNR (dB)"}:
        return (
            f"The lowest finite score is {low[metric]:.2f} dB on frame {int(low['frame'])}, "
            f"and the highest is {high[metric]:.2f} dB on frame {int(high['frame'])}. "
            "A higher score indicates less error relative to the reference signal."
        )
    return (f"{metric} ranges from {low[metric]:.4g} on frame {int(low['frame'])} "
            f"to {high[metric]:.4g} on frame {int(high['frame'])}.")


def paired_observation(paired):
    """Interpret overlap and centerline scores for methods evaluated on shared
    frames.

    Parameters
    ----------
    paired : DataFrame
        Results on frames shared by the compared methods.

    Returns
    -------
    str
        Methods leading on overlap and centerline agreement.
    """
    valid = paired.dropna(subset=["mean_dice", "mean_cldice"])
    if valid.empty:
        return "No valid overlap and centerline scores are available."
    dice = valid.loc[valid["mean_dice"].idxmax()]
    center = valid.loc[valid["mean_cldice"].idxmax()]
    classical = valid.loc[valid["method"] == "Classical Approach"]
    if not classical.empty and dice["method"] == center["method"]:
        row = classical.iloc[0]
        return (
            f"Compared with the Classical Approach, {dice['method']} scores "
            f"{dice['mean_dice']:.2%} versus {row['mean_dice']:.2%} for mask overlap (Dice), "
            f"and {center['mean_cldice']:.2%} versus {row['mean_cldice']:.2%} for centerline agreement (clDice)."
        )
    return (
        f"{dice['method']} has the highest Dice ({dice['mean_dice']:.2%}), meaning the closest mask overlap. "
        f"{center['method']} has the highest clDice ({center['mean_cldice']:.2%}), "
        "meaning the closest agreement along the instrument's centerline."
    )


def benchmark_observation(results):
    """Compare positive paired runtimes without assuming which backend is faster.

    Parameters
    ----------
    results : DataFrame
        Paired reference and OpenCV timings.

    Returns
    -------
    str
        Observed timing comparison restricted to positive paired durations.
    """
    valid = results.loc[(results["reference_ms"] > 0) & (results["opencv_ms"] > 0)].copy()
    if valid.empty:
        return "No positive paired execution times are available."
    ratios = valid["reference_ms"] / valid["opencv_ms"]
    faster = int((ratios > 1).sum())
    best = ratios.idxmax()
    row = valid.loc[best]
    if faster == 0:
        return (f"OpenCV does not reduce execution time for any of the {len(valid)} tested operations "
                "in this measurement. Execution times may vary with the selected frame and computer.")
    reduction = 100 * (1 - row["opencv_ms"] / row["reference_ms"])
    operation = str(row["operation"]).replace(" (NumPy)", "")
    return (
        f"OpenCV reduces execution time for {faster} of the {len(valid)} tested operations. "
        f"For {operation.lower()}, the largest relative reduction, time decreases from "
        f"{row['reference_ms']:.3g} ms to {row['opencv_ms']:.3g} ms, "
        f"a reduction of approximately {reduction:.1f}% on the selected frame."
    )


def segmentation_observation(tables, frame, reference):
    """Explain the selected frame comparison or its role as the background
    reference.

    Parameters
    ----------
    tables : dict
        Named result tables for the current acquisition.
    frame : int
        Acquisition ID, distinct from its array offset.
    reference : bool
        True when displaying the background frame without a paired comparison.

    Returns
    -------
    str
        Frame-specific comparison or an explanation of the reference frame.
    """
    if reference:
        return "This image is the background used by the Classical Approach. It is not included in the comparison between the two methods."
    comparison = tables.get("frame_comparison")
    if comparison is None:
        return "The white regions show the instrument detected by each method, alongside the manual reference mask."
    rows = comparison.loc[comparison["frame"] == frame]
    if rows.empty:
        return "The white regions show the instrument detected by each method, alongside the manual reference mask."
    row = rows.iloc[0]
    return (
        f"On frame {frame}, the Classical Approach incorrectly marks {int(row['baseline_fp']):,} background pixels "
        f"as instrument and misses {int(row['baseline_fn']):,} instrument pixels. "
        f"The ML-based Approach incorrectly marks {int(row['new_fp']):,} and misses {int(row['new_fn']):,} pixels, respectively."
    )


def dataset_observation(mask):
    """Describe the instrument region visible in the selected annotation.

    Parameters
    ----------
    mask : ndarray
        Selected instrument annotation in display coordinates.

    Returns
    -------
    str
        Description of the foreground shown in the annotation.
    """
    count = int(np.count_nonzero(mask == 0))
    fraction = count / mask.size
    text = f"The white reference mask marks {count:,} instrument pixels out of {mask.size:,} ({fraction:.2%})."
    if fraction < 0.05:
        text += " The instrument covers very little of the image, making it difficult to separate from the background."
    return text
