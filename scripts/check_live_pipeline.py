"""Run the interactive reference acquisition and verify its computed results."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Exercise the actual Run pipeline button and compare the resulting evidence."""
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=600)
    app.query_params["view"] = "live segmentation"
    app.run()
    assert not app.exception
    app.radio(key="mis_live_workspace").set_value("Annotated acquisition study").run()
    app.button(key="mis_live_run").click().run()
    assert not app.exception, app.exception
    assert not app.error, [error.value for error in app.error]
    result = app.session_state["mis_live_result"]
    actual = result["metrics"]
    recorded = pd.read_csv(ROOT / "outputs/tables/frame_metrics.csv")
    pd.testing.assert_frame_equal(actual, recorded, check_exact=False, atol=1e-10, rtol=0)
    with np.load(ROOT / "outputs/arrays/review_arrays.npz", allow_pickle=False) as expected:
        for name in ("numbers", "manual", "predicted", "baseline"):
            np.testing.assert_array_equal(result["arrays"][name], expected[name])
    with np.load(ROOT / "outputs/arrays/prediction_scores.npz", allow_pickle=False) as expected:
        np.testing.assert_allclose(result["arrays"]["probabilities"], expected["probabilities"],
                                   atol=1e-10, rtol=0)
    report = {"frames": len(actual), "mean_dice": float(actual.Dice.mean()),
              "mean_iou": float(actual.IoU.mean()), "elapsed_seconds": result["elapsed"],
              "reference_masks_match": True, "probabilities_match": True}
    Path("live-review").mkdir(exist_ok=True)
    Path("live-review/report.json").write_text(json.dumps(report, indent=2))
    Path("live-review/segmentation_run.zip").write_bytes(result["archive"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
