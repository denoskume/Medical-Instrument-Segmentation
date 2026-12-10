# Acquisition contract

Place the permitted `catheter.zip` at `data/raw/catheter.zip`. Expected acquisition: ten grayscale fluoroscopic frames (201, 211, …, 291), 512 × 512, and two TIFF tracings per frame.

```text
catheter/
  frame_201.png
  201_GuideWire.tiff
  201_MicroCath.tiff
  ...
```

Do not commit the archive, private images, derived masks or local outputs. Public Streamlit displays only the recorded numeric tables. All image exploration is performed locally after executing `scripts/run_pipeline.py`. Synthetic fixtures under `tests/fixtures/` serve software regression only.

## Storage contract

- `raw/`: permitted source ZIP; immutable.
- `interim/<archive-sha>/<backend>/decoded_acquisition.npz`: decoded samples and separate guidewire/microcatheter tracings.
- `processed/<archive-sha>/<backend>/<processing-sha>/prepared_acquisition.npz`: normalized frames and Boolean annotations used by the numerical workflow, with `manifest.csv` and `provenance.json`.

The pipeline reads the archive every run and creates these inspection snapshots without overwriting the source. All private generated data are ignored by Git.
