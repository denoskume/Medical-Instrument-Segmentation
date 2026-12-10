# Dataset and Storage

The source acquisition is available in this public repository at `data/raw/catheter.zip`. Expected acquisition: ten grayscale fluoroscopic frames (201, 211, …, 291), 512 × 512, and two TIFF tracings per frame.

```text
catheter/
  frame_201.png
  201_GuideWire.tiff
  201_MicroCath.tiff
  ...
```

The source archive and selected derived research results are publicly accessible in the repository. Streamlit provides recorded numerical results by default; image exploration is available when a completed pipeline run and its review arrays are present. Synthetic fixtures under `tests/fixtures/` serve software regression only.

The repository is intended for research and educational use, not clinical use. Public availability is distinct from any applicable third-party data licensing terms.

## Storage contract

- `raw/`: source ZIP; immutable.
- `interim/<archive-sha>/<backend>/decoded_acquisition.npz`: decoded samples and separate guidewire/microcatheter tracings.
- `processed/<archive-sha>/<backend>/<processing-sha>/prepared_acquisition.npz`: normalized frames and Boolean annotations used by the numerical workflow, with `manifest.csv` and `provenance.json`.

The pipeline reads the archive every run and creates these inspection snapshots without overwriting the source. Intermediate and processed snapshots are ignored by Git; the source archive is explicitly tracked.
