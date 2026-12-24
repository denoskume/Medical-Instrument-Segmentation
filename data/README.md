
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

The repository includes the acquisition and recorded results for research and educational use.

## Image metadata

The distributed ZIP contains only the 10 PNG frames and 20 TIFF tracings. The images were re-encoded without source file paths or embedded editing metadata. Decoded pixels were checked against the acquisition using Pillow and OpenCV. Use the current ZIP with the corresponding reference transcript for strict verification.

## Storage contract

- `raw/`: source ZIP; immutable.
- `interim/<archive-sha>/<backend>/decoded_acquisition.npz`: decoded samples and separate guidewire/microcatheter tracings.
- `processed/<archive-sha>/<backend>/<processing-sha>/prepared_acquisition.npz`: normalized frames and Boolean annotations used by the numerical workflow, with `manifest.csv` and `provenance.json`.

The pipeline reads the archive every run and creates these inspection snapshots without overwriting the source. Intermediate and processed snapshots are ignored by Git; the source archive is explicitly tracked.
