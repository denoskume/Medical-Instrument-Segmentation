# Dataset

A single fluoroscopic acquisition contains paired manual instrument annotations.

| Property | Value |
|---|---|
| Number of images | 10 |
| Image resolution | 512 × 512 pixels |
| Frame numbers | 201–291 |
| Frame interval | 10 |
| Instruments | Guidewire and microcatheter |
| Segmentation type | Binary |
| Annotation tolerance | 2-pixel radius dilation |

Both instrument annotations are combined into a single foreground class.

Source: [`data/raw/catheter.zip`](../data/raw/catheter.zip). See the [dataset documentation](../data/README.md) for file structure and storage conventions.

Explore the images and reference masks in [Streamlit — Dataset](https://medical-instrument-segmentation.streamlit.app/?view=dataset).
