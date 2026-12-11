# Architecture and dependency boundaries

The command-line workflow is responsible for data ingestion, training, decoding and durable artifacts. Streamlit reads completed runs and invokes reusable processing and analysis operators; it does not duplicate model training.

| Layer | Package | Responsibility |
|---|---|---|
| Acquisition | `fluoroscopy.data` | Ordered source decoding, pair validation, quality audit and data snapshots |
| Processing | `fluoroscopy.processing` | Contrast, spatial filtering and frequency transforms |
| Segmentation | `fluoroscopy.segmentation` | Motion baseline, thresholding, morphology, continuous path search |
| Learning | `fluoroscopy.learning` | Named feature channels, deterministic pixel sampling and guarded temporal folds |
| Evaluation | `fluoroscopy.evaluation` | Metrics, paired studies, statistics, geometry and operator comparison |
| Reporting | `fluoroscopy.reporting` | Pandas table access, Rich presentation, figures, exact PNG export and HTML review |
| Orchestration | `fluoroscopy.pipeline` | Coordinate the numerical stages and artifact lifecycle |
| Entry points | `scripts/`, `experiments/`, `streamlit_app_v2.py` | Execute workflows without embedding their implementation |

```mermaid
flowchart LR
    R[data/raw] --> A[Decode and validate]
    A --> I[data/interim]
    A --> P[data/processed]
    P --> C[Classical experiments]
    P --> F[Feature maps]
    F --> M[Guarded classifier]
    M --> T[Continuous tracing]
    C --> E[Paired evaluation]
    T --> E
    E --> O[outputs/tables and masks]
    O --> S[Streamlit review]
    E --> L[Rich reporting and logs]
```

## Design decisions

- **Editable src-layout:** the CLI, experiments and application import one package. The root contains configuration, documentation and application entry points, not algorithm scripts.
- **Data boundaries:** the source archive remains immutable. Interim arrays retain decoded intensity and separate tracings. Processed data records the actual normalized inputs, expanded labels and parameter digest. Data artifacts do not silently become cached training inputs.
- **Configuration:** `configs/pipeline.yaml`, `configs/model.yaml` and `configs/experiments.yaml` are read at startup; the manifest records their values. Changes are explicit experimental decisions. The default 44-channel schema and deterministic prediction reduction are enforced.
- **Backend scope:** a context variable restores the operator selection even after an error. OpenCV uses explicit footprints, border modes and connectivity. SciPy supplies specialized Gaussian derivatives and convolutions. NumPy performs the simple fixed threshold.
- **Presentation boundary:** Pandas holds full-precision values. Rich renders selected tables while a separate numerical transcript supports recorded-result regression. The HTML reader embeds maintainable CSS/JavaScript templates for offline operation.
- **Completion:** the run status distinguishes running, failed and complete states. Streamlit automatically loads acquisition arrays and associated tables when a completed run is available, falling back to recorded numerical tables only if completed-run artifacts are absent. The source archive and recorded derived outputs are included in the repository.

## Dependency direction

Numerical modules depend on settings and image operators, not on Streamlit. The pipeline composes numerical and reporting modules. CLI and web entry points use the installed package. The repository is the workspace for YAML settings and editable deployment.
