# Technical decision register

| ID | Decision and alternatives | Evidence / consequence | Status |
|---|---|---|---|
| ADR-01 | Motion-based baseline before learned classification | The acquisition supports frame subtraction, but its best recorded Dice remains 0.501 on nine frames | Retained for comparison |
| ADR-02 | Gaussian + Butterworth preprocessing | Cumulative downstream Dice rises from 0.199 to 0.387 and then 0.403; the individual parameter optimum is not established | Fixed study settings |
| ADR-03 | Fixed threshold rather than Otsu or GMM | Dice 0.416 versus 0.412 and 0.385; fewer binary mismatches (SAD) | Retained |
| ADR-04 | Span ≥22 px rather than area or larger span | 60.7% fewer false positives than span 0; avoids observed zero-Dice cases of spans 25, 35, 50 | Retained |
| ADR-05 | 44 interpretable feature channels and Extra Trees | Nonlinear pixel classifier and multiscale descriptors address low contrast and sparse foreground; no model-ranking claim | Fixed; V3 family ablation measured, complete-feature discrepancy under revalidation |
| ADR-06 | Held-out pairs with temporal guard | Limits neighboring-frame label leakage; retrospective background still uses all image intensities | Retained with explicit limitation |
| ADR-07 | Beam search rather than independent pixels | Connected instrument prior; fixed-threshold comparison isolates decoder contribution | Retained; paired structural measurements pending |
| ADR-08 | OpenCV for image operators; SciPy for sensitive derivatives | Identical operator/feature outputs on test fixtures; full acquisition equivalence remains a release gate | Implemented |
| ADR-09 | Foreground and topology measures alongside binary errors | Thin instruments require overlap, boundary and continuity measures; pixel spacing unknown | Implemented; acquisition measurements pending |
| ADR-11 | Ordered probability reduction and a single full-feature path | Parallel floating-point addition can be order-dependent; exact probability and mask comparisons are required | Implemented; acquisition rerun pending |
| ADR-12 | Direct NumPy fixed threshold | Acquisition benchmark showed the OpenCV conversion path was slower, with identical masks | Implemented; runtime revalidation pending |
| ADR-10 | CLI computation and Streamlit inspection | Avoid retraining on every interaction; use recorded results | Implemented; public deployment pending |

Each decision refers to the measured evidence in [methodology](../methodology.md), the recorded CSVs or a specified pending experiment. A pending result is not evidence that a choice is optimal.

## Workspace and reporting decisions

**Package boundaries.** Adopt an editable src-layout so the CLI and web app share the same importable algorithms; separate execution scripts from the numerical package. A standalone wheel is not part of this workspace's deployment contract.

**Data provenance.** Keep the source immutable, distinguish decoded tracings from expanded scoring masks, and persist the actual normalized data with source and configuration fingerprints. Recorded derived outputs are included; intermediate and processed snapshots remain local.

**Terminal reporting.** Pandas provides the numerical tables; Rich controls visual hierarchy and rounding. Preserve a separate numerical transcript for comparison against the recorded acquisition. Undefined statistics remain N/A rather than becoming zero.

**Configuration and comments.** Centralize experimental settings in YAML and record effective values in the manifest. Module documentation states the problem, approach and workflow; algorithm comments explain non-obvious choices and constraints. The defaults are the existing study settings, not a new optimization.
