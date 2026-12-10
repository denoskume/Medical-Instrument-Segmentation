# Validation procedure

Run from the repository root with the included acquisition archive.

```powershell
python scripts/run_pipeline.py
python scripts/verify_results.py --strict-source
python scripts/run_benchmark.py --full
python -m experiments.feature_ablation
python scripts/verify_experiments.py
python -m pytest -q -W error::RuntimeWarning
```

`scripts/verify_results.py` checks the recorded console values at their printed precision; it reports the source ZIP SHA-256 separately. Use `--strict-source` to require byte-identical archive provenance. Recompression can alter that digest without altering decoded images; equality of printed metrics alone does not establish image identity.

`scripts/run_benchmark.py --full` checks both backends on the same source, comparing decoded images, annotations, classical and learned masks, held-out probabilities and threshold masks exactly, and numerical metric tables within 1e-12 tolerance. The operator benchmark uses acquisition images and annotation geometry, not an unrelated dataset. Test fixtures cover boundary handling, masks and feature equivalence; they are not medical data or scientific evidence.

Review `data_audit.csv`, `validation_folds.csv`, `trial_analysis.csv`, `span_analysis.csv` and `paired_method_analysis.csv`. Verify all ten output PNG masks and inspect frame 221 and frame 291 in Streamlit or the offline review. Check empty predictions and valid boundary-distance counts before interpreting geometric averages. Review the exploratory feature study without using its results to claim independent generalization.

The [software check record](validation/software_checks.json) is a historical fixture-based regression record from an earlier verification environment, including the 44-channel ablation agreement. Its source-distribution and runtime status fields describe that earlier environment, not the current public repository. It is not evidence of medical performance. The acquisition archive and recorded outputs are included in the repository. To verify the recorded acquisition results independently, run the acquisition commands above. Streamlit can be launched locally; an online deployment requires a hosting configuration.

`scripts/verify_experiments.py` requires matching archive hashes and frame identifiers; it compares complete-feature probabilities and traced masks exactly. It reports per-frame probability and pixel differences rather than relaxing numerical tolerances. An infinite signal-quality metric is preserved, and population standard deviation is undefined when any value is infinite. Counts of finite, infinite and missing values are exported in `descriptive_statistics.csv`.

## Architecture and reporting acceptance

- The editable package installs without path injection; source modules are under `src/fluoroscopy`.
- The main CLI persists raw-derived interim arrays and exact prepared data, leaves the input ZIP unchanged, and creates a completion marker.
- Rich summaries do not replace the numerical transcript under `outputs/logs/run_log.txt`; the transcript is independently verified.
- Each derived table is under `outputs/tables`; probability arrays are under `outputs/arrays` and PNG masks under `outputs/masks`.
- The software record separates cross-version fixture comparisons from medical-acquisition validation.

For a numerical mismatch, run `python scripts/diagnose_results.py` after the full benchmark and feature study. The diagnostic aligns rows by frame/method identifiers and persists every differing cell.
