# Scope and acceptance criteria

## Research question

Can guidewire and microcatheter pixels in a single fluoroscopic acquisition be identified more accurately and coherently than by background subtraction alone? The output is one binary instrument mask per frame, not separate instrument identities or a clinical recommendation.

The study is limited to the ten supplied 512 × 512 images (201, 211, …, 291) and their paired TIFF tracings. Frame 201 serves as the classical background reference. No new acquisition, patient population, external dataset or deep learning architecture is introduced.

| Requirement | Acceptance evidence |
|---|---|
| Reproducible image/annotation pairing | Data audit with frame IDs, dimensions, foreground counts and decoded-content hashes |
| Preserve thin structures | Dice, recall, centerline coverage, clDice, HD95 and ASSD; report empty predictions |
| Compare methods fairly | Nine common frames for classical and learned approaches; fixed target convention |
| Explain processing choices | Eight measured classical stages and six component-span settings |
| Explain feature design | Named channel catalogue and fixed-fold feature-family ablation on the same acquisition |
| Assess continuity | Same held-out probabilities decoded by fixed threshold and beam search |
| Preserve numerical behavior | Recorded-output comparison and backend mask equivalence |
| Make results inspectable | Pandas tables, scientific plots, binary masks and Streamlit review |
| Data availability | Recorded numerical results and completed acquisition images can be explored in the application |

## Release gates

A complete study release requires the included acquisition ZIP, a successful local pipeline run, reviewed data audit, metric reproduction, paired backend equivalence and inspection of all ten predictions. New measurements must be labeled as measured, not inferred from previous overlap scores. The feature study is exploratory and must not silently change the fixed model configuration. No clinical or independent generalization claim is supported by this acquisition.
