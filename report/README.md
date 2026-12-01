# Updated IEEE report

This report supersedes the original cylinder-only PD/Cartesian-path document.
It covers the released online point-cloud stack, procedural object families,
friction-cone load LPs, **Bi-RRT for all arm stages**, inverse-dynamics MPC,
jaw force feedback, hand-relative error-state Kalman filtering, persistent
innovation-based suspected-slip detection, and visual endpoint corrections.

## Read or edit

- `main.pdf`: compiled 10-page IEEE conference-style report.
- `main.tex`: editable LaTeX source.
- `overleaf.zip`: self-contained Overleaf upload, with `main.tex` at ZIP root.

Upload `overleaf.zip` to Overleaf, choose `main.tex` as the main document, and
select **pdfLaTeX**. IEEEtran and the required standard packages are available
there. Figures, references and generated tables are included; no external data
download, bibliography build, shell escape or Python execution is needed to
compile. Copying only the `.tex` source also requires the `figures/` and `data/`
folders. The archive excludes environments, credentials, old experiments and
TeX intermediate products.

## Regenerate locally

From the repository root, using its Python dependencies and a TeX installation
with IEEEtran, algorithm and algpseudocode:

```bash
MPLBACKEND=Agg python report/scripts/make_figures.py
bash report/scripts/build_report.sh
python report/scripts/check_report.py
python report/scripts/package_overleaf.py
```

The figure script rebuilds scientific plots and data-derived table rows from the
included traces. If the repository's `docs/media/manipulation.gif` is present,
it also extracts the six-panel sequence from that recording. Otherwise the
already included sequence raster is retained. Python is needed only for
regeneration/checking, not Overleaf compilation.

For visual review:

```bash
pdftoppm -r 120 -png report/main.pdf report/build/page
```

## Measurement provenance

- `data/system_validation.json`: four retained headless family trials with
  explicit family and seed 5. These measurements predate release-only cleanup.
- `data/showcase_trace.json`: the separate recorded current-stack execution
  with default random-family selection and seed `4179554139`.
- `data/showcase_truth_audit.json`: independent, evaluation-only relative-motion
  audit at the nearest logged hand/object pose samples in that same recording.
- `data/tracking_trace.csv` and `tracking_trace_metrics.json`: matching 400-solve,
  seven-joint sinusoid trace and timing metrics. This repetition's timing differs
  slightly from the earlier summary retained in `mpc_tracking.json`.
- `data/slip_trace.csv` and `slip_trace_metrics.json`: controlled 20 Hz synthetic
  camera sequence with a modeled 200 ms delivery delay.
- `data/provenance.json`: source/data SHA-256 manifest.
- `data/report_checks.json`: actual compilation and data-consistency checks.

Recorded video wall time includes rendering/encoding and concurrent workload;
it is not substituted for the headless execution measurements. Synthetic
capture-time detector latency is not claimed as integrated-camera latency.
The previous release's 60-test pass is identified as prior validation, not as a
new test run performed for this documentation update. No new manipulation
trials or controlled ablations are claimed.

The report credits EECS 465 / ROB 422 as independent educational inspiration and
retains PR2 model attribution. It does not claim university endorsement.
