# Per-Run Standardized Evaluation Results (`results/runs/`)

Drop any standardized `summary.json` emitted by `scripts/run_pretraining_eval.sh` (or `scripts/summarize_run.py`) into this folder as `results/runs/<run-id>.json`.

## Automatic update workflow

1. Run the unified evaluation suite on a checkpoint:
   ```bash
   MODEL_PATH=/path/to/hf-checkpoint \
   OUTPUT_DIR=./outputs/my-run \
   RUN_LABEL="Prelude CPT · OpenEuroLLM-faroese · 1 epoch" \
   EXPERIMENT_CONFIG=experiments/prelude-9b-openeurollm-faroese-v1.yaml \
   RECONSTRUCT_HPLT4=1 \
     bash scripts/run_pretraining_eval.sh
   ```
2. Copy `${OUTPUT_DIR}/summary.json` into `results/runs/<run-id>.json` and commit/push.
3. Because `configs/results-view.json` includes `results/runs/*.json` by default:
   - Locally (if you ran `bash scripts/install_hooks.sh`), the `pre-commit` hook automatically runs `python scripts/render_results.py` and stages the refreshed outputs.
   - On GitHub, `.github/workflows/render-results.yml` automatically validates and updates `figures/faroese-cpt-overview.png`, `docs/results.md`, `docs/results-reference.md`, and `results/current-view.json` on push to `main`.

To exclude a specific run from the headline overview without deleting its JSON, add its `label` to `exclude_labels` in `configs/results-view.json`.
