#!/usr/bin/env bash
# Install a local pre-commit hook that automatically re-renders
# figures/faroese-cpt-overview.png, docs/results.md, docs/results-reference.md,
# and results/current-view.json whenever results/ or configs/results-view.json change.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOOK_PATH="${REPO_ROOT}/.git/hooks/pre-commit"

cat > "$HOOK_PATH" <<'HOOK'
#!/usr/bin/env bash
set -euo pipefail

staged=$(git diff --cached --name-only)
if ! printf '%s\n' "$staged" | grep -Eq '^(results/|configs/results-view\.json|configs/base-cpt-suite-.*\.json|experiments/.*\.yaml|scripts/render_results\.py)'; then
  exit 0
fi

# Pick a Python with matplotlib installed
PY=""
for cand in "${RENDER_PYTHON:-}" ".venv-eval/bin/python" "../faroese/.venv/bin/python" "python3"; do
  if [[ -n "$cand" ]] && "$cand" -c "import matplotlib" 2>/dev/null; then
    PY="$cand"
    break
  fi
done

if [[ -z "$PY" ]]; then
  echo "[pre-commit] matplotlib not found locally; skipping auto-render (GitHub Actions will refresh on push)." >&2
  exit 0
fi

echo "[pre-commit] Refreshing standardized results chart, tables, and reference..."
"$PY" scripts/render_results.py --config configs/results-view.json
git add figures/faroese-cpt-overview.png docs/results.md docs/results-reference.md results/current-view.json
HOOK

chmod +x "$HOOK_PATH"
echo "Installed pre-commit auto-render hook at ${HOOK_PATH}"
