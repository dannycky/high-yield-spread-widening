#!/usr/bin/env bash
# Rebuild every result and figure from matched_panel.parquet:
#   01_eda.ipynb -> figures 01-05, eda_summary.json
#   02_ml.ipynb  -> figures 06-09, ml_summary.json, ml_test_rankings.parquet
#   make_headline_figure.py -> figure 00
#   03_economic_value.ipynb -> figure 10, economic_summary.json
#   04_explanations.ipynb -> figure 11, explanations_summary.json, bond_reasons.parquet
#   05_ranking_and_retraining.ipynb -> figure 12, ranking_summary.json
# The panel itself comes from match_panel.py and the raw data (see README).
#
# Usage: ./run.sh            (PYTHON=python3.12 by default; override with PYTHON=...)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.12}"
VENV=.venv

if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating $VENV with $PYTHON"
    "$PYTHON" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet -r requirements.txt

# Run notebooks on this venv's interpreter even if the user has their own "python3" kernel:
# kernels in JUPYTER_PATH take precedence over user-level ones.
"$VENV/bin/python" -m ipykernel install --sys-prefix --name python3 >/dev/null
export JUPYTER_PATH="$PWD/$VENV/share/jupyter"

# The data are not in the repo: stop early with a clear message instead of failing mid-notebook.
if [ ! -f matched_panel.parquet ]; then
    echo "matched_panel.parquet not found. Build it first with match_panel.py (see README, 'Getting the data')." >&2
    exit 1
fi
if [ ! -f openap_prior_month.parquet ] && [ -z "${OPENAP_PREDICTORS_PARQUET:-}" ]; then
    echo "Set OPENAP_PREDICTORS_PARQUET to the OpenAP predictors file (see README, 'Getting the data')." >&2
    exit 1
fi

# Warn if the panel is not the one the published results were computed from.
"$VENV/bin/python" - <<'EOF'
import hashlib, json, pathlib
recorded = json.loads(pathlib.Path("ml_summary.json").read_text())["data_checksum"]["matched_panel_sha256"]
actual = hashlib.sha256(pathlib.Path("matched_panel.parquet").read_bytes()).hexdigest()
if actual == recorded:
    print("Panel checksum matches the published results.")
else:
    print("WARNING: matched_panel.parquet differs from the panel behind the published results;"
          " expect different numbers (the raw bond file may have been updated).")
EOF

run_notebook() {
    echo "Running $1"
    "$VENV/bin/python" -m jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$1"
}

# The study itself.
run_notebook 01_eda.ipynb
run_notebook 02_ml.ipynb
echo "Drawing the headline figure"
"$VENV/bin/python" make_headline_figure.py

# Extensions, which read the study's saved results and never change them.
run_notebook 03_economic_value.ipynb
run_notebook 04_explanations.ipynb
run_notebook 05_ranking_and_retraining.ipynb
echo "Done. Results: *_summary.json, ml_test_rankings.parquet, figures/"
