#!/bin/bash
# All figures of the thesis from the tables (and the datasets for the Data chapter).
# Usage: figures/make_all.sh TABLES DATA OUTPUT
set -euo pipefail
mkdir -p "$3"
TABLES=$(cd "$1" && pwd) DATA=$(cd "$2" && pwd) OUT=$(cd "$3" && pwd)
cd "$(dirname "$0")"
python data_figures.py "$DATA" "$OUT"
for script in monthly_figure decomposition_figure results_heatmap economic_figures hedging_figures \
              sensitivity_figure tft_groups_figure appendix_market_figures; do
  python "$script.py" "$TABLES" "$OUT"
done
