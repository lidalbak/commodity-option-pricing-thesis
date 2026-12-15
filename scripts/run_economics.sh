#!/bin/bash
# Trading and hedging of one study: bundles, the strategy and its variants, network deltas,
# hedging pairs and reports, for every market and seed.
#
#   scripts/run_economics.sh lstm-main 17 29 43
#
# Environment (defaults in brackets): RESULTS [results] merged studies, DATA [data/datasets],
# RAW [data/raw] supplier CSVs, H15 [data/frb_h15_treasury_daily.parquet], ECON [econ],
# MODEL [lstm_mlp] network of the study, JOBS [6] markets in parallel, VARIANTS [all six] trading
# variants, KEEP_PAIRS [0] keep the hedging pairs.
set -euo pipefail
STUDY=$1; shift
SEEDS=${*:-17 29 43}
RESULTS=${RESULTS:-results} DATA=${DATA:-data/datasets} RAW=${RAW:-data/raw}
H15=${H15:-data/frb_h15_treasury_daily.parquet} ECON=${ECON:-econ} MODEL=${MODEL:-lstm_mlp} JOBS=${JOBS:-6}
VARIANTS=${VARIANTS:-all all-nospread traded traded-nospread no_deep_otm calls_moneyness_80}
OUT=$ECON/$STUDY
CONFIGS=$(cd "$(dirname "$0")/../configs" && pwd)
export RESULTS DATA RAW H15 OUT MODEL STUDY CONFIGS VARIANTS
log() { echo "$(date -u +%FT%TZ) $*"; }

trade() {
  set -euo pipefail
  c=${1%%:*} s=${1##*:} b=$OUT/bundles/$c-$s
  raw=()
  # The thesis valued held options on days they leave the data with the supplier files of these markets.
  case $c in copper|corn|crudeoil|gold) raw=(--raw "$RAW/$c.csv") ;; esac
  [ -f "$b/market.parquet" ] || python -m commodity_options.trading bundle --runs "$RESULTS/$STUDY" --seed "$s" \
    --commodity "$c" --market "$DATA/$c-matched" --h15 "$H15" "${raw[@]}" --output "$b"
  for v in $VARIANTS; do
    o=$OUT/trading/$v/$c-$s; [ -f "$o/metrics.parquet" ] && continue
    args=(--output "$o")
    case $v in *-nospread) args+=(--config "$CONFIGS/trading-nospread.json") ;; esac
    case ${v%-nospread} in all) ;; *) args+=(--universe "${v%-nospread}" --market "$DATA/$c-matched") ;; esac
    python -m commodity_options.trading evaluate "$b" "${args[@]}" > /dev/null
  done
  echo "trading $c $s done"
}
export -f trade

for s in $SEEDS; do
  for c in copper corn crudeoil gold leanhogs wheat; do echo "$c:$s"; done
done | xargs -P "$JOBS" -n 1 bash -c 'trade "$0"'
log "$STUDY: trading done"

for s in $SEEDS; do
  # Each run prices with the dataset recorded in its configuration.
  python -m commodity_options.hedging deltas --runs "$RESULTS/$STUDY" --seed "$s" --output "$OUT/deltas-s$s"
  python -m commodity_options.hedging build --bundles "$OUT/bundles" --seed "$s" --market "$DATA" \
    --deltas "$MODEL=$OUT/deltas-s$s" --output "$OUT/hedging-s$s" --cache "$ECON/cache"
  python -m commodity_options.hedging report "$OUT/hedging-s$s" > /dev/null
  # The pairs take about 1 GB per seed; the report keeps everything the tables need.
  [ "${KEEP_PAIRS:-0}" = 1 ] || rm -rf "$OUT/hedging-s$s/pairs"
  log "$STUDY: hedging seed $s done"
done
