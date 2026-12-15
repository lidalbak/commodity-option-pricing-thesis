# Deep Learning for Pricing American-style Options on Commodity Futures

Code for the NTNU project thesis (Department of Industrial Economics and Technology Management,
Financial Engineering) by Aksel Normann Antonsen, Lars Ivar Lyngmo Dalbakk and Simen Kristiansen
Sandhaug, supervised by Morten Risstad.

The thesis adapts the merged LSTM–MLP of Vinje et al. (2025) to American options on six commodity
futures (copper, corn, crude oil, gold, lean hogs and wheat), compares it with an American binomial
tree at the 30-day realized volatility (the RV tree) and an MLP that receives only that volatility
(the MLP-RV), and asks whether its more accurate prices are worth anything for delta hedging and for
the threshold trading strategy of Vinje et al. A temporal fusion transformer (Høverstad et al., 2025)
replaces the whole LSTM–MLP, both the LSTM and the dense layers, as a robustness check: it reads the
static inputs and the return window together and prices from its last position, with no dense head.

This repository holds everything needed to produce the results of the thesis, from the supplier's
option files to every table and figure:

| Step | Code | Output |
|---|---|---|
| 1. Data preparation | `commodity_options.intake`, `commodity_options.futures`, `preprocess/` (Rust), `commodity_options.history` | `data/datasets/` |
| 2. Hyperparameter searches and choice | `commodity_options.plans` (`create`, `select`) | `configs/chosen.json` |
| 3. Training (GPU) | `commodity_options.plans`, `commodity_options.train`, `scripts/run_plan.sh` | `plans/`, `results/` |
| 4. Trading and hedging | `commodity_options.trading`, `commodity_options.hedging`, `scripts/run_economics.sh` | `econ/` |
| 5. Tables and figures | `commodity_options.thesis.*`, `figures/` | `tables/`, `figures-out/` |

```
configs/            model settings, the chosen configurations, trading settings, data-builder settings
data/               the Treasury rate table (public); the option and futures data are not included
figures/            one script per thesis figure, reading tables/
preprocess/         Rust builder of the matched datasets (option rows joined to their futures contract)
scripts/            run_plan.sh (training on GPUs), run_economics.sh (trading and hedging)
src/commodity_options/
    intake.py       supplier option CSV -> typed table
    futures.py      corrections of the futures settlement files
    history.py      140-return histories and shorter lookbacks
    data.py         datasets, splits, scaling and tensors
    lstm_mlp.py     the LSTM-MLP (main model) and the MLP-RV benchmark
    transformer.py  temporal fusion transformer
    tree.py         American binomial trees (the RV tree)
    baw.py          the Barone-Adesi-Whaley approximation (appendix check against the tree)
    train.py        training and pricing of one window
    plans.py        every training study of the thesis, workers, restart rule, search choice
    trading.py      the threshold strategy on settlement prices
    hedging.py      network and tree deltas, hedging errors, gains and tests
    metrics.py      errors and the Newey-West t statistic
    thesis/         the tables of the thesis
tests/              unit tests and a small end-to-end training test
```

## Installation

Python 3.11 (the thesis used 3.11.17) and, for the data preparation, Rust 1.85 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU torch; for CUDA see below
pip install -e .                          # or set PYTHONPATH=src
pytest                                    # a few seconds on a laptop
```

For training on NVIDIA GPUs, install the CUDA build of the same torch version:

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The Rust builder is compiled once:

```bash
cargo build --release --manifest-path preprocess/Cargo.toml           # gold builder
cargo build --release --manifest-path preprocess/matched/Cargo.toml   # other markets
```

## Data

The data are not included: the option files were provided by our supervisor and the futures prices
come from LSEG (Refinitiv) under a license. Only the public Federal Reserve H.15 table
(`data/frb_h15_treasury_daily.parquet`, 1-month constant-maturity Treasury yield) is in the
repository. Place the data as follows (all paths are relative to the repository root):

```
data/raw/<commodity>.csv                       supplier option files (one per market)
data/futures/<commodity>/futures_daily.parquet futures settlements, one row per contract and day
data/frb_h15_treasury_daily.parquet            included
```

**Option files.** Daily end-of-day records with the columns `""`, `Trade.Date`, `Put.Call`,
`Strike.Price`, `Contract.Year`, `Contract.Month`, `Contract.Day`, `Settlement`, `Open.Interest`,
`Total.Volume`, `Delta`, `Implied.Volatility`, `Last.Trade.Date`, `ttm`. The SHA-256 of each file is
recorded in the datasets (`source_file_id`), so a different file is detected.

**Futures files.** Daily histories of every delivery month, downloaded from LSEG Workspace (Data
Library, daily interval, exchange and manual corrections) with the fields `SETTLE`, `TRDPRC_1`,
`ACVOL_UNS` and `OPINT_1`, and stored with the columns `ric`, `date`, `contract_id`
(`<exchange>:<product>:<YYYY-MM>`) and those fields. The download client is not part of this
repository, since it needs an LSEG account. Two corrections follow the download:

```bash
# Copper: LSEG quotes HG in cents per pound until 27 May 2013 and in dollars per pound after.
python -m commodity_options.futures units configs/preprocessing/copper-futures-units.json \
    data/futures/copper-native/futures_daily.parquet data/futures/copper/futures_daily.parquet
# Crude oil: drop the stale settlement dated Good Friday 2015, when NYMEX was closed.
python -m commodity_options.futures drop data/futures/crudeoil-v1/futures_daily.parquet \
    data/futures/crudeoil/futures_daily.parquet --record "CLK5^1 2015-04-03"
```

## 1. Data preparation

```bash
# Supplier CSV -> typed option table (all markets except gold, whose builder reads the CSV)
for c in copper corn crudeoil leanhogs wheat; do
  python -m commodity_options.intake data/raw/$c.csv data/options/$c/normalized.parquet
done

# Matched datasets: each option joined to its own futures contract, with 30 earlier returns,
# the lagged Treasury rate and the sample rules of the Data chapter (written to data/datasets/)
B=preprocess/target/release; M=preprocess/matched/target/release
for config in copper-matched corn-matched wheat-matched leanhogs-matched \
              crudeoil-matched crudeoil-market; do        # crudeoil-market: futures before the correction
  $M/commodity-matched-preprocess configs/preprocessing/$config.json
done
$B/commodity-preprocess configs/preprocessing/gold-matched.json
$B/commodity-preprocess configs/preprocessing/gold-140.json      # gold: 140 returns directly

# 140 earlier returns (the training data) and the shorter lookbacks of the search
for c in copper corn wheat leanhogs; do
  python -m commodity_options.history extend data/datasets/$c-matched data/futures/$c/futures_daily.parquet data/datasets/$c-140
done
python -m commodity_options.history extend data/datasets/crudeoil-matched-v2 \
    data/futures/crudeoil/futures_daily.parquet data/datasets/crudeoil-140
for c in copper corn crudeoil gold leanhogs wheat; do
  for n in 30 60 100; do python -m commodity_options.history shorten data/datasets/$c-140 $n data/datasets/$c-$n; done
done
```

The datasets used by the models are `data/datasets/<commodity>-<lookback>`; the trading and hedging
use the matched datasets `data/datasets/<commodity>-matched` as market data (all settlements, also
of options without 140 earlier returns, for the next-day prices of the hedges and the valuation of
held options). Crude oil's market data, `crudeoil-matched`, are built from the futures file before
the Good Friday correction (`configs/preprocessing/crudeoil-market.json`, reading
`data/futures/crudeoil-v1/futures_daily.parquet`), as in the thesis; that file
lacks the 58,848 option-days of April and May 2015 whose return windows span the stale record, so they
are not traded or hedged. The models use the corrected `crudeoil-matched-v2`. In the thesis, corn's
140-return dataset was built by the Rust builder directly; `history extend` gives the same rows and
windows (its stored 140-return volatility differs by at most 2e-16, and training recomputes the
30-return volatility from the windows).

## 2. Searches and the chosen configurations

Both searches train 150 candidates once per market (seed 17) on November 2011 to October 2014 and
validate on November and December 2014. Candidate c000 is the configuration of Vinje et al. (LSTM–MLP)
or Høverstad et al. (transformer); the others are seeded draws from the spaces in `plans.py`.

```bash
python -m commodity_options.plans create lstm-search --data data/datasets --output plans/lstm-search
python -m commodity_options.plans create tft-search  --data data/datasets --output plans/tft-search
scripts/run_plan.sh plans/lstm-search "0 1" 8           # see Training on GPUs
scripts/run_plan.sh plans/tft-search  "0 1" 8
python -m commodity_options.plans select plans/lstm-search --output tables/search-lstm
python -m commodity_options.plans select plans/tft-search  --output tables/search-tft
```

`select` ranks the candidates by validation loss in each market; the common choice has the lowest
mean rank (LSTM–MLP: c129, transformer: c146) and the per-market choice the lowest loss in that
market. The choices are stored in `configs/chosen.json`, which the other studies read.

## 3. Training

Each study is a plan of training runs. A run trains the network(s) of one market and window
(36 training months, one validation month, one test month; 91 test months from January 2015 to
July 2022) with Adam, a learning rate multiplied by `lr_gamma` each epoch, at most 200 epochs and early
stopping after 20 epochs without a lower validation loss, and prices the test month with the network
and the RV tree.

| Study | Runs | Thesis |
|---|---:|---|
| `lstm-search`, `tft-search` | 900 each | searches (Method, Appendix B and C) |
| `lstm-main` | 1,638 | the LSTM–MLP, seeds 17, 29, 43 (all Results) |
| `mlp-rv` | 1,638 | the MLP-RV with the same settings |
| `lstm-seeds` | 3,276 | six further seeds |
| `lstm-sensitivity` | 3,456 | one change at a time, 96 windows, seeds 17 and 29 (Appendix B) |
| `lstm-per-commodity` | 1,638 | each market's own search choice |
| `lstm-traded-only` | 1,638 | trained only on options that traded |
| `lstm-weighted` | 1,638 | traded options get half of the loss weight |
| `tft-main` | 1,638 | the transformer |

```bash
python -m commodity_options.plans create lstm-main --data data/datasets --output plans/lstm-main
scripts/run_plan.sh plans/lstm-main "0 1" 8
# Restart rule: a run whose lowest training MSE stays above half of its first epoch's is trained
# again with seed + 1000 (then + 2000, ...). Repeat until no run is left:
python -m commodity_options.plans restart plans/lstm-main && scripts/run_plan.sh plans/lstm-main-restart-1 "0 1" 8
# Final run of every task (following restarts) -> results/
python -m commodity_options.plans merge plans/lstm-main results/lstm-main
```

A single run can also be trained directly: `python -m commodity_options.train plans/lstm-main/configs/copper/2015-01/common-s17.json`.

### Training on GPUs

* The thesis trained on NVIDIA RTX PRO 6000 Blackwell GPUs (whole GPUs and MIG partitions), with 8
  workers per GPU sharing it under CUDA MPS. The networks are small, so one worker uses only a
  fraction of a GPU; `scripts/run_plan.sh PLAN "GPU_IDS" WORKERS_PER_GPU` starts the workers
  (worker k of n trains runs k, k + n, ...), and `MPS=1` starts the MPS daemon first. Start with
  4 to 8 workers per GPU and check `nvidia-smi`; a worker needs about 1 to 3 GB of GPU memory.
* Finished runs are skipped, so the script can simply be started again after an interruption or on
  another machine with the same plan folder. Failed runs are listed in `<plan>/failures/` and are
  retried by the next start.
* Summed over runs, one study of 1,638 LSTM–MLP runs needed about 170 hours of training time
  (MLP-RV 115, transformer 351, sensitivity 357, six seeds 342; Appendix E). With 16 workers on two
  GPUs that is roughly half a day per study.
* Without a GPU, set `"device": "cpu"` in `configs/lstm_mlp.json` and `configs/tft.json` before
  creating the plans (or pass `--device cpu` to `commodity_options.train`). This is slow, but useful
  for single windows.

### Reproducibility

Training is deterministic (seeded, `torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG`).
On the same GPU model and software, a run reproduces bit for bit; we checked this for every model
type of the thesis (LSTM–MLP, MLP-RV, transformer, traded-only and weighted training, crude oil's price
changes and a per-market configuration) against the code that produced the thesis. On a different GPU
model the floating-point reductions differ, and with the high learning rates the individual runs then
differ too; the conclusions rest on means over windows and seeds (the nine-seed results in Appendix D
show how much a single seed varies). Everything after training (trees, trading, hedging, tables) is
exactly reproducible on any machine.

## 4. Trading and hedging

```bash
scripts/run_economics.sh lstm-main 17 29 43
MODEL=tft_mlp VARIANTS=all scripts/run_economics.sh tft-main 17 29 43
VARIANTS="all all-nospread traded traded-nospread" scripts/run_economics.sh lstm-traded-only 17 29 43
VARIANTS="all all-nospread traded traded-nospread" scripts/run_economics.sh lstm-weighted 17 29 43
VARIANTS=all scripts/run_economics.sh lstm-per-commodity 17 29 43
VARIANTS=all scripts/run_economics.sh lstm-seeds 53 61 71 79 89 97
# The naive reference traded on the seed-17 bundles (Appendix D)
for c in copper corn crudeoil gold leanhogs wheat; do
  python -m commodity_options.trading evaluate econ/lstm-main/bundles/$c-17 --naive \
    --output econ/lstm-main/trading/naive/$c-17
done
```

For each market and seed, `run_economics.sh` joins the test predictions of the network and the RV
tree to the market data (`trading bundle`), runs the threshold strategy (`configs/trading.json`:
15 percent threshold, 0.005 percent of the cash per position, a proxy spread of 50 basis points
around the settlement) on all options and on the restricted sets of Appendix D, computes the
network's deltas by central differences of its saved checkpoint, the RV tree's and the IV tree's
deltas, and the one-session and 20-session hedging errors and their tests. Trading and hedging run on
the CPU: with 12 cores about 30 minutes per study of three seeds, plus a few hours once for the
trees' deltas and the IV tree's implied volatilities, which depend only on the option rows and are
cached in `econ/cache` for all studies.

## 5. Tables and figures

```bash
python -m commodity_options.thesis.pricing   --results results --data data/datasets --output tables
python -m commodity_options.thesis.economics --econ econ --data data/datasets --output tables
python -m commodity_options.thesis.data_tables --data data/datasets --output tables
python -m commodity_options.thesis.compute plans --output tables
python -m commodity_options.thesis.text_numbers --data data/datasets --results results --output tables
figures/make_all.sh tables data/datasets figures-out
```

| Thesis | Output |
|---|---|
| Table data-cleaning, data-descriptive, data-liquidity; figures of the Data chapter | `data_cleaning.csv`, `data_descriptive.csv`, `data_liquidity.csv`; `figures/data_figures.py` |
| Table method-search, app-hyper-choices, the transformer search (Appendix C) | `search-lstm/`, `search-tft/` (`plans select`) |
| Table results-overall, results-tests, results-wins; Figure results-monthly, results-decomposition | `overall.csv`, `tests.csv`, `wins.csv`, `monthly.csv` |
| Table results-naive | `naive.csv` |
| Figure results-groups | `groups.csv` |
| Figure results-hedging-markets, results-trading-groups; Table results-trading, results-hedging | `hedging.csv`, `trading.csv`, `groups_economics.csv` |
| Table results-where, app-trading (restricted sets) | `groups_economics.csv`, `universes.csv` |
| Table results-traded, results-liquidity | `traded.csv`, `liquidity_pricing.csv`, `liquidity_economics.csv` |
| Table results-percom, Figure results-sensitivity, Table app-sens | `per_commodity.csv`, `per_commodity_economics.csv`, `sensitivity.csv` |
| Table results-tft, app-tft-econ, Figure results-tft-groups | `transformer.csv`, `transformer_groups.csv`, `transformer_economics.csv`, `hedging_groups_tft.csv` |
| Table app-seeds | `seeds.csv`, `seed_economics.csv`, `seed_means.csv` (the two mean rows) |
| Figure results-hedging (by year), appendix figures by market | `hedging_groups.csv`, `pricing_bins.csv`, `hedging_bins.csv`, `trading_bins.csv` |
| Table app-baw (Barone-Adesi-Whaley against the RV tree) | `baw.csv` |
| Table app-compute | `compute.csv` (the thesis table adds earlier studies of the project) |
| The naive reference in trading (Appendix D) | `naive_trading.csv` |
| Numbers given only in the text: futures band width, range of the rates, non-positive crude oil strikes, crude oil outside the plotted range (Data chapter); training rows of the traded-only network (Results 5.5) and under the 250,000-row cap (Appendix B); variation of a window's error across seeds (Appendix A) | `text_numbers.csv` |
| The three wheat sessions in March 2022 (Appendix D) | `econ/lstm-main/hedging-s17/report/largest_sessions.csv` |
| The transformer search against the original configuration (Appendix C) | `search-tft/common_ranking.csv`, `search-tft/chosen_by_commodity.csv` |
| Numbers in the text: test observations (Table results-overall), years in which the tree is more accurate (Results 5.2), median relative error far out of the money (Appendix D), the transformer's delta at the strike (Results 5.5), far out-of-the-money signals and trading activity (Results 5.3) | `overall.csv` (observations), `yearly.csv`, `relative_errors.csv`, `delta_at_strike.csv`, `activity.csv` |

## How this code was checked

The code was cleaned up from the research code after the thesis results were produced, and checked
against those results (stored runs and outputs of the thesis):

* `plans create` reproduces all 18,360 stored training configurations of the ten studies, including
  the 150 random candidates of both searches, and `plans select` reproduces both choices (c129 and the
  six per-market choices; c146 with mean rank 12.2 against 33.2 for the recipe).
* Training reproduces the original code bit for bit on the same GPU for every model type (see
  Reproducibility).
* The data steps reproduce the stored files: the typed option table and the corrected futures files
  byte for byte, the 140-return and shorter-lookback datasets row for row.
* Trading and hedging reproduce the stored daily returns, hedging pairs, gains and test statistics
  exactly; `run_economics.sh` was run for all seven studies with economic results.
* Every table of the thesis that is computed from data (Data chapter, Results, Appendices A to E)
  reproduces the printed numbers, and the figure scripts redraw all 14 figures of the thesis.
* Moneyness groups and bins leave out the 703 crude oil option-days with a strike at or below zero,
  where ln(F/K) is undefined.

## References

* Vinje et al. (2025). Merged LSTM-MLP for option valuation. *Quantitative Finance*.
  doi:10.1080/14697688.2025.2493965
* Høverstad et al. (2025). Transformers vs. LSTM-MLP for option pricing. *AIMS Mathematics*.
  doi:10.3934/math.20251193
