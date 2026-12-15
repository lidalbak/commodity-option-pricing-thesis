"""Plans of training runs for every study in the thesis, the workers that run them, the
restart rule and the choice of configuration from a first-period search.

A plan folder holds manifest.json (the list of runs), configs/<run>.json, and, once
trained, trials/<run>/ (see commodity_options.train), done/<run>.json and failures/.

    python -m commodity_options.plans create STUDY --data DATA --output plans/STUDY
    python -m commodity_options.plans work plans/STUDY [--worker K --workers N]
    python -m commodity_options.plans restart plans/STUDY
    python -m commodity_options.plans merge plans/STUDY results/STUDY
    python -m commodity_options.plans select plans/lstm-search --output results/lstm-search

DATA holds one dataset folder per market and lookback, named <commodity>-<lookback>
(for example data/datasets/copper-60; see preprocess/README.md).
"""

import argparse
from datetime import date, timedelta
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import polars as pl

from .io import atomic_json, canonical_sha256, code_revision, load_json, now

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
COMMODITIES = ["copper", "corn", "crudeoil", "gold", "leanhogs", "wheat"]
FIRST_TEST, LAST_TEST = date(2015, 1, 1), date(2022, 7, 1)
MAIN_SEEDS, EXTRA_SEEDS = (17, 29, 43), (53, 61, 71, 79, 89, 97)
# The first-period search trains on November 2011 to October 2014 and validates on
# November and December 2014, before the first test month.
SEARCH_WINDOW = {
    "train_start": "2011-11-01",
    "train_end": "2014-10-31",
    "validation_end": "2014-12-31",
    "test_end": "2015-01-31",
}

# LSTM-MLP search space; candidate c000 is the configuration of Vinje et al. (2025).
LSTM_SAMPLER_SEED = 20261109
LSTM_SPACE = {
    "learning_rate": ("log_uniform", 1e-4, 1e-1),
    "lr_gamma": ("choice", [0.85, 0.9, 0.91, 0.95, 0.99, 1.0]),
    "batch_size": ("choice", [1024, 2048, 4096, 8192]),
    "lstm_hidden": ("choice", [4, 8, 16, 32, 64]),
    "lstm_layers": ("choice", [1, 2, 3, 4]),
    "dense_width": ("choice", [50, 100, 200, 400]),
    "dense_depth": ("choice", [2, 3, 4, 5, 6]),
    "weight_decay": ("choice", [0.0, 1e-6, 1e-5, 1e-4]),
    "leaky_slope": ("choice", [0.01, 0.05, 0.1, 0.2]),
    "batch_norm_momentum": ("choice", [0.5, 0.9, 0.99]),
    "lookback": ("choice", [30, 60, 100, 140]),
}
LSTM_PAPER = {
    "learning_rate": 0.057,
    "lr_gamma": 0.91,
    "batch_size": 4096,
    "lstm_hidden": 8,
    "lstm_layers": 3,
    "dense_width": 200,
    "dense_depth": 4,
    "weight_decay": 0.0,
    "leaky_slope": 0.05,
    "batch_norm_momentum": 0.9,
    "lookback": 140,
}

# Transformer search space; candidate c000 is the recipe of Hoeverstad et al. (2025). The
# dense layers are drawn as well but not used by the transformer; drawing them keeps the
# random draws equal to those of the thesis.
TFT_SAMPLER_SEED = 20261204
TFT_SPACE = {
    "learning_rate": ("log_uniform", 1e-4, 1e-2),
    "lr_gamma": ("choice", [0.9, 0.95, 0.965, 0.98, 1.0]),
    "batch_size": ("choice", [64, 128, 256, 512]),
    "tft_dimensions": ("choice", [16, 32, 64, 128]),
    "tft_heads": ("choice", [1, 2, 4, 8]),
    "tft_layers": ("choice", [1, 2, 3]),
    "tft_dropout": ("choice", [0.0, 0.05, 0.1, 0.13, 0.2, 0.3]),
    "dense_depth": ("choice", [2, 3, 4]),
    "dense_width": ("choice", [64, 128, 256, 512]),
    "weight_decay": ("choice", [0.0, 1e-6, 1e-5, 1e-4]),
    "lookback": ("choice", [30, 60, 100, 140]),
}
TFT_RECIPE = {
    "learning_rate": 0.0028,
    "lr_gamma": 0.965,
    "batch_size": 128,
    "tft_dimensions": 64,
    "tft_heads": 4,
    "tft_layers": 2,
    "tft_dropout": 0.13,
    "weight_decay": 0.0,
    "lookback": 140,
}
TFT_SETTINGS = ("learning_rate", "lr_gamma", "batch_size", "tft_dimensions", "tft_heads",
                "tft_layers", "tft_dropout", "weight_decay")

STUDIES = {
    "lstm-search": "First-period search of the LSTM-MLP, 150 candidates, seed 17",
    "lstm-main": "Chosen LSTM-MLP in all 546 windows, seeds 17, 29 and 43",
    "mlp-rv": "MLP-RV with the chosen settings in all windows, seeds 17, 29 and 43",
    "lstm-seeds": "Chosen LSTM-MLP in all windows, six further seeds",
    "lstm-sensitivity": "One change at a time around the chosen LSTM-MLP, 96 windows, seeds 17 and 29",
    "lstm-per-commodity": "Each market's own best search candidate in all windows, seeds 17, 29 and 43",
    "lstm-traded-only": "Chosen LSTM-MLP trained only on traded options, all windows, three seeds",
    "lstm-weighted": "Chosen LSTM-MLP with half of the loss weight on traded options, all windows",
    "tft-search": "First-period search of the transformer, 150 candidates, seed 17",
    "tft-main": "Chosen transformer in all windows, seeds 17, 29 and 43",
}


def log(message):
    print(f"{now()[:19]} {message}", flush=True)


def evaluation_months():
    months, month = [], FIRST_TEST
    while month <= LAST_TEST:
        months.append(month)
        month = shift_month(month, 1)
    return months


def shift_month(day, offset):
    index = day.year * 12 + day.month - 1 + offset
    return date(index // 12, index % 12 + 1, 1)


def window(test):
    """36 training months, one validation month and the test month."""
    validation = shift_month(test, -1)
    return {
        "train_start": shift_month(validation, -36).isoformat(),
        "train_end": (validation - timedelta(days=1)).isoformat(),
        "validation_end": (test - timedelta(days=1)).isoformat(),
        "test_end": (shift_month(test, 1) - timedelta(days=1)).isoformat(),
    }


def lstm_candidates(count=150):
    rng = random.Random(LSTM_SAMPLER_SEED)
    result = [{"id": "c000", **LSTM_PAPER}]
    while len(result) < count:
        draw = {}
        for key, (kind, *values) in LSTM_SPACE.items():
            if kind == "log_uniform":
                low, high = (math.log10(value) for value in values)
                draw[key] = round(10 ** rng.uniform(low, high), 6)
            else:
                draw[key] = rng.choice(values[0])
        if all(draw != {k: v for k, v in c.items() if k != "id"} for c in result):
            result.append({"id": f"c{len(result):03d}", **draw})
    return result


def tft_candidates(count=150):
    rng = random.Random(TFT_SAMPLER_SEED)
    result = [{"id": "c000", **TFT_RECIPE}]
    for index in range(1, count):
        draw = {"id": f"c{index:03d}"}
        for key, (kind, *values) in TFT_SPACE.items():
            if kind == "log_uniform":
                draw[key] = math.exp(rng.uniform(math.log(values[0]), math.log(values[1])))
            else:
                draw[key] = rng.choice(values[0])
        draw["learning_rate"] = round(draw["learning_rate"], 6)
        del draw["dense_depth"], draw["dense_width"]
        result.append(draw)
    return result


def dataset(data, commodity, lookback):
    path = Path(data).resolve() / f"{commodity}-{lookback}"
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset {path} not found (see preprocess/README.md)")
    return str(path)


def lstm_config(settings, commodity, data, **extra):
    config = {**load_json(CONFIGS / "lstm_mlp.json"), **extra}
    for key in ("learning_rate", "lr_gamma", "batch_size", "lstm_hidden", "lstm_layers",
                "weight_decay", "leaky_slope", "batch_norm_momentum"):
        config[key] = settings[key]
    config["hidden"] = [settings["dense_width"]] * settings["dense_depth"]
    config["expected_lookback"] = settings["lookback"]
    config["dataset"] = dataset(data, commodity, settings["lookback"])
    return config


def tft_config(settings, commodity, data, **extra):
    config = {**load_json(CONFIGS / "tft.json"), **extra}
    config.update({key: settings[key] for key in TFT_SETTINGS})
    config["expected_lookback"] = settings["lookback"]
    config["dataset"] = dataset(data, commodity, settings["lookback"])
    return config


def sensitivity_variants(settings):
    """One change at a time around the chosen settings (Appendix: sensitivity)."""
    layers, units = settings["lstm_layers"], settings["lstm_hidden"]
    width, depth = settings["dense_width"], settings["dense_depth"]
    rate, decay, slope = settings["learning_rate"], settings["weight_decay"], settings["leaky_slope"]

    def two_digits(value):
        return float(f"{value:.2g}")

    variants = {}
    for lookback in (30, 60, 100, 140):
        if lookback != settings["lookback"]:
            variants[f"lookback-{lookback}"] = {"lookback": lookback}
    for value in (layers - 1, layers + 1):
        if value >= 1:
            variants[f"lstm-layers-{value}"] = {"lstm_layers": value}
    for value in (2 * units, 4 * units) if units <= 4 else (units // 2, 2 * units):
        variants[f"lstm-units-{value}"] = {"lstm_hidden": value}
    for value in (1, 4) if depth not in (1, 4) else ((2, 4) if depth == 1 else (1, 2)):
        variants[f"dense-depth-{value}"] = {"dense_depth": value}
    for value in (width // 2, 2 * width):
        variants[f"dense-width-{value}"] = {"dense_width": value}
    for factor in (0.14, 0.8):
        value = two_digits(rate * factor)
        variants[f"learning-rate-{value}"] = {"learning_rate": value}
    variants["weight-decay-0" if decay > 0 else "weight-decay-0.0001"] = {
        "weight_decay": 0.0 if decay > 0 else 1e-4
    }
    other = 0.05 if slope != 0.05 else 0.2
    variants[f"leaky-slope-{other}"] = {"leaky_slope": other}
    variants["train-months-24"] = {"train_months": 24}
    variants["train-months-12"] = {"train_months": 12}
    variants["train-rows-250k"] = {"train_rows": 250000}
    return variants


def runs(study, data):
    """(run id, configuration, task fields) of every run of a study, in training order."""
    chosen = load_json(CONFIGS / "chosen.json")
    months = evaluation_months()
    items = []

    def full(build, name, settings_of, seeds, **extra):
        for seed in seeds:
            for month in months:
                for commodity in COMMODITIES:
                    config = build(settings_of(commodity), commodity, data, **window(month), **extra)
                    config["seed"] = seed
                    run = f"{commodity}/{month:%Y-%m}/{name}-s{seed}"
                    items.append((run, config, {"commodity": commodity, "month": f"{month:%Y-%m}",
                                                "candidate": name, "seed": seed}))

    if study in ("lstm-search", "tft-search"):
        lstm = study == "lstm-search"
        for candidate in lstm_candidates() if lstm else tft_candidates():
            for commodity in COMMODITIES:
                config = (lstm_config if lstm else tft_config)(candidate, commodity, data, **SEARCH_WINDOW)
                config["seed"] = 17
                run = f"{commodity}/first-period/{candidate['id']}"
                items.append((run, config, {"commodity": commodity, "month": "first-period",
                                            "candidate": candidate["id"], "seed": 17}))
    elif study == "lstm-main":
        full(lstm_config, "common", lambda c: chosen["lstm_mlp"], MAIN_SEEDS)
    elif study == "mlp-rv":
        full(lstm_config, "mlprv", lambda c: chosen["lstm_mlp"], MAIN_SEEDS, models=["mlp_rv"])
    elif study == "lstm-seeds":
        full(lstm_config, "common", lambda c: chosen["lstm_mlp"], EXTRA_SEEDS)
    elif study == "lstm-per-commodity":
        full(lstm_config, "percom", lambda c: chosen["per_commodity"][c], MAIN_SEEDS)
    elif study == "lstm-traded-only":
        full(lstm_config, "traded", lambda c: chosen["lstm_mlp"], MAIN_SEEDS,
             training_liquidity="traded_only")
    elif study == "lstm-weighted":
        full(lstm_config, "weighted", lambda c: chosen["lstm_mlp"], MAIN_SEEDS,
             training_liquidity="half_weight")
    elif study == "tft-main":
        full(tft_config, "tft", lambda c: chosen["tft_mlp"], MAIN_SEEDS)
    elif study == "lstm-sensitivity":
        base = chosen["lstm_mlp"]
        variants = sensitivity_variants(base)
        sample = [m for m in months if m.month in (1, 7)]
        for seed in (17, 29):
            for name, change in variants.items():
                for month in sample:
                    for commodity in COMMODITIES:
                        settings = {**base, **{k: v for k, v in change.items() if k in base}}
                        config = lstm_config(settings, commodity, data, **window(month))
                        if "train_months" in change:
                            start = date.fromisoformat(config["train_start"])
                            config["train_start"] = shift_month(start, 36 - change["train_months"]).isoformat()
                        if "train_rows" in change:
                            config["limits"] = {**config["limits"], "train": change["train_rows"]}
                        config["seed"] = seed
                        run = f"{commodity}/{month:%Y-%m}/{name}-s{seed}"
                        items.append((run, config, {"commodity": commodity, "month": f"{month:%Y-%m}",
                                                    "candidate": name, "seed": seed}))
    else:
        raise ValueError(f"Unknown study {study}; choose from {sorted(STUDIES)}")
    return items


def write_plan(output, purpose, items):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"{output} exists; plans are never rewritten")
    tasks = []
    for run, config, fields in items:
        config = {**config, "output": str(output / "trials" / run)}
        atomic_json(output / "configs" / f"{run}.json", config)
        tasks.append({"id": run, **fields, "config_path": f"configs/{run}.json",
                      "config_sha256": canonical_sha256(config)})
    manifest = {"created_at": now(), "purpose": purpose, "source_code": code_revision(), "tasks": tasks}
    atomic_json(output / "manifest.json", manifest)
    return manifest


def create(study, data, output):
    return write_plan(output, STUDIES[study], runs(study, data))


def done(root, task):
    receipt = Path(root) / "done" / f"{task['id']}.json"
    return receipt.exists() and load_json(receipt).get("status") == "complete"


def work(root, worker=0, workers=1):
    """Train this worker's share of the unfinished runs; failures are logged and skipped."""
    from .train import run as train

    root = Path(root).resolve()
    tasks = load_json(root / "manifest.json")["tasks"][worker::workers]
    failures = 0
    for index, task in enumerate(tasks, 1):
        if done(root, task):
            continue
        start = time.perf_counter()
        try:
            config = load_json(root / task["config_path"])
            if canonical_sha256(config) != task["config_sha256"]:
                raise ValueError("The configuration changed after the plan was written")
            train(config)
        except Exception:
            failures += 1
            failure = root / "failures" / f"{task['id']}.txt"
            failure.parent.mkdir(parents=True, exist_ok=True)
            failure.write_text(traceback.format_exc())
            log(f"[{index}/{len(tasks)}] {task['id']} FAILED")
            continue
        atomic_json(root / "done" / f"{task['id']}.json", {"status": "complete", "finished_at": now()})
        log(f"[{index}/{len(tasks)}] {task['id']} {time.perf_counter() - start:.0f}s")
    log(f"worker {worker}/{workers} finished with {failures} failures")
    return failures


def stalled(run):
    """Restart rule: the lowest training MSE stays above half of the first epoch's."""
    history = pl.read_parquet(Path(run) / "training.parquet")
    return float(history["train_mse"].min()) > 0.5 * float(history["train_mse"][0])


def restart_chain(root):
    root, chain, attempt = Path(root).resolve(), [], 1
    while (root.parent / f"{root.name}-restart-{attempt}" / "manifest.json").exists():
        chain.append(root.parent / f"{root.name}-restart-{attempt}")
        attempt += 1
    return chain


def restart(root):
    """Plan the next restart attempt k: stalled runs again with seed + 1000 k."""
    root = Path(root).resolve()
    chain = restart_chain(root)
    source, attempt = (chain[-1] if chain else root), len(chain) + 1
    items = []
    for task in load_json(source / "manifest.json")["tasks"]:
        config = load_json(source / task["config_path"])
        if not stalled(config["output"]):
            continue
        original = task.get("original_seed", task["seed"])
        fields = {k: v for k, v in task.items() if k not in ("id", "config_path", "config_sha256")}
        fields.update(original_seed=original, seed=original + 1000 * attempt)
        items.append((task["id"], {**config, "seed": fields["seed"]}, fields))
    if items:
        write_plan(root.parent / f"{root.name}-restart-{attempt}",
                   f"Restart attempt {attempt} of {root.name}", items)
    return len(items)


def final_runs(root):
    """Run folder of every task of a plan, after any restarts."""
    root = Path(root).resolve()
    final = {t["id"]: root / "trials" / t["id"] for t in load_json(root / "manifest.json")["tasks"]}
    for attempt in restart_chain(root):
        for task in load_json(attempt / "manifest.json")["tasks"]:
            final[task["id"]] = attempt / "trials" / task["id"]
    return final


def merge(root, output):
    """A folder with the final run of every task (symbolic links) and the plan's manifest."""
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    for run, path in final_runs(root).items():
        if not (path / "run.json").exists() or load_json(path / "run.json")["status"] != "complete":
            raise ValueError(f"{run} is not complete")
        target = output / "trials" / run
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(path, target)
    shutil.copy(Path(root) / "manifest.json", output / "manifest.json")


def search_results(root):
    """Validation loss of every candidate in every market of a first-period search."""
    root = Path(root).resolve()
    rows = []
    for task in load_json(root / "manifest.json")["tasks"]:
        run = root / "trials" / task["id"]
        # run.json, or run_manifest.json for the runs of the thesis
        receipt = run / "run.json" if (run / "run.json").exists() else run / "run_manifest.json"
        loss = None
        if receipt.exists() and load_json(receipt)["status"] == "complete":
            (selection,) = load_json(receipt)["checkpoint_selection"].values()
            loss = selection["validation_loss"]
        rows.append({"commodity": task["commodity"], "candidate": task["candidate"], "validation_loss": loss})
    return pl.DataFrame(rows, schema={"commodity": pl.String, "candidate": pl.String,
                                      "validation_loss": pl.Float64})


def select(root, output, candidates):
    """Rank candidates by validation loss in each market (a diverged run ranks last; ties by
    candidate id); the common choice has the lowest mean rank, the per-market choice rank one."""
    results = search_results(root).filter(pl.col("validation_loss").is_not_null())
    results = results.with_columns(
        pl.when(pl.col("validation_loss").is_finite()).then(pl.col("validation_loss")).otherwise(math.inf)
    ).sort("commodity", "validation_loss", "candidate").with_columns(
        pl.int_range(1, pl.len() + 1).over("commodity").alias("rank"),
        (pl.col("validation_loss") / pl.col("validation_loss").filter(pl.col("candidate") == "c000").first())
        .over("commodity").alias("vs_c000"),
    )
    markets = results["commodity"].n_unique()
    common = (
        results.group_by("candidate")
        .agg(pl.len().alias("markets"), pl.col("rank").mean().alias("mean_rank"),
             pl.col("rank").max().alias("worst_rank"),
             pl.col("vs_c000").log().mean().exp().alias("geomean_vs_c000"))
        .filter(pl.col("markets") == markets)
        .sort("mean_rank", "candidate")
    )
    best = results.filter(pl.col("rank") == 1).sort("commodity")
    chosen = common["candidate"][0]
    settings = pl.DataFrame(candidates).rename({"id": "candidate"})
    spearman = []
    for commodity in sorted(results["commodity"].unique()):
        group = results.filter(pl.col("commodity") == commodity).join(settings, on="candidate")
        loss = group["validation_loss"].log().rank().to_numpy()
        for key in settings.columns[1:]:
            values = group[key].rank().to_numpy()
            spearman.append({"commodity": commodity, "setting": key,
                             "spearman": float(np.corrcoef(values, loss)[0, 1])})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results.write_csv(output / "trials.csv")
    common.write_csv(output / "common_ranking.csv")
    best.join(settings, on="candidate").write_csv(output / "best_per_commodity.csv")
    results.filter(pl.col("candidate") == chosen).write_csv(output / "chosen_by_commodity.csv")
    pl.DataFrame(spearman).write_csv(output / "spearman.csv")
    return chosen, dict(best.select("commodity", "candidate").iter_rows())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("create", help="write the plan of one study")
    make.add_argument("study", choices=sorted(STUDIES))
    make.add_argument("--data", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    runner = commands.add_parser("work", help="train the unfinished runs of a plan")
    runner.add_argument("plan", type=Path)
    runner.add_argument("--worker", type=int, default=0)
    runner.add_argument("--workers", type=int, default=1)
    again = commands.add_parser("restart", help="plan the next restart attempt of stalled runs")
    again.add_argument("plan", type=Path)
    combine = commands.add_parser("merge", help="link the final run of every task")
    combine.add_argument("plan", type=Path)
    combine.add_argument("output", type=Path)
    choose = commands.add_parser("select", help="choose configurations from a search")
    choose.add_argument("plan", type=Path)
    choose.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "create":
        manifest = create(args.study, args.data, args.output)
        print(f"{args.study}: {len(manifest['tasks'])} runs in {args.output}")
    elif args.command == "work":
        raise SystemExit(1 if work(args.plan, args.worker, args.workers) else 0)
    elif args.command == "restart":
        print(restart(args.plan), "runs to restart")
    elif args.command == "merge":
        merge(args.plan, args.output)
    else:
        tft = load_json(Path(args.plan) / "manifest.json")["tasks"][0]["config_path"]
        is_tft = "tft_mlp" in load_json(Path(args.plan) / tft)["models"]
        chosen, best = select(args.plan, args.output, tft_candidates() if is_tft else lstm_candidates())
        print("common choice:", chosen, "per market:", best)


if __name__ == "__main__":
    main()
