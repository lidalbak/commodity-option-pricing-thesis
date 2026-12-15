"""Training runs, trained networks and summed training and pricing time per study (Appendix E).

    python -m commodity_options.thesis.compute plans --output tables

Reads the timings.parquet of every run under plans/<study>/trials (restart plans are
counted with their study). Runs share GPUs, so the summed time is larger than the time the
GPUs were in use. The thesis table also lists earlier studies of the project, which are not
part of this code.
"""

import argparse
from pathlib import Path

import polars as pl

from .common import write


def compute(plans):
    rows = []
    for path in sorted(Path(plans).glob("*/trials/*/*/*/timings.parquet")):
        study = path.parts[-6].split("-restart-")[0]
        timings = pl.read_parquet(path)
        # One row per priced model; the stored runs also list benchmarks (RV tree, Black-76).
        networks = timings.filter(pl.col("model").is_in(["lstm_mlp", "mlp_rv", "tft_mlp"]))
        rows.append({"study": study, "networks": networks.height,
                     "training_hours": float(timings["training_seconds"].sum()) / 3600,
                     "pricing_hours": float(timings["inference_seconds"].sum()) / 3600})
    frame = pl.DataFrame(rows)
    table = frame.group_by("study").agg(pl.len().alias("runs"), pl.col("networks").sum(),
                                        pl.col("training_hours").sum(), pl.col("pricing_hours").sum()).sort("study")
    total = table.select(pl.lit("total").alias("study"), pl.col("runs", "networks", "training_hours", "pricing_hours").sum())
    return pl.concat([table, total])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plans", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(write(compute(args.plans), args.output, "compute"))


if __name__ == "__main__":
    main()
