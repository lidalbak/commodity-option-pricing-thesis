"""Read the CSV tables written by commodity_options.thesis for the figure scripts.

Every figure script is run as `python figures/<script>.py TABLES OUTPUT`, where TABLES is the
folder of tables and OUTPUT the folder for the PDF figures.
"""

import csv
import sys
from pathlib import Path

KEYS = ["copper", "corn", "crudeoil", "gold", "leanhogs", "wheat"]
MARKETS = ["Copper", "Corn", "Crude oil", "Gold", "Lean hogs", "Wheat"]
NAME = dict(zip(KEYS, MARKETS))


def arguments():
    if len(sys.argv) != 3:
        sys.exit(f"usage: python {sys.argv[0]} TABLES OUTPUT")
    tables, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    return tables, output


def rows(tables, name):
    with (Path(tables) / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def by_market(tables, name):
    return {r["commodity"]: r for r in rows(tables, name)}


def overall(tables):
    """{market name: (tree, MLP-RV, LSTM-MLP)} MAE of Table results-overall."""
    table = by_market(tables, "overall")
    return {NAME[k]: tuple(float(table[k][f"mae_{m}"]) for m in ("tree", "mlp_rv", "lstm_mlp")) for k in KEYS}


def tests(tables):
    """{market name: (MLP-RV against tree, LSTM-MLP against MLP-RV)}, Avg. columns of Table results-tests."""
    table = by_market(tables, "tests")
    return {NAME[k]: (float(table[k]["mlp_rv_tree_mean"]), float(table[k]["lstm_mlp_rv_mean"])) for k in KEYS}


def hedging(tables):
    """{market name: (tree_rv, LSTM-MLP, tree_iv)} one-session gains, LSTM-MLP mean over seeds."""
    table = by_market(tables, "hedging")
    return {NAME[k]: tuple(float(table[k][c]) for c in ("tree_rv_h1", "network_h1", "tree_iv_h1")) for k in KEYS}
