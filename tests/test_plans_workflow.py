"""Write a plan of two runs, train it with a worker, check the restart rule and merge the results."""

from commodity_options.io import load_json
from commodity_options.plans import final_runs, merge, restart, work, write_plan

from test_training_smoke import BASE

NETWORK = {"target_scale": "quote", "output_head": "softplus_max", "hidden": [8], "lstm_hidden": 4, "lstm_layers": 1,
           "batch_norm": True, "batch_norm_momentum": 0.5, "leaky_slope": 0.05, "models": ["lstm_mlp"]}


def test_plan_work_merge(dataset, tmp_path):
    items = [(f"toy/2015-01/common-s{seed}", {**BASE, **NETWORK, "dataset": str(dataset), "seed": seed},
              {"commodity": "toy", "month": "2015-01", "candidate": "common", "seed": seed}) for seed in (17, 29)]
    plan = tmp_path / "plans" / "toy"
    write_plan(plan, "toy study", items)
    assert work(plan) == 0
    assert all(load_json(plan / "done" / f"{task['id']}.json")["status"] == "complete"
               for task in load_json(plan / "manifest.json")["tasks"])
    # Two epochs leave the training loss high, so the restart rule plans new seeds; train them too.
    attempt = 0
    while restart(plan):
        attempt += 1
        assert work(plan.parent / f"toy-restart-{attempt}") == 0
        if attempt == 2:
            break
    merge(plan, tmp_path / "results" / "toy")
    runs = final_runs(plan)
    assert len(runs) == 2 and all((tmp_path / "results" / "toy" / "trials" / run / "lstm_mlp.pt").exists() for run in runs)
