"""Tables and figure data of the thesis, computed from the outputs of the pipeline.

    python -m commodity_options.thesis.pricing     --results results --data data/datasets --output tables
    python -m commodity_options.thesis.economics   --econ econ --data data/datasets --output tables
    python -m commodity_options.thesis.data_tables --data data/datasets --output tables
    python -m commodity_options.thesis.compute     plans --output tables
    python -m commodity_options.thesis.text_numbers --data data/datasets --results results --output tables

`results/<study>` are merged plan folders (python -m commodity_options.plans merge) and `econ/<study>`
the trading and hedging outputs (scripts/run_economics.sh).
"""
