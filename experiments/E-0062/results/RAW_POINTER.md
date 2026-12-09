Raw per-item rows of the full run (one <cfg>.jsonl per configuration, <cfg>.j.json J results, timing.jsonl, claims/) live outside
the project root (expected ~80 MB total, > 50 MB rule): /SSD/actquant_rloop/E-0062/raw/ . The rebuilt P1 panel (6 x panel_<task>.jsonl,
read by every job) is in /SSD/actquant_rloop/E-0062/. code/finalize.sh turns raw/ into results/{per_unit,outputs}.jsonl + metrics.json.
