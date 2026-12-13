"""Entry point: run the campaign-planning agent over marketing requests.

Usage (from repo root):
    python code/main.py
    python code/main.py --requests dataset/sample_marketing_requests.csv --out /tmp/sample_output.csv
    python code/main.py --requests dataset/marketing_requests.csv --out output.csv --traces code/traces/scored_traces.jsonl

Writes one output.csv row per request with compact single-line JSON cells,
UTF-8, LF line endings. Also writes per-case agent traces (JSONL) when asked.
"""
import argparse
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import pandas as pd

from agent import plan_case
from tools import DataStore

COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]
JSON_COLS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
             "comparisons_json", "evidence_refs_json"]


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default=str(repo_root / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--dataset", default=str(repo_root / "dataset"))
    ap.add_argument("--out", default=str(repo_root / "output.csv"))
    ap.add_argument("--traces", default=None)
    args = ap.parse_args()

    store = DataStore(args.dataset)
    requests = pd.read_csv(args.requests)
    print(f"Running agent on {len(requests)} requests from {args.requests}", flush=True)

    rows, traces = [], []
    for case in requests.itertuples():
        row, trace = plan_case(store, case)
        rows.append(row)
        traces.append(trace)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            rec = {}
            for col in COLUMNS:
                v = row[col]
                if col in JSON_COLS:
                    rec[col] = json.dumps(v, separators=(",", ":"), ensure_ascii=False)
                else:
                    rec[col] = v
            writer.writerow(rec)
    print(f"Wrote {out_path} ({len(rows)} rows)")

    if args.traces:
        tpath = pathlib.Path(args.traces)
        tpath.parent.mkdir(parents=True, exist_ok=True)
        with open(tpath, "w", encoding="utf-8") as fh:
            for t in traces:
                fh.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
        print(f"Wrote traces to {tpath}")


if __name__ == "__main__":
    main()
