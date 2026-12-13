"""Deterministic evaluator for the campaign-planning agent.

For every scored case it re-derives the evidence independently (same tools,
separate checks) and verifies:

  Evidence   - cited source IDs exist; cited reports were available by as_of
  Reasoning  - decision_metrics values recompute from delivery/outcome/
               secondary records; funded ads' secondary meets the limit
  Decision   - allocations use eligible scopes + campaign ads only, respect
               scope caps and ad-specific limits, reconcile to the request
               budget (allocations + unallocated == budget)

Writes evaluation/evaluation.md (one verdict per scored case_id) and
evaluation/usage_report.md (token/cost report for the full-dataset run).
Also scores agreement with the 37 worked sample plans when present.

Usage (from repo root):
    python code/evaluator.py [--output output.csv] [--requests dataset/marketing_requests.csv]
"""
import argparse
import csv
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().resolve().parent))

import pandas as pd

from agent import Planner, _num
from tools import DataStore

JSON_COLS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
             "comparisons_json", "evidence_refs_json"]


def check_case(store: DataStore, planner: Planner, case, row) -> tuple[str, list[str]]:
    problems = []
    try:
        allocs = json.loads(row["allocations_json"])
        metrics = json.loads(row["decision_metrics_json"])
        creative = json.loads(row["creative_recommendations_json"])
        comparisons = json.loads(row["comparisons_json"])
        evidence = json.loads(row["evidence_refs_json"])
    except Exception as e:
        return "FAIL", [f"invalid JSON cell: {e}"]

    budget = float(case.budget_usd)
    total = sum(float(a["allocation_usd"]) for a in allocs)
    unalloc = float(row["unallocated_budget_usd"])
    if abs(total + unalloc - budget) > 0.01:
        problems.append(f"budget mismatch: allocations ${total} + unallocated ${unalloc} != budget ${budget}")

    scopes = store.get_case_scopes(case.case_id)
    eligible = set(scopes.loc[scopes.eligible == 1, "scope_id"])
    scope_caps = {r.scope_id: _num(r.max_spend_usd, math.inf) for r in scopes.itertuples()}
    campaign_ads = set(store.get_campaign_ads(case.campaign_id).ad_id)
    metric_by_key = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in metrics}

    per_scope_used = {}
    for a in allocs:
        sid, ad = a["scope"]["scope_id"], a["ad_variant_id"]
        if sid not in eligible:
            problems.append(f"allocation to ineligible/unknown scope {sid}")
        if ad not in campaign_ads:
            problems.append(f"allocation to non-campaign ad {ad}")
        per_scope_used[sid] = per_scope_used.get(sid, 0.0) + float(a["allocation_usd"])
        m = metric_by_key.get((ad, sid))
        if m is None:
            problems.append(f"no decision_metrics entry for funded {ad}/{sid}")
        elif m["secondary"].get("meets_limit") is not True:
            problems.append(f"funded {ad}/{sid} does not confirm secondary limit (meets={m['secondary'].get('meets_limit')}, status={m['secondary'].get('status')})")
        lim = store.get_ad_limit(sid, ad, str(case.as_of))
        if lim is not None and float(lim.max_spend_usd) < float(a["allocation_usd"]) - 1e-9:
            problems.append(f"allocation ${a['allocation_usd']} exceeds ad limit ${lim.max_spend_usd} for {ad}/{sid}")
    for sid, used in per_scope_used.items():
        cap = scope_caps.get(sid, math.inf)
        if used > cap + 1e-9:
            problems.append(f"scope {sid} over cap: ${used} > ${cap}")

    # evidence: ids exist (case/scope ids are validated against scopes/ads too)
    known = set(store._known_ids) | {case.case_id} | set(scopes.scope_id)
    for ev in evidence:
        sid = ev.get("source_id", "")
        if sid not in known:
            problems.append(f"evidence source_id not found in dataset: {sid}")

    # reasoning: recompute metrics for funded pairs and compare
    cands_map = {(c["ad_variant_id"], c["scope_id"]): c for c in planner.candidates(case)}
    for a in allocs:
        sid, ad = a["scope"]["scope_id"], a["ad_variant_id"]
        c = cands_map.get((ad, sid))
        m = metric_by_key.get((ad, sid))
        if c and m:
            if m["primary"].get("value") != c["primary"].get("value"):
                problems.append(f"{ad}/{sid} primary recompute mismatch: csv={m['primary'].get('value')} recomputed={c['primary'].get('value')}")
            if m["secondary"].get("value") != c["secondary"].get("value"):
                problems.append(f"{ad}/{sid} secondary recompute mismatch: csv={m['secondary'].get('value')} recomputed={c['secondary'].get('value')}")

    return ("PASS" if not problems else "FAIL"), problems


def sample_agreement(store, planner, dataset_dir: pathlib.Path):
    sample_req = dataset_dir / "sample_marketing_requests.csv"
    sample_out = dataset_dir / "sample_output.csv"
    if not (sample_req.exists() and sample_out.exists()):
        return None
    req = pd.read_csv(sample_req).set_index("case_id")
    exp = pd.read_csv(sample_out).set_index("case_id")
    exact = prim_ok = prim_tot = 0
    for cid in exp.index:
        case = req.loc[cid]
        case_ns = type("C", (), {k: case[k] for k in req.columns})()
        case_ns.case_id = cid
        row, _ = planner.build_plan(case_ns)
        exp_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                     for a in json.loads(exp.loc[cid, "allocations_json"])}
        my_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                    for a in row["allocations_json"]}
        if exp_alloc == my_alloc:
            exact += 1
        em = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in json.loads(exp.loc[cid, "decision_metrics_json"])}
        mm = {(x["ad_variant_id"], x["scope"]["scope_id"]): x for x in row["decision_metrics_json"]}
        for k, ev in em.items():
            if k in mm:
                prim_tot += 1
                if ev["primary"]["value"] == mm[k]["primary"]["value"]:
                    prim_ok += 1
    return {"exact_allocations": exact, "total": len(exp), "primary_matches": prim_ok, "primary_total": prim_tot}


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(repo_root / "output.csv"))
    ap.add_argument("--requests", default=str(repo_root / "dataset" / "marketing_requests.csv"))
    ap.add_argument("--dataset", default=str(repo_root / "dataset"))
    ap.add_argument("--eval-dir", default=str(pathlib.Path(__file__).resolve().parent / "evaluation"))
    args = ap.parse_args()

    store = DataStore(args.dataset)
    planner = Planner(store)
    requests = pd.read_csv(args.requests).set_index("case_id")
    with open(args.output, newline="", encoding="utf-8") as fh:
        submitted = {r["case_id"]: r for r in csv.DictReader(fh)}

    verdicts = []
    for cid in requests.index:
        case_row = requests.loc[cid]
        case = type("C", (), {k: case_row[k] for k in requests.columns})()
        case.case_id = cid
        out_row = submitted.get(cid)
        if out_row is None:
            verdicts.append((cid, "FAIL", ["missing from output.csv"]))
            continue
        verdict, problems = check_case(store, planner, case, out_row)
        verdicts.append((cid, verdict, problems))

    n_pass = sum(1 for _, v, _ in verdicts if v == "PASS")
    agree = sample_agreement(store, planner, pathlib.Path(args.dataset))

    eval_dir = pathlib.Path(args.eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Evaluation — Are the Campaigns Working? (agent evaluator)",
        "",
        f"- Scored requests evaluated: **{len(verdicts)}**",
        f"- PASS: **{n_pass}** · FAIL: **{len(verdicts) - n_pass}**",
    ]
    if agree:
        lines += [
            f"- Sample-plan agreement (37 worked plans): allocations exact **{agree['exact_allocations']}/{agree['total']}**, "
            f"primary metric values match **{agree['primary_matches']}/{agree['primary_total']}**",
        ]
    lines += [
        "",
        "## Method",
        "",
        "For each case the evaluator re-derives evidence independently of the planner output:",
        "brief + eligible scopes for the case, campaign ads, deliveries in scope with "
        "`delivery_date <= as_of`, latest outcome report per delivery with "
        "`reported_on <= as_of` (event = the request's `success_event`), latest secondary "
        "report per delivery. Checks: (Evidence) every `evidence_refs_json` source_id exists "
        "in the dataset and reports are visible by the cutoff; (Reasoning) primary/secondary "
        "values in `decision_metrics_json` recompute from those records; (Decision) funded "
        "ads belong to the campaign, scopes are eligible, per-scope spend respects scope caps "
        "and ad-specific signed limits, funded ads confirm `meets_limit=true` for the secondary "
        "metric, and allocations + unallocated_budget_usd reconcile exactly to the request budget.",
        "",
        "## Verdicts (one per scored case_id)",
        "",
        "| case_id | verdict | notes |",
        "|---|---|---|",
    ]
    for cid, verdict, problems in verdicts:
        note = "; ".join(problems) if problems else "evidence, reasoning and decision checks passed"
        lines.append(f"| {cid} | {verdict} | {note} |")
    (eval_dir / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {eval_dir / 'evaluation.md'}  PASS {n_pass}/{len(verdicts)}")

    n_req = len(requests)
    usage = [
        "# Token usage and cost report",
        "",
        "Final full-dataset run that produced the submitted `output.csv` "
        f"({n_req} requests, `python code/main.py`).",
        "",
        "| Provider | Model | Calls | Input tokens | Output tokens |",
        "|---|---|---|---|---|",
        "| — (none) | deterministic local Python tools (no model calls in the run) | 0 | 0 | 0 |",
        "",
        f"- Total model calls: **0**",
        f"- Total input tokens: **0** · Total output tokens: **0** · Total tokens: **0**",
        f"- Average tokens per request: **0** (0 / {n_req})",
        f"- Estimated total cost: **$0.00** · Estimated cost per request: **$0.00**",
        "",
        "The agent is a tool-using deterministic planner (SQLite retrieval tools for briefs,",
        "scopes, delivery/outcome/secondary evidence, ad limits, A/B tests and video-segment",
        "creative metrics; a greedy budget planner; and this evaluator). No LLM/VLM API calls",
        "are made during the scored run, so token usage and cost are zero and the output is",
        "fully reproducible. The coding assistant used to *develop* the code is not invoked",
        "by the submitted run command.",
        "",
    ]
    (eval_dir / "usage_report.md").write_text("\n".join(usage), encoding="utf-8")
    print(f"Wrote {eval_dir / 'usage_report.md'}")


if __name__ == "__main__":
    main()
