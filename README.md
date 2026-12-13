# Are the Campaigns Working? — HackerRank Orchestrate (Dec 2026)

**A deterministic, tool-using campaign-planning agent** that decides which ads
to fund, where to run them, and how to split each client's budget — gated by
the client's secondary-metric limit, signed spend caps, and evidence available
at the decision cutoff.

Built for [HackerRank Orchestrate — December '26](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working)
(24-hour AI-agent hackathon). **Submitted** — all three artifacts accepted.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Dependency](https://img.shields.io/badge/dependency-pandas%20only-green)
![Model calls](https://img.shields.io/badge/model%20calls-0-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)

## Results

| Check | Result |
|---|---|
| Sample worked plans — allocations exact match | **37 / 37** |
| Sample primary metrics recomputed | **270 / 270** |
| Sample secondary metrics + limit verdicts | **270 / 270** |
| Scored cases (500) — contract + budget reconciliation | **500 / 500** |
| Independent evaluator verdicts | **500 / 500 PASS** |
| Runtime for all 500 cases | ~25 s |
| Token usage / cost of the scored run | **0 tokens / $0.00** |

## The problem

Budget-review day at a marketing agency, across **30 client campaigns**. Each
campaign has several ads; each ad has copy/image/video variants. Every client
has a primary metric to optimize (usually cost per qualifying outcome),
a **secondary metric with a hard limit** (e.g. returns ≤ 8%, uninstalls ≤ 10%),
a fixed budget, eligible markets/audiences/placements with spend caps, and
signed ad-specific spend limits. Evidence arrives over time — reports that
settle after the request's `as_of` cutoff must not influence today's decision.

Deliverables per request: funded (ad, scope, amount) allocations, unallocated
budget, decision metrics with statuses, creative recommendations, completed
A/B findings or proposed tests, cited evidence, and a rationale.

## Approach

No LLM/VLM calls in the scored run. Every number is recomputed from the
supplied SQLite evidence through explicit tools, which makes the output
reproducible and immune to hallucinated metrics or cutoff violations.

**Tools** (`code/tools.py`)

- `get_brief` — campaign goal, budget, success criteria
- `get_case_scopes` — eligible scopes with spend caps
- `get_performance` — pools deliveries in scope by the cutoff; latest visible
  outcome report per delivery for the qualifying event; latest secondary
  report → spend, qualifying outcomes, secondary rate
- `get_ad_limit` — latest *visible signed* limit row (revisions supersede
  provisional clearances)
- `get_completed_comparisons` / `get_arm_performance` — A/B arms pooled per test
- `get_video_segments` / `best_segment` — timestamped CTA engagement windows
- `inspect_creative` — copy, CTA, media asset/type from the catalog

**Planner** (`code/agent.py`)

1. Candidates = campaign ads × eligible scopes with delivery evidence.
2. **Funding gate:** secondary metric must be *confirmed* within the client's
   limit at the cutoff. Pending/unavailable never funds.
3. Rank by the client's objective — lowest cost-per-outcome, highest
   net-value-per-spend, or highest outcomes-per-spend.
4. Greedy funding bounded by scope caps, signed ad limits, and budget;
   unspendable remainder stays unallocated, with an explanation.
5. Completed A/B tests are analysed per arm (an element only gets credit when
   the test isolated it); future tests are proposed only when requested, with
   arms, held-fixed factors, a decision rule, and cost/deadline feasibility
   when the request prices them.
6. Creative recommendations cite exact evidence — best video segment
   window, copy sentence, image asset, or peer creative (ideas only, never
   benchmarks unless goal/audience/window are comparable).

**Evaluator** (`code/evaluator.py`)

Independently re-derives evidence for every case and checks: cited source IDs
exist and were visible by the cutoff; metrics recompute from source records;
funded ads are campaign ads in eligible scopes, within caps and signed
limits, with confirmed secondary-limit passes; allocations + unallocated
exactly reconcile to the budget. Also scores agreement with the 37 worked
sample plans. Full per-case verdicts: `code/evaluation/evaluation.md`.

## Quickstart

The HackerRank dataset is not redistributed here (supplied by the contest).
Place it at `dataset/` next to `code/` (the starter repo
`interviewstreet/hackerrank-orchestrate-december26` contains it).

```bash
git clone https://github.com/<you>/hackerrank-orchestrate-dec26.git
cd hackerrank-orchestrate-dec26
pip install -r code/requirements.txt

# scored run (500 requests) -> output.csv + traces
python code/main.py --requests dataset/marketing_requests.csv \
                    --out output.csv \
                    --traces code/traces/scored_traces.jsonl

# evaluator -> code/evaluation/evaluation.md + usage_report.md
python code/evaluator.py
```

See [`code/README.md`](code/README.md) for full setup/run documentation.

## Repository structure

```
.
├── README.md                  # this file
├── LICENSE                    # MIT (code only; contest dataset not included)
├── code/
│   ├── main.py                # CLI entry point: agent run -> output.csv
│   ├── tools.py               # DataStore tools (briefs, scopes, performance, limits, A/B, segments)
│   ├── agent.py               # Planner: gating, ranking, greedy allocation, comparisons, creative
│   ├── evaluator.py           # Independent evaluator (evidence / reasoning / decision checks)
│   ├── requirements.txt       # pandas only
│   ├── README.md              # Solution README (setup + reproduce commands)
│   ├── evaluation/
│   │   ├── evaluation.md      # 500 per-case verdicts + sample agreement
│   │   └── usage_report.md    # Token/cost report for the final run (0 calls, $0)
│   └── traces/
│       └── scored_traces.jsonl# Per-case agent traces for the scored run
└── dataset/                   # NOT tracked — supplied by HackerRank (see .gitignore)
```

## Key design decisions

- **Cutoff discipline in three layers** — delivery date, report date, and
  settlement date all gate evidence. A cheaper ad whose secondary report is
  still pending at `as_of` is explained, never funded.
- **Latest visible signed report wins** — final/reconciled outcome reports
  supersede cumulative snapshots; revised ad-limit clearances supersede
  provisional ones.
- **Caps before budget** — scope caps and signed ad limits bind first;
  leftover budget is reported unallocated rather than forced into
  ineligible spend.
- **Credit only isolated effects** — when an A/B test varied several elements
  (e.g. flavor *and* cup count), findings credit the combined variant and a
  matched follow-up test is proposed to isolate the claimed element.
- **Deterministic by construction** — no randomness, network, or model calls;
  identical inputs reproduce `output.csv` byte-for-byte.

## License

MIT for the code in this repository. Contest data/media remain property of
their respective owners and are not included.
