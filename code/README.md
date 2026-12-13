# Solution — campaign planning agent ("Are the Campaigns Working?")

Deterministic tool-using agent in pure Python (pandas only). No LLM/VLM API
calls during the scored run: every number is recomputed from the supplied
SQLite evidence, so the run is reproducible and costs $0 in tokens.

## Setup

```bash
pip install -r requirements.txt   # pandas>=2.2 (numpy comes with it)
```

## Reproduce output.csv (scored run)

From the repository root (the folder containing `dataset/`):

```bash
python code/main.py --requests dataset/marketing_requests.csv --out output.csv --traces code/traces/scored_traces.jsonl
```

One row per request; JSON cells are compact single-line arrays; UTF-8/LF.

## Run the evaluator

```bash
python code/evaluator.py
# writes evaluation/evaluation.md (one verdict per scored case_id)
# and      evaluation/usage_report.md (final-run token/cost report)
```

## How it works

Tools (`tools.py`, `DataStore`):

- `get_brief(campaign_id)` — campaign brief markdown (goal, budget, success criteria)
- `get_case_scopes(case_id)` — markets/audiences/placements with eligibility + spend caps
- `get_campaign_ads` / `inspect_creative` — ad catalog (copy, CTA, media asset/type)
- `get_performance(ad, scope, as_of, success_event, secondary)` — pools deliveries in
  scope with `delivery_date <= as_of`; latest outcome report per delivery with
  `reported_on <= as_of` for the qualifying event; latest secondary report
  (exact metric name, token-overlap fallback) → spend, qualifying outcomes,
  secondary rate, statuses (`confirmed` / `pending` when `settles_on` is after
  the cutoff or the numerator is not yet reported / `unavailable` when no
  usable report exists)
- `get_ad_limit(ad, scope, as_of)` — latest visible signed limit row
  (by effective/reported date); both scope cap and ad cap bind allocations
- `get_completed_comparisons` / `get_arm_performance` — A/B tests touching the
  case scopes, pooled per arm
- `get_video_segments` / `best_segment` — timestamped segment engagement

Planner (`agent.py`):

- Candidates = campaign ads × eligible scopes with delivery evidence.
- Funding gate: secondary metric must be **confirmed to meet the client's
  limit** at the cutoff (pending/unavailable never funds).
- Ranking by the client's objective: lowest cost-per-outcome;
  highest net-value-per-spend (value/outcome parsed from the request text or
  `outcome_value_usd`, less `incentive_cost_usd` when given);
  highest outcomes-per-spend for `max_confirmed_outcomes`.
- Greedy funding in rank order, amount = min(scope cap remaining, ad-limit
  cap, budget remaining); unspendable remainder stays unallocated.
- Completed A/B tests are analysed (per-arm cost/outcomes + secondary status,
  varied/held-fixed mined from the test record). A future test is proposed
  only when the request asks for one/edit/new creative, with arms, varied,
  held-fixed and a decision rule; test cost (2 arms + one-time fees from the
  request/ad-limit text) and deadline feasibility are computed when priced.
- Creative recommendations cite exact evidence: best video segment
  (timestamp window + segment report id), copy sentence, image asset or peer
  creative. Unsupported spend is left unallocated and explained.

Evaluator (`evaluator.py`): re-derives evidence independently and checks
evidence existence/cutoff visibility, metric recomputation, eligibility,
caps, secondary-limit compliance and exact budget reconciliation for every
case; also scores agreement against the 37 worked sample plans
(allocations exact-match and metric matches reported in evaluation.md).

## Nondeterminism

None. No randomness, no network calls, no model calls. Same inputs → same
`output.csv` byte-for-byte (stable sort orders throughout).
