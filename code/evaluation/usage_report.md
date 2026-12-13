# Token usage and cost report

Final full-dataset run that produced the submitted `output.csv` (500 requests, `python code/main.py`).

| Provider | Model | Calls | Input tokens | Output tokens |
|---|---|---|---|---|
| — (none) | deterministic local Python tools (no model calls in the run) | 0 | 0 | 0 |

- Total model calls: **0**
- Total input tokens: **0** · Total output tokens: **0** · Total tokens: **0**
- Average tokens per request: **0** (0 / 500)
- Estimated total cost: **$0.00** · Estimated cost per request: **$0.00**

The agent is a tool-using deterministic planner (SQLite retrieval tools for briefs,
scopes, delivery/outcome/secondary evidence, ad limits, A/B tests and video-segment
creative metrics; a greedy budget planner; and this evaluator). No LLM/VLM API calls
are made during the scored run, so token usage and cost are zero and the output is
fully reproducible. The coding assistant used to *develop* the code is not invoked
by the submitted run command.
