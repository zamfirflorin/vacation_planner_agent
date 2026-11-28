# Local runner

The "checker local" from `../enunt.txt` §3/§4: a small standalone script
that drives a vacation-assistant agent running **on your own machine**
through the judge's scenario catalog, then submits the resulting transcripts
to a judge server (`../judge`) for scoring - without the judge ever needing
to reach your machine over the network.

Only dependency: `httpx`. No LLM API key needed here - scoring happens
entirely on the judge server.

## Why this exists, separate from the judge's own `/jobs` endpoint

The judge (`../judge`) can evaluate a target directly - `POST /jobs` makes
*the judge* call the target's `/chat` endpoint itself. That requires the
judge to be able to reach the target over the network, which works fine for
a deployed agent (like the reference solution) but not for one that's only
running on `localhost` during development.

This script flips the direction: it runs next to your agent, does the HTTP
driving itself (same HITL-reactive scenario logic as `judge/app/runner.py`),
and only ships the finished conversation transcript to the judge - never
your source code, environment, or credentials.

**Trust tradeoff**: because the judge isn't the one driving the conversation
in this mode, it has to trust that the transcript you submit reflects what
your agent actually said - a submitted trace could in principle be edited.
Treat this as a local self-check / fast-iteration loop while developing, not
as a replacement for whatever the course's official/live evaluation channel
turns out to be (which would call `POST /jobs` against your deployed agent
directly, or an equivalent live-driven flow).

## Usage

```bash
cd local-runner
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# in another terminal: run your own agent locally, e.g.
#   cd ../ref-agent && uvicorn app.main:app --port 8000

python runner.py \
  --target http://localhost:8000 \
  --judge https://ensemble-judge.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com \
  --label "my agent, dev build"
```

This will:
0. `GET {target}/health` - check your agent is actually up. If it isn't reachable or doesn't return 200, the script stops with an error and sends nothing to the judge (a target that never responds would just score 0).
1. `GET {judge}/scenarios` - fetch the scenario catalog live from the judge (so it always matches whatever scenarios the judge currently ships, no local copy to keep in sync).
2. Drive each scenario against `--target`'s `/chat`, `/conversations/{id}` and `/users/{id}/preferences` endpoints, answering approval interrupts as they actually occur. If `/conversations/{id}` includes the optional `tool_calls`/`tool_call_id` debug fields (see the target's own `/docs`, or `../ref-agent/app/schemas.py` for the reference implementation), they're passed through untouched - your agent gets the same tool-call-trajectory checks either way, live or submitted.
3. `POST {judge}/traces` with the collected transcripts.
4. Poll the job until scoring finishes and print a per-scenario score summary, plus a link to the full results in the judge's dashboard.

Flags:
- `--scenarios id1,id2` — only run specific scenarios (default: all in the catalog).
- `--no-wait` — submit and exit immediately without polling for scores (the job keeps scoring server-side; open the printed dashboard link later).

## Example output

```
running scenario 'full_trip_hitl' against http://localhost:8000 ...
running scenario 'missing_info_clarification' against http://localhost:8000 ...
submitting 2 trace(s) to https://ensemble-judge... for scoring ...
job id: 4f2a9c1b3e7d
view results: https://ensemble-judge.../ui/#job=4f2a9c1b3e7d
waiting for scoring to finish...

status: completed  overall_score: 87.3  verdict: pass
  - full_trip_hitl: 90.0 (pass)
  - missing_info_clarification: 84.6 (pass)
```
