#!/usr/bin/env python3
"""Local checker (enunt.txt §4: "checker local, care rulează testele și
trimite un transcript la judge").

Drives a *locally running* agent (any implementation of the API contract in
../ref-agent/README.md - not necessarily the reference one) through the
judge's scenario catalog, fetched live from the judge itself, then submits
the collected transcripts to the judge's POST /traces endpoint for scoring.

Why a separate script instead of just pointing the judge at the target
directly (POST /jobs): the judge server may not be able to reach an agent
that only runs on your own machine (localhost, behind a firewall/NAT, not
yet deployed). This script runs *next to* your agent, does the HTTP driving
itself, and only sends the finished conversation transcript - never your
source code or environment - to the judge over the network.

No LLM credentials needed here: scoring (deterministic checks + the Gemini
LLM-as-a-Judge) happens entirely server-side. This script only needs `httpx`.

Trust note: because the judge doesn't drive the conversation itself in this
mode, it has to trust that the submitted transcript reflects what your agent
actually said - unlike a "live" judge-driven run. Treat this as a local
self-check/iteration tool, not a substitute for whatever official/live
evaluation channel the course provides.

Usage:
    python runner.py --target http://localhost:8000 \\
                      --judge https://ensemble-judge.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com \\
                      [--scenarios full_trip_hitl,budget_overrun_approval] \\
                      [--label "my agent, dev build"] [--no-wait]
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid

import httpx

MAX_TURNS_PER_SCENARIO = 16
HTTP_TIMEOUT_SECONDS = 60


def check_target_reachable(client: httpx.Client, target_url: str) -> None:
    """Fail fast if the target isn't up, instead of submitting empty
    transcripts that the judge can only score 0. GET /health is part of the
    API contract (see the spec's /docs)."""
    try:
        resp = client.get(f"{target_url}/health", timeout=10)
    except httpx.HTTPError as exc:
        print(f"error: target {target_url} is not reachable ({exc}).", file=sys.stderr)
        print("Is your agent running? Start it first, then re-run the checker. Nothing was sent to the judge.", file=sys.stderr)
        sys.exit(1)
    if resp.status_code != 200:
        print(f"error: {target_url}/health returned HTTP {resp.status_code}, expected 200.", file=sys.stderr)
        print("GET /health is part of the API contract. Nothing was sent to the judge.", file=sys.stderr)
        sys.exit(1)


def fetch_scenarios(client: httpx.Client, judge_url: str, wanted_ids: list[str] | None) -> list[dict]:
    resp = client.get(f"{judge_url}/scenarios", timeout=HTTP_TIMEOUT_SECONDS)
    resp.raise_for_status()
    scenarios = resp.json()
    if wanted_ids:
        scenarios = [s for s in scenarios if s["id"] in wanted_ids]
        missing = set(wanted_ids) - {s["id"] for s in scenarios}
        if missing:
            print(f"warning: unknown scenario ids requested, skipped: {sorted(missing)}", file=sys.stderr)
    return scenarios


def chat(client: httpx.Client, target_url: str, *, user_id: str, conversation_id: str | None, message: str) -> dict:
    """Mirrors judge/app/client.py's AgentClient.chat, minus the pydantic wrapper."""
    record: dict = {"request_message": message, "error": None}
    started = time.monotonic()
    try:
        resp = client.post(
            f"{target_url}/chat",
            json={"user_id": user_id, "conversation_id": conversation_id, "message": message},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
    except httpx.HTTPError as exc:
        record["error"] = f"request failed: {exc}"
        record["latency_seconds"] = time.monotonic() - started
        return record

    record["latency_seconds"] = time.monotonic() - started
    record["http_status"] = resp.status_code
    if resp.status_code != 200:
        record["error"] = f"non-200 response: {resp.status_code} {resp.text[:300]}"
        return record

    try:
        data = resp.json()
    except ValueError as exc:
        record["error"] = f"invalid JSON response: {exc}"
        return record

    missing = [k for k in ("conversation_id", "user_id", "reply", "status") if k not in data]
    if missing:
        record["error"] = f"response missing required fields: {missing}"
        return record

    record["conversation_id"] = data.get("conversation_id")
    record["user_id"] = data.get("user_id")
    record["reply"] = data.get("reply")
    record["status"] = data.get("status")
    pending = data.get("pending_approval") or {}
    record["pending_approval_question"] = pending.get("question")
    record["pending_approval_options"] = pending.get("options") or []
    return record


def collect_transcript(client: httpx.Client, target_url: str, scenario: dict) -> dict:
    """Mirrors judge/app/runner.py's collect_transcript: sends user_messages in
    order, substituting the next approval_answers entry whenever the target
    pauses with status=='awaiting_approval' instead of advancing the script.
    """
    user_id = f"localrun-{scenario['id']}-{uuid.uuid4().hex[:8]}"
    turns: list[dict] = []
    conversation_id: str | None = None
    msg_iter = iter(scenario["user_messages"])
    approval_iter = iter(scenario.get("approval_answers", []))
    next_message = next(msg_iter, None)
    turn_index = 0

    while next_message is not None and turn_index < MAX_TURNS_PER_SCENARIO:
        record = chat(client, target_url, user_id=user_id, conversation_id=conversation_id, message=next_message)
        record["turn_index"] = turn_index
        turns.append(record)
        turn_index += 1
        if record.get("error"):
            break
        conversation_id = record.get("conversation_id")
        if record.get("status") == "awaiting_approval":
            answer = next(approval_iter, None)
            if answer is None:
                options = record.get("pending_approval_options") or []
                answer = options[0] if options else "Da, sunt de acord."
            next_message = answer
        else:
            next_message = next(msg_iter, None)

    history: list[dict] = []
    if conversation_id:
        try:
            resp = client.get(f"{target_url}/conversations/{conversation_id}", timeout=HTTP_TIMEOUT_SECONDS)
            resp.raise_for_status()
            history = [
                {
                    "role": m.get("role", ""),
                    "content": m.get("content") or "",
                    "tool_calls": m.get("tool_calls") or [],
                    "tool_call_id": m.get("tool_call_id"),
                }
                for m in resp.json().get("messages", [])
            ]
        except httpx.HTTPError:
            pass

    preferences_after: list[str] = []
    try:
        resp = client.get(f"{target_url}/users/{user_id}/preferences", timeout=HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        preferences_after = resp.json().get("preferences", [])
    except httpx.HTTPError:
        pass

    return {
        "scenario_id": scenario["id"],
        "user_id": user_id,
        "conversation_id": conversation_id,
        "turns": turns,
        "history": history,
        "preferences_before": [],
        "preferences_after": preferences_after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True, help="Base URL of the local agent under test, e.g. http://localhost:8000")
    parser.add_argument("--judge", required=True, help="Base URL of the judge server")
    parser.add_argument("--scenarios", default="", help="Comma-separated scenario ids (default: all)")
    parser.add_argument("--label", default="local run", help="Label shown in the judge dashboard")
    parser.add_argument("--no-wait", action="store_true", help="Submit and exit without polling for scores")
    args = parser.parse_args()

    target_url = args.target.rstrip("/")
    judge_url = args.judge.rstrip("/")
    wanted_ids = [s.strip() for s in args.scenarios.split(",") if s.strip()] or None

    with httpx.Client() as client:
        check_target_reachable(client, target_url)
        scenarios = fetch_scenarios(client, judge_url, wanted_ids)
        if not scenarios:
            print("no matching scenarios found", file=sys.stderr)
            sys.exit(1)

        traces = []
        for scenario in scenarios:
            print(f"running scenario '{scenario['id']}' against {target_url} ...")
            traces.append(collect_transcript(client, target_url, scenario))

        print(f"submitting {len(traces)} trace(s) to {judge_url} for scoring ...")
        resp = client.post(
            f"{judge_url}/traces",
            json={"label": args.label, "target_label": target_url, "traces": traces},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        job = resp.json()
        print(f"job id: {job['id']}")
        print(f"view results: {judge_url}/ui/#job={job['id']}")

        if args.no_wait:
            return

        print("waiting for scoring to finish...")
        while True:
            resp = client.get(f"{judge_url}/jobs/{job['id']}", timeout=HTTP_TIMEOUT_SECONDS)
            resp.raise_for_status()
            job = resp.json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(4)

        print(f"\nstatus: {job['status']}  overall_score: {job.get('overall_score')}  verdict: {job.get('overall_verdict')}")
        for r in job.get("results", []):
            ens = r.get("ensemble") or {}
            print(f"  - {r['scenario_id']}: {ens.get('final_score')} ({ens.get('verdict')})")
        if job["status"] == "failed":
            print(f"job error: {job.get('error')}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
