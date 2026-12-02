"""Attempts-until-first-QC-pass for the base model under one sampling setting.

For each post, generate candidates in order (seed 0, 1, 2, ...), QC each with the
original repo's evaluation prompt (verbatim, from unsloth/inference.py), and stop
at the first pass or at --max-attempts. EVERY candidate is saved, pass or fail.
"""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from common import OUT, load_eval_posts, pick_shots, split_first_paragraph
from generate_base import build_prompt

QC_MODEL = "claude-sonnet-5-5"  # the original claude-3-opus-20240229 is retired (404)

SETTINGS = {
    "default": {"temperature": 0.6, "top_p": 0.9},
    "freq03": {"temperature": 0.6, "top_p": 0.9, "frequency_penalty": 0.3},
}


def qc_prompt(post_text: str) -> str:
    """Verbatim from unsloth/inference.py::is_post_valid."""
    return (
        "You are a content quality evaluator. Given the following blog post, determine if it is well-structured, "
        "coherent, and free from anomalies such as endless character streams or abrupt transitions. A common error is that paragraphs shouldn't start with 't. e.g. 'their cups.\n't a small detail' means a bad post.\n\n"
        f"Blog Post:\n{post_text}\n\n"
        "Respond with 'Yes' if the post is acceptable, or 'No' if it should be rejected."
    )


QC_SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": ["Yes", "No"]}},
    "required": ["decision"],
    "additionalProperties": False,
}


def qc(client, post_text):
    """Original prompt, verbatim; the verdict comes back as structured output instead of free text."""
    resp = client.messages.create(
        model=QC_MODEL, max_tokens=4000,
        messages=[{"role": "user", "content": qc_prompt(post_text)}],
        output_config={"format": {"type": "json_schema", "schema": QC_SCHEMA}},
    )
    if resp.stop_reason != "end_turn":
        raise RuntimeError(f"QC stop_reason={resp.stop_reason}")
    decision = json.loads(next(b.text for b in resp.content if b.type == "text"))["decision"]
    return decision == "Yes", decision


def complete(url, prompt, seed, params):
    body = {"model": "base", "prompt": prompt, "max_tokens": 2000, "seed": seed,
            "stop": ["### Title:", "<|end_of_text|>"], **params}
    req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["choices"][0]["text"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:18000")
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--max-attempts", type=int, default=30)
    ap.add_argument("--workers", type=int, default=102)
    args = ap.parse_args()

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=8)
    gen_shots, _ = pick_shots()
    posts = load_eval_posts()
    params = SETTINGS[args.setting]
    cand_path = OUT / f"candidates_{args.setting}.jsonl"   # every attempt
    sum_path = OUT / f"attempts_{args.setting}.jsonl"      # one row per post

    done = {json.loads(l)["title"] for l in open(sum_path)} if sum_path.exists() else set()
    prev = {}  # resume: attempts already saved for unfinished posts
    if cand_path.exists():
        for r in map(json.loads, open(cand_path)):
            prev.setdefault(r["title"], []).append(r)

    cand_f = open(cand_path, "a")

    def work(title):
        first_par, _ = split_first_paragraph(posts[title]["original"])
        prompt = build_prompt(gen_shots, title, first_par)
        start = len(prev.get(title, []))
        if any(r["passed_qc"] for r in prev.get(title, [])):
            r = next(r for r in prev[title] if r["passed_qc"])
            return {"title": title, "attempts": r["attempt"], "passed": True}
        for attempt in range(start + 1, args.max_attempts + 1):
            for _ in range(3):
                try:
                    cont = complete(args.url, prompt, seed=attempt - 1, params=params)
                    full = f"{first_par}\n{cont}".strip()
                    ok, verdict = qc(client, f"### Title: {title}\n\n### Content: \n{full}")
                    break
                except Exception as e:
                    print(f"[retry] {title}: {e!r}", flush=True)
            else:
                return None
            cand_f.write(json.dumps({"title": title, "setting": args.setting, "attempt": attempt,
                                     "seed": attempt - 1, "text": full, "passed_qc": ok,
                                     "qc_reply": verdict}) + "\n")
            cand_f.flush()
            if ok:
                return {"title": title, "attempts": attempt, "passed": True}
        return {"title": title, "attempts": args.max_attempts, "passed": False}

    todo = [t for t in posts if t not in done]
    print(f"{len(todo)} posts to run, setting={args.setting}, cap={args.max_attempts}", flush=True)
    with open(sum_path, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(work, t) for t in todo])):
            r = fut.result()
            if r:
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{i+1}/{len(todo)}] attempts={r['attempts']} passed={r['passed']} {r['title']}", flush=True)


if __name__ == "__main__":
    main()
