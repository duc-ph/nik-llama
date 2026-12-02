"""One-shot progress report for the retry-until-QC-pass runs."""

import json
import statistics as st
import subprocess

from common import OUT


def load(path):
    if not path.exists():
        return {}
    return {r["title"]: r for r in map(json.loads, open(path))}


def running(pattern):
    out = subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True, text=True).stdout
    return bool(out.strip())


def line(name, recs, active):
    passed = [r["attempts"] for r in recs.values() if r["passed_qc"]]
    failing = sum(not r["passed_qc"] for r in recs.values())
    stats = f"mean {st.mean(passed):.1f}, median {st.median(passed)}" if passed else "-"
    state = "running" if active else "stopped"
    return f"{name:<22} passed {len(passed):>3}/102 | still failing {failing:>2} | attempts of passed: {stats} | {state}"


print(line("default (T0.6 p0.9)", load(OUT / "base_generations.jsonl"),
           running("generate_base.py")))
for cfg in ["freq03", "pres03", "minp01"]:
    print(line(cfg, load(OUT / f"sampling_{cfg}.jsonl"), running(f"--config {cfg}")))
