"""Run/reuse the four durable CPU calibration fits through the nsp CLI.

Use a persistent Python environment. Stable request IDs avoid duplicate runs.
"""

import json
import subprocess
import sys
from pathlib import Path


DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[2]
DEDUP = "--deduplicate-forks" in sys.argv[1:]
if DEDUP:
    DEST = DEST / "source-dedup"
BASE = [sys.executable, "-m", "specforge.nsp.cli", "--root", str(DEST / "nsp")]


def nsp(args, path):
    result = subprocess.run(BASE + args, cwd=ROOT, text=True, capture_output=True, check=True)
    path.write_text(result.stdout)
    return result.stdout


def main():
    nsp(["list", "--kind", "calibrate", "--json"], DEST / "pre-submit-list.json")
    for fold in range(4):
        config = str(DEST / f"fold-{fold}.json")
        nsp(["calibrate", "-c", config, "--plan"], DEST / f"fold-{fold}-plan.json")
        submitted = nsp([
            "calibrate", "-c", config, "--name", f"denovo-target-calibration-{'source-dedup-' if DEDUP else ''}fold-{fold}",
            "--request-id", f"denovo-target-calibration-20261113-{'source-dedup-' if DEDUP else ''}fold-{fold}-persistent-python", "--json",
        ], DEST / f"fold-{fold}-submission.json")
        run = json.loads(submitted)["id"]
        nsp(["watch", run, "--until", "terminal", "--timeout", "50", "--jsonl"],
            DEST / f"fold-{fold}-watch.jsonl")
        shown = nsp(["show", run, "--json"], DEST / f"fold-{fold}-show.json")
        nsp(["logs", run], DEST / f"fold-{fold}-logs.txt")
        if json.loads(shown)["state"] != "succeeded":
            raise RuntimeError(f"{run} did not succeed; inspect logs and configuration before retrying")
        nsp(["results", run, "--json"], DEST / f"fold-{fold}-results.json")
        print(json.dumps({"fold": fold, "run_id": run, "state": "succeeded"}), flush=True)


if __name__ == "__main__":
    main()
