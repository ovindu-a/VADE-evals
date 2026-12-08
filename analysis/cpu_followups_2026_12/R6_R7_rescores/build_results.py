"""Run all four re-scores and merge their outputs into results.json.

    /usr/local/bin/python3 analysis/cpu_followups_2026_12/R6_R7_rescores/build_results.py

Deterministic: fixed seeds (permutations seed 0, bootstraps seed 0), no model, no GPU.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, REPO, rel  # noqa: E402

STEPS = [("R6a", "r6a_swap_trace_geography"), ("R6b", "r6b_x2r_paired"),
         ("R6c", "r6c_cv_py_case"), ("R7", "r7_first_token_collisions")]


def main():
    merged = {"_note": "Merged from outputs/*.json; see RESULTS.md for tables and verdicts."}
    for key, name in STEPS:
        subprocess.run([sys.executable, os.path.join(HERE, name + ".py")], cwd=REPO, check=True,
                       stdout=subprocess.DEVNULL)
        with open(os.path.join(OUT, name + ".json")) as f:
            merged[key] = json.load(f)
    path = os.path.join(HERE, "results.json")
    with open(path, "w") as f:
        json.dump(merged, f, indent=1)
    print(f"wrote {rel(path)}")


if __name__ == "__main__":
    main()
