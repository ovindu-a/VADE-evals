"""Shared helpers for the R6/R7 CPU re-scores (read-only over repo outputs).

Run every script from the repo root, e.g.
    /usr/local/bin/python3 analysis/cpu_followups_2026_12/R6_R7_rescores/r6a_swap_trace_geography.py
Each script writes outputs/<name>.json next to this file; build_results.py merges them into results.json.
"""
import importlib.util
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VADE = os.environ.get("VADE_ROOT", os.path.abspath(os.path.join(REPO, "..", "VADE")))
OUT = os.path.join(HERE, "outputs")
MAPS = os.path.join(HERE, "maps")
QWEN_TOKENIZER = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/"
    "cc594898137f460bfe9f0759e9844b3ce807cfb5/tokenizer.json")


def rel(p):
    return os.path.relpath(p, REPO)


def load_map(name):
    with open(os.path.join(MAPS, name)) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_out(name, obj):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
    print(f"wrote {rel(path)}")


def text_match_module():
    """methods/common/text_match.py (a verbatim copy of VADE score.py's matcher), loaded by
    path so no package __init__ (and no torch) is imported."""
    p = os.path.join(REPO, "methods", "common", "text_match.py")
    spec = importlib.util.spec_from_file_location("vade_text_match", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pct(k, n):
    return round(100.0 * k / n, 1) if n else None


def cluster_bootstrap(units, stat, cluster_key, B=2000, seed=0):
    """Percentile CI of stat(list_of_units) resampling whole clusters with replacement.
    units: list; cluster_key(u) -> hashable. Returns (lo, hi) as floats (stat's own scale)."""
    rng = random.Random(seed)
    clusters = {}
    for u in units:
        clusters.setdefault(cluster_key(u), []).append(u)
    keys = sorted(clusters, key=str)
    vals = []
    for _ in range(B):
        sample = []
        for _k in range(len(keys)):
            sample.extend(clusters[keys[rng.randrange(len(keys))]])
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return (None, None)
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return (lo, hi)


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))
