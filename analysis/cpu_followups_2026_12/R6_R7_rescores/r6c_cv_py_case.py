"""R6c -- Cape Verde (CV) and Paraguay (PY) case study.

Inputs (all flags, Qwen2.5-VL-7B, VADE test tuples, scored with VADE score.py's matcher via
methods/common/text_match.py):
  P3   results/tier3/head_swap_vade_heldout/{heads_heldout,random_heads_heldout}.jsonl
       (common10 continuous install, all 4 attributes, 14,052 generations; no full_image arm)
  R10  results/head_swap_vade/flags/{clean,full_image,heads_common10}.jsonl
       (same install + the full-image residual swap at layer 21 on the SAME rows; the run was
       killed at 9,888 of 14,052 generations, so its row set is a subset)
  P11  results/tier3/decode_calling_code_k10/rows.jsonl (64 calling_code rows, 15 arms)
Only CAUSE rows (queried == target_attribute) are used. "src" = generation contains the
source label, "base" = contains the base label, "other" = neither.
"""
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, VADE, pct, read_jsonl, rel, text_match_module, wilson, write_out  # noqa: E402

tm = text_match_module()
ATTRS = ["calling_code", "capital", "currency", "language"]
FOCUS = ["CV", "PY"]
RUNS = {
    "P3_common10": "results/tier3/head_swap_vade_heldout/heads_heldout.jsonl",
    "P3_random10": "results/tier3/head_swap_vade_heldout/random_heads_heldout.jsonl",
    "R10_clean": "results/head_swap_vade/flags/clean.jsonl",
    "R10_full_image_L21": "results/head_swap_vade/flags/full_image.jsonl",
    "R10_common10": "results/head_swap_vade/flags/heads_common10.jsonl",
}


def load_tuples():
    t = {}
    for a in ATTRS:
        for r in read_jsonl(os.path.join(VADE, "data", "flags", "tuples", a, "test.jsonl")):
            t[(a, r["row_index"])] = r
    return t


def short(text, n=40):
    return re.sub(r"\s+", " ", text).strip()[:n]


def score_run(path, tuples):
    """-> list of cause records."""
    recs = []
    seen = set()
    for p in read_jsonl(os.path.join(REPO, path)):
        key = (p["attribute"], p["row_index"])
        t = tuples[key]  # KeyError = wrong tuples file -> fail loudly
        assert key not in seen
        seen.add(key)
        if t["queried"] != t["target_attribute"]:
            continue
        g = p["generated_text"]
        s, b = tm.contains_label(g, t["source_label"]), tm.contains_label(g, t["base_label"])
        recs.append({"attr": t["target_attribute"], "row": t["row_index"], "base": t["base"], "source": t["source"],
                     "template": t["template_id"], "src": s, "basehit": b, "text": g,
                     "source_label": t["source_label"], "base_label": t["base_label"]})
    return recs


def summarize(recs, role, item):
    out = {}
    for a in ATTRS:
        rs = [r for r in recs if r["attr"] == a and r[role] == item]
        n = len(rs)
        if not n:
            out[a] = {"n": 0}
            continue
        k = sum(r["src"] for r in rs)
        fails = [r for r in rs if not r["src"]]
        out[a] = {"n": n, "src_pct": pct(k, n), "src_ci": wilson(k, n),
                  "base_pct": pct(sum(r["basehit"] for r in rs), n),
                  "other_pct": pct(sum((not r["src"]) and (not r["basehit"]) for r in rs), n),
                  "top_failures": Counter(short(r["text"]) for r in fails).most_common(6)}
    return out


def per_source_rank(recs):
    """For each attribute: src rate per source item -> (CV/PY value, rank among sources, min/median)."""
    out = {}
    for a in ATTRS:
        by = defaultdict(list)
        for r in recs:
            if r["attr"] == a:
                by[r["source"]].append(r["src"])
        rates = {s: 100.0 * sum(v) / len(v) for s, v in by.items()}
        srt = sorted(rates.items(), key=lambda x: x[1])
        med = sorted(rates.values())[len(rates) // 2] if rates else None
        out[a] = {"n_sources": len(rates), "median_src_pct": round(med, 1) if med is not None else None,
                  "worst5": [(s, round(v, 1)) for s, v in srt[:5]],
                  **{f"{f}_rank_from_worst": (1 + [s for s, _ in srt].index(f)) if f in rates else None for f in FOCUS}}
    return out


def paired_full_vs_heads(full, heads, item, role):
    """R10: same rows under full_image and common10."""
    fk = {(r["attr"], r["row"]): r for r in full}
    out = {}
    for a in ATTRS:
        pairs = [(fk[(r["attr"], r["row"])], r) for r in heads
                 if r["attr"] == a and r[role] == item and (r["attr"], r["row"]) in fk]
        if not pairs:
            out[a] = {"n": 0}
            continue
        out[a] = {"n": len(pairs), "full_src_pct": pct(sum(f["src"] for f, _ in pairs), len(pairs)),
                  "heads_src_pct": pct(sum(h["src"] for _, h in pairs), len(pairs)),
                  "heads_only": sum(h["src"] and not f["src"] for f, h in pairs),
                  "full_only": sum(f["src"] and not h["src"] for f, h in pairs),
                  "full_image_failures": Counter(short(f["text"]) for f, _ in pairs if not f["src"]).most_common(5)}
    return out


def p11(item):
    rows = read_jsonl(os.path.join(REPO, "results/tier3/decode_calling_code_k10/rows.jsonl"))
    arms = ["clean", "image_patch", "sufficiency_custom10_prefill", "sufficiency_custom10_continuous",
            "sufficiency_top10_continuous", "necessity_custom10_continuous", "sufficiency_random10_r0_continuous"]
    out = []
    for r in rows:
        if item in (r["base"], r["source"]) and r["arm"] in arms:
            out.append({"base": r["base"], "source": r["source"], "arm": r["arm"],
                        "text": short(r["generated_text"]), "source_full": r["source_score"]["full_match"],
                        "base_full": r["base_score"]["full_match"]})
    return out


def main():
    tuples = load_tuples()
    scored = {k: score_run(v, tuples) for k, v in RUNS.items()}
    out = {"inputs": RUNS, "n_cause_records": {k: len(v) for k, v in scored.items()}, "items": {}}
    for item in FOCUS:
        d = {}
        for k, recs in scored.items():
            d[k] = {"as_source": summarize(recs, "source", item), "as_base": summarize(recs, "base", item)}
        d["P3_common10_source_rank"] = {a: v for a, v in per_source_rank(scored["P3_common10"]).items()}
        d["R10_full_vs_common10_as_source"] = paired_full_vs_heads(scored["R10_full_image_L21"], scored["R10_common10"], item, "source")
        d["R10_full_vs_common10_as_base"] = paired_full_vs_heads(scored["R10_full_image_L21"], scored["R10_common10"], item, "base")
        d["P11_rows"] = p11(item)
        out["items"][item] = d
    # context: R10 full vs heads over ALL sources, per attribute
    out["R10_all_sources"] = {}
    fk = {(r["attr"], r["row"]): r for r in scored["R10_full_image_L21"]}
    for a in ATTRS:
        pairs = [(fk[(r["attr"], r["row"])], r) for r in scored["R10_common10"] if r["attr"] == a and (r["attr"], r["row"]) in fk]
        if pairs:
            per_src = defaultdict(lambda: [0, 0, 0])
            for f, h in pairs:
                per_src[h["source"]][0] += 1
                per_src[h["source"]][1] += f["src"]
                per_src[h["source"]][2] += h["src"]
            out["R10_all_sources"][a] = {
                "n": len(pairs), "full_src_pct": pct(sum(f["src"] for f, _ in pairs), len(pairs)),
                "heads_src_pct": pct(sum(h["src"] for _, h in pairs), len(pairs)),
                "sources_where_heads_beat_full_by_10pp": sorted(
                    [(s, pct(v[2], v[0]), pct(v[1], v[0])) for s, v in per_src.items() if v[2] - v[1] >= 0.1 * v[0]])}
    write_out("r6c_cv_py_case.json", out)
    for item in FOCUS:
        print(f"== {item}")
        for k in RUNS:
            for role in ("as_source", "as_base"):
                print(f"  {k:>20} {role:>9}: " + "  ".join(
                    f"{a} {v.get('src_pct')}%(n={v['n']})" for a, v in out["items"][item][k][role].items()))
        for a, v in out["items"][item]["R10_full_vs_common10_as_source"].items():
            print(f"  R10 paired as source {a}: {v}")


if __name__ == "__main__":
    main()
