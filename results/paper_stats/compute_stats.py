"""Entity-clustered bootstrap CIs and paired tests for the paper's headline results.

CPU only, numpy only (no scipy, no model). Reads saved row-level outputs, reproduces each
summary's point estimate from the rows first, then bootstraps by resampling ENTITIES:

  crossed : base-role and source-role entities resampled independently; a row's weight is
            (#times its base was drawn) x (#times its source was drawn)  (Owen 2007's
            pigeonhole bootstrap for two-way crossed random effects).
  base    : one-way, base-role entities only (source fixed).
  source  : one-way, source-role entities only (base fixed).
  entity  : one-way, for designs with a single entity per row (P2).

Every statistic is a ratio of weighted sums, so each resample is a matrix product.
2000 resamples, numpy default_rng(seed=0), re-seeded per bootstrap call so results do not
depend on call order. Percentile intervals. Paired comparisons use the SAME resampled
weights for both arms. Bootstrap two-sided p = 2*min((#d<=0)+1, (#d>=0)+1)/(B+1), capped at 1.

Usage:  [VADE_ROOT=/path/to/VADE] python3 results/paper_stats/compute_stats.py
        (any python3 with numpy; on this machine /usr/local/bin/python3 -- the Homebrew one lacks numpy)
Writes results/paper_stats/stats.json and results/paper_stats/STATS.md.
"""
import collections
import importlib.util
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VADE = Path(os.environ.get("VADE_ROOT", ROOT.parent / "VADE"))
B = 2000
SEED = 0
ATTRS = ["capital", "currency", "language", "calling_code"]

spec = importlib.util.spec_from_file_location("vade_score", VADE / "eval/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def read(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


# ----------------------------------------------------------------------------------------
# bootstrap engine
# ----------------------------------------------------------------------------------------
def _index(labels):
    uniq = sorted(set(labels))
    pos = {u: i for i, u in enumerate(uniq)}
    return np.array([pos[x] for x in labels]), len(uniq)


def _counts(rng, n, reps):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(np.float64)


def boot_sums(Y, base, source=None, modes=("crossed", "base", "source"), chunk=200):
    """Y: (n_rows, k) columns to sum. Returns {"point": (k,), mode: (B, k)} weighted sums."""
    Y = np.asarray(Y, dtype=np.float64)
    out = {"point": Y.sum(0)}
    bi, nb = _index(base)
    if source is not None:
        si, ns = _index(source)
    for mode in modes:
        rng = np.random.default_rng(SEED)
        res = np.empty((B, Y.shape[1]))
        for start in range(0, B, chunk):
            r = min(chunk, B - start)
            if mode in ("crossed", "base", "entity"):
                W = _counts(rng, nb, r)[:, bi]
            else:
                W = np.ones((r, len(bi)))
            if mode in ("crossed", "source"):
                W = W * _counts(rng, ns, r)[:, si]
            res[start:start + r] = W @ Y
        out[mode] = res
    return out


def pct_ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]


def boot_p(d):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    le, ge = int((d <= 0).sum()), int((d >= 0).sum())
    return min(1.0, 2 * min(le + 1, ge + 1) / (len(d) + 1))


def summarize_stat(point, draws, modes, diff=False, tost_margin=None):
    """point: float (fraction scale); draws: {mode: (B,)} -> dict in percent."""
    d = {"point_pct": 100 * point}
    for m in modes:
        x = 100 * draws[m]
        d[f"ci95_{m}"] = pct_ci(x)
        if diff:
            d[f"p_boot_{m}"] = boot_p(x)
        if tost_margin is not None:
            d[f"ci90_{m}"] = pct_ci(x, 5, 95)
            xx = x[np.isfinite(x)]
            p_lo = (int((xx <= -tost_margin).sum()) + 1) / (len(xx) + 1)
            p_hi = (int((xx >= tost_margin).sum()) + 1) / (len(xx) + 1)
            d[f"tost_p_{m}"] = max(p_lo, p_hi)
            d[f"tost_equivalent_{m}"] = bool(d[f"ci90_{m}"][0] > -tost_margin and d[f"ci90_{m}"][1] < tost_margin)
    return d


def ratio(s, num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[..., num] / s[..., den]


# ----------------------------------------------------------------------------------------
# small exact helpers
# ----------------------------------------------------------------------------------------
def mcnemar_exact(b, c):
    """Two-sided exact McNemar = binomial test on discordant pairs, p=0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [100 * max(0.0, c - h), 100 * min(1.0, c + h)]


def clopper_pearson(k, n, alpha=0.05):
    def cdf(kk, p):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, kk + 1))

    def bisect(f):                       # f increasing in p, root in [0, 1]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else bisect(lambda p: (1 - cdf(k - 1, p)) - alpha / 2)
    upper = 1.0 if k == n else bisect(lambda p: alpha / 2 - cdf(k, p))
    return [100 * lower, 100 * upper]


# ----------------------------------------------------------------------------------------
# VADE-scored prediction files (results 1 and 6)
# ----------------------------------------------------------------------------------------
TUPLES = score.load_tuples(str(VADE / "data/flags/tuples"), ATTRS, "test")


def vade_records(path):
    lines = read(path)
    preds = {(r["attribute"], r["row_index"]): r["generated_text"] for r in lines}
    records, _missing = score.score(TUPLES, preds)
    for r in records:
        t = TUPLES[(r["target_attribute"], r["row_index"])]
        r["base"], r["source"] = t["base"], t["source"]
    return {(r["target_attribute"], r["row_index"]): r for r in records}


def vade_block(arms, attr, modes=("crossed", "base", "source"), diffs=()):
    """arms: {name: {key: record}} sharing keys. Per target attribute: cause, iso (macro over
    queried iso attributes, as score.py), final, per arm; plus paired diffs [(a, b, metric)]."""
    names = list(arms)
    keys = sorted(set.intersection(*[{k for k in arms[n] if k[0] == attr} for n in names]))
    ref = arms[names[0]]
    queried = sorted({ref[k]["queried"] for k in keys})
    iso_q = [q for q in queried if q != attr]
    cols, layout = [], {}
    for n in names:
        for q in [attr] + iso_q:
            layout[(n, q)] = (len(cols), len(cols) + 1)
            cols.append([float(arms[n][k]["matches_target"] and ref[k]["queried"] == q) for k in keys])
            cols.append([float(ref[k]["queried"] == q) for k in keys])
    Y = np.array(cols).T
    S = boot_sums(Y, [ref[k]["base"] for k in keys], [ref[k]["source"] for k in keys], modes)

    def metrics(s, n):
        cause = ratio(s, *layout[(n, attr)])
        iso = np.mean([ratio(s, *layout[(n, q)]) for q in iso_q], axis=0)
        return {"cause": cause, "iso": iso, "final": 0.5 * (cause + iso)}

    pt = {n: metrics(S["point"], n) for n in names}
    dr = {m: {n: metrics(S[m], n) for n in names} for m in modes}
    out = {"n_rows": len(keys), "n_cause_rows": int(S["point"][layout[(names[0], attr)][1]]),
           "n_base_entities": len({ref[k]["base"] for k in keys}),
           "n_source_entities": len({ref[k]["source"] for k in keys}), "iso_queried": iso_q, "arms": {}}
    cause_keys = [k for k in keys if ref[k]["queried"] == attr]
    out["n_cause_base_entities"] = len({ref[k]["base"] for k in cause_keys})
    out["n_cause_source_entities"] = len({ref[k]["source"] for k in cause_keys})
    for n in names:
        out["arms"][n] = {met: summarize_stat(float(pt[n][met]), {m: dr[m][n][met] for m in modes}, modes)
                          for met in ("cause", "iso", "final")}
        hits = sum(arms[n][k]["matches_target"] for k in cause_keys)
        out["arms"][n]["cause"]["naive_wilson95"] = wilson(hits, len(cause_keys))
    out["diffs"] = {}
    for a, b, met in diffs:
        out["diffs"][f"{a} - {b} [{met}]"] = summarize_stat(
            float(pt[a][met] - pt[b][met]), {m: dr[m][a][met] - dr[m][b][met] for m in modes}, modes, diff=True)
    return out


# ----------------------------------------------------------------------------------------
# result 1: held-out mover sufficiency (P3)
# ----------------------------------------------------------------------------------------
def result1():
    d = ROOT / "results/tier3/head_swap_vade_heldout"
    expected = {"capital": 98.0, "currency": 72.2, "language": 93.8, "calling_code": 95.4}
    out = {"source": str(d.relative_to(ROOT)), "expected_cause": expected, "by_attribute": {}}
    arms = {"heldout": vade_records(d / "heads_heldout.jsonl"),
            "random": vade_records(d / "random_heads_heldout.jsonl"),
            "heldout_per_attr": vade_records(d / "heads_heldout_per_attr.jsonl"),
            "random_per_attr": vade_records(d / "random_heads_heldout_per_attr.jsonl")}
    for attr in ATTRS:
        blk = vade_block(arms, attr, diffs=[("heldout", "random", "cause"),
                                            ("heldout_per_attr", "random_per_attr", "cause")])
        got = blk["arms"]["heldout"]["cause"]["point_pct"]
        blk["reproduced"] = abs(got - expected[attr]) <= 0.5
        out["by_attribute"][attr] = blk
    return out


# ----------------------------------------------------------------------------------------
# result 2: mover zero-ablation (P2), clustered by country
# ----------------------------------------------------------------------------------------
def result2():
    path = ROOT / "results/tier3/vrh_mover_random/rows.jsonl"
    rows = read(path)
    summ = json.loads((path.parent / "summary.json").read_text())["summary"]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    rand = [a for a in arms if a.startswith("zero:common10:random")]
    by = {(r["arm"], r["item"], r["attribute"], r["template_id"]): bool(r["correct"]) for r in rows}
    keys = sorted({k[1:] for k in by})
    assert all((a,) + k in by for a in arms for k in keys)
    out = {"source": str(path.relative_to(ROOT)), "arms": arms, "random_arms": rand, "by_scope": {}}
    for scope in ["all"] + ATTRS:
        kk = [k for k in keys if scope == "all" or k[1] == scope]
        Y = np.array([[float(by[(a,) + k]) for a in arms] + [1.0] for k in kk])
        S = boot_sums(Y, [k[0] for k in kk], modes=("entity",))
        acc = lambda s: {a: s[..., i] / s[..., -1] for i, a in enumerate(arms)}  # noqa: E731
        P, D = acc(S["point"]), acc(S["entity"])

        def derived(A):
            mr = np.mean([A[a] for a in rand], axis=0)
            return {"drop_common10": A["clean"] - A["zero:common10"],
                    "drop_random_mean": A["clean"] - mr,
                    "drop_common10_minus_drop_random_mean": (A["clean"] - A["zero:common10"]) - (A["clean"] - mr),
                    "drop_park_vrh": A["clean"] - A["zero:park_vrh"],
                    **{f"drop_common10_minus_drop_{a.split(':')[-1]}": A[a] - A["zero:common10"] for a in rand}}
        dp, dd = derived(P), derived(D)
        res = {"n_rows": len(kk), "n_entities": len({k[0] for k in kk}), "accuracy": {}, "derived": {}}
        for a in arms:
            res["accuracy"][a] = summarize_stat(float(P[a]), {"entity": D[a]}, ["entity"])
            ref = summ[a]["accuracy"] if scope == "all" else summ[a]["by_attribute"][scope]
            res["accuracy"][a]["summary_pct"] = 100 * ref
            res["accuracy"][a]["reproduced"] = abs(100 * float(P[a]) - 100 * ref) <= 0.5
        for name in dp:
            res["derived"][name] = summarize_stat(float(dp[name]), {"entity": dd[name]}, ["entity"], diff=True)
        bb = sum(by[("clean",) + k] and not by[("zero:common10",) + k] for k in kk)
        cc = sum(by[("zero:common10",) + k] and not by[("clean",) + k] for k in kk)
        res["mcnemar_clean_vs_common10_rowlevel"] = {"clean_only": bb, "common10_only": cc,
                                                    "p_exact": mcnemar_exact(bb, cc)}
        out["by_scope"][scope] = res
    return out


# ----------------------------------------------------------------------------------------
# result 3: X1 cross-modal (country pairs reconstructed from circuit_common.sample_pairs)
# ----------------------------------------------------------------------------------------
def crossmodal_pairs(rows):
    countries = json.loads((VADE / "data/flags/ground_truth.json").read_text())["countries"]
    names = sorted(countries)
    pairs = [(a, b) for a in names for b in names if a != b]
    random.Random(0).shuffle(pairs)          # circuit_common.sample_pairs(items, 64, seed=0)
    pairs = pairs[:64]
    recon, dropped = [], 0
    for base, src in pairs:                  # circuit_common.pair_rows: drop pairs whose golds
        for attr in ATTRS:                   # do not diverge (approximated by equal labels)
            if str(countries[base][attr]) == str(countries[src][attr]):
                dropped += 1
                continue
            recon.append({"row_index": len(recon), "base": base, "source": src, "attribute": attr})
    seen = {r["row_index"]: r["attribute"] for r in rows}
    ok = len(recon) == len(seen) and all(seen[r["row_index"]] == r["attribute"] for r in recon)
    return {r["row_index"]: r for r in recon}, dropped, ok


def result3():
    path = ROOT / "results/text_entity_contrast/flags_crossmodal/crossmodal_rows.jsonl"
    rows = read(path)
    pmap, dropped, ok = crossmodal_pairs(rows)
    out = {"source": str(path.relative_to(ROOT)), "pair_reconstruction": {
        "n_pairs": 64, "dropped_equal_label": dropped, "n_rows": len(pmap), "attribute_sequence_matches": ok},
        "expected": {"image": {"same": [211, 230], "cross": [211, 230]},
                     "text": {"same": [211, 232], "cross": [206, 232]}}, "by_cond": {}}
    assert ok, "pair reconstruction does not match crossmodal_rows' attribute sequence"
    modes = ("crossed", "base", "source")
    for cond in ["image", "text"]:
        rr = [r for r in rows if r["cond"] == cond]
        elig = ({r["row_index"] for r in rr if r["arm"] == "clean" and r["base_hit"]}
                & {r["row_index"] for r in rr if r["arm"] == "source_clean" and r["src_hit"]})
        hit = {(r["arm"], r["row_index"]): bool(r["src_hit"]) for r in rr}
        idx = sorted(elig)
        arms = ["install:movers<-same", "install:movers<-cross", "install:movers<-cross:normmatch",
                "install:random10<-same", "install:random10<-cross"]
        Y = np.array([[float(hit[(a, i)]) for a in arms] + [1.0] for i in idx])
        S = boot_sums(Y, [pmap[i]["base"] for i in idx], [pmap[i]["source"] for i in idx], modes)
        rate = lambda s: {a: s[..., j] / s[..., -1] for j, a in enumerate(arms)}  # noqa: E731
        P, D = rate(S["point"]), {m: rate(S[m]) for m in modes}
        res = {"n_eligible": len(idx), "n_base_entities": len({pmap[i]["base"] for i in idx}),
               "n_source_entities": len({pmap[i]["source"] for i in idx}), "rates": {}}
        for a in arms:
            k = int(S["point"][arms.index(a)])
            res["rates"][a] = {"hits": k, **summarize_stat(float(P[a]), {m: D[m][a] for m in modes}, modes),
                               "naive_wilson95": wilson(k, len(idx))}
        sa, ca = "install:movers<-same", "install:movers<-cross"
        res["same_minus_cross"] = summarize_stat(float(P[sa] - P[ca]), {m: D[m][sa] - D[m][ca] for m in modes},
                                                 modes, diff=True, tost_margin=5.0)
        b = sum(hit[(sa, i)] and not hit[(ca, i)] for i in idx)
        c = sum(hit[(ca, i)] and not hit[(sa, i)] for i in idx)
        res["mcnemar_exact"] = {"same_only": b, "cross_only": c, "p": mcnemar_exact(b, c)}
        exp = out["expected"][cond]
        res["reproduced"] = (res["rates"][sa]["hits"], res["rates"][ca]["hits"], len(idx)) == (
            exp["same"][0], exp["cross"][0], exp["same"][1])
        out["by_cond"][cond] = res
    return out


# ----------------------------------------------------------------------------------------
# result 4: P10 late-MLP freezes (head_severed, seed 1, n=128)
# ----------------------------------------------------------------------------------------
def result4():
    path = ROOT / "results/tier3/severed_loo_n128_s1/rows.jsonl"
    rows = read(path)
    summ = json.loads((path.parent / "summary.json").read_text())["by_attribute"]
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    modes = ("crossed", "base", "source")
    out = {"source": str(path.relative_to(ROOT)),
           "metric_note": "src_text = VADE whole-word match of the source label over all 128 rows "
                          "(the PAPER_CLAIM_AUDIT / TIER3_RESULTS headline); src_first = first-token "
                          "transfer over rows with distinct first tokens; third_text for @other arms.",
           "by_attribute": {}}
    for attr in ATTRS:
        rr = [r for r in rows if r["attribute"] == attr]
        by = {(r["arm"], r["row_index"]): r for r in rr}
        idx = sorted({r["row_index"] for r in rr})
        ref = {i: by[("clean", i)] for i in idx}
        cols, lay = [], {}
        for a in arms:
            lay[(a, "src_text")] = len(cols); cols.append([float(by[(a, i)]["src_text"]) for i in idx])
            lay[(a, "src_first")] = len(cols); cols.append([float(by[(a, i)]["src_first"] and by[(a, i)]["distinct_first"]) for i in idx])
            if a.endswith("@other"):
                lay[(a, "third_text")] = len(cols); cols.append([float(by[(a, i)]["third_text"]) for i in idx])
                lay[(a, "third_first")] = len(cols); cols.append([float(by[(a, i)]["third_first"] and by[(a, i)]["distinct3_first"]) for i in idx])
                lay[(a, "n3")] = len(cols); cols.append([float(by[(a, i)]["distinct3_first"]) for i in idx])
        lay["n"] = len(cols); cols.append([1.0] * len(idx))
        lay["nd"] = len(cols); cols.append([float(ref[i]["distinct_first"]) for i in idx])
        Y = np.array(cols).T
        S = boot_sums(Y, [ref[i]["base"] for i in idx], [ref[i]["source"] for i in idx], modes)

        def get(s, a, met):
            den = {"src_text": "n", "third_text": "n", "src_first": "nd", "third_first": (a, "n3")}[met]
            return s[..., lay[(a, met)]] / s[..., lay[den]]
        res = {"n_rows": len(idx), "n_base_entities": len({ref[i]["base"] for i in idx}),
               "n_source_entities": len({ref[i]["source"] for i in idx}), "arms": {}, "diffs": {}}
        for a in arms:
            res["arms"][a] = {}
            for met in ["src_text", "src_first"] + (["third_text", "third_first"] if a.endswith("@other") else []):
                st = summarize_stat(float(get(S["point"], a, met)), {m: get(S[m], a, met) for m in modes}, modes)
                st["summary_pct"] = 100 * summ[attr][a][met]
                st["reproduced"] = abs(st["point_pct"] - st["summary_pct"]) <= 0.5
                res["arms"][a][met] = st
        for a in ["heads+mlp[23-26]", "heads+mlp[23-26]@mean", "heads+mlp[25]@mean", "heads+mlp[27]"]:
            res["diffs"][f"heads - {a} [src_text]"] = summarize_stat(
                float(get(S["point"], "heads", "src_text") - get(S["point"], a, "src_text")),
                {m: get(S[m], "heads", "src_text") - get(S[m], a, "src_text") for m in modes}, modes, diff=True)
        out["by_attribute"][attr] = res
    return out


# ----------------------------------------------------------------------------------------
# result 5: composition E4 (flags) and X2b (brands)
# ----------------------------------------------------------------------------------------
def result5():
    modes = ("crossed", "base", "source")
    out = {"roles": "base = C (recipient image, router donor's image); source = B (mover donor image)",
           "by_entity": {}}
    for name, rel, exp in [("flags", "results/circuit_compose/flags/rows.jsonl", (432, 548)),
                           ("brands", "results/paper/x2b_compose_brands/rows.jsonl", None)]:
        rows = read(ROOT / rel)
        er = [r for r in rows if r["eligible"] and r["distinct"]]
        tests = [("compose", "B.A"), ("compose_random", "B.A"), ("movers", "B.X"), ("routers", "C.A"),
                 ("target_window", "B.A"), ("target_circuit", "B.A")]
        Y = np.array([[float(r["labels"][a] == lab) for a, lab in tests] + [1.0] for r in er])
        S = boot_sums(Y, [r["C"] for r in er], [r["B"] for r in er], modes)
        rate = lambda s: {f"{a}={lab}": s[..., j] / s[..., -1] for j, (a, lab) in enumerate(tests)}  # noqa: E731
        P, D = rate(S["point"]), {m: rate(S[m]) for m in modes}
        res = {"source": rel, "n_rows_all": len(rows), "n_eligible_distinct": len(er),
               "n_C_entities": len({r["C"] for r in er}), "n_B_entities": len({r["B"] for r in er}), "rates": {}}
        for j, key in enumerate(P):
            k = int(S["point"][j])
            res["rates"][key] = {"hits": k, **summarize_stat(float(P[key]), {m: D[m][key] for m in modes}, modes),
                                 "naive_wilson95": wilson(k, len(er)), "clopper_pearson95": clopper_pearson(k, len(er))}
        res["diffs"] = {"compose - compose_random [B.A]": summarize_stat(
            float(P["compose=B.A"] - P["compose_random=B.A"]),
            {m: D[m]["compose=B.A"] - D[m]["compose_random=B.A"] for m in modes}, modes, diff=True)}
        if exp:
            res["expected"] = list(exp)
            res["reproduced"] = (res["rates"]["compose=B.A"]["hits"], len(er)) == exp
        out["by_entity"][name] = res
    return out


# ----------------------------------------------------------------------------------------
# result 6: head (common10 blocks 21-23) vs MLP (23-26) selective edit, readout_jacobian
# ----------------------------------------------------------------------------------------
def result6():
    hd = ROOT / "results/readout_jacobian/flags"
    md = ROOT / "results/readout_jacobian/flags__mlp_hidden_b23-26"
    arms = {}
    for site, d in [("head", hd), ("mlp", md)]:
        for edit in ["readout", "isolated", "random"]:
            arms[f"{site}:{edit}"] = vade_records(d / f"{edit}.jsonl")
    summ = {"head": json.loads((hd / "eval_summary.json").read_text()),
            "mlp": json.loads((md / "eval_summary.json").read_text())}
    out = {"sources": [str(hd.relative_to(ROOT)), str(md.relative_to(ROOT))], "by_attribute": {}}
    for attr in ATTRS:
        blk = vade_block(arms, attr, diffs=[("mlp:readout", "head:readout", "iso"),
                                            ("mlp:isolated", "head:isolated", "iso"),
                                            ("mlp:readout", "head:readout", "cause"),
                                            ("mlp:isolated", "head:isolated", "cause"),
                                            ("mlp:readout", "head:readout", "final"),
                                            ("mlp:isolated", "head:isolated", "final")])
        rep = {}
        for arm, st in blk["arms"].items():
            site, edit = arm.split(":")
            e = summ[site][attr][edit]
            for met, key in [("cause", "cause"), ("iso", "iso_mean"), ("final", "final")]:
                st[met]["summary_pct"] = 100 * e[key]
                rep[f"{arm}:{met}"] = abs(st[met]["point_pct"] - 100 * e[key]) <= 0.5
        blk["reproduced_all"] = all(rep.values())
        blk["not_reproduced"] = [k for k, v in rep.items() if not v]
        out["by_attribute"][attr] = blk
    return out


# ----------------------------------------------------------------------------------------
# result 7: router8 held-out (P6 eval_B_rankA) -- aggregates only
# ----------------------------------------------------------------------------------------
def result7():
    path = ROOT / "results/tier3/attr_heads/eval_B_rankA.json"
    d = json.loads(path.read_text())
    n, items = d["n_rows"], len(d["items"])
    out = {"source": str(path.relative_to(ROOT)), "row_level_data": False,
           "note": "attr_head_trace stores only aggregate rates (no per-row records), so no entity "
                   "bootstrap is possible. Naive Wilson treats the 504 rows as independent; the "
                   "'items-as-n' Wilson uses n=42 held-out countries (12 rows each) as a crude "
                   "worst-case effective sample size (design effect = 12).",
           "n_rows": n, "n_items": items, "arms": {}}
    sel = {("suff", 8, "top"): None, ("suff", 16, "top"): None, ("suff", 8, "random"): None}
    for a in d["phase3_sufficiency"]["arms"]:
        if (("suff", a["k"], a["kind"]) in sel):
            out["arms"][f"sufficiency top-{a['k']} ({a['kind']})"] = a["first"]
    out["arms"]["ceiling (all 224 heads)"] = d["phase3_sufficiency"]["ceiling"]["first"]
    out["arms"]["question_patch_only"] = d["phase2"]["question_patch_only"]["first"]
    for a in d["phase2"]["knockouts"]:
        if a["k"] == 8:
            out["arms"][f"restore top-8 ({a['kind']})"] = a["first"]
    res = {}
    for k, v in out["arms"].items():
        hits = round(v * n)
        res[k] = {"point_pct": 100 * v, "hits": hits, "naive_wilson95": wilson(hits, n),
                  "items_as_n_wilson95": wilson(round(v * items), items)}
    out["arms"] = res
    return out


# ----------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------
def f1(x):
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.1f}"


def ci(c):
    return f"[{f1(c[0])}, {f1(c[1])}]"


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md(stats):
    L = ["# Paper statistics: entity-clustered bootstrap CIs", "",
         f"Generated by `results/paper_stats/compute_stats.py` (numpy only, {B} resamples, seed {SEED}, "
         "percentile intervals). **crossed** = base- and source-role entities resampled independently "
         "(row weight = product of draw counts); **base** / **source** = one-way bootstraps of one role. "
         "Bootstrap p for a difference = 2·min(#≤0+1, #≥0+1)/(B+1). All numbers are percent.", "",
         "A percentile interval at exactly 0 or 100 is degenerate (every resample is also 0/100); "
         "use the row-level Clopper-Pearson / Wilson column there.", ""]

    r = stats["result1_heldout_mover_sufficiency"]
    L += ["## 1. Held-out mover sufficiency (P3)", "", f"`{r['source']}`. VADE `score.py` cause, "
          "rows matched by (attribute, row_index); entities = tuple base/source countries.", "",
          "| attribute | arm | cause | expected | n cause rows | base / source ents | crossed CI | base CI | source CI | iso | final |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, b in r["by_attribute"].items():
        for arm in ["heldout", "random", "heldout_per_attr", "random_per_attr"]:
            c = b["arms"][arm]["cause"]
            exp = f1(r["expected_cause"][a]) if arm == "heldout" else ""
            L.append(f"| {a} | {arm} | {f1(c['point_pct'])} | {exp} | {b['n_cause_rows']} | "
                     f"{b['n_cause_base_entities']} / {b['n_cause_source_entities']} | {ci(c['ci95_crossed'])} | "
                     f"{ci(c['ci95_base'])} | {ci(c['ci95_source'])} | {f1(b['arms'][arm]['iso']['point_pct'])} "
                     f"{ci(b['arms'][arm]['iso']['ci95_crossed'])} | {f1(b['arms'][arm]['final']['point_pct'])} |")
    L += ["", "Paired heldout − random (cause):", "", "| attribute | diff | crossed CI | p (crossed) |", "|---|---|---|---|"]
    for a, b in r["by_attribute"].items():
        dd = b["diffs"]["heldout - random [cause]"]
        L.append(f"| {a} | {f1(dd['point_pct'])} | {ci(dd['ci95_crossed'])} | {pv(dd['p_boot_crossed'])} |")
    L += ["", "Reproduced (±0.5pp): " + ", ".join(f"{a}={b['reproduced']}" for a, b in r["by_attribute"].items()), ""]

    r = stats["result2_mover_zero_ablation"]
    L += ["## 2. Mover zero-ablation (P2)", "", f"`{r['source']}`. Accuracy = `correct` "
          "(paired rows: item × attribute × template). One-way bootstrap over the 84 countries.", "",
          "| scope | n rows / ents | clean | common10 | random (5 arms, range) | drop clean→common10 [CI] | drop common10 − mean random drop [CI] | p | McNemar clean vs c10 (row-level) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, b in r["by_scope"].items():
        A = b["accuracy"]
        rr = [A[x]["point_pct"] for x in r["random_arms"]]
        d1 = b["derived"]["drop_common10"]
        d2 = b["derived"]["drop_common10_minus_drop_random_mean"]
        mc = b["mcnemar_clean_vs_common10_rowlevel"]
        L.append(f"| {s} | {b['n_rows']} / {b['n_entities']} | {f1(A['clean']['point_pct'])} {ci(A['clean']['ci95_entity'])} | "
                 f"{f1(A['zero:common10']['point_pct'])} {ci(A['zero:common10']['ci95_entity'])} | {f1(min(rr))}–{f1(max(rr))} | "
                 f"{f1(d1['point_pct'])} {ci(d1['ci95_entity'])} | {f1(d2['point_pct'])} {ci(d2['ci95_entity'])} | "
                 f"{pv(d2['p_boot_entity'])} | {mc['clean_only']}/{mc['common10_only']}, p={pv(mc['p_exact'])} |")
    allrep = all(x["reproduced"] for b in r["by_scope"].values() for x in b["accuracy"].values())
    L += ["", f"All arm accuracies reproduce summary.json (±0.5pp): {allrep}.", ""]

    r = stats["result3_crossmodal"]
    pr = r["pair_reconstruction"]
    L += ["## 3. X1 cross-modal interchange", "", f"`{r['source']}`. Eligible = clean base run "
          "hits base token AND source's own run hits source token (`clean_eligible`); success = `src_hit`. "
          f"Rows carry no country codes, so (base, source) were reconstructed from `sample_pairs(seed=0, n=64)` "
          f"+ `pair_rows` ({pr['n_rows']} rows, {pr['dropped_equal_label']} equal-label drops; attribute sequence "
          f"matches every row_index: {pr['attribute_sequence_matches']}).", "",
          "| recipient | n elig | base / source ents | same donor | cross donor | same − cross | crossed 95% CI | crossed 90% CI | base 90% CI | source 90% CI | McNemar (same-only/cross-only) | TOST ±5pp p (crossed) | equivalent? (crossed / base / source) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond, b in r["by_cond"].items():
        s, c, d = b["rates"]["install:movers<-same"], b["rates"]["install:movers<-cross"], b["same_minus_cross"]
        L.append(f"| {cond} | {b['n_eligible']} | {b['n_base_entities']} / {b['n_source_entities']} | "
                 f"{s['hits']} = {f1(s['point_pct'])} {ci(s['ci95_crossed'])} | {c['hits']} = {f1(c['point_pct'])} {ci(c['ci95_crossed'])} | "
                 f"{f1(d['point_pct'])} | {ci(d['ci95_crossed'])} | {ci(d['ci90_crossed'])} | {ci(d['ci90_base'])} | {ci(d['ci90_source'])} | "
                 f"{b['mcnemar_exact']['same_only']}/{b['mcnemar_exact']['cross_only']}, p={pv(b['mcnemar_exact']['p'])} | "
                 f"{pv(d['tost_p_crossed'])} | {d['tost_equivalent_crossed']} / {d['tost_equivalent_base']} / {d['tost_equivalent_source']} |")
    L += ["", "Reproduced: " + ", ".join(f"{k}={v['reproduced']}" for k, v in r["by_cond"].items()) +
          ". Random-10 installs: 0 hits in every cell.", ""]

    r = stats["result4_late_mlp_freezes"]
    L += ["## 4. P10 late-MLP freezes", "", f"`{r['source']}`. {r['metric_note']}", "",
          "| attribute | n / base / source ents | movers only (src) | 23-26 @base (src) | 23-26 @mean (src) | 23-26 @other (third) | 25 @mean (src) | 27 @base (src) |",
          "|---|---|---|---|---|---|---|---|"]
    for a, b in r["by_attribute"].items():
        A = b["arms"]
        cell = lambda arm, met: f"{f1(A[arm][met]['point_pct'])} {ci(A[arm][met]['ci95_crossed'])}"  # noqa: E731
        L.append(f"| {a} | {b['n_rows']} / {b['n_base_entities']} / {b['n_source_entities']} | {cell('heads', 'src_text')} | "
                 f"{cell('heads+mlp[23-26]', 'src_text')} | {cell('heads+mlp[23-26]@mean', 'src_text')} | "
                 f"{cell('heads+mlp[23-26]@other', 'third_text')} | {cell('heads+mlp[25]@mean', 'src_text')} | "
                 f"{cell('heads+mlp[27]', 'src_text')} |")
    L += ["", "Leave-one-block-free at @mean (three of 23-26 frozen at the mean), src_text, crossed CI:", "",
          "| attribute | free 23 | free 24 | free 25 | free 26 |", "|---|---|---|---|---|"]
    loo = ["heads+mlp[24-26]@mean", "heads+mlp[23,25-26]@mean", "heads+mlp[23-24,26]@mean", "heads+mlp[23-25]@mean"]
    for a, b in r["by_attribute"].items():
        L.append(f"| {a} | " + " | ".join(f"{f1(b['arms'][x]['src_text']['point_pct'])} {ci(b['arms'][x]['src_text']['ci95_crossed'])}" for x in loo) + " |")
    L += ["", "Paired drops from the movers-only install (src_text), crossed CI and p:", "",
          "| attribute | − 23-26 @base | − 23-26 @mean | − 25 @mean | − 27 @base |", "|---|---|---|---|---|"]
    for a, b in r["by_attribute"].items():
        L.append(f"| {a} | " + " | ".join(
            f"{f1(v['point_pct'])} {ci(v['ci95_crossed'])} p={pv(v['p_boot_crossed'])}" for v in b["diffs"].values()) + " |")
    allrep = all(m["reproduced"] for b in r["by_attribute"].values() for arm in b["arms"].values() for m in arm.values())
    L += ["", f"Every arm × metric reproduces summary.json (±0.5pp): {allrep}.", ""]

    r = stats["result5_composition"]
    L += ["## 5. Composition (E4 flags, X2b brands)", "", f"Eligible = `eligible and distinct`; success = "
          f"`labels.compose == 'B.A'`. {r['roles']}.", "",
          "| entity | arm=label | hits / n | rate | C / B ents | crossed CI | C-only CI | B-only CI | Clopper-Pearson (rows iid) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e, b in r["by_entity"].items():
        for k, v in b["rates"].items():
            L.append(f"| {e} | {k} | {v['hits']} / {b['n_eligible_distinct']} | {f1(v['point_pct'])} | "
                     f"{b['n_C_entities']} / {b['n_B_entities']} | {ci(v['ci95_crossed'])} | {ci(v['ci95_base'])} | "
                     f"{ci(v['ci95_source'])} | {ci(v['clopper_pearson95'])} |")
    L += ["", "Reproduced flags 432/548: " + str(r["by_entity"]["flags"].get("reproduced")) +
          ". compose − compose_random: " + "; ".join(
              f"{e} {f1(b['diffs']['compose - compose_random [B.A]']['point_pct'])} "
              f"{ci(b['diffs']['compose - compose_random [B.A]']['ci95_crossed'])}" for e, b in r["by_entity"].items()), ""]

    r = stats["result6_head_vs_mlp_selective_edit"]
    L += ["## 6. Head vs MLP selective edit (readout_jacobian)", "", "VADE `score.py` cause / iso "
          "(iso = macro mean over the non-target queried attributes) on the held-out-country rows. "
          "Head site = common10 blocks 21-23 columns; MLP site = mlp_hidden blocks 23-26.", "",
          "| attribute | arm | cause [crossed CI] | iso [crossed CI] | final | n rows (cause) | base / source ents |",
          "|---|---|---|---|---|---|---|"]
    for a, b in r["by_attribute"].items():
        for arm in ["head:readout", "mlp:readout", "head:isolated", "mlp:isolated", "head:random", "mlp:random"]:
            st = b["arms"][arm]
            L.append(f"| {a} | {arm} | {f1(st['cause']['point_pct'])} {ci(st['cause']['ci95_crossed'])} | "
                     f"{f1(st['iso']['point_pct'])} {ci(st['iso']['ci95_crossed'])} | {f1(st['final']['point_pct'])} | "
                     f"{b['n_rows']} ({b['n_cause_rows']}) | {b['n_base_entities']} / {b['n_source_entities']} |")
    L += ["", "Paired MLP − head differences (crossed CI, base CI, source CI, p crossed):", "",
          "| attribute | comparison | diff | crossed CI | base CI | source CI | p |", "|---|---|---|---|---|---|---|"]
    for a, b in r["by_attribute"].items():
        for k, v in b["diffs"].items():
            L.append(f"| {a} | {k} | {f1(v['point_pct'])} | {ci(v['ci95_crossed'])} | {ci(v['ci95_base'])} | "
                     f"{ci(v['ci95_source'])} | {pv(v['p_boot_crossed'])} |")
    L += ["", "Reproduced eval_summary.json (±0.5pp, every arm × cause/iso/final): " + ", ".join(
        f"{a}={b['reproduced_all']}" + (f" (not: {b['not_reproduced']})" if b["not_reproduced"] else "")
        for a, b in r["by_attribute"].items()), ""]

    r = stats["result7_router8_heldout"]
    L += ["## 7. router8 held-out (P6, eval on B with A's ranking)", "", f"`{r['source']}`. {r['note']}", "",
          "| arm (first-token) | point | naive Wilson (n=504) | items-as-n Wilson (n=42) |", "|---|---|---|---|"]
    for k, v in r["arms"].items():
        L.append(f"| {k} | {f1(v['point_pct'])} | {ci(v['naive_wilson95'])} | {ci(v['items_as_n_wilson95'])} |")
    L.append("")
    return "\n".join(L)


def main():
    stats = {"config": {"resamples": B, "seed": SEED, "vade_root": str(VADE), "ci": "percentile"},
             "result1_heldout_mover_sufficiency": result1(),
             "result2_mover_zero_ablation": result2(),
             "result3_crossmodal": result3(),
             "result4_late_mlp_freezes": result4(),
             "result5_composition": result5(),
             "result6_head_vs_mlp_selective_edit": result6(),
             "result7_router8_heldout": result7()}
    (HERE / "stats.json").write_text(json.dumps(stats, indent=1, default=float) + "\n")
    (HERE / "STATS.md").write_text(md(stats))
    print("wrote", HERE / "stats.json", "and", HERE / "STATS.md")


if __name__ == "__main__":
    main()
