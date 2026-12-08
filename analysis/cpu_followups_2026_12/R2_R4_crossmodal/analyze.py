"""R2 (equivalence of the cross-modal mover interchange + logit-difference asymmetry) and R4 (same
items fail in both modalities) on the five crossmodal runs. CPU only, numpy only.

Inputs: crossmodal_rows.jsonl of each run (see reconstruct_rows.RUNS) and row_maps.json from
reconstruct_rows.py (run it first; this script runs it if row_maps.json is missing).

Bootstrap: results/paper_stats/compute_stats.py's engine, imported (boot_sums, summarize_stat,
pct_ci, boot_p, mcnemar_exact, wilson; B=2000, numpy default_rng(0) re-seeded per call). Modes:
crossed (base and source entities resampled independently, Owen's pigeonhole weights), base
(one-way), source (one-way). Pooled analyses (several runs) use the same weights STRATIFIED by entity
type (countries / brands / people resampled separately; a row's weight = count(base) x count(source));
rows of two runs that share an item share its weight.

Eligibility (identical to text_entity_contrast's clean_eligible / summary.json and to compute_stats
result 3): a row is eligible in recipient condition c iff, in condition c, the clean base run's argmax
at the divergence column is the base token (arm `clean`, base_hit) AND the source's own clean run's
argmax is the source token (arm `source_clean`, src_hit). R4 uses rows eligible in BOTH conditions.

Usage (repo root):  /usr/local/bin/python3 analysis/cpu_followups_2026_12/R2_R4_crossmodal/analyze.py
Writes results.json and RESULTS.md next to this file.
"""
import collections
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import reconstruct_rows as rr  # noqa: E402

spec = importlib.util.spec_from_file_location("compute_stats", ROOT / "results/paper_stats/compute_stats.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

MODES = ("crossed", "base", "source")
MARGIN = 5.0
SAME, CROSS, NORM = "install:movers<-same", "install:movers<-cross", "install:movers<-cross:normmatch"
CONDS = ("image", "text")
ENTITY_FACTS = {"flags": ["capital", "currency", "language", "calling_code"],
                "brands": ["hq_country"], "celebrities": ["nationality", "native_language"]}
MOVERS = {"flags_crossmodal": "common10", "x13_brands": "common10", "x13_celebrities": "common10",
          "x2b_brands": "own 8 (brands image_head_pipeline)", "x2b_celebrities": "own 8 (celebrities image_head_pipeline)"}
COMMON10 = ["flags_crossmodal", "x13_brands", "x13_celebrities"]
ORDER = ["flags_crossmodal", "x2b_brands", "x2b_celebrities", "x13_brands", "x13_celebrities"]
MIN_ROWS = 10


# ------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------
def load_run(name, maps):
    entity, rel = rr.RUNS[name]
    recs = rr.read(ROOT / rel / "crossmodal_rows.jsonl")
    summ = json.loads((ROOT / rel / "summary.json").read_text())
    rows = {int(j): v for j, v in maps[name]["rows"].items()}
    for r in recs:
        assert rows[r["row_index"]][2] == r["attribute"], (name, r["row_index"])
    hit = {(r["cond"], r["arm"], r["row_index"]): bool(r["src_hit"]) for r in recs}
    bhit = {(r["cond"], r["arm"], r["row_index"]): bool(r["base_hit"]) for r in recs}
    ld = {(r["cond"], r["arm"], r["row_index"]): float(r["ld"]) for r in recs}
    elig = {c: sorted({j for j in rows if bhit[(c, "clean", j)]} & {j for j in rows if hit[(c, "source_clean", j)]})
            for c in CONDS}
    # reproduce summary.json's eligible counts and arm rates before trusting anything
    repro = {}
    for c in CONDS:
        s = summ["crossmodal"]["install"][c]
        ok = s["n_eligible"] == len(elig[c])
        for arm in (SAME, CROSS, NORM):
            k = sum(hit[(c, arm, j)] for j in elig[c])
            ok &= abs(k / len(elig[c]) - s["arms"][arm]["transfer"]) < 1e-12
            ok &= abs(np.mean([ld[(c, arm, j)] for j in elig[c]]) - s["arms"][arm]["mean_ld"]) < 1e-9
        repro[c] = ok
    assert all(repro.values()), (name, repro)
    return {"name": name, "entity": entity, "rows": rows, "hit": hit, "ld": ld, "elig": elig,
            "base": {j: f"{entity}:{v[0]}" for j, v in rows.items()},
            "source": {j: f"{entity}:{v[1]}" for j, v in rows.items()},
            "attr": {j: v[2] for j, v in rows.items()}}


def subsets(run):
    attrs = list(dict.fromkeys(run["attr"][j] for j in sorted(run["rows"])))
    out = [("all", attrs)]
    if run["entity"] != "flags":
        out.append(("entity_facts", ENTITY_FACTS[run["entity"]]))
        out.append(("non_entity_facts", [a for a in attrs if a not in ENTITY_FACTS[run["entity"]]]))
    out += [(a, [a]) for a in attrs]
    return out


# ------------------------------------------------------------------------------------------
# bootstrap helpers
# ------------------------------------------------------------------------------------------
def boot_strat(Y, base, source, strata, modes=MODES, chunk=200):
    """compute_stats.boot_sums, with entity draws done separately per stratum (entity type)."""
    Y = np.asarray(Y, dtype=np.float64)
    out = {"point": Y.sum(0)}
    keys_b = sorted(set(base))
    keys_s = sorted(set(source))
    bi = np.array([keys_b.index(x) for x in base])
    si = np.array([keys_s.index(x) for x in source])
    sb = collections.defaultdict(list)
    ss = collections.defaultdict(list)
    for k in keys_b:
        sb[k.split(":")[0]].append(keys_b.index(k))
    for k in keys_s:
        ss[k.split(":")[0]].append(keys_s.index(k))

    def draw(rng, groups, n_all, r):
        W = np.zeros((r, n_all))
        for g in sorted(groups):
            idx = groups[g]
            W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=r)
        return W
    for mode in modes:
        rng = np.random.default_rng(cs.SEED)
        res = np.empty((cs.B, Y.shape[1]))
        for start in range(0, cs.B, chunk):
            r = min(chunk, cs.B - start)
            W = draw(rng, sb, len(keys_b), r)[:, bi] if mode in ("crossed", "base") else np.ones((r, len(bi)))
            if mode in ("crossed", "source"):
                W = W * draw(rng, ss, len(keys_s), r)[:, si]
            res[start:start + r] = W @ Y
        out[mode] = res
    return out


def boot(Y, base, source, pooled=False):
    if pooled:
        return boot_strat(Y, base, source, None)
    return cs.boot_sums(Y, base, source, MODES)


def normal_p(t):
    return math.erfc(abs(t) / math.sqrt(2))


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher test on [[a, b], [c, d]] (rows independent; reference only)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d

    def pmf(x):
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)
    p0 = pmf(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-9)))


def verdict(st, k_disc, bound):
    """Equivalence verdict at +-MARGIN pp from the crossed-bootstrap intervals. With fewer than 5
    discordant rows the bootstrap distribution of same-cross is (near-)degenerate, so equivalence is then
    claimed only if the exact bound on |same-cross| (one-sided 95% Clopper-Pearson upper limit of the
    discordant fraction, rows independent) is also below the margin."""
    ci90, ci95 = st["ci90_crossed"], st["ci95_crossed"]
    if ci90[0] > -MARGIN and ci90[1] < MARGIN:
        if k_disc >= 5 or bound < MARGIN:
            return "EQUIVALENT"
        return "INCONCLUSIVE (degenerate)"
    if ci95[0] > 0 or ci95[1] < 0:
        return "DIFFERENT"
    return "INCONCLUSIVE"


# ------------------------------------------------------------------------------------------
# R2a: same vs cross donor, TOST
# ------------------------------------------------------------------------------------------
def r2a_block(runs_rows, pooled):
    """runs_rows: [(run, cond, [row ids])]. Returns the TOST block or None when too small."""
    Y, base, source = [], [], []
    for run, cond, ids in runs_rows:
        for j in ids:
            Y.append([float(run["hit"][(cond, SAME, j)]), float(run["hit"][(cond, CROSS, j)]),
                      float(run["hit"][(cond, NORM, j)]), 1.0])
            base.append(run["base"][j])
            source.append(run["source"][j])
    n = len(Y)
    if n < MIN_ROWS:
        return {"n": n, "skipped": f"fewer than {MIN_ROWS} rows"}
    S = boot(Y, base, source, pooled)
    P = S["point"]
    rate = {m: S[m][:, :3] / S[m][:, 3:4] for m in MODES}
    out = {"n": n, "n_base_entities": len(set(base)), "n_source_entities": len(set(source)),
           "hits_same": int(P[0]), "hits_cross": int(P[1]), "hits_normmatch": int(P[2])}
    for k, name in enumerate(("same", "cross", "normmatch")):
        out[f"rate_{name}"] = cs.summarize_stat(float(P[k] / P[3]), {m: rate[m][:, k] for m in MODES}, MODES)
    out["same_minus_cross"] = cs.summarize_stat(float((P[0] - P[1]) / P[3]),
                                                {m: rate[m][:, 0] - rate[m][:, 1] for m in MODES},
                                                MODES, diff=True, tost_margin=MARGIN)
    Ya = np.array(Y)
    b = int(((Ya[:, 0] == 1) & (Ya[:, 1] == 0)).sum())
    c = int(((Ya[:, 0] == 0) & (Ya[:, 1] == 1)).sum())
    out["mcnemar_exact"] = {"same_only": b, "cross_only": c, "p": cs.mcnemar_exact(b, c)}
    bound = cs.clopper_pearson(b + c, n, alpha=0.10)[1]
    out["exact_bound_abs_diff_pp"] = bound
    out["same_minus_cross"]["verdict"] = verdict(out["same_minus_cross"], b + c, bound)
    out["same_minus_cross"]["verdict_by_mode"] = {
        m: ("EQUIVALENT" if out["same_minus_cross"][f"tost_equivalent_{m}"] else "not shown") for m in MODES}
    return out


# ------------------------------------------------------------------------------------------
# R2b: logit-difference asymmetry
# ------------------------------------------------------------------------------------------
def r2b_block(runs_rows, pooled, sign=None):
    """Paired ld differences. Columns: ld(cross)-ld(same), ld(normmatch)-ld(same), 1.
    sign: optional {cond: +-1} multiplying the cross-minus-same difference (text-donor-minus-image-donor)."""
    Y, base, source = [], [], []
    for run, cond, ids in runs_rows:
        sg = 1.0 if sign is None else sign[cond]
        for j in ids:
            ls = run["ld"][(cond, SAME, j)]
            Y.append([sg * (run["ld"][(cond, CROSS, j)] - ls), sg * (run["ld"][(cond, NORM, j)] - ls), 1.0])
            base.append(run["base"][j])
            source.append(run["source"][j])
    n = len(Y)
    if n < MIN_ROWS:
        return {"n": n, "skipped": f"fewer than {MIN_ROWS} rows"}
    Ya = np.array(Y)
    S = boot(Ya, base, source, pooled)
    out = {"n": n, "n_base_entities": len(set(base)), "n_source_entities": len(set(source))}
    for k, name in enumerate(("cross_minus_same", "normmatch_minus_same")):
        x = Ya[:, k]
        d = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "median": float(np.median(x)),
             "frac_positive": float((x > 0).mean()), "frac_negative": float((x < 0).mean())}
        t = d["mean"] / (d["sd"] / math.sqrt(n)) if d["sd"] > 0 else float("inf")
        d["naive_paired_t"] = t
        d["naive_p_normal_approx"] = normal_p(t)
        for m in MODES:
            draws = S[m][:, k] / S[m][:, 2]
            d[f"ci95_{m}"] = cs.pct_ci(draws)
            d[f"p_boot_{m}"] = cs.boot_p(draws)
        out[name] = d
    return out


# ------------------------------------------------------------------------------------------
# R4: same items fail in both modalities
# ------------------------------------------------------------------------------------------
def r4_block(runs_rows, donor, pooled):
    """runs_rows: [(run, None, ids eligible in both)]. donor: 'same' (image<-image vs text<-text) or
    'cross' (image<-text vs text<-image)."""
    arm = SAME if donor == "same" else CROSS
    Y, base, source = [], [], []
    for run, _, ids in runs_rows:
        for j in ids:
            fi = 1.0 - run["hit"][("image", arm, j)]
            ft = 1.0 - run["hit"][("text", arm, j)]
            Y.append([fi * ft, fi, (1 - fi) * ft, 1 - fi, ft])
            base.append(run["base"][j])
            source.append(run["source"][j])
    n = len(Y)
    Ya = np.array(Y) if Y else np.zeros((0, 5))
    P = Ya.sum(0)
    a, b = int(P[0]), int(P[1] - P[0])           # image fail & text fail ; image fail & text ok
    c, d = int(P[2]), int(P[3] - P[2])           # image ok & text fail   ; image ok & text ok
    out = {"n": n, "table": {"img_fail_txt_fail": a, "img_fail_txt_ok": b, "img_ok_txt_fail": c, "img_ok_txt_ok": d}}
    if n < MIN_ROWS or P[1] == 0 or P[3] == 0:
        out["skipped"] = "too few rows or no image failures / no image successes"
        return out
    S = boot(Ya, base, source, pooled)
    with np.errstate(invalid="ignore", divide="ignore"):
        p1 = {m: S[m][:, 0] / S[m][:, 1] for m in MODES}
        p0 = {m: S[m][:, 2] / S[m][:, 3] for m in MODES}
    out["n_base_entities"], out["n_source_entities"] = len(set(base)), len(set(source))
    out["p_txtfail_given_imgfail"] = cs.summarize_stat(a / (a + b), p1, MODES)
    out["p_txtfail_given_imgok"] = cs.summarize_stat(c / (c + d), p0, MODES)
    out["p_txtfail_marginal"] = (a + c) / n
    out["difference"] = cs.summarize_stat(a / (a + b) - c / (c + d), {m: p1[m] - p0[m] for m in MODES}, MODES,
                                          diff=True)
    out["finite_draws_crossed"] = int(np.isfinite(p1["crossed"] - p0["crossed"]).sum())
    out["fisher_exact_naive_p"] = fisher_two_sided(a, b, c, d)
    return out


def all_arm_failures(run, ids):
    out = []
    for j in ids:
        if not any(run["hit"][(c, arm, j)] for c in CONDS for arm in (SAME, CROSS)):
            b, s, a = run["rows"][j]
            out.append({"row_index": j, "base": b, "source": s, "attribute": a})
    return out


# ------------------------------------------------------------------------------------------
# 87.1 / 88.3 check
# ------------------------------------------------------------------------------------------
def heads_check():
    s = json.loads((ROOT / "results/text_entity_contrast/flags/summary.json").read_text())["heads"]
    common10 = [[int(x) for x in h.split(".")] for h in "21.1,21.5,22.13,22.15,22.17,22.19,23.3,23.4,23.6,23.17".split(",")]
    t_arm, i_arm = s["text"]["arms"]["install:image_movers"], s["image"]["arms"]["install:text_top10"]
    return {
        "source": "results/text_entity_contrast/flags/summary.json -> heads.<cond>.arms",
        "87.1": {"cond": "text", "arm": "install:image_movers", "transfer_pct": 100 * t_arm["transfer"],
                 "hits": round(t_arm["transfer"] * t_arm["n"]), "n": t_arm["n"],
                 "head_set": s["text"]["sets"]["image_movers"], "head_set_is_common10": s["text"]["sets"]["image_movers"] == common10,
                 "L_e": s["text"]["L_e"]},
        "88.3": {"cond": "image", "arm": "install:text_top10", "transfer_pct": 100 * i_arm["transfer"],
                 "hits": round(i_arm["transfer"] * i_arm["n"]), "n": i_arm["n"],
                 "head_set": s["image"]["sets"]["text_top10"], "text_ranking_top10": s["text"]["top20"][:10],
                 "L_e": s["image"]["L_e"]},
        "same_modality_reference": {"text_top10_in_text": 100 * s["text"]["arms"]["install:top10"]["transfer"],
                                    "image_movers_in_image": 100 * s["image"]["arms"]["install:image_movers"]["transfer"],
                                    "image_top10_in_text": 100 * s["text"]["arms"]["install:image_top10"]["transfer"]},
    }


# ------------------------------------------------------------------------------------------
def main():
    if not (HERE / "row_maps.json").exists():
        rr.main()
    maps = json.loads((HERE / "row_maps.json").read_text())
    runs = {n: load_run(n, maps) for n in ORDER}
    # the flags reconstruction and TOST must reproduce compute_stats result 3 exactly
    r3 = cs.result3()

    res = {"config": {"resamples": cs.B, "seed": cs.SEED, "tost_margin_pp": MARGIN, "modes": MODES,
                      "verdict_rule": "EQUIVALENT if crossed-bootstrap 90% CI of same-cross lies inside (-5, +5) pp and "
                                      "(>=5 discordant rows or exact Clopper-Pearson bound on the discordant fraction "
                                      "< 5 pp; else 'INCONCLUSIVE (degenerate)'); DIFFERENT if the crossed 95% CI "
                                      "excludes 0 (and not equivalent); else INCONCLUSIVE",
                      "min_rows": MIN_ROWS},
           "reconstruction": {n: {k: v for k, v in maps[n].items() if k != "rows"} for n in ORDER},
           "R2a": {}, "R2b": {}, "R4": {}, "R4_all_arm_failures": {}, "heads_87_88": heads_check()}

    for n in ORDER:
        run = runs[n]
        res["R2a"][n], res["R2b"][n], res["R4"][n] = {}, {}, {}
        both = sorted(set(run["elig"]["image"]) & set(run["elig"]["text"]))
        for sname, attrs in subsets(run):
            res["R2a"][n][sname], res["R2b"][n][sname] = {}, {}
            for c in CONDS:
                ids = [j for j in run["elig"][c] if run["attr"][j] in attrs]
                res["R2a"][n][sname][c] = r2a_block([(run, c, ids)], False)
                res["R2b"][n][sname][c] = r2b_block([(run, c, ids)], False)
            ids_i = [j for j in run["elig"]["image"] if run["attr"][j] in attrs]
            ids_t = [j for j in run["elig"]["text"] if run["attr"][j] in attrs]
            res["R2b"][n][sname]["text_donor_minus_image_donor"] = r2b_block(
                [(run, "image", ids_i), (run, "text", ids_t)], True, sign={"image": 1.0, "text": -1.0})
            ids_b = [j for j in both if run["attr"][j] in attrs]
            res["R4"][n][sname] = {d: r4_block([(run, None, ids_b)], d, False) for d in ("same", "cross")}
        res["R4_all_arm_failures"][n] = {"n_both_eligible": len(both), "rows": all_arm_failures(run, both)}
        if n == "flags_crossmodal":
            mine = res["R2a"][n]["all"]
            for c in CONDS:
                a, b = mine[c]["same_minus_cross"], r3["by_cond"][c]["same_minus_cross"]
                assert all(np.allclose(a[k], b[k]) for k in b), ("flags TOST does not reproduce compute_stats", c)
            res["reconstruction"][n]["reproduces_compute_stats_result3"] = True

    # pooled analyses
    def pick(names, c, facts):
        out = []
        for n in names:
            run = runs[n]
            keep = ENTITY_FACTS[run["entity"]] if facts else None
            out.append((run, c, [j for j in run["elig"][c] if keep is None or run["attr"][j] in keep]))
        return out
    pooled = {}
    for label, names in (("common10_runs", COMMON10), ("all_5_runs", ORDER)):
        for facts in (False, True):
            key = f"{label}{'__entity_facts' if facts else '__all_attributes'}"
            pooled[key] = {"runs": names, "R2a": {}, "R2b": {}, "R4": {}}
            for c in CONDS:
                if label == "common10_runs":
                    pooled[key]["R2a"][c] = r2a_block(pick(names, c, facts), True)
                pooled[key]["R2b"][c] = r2b_block(pick(names, c, facts), True)
            pooled[key]["R2b"]["text_donor_minus_image_donor"] = r2b_block(
                pick(names, "image", facts) + pick(names, "text", facts), True, sign={"image": 1.0, "text": -1.0})
            bl = []
            for n in names:
                run = runs[n]
                keep = ENTITY_FACTS[run["entity"]] if facts else None
                bl.append((run, None, [j for j in sorted(set(run["elig"]["image"]) & set(run["elig"]["text"]))
                                       if keep is None or run["attr"][j] in keep]))
            pooled[key]["R4"] = {d: r4_block(bl, d, True) for d in ("same", "cross")}
    res["pooled"] = pooled
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (HERE / "RESULTS.md").write_text(markdown(res, runs))
    print("wrote", HERE / "results.json", "and", HERE / "RESULTS.md")


# ------------------------------------------------------------------------------------------
# markdown
# ------------------------------------------------------------------------------------------
def f1(x):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.1f}"


def ci(c, k=1):
    return f"[{c[0]:.{k}f}, {c[1]:.{k}f}]"


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def r2a_row(name, cond, sub, b):
    if "skipped" in b:
        return f"| {name} | {cond} | {sub} | {b['n']} | – | – | – | – | – | – | – | – | skipped |"
    d = b["same_minus_cross"]
    mc = b["mcnemar_exact"]
    vm = "/".join("E" if d[f"tost_equivalent_{m}"] else "·" for m in MODES)
    return (f"| {name} | {cond} | {sub} | {b['n']} ({b['n_base_entities']}b/{b['n_source_entities']}s) | "
            f"{f1(b['rate_same']['point_pct'])} | {f1(b['rate_cross']['point_pct'])} | {d['point_pct']:+.1f} | "
            f"{ci(d['ci95_crossed'])} | {ci(d['ci90_crossed'])} | {pv(d['tost_p_crossed'])} | "
            f"{mc['same_only']}/{mc['cross_only']} | {b['exact_bound_abs_diff_pp']:.1f} | **{d['verdict']}** ({vm}) |")


def r2b_row(name, cond, sub, b):
    if "skipped" in b:
        return f"| {name} | {cond} | {sub} | {b['n']} | skipped |||||||"
    d, nm = b["cross_minus_same"], b["normmatch_minus_same"]
    return (f"| {name} | {cond} | {sub} | {b['n']} | {d['mean']:+.3f} | {ci(d['ci95_crossed'], 3)} | "
            f"{pv(d['p_boot_crossed'])} | {pv(max(d['p_boot_base'], d['p_boot_source']))} | {d['naive_paired_t']:+.1f} | "
            f"{d['frac_positive']:.2f}/{d['frac_negative']:.2f} | {nm['mean']:+.3f} {ci(nm['ci95_crossed'], 3)} |")


def r4_row(name, sub, donor, b):
    t = b["table"]
    if "skipped" in b:
        return (f"| {name} | {sub} | {donor} | {b['n']} | {t['img_fail_txt_fail']}/{t['img_fail_txt_ok']}/"
                f"{t['img_ok_txt_fail']}/{t['img_ok_txt_ok']} | – | – | – | – | skipped |")
    p1, p0, d = b["p_txtfail_given_imgfail"], b["p_txtfail_given_imgok"], b["difference"]
    return (f"| {name} | {sub} | {donor} | {b['n']} | {t['img_fail_txt_fail']}/{t['img_fail_txt_ok']}/"
            f"{t['img_ok_txt_fail']}/{t['img_ok_txt_ok']} | {p1['point_pct']:.1f} {ci(p1['ci95_crossed'])} | "
            f"{p0['point_pct']:.1f} {ci(p0['ci95_crossed'])} | {d['point_pct']:+.1f} {ci(d['ci95_crossed'])} | "
            f"{pv(d['p_boot_crossed'])} | {pv(b['fisher_exact_naive_p'])} |")


def markdown(res, runs):
    L = []
    A = L.append
    A("# R2 / R4: cross-modal mover interchange — equivalence, ld asymmetry, shared failures\n")
    A("Generated by `analysis/cpu_followups_2026_12/R2_R4_crossmodal/analyze.py` (after `reconstruct_rows.py`). "
      "CPU only, numpy only, deterministic (bootstrap B=2000, `default_rng(0)` re-seeded per call, via "
      "`results/paper_stats/compute_stats.py`'s engine, imported). Every number below is recomputed from the "
      "runs' `crossmodal_rows.jsonl`; per-run eligible counts, arm transfer rates and mean ld were asserted to "
      "equal each run's `summary.json` before any statistic was computed, and the flags TOST was asserted to "
      "equal `results/paper_stats/stats.json` result 3 exactly.\n")
    A(VERDICT_PLACEHOLDER)
    A("## Runs, arms, eligibility\n")
    A("| run | path | movers | rows | eligible image / text / both |")
    A("|---|---|---|---|---|")
    for n in ORDER:
        r = runs[n]
        both = len(set(r["elig"]["image"]) & set(r["elig"]["text"]))
        A(f"| {n} | `{rr.RUNS[n][1]}` | {MOVERS[n]} | {len(r['rows'])} | {len(r['elig']['image'])} / "
          f"{len(r['elig']['text'])} / {both} |")
    A("")
    A("Arms (text_entity_contrast.phase_crossmodal): `install:movers<-same` = the mover heads' outputs (o_proj "
      "input, last column) from the SOURCE item's clean run in the RECIPIENT's own modality; "
      "`install:movers<-cross` = the same heads' outputs from the source item's clean run in the OTHER modality "
      "(cross-modal activation interchange); `normmatch` = cross values rescaled per head to the recipient's own "
      "norms. `ld` = logit(source token) − logit(base token) at the divergence column.\n")
    A("**Eligibility rule (exact):** a row is eligible for recipient condition c iff, in condition c, the clean "
      "base run's argmax at the divergence column is the base token (`clean`.base_hit) AND the source item's own "
      "clean run's argmax is the source token (`source_clean`.src_hit) — `circuit_common.clean_eligible`, the "
      "population of every `summary.json` and of compute_stats result 3. R4 uses rows eligible in BOTH "
      "conditions. Off flags, rows exist at all only where both items' IMAGE answers contain their labels and the "
      "TEXT and IMAGE answers agree token-for-token through the divergence token (`own_pair_rows`), so the "
      "interchange is tested only on items both modalities already answer identically.\n")
    A("Bootstrap modes: crossed = base and source entities resampled independently (Owen pigeonhole); base / "
      "source = one-way. Pooled rows: entity draws stratified by entity type, items shared across runs share "
      "a weight. Verdicts use the crossed mode; `E` flags in the R2a verdict column show which of "
      "crossed/base/source individually pass TOST.\n")

    A("## Row identity reconstruction (needed for entity clustering)\n")
    A("`crossmodal_rows.jsonl` holds no item names. flags: reconstructed exactly (compute_stats.crossmodal_pairs). "
      "Off flags: see `reconstruct_rows.py`'s docstring — image answers from the x12 attn_cutoff clean run "
      "(same controlled prompt), minimal correctness flips to hit the run's own `model_wrong`, and an alignment "
      "of the kept-row attribute sequence under an exact model of `modality_agree`; x2b brands anchored on x13 "
      "brands by each row's clean/source_clean ld vector. A row counts as unique only if re-solving with its "
      "candidate forbidden is infeasible.\n")
    A("| run | rows | unique | flips vs x12 | independent checks |")
    A("|---|---|---|---|---|")
    for n in ORDER:
        m = res["reconstruction"][n]
        chk = []
        if m.get("cross_check_vs_x13"):
            c = m["cross_check_vs_x13"]
            chk.append(f"{c['shared_rows']} rows shared with x13 carry the same ld 4-vector "
                       f"(max |Δ| ≤ {c['max_abs_ld_diff_quantiles_50_90_99_100'][3]:.3f})")
        if m.get("duplicate_ld_check"):
            dc = m["duplicate_ld_check"]
            chk.append(f"duplicate-prompt groups agree on ld: clean {dc['clean']['n_groups']} groups max spread "
                       f"{dc['clean']['max_spread']:.3f}, source_clean {dc['source_clean']['n_groups']} groups max "
                       f"spread {dc['source_clean']['max_spread']:.3f}")
        if n == "flags_crossmodal":
            chk.append("attribute sequence matches; TOST reproduces stats.json result 3")
        fl = (", ".join("/".join(x) for x in m["flips_vs_x12"]) or "none") if "flips_vs_x12" in m else \
            ("n/a (stored labels)" if n == "flags_crossmodal" else "anchored on x13_brands")
        A(f"| {n} | {m['n_rows']} | {m['n_unique']} | {fl} | {'; '.join(chk)} |")
    amb = res["reconstruction"]["x2b_brands"].get("ambiguous", {})
    if amb:
        for j, o in amb.items():
            A(f"\nNot uniquely recoverable: x2b_brands row {j} ({o[0][2]}) could be any of "
              + ", ".join(f"{b}<-{s}" for b, s, _ in o) + ". The solver's first choice is used; it is a "
              "founded_year row, so no entity-fact result depends on it.")
    A("")

    A("## R2a — paired equivalence (TOST ±5 pp) of cross- vs same-modality donor\n")
    A("same−cross in percentage points. n = eligible rows (distinct base / source entities). 95% and 90% CIs: "
      "crossed bootstrap. TOST p = max of the two one-sided bootstrap p's (crossed). discordant = "
      "same-only / cross-only rows. exact bound = one-sided 95% Clopper-Pearson upper limit of the discordant "
      "fraction (pp), a model-free bound on |same−cross| treating rows as independent. Verdict: EQUIVALENT if the "
      "crossed 90% CI lies inside ±5 pp (and, when fewer than 5 rows are discordant, the exact bound is also "
      "< 5 pp, else `INCONCLUSIVE (degenerate)`); DIFFERENT if the crossed 95% CI excludes 0; otherwise "
      "INCONCLUSIVE.\n")
    A("| run | recipient | attributes | n | same % | cross % | same−cross | 95% CI | 90% CI | TOST p | discordant | exact bound | verdict (c/b/s) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ORDER:
        for sub, blk in res["R2a"][n].items():
            for c in CONDS:
                A(r2a_row(n, c, sub, blk[c]))
    for key, p in res["pooled"].items():
        if p["R2a"]:
            for c in CONDS:
                A(r2a_row(f"POOLED {key}", c, "", p["R2a"][c]))
    A("")

    A("## R2b — logit-difference asymmetry: ld(cross donor) − ld(same donor), paired per row\n")
    A("Positive = the cross-modal donor pushes harder toward the source token. Into an IMAGE recipient the cross "
      "donor is the TEXT run; into a TEXT recipient it is the IMAGE run. `text_donor_minus_image_donor` folds "
      "both recipients onto one axis (image rows: cross−same; text rows: same−cross). p_boot = crossed; "
      "p 1-way = the larger of the base-only / source-only p's. naive t = mean/(sd/√n), rows treated as "
      "independent (the review's t≈5–9 estimate is of this kind). Last column: same quantity for the "
      "norm-matched cross donor.\n")
    A("| run | recipient | attributes | n | mean Δld | 95% CI (crossed) | p_boot | p 1-way | naive t | frac +/− | normmatch Δld [95% CI] |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ORDER:
        for sub, blk in res["R2b"][n].items():
            for c in CONDS + ("text_donor_minus_image_donor",):
                A(r2b_row(n, c if c in CONDS else "both (txt−img donor)", sub, blk[c]))
    for key, p in res["pooled"].items():
        for c in CONDS + ("text_donor_minus_image_donor",):
            A(r2b_row(f"POOLED {key}", c if c in CONDS else "both (txt−img donor)", "", p["R2b"][c]))
    A("")

    A("## R4 — do the same rows fail in both modalities?\n")
    A("Rows eligible in BOTH conditions. donor `same`: image←image vs text←text installs; donor `cross`: "
      "image←text vs text←image. Table = image-fail&text-fail / image-fail&text-ok / image-ok&text-fail / "
      "image-ok&text-ok. Percentages with crossed-bootstrap 95% CIs; Δ = P(text fails | image fails) − "
      "P(text fails | image ok). Fisher p treats rows as independent (reference only).\n")
    A("| run | attributes | donor | n | table | P(txt fail \\| img fail) | P(txt fail \\| img ok) | Δ [95% CI] | p_boot | Fisher p |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for n in ORDER:
        for sub, blk in res["R4"][n].items():
            for d in ("same", "cross"):
                A(r4_row(n, sub, d, blk[d]))
    for key, p in res["pooled"].items():
        for d in ("same", "cross"):
            A(r4_row(f"POOLED {key}", "", d, p["R4"][d]))
    A("")
    A("### Rows that fail in ALL four install arms (image←same, image←cross, text←same, text←cross)\n")
    for n in ORDER:
        f = res["R4_all_arm_failures"][n]
        by_attr = collections.Counter(r["attribute"] for r in f["rows"])
        A(f"**{n}** — {len(f['rows'])} of {f['n_both_eligible']} both-eligible rows; by attribute: "
          + ", ".join(f"{a} {k}" for a, k in by_attr.most_common()))
        ents = collections.Counter(x for r in f["rows"] for x in (r["base"], r["source"]))
        rep = [f"{e} ×{k}" for e, k in ents.most_common() if k >= 3]
        if rep:
            A(f"  (items in ≥3 of them: {', '.join(rep)})")
        A("")
        if f["rows"]:
            A("<details><summary>rows</summary>\n")
            for a in sorted(by_attr):
                A(f"- {a}: " + "; ".join(f"{r['base']}←{r['source']}" for r in f["rows"] if r["attribute"] == a))
            A("\n</details>\n")

    h = res["heads_87_88"]
    A("## Check: what the flags 87.1% / 88.3% are\n")
    A(f"Source: `{h['source']}` (the E6 run, `heads` phase; code `methods/text_entity_contrast.py`, `heads` block).\n")
    A(f"- **87.1%** = {h['87.1']['hits']}/{h['87.1']['n']} = {h['87.1']['transfer_pct']:.2f}%: recipient = TEXT, arm "
      f"`install:image_movers`. The head SET is the fixed flags mover list (common10: "
      f"{'yes' if h['87.1']['head_set_is_common10'] else 'NO'}); the VALUES installed are `zp`, the TEXT base "
      f"run's own head outputs with the source's text entity residual patched in at L_e={h['87.1']['L_e']} "
      "(`entity_patch`). No image activation is involved.")
    A(f"- **88.3%** = {h['88.3']['hits']}/{h['88.3']['n']} = {h['88.3']['transfer_pct']:.2f}%: recipient = IMAGE, arm "
      f"`install:text_top10`. The head SET is the text condition's top-10 ranking "
      f"({', '.join('.'.join(map(str, x)) for x in h['88.3']['head_set'])}); the VALUES are the IMAGE run's own "
      f"entity-patched (L_e={h['88.3']['L_e']}) head outputs. No text activation is involved.")
    A(f"- Both are head-SET transfers with within-modality donors (\"the same heads suffice in both modalities\"), "
      f"NOT cross-modal activation interchange. For reference, same-modality: text top-10 in text "
      f"{h['same_modality_reference']['text_top10_in_text']:.2f}%, common10 in image "
      f"{h['same_modality_reference']['image_movers_in_image']:.2f}%, image top-10 in text "
      f"{h['same_modality_reference']['image_top10_in_text']:.2f}%. The activation-interchange numbers are "
      "`flags_crossmodal`'s `install:movers<-cross` (R2a table above).\n")
    A("## Not reproduced / caveats\n")
    A("- Off-flags row identities are reconstructed, not read: see the reconstruction table (all unique except one "
      "x2b_brands founded_year row). The model's TEXT answers are never observed; they enter only through the "
      "kept/dropped pattern.\n"
      "- x2b runs use each entity's own 8 movers, x13 runs common10; they share pairs, so pooling x2b with x13 "
      "counts overlapping rows twice (the stratified bootstrap shares item weights but does not de-duplicate). "
      "The `common10_runs` pool has no such overlap.\n"
      "- Pooling `all_5_runs` mixes two mover sets; it is reported for R2b/R4 only.\n"
      "- Per-attribute TOST at n≈40-80 is mostly INCONCLUSIVE: a single discordant row is already 1.3-2.5 pp and "
      "the crossed bootstrap of a few discordant rows is wide. INCONCLUSIVE is not evidence of a difference.\n"
      "- Bootstrap intervals on conditional probabilities (R4) with few image failures are wide and can be "
      "degenerate ([0, 0] or [100, 100]) when every resample has the same outcome; read the 2x2 counts.\n")
    return "\n".join(L).replace(VERDICT_PLACEHOLDER, verdict_section(res))


VERDICT_PLACEHOLDER = "@@VERDICT@@"


def key_findings(res):
    P = res["pooled"]
    L = ["## Key findings (numbers pulled from results.json)\n"]
    for key in ("common10_runs__all_attributes", "common10_runs__entity_facts"):
        parts = []
        for c in CONDS:
            d = P[key]["R2a"][c]["same_minus_cross"]
            parts.append(f"into {c} {d['point_pct']:+.1f} pp (90% CI {ci(d['ci90_crossed'])}, TOST p "
                         f"{pv(d['tost_p_crossed'])}) -> {d['verdict']}")
        L.append(f"- R2a, common10 runs pooled ({key.split('__')[1]}): same−cross " + "; ".join(parts) + ".")
    d = res["R2a"]["x2b_celebrities"]["entity_facts"]["image"]
    L.append(f"- R2a exception: x2b celebrities (own 8 movers), image recipient, entity facts: cross (text donor) "
             f"beats same by {-d['same_minus_cross']['point_pct']:.1f} pp (95% CI "
             f"{ci([-x for x in d['same_minus_cross']['ci95_crossed'][::-1]])}; discordant "
             f"{d['mcnemar_exact']['same_only']}/{d['mcnemar_exact']['cross_only']}) -> not equivalent; the text "
             "payload is stronger, not weaker.")
    signs = []
    for n in ORDER:
        b = res["R2b"][n]["all"]
        signs.append(f"{n} {b['image']['cross_minus_same']['mean']:+.2f}/{b['text']['cross_minus_same']['mean']:+.2f} "
                     f"(p {pv(b['image']['cross_minus_same']['p_boot_crossed'])}/"
                     f"{pv(b['text']['cross_minus_same']['p_boot_crossed'])})")
    L.append("- R2b, ld(cross)−ld(same) into image / text, all attributes, crossed-bootstrap p: " + "; ".join(signs)
             + ".")
    pos = all(res["R2b"][n]["all"]["image"]["cross_minus_same"]["mean"] > 0 and
              res["R2b"][n]["all"]["text"]["cross_minus_same"]["mean"] < 0 for n in ORDER)
    pmax = max(res["R2b"][n]["all"][c]["cross_minus_same"]["p_boot_crossed"] for n in ORDER for c in CONDS)
    L.append(f"  Sign pattern (+ into image, − into text) in all five runs: {'yes' if pos else 'NO'}; largest "
             f"crossed p over the ten run×recipient tests: {pv(pmax)}. Off flags, the entity-fact-only asymmetry is "
             "clear for celebrities and weaker for brands hq_country (x2b: crossed p>0.15; x13: folded p<0.05); "
             "flags entity facts = all four flags attributes. See the R2b table.")
    for key in ("common10_runs__all_attributes", "common10_runs__entity_facts", "all_5_runs__entity_facts"):
        b = P[key]["R2b"]["text_donor_minus_image_donor"]["cross_minus_same"]
        L.append(f"- R2b pooled {key}: text-donor minus image-donor ld = {b['mean']:+.3f} (95% CI "
                 f"{ci(b['ci95_crossed'], 3)}, p_boot {pv(b['p_boot_crossed'])}, naive t {b['naive_paired_t']:+.1f}).")
    for key in ("common10_runs__all_attributes", "common10_runs__entity_facts"):
        for dn in ("same", "cross"):
            b = P[key]["R4"][dn]
            L.append(f"- R4 {key}, {dn} donor: P(text fails | image fails) {b['p_txtfail_given_imgfail']['point_pct']:.1f}% "
                     f"{ci(b['p_txtfail_given_imgfail']['ci95_crossed'])} vs P(text fails | image ok) "
                     f"{b['p_txtfail_given_imgok']['point_pct']:.1f}% {ci(b['p_txtfail_given_imgok']['ci95_crossed'])} "
                     f"(n={b['n']}, table {'/'.join(str(v) for v in b['table'].values())}).")
    L.append("  The all-attribute R4 numbers are dominated by founded_year/industry/birth_year/occupation rows, which "
             "fail in every arm of both modalities (the movers do not carry those attributes), so a high "
             "P(text fails | image fails) there is partly mechanical. The entity-fact rows and per-attribute rows "
             "are the informative test.")
    L.append("")
    return "\n".join(L)


def verdict_section(res):
    L = [key_findings(res), "## Plain-language verdict: equivalent at ±5 pp?\n"]
    for n in ORDER:
        parts = []
        for sub, blk in res["R2a"][n].items():
            if n != "flags_crossmodal" and sub not in ("all", "entity_facts"):
                continue
            for c in CONDS:
                b = blk[c]
                if "skipped" in b:
                    continue
                d = b["same_minus_cross"]
                parts.append(f"{sub}/{c}: {d['verdict']} ({d['point_pct']:+.1f} pp, 90% CI {ci(d['ci90_crossed'])})")
        L.append(f"- **{n}** ({MOVERS[n]}): " + "; ".join(parts))
    for key, p in res["pooled"].items():
        for c in CONDS:
            b = p["R2a"].get(c)
            if b and "skipped" not in b:
                d = b["same_minus_cross"]
                L.append(f"- **POOLED {key}** into {c}: {d['verdict']} ({d['point_pct']:+.1f} pp, 90% CI "
                         f"{ci(d['ci90_crossed'])}, n={b['n']})")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
