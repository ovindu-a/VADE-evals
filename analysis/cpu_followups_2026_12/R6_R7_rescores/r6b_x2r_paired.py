"""R6b -- X2r gating split (head_cross --gold own) re-scored on PAIRED rows.

Inputs: results/paper/x2r_cross_{brands,celebrities}/*.jsonl (written by methods/head_cross.py
with --gold own). Each row is one (base A, donor B, Q1, Q2, cell) generation with its label
from head_cross.classify_own (`excluded` = some needed own answer is wrong) and the four own
answers in row["own"].

Unit = (base, donor, Q1). An ARM = the donor question Q2: the `flag` cell (Q2 == Q1, "donor
asked the same question") and each `both` cell (Q2 != Q1). Following head_cross.informative()
and PAPER_CLAIM_AUDIT 1.3's recomputation, a row counts iff its label != excluded AND base and
donor answer Q1 differently (own answers, head_cross.norm_answer). Transfer = label ==
source_q1 ("B's answer to Q1").

UNPAIRED (reproduces the audit table): every valid row of each arm.
PAIRED: only units valid in EVERY arm for that Q1, so all arms score the same (A, B, Q1).
CIs: 95% percentile cluster bootstrap (2,000 draws, seed 0) resampling BASE items, and
separately DONOR items (rows sharing an item are correlated); paired differences vs the
same-question arm use the same resamples.
"""
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, cluster_bootstrap, pct, read_jsonl, rel, write_out  # noqa: E402

RUNS = {
    "brands": {"dir": "results/paper/x2r_cross_brands", "n": 256},
    "celebrities": {"dir": "results/paper/x2r_cross_celebrities", "n": 128},
}
FILES = ["common10_n{n}_own_matched.jsonl", "common10_n{n}_own_step0.jsonl", "top8_n{n}_own_matched.jsonl"]
KIND = {  # what the donor's question is, relative to Q1
    ("hq_country", "founded_year"): "a year", ("hq_country", "industry"): "a category",
    ("nationality", "native_language"): "another entity fact", ("nationality", "birth_year"): "a year",
    ("nationality", "occupation"): "a category",
    ("native_language", "nationality"): "another entity fact", ("native_language", "birth_year"): "a year",
    ("native_language", "occupation"): "a category",
}
ORDER = ["same question", "another entity fact", "a year", "a category"]


def norm_answer(text):  # == methods/head_cross.py norm_answer
    return re.sub(r"\s+", " ", str(text)).strip().casefold().rstrip(" .,;:!")


def kind(r):
    return "same question" if r["q2"] == r["q1"] else KIND[(r["q1"], r["q2"])]


def valid(r):
    return r["label"] != "excluded" and norm_answer(r["own"]["base_q1"]) != norm_answer(r["own"]["source_q1"])


def analyse(rows):
    rows = [r for r in rows if r["cell"] in ("flag", "both")]
    out = {}
    for q1 in sorted({r["q1"] for r in rows}):
        rq = [r for r in rows if r["q1"] == q1]
        arms = sorted({r["q2"] for r in rq}, key=lambda q2: ORDER.index(kind({"q1": q1, "q2": q2})))
        by_unit = defaultdict(dict)
        for r in rq:
            u = (r["base"], r["donor_flag"], q1)
            assert r["q2"] not in by_unit[u], ("duplicate", u, r["q2"])
            by_unit[u][r["q2"]] = r
        n_units = len(by_unit)
        n_units_all_arms_present = sum(len(v) == len(arms) for v in by_unit.values())
        paired_units = [u for u, v in by_unit.items() if len(v) == len(arms) and all(valid(x) for x in v.values())]
        res = {"arms": {}, "n_units": n_units, "n_units_with_every_arm_generated": n_units_all_arms_present,
               "n_paired_units": len(paired_units),
               "n_paired_distinct_bases": len({u[0] for u in paired_units}),
               "n_paired_distinct_donors": len({u[1] for u in paired_units})}
        same_q2 = q1
        for q2 in arms:
            un = [r for r in rq if r["q2"] == q2 and valid(r)]
            pa = [by_unit[u][q2] for u in paired_units]
            rate = lambda rs: (100.0 * sum(r["label"] == "source_q1" for r in rs) / len(rs)) if rs else None
            arm = {"kind": kind({"q1": q1, "q2": q2}),
                   "unpaired": {"n": len(un), "k": sum(r["label"] == "source_q1" for r in un),
                                "source_q1_pct": pct(sum(r["label"] == "source_q1" for r in un), len(un)),
                                "n_rows_generated": sum(r["q2"] == q2 for r in rq),
                                "n_excluded": sum(r["q2"] == q2 and r["label"] == "excluded" for r in rq)},
                   "paired": {"n": len(pa), "k": sum(r["label"] == "source_q1" for r in pa),
                              "source_q1_pct": pct(sum(r["label"] == "source_q1" for r in pa), len(pa)),
                              "base_q1_pct": pct(sum(r["label"] == "base_q1" for r in pa), len(pa)),
                              "other_pct": pct(sum(r["label"] in ("other", "ambiguous") for r in pa), len(pa)),
                              "source_q2_pct": pct(sum(r["label"] == "source_q2" for r in pa), len(pa))}}
            if pa:
                for ck, ci in (("ci_cluster_base", lambda r: r["base"]), ("ci_cluster_donor", lambda r: r["donor_flag"])):
                    lo, hi = cluster_bootstrap(pa, rate, ci)
                    arm["paired"][ck] = [round(lo, 1), round(hi, 1)]
                if q2 != same_q2:
                    # paired difference vs the same-question arm, resampling units by cluster
                    units = [(by_unit[u][same_q2], by_unit[u][q2]) for u in paired_units]
                    diff = lambda us: (100.0 * (sum(b["label"] == "source_q1" for _, b in us)
                                                - sum(a["label"] == "source_q1" for a, _ in us)) / len(us)) if us else None
                    d = diff(units)
                    arm["paired"]["diff_vs_same_pp"] = round(d, 1)
                    for ck, ci in (("diff_ci_cluster_base", lambda t: t[0]["base"]),
                                   ("diff_ci_cluster_donor", lambda t: t[0]["donor_flag"])):
                        lo, hi = cluster_bootstrap(units, diff, ci)
                        arm["paired"][ck] = [round(lo, 1), round(hi, 1)]
                    # discordant pairs (McNemar-style counts)
                    arm["paired"]["only_same_transfers"] = sum(a["label"] == "source_q1" and b["label"] != "source_q1" for a, b in units)
                    arm["paired"]["only_this_transfers"] = sum(a["label"] != "source_q1" and b["label"] == "source_q1" for a, b in units)
            res["arms"][q2] = arm
        out[q1] = res
    return out


def main():
    out = {"_method": __doc__.strip().splitlines()[0], "runs": {}}
    for ent, cfg in RUNS.items():
        for f in FILES:
            path = os.path.join(REPO, cfg["dir"], f.format(n=cfg["n"]))
            rows = read_jsonl(path)
            assert all(r.get("gold") == "own" for r in rows), path
            out["runs"][f"{ent}/{os.path.basename(path)}"] = {"path": rel(path), "n_rows": len(rows),
                                                             "by_q1": analyse(rows)}
    write_out("r6b_x2r_paired.json", out)
    for key, run in out["runs"].items():
        print(key)
        for q1, res in run["by_q1"].items():
            print(f"  Q1={q1}: units {res['n_units']}, paired {res['n_paired_units']}")
            for q2, a in res["arms"].items():
                p = a["paired"]
                print(f"    {a['kind']:>20} ({q2}): unpaired {a['unpaired']['source_q1_pct']} (n={a['unpaired']['n']})"
                      f" | paired {p['source_q1_pct']} (n={p['n']}) base-CI {p.get('ci_cluster_base')} donor-CI {p.get('ci_cluster_donor')}"
                      f" diff {p.get('diff_vs_same_pp')} {p.get('diff_ci_cluster_base')} {p.get('diff_ci_cluster_donor')}")


if __name__ == "__main__":
    main()
