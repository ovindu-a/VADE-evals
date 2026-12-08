"""R1 (PAPER_TODO.md section 10a): re-score flags runs with corrected benchmark labels.

CPU only, no model. Run from the repo root:

    /usr/local/bin/python3 analysis/cpu_followups_2026_12/R1_labels/rescore.py [--no_bootstrap]

(any python3 with numpy; VADE_ROOT overrides the sibling ../VADE checkout.)

What it does
------------
Every run is scored three ways, all with ../VADE/eval/score.py's OWN matcher
(`contains_label`), imported by path and never modified:

  current        score.py unchanged: score.score() + score.summarize() on the same
                 (unpruned) data/flags/tuples the committed summaries used.
  fixed          label_fixes.json applied (corrected primary label + aliases, plus
                 v3/v6 'spoken' aliases for language), and every CAUSE row whose
                 accepted base and source answer sets overlap is dropped.
  fixed_primary  same overlay, but only cause rows whose corrected PRIMARY labels
                 are equal are dropped (sensitivity variant).

A row "matches" a side if ANY accepted string for that side passes
score.contains_label. cause / iso / final_score are computed by score.summarize_one
(the official formula and rounding) on the kept records.

Runs:
  * P3      results/tier3/head_swap_vade_heldout/*.jsonl          (VADE predictions format)
  * PhaseC  methods/interventions/*_predictions.jsonl              (VADE predictions format)
  * X11     results/x11_hold_checks/full/raw/x11_flags/rows.jsonl  (accuracy rows, `correct`)
  * P2      results/tier3/vrh_mover_random/rows.jsonl              (accuracy rows, `correct`)
  * no_intervention floor: the clean model's own answers
    (../VADE/models/Qwen2.5-VL-7B-Instruct/stats/flags_predictions.jsonl), placed on every
    tuples row as if they were the intervention's output (answer for the row's BASE
    country, queried attribute and template). For X11/P2 the floor is their own clean arm.

The P3 bootstrap CIs reuse results/paper_stats/compute_stats.py's vade_block (imported
by path; its module-level code only loads score.py and the tuples).

Outputs (outputs/): rescore.json (all numbers), tables.md, alias_usage.json,
overlay_evidence.json. Deterministic: no randomness except compute_stats' seeded
bootstrap (seed 0, 2000 resamples).
"""
import argparse
import collections
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VADE = Path(os.environ.get("VADE_ROOT", ROOT.parent / "VADE"))
OUT = HERE / "outputs"
ATTRS = ["capital", "currency", "language", "calling_code"]


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score = load_by_path("vade_score_r1", VADE / "eval/score.py")


def read(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


# ----------------------------------------------------------------------------------------
# overlay
# ----------------------------------------------------------------------------------------
class Overlay:
    def __init__(self, path, gt):
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        self.spoken_templates = set(spec["policy"]["spoken_templates"])
        self.gt = gt
        self.entries = {}
        for e in spec["entries"]:
            assert e["entity"] == "flags"
            key = (e["item"], e["attribute"])
            assert key not in self.entries, key
            assert gt[e["item"]][e["attribute"]] == e["original_label"], (key, gt[e["item"]][e["attribute"]])
            self.entries[key] = e

    def primary(self, item, attr):
        e = self.entries.get((item, attr))
        return e["label"] if e else str(self.gt[item][attr])

    def accepted(self, item, attr, template_id):
        e = self.entries.get((item, attr))
        if not e:
            return [str(self.gt[item][attr])]
        out = [e["label"]] + list(e["aliases"])
        if template_id in self.spoken_templates:
            out += list(e["spoken_aliases"])
        return list(dict.fromkeys(out))

    @staticmethod
    def which(gen, labels):
        """First accepted string found in gen (None if none)."""
        for lab in labels:
            if score.contains_label(gen, lab):
                return lab
        return None


def overlap(a, b):
    return any(score.contains_label(x, y) or score.contains_label(y, x) for x in a for y in b)


# ----------------------------------------------------------------------------------------
# VADE-format runs
# ----------------------------------------------------------------------------------------
def fixed_records(tuples, preds, ov, drop):
    """drop in {'overlap', 'primary'}. Returns (records, dropped_keys, alias_hits)."""
    recs, dropped, alias_hits = [], [], collections.Counter()
    for key, row in tuples.items():
        if key not in preds:
            continue
        q, tid = row["queried"], row["template_id"]
        acc_b = ov.accepted(row["base"], q, tid)
        acc_s = ov.accepted(row["source"], q, tid)
        is_cause = q == row["target_attribute"]
        if is_cause:
            same = (overlap(acc_b, acc_s) if drop == "overlap"
                    else score.normalize(ov.primary(row["base"], q)) == score.normalize(ov.primary(row["source"], q)))
            if same:
                dropped.append(key)
                continue
        gen = preds[key]
        ws, wb = Overlay.which(gen, acc_s), Overlay.which(gen, acc_b)
        ms, mb = ws is not None, wb is not None
        mt = ms if row["rule"] == "match_source" else mb
        # attribute a hit that the original labels would NOT give to the string that produced it
        orig_t = score.contains_label(gen, row["source_label"] if row["rule"] == "match_source" else row["base_label"])
        if mt and not orig_t:
            side, w = (row["source"], ws) if row["rule"] == "match_source" else (row["base"], wb)
            alias_hits[f"{side}/{q}/{w}/{'cause' if is_cause else 'iso'}"] += 1
        recs.append({"row_index": row["row_index"], "queried": q, "target_attribute": row["target_attribute"],
                     "rule": row["rule"], "generated_text": gen, "base": row["base"], "source": row["source"],
                     "matches_source": ms, "matches_base": mb, "matches_target": mt})
    return recs, dropped, alias_hits


def summarize(records):
    out = {}
    for attr, (rows, overall) in score.summarize(records).items():
        cause = [r for r in records if r["target_attribute"] == attr and r["queried"] == attr]
        out[attr] = {"overall": overall, "by_queried": rows,
                     "cause_hits": sum(r["matches_target"] for r in cause), "n_cause": len(cause),
                     "cause_base_match": sum(r["matches_base"] for r in cause)}
    return out


def score_vade_run(name, preds, tuples_all, ov):
    attrs = sorted({k[0] for k in preds})
    tuples = {k: v for k, v in tuples_all.items() if k[0] in attrs}
    cur, missing = score.score(tuples, preds)
    for r in cur:
        t = tuples[(r["target_attribute"], r["row_index"])]
        r["base"], r["source"] = t["base"], t["source"]
    res = {"n_rows": len(cur), "n_missing": len(missing), "current": summarize(cur)}
    recs = {"current": cur}
    usage = {}
    for variant, drop in [("fixed", "overlap"), ("fixed_primary", "primary")]:
        fr, dropped, hits = fixed_records(tuples, preds, ov, drop)
        res[variant] = summarize(fr)
        for a in res[variant]:
            res[variant][a]["n_dropped_cause"] = sum(1 for k in dropped if k[0] == a)
        recs[variant] = fr
        usage[variant] = dict(hits.most_common())
    return res, recs, usage


def committed_summary(path):
    d = json.loads(Path(path).read_text())
    return {a: v["overall"] for a, v in d["by_target_attribute"].items()}


# ----------------------------------------------------------------------------------------
# accuracy-format runs (X11, P2)
# ----------------------------------------------------------------------------------------
def score_accuracy_run(path, ov, gt):
    rows = read(path)
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    tally = collections.defaultdict(lambda: collections.Counter())
    mismatch, usage = [], collections.Counter()
    for r in rows:
        gen, it, a, tid = r["generated_text"], r["item"], r["attribute"], r["template_id"]
        cur = score.contains_label(gen, str(gt[it][a]))
        w = Overlay.which(gen, ov.accepted(it, a, tid))
        fix = w is not None
        if bool(r["correct"]) != cur:
            mismatch.append({"arm": r["arm"], "item": it, "attribute": a, "template_id": tid})
        if fix and not cur:
            usage[f"{it}/{a}/{w}"] += 1
        if cur and not fix:
            usage[f"{it}/{a}/LOST"] += 1
        for scope in ("all", a):
            t = tally[(r["arm"], scope)]
            t["n"] += 1
            t["stored"] += bool(r["correct"])
            t["current"] += cur
            t["fixed"] += fix
    out = {"arms": arms, "n_rows": len(rows), "stored_vs_current_mismatches": len(mismatch),
           "mismatch_examples": mismatch[:10], "acc": {}}
    for (arm, scope), t in tally.items():
        out["acc"].setdefault(arm, {})[scope] = {"n": t["n"], **{k: round(100 * t[k] / t["n"], 2)
                                                               for k in ("stored", "current", "fixed")}}
    # derived drops (pp), all scopes, for each scoring
    rand_zero = [a for a in arms if a.startswith("zero:common10:random")]
    rand_mean = [a for a in arms if a.startswith("mean:common10:random")]
    der = {}
    for scope in ["all"] + ATTRS:
        der[scope] = {}
        for sc in ("stored", "current", "fixed"):
            A = {a: out["acc"][a][scope][sc] for a in arms}
            d = {"clean": A["clean"], "drop_zero_common10": A["clean"] - A["zero:common10"],
                 "zero_random_range": [min(A[a] for a in rand_zero), max(A[a] for a in rand_zero)],
                 "drop_zero_common10_net_random": (A["clean"] - A["zero:common10"])
                 - (A["clean"] - sum(A[a] for a in rand_zero) / len(rand_zero))}
            if "mean:common10" in A:
                d["drop_mean_common10"] = A["clean"] - A["mean:common10"]
                d["drop_mean_common10_net_random"] = (A["clean"] - A["mean:common10"]) - (
                    A["clean"] - sum(A[a] for a in rand_mean) / len(rand_mean))
            if "zero:park_vrh" in A:
                d["drop_park_vrh"] = A["clean"] - A["zero:park_vrh"]
            der[scope][sc] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}
    out["derived"] = der
    out["alias_usage"] = dict(usage.most_common())
    return out


# ----------------------------------------------------------------------------------------
def same_label_counts(tuples, ov):
    out = {}
    for a in ATTRS:
        cause = [t for k, t in tuples.items() if k[0] == a and t["queried"] == a]
        orig = [t for t in cause if score.normalize(t["base_label"]) == score.normalize(t["source_label"])]
        prim = [t for t in cause if score.normalize(ov.primary(t["base"], a)) == score.normalize(ov.primary(t["source"], a))]
        ovl = [t for t in cause if overlap(ov.accepted(t["base"], a, t["template_id"]),
                                           ov.accepted(t["source"], a, t["template_id"]))]
        pairs = collections.Counter(f"{t['base']}-{t['source']}" for t in ovl)
        out[a] = {"n_cause": len(cause), "original_labels_equal": len(orig), "primary_labels_equal": len(prim),
                  "accepted_sets_overlap": len(ovl), "overlap_pairs": dict(sorted(pairs.items()))}
        # iso rows (queried == a in OTHER targets' files) are never dropped; count how many are
        # ambiguous (a source-leak answer would also be a correct base answer), for the record
        iso = [t for k, t in tuples.items() if k[0] != a and t["queried"] == a]
        out[a]["iso_rows_queried_here"] = len(iso)
        out[a]["iso_original_labels_equal"] = sum(score.normalize(t["base_label"]) == score.normalize(t["source_label"]) for t in iso)
        out[a]["iso_accepted_sets_overlap"] = sum(overlap(ov.accepted(t["base"], a, t["template_id"]),
                                                          ov.accepted(t["source"], a, t["template_id"])) for t in iso)
    return out


def overlay_evidence(ov, clean_rows):
    ev = {}
    for (item, attr), e in ov.entries.items():
        rows = [r for r in clean_rows if r["item_id"] == item and r["attribute"] == attr]
        per = []
        for r in sorted(rows, key=lambda r: r["template_id"]):
            per.append({"template": r["template_id"][-2:], "text": r["generated_text"][:60],
                        "original": score.contains_label(r["generated_text"], e["original_label"]),
                        "fixed": Overlay.which(r["generated_text"], ov.accepted(item, attr, r["template_id"]))})
        ev[f"{item}/{attr}"] = {"clean_original_correct": sum(p["original"] for p in per),
                                "clean_fixed_correct": sum(p["fixed"] is not None for p in per),
                                "n": len(per), "per_template": per}
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no_bootstrap", action="store_true", help="skip the P3 bootstrap CIs (compute_stats.vade_block)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    gt = json.loads((VADE / "data/flags/ground_truth.json").read_text(encoding="utf-8"))["countries"]
    ov = Overlay(HERE / "label_fixes.json", gt)
    tuples = score.load_tuples(str(VADE / "data/flags/tuples"), ATTRS, "test")
    for t in tuples.values():   # tuples' labels must be ground_truth's (so the overlay keys are right)
        assert str(gt[t["base"]][t["queried"]]) == t["base_label"] and str(gt[t["source"]][t["queried"]]) == t["source_label"]

    clean_rows = read(VADE / "models/Qwen2.5-VL-7B-Instruct/stats/flags_predictions.jsonl")
    clean = {(r["item_id"], r["attribute"], r["template_id"]): r["generated_text"] for r in clean_rows}
    floor_preds = {k: clean[(t["base"], t["queried"], t["template_id"])] for k, t in tuples.items()}

    result = {"vade_root": str(VADE), "tuples": "data/flags/tuples (unpruned test split, as the committed scores)",
              "same_label_counts": same_label_counts(tuples, ov), "runs": {}, "accuracy_runs": {}}
    usage_all = {}
    recs_keep = {}

    p3 = ROOT / "results/tier3/head_swap_vade_heldout"
    vade_runs = [("no_intervention", None, None)]
    for arm in ["heads_heldout", "random_heads_heldout", "heads_heldout_per_attr", "random_heads_heldout_per_attr"]:
        vade_runs.append((f"P3/{arm}", p3 / f"{arm}.jsonl",
                          {a: p3 / f"scores/{arm}/{a}/{arm}_summary.json" for a in ATTRS}))
    phc = ROOT / "methods/interventions"
    for stem, old in [("flags_flag_only_pca", "scores/flags_flag_only_pca_summary.json"),
                      ("flags_flag_ring1_pca", "scores/flags_flag_ring1_pca_summary.json"),
                      ("flags_flag_only_sae", "scores/flags_flag_only_sae_summary.json"),
                      ("flags_flag_ring1_sae", "scores/flags_flag_ring1_sae_summary.json"),
                      ("flags_flag_only_sae_kagglepool", "sae_kagglepool_flag_only_summary.json"),
                      ("flags_flag_ring1_sae_kagglepool", "sae_kagglepool_flag_ring1_summary.json")]:
        vade_runs.append((f"PhaseC/{stem}", phc / f"{stem}_predictions.jsonl", {"language": phc / old}))

    for name, path, old in vade_runs:
        preds = floor_preds if path is None else score.load_predictions(str(path))
        res, recs, usage = score_vade_run(name, preds, tuples, ov)
        res["source"] = "clean stats (no-op floor)" if path is None else str(path.relative_to(ROOT))
        if old:
            res["old"] = {}
            for a, p in old.items():
                if p.exists():
                    res["old"][a] = committed_summary(p).get(a)
        result["runs"][name] = res
        usage_all[name] = usage
        if name.startswith("P3/") or name == "no_intervention":
            recs_keep[name] = recs
        print(f"scored {name}: {res['n_rows']} rows, {res['n_missing']} missing")

    for name, rel in [("X11", "results/x11_hold_checks/full/raw/x11_flags/rows.jsonl"),
                      ("P2", "results/tier3/vrh_mover_random/rows.jsonl")]:
        r = score_accuracy_run(ROOT / rel, ov, gt)
        r["source"] = rel
        r["old_summary"] = {a: v for a, v in json.loads((ROOT / rel).with_name("summary.json").read_text())["summary"].items()}
        result["accuracy_runs"][name] = r
        usage_all[name] = r.pop("alias_usage")
        print(f"scored {name}: {r['n_rows']} rows, stored-vs-current mismatches {r['stored_vs_current_mismatches']}")

    # clean floor accuracy (all 84 items x 6 templates) current vs fixed
    fl = collections.defaultdict(collections.Counter)
    for r in clean_rows:
        it, a = r["item_id"], r["attribute"]
        fl[a]["n"] += 1
        fl[a]["stored"] += bool(r["correct"])
        fl[a]["current"] += score.contains_label(r["generated_text"], str(gt[it][a]))
        fl[a]["fixed"] += Overlay.which(r["generated_text"], ov.accepted(it, a, r["template_id"])) is not None
    result["clean_accuracy_all84"] = {a: {"n": c["n"], **{k: round(100 * c[k] / c["n"], 2) for k in ("stored", "current", "fixed")}}
                                      for a, c in fl.items()}

    # sensitivity: also accept the retired code ZMK for Zambia (NOT part of 'fixed'; see label_fixes.json)
    spec = json.loads((HERE / "label_fixes.json").read_text(encoding="utf-8"))
    spec["entries"].append({"entity": "flags", "item": "ZM", "attribute": "currency", "original_label": "ZMW",
                            "label": "ZMW", "aliases": ["ZMK"], "spoken_aliases": []})
    tmp = OUT / "_overlay_plus_zmk.json"
    tmp.write_text(json.dumps(spec, ensure_ascii=False))
    ov_zmk = Overlay(tmp, gt)
    tmp.unlink()
    sens = {}
    for name in ["no_intervention", "P3/heads_heldout", "P3/random_heads_heldout", "P3/heads_heldout_per_attr"]:
        path = None if name == "no_intervention" else p3 / (name.split("/")[1] + ".jsonl")
        preds = floor_preds if path is None else score.load_predictions(str(path))
        preds = {k: v for k, v in preds.items() if k[0] == "currency"}
        fr, _, _ = fixed_records({k: v for k, v in tuples.items() if k[0] == "currency"}, preds, ov_zmk, "overlap")
        sens[name] = summarize(fr)["currency"]
    for name in ("X11", "P2"):
        rr = score_accuracy_run(ROOT / result["accuracy_runs"][name]["source"], ov_zmk, gt)
        sens[name] = {arm: rr["acc"][arm]["currency"]["fixed"] for arm in rr["arms"]}
    result["sensitivity_accept_ZMK"] = sens

    if not args.no_bootstrap:
        cs = load_by_path("paper_compute_stats_r1", ROOT / "results/paper_stats/compute_stats.py")
        boot = {}
        for variant in ("current", "fixed", "fixed_primary"):
            arms = {"heldout": recs_keep["P3/heads_heldout"][variant],
                    "random": recs_keep["P3/random_heads_heldout"][variant],
                    "no_intervention": recs_keep["no_intervention"][variant]}
            arms = {n: {(r["target_attribute"], r["row_index"]): r for r in rr} for n, rr in arms.items()}
            boot[variant] = {}
            for a in ATTRS:
                blk = cs.vade_block(arms, a, modes=("crossed",),
                                    diffs=[("heldout", "random", "cause"), ("heldout", "no_intervention", "cause")])
                boot[variant][a] = {"n_cause_rows": blk["n_cause_rows"],
                                    "cause": {n: {k: blk["arms"][n]["cause"].get(k) for k in ("point_pct", "ci95_crossed")}
                                              for n in arms},
                                    "diffs": {k: {kk: v.get(kk) for kk in ("point_pct", "ci95_crossed")} for k, v in blk["diffs"].items()}}
        result["p3_bootstrap"] = boot

    (OUT / "rescore.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (OUT / "alias_usage.json").write_text(json.dumps(usage_all, indent=1, ensure_ascii=False))
    (OUT / "overlay_evidence.json").write_text(json.dumps(overlay_evidence(ov, clean_rows), indent=1, ensure_ascii=False))
    (OUT / "tables.md").write_text(tables_md(result))
    print(f"wrote {OUT}/rescore.json, alias_usage.json, overlay_evidence.json, tables.md")


# ----------------------------------------------------------------------------------------
def fmt(ci):
    return f"[{ci[0]:.1f}, {ci[1]:.1f}]"


def tables_md(R):
    L = ["# R1 re-score tables (generated by rescore.py; see ../RESULTS.md for reading)", ""]
    L += ["## Cause rows dropped as uninformative (flags test split)", "",
          "| attribute | n cause | original labels equal | corrected primary equal | accepted sets overlap (fixed) |",
          "|---|---|---|---|---|"]
    for a, c in R["same_label_counts"].items():
        L.append(f"| {a} | {c['n_cause']} | {c['original_labels_equal']} | {c['primary_labels_equal']} | {c['accepted_sets_overlap']} |")
    L += ["", "Iso rows are kept in every variant; rows whose base/source answer sets overlap (a source leak would score as iso-correct):", "",
          "| queried | iso rows | original labels equal | accepted sets overlap |", "|---|---|---|---|"]
    for a, c in R["same_label_counts"].items():
        L.append(f"| {a} | {c['iso_rows_queried_here']} | {c['iso_original_labels_equal']} | {c['iso_accepted_sets_overlap']} |")
    L += ["", "## VADE-format runs: cause / iso / final", "",
          "old = committed summary JSON; current = score.py unchanged; fixed = overlay + overlap drop; "
          "fixed_primary = overlay + primary-label drop. `cause k/n` = hits / kept cause rows.", "",
          "| run | target | old cause | current cause | fixed cause (k/n) | fixed_primary cause | old iso | current iso | fixed iso | old final | current final | fixed final |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in R["runs"].items():
        for a in sorted(r["current"]):
            o = (r.get("old") or {}).get(a) or {}
            c, f, fp = r["current"][a], r["fixed"][a], r["fixed_primary"][a]
            L.append(f"| {name} | {a} | {o.get('cause_accuracy', '')} | {c['overall'].get('cause_accuracy')} | "
                     f"{f['overall'].get('cause_accuracy')} ({f['cause_hits']}/{f['n_cause']}) | "
                     f"{fp['overall'].get('cause_accuracy')} | {o.get('iso_mean_accuracy', '')} | "
                     f"{c['overall'].get('iso_mean_accuracy')} | {f['overall'].get('iso_mean_accuracy')} | "
                     f"{o.get('final_score', '')} | {c['overall'].get('final_score')} | {f['overall'].get('final_score')} |")
    if "p3_bootstrap" in R:
        L += ["", "## P3 crossed bootstrap (compute_stats.vade_block, 2000 resamples, seed 0)", "",
              "| variant | attribute | n cause | heldout cause [CI] | random cause [CI] | floor cause [CI] | heldout - random [CI] | heldout - floor [CI] |",
              "|---|---|---|---|---|---|---|---|"]
        for v, by in R["p3_bootstrap"].items():
            for a, b in by.items():
                cc = lambda n: f"{b['cause'][n]['point_pct']:.1f} {fmt(b['cause'][n]['ci95_crossed'])}"  # noqa: E731
                dd = lambda k: f"{b['diffs'][k]['point_pct']:.1f} {fmt(b['diffs'][k]['ci95_crossed'])}"  # noqa: E731
                L.append(f"| {v} | {a} | {b['n_cause_rows']} | {cc('heldout')} | {cc('random')} | {cc('no_intervention')} | "
                         f"{dd('heldout - random [cause]')} | {dd('heldout - no_intervention [cause]')} |")
    L += ["", "## Accuracy runs (X11, P2): accuracy per arm (stored `correct` / current score.py / fixed)", ""]
    for name, r in R["accuracy_runs"].items():
        L += [f"### {name} (`{r['source']}`, {r['n_rows']} rows, stored-vs-current mismatches: "
              f"{r['stored_vs_current_mismatches']})", "",
              "| arm | all | capital | currency | language | calling_code |", "|---|---|---|---|---|---|"]
        for arm in r["arms"]:
            cells = [f"{r['acc'][arm][s]['stored']:.1f} / {r['acc'][arm][s]['current']:.1f} / {r['acc'][arm][s]['fixed']:.1f}"
                     for s in ["all"] + ATTRS]
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
        L += ["", "| scope | scoring | clean | drop zero:common10 | net of random | drop mean:common10 | net of random | zero random range |",
              "|---|---|---|---|---|---|---|---|"]
        for scope, by in r["derived"].items():
            for sc, d in by.items():
                L.append(f"| {scope} | {sc} | {d['clean']:.1f} | {d['drop_zero_common10']:.1f} | "
                         f"{d['drop_zero_common10_net_random']:.1f} | {d.get('drop_mean_common10', '')} | "
                         f"{d.get('drop_mean_common10_net_random', '')} | {d['zero_random_range']} |")
        L.append("")
    S = R.get("sensitivity_accept_ZMK")
    if S:
        L += ["## Sensitivity: also accept ZMK for Zambia (not part of fixed)", "",
              "| run | currency cause or accuracy |", "|---|---|"]
        for name, v in S.items():
            if "overall" in v:
                L.append(f"| {name} | cause {v['overall'].get('cause_accuracy')} ({v['cause_hits']}/{v['n_cause']}), iso {v['overall'].get('iso_mean_accuracy')} |")
            else:
                L.append(f"| {name} | " + ", ".join(f"{a} {x:.1f}" for a, x in v.items() if not a.startswith(('zero:common10:random', 'mean:common10:random'))) + " |")
        L.append("")
    L += ["## Clean model accuracy, all 84 countries x 6 templates (stored / current / fixed)", "",
          "| attribute | n | stored | current | fixed |", "|---|---|---|---|---|"]
    for a, c in R["clean_accuracy_all84"].items():
        L.append(f"| {a} | {c['n']} | {c['stored']} | {c['current']} | {c['fixed']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
