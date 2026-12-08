"""R3: P9 mover-subset experiment (results/tier3/mover_subsets/heads_rows.jsonl) as a panel.

CPU only. Run from the repo root:
    /usr/local/bin/python3 analysis/cpu_followups_2026_12/R3_R5_movers/r3_mover_subsets.py

Definitions (ld = logit(source divergence token) - logit(base divergence token), per row):
  single gain_h   = mean(ld[single:h] - ld[clean])
  joint gain      = mean(ld[image_movers] - ld[clean])          (image_movers == the 10 common10 heads; L_e=21)
  LOO cost_h      = mean(ld[image_movers] - ld[loo:-h])
  interaction_ab  = mean(ld[pair:a+b] - ld[single:a] - ld[single:b] + ld[clean])
  superadditivity = joint gain / sum_h single gain_h
  transfer        = mean(src_hit)  (argmax at the divergence column == source token)
Populations: ALL 252 rows, and ELIGIBLE rows (clean base_hit AND source_clean src_hit; the log's 230/232).
Bootstrap: entity-clustered on (base, source) countries reconstructed with circuit_common.sample_pairs(seed=0,
n=64) + pair_rows (equal-label approximation of "golds never diverge"), verified against the rows'
attribute sequence. crossed = Owen pigeonhole (base and source countries resampled independently).
"""
import collections
import csv
import hashlib
import json
import random
import sys

import numpy as np

sys.dont_write_bytecode = True
from common import B, HERE, ROOT, SEED, VADE, have_mpl, pct_ci, read_jsonl, spearman, spearman_perm, update_results  # noqa: E402

RUN = ROOT / "results/tier3/mover_subsets"
ATTRS = ["capital", "currency", "language", "calling_code"]
CONDS = ["image", "text"]


def reconstruct_pairs(rows, n_pairs, seed):
    gt_path = VADE / "data/flags/ground_truth.json"
    gt_sha = hashlib.sha256(gt_path.read_bytes()).hexdigest()
    countries = json.loads(gt_path.read_text())["countries"]
    names = sorted(countries)
    pairs = [(a, b) for a in names for b in names if a != b]
    random.Random(seed).shuffle(pairs)
    recon, dropped = [], []
    for base, src in pairs[:n_pairs]:
        for attr in ATTRS:
            if str(countries[base][attr]) == str(countries[src][attr]):
                dropped.append((base, src, attr))
                continue
            recon.append({"row_index": len(recon), "base": base, "source": src, "attribute": attr})
    seen = {r["row_index"]: r["attribute"] for r in rows}
    ok = len(recon) == len(seen) and all(seen.get(r["row_index"]) == r["attribute"] for r in recon)
    return {r["row_index"]: r for r in recon}, dropped, ok, gt_sha


def boot_weights(base, source, mode, rng):
    def idx(labels):
        u = sorted(set(labels))
        p = {x: i for i, x in enumerate(u)}
        return np.array([p[x] for x in labels]), len(u)
    bi, nb = idx(base)
    si, ns = idx(source)
    cb = rng.multinomial(nb, np.full(nb, 1 / nb), size=B).astype(float)
    cs = rng.multinomial(ns, np.full(ns, 1 / ns), size=B).astype(float)
    if mode == "crossed":
        return cb[:, bi] * cs[:, si]
    if mode == "base":
        return cb[:, bi]
    return cs[:, si]


def main():
    rows = read_jsonl(RUN / "heads_rows.jsonl")
    summary = json.loads((RUN / "summary.json").read_text())
    cfg = summary["config"]
    movers = cfg["movers"].split(",")
    assert (RUN / "rows.jsonl").stat().st_size == 0
    pmap, dropped, ok, gt_sha = reconstruct_pairs(rows, cfg["n_pairs"], cfg["seed"])
    assert ok, "pair reconstruction does not match heads_rows' attribute sequence"
    out = {"source": str((RUN / "heads_rows.jsonl").relative_to(ROOT)), "n_records": len(rows),
           "movers": movers, "L_e": summary["entity_layer"],
           "pair_reconstruction": {"n_pairs": cfg["n_pairs"], "seed": cfg["seed"], "n_rows": len(pmap),
                                   "dropped_equal_label": [list(d) for d in dropped],
                                   "attribute_sequence_matches": ok, "ground_truth_sha256": gt_sha,
                                   "ground_truth_sha_matches_run": gt_sha == summary["ground_truth_sha256"]},
           "by_cond": {}}

    for cond in CONDS:
        sets = summary["heads"][cond]["sets"]
        assert sorted(f"{b}.{h}" for b, h in sets["image_movers"]) == sorted(movers), "image_movers != common10"
    tab = collections.defaultdict(dict)
    for r in rows:
        tab[(r["cond"], r["arm"])][r["row_index"]] = r
    pair_name = {}
    for i, a in enumerate(movers):
        for b in movers[i + 1:]:
            pair_name[(a, b)] = pair_name[(b, a)] = f"install:pair:{a}+{b}"

    rng_master = SEED
    csv_heads, csv_inter = [], []
    for cond in CONDS:
        get = lambda arm: tab[(cond, arm)]  # noqa: E731
        elig = sorted(i for i, r in get("clean").items() if r["base_hit"]
                      and get("source_clean")[i]["src_hit"])
        res_c = {}
        for pop_name, idx in (("all", sorted(get("clean"))), ("eligible", elig)):
            n = len(idx)
            ld = lambda arm: np.array([get(arm)[i]["ld"] for i in idx])  # noqa: E731
            hit = lambda arm: np.array([float(get(arm)[i]["src_hit"]) for i in idx])  # noqa: E731
            c, s_, J = ld("clean"), ld("source_clean"), ld("install:image_movers")
            single = {h: ld(f"install:single:{h}") - c for h in movers}
            loo = {h: J - ld(f"install:loo:-{h}") for h in movers}
            inter = {}
            for i, a in enumerate(movers):
                for b in movers[i + 1:]:
                    inter[(a, b)] = ld(pair_name[(a, b)]) - ld(f"install:single:{a}") - ld(f"install:single:{b}") + c
            joint = J - c
            sum_single = sum(single.values())
            sum_loo = sum(loo.values())
            # column layout for one matrix product per bootstrap
            cols = ([joint, sum_single, sum_loo] + [single[h] for h in movers] + [loo[h] for h in movers]
                    + [inter[k] for k in sorted(inter)] + [np.ones(n)])
            Y = np.stack(cols, 1)
            point = Y.mean(0)
            draws = {}
            for k, mode in enumerate(("crossed", "base", "source")):
                rng = np.random.default_rng(rng_master + k)
                W = boot_weights([pmap[i]["base"] for i in idx], [pmap[i]["source"] for i in idx], mode, rng)
                S = W @ Y
                draws[mode] = S[:, :-1] / S[:, -1:]
            nh = len(movers)
            ratio_pt = point[0] / point[1]
            r = {"n_rows": n, "n_base_countries": len({pmap[i]["base"] for i in idx}),
                 "n_source_countries": len({pmap[i]["source"] for i in idx}),
                 "mean_ld": {"clean": float(c.mean()), "source_clean": float(s_.mean()), "all10": float(J.mean())},
                 "clean_to_source_gap": float((s_ - c).mean()),
                 "joint_gain": float(point[0]), "sum_single_gains": float(point[1]), "sum_loo_costs": float(point[2]),
                 "superadditivity_ratio": float(ratio_pt),
                 "superadditivity_ci95": {m: pct_ci(d[:, 0] / d[:, 1]) for m, d in draws.items()},
                 "sum_loo_over_joint": float(point[2] / point[0]),
                 "sum_loo_over_joint_ci95_crossed": pct_ci(draws["crossed"][:, 2] / draws["crossed"][:, 0]),
                 "transfer": {"clean": float(hit("clean").mean()), "source_clean": float(hit("source_clean").mean()),
                              "all10": float(hit("install:image_movers").mean()),
                              "random10": float(hit("install:random10").mean()),
                              "entity_patch": float(hit("entity_patch").mean())},
                 "heads": {}, "pairs": {}}
            for j, h in enumerate(movers):
                ds, dl = draws["crossed"][:, 3 + j], draws["crossed"][:, 3 + nh + j]
                r["heads"][h] = {"single_gain": float(point[3 + j]), "single_gain_ci95": pct_ci(ds),
                                 "loo_cost": float(point[3 + nh + j]), "loo_cost_ci95": pct_ci(dl),
                                 "single_transfer": float(hit(f"install:single:{h}").mean()),
                                 "loo_transfer": float(hit(f"install:loo:-{h}").mean())}
            for j, k in enumerate(sorted(inter)):
                d = draws["crossed"][:, 3 + 2 * nh + j]
                a, b = k
                r["pairs"][f"{a}+{b}"] = {"interaction": float(point[3 + 2 * nh + j]), "interaction_ci95": pct_ci(d),
                                          "pair_transfer": float(hit(pair_name[k]).mean())}
            iv = [p["interaction"] for p in r["pairs"].values()]
            r["pair_summary"] = {
                "n_pairs": len(iv), "n_nonnegative": int(sum(v >= 0 for v in iv)), "min": float(min(iv)),
                "max": float(max(iv)), "mean": float(np.mean(iv)),
                "n_ci_excludes_zero_positive": int(sum(p["interaction_ci95"][0] > 0 for p in r["pairs"].values())),
                "n_ci_excludes_zero_negative": int(sum(p["interaction_ci95"][1] < 0 for p in r["pairs"].values())),
                "top3_by_transfer": sorted(r["pairs"], key=lambda k: -r["pairs"][k]["pair_transfer"])[:3],
                "top3_by_interaction": sorted(r["pairs"], key=lambda k: -r["pairs"][k]["interaction"])[:3]}
            r["max_single_transfer"] = max(v["single_transfer"] for v in r["heads"].values())
            # per-row: all10 hits that survive every LOO
            hit10 = hit("install:image_movers").astype(bool)
            loo_hits = np.stack([hit(f"install:loo:-{h}") for h in movers], 1).astype(bool)
            r["rows_all10_hit"] = int(hit10.sum())
            r["rows_all10_hit_survive_every_loo"] = int((hit10 & loo_hits.all(1)).sum())
            r["rows_all10_hit_fail_every_loo"] = int((hit10 & ~loo_hits.any(1)).sum())
            res_c[pop_name] = r
            if pop_name == "all":
                for h in movers:
                    v = r["heads"][h]
                    csv_heads.append([cond, h, f"{v['single_gain']:.4f}", f"{v['loo_cost']:.4f}",
                                      f"{100 * v['single_transfer']:.2f}", f"{100 * v['loo_transfer']:.2f}"])
                for k, v in r["pairs"].items():
                    csv_inter.append([cond, *k.split("+"), f"{v['interaction']:.4f}", f"{100 * v['pair_transfer']:.2f}"])
        # cross-check against summary.json's eligible-row aggregates (the log table)
        arms = summary["heads"][cond]["arms"]
        e = res_c["eligible"]
        res_c["summary_check"] = {
            "n_eligible_summary": summary["heads"][cond]["n_eligible"], "n_eligible_rows": e["n_rows"],
            "all10_transfer_summary": arms["install:image_movers"]["transfer"],
            "all10_transfer_rows": e["transfer"]["all10"],
            "all10_mean_ld_summary": arms["install:image_movers"]["mean_ld"], "all10_mean_ld_rows": e["mean_ld"]["all10"],
            "matches": (summary["heads"][cond]["n_eligible"] == e["n_rows"]
                        and abs(arms["install:image_movers"]["transfer"] - e["transfer"]["all10"]) < 1e-9
                        and abs(arms["install:image_movers"]["mean_ld"] - e["mean_ld"]["all10"]) < 1e-6)}
        out["by_cond"][cond] = res_c

    # image vs text head ordering, and the name projection
    hvp_sum = json.loads((ROOT / "results/head_vocab_projection/flags/summary.json").read_text())
    col = set(hvp_sum["collisions"]["entity"])
    hvp = [r for r in read_jsonl(ROOT / "results/head_vocab_projection/flags/rows.jsonl") if r["head_set"] == "common10"]
    name_rank, top1, n_items = {}, {}, {}
    for h in movers:
        rr = [r["rec"]["entity"]["rank"] for r in hvp if r["head"] == h and r["item"] not in col]
        name_rank[h], top1[h], n_items[h] = float(np.mean(rr)), float(np.mean([x == 1 for x in rr])), len(rr)
    out["name_projection"] = {"source": "results/head_vocab_projection/flags/rows.jsonl (head_set=common10, "
                              "entity-collision items excluded)", "n_collision_items": len(col),
                              "mean_entity_rank": name_rank, "top1_rate": top1, "n_rows_per_head": n_items,
                              "n_candidates": hvp[0]["rec"]["entity"]["n"]}
    corr = {}
    for pop in ("all", "eligible"):
        I, T = out["by_cond"]["image"][pop]["heads"], out["by_cond"]["text"][pop]["heads"]
        for metric in ("single_gain", "loo_cost"):
            a, b = [I[h][metric] for h in movers], [T[h][metric] for h in movers]
            rho, p = spearman_perm(a, b)
            corr[f"{pop}:image_vs_text:{metric}"] = {"rho": rho, "perm_p": p, "n_heads": len(movers),
                                                     "image_order": sorted(movers, key=lambda h: -I[h][metric]),
                                                     "text_order": sorted(movers, key=lambda h: -T[h][metric])}
            for cond, D in (("image", I), ("text", T)):
                rho, p = spearman_perm([-name_rank[h] for h in movers], [D[h][metric] for h in movers])
                corr[f"{pop}:{cond}:{metric}_vs_name_rank(-)"] = {"rho": rho, "perm_p": p, "n_heads": len(movers)}
    out["rank_correlations"] = corr
    update_results("R3", out)

    with open(HERE / "r3_heads.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "head", "single_gain_ld", "loo_cost_ld", "single_transfer_pct", "loo_transfer_pct"])
        w.writerows(csv_heads)
    with open(HERE / "r3_pair_interactions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "head_a", "head_b", "interaction_ld", "pair_transfer_pct"])
        w.writerows(csv_inter)
    if have_mpl():
        plot(out, movers)
    print(json.dumps({c: {p: {k: out["by_cond"][c][p][k] for k in ("n_rows", "superadditivity_ratio",
                                                                      "superadditivity_ci95", "sum_loo_over_joint",
                                                                      "max_single_transfer", "pair_summary")}
                          for p in ("all", "eligible")} for c in CONDS}, indent=1))
    print(json.dumps(corr, indent=1))
    print(json.dumps(out["name_projection"]["mean_entity_rank"], indent=1))


def plot(out, movers):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    x = np.arange(len(movers))
    for k, (cond, col) in enumerate((("image", "#2a6fbb"), ("text", "#d9822b"))):
        H = out["by_cond"][cond]["all"]["heads"]
        ax[0].bar(x + (k - 0.5) * 0.2 - 0.2, [H[h]["single_gain"] for h in movers], 0.2, color=col, alpha=0.45,
                  label=f"{cond}: single gain")
        ax[0].bar(x + (k - 0.5) * 0.2 + 0.2, [H[h]["loo_cost"] for h in movers], 0.2, color=col,
                  label=f"{cond}: LOO cost")
    ax[0].set_xticks(x, movers, rotation=45)
    ax[0].set_ylabel("Δ logit diff (source − base)")
    ax[0].set_title("Per-head single gain vs leave-one-out cost (252 rows)")
    ax[0].legend(fontsize=7)
    for k, cond in enumerate(("image", "text")):
        P = out["by_cond"][cond]["all"]["pairs"]
        M = np.full((len(movers), len(movers)), np.nan)
        for i, a in enumerate(movers):
            for j, b in enumerate(movers):
                key = f"{a}+{b}" if f"{a}+{b}" in P else f"{b}+{a}"
                if i != j:
                    M[i, j] = P[key]["interaction"]
        im = ax[1 + k].imshow(M, cmap="Blues", vmin=0, vmax=np.nanmax(M))
        ax[1 + k].set_xticks(x, movers, rotation=90, fontsize=7)
        ax[1 + k].set_yticks(x, movers, fontsize=7)
        ax[1 + k].set_title(f"{cond}: pair interaction (ld)")
        fig.colorbar(im, ax=ax[1 + k], fraction=0.046)
    I, T = out["by_cond"]["image"]["all"]["heads"], out["by_cond"]["text"]["all"]["heads"]
    ax[3].scatter([I[h]["loo_cost"] for h in movers], [T[h]["loo_cost"] for h in movers], color="#444")
    for h in movers:
        ax[3].annotate(h, (I[h]["loo_cost"], T[h]["loo_cost"]), fontsize=7)
    c = out["rank_correlations"]["all:image_vs_text:loo_cost"]
    ax[3].set_xlabel("image LOO cost")
    ax[3].set_ylabel("text LOO cost")
    ax[3].set_title(f"Spearman ρ={c['rho']:.2f}, perm p={c['perm_p']:.4f}")
    fig.tight_layout()
    fig.savefig(HERE / "figures/r3_mover_subsets_panel.png", dpi=150)


if __name__ == "__main__":
    main()
