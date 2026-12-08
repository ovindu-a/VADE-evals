"""R5: does the depth at which the full-image residual swap collapses predict common10 transfer?

CPU only. Run from the repo root:
    /usr/local/bin/python3 analysis/cpu_followups_2026_12/R3_R5_movers/r5_collapse_depth.py

Curves (Qwen2.5-VL-7B, full_image positions, site residual, cause_ceiling per layer L = hidden_states[L],
n=32 cause rows per layer, so one row = 3.1 pp):
  flags (token scoring):  logs/Qwen2.5-VL-7B-Instruct/flags/ndm/<attr>/*full_image_mlp_hidden_pruned/ceiling_sweep_layers0-..-28.json
  others (text scoring):  results/image_head_pipeline/<entity>/<attr>/ceiling_full_image_text.json
Collapse block (a block L maps residual L -> L+1; "collapse at block L" = swapping residual L still works,
swapping residual L+1 is too late):
  half    : first layer L* with cause < 0.5 * plateau (plateau = median of layers 0-5); block = L* - 1
  maxdrop : argmax_L cause[L] - cause[L+1] (earliest on ties); block = L
Outcome: common10 install cause (VADE score.py cause_accuracy, test split):
  flags   results/tier3/head_swap_vade_heldout/scores/heads_heldout (heldout_consensus == common10)
  brands  results/paper/x2_swap_brands/scores/heads_common10
  celebs  results/paper/x2_swap_celebrities_b/scores/heads_common10
  animals results/tier3/head_swap_animals/scores/heads_common10
"""
import csv
import glob
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
from common import HERE, ROOT, SEED, have_mpl, spearman, spearman_perm, update_results  # noqa: E402

ENTS = {"flags": ["capital", "currency", "language", "calling_code"],
        "brands": ["hq_country", "industry", "founded_year"],
        "celebrities": ["nationality", "native_language", "occupation", "birth_year"],
        "animals": ["native_continent", "primary_habitat", "body_covering", "taxonomic_class", "reproduction"]}
SCORE_DIRS = {"flags": ("results/tier3/head_swap_vade_heldout/scores", "heads_heldout", None),
              "brands": ("results/paper/x2_swap_brands/scores", "heads_common10", "results/paper/x2_swap_brands/scores"),
              "celebrities": ("results/paper/x2_swap_celebrities_b/scores", "heads_common10",
                              "results/paper/x2_swap_celebrities_a/scores"),
              "animals": ("results/tier3/head_swap_animals/scores", "heads_common10",
                          "results/tier3/head_swap_animals/scores")}
N_BOOT = 2000


def curve_path(ent, attr):
    if ent == "flags":
        g = glob.glob(str(ROOT / f"logs/Qwen2.5-VL-7B-Instruct/flags/ndm/{attr}/*full_image_mlp_hidden_pruned/"
                               "ceiling_sweep_layers0-1-2-3-4-5-6-7-8-9-10-11-12-13-14-15-16-17-18-19-20-21-22-"
                               "23-24-25-26-27-28.json"))
        assert len(g) == 1, g
        return g[0]
    return str(ROOT / f"results/image_head_pipeline/{ent}/{attr}/ceiling_full_image_text.json")


def load_curve(path):
    d = json.load(open(path))
    assert d.get("positions") == "full_image", d.get("positions")
    b = d["by_site_layer"]
    L = sorted(v["layer"] for v in b.values() if v["site"] == "residual")
    c = np.array([b[f"residual/{l}"]["cause_ceiling"] for l in L])
    n = [b[f"residual/{l}"].get("n_cause") for l in L]
    assert L == list(range(len(L)))
    return c, n


def collapse_half(c, frac=0.5):
    plateau = float(np.median(c[:6]))
    below = np.where(c < frac * plateau)[0]
    return int(below[0] - 1) if len(below) else None


def collapse_maxdrop(c):
    d = c[:-1] - c[1:]
    return int(np.argmax(d)), [int(i) for i in np.where(np.isclose(d, d.max()))[0]]


def cause(base, arm, attr):
    if base is None:
        return None
    f = ROOT / base / arm / attr / f"{arm}_summary.json"
    d = json.load(open(f))
    o = d["by_target_attribute"][attr]
    n = [q["n"] for q in o["by_queried"] if q["is_cause"]][0]
    return o["overall"]["cause_accuracy"], n


def threshold_eval(x, moves):
    """Rule 'moves iff x >= T' for every T in the observed range; -> best accuracy and the T achieving it."""
    best = (-1, None)
    res = {}
    for T in range(int(min(x)), int(max(x)) + 2):
        acc = float(np.mean((x >= T) == moves))
        res[str(T)] = acc
        if acc > best[0]:
            best = (acc, T)
    return best, res


def max_acc_perm(x, moves, n_perm=20000, seed=SEED, strata=None):
    rng = np.random.default_rng(seed)
    obs = threshold_eval(x, moves)[0][0]
    cnt = 0
    for _ in range(n_perm):
        if strata is None:
            m = rng.permutation(moves)
        else:
            m = moves.copy()
            for s in np.unique(strata):
                i = np.where(strata == s)[0]
                m[i] = moves[rng.permutation(i)]
        cnt += threshold_eval(x, m)[0][0] >= obs - 1e-12
    return obs, (cnt + 1) / (n_perm + 1)


def main():
    pts = []
    for ent, attrs in ENTS.items():
        sdir, arm, fdir = SCORE_DIRS[ent]
        for a in attrs:
            p = curve_path(ent, a)
            c, n = load_curve(p)
            md, ties = collapse_maxdrop(c)
            c10, nc = cause(sdir, arm, a)
            fi = cause(fdir, "full_image", a)
            cl = cause(fdir, "clean", a)
            pts.append({"entity": ent, "attribute": a, "curve": str(p).replace(str(ROOT) + "/", ""),
                        "scoring": "token" if ent == "flags" else "text", "n_cause_per_layer": sorted(set(n)),
                        "cause_curve_pct": [round(100 * v, 1) for v in c],
                        "plateau_pct": round(100 * float(np.median(c[:6])), 1),
                        "collapse_half": collapse_half(c), "collapse_maxdrop": md, "maxdrop_ties": ties,
                        "collapse_30": collapse_half(c, 0.3), "collapse_70": collapse_half(c, 0.7),
                        "maxdrop_size_pct": round(100 * float((c[:-1] - c[1:]).max()), 1),
                        "common10_cause": c10, "n_cause_rows": nc,
                        "full_image_arm_cause": fi[0] if fi else None, "clean_cause": cl[0] if cl else None,
                        "common10_over_full_image": round(c10 / fi[0], 3) if fi and fi[0] else None})
    x_h = np.array([p["collapse_half"] for p in pts], float)
    x_m = np.array([p["collapse_maxdrop"] for p in pts], float)
    y = np.array([p["common10_cause"] for p in pts], float)
    ents = np.array([p["entity"] for p in pts])
    out = {"n_points": len(pts), "n_entities": len(ENTS), "points": pts}
    out["agreement"] = {"exact": int(np.sum(x_h == x_m)), "within_1": int(np.sum(np.abs(x_h - x_m) <= 1)),
                        "spearman_half_vs_maxdrop": spearman(x_h, x_m)}
    stats = {}
    for name, x in (("half", x_h), ("maxdrop", x_m)):
        rho, p = spearman_perm(x, y)
        rho_s, p_s = spearman_perm(x, y, strata=ents)
        nf = ents != "flags"
        rho_nf, p_nf = spearman_perm(x[nf], y[nf])
        s = {"spearman": rho, "perm_p": p, "within_entity_perm_p": p_s,
             "spearman_without_flags": rho_nf, "perm_p_without_flags": p_nf, "n_without_flags": int(nf.sum())}
        for cut in (50.0, 30.0):
            moves = y >= cut
            (acc, T), table = threshold_eval(x, moves)
            obs, pp = max_acc_perm(x, moves)
            obs_s, pp_s = max_acc_perm(x, moves, strata=ents)
            pre = float(np.mean((x >= 21) == moves))    # pre-specified: still at the image at the first mover block
            s[f"moves_ge_{int(cut)}"] = {"n_moves": int(moves.sum()), "best_T": T, "best_acc": acc,
                                         "best_acc_perm_p": pp, "best_acc_within_entity_perm_p": pp_s,
                                         "prespecified_T21_acc": pre,
                                         "prespecified_T21_errors": [f"{q['entity']}/{q['attribute']}" for q, xi, mi
                                                                     in zip(pts, x, moves) if (xi >= 21) != mi],
                                         "acc_by_T": table}
        # parametric bootstrap of curve noise: each layer ~ Binomial(n, p)/n independently (ignores the fact that
        # the same 32 rows are reused across layers, so it overstates layer-to-layer jitter)
        rng = np.random.default_rng(SEED)
        rhos, accs = [], []
        for _ in range(N_BOOT):
            xs = []
            for q in pts:
                n = q["n_cause_per_layer"][0]
                c = rng.binomial(n, np.array(q["cause_curve_pct"]) / 100) / n
                xs.append(collapse_half(c) if name == "half" else collapse_maxdrop(c)[0])
            xs = np.array([v if v is not None else -1 for v in xs], float)
            rhos.append(spearman(xs, y))
            accs.append(float(np.mean((xs >= 21) == (y >= 50))))
        s["curve_noise_bootstrap"] = {"spearman_ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))],
                                      "T21_acc_ge50_ci95": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]}
        stats[name] = s
    out["stats"] = stats
    update_results("R5", out)
    with open(HERE / "r5_collapse_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        cols = ["entity", "attribute", "scoring", "plateau_pct", "collapse_half", "collapse_maxdrop", "maxdrop_ties",
                "collapse_30", "collapse_70", "common10_cause", "n_cause_rows", "full_image_arm_cause", "clean_cause",
                "common10_over_full_image"]
        w.writerow(cols)
        for q in pts:
            w.writerow([q[k] if k != "maxdrop_ties" else " ".join(map(str, q[k])) for k in cols])
    with open(HERE / "r5_curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["entity", "attribute"] + [f"L{i}" for i in range(29)])
        for q in pts:
            w.writerow([q["entity"], q["attribute"]] + q["cause_curve_pct"])
    if have_mpl():
        plot(pts, stats)
    for q in pts:
        print(f"{q['entity']:12s} {q['attribute']:17s} half={q['collapse_half']} maxdrop={q['collapse_maxdrop']} "
              f"ties={q['maxdrop_ties']} 30={q['collapse_30']} 70={q['collapse_70']} plateau={q['plateau_pct']} "
              f"c10={q['common10_cause']} fi={q['full_image_arm_cause']} clean={q['clean_cause']}")
    print(json.dumps(out["agreement"]))
    print(json.dumps({k: {kk: (vv if not isinstance(vv, dict) else {a: b for a, b in vv.items() if a != "acc_by_T"})
                          for kk, vv in v.items()} for k, v in stats.items()}, indent=1))


def plot(pts, stats):
    import matplotlib.pyplot as plt
    col = {"flags": "#2a6fbb", "brands": "#d9822b", "celebrities": "#3a9a5b", "animals": "#9b4dca"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for k, name in enumerate(("collapse_half", "collapse_maxdrop")):
        jit = {}
        for q in pts:
            key = (q[name], round(q["common10_cause"]))
            jit[key] = jit.get(key, -1) + 1
            ax[k].scatter(q[name] + 0.12 * jit[key], q["common10_cause"], color=col[q["entity"]], s=40,
                          label=q["entity"])
            ax[k].annotate(q["attribute"], (q[name], q["common10_cause"]), fontsize=6, xytext=(3, 2),
                           textcoords="offset points")
        h, l = ax[k].get_legend_handles_labels()
        u = dict(zip(l, h))
        ax[k].legend(u.values(), u.keys(), fontsize=7, loc="upper left")
        s = stats["half" if k == 0 else "maxdrop"]
        ax[k].axvline(20.5, ls="--", color="grey", lw=0.8)
        ax[k].set_xlabel(f"collapse block ({'first <50% of plateau, minus 1' if k == 0 else 'largest single-layer drop'})")
        ax[k].set_ylabel("common10 install cause (%)")
        ax[k].set_title(f"ρ={s['spearman']:.2f} (perm p={s['perm_p']:.4f}; within-entity p={s['within_entity_perm_p']:.3f})",
                        fontsize=9)
    for q in pts:
        ax[2].plot(range(29), q["cause_curve_pct"], color=col[q["entity"]], alpha=0.7, lw=1)
    ax[2].set_xlabel("residual layer L patched (full_image)")
    ax[2].set_ylabel("full-swap cause ceiling (%) n=32")
    ax[2].set_title("stage-1 image curves")
    fig.tight_layout()
    fig.savefig(HERE / "figures/r5_collapse_vs_common10.png", dpi=150)


if __name__ == "__main__":
    main()
