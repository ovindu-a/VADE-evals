"""Recover (base, source) for every row of the five crossmodal runs (CPU only, numpy only).

crossmodal_rows.jsonl stores row_index / attribute / cond / arm / src_hit / base_hit / ld, but no
item names. Entity-clustered statistics need the names, so they are reconstructed here.

flags (results/text_entity_contrast/flags_crossmodal): stored-label golds, so the row list is a
    pure function of the ground truth: circuit_common.sample_pairs(seed=0, n=64) + pair_rows.
    Reused by import from results/paper_stats/compute_stats.py (crossmodal_pairs), which asserts
    the reconstructed attribute sequence equals the file's.

brands / celebrities (x2b_crossmodal_*, x13_crossmodal_*): own-answer golds. own_pair_rows keeps,
    in pair-major order over sample_pairs(seed=0, n=128) x attributes, the rows that survive
    no_label / same_label (ground truth only), model_wrong (the IMAGE run's own answer must contain
    both labels), no_divergence, and modality_mismatch (text and image answers must agree up to and
    including the divergence token). The model's answers are not in the run directory, so:
      1. IMAGE answers come from results/x11_hold_checks/full/raw/x12_<entity>/rows.jsonl (arm
         'clean'): methods/attn_cutoff.py's clean generation under the SAME controlled prompt
         ('default' style, same image, greedy), batch 48. `correct` there is the same
         contains_label matcher own_rows uses. Divergence positions are recomputed by tokenizing
         those answers with the cached Qwen2.5-VL tokenizer.json (tokenizers library).
      2. A run's image answers can differ from x12's for a few items (bf16 batch composition).
         The run's own summary.json gives its model_wrong count; the smallest set of
         (item, attribute) correctness flips that reproduces that count AND admits a consistent
         alignment (step 3) is searched (k = 0, then 1). The flip set found is reported.
      3. Text answers are unknown, so modality_mismatch is modelled as: each (item, attribute) has
         an unknown text/image agreement length L, and a row with divergence index d is kept iff
         L_base > d and L_source > d (an exact restatement of modality_agree). The kept rows'
         attribute sequence (row_index order) must embed into the survivors in order. A DFS with
         an exact bitset feasibility check finds an assignment; every row is then re-solved with its
         found candidate forbidden, so a row is reported "unique" only when no other consistent
         candidate exists.
      4. x2b_crossmodal_brands (batch 64, earlier pod) needs 6 fewer model_wrong rows than x12 gives
         and no k<=2 flip set reproduces it, so it is anchored instead on x13_crossmodal_brands
         (same pairs, same prompts): every row has a 4-vector of clean / source_clean logit
         differences (image and text recipients) that depends only on the row's prompts and
         tokens, so it matches the same row in the other run up to bf16 batch noise. A monotone
         alignment (DP) pairs the two runs' rows on that vector (max-abs distance < 0.5, same
         attribute); anchors with exactly one candidate under 0.5 are fixed and every other row is
         solved and uniqueness-checked under step 3's model with all candidates (n from x12).
      5. Independent check: within each run, rows sharing (base, attribute, divergence tokens)
         must share their clean-arm ld (same prompt, same two token ids), and rows sharing
         (source, attribute, tokens) their source_clean ld. Reported as the fraction of such
         duplicate groups whose ld spread is < 0.5. x2b celebrities is additionally checked
         against x13 celebrities by the step-4 vector.

Usage (from the repo root):  /usr/local/bin/python3 analysis/cpu_followups_2026_12/R2_R4_crossmodal/reconstruct_rows.py
Writes row_maps.json next to this file. Deterministic (no randomness).
"""
import collections
import glob
import json
import os
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VADE = Path(os.environ.get("VADE_ROOT", ROOT.parent / "VADE"))
sys.path.insert(0, str(ROOT))
sys.setrecursionlimit(100000)

import numpy as np  # noqa: E402

from methods.attribute_switch_sweep import load_entity_items  # noqa: E402  (no torch)
from methods.common.text_match import contains_label, normalize  # noqa: E402

RUNS = {
    "flags_crossmodal": ("flags", "results/text_entity_contrast/flags_crossmodal"),
    "x2b_brands": ("brands", "results/paper/x2b_crossmodal_brands"),
    "x2b_celebrities": ("celebrities", "results/paper/x2b_crossmodal_celebrities"),
    "x13_brands": ("brands", "results/x11_hold_checks/full/raw/x13_crossmodal_brands"),
    "x13_celebrities": ("celebrities", "results/x11_hold_checks/full/raw/x13_crossmodal_celebrities"),
}
LD_KEYS = [("image", "clean"), ("text", "clean"), ("image", "source_clean"), ("text", "source_clean")]
ANCHOR_TOL = 0.5


def read(p):
    return [json.loads(s) for s in Path(p).read_text().split("\n") if s.strip()]


def tokenizer():
    from tokenizers import Tokenizer
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    hits = sorted(glob.glob(str(hub / "models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/tokenizer.json")))
    assert hits, "Qwen2.5-VL-7B-Instruct tokenizer.json not in the HF cache"
    return Tokenizer.from_file(hits[0])


TOK = None


def enc(text):
    global TOK
    TOK = TOK or tokenizer()
    return TOK.encode(text, add_special_tokens=False).ids


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


# ------------------------------------------------------------------------------------------
# threshold-model alignment solver
# ------------------------------------------------------------------------------------------
class Budget(Exception):
    pass


def solve(S, K, forbid=None, budget=500000):
    """S: survivors [(base, source, attr, need)] in candidate order, `need` = divergence index + 1.
    K: attribute of every kept row, in row_index order. A candidate is kept iff both items' agreement
    lengths are >= need. Returns a tuple (survivor index per kept row) or None."""
    n, m = len(S), len(K)
    forbid = forbid or {}
    amask = collections.defaultdict(int)
    for j, a in enumerate(K):
        amask[a] |= 1 << j
    lo = collections.defaultdict(int)          # lower bound on each (item, attr) agreement length
    clauses = collections.defaultdict(list)    # (item, attr) -> dropped survivor indices touching it
    keys = [((b, a), (s, a)) for b, s, a, _ in S]
    nodes, out = [0], []

    def feasible(i, j):                        # can K[j:] still embed into S[i:]? (exact, bitset DP)
        f = 1 << m
        for t in range(n - 1, i - 1, -1):
            kb, ks = keys[t]
            need = S[t][3]
            g = 0 if (lo[kb] >= need and lo[ks] >= need) else f      # forced keep cannot be skipped
            g |= (f >> 1) & amask[S[t][2]] & ~forbid.get(t, 0)
            f = g
            if f == 0:
                return False
        return (f >> j) & 1 == 1

    def raise_lo(k, v, changed):
        if lo[k] >= v:
            return True
        changed.append((k, lo[k]))
        lo[k] = v
        for t in clauses[k]:
            kb, ks = keys[t]
            if lo[kb] >= S[t][3] and lo[ks] >= S[t][3]:
                return False                   # a dropped row would now have to be kept
        return True

    def rec(i, j, choice):
        nodes[0] += 1
        if nodes[0] > budget:
            raise Budget()
        if out:
            return
        if i == n:
            if j == m:
                out.append(tuple(choice))
            return
        if not feasible(i, j):
            return
        kb, ks = keys[i]
        a, need = S[i][2], S[i][3]
        if j < m and K[j] == a and not (forbid.get(i, 0) >> j) & 1:
            changed = []
            if raise_lo(kb, need, changed) and raise_lo(ks, need, changed):
                choice.append(i)
                rec(i + 1, j + 1, choice)
                choice.pop()
            for k, v in reversed(changed):
                lo[k] = v
        if not (lo[kb] >= need and lo[ks] >= need):
            clauses[kb].append(i)
            clauses[ks].append(i)
            rec(i + 1, j, choice)
            clauses[kb].pop()
            clauses[ks].pop()

    rec(0, 0, [])
    return (out[0] if out else None), nodes[0]


def row_options(S, K, sol, rows, base_forbid=None, budget=500000):
    """For each kept row j in `rows`: every survivor index it can map to in SOME consistent solution."""
    opts = {}
    for j in rows:
        o = {sol[j]}
        fb = dict(base_forbid or {})
        while True:
            for i in o:
                fb[i] = fb.get(i, 0) | (1 << j)
            s, _ = solve(S, K, forbid=fb, budget=budget)
            if s is None:
                break
            o.add(s[j])
        opts[j] = sorted(o)
    return opts


# ------------------------------------------------------------------------------------------
# inputs
# ------------------------------------------------------------------------------------------
def sample_pairs(items, n_pairs, seed=0):
    names = sorted(items)                    # == circuit_common.sample_pairs
    pairs = [(a, b) for a in names for b in names if a != b]
    random.Random(seed).shuffle(pairs)
    return pairs[:n_pairs]


def image_answers(entity):
    rows = read(ROOT / f"results/x11_hold_checks/full/raw/x12_{entity}/rows.jsonl")
    return {(r["item"], r["attribute"]): r["generated"] for r in rows if r["arm"] == "clean"}


def run_inputs(name):
    entity, rel = RUNS[name]
    path = ROOT / rel
    summ = json.loads((path / "summary.json").read_text())
    recs = read(path / "crossmodal_rows.jsonl")
    att = {r["row_index"]: r["attribute"] for r in recs}
    K = [att[i] for i in range(len(att))]
    assert sorted(att) == list(range(len(att)))
    return entity, path, summ, recs, K


def candidates(items, pairs, attrs):
    C = []
    for b, s in pairs:
        for a in attrs:
            if a not in items[b] or a not in items[s]:
                continue
            if normalize(str(items[b][a])) == normalize(str(items[s][a])):
                continue
            C.append((b, s, a))
    return C


def survivors(items, C, ans, flips):
    """-> (survivors with need, model_wrong count, no_divergence count)."""
    S, mw, nd = [], 0, 0
    for b, s, a in C:
        ok = []
        for k in (b, s):
            c = contains_label(ans[(k, a)], str(items[k][a]))
            ok.append(c ^ ((k, a) in flips))
        if not all(ok):
            mw += 1
            continue
        toks = [enc(" " + str(items[k][a]).title()) if (k, a) in flips else enc(ans[(k, a)]) for k in (b, s)]
        d = first_diff(*toks)
        if d is None:
            nd += 1
            continue
        S.append((b, s, a, d + 1))
    return S, mw, nd


def all_need(C, ans):
    out = []
    for b, s, a in C:
        d = first_diff(enc(ans[(b, a)]), enc(ans[(s, a)]))
        out.append((b, s, a, 1 if d is None else d + 1))
    return out


def ld_vectors(recs):
    d = collections.defaultdict(dict)
    for r in recs:
        if r["arm"] in ("clean", "source_clean"):
            d[r["row_index"]][(r["cond"], r["arm"])] = r["ld"]
    return {i: np.array([v[k] for k in LD_KEYS]) for i, v in d.items()}


# ------------------------------------------------------------------------------------------
# per-run reconstruction
# ------------------------------------------------------------------------------------------
def reconstruct_flags():
    import importlib.util
    spec = importlib.util.spec_from_file_location("compute_stats", ROOT / "results/paper_stats/compute_stats.py")
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    entity, path, summ, recs, K = run_inputs("flags_crossmodal")
    pmap, dropped, ok = cs.crossmodal_pairs(recs)
    assert ok
    return {"rows": {j: [pmap[j]["base"], pmap[j]["source"], pmap[j]["attribute"]] for j in range(len(K))},
            "method": "compute_stats.crossmodal_pairs (sample_pairs seed 0, n 64 + pair_rows); attribute "
                      "sequence asserted equal", "n_rows": len(K), "n_unique": len(K), "dropped_equal_label": dropped}


def reconstruct_own(name, max_flips=1):
    entity, path, summ, recs, K = run_inputs(name)
    attrs = summ["config"]["attributes"]
    _, items, _ = load_entity_items(VADE, entity)
    pairs = sample_pairs(items, summ["config"]["n_pairs"], summ["config"]["seed"])
    ans = image_answers(entity)
    C = candidates(items, pairs, attrs)
    target = summ["rows_dropped"]
    keys = sorted({(x, a) for b, s, a in C for x in (b, s)})
    found = []
    for k in range(max_flips + 1):
        combos = [()] if k == 0 else [(x,) for x in keys]
        for combo in combos:
            S, mw, nd = survivors(items, C, ans, set(combo))
            if mw != target["model_wrong"] or nd != target["no_divergence"] \
                    or len(S) != len(K) + target["modality_mismatch"]:
                continue
            try:
                sol, _ = solve(S, K, budget=20000)
            except Budget:
                continue
            if sol is not None:
                found.append((combo, S, sol))
        if found:
            break
    if len(found) != 1:
        return {"error": f"{len(found)} minimal flip sets admit an alignment", "n_rows": len(K)}
    combo, S, sol = found[0]
    opts = row_options(S, K, sol, range(len(K)))
    rows = {j: list(S[sol[j]][:3]) for j in range(len(K))}
    amb = {j: [list(S[i][:3]) for i in o] for j, o in opts.items() if len(o) > 1}
    return {"rows": rows, "n_rows": len(K), "n_unique": len(K) - len(amb), "ambiguous": amb,
            "method": "x12 image answers + minimal correctness flips + threshold-model alignment",
            "flips_vs_x12": [list(x) for x in combo],
            "x12_model_wrong_without_flips": survivors(items, C, ans, set())[1],
            "run_rows_dropped": target}


def anchored(name, ref_name, ref_rows):
    """Step 4: align `name` to an already reconstructed run `ref_name` on the clean/source_clean ld vector."""
    entity, path, summ, recs, K = run_inputs(name)
    _, _, _, ref_recs, KR = run_inputs(ref_name)
    f, fr = ld_vectors(recs), ld_vectors(ref_recs)
    J, I = sorted(f), sorted(fr)
    dist = {(j, i): float(np.abs(f[j] - fr[i]).max()) for j in J for i in I if K[j] == KR[i]}
    # monotone alignment maximising sum(1 - dist) over pairs with dist < tol
    nJ, nI = len(J), len(I)
    Dp = np.zeros((nJ + 1, nI + 1))
    back = {}
    for a in range(1, nJ + 1):
        for b in range(1, nI + 1):
            best, arg = (Dp[a - 1, b], "up") if Dp[a - 1, b] >= Dp[a, b - 1] else (Dp[a, b - 1], "left")
            dd = dist.get((J[a - 1], I[b - 1]))
            if dd is not None and dd < ANCHOR_TOL and Dp[a - 1, b - 1] + 1 - dd > best:
                best, arg = Dp[a - 1, b - 1] + 1 - dd, "diag"
            Dp[a, b] = best
            back[(a, b)] = arg
    a, b, M = nJ, nI, {}
    while a > 0 and b > 0:
        t = back[(a, b)]
        if t == "diag":
            M[J[a - 1]] = I[b - 1]
            a, b = a - 1, b - 1
        elif t == "up":
            a -= 1
        else:
            b -= 1
    n_close = {j: sum(1 for i in I if dist.get((j, i), 9) < ANCHOR_TOL) for j in J}
    firm = {j: i for j, i in M.items() if n_close[j] == 1}
    attrs = summ["config"]["attributes"]
    _, items, _ = load_entity_items(VADE, entity)
    pairs = sample_pairs(items, summ["config"]["n_pairs"], summ["config"]["seed"])
    S = all_need(candidates(items, pairs, attrs), image_answers(entity))
    pos = {tuple(x[:3]): t for t, x in enumerate(S)}
    forbid = {}
    for j, i in firm.items():
        t = pos[tuple(ref_rows[i])]
        for u in range(len(S)):
            if u != t:
                forbid[u] = forbid.get(u, 0) | (1 << j)
    sol, _ = solve(S, K, forbid=forbid)
    assert sol is not None, "anchored alignment infeasible"
    free = [j for j in range(len(K)) if j not in firm]
    opts = row_options(S, K, sol, free, base_forbid=forbid)
    rows = {j: list(S[sol[j]][:3]) for j in range(len(K))}
    agree_dp = sum(rows[j] == list(ref_rows[i]) for j, i in M.items())
    amb = {j: [list(S[i][:3]) for i in o] for j, o in opts.items() if len(o) > 1}
    return {"rows": rows, "n_rows": len(K), "n_unique": len(K) - len(amb), "ambiguous": amb,
            "method": f"anchored on {ref_name} by clean/source_clean ld vectors (tol {ANCHOR_TOL}) + "
                      "threshold-model alignment over all candidates (n from x12 answers)",
            "n_dp_matches": len(M), "n_firm_anchors": len(firm), "n_solved_free": len(free),
            "dp_matches_agreeing_with_final": agree_dp, "run_rows_dropped": summ["rows_dropped"]}


def cross_check(name, rows, ref_name, ref_rows):
    """Do rows reconstructed as the same (base, source, attr) in two runs carry the same ld vector?"""
    _, _, _, recs, _ = run_inputs(name)
    _, _, _, ref_recs, _ = run_inputs(ref_name)
    f, fr = ld_vectors(recs), ld_vectors(ref_recs)
    inv = {tuple(v): int(k) for k, v in ref_rows.items()}
    d = [float(np.abs(f[int(j)] - fr[inv[tuple(v)]]).max()) for j, v in rows.items() if tuple(v) in inv]
    return {"shared_rows": len(d), "max_abs_ld_diff_quantiles_50_90_99_100": np.quantile(d, [.5, .9, .99, 1]).tolist(),
            "frac_below_tol": float(np.mean(np.array(d) < ANCHOR_TOL))}


def duplicate_check(name, rows):
    """Rows with the same base item, attribute and divergence tokens must share the clean-arm ld (per
    recipient), and rows with the same source item, attribute and tokens the source_clean ld."""
    entity, _, _, recs, _ = run_inputs(name)
    if entity == "flags":
        return None
    ans = image_answers(entity)
    toks = {}
    for j, (b, s, a) in rows.items():
        tb, ts = enc(ans[(b, a)]), enc(ans[(s, a)])
        d = first_diff(tb, ts)
        toks[int(j)] = None if d is None else (tuple(tb[:d + 1]), tuple(ts[:d + 1]))
    ld = {(r["row_index"], r["cond"], r["arm"]): r["ld"] for r in recs}
    out = {}
    for arm, who in (("clean", 0), ("source_clean", 1)):
        groups = collections.defaultdict(list)
        for j, (b, s, a) in rows.items():
            if toks[int(j)] is not None:
                groups[((b, s)[who], a, toks[int(j)])].append(int(j))
        groups = [g for g in groups.values() if len(g) > 1]
        spreads = [max(ld[(j, c, arm)] for j in g) - min(ld[(j, c, arm)] for j in g)
                   for g in groups for c in ("image", "text")]
        out[arm] = {"n_groups": len(groups), "n_group_x_cond": len(spreads),
                    "frac_spread_below_0.5": float(np.mean(np.array(spreads) < 0.5)) if spreads else None,
                    "max_spread": float(max(spreads)) if spreads else None}
    return out


def main():
    out = {"flags_crossmodal": reconstruct_flags()}
    for name in ("x13_celebrities", "x13_brands", "x2b_celebrities"):
        out[name] = reconstruct_own(name)
        print(name, {k: v for k, v in out[name].items() if k not in ("rows", "ambiguous")}, flush=True)
    out["x2b_brands"] = anchored("x2b_brands", "x13_brands", out["x13_brands"]["rows"])
    print("x2b_brands", {k: v for k, v in out["x2b_brands"].items() if k not in ("rows", "ambiguous")}, flush=True)
    out["x2b_celebrities"]["cross_check_vs_x13"] = cross_check(
        "x2b_celebrities", out["x2b_celebrities"]["rows"], "x13_celebrities", out["x13_celebrities"]["rows"])
    out["x2b_brands"]["cross_check_vs_x13"] = cross_check(
        "x2b_brands", out["x2b_brands"]["rows"], "x13_brands", out["x13_brands"]["rows"])
    for name in RUNS:
        out[name]["duplicate_ld_check"] = duplicate_check(name, out[name]["rows"])
        out[name]["source"] = RUNS[name][1]
        print(name, "n_unique", out[name]["n_unique"], "/", out[name]["n_rows"],
              "dup check", out[name]["duplicate_ld_check"], flush=True)
    (HERE / "row_maps.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", HERE / "row_maps.json")


if __name__ == "__main__":
    main()
