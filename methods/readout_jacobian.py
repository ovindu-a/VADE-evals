"""Do different attributes READ different subspaces of the entity heads' output?

A direct test of R13.2 of ATTRIBUTE_HEAD_EXPERIMENTS.md, via linear relation
decoding (Hernandez et al. 2024, arXiv:2308.09124).

WHAT R13.2 CLAIMS, AND THE GAP IN IT

R13.2: an intervention at the `common10` heads is one fixed function of (base,
donor) activations, those activations are 77-89% entity and 3-15% question, so a
question-blind edit there cannot move the queried attribute without moving the
others. The gap: selectivity does not need the WRITER to see the question. If
the downstream computation that answers "capital" reads a different subspace of
the heads' output than the one answering "language", then an edit confined to
the capital-readout subspace moves the capital and leaves the language alone,
while never looking at which question is asked. Whether such subspaces exist is
a property of the downstream Jacobians, and it can be measured.

PHASE fit -- the readout Jacobians

For attribute r, block b, and a clean base row asking r's question, the readout
Jacobian is the derivative of the FIRST-ANSWER-TOKEN logits over r's candidate
values (every item's value, first token, under that template's prefill) with
respect to block b's selected-head columns at the last prompt column:

    J_r^b = d logits[cand_r] / d z_b        [n_cand x d_b]

It is a TOTAL derivative: block 21's includes every path through blocks 22-27,
including the other selected heads. Rather than one backward per candidate, it
is SKETCHED: each probe backprops a random zero-mean unit combination w of the
candidate logits (zero-mean, so the shared "raise every candidate" direction is
not what gets measured), giving one row w^T J. Stacking probes over items,
templates and seeds gives G_r^b, whose row space estimates what attribute r's
readout is sensitive to. Probes are packed one per batch row, each row carrying
its own zero perturbation leaf, so ONE backward returns a whole batch of rows.

PHASE geometry -- no model

    U_r^b      top right-singular vectors of G_r^b (--energy of its energy,
               capped at --max_rank)
    angles     principal-angle cosines between U_r^b and U_s^b
    cross      ||G_r U_s||^2 / ||G_r||^2 -- the fraction of r's readout
               sensitivity lying inside s's readout subspace (chance k_s/d)
    shared     how much of each attribute's sensitivity sits in ONE common
               subspace (Christ et al. 2025 predict a large shared "which
               country" component)
    reach      for an edit operator M (delta = (donor - base) M, row
               convention), reach[r_edit][s] = ||G_s M^T||^2 / ||G_s||^2 is the
               fraction of s's readout the edit can touch. A selective edit has
               a large diagonal and a small off-diagonal.

The edit operators are the pasted design, delta = P_perp(others) J_r^+ (target -
current), with "target - current" read as the readout change the DONOR would
cause, J_r (z_src - z_base). Then J_r^+ J_r is the projector onto J_r's row
space, P_r = U_r U_r^T, and the edit is

    readout    delta = P_r (z_src - z_base)
    isolated   delta = P_perp(others) P_r (z_src - z_base)
    random     delta = Q Q^T (z_src - z_base), Q a random rank-k_r basis

All three are source-derived and question-blind (the donor asks the SAME
question as the base, head_swap_vade's `queried`), so they are legitimate VADE
interventions; the target attribute only chooses WHICH operator is applied.

MAKELOV CONTROL (--das_checkpoint). Makelov et al. 2024 (arXiv:2311.17030):
a subspace patch can work through a direction downstream layers never read. For
a head_das.py das_rotated checkpoint, report how much of each attribute's
readout energy its learned core captures (against chance k_v/d) and how much of
the core lies inside the union of readout subspaces. A core that carries
entity-transfer but little readout energy is the dormant-pathway signature.

SITE mlp_hidden (--site mlp_hidden --blocks 23-26)

head_severed.py puts the attribute lookup in the last-token MLPs of blocks
23-26 -- freezing any one of them costs 30-100% of the head install's transfer,
with attribute-specific profiles (block 25 is ~all of calling_code and
currency, far less of language) -- while the heads' own readouts overlap
50-66% (flags run, 2026-09-24). The same geometry, run on each of those blocks'
18944 post-SwiGLU neurons, asks whether the attributes separate THERE. Two
things change: d is 18944, so the edit operators are applied factored (EditOp)
and never materialized, and chance for every cross/reach number is k/18944
instead of k/256-512. The eval phase's `full` arm is then the continuous
full-swap CEILING for head_das.py --site mlp_hidden: a mask there selects a
subset of what `full` swaps.

PHASE eval -- VADE-scored

For each target attribute, every row of its test tuple file (cause AND iso),
generated with head_swap_vade.patched_generate (continuous, the R10 path) under
clean / full / readout / isolated / random, written as VADE predictions
(<arm>.jsonl, one file per arm holding all targets) plus an in-script
cause/iso/final summary with VADE's own matcher. score.py remains the number of
record.

READING IT

  * cross ~ 1 and isolated reach ~ 0  -> the attributes read the same subspace.
    R13.2's cap is then PROVEN for linear edits, not just argued.
  * cross well below 1, isolated diagonal large, off-diagonal small -> a
    question-blind isolating edit exists; the eval phase is its test, and DAS
    (R12/R14) simply did not find it.
  * The first-token restriction is real: candidates are FIRST answer tokens, so
    this measures what determines the first token. The eval phase patches every
    step, so the full answer is still scored.
  * --gold own (R11) replaces the stored-label first tokens with the model's own
    clean answers read at their DIVERGENCE POINT: each (item, template) is
    teacher-forced through the deepest prefix its answer shares with another value
    (' the United'), and the candidates are the next tokens of every value with that
    prefix. Off flags this is required: the stored labels are lowercase and never
    the token the model emits first (R7). Answers are cached in own_answers.json,
    per-template readout depth in own_readout.json. Only the FIT changes; geometry
    and the VADE-scored eval are the same code.

Usage
-----
    python methods/readout_jacobian.py --dry_run
    python methods/readout_jacobian.py --phase fit --items_limit 8 --probes 2     # smoke
    python methods/readout_jacobian.py --phase fit
    python methods/readout_jacobian.py --phase geometry --das_checkpoint path/to/arm.pt
    python methods/readout_jacobian.py --phase eval --limit_pairs 20
    python methods/readout_jacobian.py --phase all
    python methods/readout_jacobian.py --phase eval --max_rank 128 \
        --fit_path results/readout_jacobian/flags/readout_fit.pt --out_dir results/readout_jacobian/flags_rank128
    python methods/readout_jacobian.py --phase all --site mlp_hidden --blocks 23-26 --max_rank 128
"""
import argparse
import json
import re
import os
import sys
import zlib
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from methods.head_swap_vade import (COMMON10, DEFAULT_VADE_ROOT, MODEL_ID, UNIT_SITES,  # noqa: E402
                                    entity_attributes, load_assets, parse_heads)

EDIT_ARMS = ("readout", "isolated", "random")


# ---------------------------------------------------------------------------
# Geometry (pure numpy; unit-tested on synthetic readouts)
# ---------------------------------------------------------------------------

def energy_rank(s, energy, max_rank):
    """Smallest k whose top-k squared singular values reach `energy` of the total."""
    import numpy as np
    e = np.cumsum(s ** 2) / max(float((s ** 2).sum()), 1e-30)
    k = int(np.searchsorted(e, energy) + 1)
    return max(1, min(k, max_rank, len(s)))


def readout_basis(G, energy, max_rank):
    """-> (U [d, k] orthonormal, singular values)."""
    import numpy as np
    _, s, Vt = np.linalg.svd(np.asarray(G, dtype=np.float64), full_matrices=False)
    k = energy_rank(s, energy, max_rank)
    return Vt[:k].T, s


def orth(M, tol=1e-8):
    """Orthonormal basis of span(columns of M)."""
    import numpy as np
    if M.shape[1] == 0:
        return M
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > tol * max(float(s[0]), 1e-30)]


def complement_projector(bases, d):
    """I - Q Q^T for Q spanning every basis in `bases`."""
    import numpy as np
    if not bases:
        return np.eye(d)
    Q = orth(np.concatenate(bases, axis=1))
    return np.eye(d) - Q @ Q.T


def energy_in(G, U):
    """||G U||^2 / ||G||^2: fraction of G's row energy inside span(U)."""
    import numpy as np
    tot = float((G ** 2).sum())
    return float(((G @ U) ** 2).sum()) / tot if tot > 0 else float("nan")


def reach(G, M):
    """||G M^T||^2 / ||G||^2 for a row-convention edit operator M (a dense
    array or an EditOp)."""
    tot = float((G ** 2).sum())
    GM = M.apply_T(G) if isinstance(M, EditOp) else G @ M.T
    return float((GM ** 2).sum()) / tot if tot > 0 else float("nan")


def principal_cosines(U, V):
    import numpy as np
    return np.linalg.svd(U.T @ V, compute_uv=False)


def random_basis(d, k, seed):
    import numpy as np
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, k)))
    return Q


class EditOp:
    """A row-convention edit operator M = U U^T (I - Q Q^T), kept FACTORED.

    delta = x M: project onto span(U), then (if Q is given) remove span(Q). At
    mlp_hidden d = 18944, so the dense d x d form is 2.9 GB per operator and
    every product with it is O(d^2); factored, both are O(d k)."""

    def __init__(self, U, Q=None):
        self.U, self.Q = U, Q

    def apply(self, X):
        """X [n, d] -> X M."""
        Y = (X @ self.U) @ self.U.T
        if self.Q is not None:
            Y = Y - (Y @ self.Q) @ self.Q.T
        return Y

    def apply_T(self, X):
        """X [n, d] -> X M^T (M^T = (I - Q Q^T) U U^T)."""
        Y = X if self.Q is None else X - (X @ self.Q) @ self.Q.T
        return (Y @ self.U) @ self.U.T

    def dense(self):
        import numpy as np
        return self.apply(np.eye(self.U.shape[0]))


def edit_ops(U, target, seed=0):
    """-> {arm: EditOp} for one block. U = {attr: basis}.

        readout   P_r                     EditOp(U_r)
        isolated  P_r P_perp(others)      EditOp(U_r, orth(others))
        random    Q Q^T, Q random rank-k_r"""
    import numpy as np
    d = next(iter(U.values())).shape[0]
    others = [U[a] for a in U if a != target]
    Qo = orth(np.concatenate(others, axis=1)) if others else None
    # Seeded per TARGET as well as per block, so the four targets' nulls are four
    # different random subspaces rather than one reused draw.
    R = random_basis(d, U[target].shape[1], seed + zlib.crc32(target.encode()))
    return {"readout": EditOp(U[target]), "isolated": EditOp(U[target], Qo), "random": EditOp(R)}


def edit_operators(U, target, seed=0):
    """-> {arm: M [d, d]} for one block, dense. Small d only (tests, heads)."""
    return {arm: op.dense() for arm, op in edit_ops(U, target, seed).items()}


def block_geometry(G, energy, max_rank, seed=0, G_eval=None):
    """G = {attr: [n_rows, d]} for ONE block -> (U, report dict).

    Subspaces are always fitted on G. Every energy/reach number is measured on
    G_eval when given (rows from HELD-OUT items), otherwise on G itself. The
    in-sample version is biased toward selectivity -- a subspace fitted to a
    finite sketch captures that sketch's own noise -- which is exactly the
    direction that would fake a positive result here."""
    import numpy as np
    E = G if G_eval is None else G_eval
    attrs = sorted(G)
    U, spec = {}, {}
    for a in attrs:
        U[a], s = readout_basis(G[a], energy, max_rank)
        spec[a] = (s ** 2 / max(float((s ** 2).sum()), 1e-30))[:max_rank].tolist()
    d = U[attrs[0]].shape[0]
    rep = {"d": d, "rank": {a: int(U[a].shape[1]) for a in attrs}, "spectrum": spec,
           "cross": {}, "cross_chance": {}, "cos_mean_sq": {}, "cos_max": {}}
    for r in attrs:
        for s_ in attrs:
            if r == s_:
                continue
            rep["cross"][f"{r}->{s_}"] = energy_in(E[r], U[s_])
            rep["cross_chance"][f"{r}->{s_}"] = U[s_].shape[1] / d
            c = principal_cosines(U[r], U[s_])
            rep["cos_mean_sq"][f"{r}|{s_}"] = float((c ** 2).mean())
            rep["cos_max"][f"{r}|{s_}"] = float(c.max())
    # One subspace shared by all: SVD of the stacked, per-attribute-normalized sketches.
    k_shared = min(U[a].shape[1] for a in attrs)
    stacked = np.concatenate([G[a] / max(np.linalg.norm(G[a]), 1e-30) for a in attrs])
    _, _, Vt = np.linalg.svd(stacked, full_matrices=False)
    S = Vt[:k_shared].T
    rep["shared_k"] = k_shared
    rep["shared_energy"] = {a: energy_in(E[a], S) for a in attrs}
    rep["self_energy"] = {a: energy_in(E[a], U[a]) for a in attrs}
    rep["reach"] = {}
    for t in attrs:
        ops = edit_ops(U, t, seed)
        rep["reach"][t] = {arm: {s_: reach(E[s_], M) for s_ in attrs} for arm, M in ops.items()}
    rep["measured_on"] = "in-sample" if G_eval is None else "held-out items"
    return U, rep


def selectivity(reach_row, target):
    """reach on the target / mean reach on the others (inf if the others are ~0)."""
    others = [v for a, v in reach_row.items() if a != target]
    off = sum(others) / len(others) if others else 0.0
    return reach_row[target] / off if off > 1e-12 else float("inf")


def item_folds(row_items, attributes):
    """Two folds by ITEM (alternating over the sorted item list), so no item's
    sketch rows land on both sides. -> {"items": [set, set], "rows": {attr: [idx0, idx1]}}."""
    import numpy as np
    items = sorted({k for a in attributes for k in row_items[a]})
    halves = [set(items[0::2]), set(items[1::2])]
    rows = {a: [np.array([i for i, k in enumerate(row_items[a]) if k in h], dtype=int) for h in halves]
            for a in attributes}
    for a in attributes:
        assert all(len(r) for r in rows[a]), f"{a}: a fold has no rows -- need >= 2 fit items"
    return {"items": halves, "rows": rows}


def average_reports(reps):
    """Leaf-wise mean of numeric fields across fold reports; non-numeric fields
    (and integer ranks) from the first, with ranks kept per fold for reference."""
    def avg(xs):
        x0 = xs[0]
        if isinstance(x0, dict):
            return {k: avg([x[k] for x in xs]) for k in x0}
        if isinstance(x0, float):
            return sum(xs) / len(xs)
        return x0
    out = avg(reps)
    out["rank_by_fold"] = [r["rank"] for r in reps]
    out["measured_on"] = "held-out items (2-fold mean)"
    return out


def das_control(G, U, V):
    """Makelov check for one block. V [k_v, d] orthonormal rows (a DAS core)."""
    import numpy as np
    d = V.shape[1]
    Vb = V.T
    union = orth(np.concatenate(list(U.values()), axis=1))
    return {"k_v": int(V.shape[0]), "chance": V.shape[0] / d,
            "readout_energy_in_core": {a: energy_in(G[a], Vb) for a in G},
            "core_in_union_readout": float(((V @ union) ** 2).sum()) / V.shape[0],
            "core_in_union_chance": union.shape[1] / d}


# ---------------------------------------------------------------------------
# Fit: the Jacobian sketch
# ---------------------------------------------------------------------------

def probe_weights(n, seed):
    """Zero-mean, unit-norm Gaussian weights over n candidates."""
    import numpy as np
    w = np.random.default_rng(seed).standard_normal(n)
    w -= w.mean()
    return w / max(np.linalg.norm(w), 1e-12)


def jacobian_rows(adapter, model, ids, mask, extra, heads, head_dim, cand_lists, weights,
                  site="attn_head_output"):
    """One forward + one backward for a LEFT-padded batch. Row i gets its own
    zero leaf on each block's selected-head columns at the last column, and its
    own probe weights over its own candidates, so the backward yields one sketch
    row per batch row. -> ({block: [B, d_b] float32 CPU}, clean logits [B, V]).

    `site` = mlp_hidden puts the leaf on down_proj's input instead (heads /
    head_dim from head_swap_vade.site_units, i.e. every neuron of each block)."""
    import torch
    from methods.head_swap_vade import head_columns, site_module, to_device
    blocks = sorted({b for b, _ in heads})
    B = ids.shape[0]
    leaves, handles = {}, []
    for b in blocks:
        cols = head_columns(heads, b, head_dim).to(model.device)
        leaves[b] = torch.zeros(B, len(cols), device=model.device, dtype=torch.float32, requires_grad=True)

        def pre(_m, args, _cols=cols, _eps=leaves[b]):
            t = args[0]
            add = torch.zeros(t.shape[0], t.shape[-1], device=t.device, dtype=_eps.dtype)
            add = add.index_copy(1, _cols, _eps)
            last = t[:, -1, :] + add.to(t.dtype)
            return (torch.cat([t[:, :-1, :], last.unsqueeze(1)], dim=1),) + tuple(args[1:])
        handles.append(site_module(adapter, model, b, site).register_forward_pre_hook(pre))
    try:
        with torch.enable_grad():
            out = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                        **to_device(extra, model.device, model.dtype), use_cache=False, logits_to_keep=1)
            logits = out.logits[:, -1].float()
            loss = logits.new_zeros(())
            for i in range(B):
                c = torch.tensor(cand_lists[i], device=logits.device)
                w = torch.tensor(weights[i], device=logits.device, dtype=logits.dtype)
                loss = loss + (logits[i, c] * w).sum()
            loss.backward()
    finally:
        for h in handles:
            h.remove()
    return {b: leaves[b].grad.detach().float().cpu() for b in blocks}, logits.detach().cpu()


def fit_units(items, attributes, lookup, templates, probes, seed):
    """-> [(attribute, item, template_id, probe_seed)], deterministic."""
    units = []
    for a in attributes:
        tids = [t for t in sorted(lookup[a]) if t.rsplit("_", 1)[-1] in templates]
        assert tids, f"{a}: no template among {sorted(lookup[a])} has a suffix in {templates}"
        for k in items:
            for t in tids:
                for p in range(probes):
                    # zlib, not hash(): str hashes are salted per process, which would
                    # silently change every probe (and the fitted subspaces) between runs.
                    units.append((a, k, t, zlib.crc32(f"{seed}|{a}|{k}|{t}|{p}".encode())))
    return units


def candidates(tokenizer, items, attributes, lookup):
    """-> {(attr, template_id): (distinct first-token ids, {item: own first token})}."""
    from methods.common.targets import derive_gold_token_ids
    out = {}
    for a in attributes:
        for tid, t in lookup[a].items():
            own = {}
            for k, it in items.items():
                if it.get(a) in (None, ""):
                    continue
                toks = derive_gold_token_ids(tokenizer, t["prefill"], str(it[a]))
                if toks:
                    own[k] = toks[0]
            out[(a, tid)] = (sorted(set(own.values())), own)
    return out


# --gold own (PAPER_TODO R11). The stored labels of brands/celebrities are lowercase and the
# model writes ' the United States.', so a label first token is never the token the model emits
# (R7: 0% on celebrities and brands). Own mode reads each (item, template) at the DIVERGENCE POINT
# of the model's own clean answer -- head_severed --gold own's readout, per item instead of per
# pair: teacher-force the deepest prefix this answer shares with any other value, and contrast the
# tokens every value with that prefix writes next (' the United' -> ' States' / ' Kingdom').
ANSWER_BREAK = re.compile(r"[,.;(\n]")


def answer_core(token_ids, decode, stop_ids=()):
    """Own generated ids -> the answer phrase's ids: cut at a stop/special id or at the first
    token whose text holds a clause break (', which ...', '.'), as R7's own_core does on text."""
    core = []
    for t in token_ids:
        if t in stop_ids or ANSWER_BREAK.search(decode([t])):
            break
        core.append(int(t))
    return tuple(core)


def divergence_points(own):
    """{item: core ids} -> {item: (forced prefix, candidate ids, own id)}.

    For item k, p = the longest common prefix with any DIFFERENT value; the readout is at
    position p after forcing own[:p], over the distinct next tokens of every value sharing
    that prefix. Collisions are then impossible by construction. Items whose answer is a
    prefix of another value, or that have no other value, have no readout and are left out."""
    def lcp(x, y):
        n = 0
        while n < min(len(x), len(y)) and x[n] == y[n]:
            n += 1
        return n
    values = {v for v in own.values() if v}
    out = {}
    for k, o in own.items():
        others = [v for v in values if v != o]
        if not o or not others:
            continue
        p = max(lcp(o, v) for v in others)
        if p >= len(o):
            continue
        cands = sorted({v[p] for v in values if len(v) > p and v[:p] == o[:p]})
        if len(cands) >= 2:
            out[k] = (o[:p], cands, o[p])
    return out


def unit_readout(cands, a, tid, k):
    """-> (forced prefix ids, candidate ids, own id or None) for one fit unit, or None if this
    unit has no readout (own mode only). Label mode is the old behaviour: no prefix."""
    entry = cands[(a, tid)]
    if isinstance(entry, dict):                       # own mode
        return entry.get(k)
    return (), entry[0], entry[1].get(k)


def run_fit(args, heads, items, entity_dir, lookup, attributes, fit_items):
    import numpy as np
    import torch
    from PIL import Image
    from methods.adapters.registry import get_adapter
    from methods.head_swap_vade import build_prompt, site_units

    adapter = get_adapter(args.model_id)
    model, processor = adapter.load(device=args.device)
    tok = processor.tokenizer
    heads, head_dim = site_units(adapter, model, args.site, heads=heads, blocks=sorted({b for b, _ in heads}))
    pad_id = tok.pad_token_id or tok.eos_token_id
    units = fit_units(fit_items, attributes, lookup, args.fit_templates, args.probes, args.seed)
    blocks = sorted({b for b, _ in heads})
    G = {a: {b: [] for b in blocks} for a in attributes}
    row_items = {a: [] for a in attributes}
    acc = defaultdict(lambda: [0, 0])
    image_cache = {}

    def prompt(k, tid, a):
        if k not in image_cache:
            with Image.open(os.path.join(entity_dir, items[k]["image"])) as im:
                image_cache[k] = im.convert("RGB")
        t = lookup[a][tid]
        return build_prompt(processor, image_cache[k], t["question"], t["prefill"])

    def pack(ps, tails):
        """LEFT-pack prompts, each followed by its own forced answer prefix (own mode; () otherwise)."""
        seqs = [torch.cat([p["input_ids"][0], torch.tensor(list(tl), dtype=torch.long)]) for p, tl in zip(ps, tails)]
        n = max(len(x) for x in seqs)
        ids = torch.full((len(ps), n), pad_id, dtype=torch.long)
        mask = torch.zeros((len(ps), n), dtype=torch.long)
        for i, x in enumerate(seqs):
            ids[i, n - len(x):] = x
            mask[i, n - len(x):] = 1
        extra = {"pixel_values": torch.cat([p["pixel_values"] for p in ps]),
                 "image_grid_thw": torch.cat([p["image_grid_thw"] for p in ps])}
        return ids, mask, extra

    if args.gold == "own":
        cands, own_report = own_candidates(args, model, tok, attributes, lookup, fit_items, prompt, pack)
    else:
        cands, own_report = candidates(tok, items, attributes, lookup), None
    readouts = [unit_readout(cands, a, t, k) for a, k, t, _ in units]
    kept = [(u, r) for u, r in zip(units, readouts) if r is not None]
    if len(kept) < len(units):
        print(f"  --gold own: {len(units) - len(kept)}/{len(units)} probe rows have no divergence-point readout "
              f"(answer is a prefix of another value, or no other value) and are skipped", flush=True)
    empty = [a for a in attributes if not any(u[0] == a for u, _ in kept)]
    assert not empty, (f"no probe rows with a readout for {empty} (with --gold own: every fit item gave the "
                       f"same answer, or every answer is a prefix of another); drop it or widen --items_limit")

    print(f"  {len(kept)} probe rows over {len(fit_items)} items; batch {args.jac_batch}", flush=True)
    for start in range(0, len(kept), args.jac_batch):
        chunk = [u for u, _ in kept[start:start + args.jac_batch]]
        reads = [r for _, r in kept[start:start + args.jac_batch]]
        ids, mask, extra = pack([prompt(k, t, a) for a, k, t, _ in chunk], [r[0] for r in reads])
        cl = [r[1] for r in reads]
        ws = [probe_weights(len(c), s) for c, (_, _, _, s) in zip(cl, chunk)]
        rows, logits = jacobian_rows(adapter, model, ids, mask, extra, heads, head_dim, cl, ws, args.site)
        for i, (a, k, t, _) in enumerate(chunk):
            row_items[a].append(k)
            for b in blocks:
                G[a][b].append(rows[b][i].numpy())
            own = reads[i][2]
            if own is not None:
                c = cl[i]
                acc[a][0] += int(c[int(logits[i, c].argmax())] == own)
                acc[a][1] += 1
        print(f"    {min(start + args.jac_batch, len(kept))}/{len(kept)}", flush=True)
    G = {a: {b: np.stack(v) for b, v in bb.items()} for a, bb in G.items()}
    clean_acc = {a: acc[a][0] / max(acc[a][1], 1) for a in attributes}
    print(f"  clean {'divergence-point' if args.gold == 'own' else 'first'}-token accuracy among candidates: "
          + ", ".join(f"{a} {v:.1%}" for a, v in clean_acc.items()))
    return G, row_items, clean_acc, own_report


def own_candidates(args, model, tok, attributes, lookup, fit_items, prompt, pack):
    """--gold own: greedy clean answers for every (attribute, fit template, fit item), cut to
    the answer phrase, then divergence_points per (attribute, template).
    -> ({(a, tid): {item: (prefix, candidates, own id)}}, report). Answers are cached in
    <out_dir>/own_answers.json (keyed 'a|tid|item'), so a rerun does not regenerate."""
    import torch
    path = os.path.join(args.out_dir, "own_answers.json")
    meta = {"model_id": args.model_id, "own_max_new_tokens": args.own_max_new_tokens,
            "prompt_style": os.environ.get("VADE_PROMPT_STYLE", "")}
    cache = json.load(open(path)) if os.path.exists(path) else {"_meta": meta}
    assert cache.get("_meta") == meta, (f"{path} was generated with {cache.get('_meta')}, this run is {meta}; "
                                        f"use a fresh --out_dir")
    stop = {i for i in (tok.eos_token_id, tok.pad_token_id) if i is not None} | set(tok.all_special_ids)
    jobs = [(a, tid, k) for a in attributes for tid in sorted(lookup[a])
            if tid.rsplit("_", 1)[-1] in args.fit_templates for k in fit_items
            if f"{a}|{tid}|{k}" not in cache]
    for start in range(0, len(jobs), args.batch_size):
        chunk = jobs[start:start + args.batch_size]
        ids, mask, extra = pack([prompt(k, tid, a) for a, tid, k in chunk], [()] * len(chunk))
        with torch.no_grad():
            out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 **{n: v.to(model.device) for n, v in extra.items()},
                                 max_new_tokens=args.own_max_new_tokens, do_sample=False)
        for (a, tid, k), row in zip(chunk, out[:, ids.shape[1]:].tolist()):
            cache[f"{a}|{tid}|{k}"] = row
        print(f"    own answers {min(start + args.batch_size, len(jobs))}/{len(jobs)}", flush=True)
    if jobs:
        os.makedirs(args.out_dir, exist_ok=True)
        json.dump(cache, open(path, "w"))
    cands, report = {}, {}
    for a in attributes:
        for tid in sorted(lookup[a]):
            if tid.rsplit("_", 1)[-1] not in args.fit_templates:
                continue
            core = {k: answer_core(cache[f"{a}|{tid}|{k}"], tok.decode, stop) for k in fit_items}
            div = divergence_points(core)
            cands[(a, tid)] = div
            depth = [len(v[0]) for v in div.values()]
            report[f"{a}|{tid}"] = {
                "n_items": len(core), "n_readout": len(div), "n_values": len({v for v in core.values() if v}),
                "depth_counts": {d: depth.count(d) for d in sorted(set(depth))},
                "examples": {k: tok.decode(list(core[k])) for k in sorted(core)[:6]}}
            print(f"  own {a}/{tid}: {len(div)}/{len(core)} items with a readout, "
                  f"{report[f'{a}|{tid}']['n_values']} values, forced-prefix depth {report[f'{a}|{tid}']['depth_counts']}",
                  flush=True)
    return cands, report


# ---------------------------------------------------------------------------
# Eval: VADE-scored edits through head_swap_vade's continuous patch
# ---------------------------------------------------------------------------

def transform_for(M_by_block, device):
    """-> head_swap_vade `transform`: have + (want - have) @ M, per block.

    M may be a dense [d, d] array, an EditOp (applied factored, never
    materialized), or a scalar s meaning s * I -- 0 and 1 are the gate's
    clean and full-swap operators at any width."""
    import torch

    def as_t(x):
        return None if x is None else torch.as_tensor(x, dtype=torch.float32, device=device)

    out = {}
    for b, M in M_by_block.items():
        if isinstance(M, EditOp):
            U, Q = as_t(M.U), as_t(M.Q)

            def apply(d, _U=U, _Q=Q):
                y = (d @ _U) @ _U.T
                return y if _Q is None else y - (y @ _Q) @ _Q.T
        elif isinstance(M, (int, float)):
            apply = (lambda d, _s=float(M): d * _s)
        else:
            Mt = as_t(M)
            apply = (lambda d, _M=Mt: d @ _M)

        def fn(have, want, _apply=apply):
            return (have.float() + _apply(want.float() - have.float())).to(have.dtype)
        out[b] = fn
    return out


def quick_scores(preds, tuple_rows, matcher):
    """VADE-shaped cause / iso / final from (target, row_index) -> text."""
    cause, iso = [], defaultdict(list)
    for (target, ri), text in preds.items():
        r = tuple_rows[(target, ri)]
        if r["rule"] == "match_source":
            cause.append(matcher(text, str(r["source_label"])))
        else:
            iso[r["queried"]].append(matcher(text, str(r["base_label"])))
    c = sum(cause) / max(len(cause), 1)
    keeps = {q: sum(v) / len(v) for q, v in iso.items() if v}
    iso_mean = sum(keeps.values()) / len(keeps) if keeps else float("nan")
    return {"cause": c, "iso_by_queried": keeps, "iso_mean": iso_mean, "final": 0.5 * (c + iso_mean),
            "n_cause": len(cause), "n_iso": sum(len(v) for v in iso.values())}


def run_eval(args, heads, items, entity_dir, lookup, attributes, fit):
    import torch
    from methods.adapters.registry import get_adapter
    from methods.head_cross import vade_matcher
    from methods.head_swap_vade import (batches_by_donor_attribute, build_batch, capture_donor, decode,
                                        load_jobs, patched_generate, plain_generate)

    from methods.head_swap_vade import site_units

    adapter = get_adapter(args.model_id)
    model, processor = adapter.load(device=args.device)
    blocks = sorted({b for b, _ in heads})
    heads, head_dim = site_units(adapter, model, args.site, heads=heads, blocks=blocks)
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    matcher = vade_matcher(args.vade_root)
    U = {a: {b: fit["U"][a][b].numpy() for b in blocks} for a in attributes}
    arms = ["clean", "full"] + list(EDIT_ARMS)
    os.makedirs(args.out_dir, exist_ok=True)
    files = {arm: open(os.path.join(args.out_dir, f"{arm}.jsonl"), "w") for arm in arms}
    summary = {}
    try:
        for target in args.eval_attributes or attributes:
            ops = {b: edit_ops({a: U[a][b] for a in attributes}, target, args.seed + b) for b in blocks}
            trans = {arm: transform_for({b: ops[b][arm] for b in blocks}, model.device) for arm in EDIT_ARMS}
            jobs, _ = load_jobs(args.vade_root, args.entity, args.split, [target], "queried",
                                args.limit_pairs, args.seed)
            path = os.path.join(args.vade_root, "data", args.entity, "tuples", target, f"{args.split}.jsonl")
            tuple_rows = {(target, r["row_index"]): r for r in map(json.loads, open(path))}
            preds = {arm: {} for arm in arms}
            checked = False
            for _, chunk in batches_by_donor_attribute(jobs, args.batch_size):
                batch = build_batch(chunk, processor, items, entity_dir, lookup, pad_id, adapter)
                z = capture_donor(adapter, model, blocks, batch["donor_ids"], batch["donor_mask"],
                                  batch["donor_extra"], args.max_new_tokens, pad_id, site=args.site)
                gen = lambda tr=None: patched_generate(adapter, model, heads, z, batch["base_ids"],
                                                       batch["base_mask"], batch["base_extra"],
                                                       args.max_new_tokens, pad_id, head_dim, transform=tr,
                                                       site=args.site)
                outs = {"clean": plain_generate(model, batch["base_ids"], batch["base_mask"], batch["base_extra"],
                                                args.max_new_tokens, pad_id),
                        "full": gen()}
                if not checked:
                    # Gate: M = 0 must be the clean run exactly; M = I must reproduce the plain
                    # head patch (up to bf16 rounding of have + (want - have)).
                    zero = gen(transform_for({b: 0.0 for b in blocks}, model.device))
                    assert torch.equal(zero, outs["clean"]), (
                        "M=0 transform changed the clean generation -- the transform path is not a no-op")
                    ident = gen(transform_for({b: 1.0 for b in blocks}, model.device))
                    agree = float((ident == outs["full"]).all(1).float().mean())
                    print(f"  [{target}] transform gate: M=0 == clean (exact); M=I == full on {agree:.0%} of rows")
                    assert agree >= 0.75, "M=I transform disagrees with the plain head patch on most rows"
                    checked = True
                for arm in EDIT_ARMS:
                    outs[arm] = gen(trans[arm])
                for arm, toks in outs.items():
                    for j, text in zip(chunk, decode(processor, toks)):
                        for t_attr, ri in j["rows"]:
                            preds[arm][(t_attr, ri)] = text
                            files[arm].write(json.dumps({"attribute": t_attr, "row_index": ri,
                                                         "generated_text": text}, ensure_ascii=False) + "\n")
                    files[arm].flush()
                print(f"  [{target}] {sum(1 for _ in preds['clean'])} rows", flush=True)
            summary[target] = {arm: quick_scores(preds[arm], tuple_rows, matcher) for arm in arms}
    finally:
        for f in files.values():
            f.close()
    return summary


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_geometry(geo, attributes):
    for b, rep in geo["blocks"].items():
        print(f"\n=== block {b} (d={rep['d']}) ranks per fold: {rep['rank_by_fold']}  [{rep['measured_on']}]")
        ins = geo["in_sample"][b]["self_energy"]
        print("  own-subspace energy held-out vs in-sample (a large gap = the subspace is fitting noise): "
              + ", ".join(f"{a} {rep['self_energy'][a]:.3f}/{ins[a]:.3f}" for a in attributes))
        print("  cross-energy r->s = share of r's readout inside s's subspace (chance in brackets):")
        for r in attributes:
            cells = []
            for s in attributes:
                if r == s:
                    cells.append(f"{'--':>13}")
                else:
                    cells.append(f"{rep['cross'][f'{r}->{s}']:6.3f}[{rep['cross_chance'][f'{r}->{s}']:.3f}]".rjust(13))
            print(f"    {r:>13} " + "".join(cells))
        print(f"  shared subspace (k={rep['shared_k']}) energy: "
              + ", ".join(f"{a} {v:.3f}" for a, v in rep["shared_energy"].items()))
        for arm in EDIT_ARMS:
            print(f"  reach[{arm}] (row = edited target, col = readout touched) / selectivity:")
            for t in attributes:
                row = rep["reach"][t][arm]
                print(f"    {t:>13} " + "".join(f"{row[s]:8.3f}" for s in attributes)
                      + f"   sel {selectivity(row, t):6.2f}")
        if "das_control" in rep:
            dc = rep["das_control"]
            print(f"  DAS core k={dc['k_v']}: readout energy captured (chance {dc['chance']:.3f}): "
                  + ", ".join(f"{a} {v:.3f}" for a, v in dc["readout_energy_in_core"].items())
                  + f"; core inside union readout {dc['core_in_union_readout']:.3f} "
                    f"(chance {dc['core_in_union_chance']:.3f})")


def print_eval(summary):
    for target, arms in summary.items():
        print(f"\n=== target {target} ===")
        print(f"{'arm':>9} {'cause':>7} {'iso':>7} {'final':>7}   iso by queried")
        for arm, s in arms.items():
            print(f"{arm:>9} {s['cause']:7.1%} {s['iso_mean']:7.1%} {s['final']:7.1%}   "
                  + ", ".join(f"{q} {v:.0%}" for q, v in s["iso_by_queried"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["fit", "geometry", "eval", "all"], default="all")
    ap.add_argument("--entity", default="flags")
    ap.add_argument("--vade_root", default=DEFAULT_VADE_ROOT)
    ap.add_argument("--model_id", default=MODEL_ID)
    ap.add_argument("--heads", default=COMMON10, help="attn_head_output only.")
    ap.add_argument("--site", default="attn_head_output", choices=list(UNIT_SITES),
                    help="attn_head_output (default): the heads' o_proj input. mlp_hidden: every neuron of "
                         "each --blocks block (down_proj's input) -- where head_severed.py puts the lookup.")
    ap.add_argument("--blocks", default="23-26", help="mlp_hidden only: '23-26' or '23,25'.")
    ap.add_argument("--fit_path", default=None,
                    help="readout_fit.pt to read (geometry/eval) or write (fit). Default <out_dir>/readout_fit.pt. "
                         "Pass an existing one with a new --out_dir to redo geometry/eval (e.g. --max_rank 128) "
                         "without refitting.")
    ap.add_argument("--attributes", nargs="+", default=None)
    ap.add_argument("--fit_split", default="train", help="Items are taken from this split's tuples.")
    ap.add_argument("--fit_templates", nargs="+", default=["v1", "v2", "v3", "v4"],
                    help="Template-id suffixes used to fit; keep them disjoint from the eval templates you "
                         "care about (VADE's test rows use all six).")
    ap.add_argument("--items_limit", type=int, default=0)
    ap.add_argument("--gold", choices=["label", "own"], default="label",
                    help="Fit-phase candidates. label (default): the stored labels' first tokens. own: the "
                         "model's own clean answers read at their divergence point (PAPER_TODO R11; needed "
                         "off flags, where stored labels are lowercase and never the token the model emits).")
    ap.add_argument("--own_max_new_tokens", type=int, default=10, help="--gold own: clean answer length.")
    ap.add_argument("--probes", type=int, default=4, help="Random candidate combinations per (item, template).")
    ap.add_argument("--jac_batch", type=int, default=8)
    ap.add_argument("--energy", type=float, default=0.9)
    ap.add_argument("--max_rank", type=int, default=64)
    ap.add_argument("--das_checkpoint", default=None, help="head_das.py das_rotated .pt for the Makelov control.")
    ap.add_argument("--split", default="test", help="eval phase: which tuples to score.")
    ap.add_argument("--eval_attributes", nargs="+", default=None)
    ap.add_argument("--limit_pairs", type=int, default=60,
                    help="eval phase: distinct (base, source) pairs per target (~24 rows each). 0 = the full "
                         "split, which is 14,052 rows x 5 arms x 4 targets ~ 281k generations on flags.")
    ap.add_argument("--max_new_tokens", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    if args.site == "mlp_hidden":
        spec = str(args.blocks)
        blocks = (list(range(int(spec.split("-")[0]), int(spec.split("-")[1]) + 1)) if "-" in spec
                  else sorted(int(x) for x in spec.split(",") if x.strip()))
        heads = [(b, 0) for b in blocks]             # one unit per block; site_units widens it
    else:
        heads = parse_heads(args.heads)
    entity_dir, items, lookup = load_assets(args.vade_root, args.entity)
    gt = json.load(open(os.path.join(entity_dir, "ground_truth.json")))
    attributes = args.attributes or [a for a in entity_attributes(gt) if a in lookup]
    bl = [b for b, _ in heads]
    default_dir = args.entity if args.site == "attn_head_output" else (
        f"{args.entity}__mlp_hidden_b{bl[0]}-{bl[-1]}" if bl == list(range(bl[0], bl[-1] + 1))
        else f"{args.entity}__mlp_hidden_b{'-'.join(map(str, bl))}")
    args.out_dir = args.out_dir or os.path.join(REPO_ROOT, "results", "readout_jacobian", default_dir)
    fit_items = sorted({json.loads(l)["base"] for a in attributes
                        for l in open(os.path.join(entity_dir, "tuples", a, f"{args.fit_split}.jsonl"))})
    if args.items_limit:
        fit_items = fit_items[:args.items_limit]
    units = fit_units(fit_items, attributes, lookup, args.fit_templates, args.probes, args.seed)
    fit_path = args.fit_path or os.path.join(args.out_dir, "readout_fit.pt")
    print(f"[readout_jacobian] {args.entity} phase={args.phase} site={args.site}: "
          + (", ".join(f"{b}.{h}" for b, h in heads) if args.site == "attn_head_output"
             else f"every neuron of blocks {[b for b, _ in heads]}"))
    if args.site == "mlp_hidden":
        n_rows = len(units) // max(len(attributes), 1)
        print(f"  mlp_hidden: d = 18944 per block; the sketch is ~{n_rows} rows per attribute, so a rank "
              f"cap of {args.max_rank} is {args.max_rank / 18944:.2%} of the space (chance for every "
              f"cross/reach number below). readout_fit.pt ~ "
              f"{len(units) * len(heads) * 18944 * 4 / 1e9:.1f} GB.")
    print(f"  attributes: {attributes}; fit on {len(fit_items)} {args.fit_split} items x templates "
          f"{args.fit_templates} x {args.probes} probes = {len(units)} sketch rows")
    print(f"  -> {args.out_dir}")
    if args.dry_run:
        for k in fit_items:
            assert os.path.exists(os.path.join(entity_dir, items[k]["image"])), f"missing image for {k}"
        print("Grid valid.")
        return

    import torch
    os.makedirs(args.out_dir, exist_ok=True)
    if args.phase in ("fit", "all"):
        G, row_items, clean_acc, own_report = run_fit(args, heads, items, entity_dir, lookup, attributes, fit_items)
        if own_report is not None:
            with open(os.path.join(args.out_dir, "own_readout.json"), "w") as fh:
                json.dump(own_report, fh, indent=1)
        torch.save({"G": {a: {b: torch.from_numpy(m) for b, m in bb.items()} for a, bb in G.items()},
                    "row_items": row_items, "site": args.site, "gold": args.gold,
                    "heads": heads, "attributes": attributes, "fit_items": fit_items,
                    "fit_templates": args.fit_templates, "probes": args.probes, "clean_acc": clean_acc},
                   fit_path)
        print(f"  wrote {fit_path}")

    if args.phase in ("geometry", "eval", "all"):
        fit = torch.load(fit_path, weights_only=False)
        assert fit.get("site", "attn_head_output") == args.site, (
            f"{fit_path} was fitted at site {fit.get('site', 'attn_head_output')}, not {args.site}")
        assert [tuple(h) for h in fit["heads"]] == heads, "readout_fit.pt was fitted on a different head set"
        G = {a: {b: m.numpy() for b, m in bb.items()} for a, bb in fit["G"].items()}
        blocks = sorted({b for b, _ in heads})
        das = None
        if args.das_checkpoint:
            from methods.das_subspace_geometry import load_arm
            das = load_arm(args.das_checkpoint, args.vade_root)
        folds = item_folds(fit["row_items"], attributes)
        geo = {"energy": args.energy, "max_rank": args.max_rank, "blocks": {}, "in_sample": {},
               "folds": {"n_items": [len(f) for f in folds["items"]]}}
        fit["U"] = {a: {} for a in attributes}
        for b in blocks:
            Gb = {a: G[a][b] for a in attributes}
            # Subspaces for the EDITS use every row; the numbers REPORTED as the result are
            # two-fold item-held-out (fit on one half of the items, measure on the other).
            U, insample = block_geometry(Gb, args.energy, args.max_rank, args.seed + b)
            halves = [{a: Gb[a][folds["rows"][a][i]] for a in attributes} for i in (0, 1)]
            rep = average_reports([block_geometry(halves[i], args.energy, args.max_rank, args.seed + b,
                                                  G_eval=halves[1 - i])[1] for i in (0, 1)])
            if das is not None:
                V = das[b][0].numpy().astype("float64")
                assert V.shape[1] == rep["d"], f"DAS core width {V.shape[1]} != block {b} width {rep['d']}"
                rep["das_control"] = das_control(Gb, U, V)
            geo["blocks"][b] = rep
            geo["in_sample"][b] = insample
            for a in attributes:
                fit["U"][a][b] = torch.from_numpy(U[a])
        with open(os.path.join(args.out_dir, "geometry.json"), "w") as f:
            json.dump(geo, f, indent=2)
        print_geometry(geo, attributes)

        if args.phase in ("eval", "all"):
            summary = run_eval(args, heads, items, entity_dir, lookup, attributes, fit)
            with open(os.path.join(args.out_dir, "eval_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print_eval(summary)
            print("\nScore each arm with VADE's own scorer (the number of record):")
            for arm in ["clean", "full"] + list(EDIT_ARMS):
                print(f"  python {os.path.join(args.vade_root, 'eval', 'score.py')} --entity {args.entity} "
                      f"--attribute all --predictions {os.path.join(args.out_dir, arm + '.jsonl')}")


if __name__ == "__main__":
    main()
