"""R7 -- first-token collision pre-check for R11 (X14 refit with own-answer candidates).

Replicates methods/readout_jacobian.py `candidates()` exactly, without torch or the model:
for every (attribute, template) of the entity's prompt_templates.json and every item in
ground_truth.json, candidate = derive_gold_token_ids(tokenizer, prefill, str(label))[0], where
derive_gold_token_ids (methods/common/targets.py) tokenizes prefill and prefill + sep + label
(sep = '' if the prefill ends with '+', else ' ') and keeps the suffix. The candidate SET is the
sorted set of those first tokens. Tokenizer: the cached Qwen2.5-VL-7B tokenizer.json, loaded
with `tokenizers` (offline; same files the HF fast tokenizer uses; add_special_tokens=False).

Own answers = the model's unhooked generations on VADE templates, keyed (item, attribute,
template) through the VADE test tuples (base item, queried attribute, template_id):
  celebrities  results/x11_hold_checks/full/raw/x14_celebrities_mlp/clean.jsonl   (X14's own clean arm)
  brands       results/paper/x2_swap_brands/clean.jsonl                            (X2 clean arm)
  flags        results/readout_jacobian/flags/clean.jsonl                          (E3's own clean arm;
               R10's clean.jsonl was not used: the run was killed before any language row)
Own candidate token = first token of tokenize(prefill + generated)[len(prefill):] (the
generation already carries its leading space). The x12 rows were NOT used: they are on the
controlled 'Answer:' prompts, not VADE templates.

A COLLISION = one first token shared by items whose answers differ (normalized: casefold,
whitespace, trailing punctuation stripped, as head_cross.norm_answer). Pair-level: among the
test CAUSE tuples (base, source, template) whose answers differ, the share whose candidate
first tokens are identical -- these pairs are invisible to a first-token readout.
Divergence-point proposal (what head_severed --gold own does): for each pair, teacher-force
the shared own-answer token prefix and compare the first DIFFERING tokens; collisions are then
0 by construction, and the cost is reported as the distribution of the divergence depth d.
"""
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import QWEN_TOKENIZER, REPO, VADE, read_jsonl, rel, write_out  # noqa: E402

from tokenizers import Tokenizer  # noqa: E402

TOK = Tokenizer.from_file(QWEN_TOKENIZER)
SPECS = {
    "celebrities": {"attrs": ["nationality", "native_language", "occupation"], "collection": "people",
                    "clean": "results/x11_hold_checks/full/raw/x14_celebrities_mlp/clean.jsonl"},
    "brands": {"attrs": ["hq_country"], "collection": "brands",
               "clean": "results/paper/x2_swap_brands/clean.jsonl"},
    "flags": {"attrs": ["language", "capital", "currency", "calling_code"], "collection": "countries",
              "clean": "results/readout_jacobian/flags/clean.jsonl"},
}


def enc(text):
    return TOK.encode(text, add_special_tokens=False).ids


def derive_gold_token_ids(prefill, target_text):  # == methods/common/targets.py
    sep = "" if prefill.endswith("+") else " "
    ids_prefill = enc(prefill)
    ids_with = enc(prefill + sep + target_text)
    assert ids_with[:len(ids_prefill)] == ids_prefill, "prefill retokenized differently"
    return ids_with[len(ids_prefill):]


def own_token_ids(prefill, generated):
    ids_prefill = enc(prefill)
    ids_with = enc(prefill + generated)
    if ids_with[:len(ids_prefill)] != ids_prefill:
        return None
    return ids_with[len(ids_prefill):]


def norm(text):  # == methods/head_cross.py norm_answer
    return re.sub(r"\s+", " ", str(text)).strip().casefold().rstrip(" .,;:!")


def own_core(generated):
    """The answer phrase only: cut at the first sentence/clause break (', which ...', '. This ...')."""
    t = re.split(r"[,.;(\n]|\s-\s", generated.strip(), maxsplit=1)[0]
    return norm(t.replace("*", ""))


def tokstr(i):
    return TOK.id_to_token(i)


def collisions(item_tok, item_val):
    """item_tok: {item: token}, item_val: {item: normalized value}."""
    by_tok = defaultdict(set)
    items_by_tok = defaultdict(list)
    for k, t in item_tok.items():
        by_tok[t].add(item_val[k])
        items_by_tok[t].append(k)
    coll = {t: v for t, v in by_tok.items() if len(v) > 1}
    return {
        "n_items": len(item_tok),
        "n_distinct_values": len(set(item_val[k] for k in item_tok)),
        "n_distinct_first_tokens": len(by_tok),
        "n_colliding_tokens": len(coll),
        "n_items_on_colliding_tokens": sum(len(items_by_tok[t]) for t in coll),
        "n_values_on_colliding_tokens": sum(len(v) for v in coll.values()),
        "colliding_tokens": sorted(
            [{"token": tokstr(t), "n_items": len(items_by_tok[t]), "n_values": len(v),
              "values": sorted(v)[:8]} for t, v in coll.items()], key=lambda x: -x["n_items"]),
    }


def pair_stats(pairs, tok_of, val_of):
    """pairs: list of (base, source); share of value-differing pairs whose tokens are equal."""
    diff = [(b, s) for b, s in pairs if b in tok_of and s in tok_of and val_of[b] != val_of[s]]
    same_tok = [(b, s) for b, s in diff if tok_of[b] == tok_of[s]]
    return {"n_pairs_values_differ": len(diff), "n_pairs_same_first_token": len(same_tok),
            "pct_pairs_same_first_token": round(100 * len(same_tok) / len(diff), 1) if diff else None}


def analyse(entity, spec):
    import json
    gt = json.load(open(os.path.join(VADE, "data", entity, "ground_truth.json")))
    items = gt[spec["collection"]]
    templates = json.load(open(os.path.join(VADE, "data", entity, "prompt_templates.json")))
    tuples = {}
    cause_pairs = defaultdict(list)
    for a in gt["attributes"]:
        p = os.path.join(VADE, "data", entity, "tuples", a, "test.jsonl")
        for r in read_jsonl(p):
            tuples[(a, r["row_index"])] = r
            if r["queried"] == r["target_attribute"]:
                cause_pairs[(a, r["template_id"])].append((r["base"], r["source"]))
    own = defaultdict(Counter)  # (item, queried, template) -> Counter(generated)
    n_clean = 0
    for p in read_jsonl(os.path.join(REPO, spec["clean"])):
        t = tuples[(p["attribute"], p["row_index"])]
        own[(t["base"], t["queried"], t["template_id"])][p["generated_text"]] += 1
        n_clean += 1
    out = {"clean_file": spec["clean"], "n_clean_rows": n_clean, "n_items_total": len(items), "by_attr": {}}
    for a in spec["attrs"]:
        per_t = {}
        for t in sorted(templates[a], key=lambda x: x["template_id"]):
            tid, prefill = t["template_id"], t["prefill"]
            # (a) readout_jacobian.candidates(): stored labels, ALL items
            lab_tok, lab_val = {}, {}
            for k, it in items.items():
                if it.get(a) in (None, ""):
                    continue
                toks = derive_gold_token_ids(prefill, str(it[a]))
                if toks:
                    lab_tok[k], lab_val[k] = toks[0], norm(it[a])
            # (b) own answers
            own_tok, own_val, own_seq, own_ctok, n_unstable, n_retok_fail = {}, {}, {}, {}, 0, 0
            for k in items:
                c = own.get((k, a, tid))
                if not c:
                    continue
                gen, cnt = c.most_common(1)[0]
                n_unstable += len(c) > 1
                ids = own_token_ids(prefill, gen)
                if not ids:
                    n_retok_fail += 1
                    continue
                own_tok[k], own_val[k], own_seq[k] = ids[0], own_core(gen), ids
                # first CONTENT token: skip a leading article / markdown token
                j = 0
                while j < len(ids) - 1 and tokstr(ids[j]).replace("Ġ", "").strip().lower() in ("the", "a", "an", "**", "*", ""):
                    j += 1
                own_ctok[k] = ids[j]
            lab_on_own_items = {k: lab_tok[k] for k in own_tok if k in lab_tok}
            pairs = cause_pairs[(a, tid)]
            # divergence point over cause pairs, own answers
            depth = Counter()
            same_answer = 0
            for b, s in pairs:
                if b not in own_seq or s not in own_seq:
                    depth["missing_own"] += 1
                    continue
                if own_val[b] == own_val[s]:
                    same_answer += 1
                    continue
                sb, ss = own_seq[b], own_seq[s]
                d = next((i for i in range(min(len(sb), len(ss))) if sb[i] != ss[i]), None)
                depth["no_divergence_within_shorter" if d is None else (str(d) if d < 3 else ">=3")] += 1
            per_t[tid] = {
                "prefill": prefill,
                "stored_label_all_items": collisions(lab_tok, lab_val),
                "stored_label_items_with_own": collisions(lab_on_own_items, {k: lab_val[k] for k in lab_on_own_items}),
                "own_first_token": collisions(own_tok, own_val),
                "own_first_content_token": collisions(own_ctok, own_val),
                "pairs_stored_label": pair_stats(pairs, lab_tok, lab_val),
                "pairs_own_first_token": pair_stats(pairs, own_tok, own_val),
                "pairs_own_first_content_token": pair_stats(pairs, own_ctok, own_val),
                "divergence_point": {"n_cause_pairs": len(pairs), "same_own_answer": same_answer,
                                     "depth": dict(depth)},
                # does readout_jacobian's stored-label candidate equal the token the model actually
                # emits first? (the run.log's 'clean first-token accuracy among candidates')
                "stored_candidate_is_own_first_token": {
                    "n": len(lab_on_own_items),
                    "k": sum(lab_on_own_items[k] == own_tok[k] for k in lab_on_own_items),
                    "pct": round(100 * sum(lab_on_own_items[k] == own_tok[k] for k in lab_on_own_items)
                                 / len(lab_on_own_items), 1) if lab_on_own_items else None},
                "own_coverage": {"n_items_with_own": len(own_tok), "n_items_unstable_generation": n_unstable,
                                 "n_retokenization_fail": n_retok_fail},
            }
        out["by_attr"][a] = per_t
    return out


def main():
    out = {"tokenizer": QWEN_TOKENIZER.replace(os.path.expanduser("~"), "~"), "entities": {}}
    for ent, spec in SPECS.items():
        out["entities"][ent] = analyse(ent, spec)
    write_out("r7_first_token_collisions.json", out)
    for ent, e in out["entities"].items():
        for a, per_t in e["by_attr"].items():
            for tid, r in per_t.items():
                s, o, oc = r["stored_label_all_items"], r["own_first_token"], r["own_first_content_token"]
                print(f"{ent}/{tid}: stored items {s['n_items']} vals {s['n_distinct_values']} toks {s['n_distinct_first_tokens']}"
                      f" coll {s['n_colliding_tokens']} ({s['n_items_on_colliding_tokens']} items) pairs {r['pairs_stored_label']['pct_pairs_same_first_token']}%"
                      f" | own items {o['n_items']} vals {o['n_distinct_values']} toks {o['n_distinct_first_tokens']} coll {o['n_colliding_tokens']}"
                      f" ({o['n_items_on_colliding_tokens']}) pairs {r['pairs_own_first_token']['pct_pairs_same_first_token']}%"
                      f" | content coll {oc['n_colliding_tokens']} pairs {r['pairs_own_first_content_token']['pct_pairs_same_first_token']}%"
                      f" | div {r['divergence_point']}")


if __name__ == "__main__":
    main()
