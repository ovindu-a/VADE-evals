"""Offline tests for the PAPER_TODO §10b code changes (R9, R11, R13, R14, R15).

Tiny random Qwen2.5-VL (test_head_followups.tiny) for the hook paths, pure Python for the
rest; the real tokenizer / VADE data tests skip when those are not present.
"""
import json
import os
from types import SimpleNamespace

import pytest
import torch

from test_head_followups import tiny                                    # noqa: F401
from methods import circuit_common as cc
from methods import readout_jacobian as rj
from methods import route_knockout as rk
from methods import text_entity_contrast as tec
from methods.head_token_ablation import AttentionEdges


def wrapped(tiny):
    runner, batch = tiny
    return cc.Model.wrap(runner.adapter, runner.model, None), runner, batch


# ---------------------------------------------------------------------------
# R13: head-restricted EdgeKnockout
# ---------------------------------------------------------------------------

def test_head_restricted_knockout_matches_attention_edges_reference(tiny):
    m, runner, batch = wrapped(tiny)
    ids, extra = batch["base_input_ids"], batch["base_extra"]
    mask = torch.ones_like(ids)
    T = ids.shape[1]
    heads = [(1, 0), (1, 3), (2, 2)]
    for renorm in (False, True):
        removals = {h: [1] for h in heads}
        with AttentionEdges(runner, heads, T, removals=removals, renormalize=renorm):
            ref = m.forward(ids, mask, extra, output_attentions=True).logits[:, -1]
        with rk.EdgeKnockout(m, [1, 2], [T - 1], [1], renormalize=renorm, check=True, heads=heads) as ko:
            got = m.forward(ids, mask, extra, output_attentions=True).logits[:, -1]
        assert ko.calls == 2
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_all_heads_restriction_equals_unrestricted_and_other_blocks_are_noop(tiny):
    m, _, batch = wrapped(tiny)
    ids, extra = batch["base_input_ids"], batch["base_extra"]
    mask = torch.ones_like(ids)
    T = ids.shape[1]
    clean = m.forward(ids, mask, extra).logits[:, -1]
    with rk.EdgeKnockout(m, [1, 2], [T - 1], [1]):
        every = m.forward(ids, mask, extra, output_attentions=True).logits[:, -1]
    with rk.EdgeKnockout(m, [1, 2], [T - 1], [1], heads=[(b, h) for b in (1, 2) for h in range(4)]):
        listed = m.forward(ids, mask, extra, output_attentions=True).logits[:, -1]
    torch.testing.assert_close(listed, every, atol=1e-6, rtol=1e-6)
    with rk.EdgeKnockout(m, [1, 2], [T - 1], [1], heads=[(1, 0)]):
        one = m.forward(ids, mask, extra, output_attentions=True).logits[:, -1]
    assert (one - clean).abs().max() > 1e-6 and (one - every).abs().max() > 1e-6
    # A head outside the part's blocks restricts that part to nothing: exact no-op.
    with rk.EdgeKnockout.union(m, [([1, 2], [T - 1], [1], [(3, 0)])]) as ko:
        same = m.forward(ids, mask, extra, output_attentions=True).logits[:, -1]
    assert ko.blocks == []
    torch.testing.assert_close(same, clean, atol=1e-6, rtol=1e-6)


def test_ko_parsing_with_heads_keeps_three_tuples():
    name, parts = rk.parse_ko_parts("mro=readout:21-23#movers", 28)
    assert name == "mro" and len(parts) == 1 and len(parts[0]) == 3
    q, bl, g = parts[0]
    assert (q, bl) == ("readout", [21, 22, 23])
    base, heads = rk.split_group(g)
    assert base == "image" and heads == sorted(cc.parse_heads(cc.MOVERS))
    _, parts = rk.parse_ko_parts("x=readout:21-23@object#23.4,21.1+question:0-27", 28)
    assert rk.split_group(parts[0][2]) == ("object", [(21, 1), (23, 4)])
    assert parts[1] == ("question", list(range(28)), "image")
    assert rk.parse_ko_parts("x=readout:21-23", 28) == ("x", [("readout", [21, 22, 23], "image")])
    with pytest.raises(AssertionError, match="outside the part's blocks"):
        rk.parse_ko_parts("x=readout:22-23#21.1")
    with pytest.raises(AssertionError, match="parse_ko_parts"):
        rk.parse_ko("x=readout:21-23#movers")
    # A restricted readout part still clashes with an install in its blocks.
    kos = [rk.parse_ko_parts("m=readout:21-23#movers")]
    assert rk.install_clashes(kos, [(22, 13)]) == [("m", [22])]


# ---------------------------------------------------------------------------
# R11: own-answer divergence-point candidates
# ---------------------------------------------------------------------------

def test_answer_core_cuts_at_clause_breaks_and_stops():
    text = {1: " the", 2: " United", 3: " States", 4: ".", 5: ",", 9: "<eos>"}
    dec = lambda ids: "".join(text[i] for i in ids)  # noqa: E731
    assert rj.answer_core([1, 2, 3, 4, 7], dec) == (1, 2, 3)
    assert rj.answer_core([1, 2, 9, 3], dec, stop_ids={9}) == (1, 2)
    assert rj.answer_core([5, 1], dec) == ()


def test_divergence_points_force_the_shared_prefix():
    THE, UNITED, STATES, KINGDOM, FRANCE, A, ACTOR, AN, ARTIST = range(1, 10)
    own = {"us": (THE, UNITED, STATES), "uk": (THE, UNITED, KINGDOM), "fr": (FRANCE,),
           "us2": (THE, UNITED, STATES), "none": ()}
    div = rj.divergence_points(own)
    assert div["us"] == ((THE, UNITED), [STATES, KINGDOM], STATES)
    assert div["us2"] == div["us"]                            # same value, same readout
    assert div["uk"] == ((THE, UNITED), [STATES, KINGDOM], KINGDOM)
    assert div["fr"] == ((), [THE, FRANCE], FRANCE)           # first token already unique
    assert "none" not in div
    # Collisions are impossible: every readout's own token is among its candidates, and two
    # items with DIFFERENT values never share (prefix, own token).
    seen = {}
    for k, (pre, cands, tok) in div.items():
        assert tok in cands and len(cands) >= 2
        assert seen.setdefault((pre, tok), own[k]) == own[k]
    # An answer that is a prefix of another value has no token of its own there.
    div = rj.divergence_points({"a": (A,), "b": (A, ACTOR), "c": (AN, ARTIST)})
    assert "a" not in div and "b" not in div                 # b's only rival at depth 1 ends there
    assert div.get("c") == ((), [A, AN], AN)


def test_unit_readout_label_mode_is_the_old_behaviour():
    cands = {("lang", "t1"): ([5, 7], {"FR": 5})}
    assert rj.unit_readout(cands, "lang", "t1", "FR") == ((), [5, 7], 5)
    assert rj.unit_readout(cands, "lang", "t1", "XX") == ((), [5, 7], None)
    own = {("lang", "t1"): {"FR": ((1,), [5, 7], 5)}}
    assert rj.unit_readout(own, "lang", "t1", "FR") == ((1,), [5, 7], 5)
    assert rj.unit_readout(own, "lang", "t1", "XX") is None


# ---------------------------------------------------------------------------
# R9: object-only image site and the `other` freeze value
# ---------------------------------------------------------------------------

def test_other_donors_pick_a_third_entity():
    chunk = [{"base": "A", "source": "B"}, {"base": "B", "source": "C"}, {"base": "C", "source": "A"},
             {"base": "D", "source": "A"}]
    perm, ok = tec.other_donors(chunk)
    for i, (j, good) in enumerate(zip(perm, ok)):
        assert good and chunk[j]["base"] not in (chunk[i]["base"], chunk[i]["source"])
    perm, ok = tec.other_donors([{"base": "A", "source": "B"}, {"base": "B", "source": "A"}])
    assert ok == [False, False] and perm == [0, 1]           # no third entity in the batch
    # A third entity that shares the base's ANSWER is not a valid donor (it would write the base value).
    chunk = [{"base": "ES", "source": "FR", "base_label": "Spanish", "source_label": "French"},
             {"base": "MX", "source": "FR", "base_label": "spanish ", "source_label": "French"},
             {"base": "DE", "source": "ES", "base_label": "German", "source_label": "Spanish"}]
    perm, ok = tec.other_donors(chunk)
    assert perm[0] == 2 and ok[0]                            # skips MX (Spanish) for DE
    assert not ok[2] and perm[2] == 2                        # ES is its source, MX answers its source's value


def test_build_side_object_site_selects_object_columns():
    ids = torch.tensor([7, 1] + [2] * 6 + [3, 9, 9])          # 6 image tokens at columns 2..7
    m = SimpleNamespace(image_prompt=lambda d, item, a: (ids, {}), image_id=2, pad_id=0)
    rows = [{"base": "X", "source": "Y", "attribute": "capital", "prefix": [5]}] * 2
    items = {"X": {}, "Y": {}}
    every = tec.build_side(m, "image", None, items, rows, "base")
    assert every["entity"][0].tolist() == list(range(2, 8))
    obj = tec.build_side(m, "image", None, items, rows, "base", image_index=(6, [1, 4]))
    assert obj["entity"].tolist() == [[3, 6], [3, 6]]
    with pytest.raises(AssertionError, match="object geometry"):
        tec.build_side(m, "image", None, items, rows, "base", image_index=(144, [1]))


VADE = os.environ.get("VADE_ROOT") or cc.DEFAULT_VADE_ROOT


@pytest.mark.skipif(not os.path.isdir(os.path.join(VADE, "data", "flags")), reason="VADE data not present")
def test_image_entity_index_sizes():
    assert tec.image_entity_index(os.path.join(VADE, "data", "flags"), "image") is None
    for entity, n_obj, n_ring in (("flags", 8, 24), ("brands", 8, 24), ("celebrities", 16, 36)):
        d = os.path.join(VADE, "data", entity)
        n, obj = tec.image_entity_index(d, "object")
        _, ring = tec.image_entity_index(d, "ring1")
        assert (len(obj), len(ring)) == (n_obj, n_ring) and set(obj) < set(ring) and max(ring) < n


def test_parse_blocks():
    assert tec.parse_blocks("23-26") == [23, 24, 25, 26]
    assert tec.parse_blocks("23,25") == [23, 25]


# ---------------------------------------------------------------------------
# R15: cross-modal MLP install mechanics (a donor's values through the freeze hooks)
# ---------------------------------------------------------------------------

def test_mlp_install_from_own_run_is_noop_and_live_from_another(tiny):
    m, _, batch = wrapped(tiny)
    ids, src = batch["base_input_ids"], batch["source_input_ids"]
    T = ids.shape[1]
    side = {"ids": ids, "mask": torch.ones_like(ids), "extra": batch["base_extra"],
            "readout": torch.tensor([[T - 2, T - 1]])}
    other = dict(side, ids=src, extra=batch["source_extra"])
    clean = m.forward(ids, side["mask"], side["extra"]).logits[:, -1]
    own = tec.mlp_capture(m, side, "readout", [2, 3])
    got = m.forward(ids, side["mask"], side["extra"],
                    hooks=tec.mlp_freeze_hooks(m, side, "readout", [2, 3], own)).logits[:, -1]
    torch.testing.assert_close(got, clean, atol=1e-6, rtol=1e-6)
    donor = tec.mlp_capture(m, other, "readout", [2, 3])      # different image -> different values
    assert any((donor[b] - own[b]).abs().max() > 0 for b in (2, 3))
    moved = m.forward(ids, side["mask"], side["extra"],
                      hooks=tec.mlp_freeze_hooks(m, side, "readout", [2, 3], donor)).logits[:, -1]
    assert (moved - clean).abs().max() > 0


# ---------------------------------------------------------------------------
# R14: name-first text prompt
# ---------------------------------------------------------------------------

def test_text_question_orders():
    d = cc.text_question("capital", "France")
    assert d == cc.text_question("capital", "France", "default")
    f = cc.text_question("capital", "France", "name_first")
    assert f.startswith("The country is France. For the country named,")
    assert f.endswith("Report the capital of this country.")
    assert sorted(d.replace("The country is France. ", "")) == sorted(f.replace("The country is France. ", ""))
    with pytest.raises(AssertionError):
        cc.text_question("capital", "France", "sideways")
    b = cc.text_question("hq_country", "Apple Inc.", "name_first")
    assert b.startswith("The brand is Apple Inc. For the brand named")


def test_name_first_text_prompt_name_columns_with_real_tokenizer():
    try:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(cc.MODEL_ID, local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5-VL processor not cached locally")
    m = cc.Model.__new__(cc.Model)
    m.processor = proc
    for order in cc.TEXT_ORDERS:
        m.text_order = order
        for name in ("France", "Bosnia and Herzegovina"):
            ids, cols = m.text_prompt(name, "capital")
            assert proc.tokenizer.decode(ids[cols]).strip() == name
            if order == "name_first":
                instr = proc.tokenizer.decode(ids).index("For the country named")
                assert proc.tokenizer.decode(ids[:cols[-1] + 1]).__len__() < instr


# ---------------------------------------------------------------------------
# R15 router half: circuit_compose --question_donor text
# ---------------------------------------------------------------------------

def test_compose_left_padded_donor_capture_matches_unpadded(tiny):
    """A text question donor is left-packed; its capture at its own last column must equal the
    unpadded run's (so padding cannot leak into the installed router values)."""
    from methods import circuit_compose as comp
    runner, batch = tiny
    m = cc.Model.wrap(runner.adapter, runner.model, None)
    ids = batch["base_input_ids"][:1]
    T = ids.shape[1]
    text = ids[:, -3:]                                       # the prompt's text-only tail
    assert not (text == runner.model.config.image_token_id).any()
    ref = comp.capture_o_proj_inputs(m, text, {}, [1, 2], text.shape[1] - 1)
    pad = torch.full((1, 3), 0, dtype=torch.long)
    padded = torch.cat([pad, text], 1)
    mask = torch.cat([torch.zeros_like(pad), torch.ones_like(text)], 1)
    got = comp.capture_o_proj_inputs(m, padded, {}, [1, 2], padded.shape[1] - 1, mask)
    for b in (1, 2):
        torch.testing.assert_close(got[b], ref[b], atol=1e-4, rtol=1e-4)
    assert T > 3


def test_compose_question_donor_flag_and_config_default():
    from methods import circuit_compose as comp
    import inspect
    assert "question_donor" in inspect.signature(comp.build_prompts).parameters
    assert inspect.signature(comp.build_prompts).parameters["question_donor"].default == "image"


def test_router_heads_dla_rank(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"phase1_ranked": [[19, 1], [20, 2], [21, 3]],
                             "phase1": [{"block": 19, "head": 1, "delta_dla": 0.1},
                                        {"block": 20, "head": 2, "delta_dla": -0.9},
                                        {"block": 21, "head": 3, "delta_dla": 0.5}]}))
    assert cc.router_heads(str(p), 2) == [(19, 1), (20, 2)]                       # default unchanged
    assert cc.router_heads(str(p), 2, rank_by="delta_dla") == [(20, 2), (21, 3)]  # |dla| order
    assert cc.router_heads(str(p), 1, exclude=[(20, 2)], rank_by="delta_dla") == [(21, 3)]


# ---------------------------------------------------------------------------
# X28 fix: per-condition own golds (Idefics3 answers images lowercase, text capitalised)
# ---------------------------------------------------------------------------

def test_condition_rows_join_keeps_each_conditions_tokens():
    img = [{"row_index": 0, "base": "LU", "source": "FR", "attribute": "language", "prefix": [], "base_tok": 1,
            "src_tok": 2, "base_label": "Luxembourgish", "source_label": "French"},
           {"row_index": 1, "base": "DE", "source": "FR", "attribute": "language", "prefix": [9], "base_tok": 3,
            "src_tok": 4, "base_label": "German", "source_label": "French"},
           {"row_index": 2, "base": "IT", "source": "FR", "attribute": "language", "prefix": [], "base_tok": 5,
            "src_tok": 6, "base_label": "Italian", "source_label": "French"}]
    txt = [{"base": "LU", "source": "FR", "attribute": "language", "prefix": [], "base_tok": 11, "src_tok": 12},
           {"base": "DE", "source": "FR", "attribute": "language", "prefix": [], "base_tok": 13, "src_tok": 14}]
    rows, dropped = tec.condition_rows(img, txt)
    assert dropped == 2                                   # DE: prefix lengths differ; IT: no text row
    assert [r["row_index"] for r in rows] == [0] and rows[0]["base_tok"] == 1
    assert rows[0]["text"] == {"prefix": [], "base_tok": 11, "src_tok": 12}
    t = tec.for_cond(rows, "text")[0]
    assert (t["base_tok"], t["src_tok"]) == (11, 12) and t["base"] == "LU"
    assert (t["src_alt"], t["base_alt"]) == ([2], [1])
    i = tec.for_cond(rows, "image")[0]
    assert (i["base_tok"], i["src_tok"], i["src_alt"], i["base_alt"]) == (1, 2, [12], [11])
    plain = [{"prefix": [], "base_tok": 1, "src_tok": 2}]
    assert tec.for_cond(plain, "text") is plain          # rows without text golds: untouched


def test_build_side_uses_text_condition_prefix():
    m = SimpleNamespace(text_prompt=lambda name, a: (torch.tensor([7, 8, 9]), [1]), pad_id=0, image_id=2)
    rows = [{"base": "X", "source": "Y", "attribute": "capital", "prefix": [5], "text": {"prefix": [6]}}]
    side = tec.build_side(m, "text", None, {"X": {"name": "x"}, "Y": {"name": "y"}}, rows, "base")
    assert side["ids"][0].tolist() == [7, 8, 9, 6]


def test_readout_metrics_alt_tokens_count_as_hits():
    from methods.circuit_common import readout_metrics
    logits = torch.zeros(3, 20)
    logits[0, 12] = 5; logits[1, 11] = 5; logits[2, 7] = 5
    rows = [{"src_tok": 2, "base_tok": 1, "src_alt": [12], "base_alt": [11]}] * 3
    m = readout_metrics(logits, rows)
    assert [(x["src_hit"], x["base_hit"], x["pick"]) for x in m] == [(True, False, 12), (False, True, 11),
                                                                     (False, False, 7)]
    plain = readout_metrics(logits, [{"src_tok": 12, "base_tok": 1}])
    assert plain == [{"src_hit": True, "base_hit": False, "ld": 5.0}]     # no alts: unchanged record


def test_for_cond_alt_never_crosses_roles():
    rows = [{"base": "A", "source": "B", "attribute": "x", "prefix": [], "base_tok": 1, "src_tok": 2,
             "text": {"prefix": [], "base_tok": 2, "src_tok": 3}}]
    i = tec.for_cond(rows, "image")[0]
    assert i["base_alt"] == [] and i["src_alt"] == [3]   # text base_tok 2 is image's src_tok: not a base alt
