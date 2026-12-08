"""R6a -- coarse-to-fine arrival: are swap_trace [other] answers geographically /
linguistically close to the SOURCE, beyond chance?

Inputs (the only two n=384 per-row swap_trace logs in the repo; flags, last_token, residual,
full source swap, layers 19-28):
  logs/adhoc_probes/flags_language_last_token_residual_n384_layers19-28.log
  logs/adhoc_probes/calling_code_last_token_residual_n384_layers19-28.log   (flags/calling_code)
Both logs carry ISO codes for base and source on every row header, so everything here is
recomputed from the logs + maps/*.json. No other attribute has a per-row swap_trace log.

For each layer in 21-24 and each [other] row (log tag, = neither gold by exact_match):
  * rows whose answer equals the model's own UNHOOKED answer (e.g. AR -> ' Spanish', label
    'Guarani') are split off as `own_base` -- they are the base answer, not a third answer;
  * the remaining `third` rows are parsed (language name / leading calling-code digits) and
    scored against the SOURCE and, for comparison, the BASE.
Null: permute the parsed answers across the analysed rows within the layer (10,000 perms,
seed 0) and recompute each rate; p = (1 + #null >= obs) / (1 + N), one-sided.
For calling codes a second, STRATIFIED null permutes only within rows that share the
source code's first digit -- the first digit is the ITU world zone (geographic by design),
and every L23/L24 [other] row is known to carry the source's first token (CLAUDE.md
swap_trace section), so the unstratified null alone would credit "region" to that digit.
"""
import ast
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REPO, load_map, pct, rel, write_out  # noqa: E402

LOGS = {
    "language": os.path.join(REPO, "logs", "adhoc_probes",
                             "flags_language_last_token_residual_n384_layers19-28.log"),
    "calling_code": os.path.join(REPO, "logs", "adhoc_probes",
                                 "calling_code_last_token_residual_n384_layers19-28.log"),
}
LAYERS = [21, 22, 23, 24]
N_PERM = 10000

ROW_RE = re.compile(r"^row (\d+): base=(\w+) \(gold=(.*)\) -> source=(\w+) \(gold=(.*)\)  template=(\S+)$")
UNHOOKED_RE = re.compile(r"^  unhooked: (.*?)(?:  \[(HIT|base|other)\])?$")
LAYER_RE = re.compile(r"^  L(\d+): (.*?)\s+\[(HIT|base|other)\]$")


def parse_log(path):
    rows, cur = [], None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            m = ROW_RE.match(line)
            if m:
                cur = {"i": int(m[1]), "base": m[2], "base_gold": ast.literal_eval(m[3]),
                       "source": m[4], "source_gold": ast.literal_eval(m[5]), "template": m[6],
                       "layers": {}}
                rows.append(cur)
                continue
            if cur is None:
                continue
            m = UNHOOKED_RE.match(line)
            if m:
                cur["unhooked"] = ast.literal_eval(m[1])
                cur["unhooked_tag"] = m[2]
                continue
            m = LAYER_RE.match(line)
            if m:
                cur["layers"][int(m[1])] = (ast.literal_eval(m[2]), m[3])
    return rows


countries = load_map("countries.json")["countries"]
languages = load_map("languages.json")["languages"]
ccmap = load_map("calling_codes.json")
codes, unassigned = ccmap["codes"], set(ccmap["unassigned"])

ALIASES = sorted(((a.casefold(), canon) for canon, d in languages.items() for a in d["aliases"]),
                 key=lambda x: -len(x[0]))


def parse_language(text):
    """-> canonical language of the EARLIEST language name in text (longest alias at a tie)."""
    t = text.casefold()
    best = None
    for alias, canon in ALIASES:
        m = re.search(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", t)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), canon)
    return best[1] if best else None


def parse_code(text):
    m = re.match(r"\s*\+?(\d+)", text)
    return m[1] if m else None


# where a language is spoken: every country in countries.json that lists it
LANG_HOME = defaultdict(set)
for iso, c in countries.items():
    for l in c["languages"]:
        LANG_HOME[l].add(iso)
missing_lang = sorted({l for c in countries.values() for l in c["languages"]} - set(languages))
assert not missing_lang, f"languages.json lacks {missing_lang}"


def lang_feats(emitted, ref_iso, ref_lang):
    """emitted, ref_lang: canonical language names; ref_iso: the reference country."""
    fe, fr = languages[emitted], languages[ref_lang]
    homes = LANG_HOME.get(emitted, set())
    c = countries[ref_iso]
    return {
        "same_family": fe["family"] == fr["family"],
        "same_branch": fe["family"] == fr["family"] and fe["branch"] == fr["branch"],
        "spoken_in_country": emitted in c["languages"],
        "same_subregion": any(countries[h]["subregion"] == c["subregion"] for h in homes),
        "same_region": any(countries[h]["region"] == c["region"] for h in homes),
    }


def code_feats(code, ref_iso):
    """code: emitted calling code (mapped); ref_iso: reference country."""
    e, c = countries[codes[code]], countries[ref_iso]
    fam = lambda cc: languages[cc["languages"][0]]["family"]
    return {
        "same_subregion": e["subregion"] == c["subregion"],
        "same_region": e["region"] == c["region"],
        "same_primary_language_family": fam(e) == fam(c),
        "shares_a_language": bool(set(e["languages"]) & set(c["languages"])),
    }


def permutation(items, feat_fn, ref, strata=None, seed=0):
    """items: list of (answer, ref_row). Shuffle answers (within strata if given)."""
    rng = random.Random(seed)
    memo = {}

    def F(a, i):
        if (a, i) not in memo:
            memo[(a, i)] = feat_fn(a, items[i][1])
        return memo[(a, i)]
    obs_vals = [F(a, i) for i, (a, _r) in enumerate(items)]
    keys = list(obs_vals[0].keys()) if obs_vals else []
    obs = {k: sum(v[k] for v in obs_vals) for k in keys}
    groups = defaultdict(list)
    for idx, (a, r) in enumerate(items):
        groups[strata(r) if strata else 0].append(idx)
    null_sum = {k: 0.0 for k in keys}
    ge = {k: 0 for k in keys}
    answers = [a for a, _ in items]
    for _ in range(N_PERM):
        perm = list(answers)
        for idxs in groups.values():
            sub = [answers[i] for i in idxs]
            rng.shuffle(sub)
            for i, a in zip(idxs, sub):
                perm[i] = a
        vals = [F(perm[i], i) for i in range(len(items))]
        for k in keys:
            s = sum(v[k] for v in vals)
            null_sum[k] += s
            ge[k] += s >= obs[k]
    n = len(items)
    return {k: {"obs_pct": pct(obs[k], n), "obs_k": obs[k], "null_mean_pct": pct(null_sum[k] / N_PERM, n),
                "p_one_sided": round((1 + ge[k]) / (1 + N_PERM), 4)} for k in keys}


def analyse_language(rows):
    out = {}
    for L in LAYERS:
        tags = Counter(r["layers"][L][1] for r in rows)
        other = [r for r in rows if r["layers"][L][1] == "other"]
        own_base, third, unparsed, src_hit, base_hit = [], [], [], [], []
        for r in other:
            text = r["layers"][L][0]
            em = parse_language(text)
            un = parse_language(r["unhooked"])
            if em is None:
                unparsed.append(text)
            elif em == parse_language(r["source_gold"]):
                src_hit.append(text)      # source language, missed by token exact_match (e.g. '**Spanish**')
            elif em == parse_language(r["base_gold"]):
                base_hit.append(text)
            elif em == un:
                own_base.append(r)        # the model's own unhooked answer (label disagreement)
            else:
                third.append((em, r))
        res = {"tags": dict(tags), "n_other": len(other), "n_source_language_format_miss": len(src_hit),
               "n_base_language_format_miss": len(base_hit), "n_own_base": len(own_base),
               "n_third": len(third), "unparsed": unparsed,
               "third_answers": Counter(f"{r['source']}({r['source_gold']})->{em}" for em, r in third).most_common()}
        if third:
            src = lambda em, r: lang_feats(em, r["source"], parse_language(r["source_gold"]))
            bas = lambda em, r: lang_feats(em, r["base"], parse_language(r["base_gold"]))
            res["vs_source"] = permutation(third, src, "source")
            res["vs_base"] = permutation(third, bas, "base")
            res["third_rows"] = [{"row": r["i"], "base": r["base"], "source": r["source"],
                                  "template": r["template"], "text": r["layers"][L][0], "emitted": em,
                                  "spoken_in_source": em in countries[r["source"]]["languages"],
                                  "next_layer": r["layers"][L + 1][0] if L + 1 in r["layers"] else None}
                                 for em, r in third]
            # Answers that are a language OF the source country (BY -> Russian, UG -> Swahili) are
            # arguably correct under the 'a language spoken/used' templates. Re-test without them.
            far = [(em, r) for em, r in third if em not in countries[r["source"]]["languages"]]
            res["n_third_not_spoken_in_source"] = len(far)
            res["n_distinct_sources_third"] = len({r["source"] for _, r in third})
            if far:
                res["vs_source_not_spoken_in_source"] = permutation(far, src, "source")
                res["n_distinct_sources_not_spoken"] = len({r["source"] for _, r in far})
        out[str(L)] = res
    return out


def analyse_calling_code(rows):
    out = {}
    for L in LAYERS:
        tags = Counter(r["layers"][L][1] for r in rows)
        other = [r for r in rows if r["layers"][L][1] == "other"]
        own_base, third, unmapped, src_hit, base_hit = [], [], Counter(), [], []
        for r in other:
            text = r["layers"][L][0]
            em = parse_code(text)
            un = parse_code(r["unhooked"])
            if em is not None and em == r["source_gold"]:
                src_hit.append(text)
            elif em is not None and em == r["base_gold"]:
                base_hit.append(text)
            elif em is not None and em == un:
                own_base.append(r)
            elif em is None or em not in codes:
                unmapped[em] += 1
            else:
                third.append((em, r))
        first_digit = lambda r: r["source_gold"][0]
        res = {"tags": dict(tags), "n_other": len(other), "n_source_code_format_miss": len(src_hit),
               "n_base_code_format_miss": len(base_hit), "n_own_base": len(own_base),
               "n_unmapped": sum(unmapped.values()), "unmapped_codes": dict(unmapped),
               "n_third": len(third),
               "first_digit_matches_source": sum(em[0] == r["source_gold"][0] for em, r in third),
               "first_digit_matches_base": sum(em[0] == r["base_gold"][0] for em, r in third),
               "top_third_answers": Counter(f"{r['source']}({r['source_gold']})->{em}({codes[em]})"
                                            for em, r in third).most_common(25)}
        if third:
            src = lambda em, r: code_feats(em, r["source"])
            bas = lambda em, r: code_feats(em, r["base"])
            res["vs_source"] = permutation(third, src, "source")
            res["vs_source_stratified_by_source_first_digit"] = permutation(third, src, "source", strata=first_digit)
            res["vs_base"] = permutation(third, bas, "base")
            # the strictest view: only rows whose answer shares the source's first digit,
            # null = other answers that also share it
            same_d = [(em, r) for em, r in third if em[0] == r["source_gold"][0]]
            res["n_third_same_first_digit"] = len(same_d)
            if same_d:
                res["vs_source_same_first_digit_rows"] = permutation(same_d, src, "source", strata=first_digit)
        out[str(L)] = res
    return out


def main():
    lang_rows = parse_log(LOGS["language"])
    cc_rows = parse_log(LOGS["calling_code"])
    for name, rows in (("language", lang_rows), ("calling_code", cc_rows)):
        assert len(rows) == 384, (name, len(rows))
        assert all(set(r["layers"]) == set(range(19, 29)) for r in rows), name
        for iso in {r["base"] for r in rows} | {r["source"] for r in rows}:
            assert iso in countries, iso
    # cross-check tag counts against the language log's own JSON summary
    import json
    js = json.load(open(LOGS["language"].replace(".log", ".json")))
    for L in LAYERS:
        c = Counter(r["layers"][L][1] for r in lang_rows)
        assert c["HIT"] == js["per_layer"][str(L)]["HIT"] and c["other"] == js["per_layer"][str(L)]["other"], L
    out = {"inputs": {k: rel(v) for k, v in LOGS.items()}, "layers": LAYERS, "n_perm": N_PERM,
           "n_rows": 384,
           "language": analyse_language(lang_rows), "calling_code": analyse_calling_code(cc_rows)}
    write_out("r6a_swap_trace_geography.json", out)
    for attr in ("language", "calling_code"):
        for L in LAYERS:
            r = out[attr][str(L)]
            line = f"{attr} L{L}: other={r['n_other']} own_base={r['n_own_base']} third={r['n_third']}"
            if "vs_source" in r:
                line += "  " + ", ".join(f"{k} {v['obs_pct']} (null {v['null_mean_pct']}, p={v['p_one_sided']})"
                                        for k, v in r["vs_source"].items())
            print(line)


if __name__ == "__main__":
    main()
