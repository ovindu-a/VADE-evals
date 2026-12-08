"""CPU-only checks of saved entity-first evidence; no inference or new labels."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_suffix('.json')
prompts = json.loads((ROOT / 'results/mlp_lookup/flags_full/toptokens.json').read_text())['prompts']
result = {'lens': {}, 'head_ranks': {}, 'idefics': {}}
for mode in ['image', 'text']:
    rows = [r for r in prompts if r['mode'] == mode]
    layers = {}
    for layer in range(20, 29):
        names, values = [], []
        for r in rows:
            ranks = r['lens'][str(layer)]['ranks']
            names.append(next(v for k, v in ranks.items() if k.startswith('name0=')))
            values.append(next(v for k, v in ranks.items() if k.startswith(r['asked'] + '=')))
        layers[layer] = {'n': len(rows), 'name_median_rank': st.median(names),
                         'name_top20': sum(v <= 20 for v in names),
                         'asked_median_rank': st.median(values),
                         'asked_top20': sum(v <= 20 for v in values)}
    ordering = defaultdict(int)
    for r in rows:
        def onset(prefix):
            return next((int(l) for l, v in sorted(r['lens'].items(), key=lambda x: int(x[0]))
                         if next(rank for key, rank in v['ranks'].items() if key.startswith(prefix)) <= 20), None)
        name, value = onset('name0='), onset(r['asked'] + '=')
        key = 'both_absent' if name is None and value is None else 'name_absent' if name is None else 'value_absent' if value is None else 'name_before' if name < value else 'value_before' if value < name else 'same_layer'
        ordering[key] += 1
    result['lens'][mode] = {'layers': layers, 'english_first_token_onset_top20': dict(ordering)}

rows = [json.loads(l) for l in (ROOT / 'results/head_vocab_projection/flags/rows.jsonl').read_text().splitlines()]
groups = defaultdict(list)
for r in rows:
    groups[(r['head_set'], r['head'])].append(r)
for (group, head), rs in groups.items():
    result['head_ranks'].setdefault(group, {})[head] = {
        'n': len(rs), 'mean_entity_rank': st.mean(r['rec']['entity']['rank'] for r in rs)}

for path in (ROOT / 'results/x3_idefics3/severed').glob('flags*/rows.jsonl'):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row['arm']].append(row)
    result['idefics'][path.parent.name] = {}
    for arm in ['heads', 'heads+mlp[23-31]', 'heads+mlp[23-31]@other']:
        rows = groups[arm]
        metrics = {}
        for key in ['own_src_div', 'own_third_div', 'src_text', 'third_text']:
            vals = [r[key] for r in rows if r.get(key) is not None]
            if vals:
                metrics[key] = {'hits': sum(vals), 'n': len(vals), 'rate': st.mean(vals)}
        result['idefics'][path.parent.name][arm] = metrics
OUT.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
