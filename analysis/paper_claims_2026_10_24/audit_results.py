"""CPU-only audit of saved results. Run from any directory; no model inference."""
import collections, hashlib, importlib.util, json, random, sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
VADE = ROOT.parent / 'VADE'
spec = importlib.util.spec_from_file_location('vade_score', VADE / 'eval/score.py')
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
def read(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def ci(rows, cluster, value, seed=42):
    groups = collections.defaultdict(list)
    for r in rows: groups[r[cluster]].append(float(value(r)))
    gs = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(seed); draws=[]
    for _ in range(2000):
        chosen=rng.choices(gs,k=len(gs)); draws.append(sum(s for s,n in chosen)/sum(n for s,n in chosen))
    draws.sort()
    return {'clusters':len(gs),'ci95_pct':[100*draws[49],100*draws[1949]]}
result={'scope':'Saved local outputs only; no new model runs. Cluster intervals resample one entity role at a time, not a two-way dependence correction.','rescored':{}}
attrs=['capital','currency','language','calling_code']
tuples=score.load_tuples(str(VADE/'data/flags/tuples'),attrs,'test')
paths=[]
for folder,arms in [
 ('results/head_swap_vade/flags',['heads_common10','full_image','random_heads_common10']),
 ('results/tier3/head_swap_vade_heldout',['heads_heldout','random_heads_heldout']),
 ('results/readout_jacobian/flags',['readout','isolated','full','random']),
 ('results/readout_jacobian/flags__mlp_hidden_b23-26',['readout','isolated','full','random']),
]:
    paths += [ROOT/folder/(arm+'.jsonl') for arm in arms]
paths += list((ROOT/'results/tier3/dbm_identity').glob('*/layer16_predictions_test.jsonl'))
for p in paths:
    lines=read(p);preds={(r['attribute'],r['row_index']):r['generated_text'] for r in lines}
    records,missing=score.score(tuples,preds)
    item={'rows':len(lines),'unique_predictions':len(preds),'matched_tuples':len(records),'unknown_keys':len(set(preds)-set(tuples)), 'scored':{}}
    for attr,(qs,overall) in score.summarize(records).items():
        rr=[r for r in records if r['target_attribute']==attr]
        cause=[dict(r,**{k:tuples[(attr,r['row_index'])][k] for k in ['base','source']}) for r in rr if r['queried']==attr]
        iso=[r for r in rr if r['queried']!=attr]
        byq=collections.defaultdict(list)
        for r in iso: byq[r['queried']].append(r)
        item['scored'][attr]={'official':overall,'by_queried':qs,
          'cause_n':len(cause),'cause_bases':len({r['base'] for r in cause}),'cause_sources':len({r['source'] for r in cause}),
          'iso_same_label_n':sum(score.normalize(r['base_label'])==score.normalize(r['source_label']) for r in iso),
          'iso_both_match_n':sum(r['matches_base'] and r['matches_source'] for r in iso),
          'non_target_source_exclusive_macro_pct':100*sum(sum(r['matches_source'] and not r['matches_base'] for r in v)/len(v) for v in byq.values())/len(byq) if byq else None,
          'non_target_source_macro_pct':100*sum(sum(r['matches_source'] for r in v)/len(v) for v in byq.values())/len(byq) if byq else None}
        if cause and 'heads_heldout.jsonl'==p.name:
            item['scored'][attr]['base_bootstrap']=ci(cause,'base',lambda r:r['matches_source'])
            item['scored'][attr]['source_bootstrap']=ci(cause,'source',lambda r:r['matches_source'])
    result['rescored'][str(p.relative_to(ROOT))]=item
# Independent raw-row aggregation of the cross-modal divergent-token experiment.
rr=read(ROOT/'results/text_entity_contrast/flags_crossmodal/crossmodal_rows.jsonl')
result['crossmodal']={}
for cond in ['image','text']:
    rows=[r for r in rr if r['cond']==cond]
    eligible={r['row_index'] for r in rows if r['arm']=='clean' and r['base_hit']} & {r['row_index'] for r in rows if r['arm']=='source_clean' and r['src_hit']}
    arms={}
    for arm in sorted({r['arm'] for r in rows}):
        ar=[r for r in rows if r['arm']==arm and r['row_index'] in eligible]
        arms[arm]={'n':len(ar),'hits':sum(r['src_hit'] for r in ar),'pct':100*sum(r['src_hit'] for r in ar)/len(ar)}
    same={r['row_index']:r['src_hit'] for r in rows if r['arm']=='install:movers<-same' and r['row_index'] in eligible}
    cross={r['row_index']:r['src_hit'] for r in rows if r['arm']=='install:movers<-cross' and r['row_index'] in eligible}
    result['crossmodal'][cond]={'arms':arms,'paired_disagreements':sum(same[k]!=cross[k] for k in same),'same_only':sum(same[k] and not cross[k] for k in same),'cross_only':sum(cross[k] and not same[k] for k in same)}
# Composition labels are stored with each generated text; audit counts and clustered uncertainty.
rr=read(ROOT/'results/circuit_compose/flags/rows.jsonl'); er=[r for r in rr if r['eligible'] and r['distinct']]
result['composition']={'all_n':len(rr),'eligible_distinct_n':len(er),'all_hits':sum(r['labels']['compose']=='B.A' for r in rr),'eligible_hits':sum(r['labels']['compose']=='B.A' for r in er),'base_bootstrap':ci(er,'C',lambda r:r['labels']['compose']=='B.A'),'source_bootstrap':ci(er,'B',lambda r:r['labels']['compose']=='B.A')}
# Actual dataset sizes and entity-disjointness, not draft descriptions.
result['data']={}
for entity,key in [('flags','countries'),('brands','brands'),('animals','species'),('celebrities','people')]:
    gt=json.loads((VADE/f'data/{entity}/ground_truth.json').read_text())
    sets={};rowsn={}
    for split in ['train','test']:
        rows=[r for p in (VADE/f'data/{entity}/tuples').glob(f'*/{split}.jsonl') if p.parent.name!='identity' for r in read(p)]
        sets[split]={r[k] for r in rows for k in ['base','source']};rowsn[split]=len(rows)
    result['data'][entity]={'items':len(gt[key]),'attributes':gt['attributes'],'train_entities':len(sets['train']),'test_entities':len(sets['test']),'overlap':sorted(sets['train']&sets['test']),'tuple_rows':rowsn}
result['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[VADE/'eval/score.py']+list((VADE/'data/flags/tuples').glob('*/test.jsonl'))}
output=Path(__file__).with_name('audit_results.json');output.write_text(json.dumps(result,indent=2)+'\n')
print('Saved',output)
for p,d in result['rescored'].items():
 print(p, {a:v['official'] for a,v in d['scored'].items() if 'cause_accuracy' in v['official']})
print('COMPOSITION',result['composition']);print('DATA',result['data']);print('XMOD',[(k,{x:v for x,v in d.items() if x!='arms'}) for k,d in result['crossmodal'].items()])
