import json,sys,collections,os
sys.path.insert(0,'/Users/ovindu/Desktop/Repos/fyp/VADE-evals')
from methods.common.text_match import contains_label as m
ent,run=sys.argv[1],sys.argv[2]
V=f'/Users/ovindu/Desktop/Repos/fyp/VADE/data/{ent}/tuples'
arms=['clean','full','readout','isolated','random']
P={a:{(d['attribute'],d['row_index']):d['generated_text'] for d in map(json.loads,open(f'{run}/{a}.jsonl'))} for a in arms if os.path.exists(f'{run}/{a}.jsonl')}
targets=sorted({k[0] for k in P['clean']})
tup={}
for a in targets:
  for r in map(json.loads,open(f'{V}/{a}/test.jsonl')): tup[(a,r['row_index'])]=r
for t in targets:
  keys=[k for k in P['clean'] if k[0]==t]
  print('== target',t,len(keys))
  for arm in P:
    cause=[m(P[arm][k],tup[k]['source_label']) for k in keys if tup[k]['rule']=='match_source']
    # iso conditioned on clean being correct
    iso=collections.defaultdict(list); isoc=collections.defaultdict(list)
    for k in keys:
      r=tup[k]
      if r['rule']=='match_source': continue
      ok=m(P[arm][k],r['base_label']); iso[r['queried']].append(ok)
      if m(P['clean'][k],r['base_label']): isoc[r['queried']].append(ok)
      # leak: does iso row say source's value for that queried attr? need source label of queried attr -> not in tuple
    im=sum(sum(v)/len(v) for v in iso.values())/len(iso); imc=sum(sum(v)/len(v) for v in isoc.values())/len(isoc)
    print(f'   {arm:9s} cause {sum(cause)/len(cause):.3f} (n={len(cause)}) iso {im:.3f} iso|clean-correct {imc:.3f} ' + ' '.join(f'{q}:{sum(v)/len(v):.2f}' for q,v in sorted(isoc.items())))
