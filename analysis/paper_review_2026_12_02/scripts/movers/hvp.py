import json,collections,sys
from common import EV
ent=sys.argv[1]
S=json.load(open(f'{EV}/results/head_vocab_projection/{ent}/summary.json'))
col=set(S['collisions']['entity'])
R=[json.loads(l) for l in open(f'{EV}/results/head_vocab_projection/{ent}/rows.jsonl')]
print(ent,len(R),collections.Counter(r['head_set'] for r in R), 'entity collisions',len(col), 'n_items',S['n_items'])
by=collections.defaultdict(list)
for r in R: by[(r['head_set'],r['head'])].append(r)
mean=lambda x: sum(x)/len(x) if x else float('nan')
print('set head | ent rank mean (non-coll) | top1 | obj attn | bg attn | q attn | obj write share | bg write share | q write share| ent rank by q (cap,cur,lan,cc)')
qs=S['attributes']
for (hs,h),rs in by.items():
    nc=[r for r in rs if r['item'] not in col]
    er=[r['rec']['entity']['rank'] for r in nc]
    g=lambda k,f: mean([r['rec']['groups'][k][f] for r in rs])
    tot=mean([r['rec']['write_norm'] for r in rs])
    obj=g('object','write_norm'); bg=g('image_background','write_norm'); qn=g('question','write_norm')
    perq=[round(mean([r['rec']['entity']['rank'] for r in nc if r['queried']==q]),1) for q in qs]
    print(f"{hs:9s} {h:6s} {mean(er):6.1f} {mean([x==1 for x in er]):.2f} | {g('object','attention'):.2f} {g('image_background','attention'):.2f} {g('question','attention'):.2f} | {obj/tot:.2f} {bg/tot:.2f} {qn/tot:.2f} | {perq}")
