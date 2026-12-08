import json,collections,glob
from common import *
for f in sorted(glob.glob(f'{EV}/results/head_cross/flags/*.jsonl'))+[f'{EV}/results/tier3/head_cross_seed1/cross_n64_seed1.jsonl']:
    R=[json.loads(l) for l in open(f)]
    c=collections.defaultdict(collections.Counter)
    for r in R: c[r['cell']][r['label']]+=1
    print(f.split('/')[-1], len(R), {cell:(sum(v.values()), {k:round(100*n/sum(v.values()),1) for k,n in v.most_common()}) for cell,v in c.items()})
    selfo=[r for r in R if r['cell']=='self' and r['label']!='base_q1']
    print('   self non-base: gen==clean',sum(r['generated']==r['clean'] for r in selfo),'of',len(selfo), collections.Counter(r['q1'] for r in selfo))
