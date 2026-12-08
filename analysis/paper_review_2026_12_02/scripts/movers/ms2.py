import json,collections,itertools
from common import EV
R=[json.loads(l) for l in open(f'{EV}/results/tier3/mover_subsets/heads_rows.jsonl')]
M=['21.1','21.5','22.13','22.15','22.17','22.19','23.3','23.4','23.6','23.17']
for cond in ['image','text']:
    ld=collections.defaultdict(dict); hit=collections.defaultdict(dict)
    for r in R:
        if r['cond']==cond: key=(r['attribute'],r['row_index']); ld[r['arm']][key]=r['ld']; hit[r['arm']][key]=r['src_hit']
    keys=list(ld['clean'])
    mean=lambda arm: sum(ld[arm][k]-ld['clean'][k] for k in keys)/len(keys)
    sd={h:mean('install:single:'+h) for h in M}
    full=mean('install:image_movers'); src=mean('source_clean')
    print(cond,'gap clean->source %.2f'%src,' all10 delta %.2f'%full,' sum singles %.2f'%sum(sd.values()), ' ratio %.2f'%(full/sum(sd.values())))
    print(' singles', {h:round(v,2) for h,v in sd.items()})
    inter=[]
    for a,b in itertools.combinations(M,2):
        p=mean(f'install:pair:{a}+{b}'); inter.append((round(p-sd[a]-sd[b],2),a,b,round(p,2)))
    inter.sort(reverse=True); print(' top pair interactions (pair - a - b)',inter[:6]); print(' min',inter[-3:])
    print(' mean interaction',round(sum(i[0] for i in inter)/len(inter),3))
    loo={h:round(full-mean('install:loo:-'+h),2) for h in M}
    print(' LOO drop in ld',loo,' sum %.2f'%sum(loo.values()))
    # per-row: rows where all10 hit but no pair hit
    rows_all=[k for k in keys if hit['install:image_movers'][k]]
    print(' rows hit by all10',len(rows_all),'of',len(keys))
    # per row: how many LOO arms fail
    c=collections.Counter(sum(not hit['install:loo:-'+h][k] for h in M) for k in rows_all); print(' #LOO failures per all10-hit row',sorted(c.items()))
    # which rows fail under image_movers
    fails=[k for k in keys if hit['source_clean'][k] and not hit['install:image_movers'][k]]
    print(' rows source-correct but all10 fail',len(fails),collections.Counter(k[0] for k in fails))
