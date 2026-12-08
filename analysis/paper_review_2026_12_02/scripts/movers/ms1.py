import json,collections
class np:
    mean=staticmethod(lambda x:sum(x)/len(x) if len(x) else float("nan"))
from common import EV
R=[json.loads(l) for l in open(f'{EV}/results/tier3/mover_subsets/heads_rows.jsonl')]
print(len(R), collections.Counter((r['cond']) for r in R), R[0].keys())
arms=collections.OrderedDict()
for r in R: arms.setdefault(r['arm'],None)
print(list(arms))
agg=collections.defaultdict(list)
for r in R: agg[(r['cond'],r['arm'],r['attribute'])].append(r)
rows_per=collections.Counter((r['cond'],r['arm']) for r in R); print(set(rows_per.values()))
def stat(cond,arm,attr=None):
    rs=[r for a in ['capital','currency','language','calling_code'] if attr in (None,a) for r in agg[(cond,arm,a)]]
    return np.mean([r['src_hit'] for r in rs]), np.mean([r['base_hit'] for r in rs]), np.mean([r['ld'] for r in rs]), len(rs)
for cond in ['image','text']:
    print('==',cond)
    for arm in arms:
        if (cond,arm) not in rows_per: continue
        s=stat(cond,arm); per=[round(100*stat(cond,arm,a)[0]) for a in ['capital','currency','language','calling_code']]
        print(f'{arm:28s} src {100*s[0]:5.1f} base {100*s[1]:5.1f} ld {s[2]:7.2f} n={s[3]} per-attr src {per}')
