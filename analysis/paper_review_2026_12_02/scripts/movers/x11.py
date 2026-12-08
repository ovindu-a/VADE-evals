import json,collections
from common import *
R=[json.loads(l) for l in open(f'{EV}/results/x11_hold_checks/full/raw/x11_flags/rows.jsonl')]
C=GT['countries']
by=collections.defaultdict(dict)
for r in R: by[r['arm']][(r['item'],r['attribute'],r['template_id'])]=r
def who(t,q,exclude):
    return [cc for cc,v in C.items() if cc!=exclude and contains(t,v[q])]
for arm in ['zero:common10','mean:common10']:
    print('=====',arm)
    for q in ['language','capital','currency','calling_code']:
        cnt=collections.Counter(); outs=collections.Counter(); third=collections.Counter()
        for k,r in by[arm].items():
            if k[1]!=q: continue
            cl=by['clean'][k]['correct']
            cnt[(cl,r['correct'])]+=1
            if cl and not r['correct']:
                outs[r['generated_text'].strip()[:30]]+=1
                w=who(r['generated_text'],q,k[0]); third['third' if w else 'none']+=1
        print(q,'(clean,ablated):',dict(cnt),' cond acc on clean-correct: %.1f'%(100*cnt[(True,True)]/(cnt[(True,True)]+cnt[(True,False)])), dict(third))
        print('   top wrong:',outs.most_common(8))
print('---- language survivors under zero (item: n correct of 2) vs mean')
z=collections.Counter(); m=collections.Counter()
for k,r in by['zero:common10'].items():
    if k[1]=='language' and by['clean'][k]['correct']: z[k[0]]+=r['correct']; m[k[0]]+=by['mean:common10'][k]['correct']
lost=[c for c in z if z[c]==0]; print('zero lost all:',sorted((c,C[c]['language']) for c in lost))
lostm=[c for c in m if m[c]==0]; print('mean lost all:',len(lostm), sorted((c,C[c]['language']) for c in lostm)[:60])
# arabic per item
ar=[k[0] for k,r in by['mean:common10'].items() if k[1]=='language' and 'Arabic' in r['generated_text']]
print('mean Arabic items',len(set(ar)))
# Arabic speakers correct under mean?
arabs=[c for c,v in C.items() if v['language']=='Arabic']; print('Arabic-label countries',arabs)
# templates
for arm in ['zero:common10','mean:common10']:
    t=collections.Counter(); n=collections.Counter()
    for k,r in by[arm].items(): n[(k[1],k[2])]+=1; t[(k[1],k[2])]+=r['correct']
    print(arm,{k:round(100*t[k]/n[k]) for k in sorted(n)})
# mover_name_rank under zero? field
print(collections.Counter(r['mover_name_rank'] is None for r in by['zero:common10'].values()))
