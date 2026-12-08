import json,collections
from common import *
exec(open('x11.py').read().split("for arm in ['zero:common10','mean:common10']:")[0])
freq=collections.Counter(v['language'] for v in C.values())
for arm in ['zero:common10','mean:common10']:
    s=collections.Counter(); n=collections.Counter()
    for k,r in by[arm].items():
        if k[1]!='language' or not by['clean'][k]['correct']: continue
        f=freq[C[k[0]]['language']]; b='unique' if f==1 else '2-4' if f<=4 else '5+'
        n[b]+=1; s[b]+=r['correct']
    print(arm,{b:(round(100*s[b]/n[b],1),n[b]) for b in n})
    # same for currency (EUR shared)
    fc=collections.Counter(v['currency'] for v in C.values())
    s=collections.Counter(); n=collections.Counter()
    for k,r in by[arm].items():
        if k[1]!='currency' or not by['clean'][k]['correct']: continue
        b='shared' if fc[C[k[0]]['currency']]>1 else 'unique'; n[b]+=1; s[b]+=r['correct']
    print('  currency',{b:(round(100*s[b]/n[b],1),n[b]) for b in n})
print(freq.most_common(8))
