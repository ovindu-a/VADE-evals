import sys,collections,json
from common import *
T=tuples()
D=f'{EV}/results/head_swap_vade/flags'
arms=['clean','full_image','heads_common5','heads_common10','heads_top8','random_heads_common5','random_heads_common10','random_heads_top8']
P={a:preds(f'{D}/{a}.jsonl') for a in arms}
keys=set(P['clean'])
print('n keys',len(keys), 'missing in tuples',len(keys-set(T)))
print(collections.Counter((k[0],T[k]['queried']) for k in keys))
# identical across arms keys?
for a in arms: print(a,len(P[a]), set(P[a])==keys)
# generation dedupe: same (base,source,template) -> same text across targets?
def cls(k,txt):
    r=T[k]; s=contains(txt,r['source_label']); b=contains(txt,r['base_label'])
    return 's' if s and not b else 'b' if b and not s else 'sb' if s and b else 'o'
for a in arms:
    c=collections.Counter()
    for k,t in P[a].items():
        r=T[k]; c[(r['queried'],cls(k,t))]+=1
    print(a)
    for q in ['language','capital','currency','calling_code']:
        tot=sum(v for (qq,_),v in c.items() if qq==q)
        if tot: print('  ',q,tot,{x:round(100*c[(q,x)]/tot,1) for x in 'ssbbo' if x in('s','sb','b','o')})
