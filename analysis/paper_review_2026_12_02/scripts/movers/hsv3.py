import sys,collections,json
from common import *
T=tuples()
D=f'{EV}/results/head_swap_vade/flags'
arms=['clean','full_image','heads_common5','heads_common10','heads_top8']
P={a:preds(f'{D}/{a}.jsonl') for a in arms}
# clean correctness per (queried, base country)
cl=collections.defaultdict(list)
gens={}
for k,t in P['clean'].items():
    r=T[k]; gens[(r['queried'],r['base'],r['source'],r['template_id'])]=k
for g,k in gens.items():
    r=T[k]; cl[(r['queried'],r['base'])].append(contains(P['clean'][k],r['base_label']))
clacc={k:sum(v)/len(v) for k,v in cl.items()}
for q in ['capital','currency','calling_code']:
    bad=sorted([(c,round(100*a)) for (qq,c),a in clacc.items() if qq==q and a<0.99],key=lambda x:x[1])
    print('clean base acc <99%',q,bad)
# example clean texts for CV
for g,k in gens.items():
    if g[1]=='CV' and g[3].endswith('v1'): print('clean CV',g[0],repr(P['clean'][k][:80])); 
# cause conditional on source's clean accuracy ==1
for a in arms[1:]:
    for q in ['capital','currency','calling_code']:
        n=s=n2=s2=0
        for g,k in gens.items():
            if g[0]!=q: continue
            r=T[k]; ok=contains(P[a][k],r['source_label'])
            if clacc.get((q,r['source']),0)>=0.99: n+=1; s+=ok
            else: n2+=1;s2+=ok
        print(a,q,'cause | source known clean: %.1f%% (n=%d)  | source not known: %.1f%% (n=%d)'%(100*s/n,n,100*s2/max(n2,1),n2))
