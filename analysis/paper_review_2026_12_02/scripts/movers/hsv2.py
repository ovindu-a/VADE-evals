import sys,collections,json
from common import *
T=tuples()
D=sys.argv[1]; arm=sys.argv[2]; ref=sys.argv[3] if len(sys.argv)>3 else 'clean'
P=preds(f'{D}/{arm}.jsonl'); C=preds(f'{D}/{ref}.jsonl')
C2=GT['countries']
# label for each country attr
def who(txt,q):
    hits=[cc for cc,v in C2.items() if contains(txt,v[q])]
    return hits
# dedupe to generations: (queried,base,source,template)
gens={}
for k,t in P.items():
    r=T[k]; g=(r['queried'],r['base'],r['source'],r['template_id']); gens.setdefault(g,(t,r,C.get(k)))
print('unique generations',len(gens))
by=collections.defaultdict(collections.Counter)
others=collections.Counter(); otherwho=collections.Counter()
for g,(t,r,ct) in gens.items():
    q=r['queried']; s=contains(t,r['source_label']); b=contains(t,r['base_label'])
    c='s' if s and not b else 'b' if b and not s else 'sb' if s and b else 'o'
    # clean correct for source? use C2 truth
    by[('q',q)][c]+=1; by[('src',q,r['source'])][c]+=1; by[('base',q,r['base'])][c]+=1; by[('tpl',r['template_id'])][c]+=1
    if c=='o':
        w=who(t,q); others[(q,t.strip()[:40])]+=1
        otherwho[(q,'third' if w else 'none')]+=1
for k in sorted(by):
    if k[0]=='q' or k[0]=='tpl':
        tot=sum(by[k].values()); print(k,tot,{x:round(100*v/tot,1) for x,v in by[k].items()})
for q in ['language','capital','currency','calling_code']:
    src=[(k[2],by[k]) for k in by if k[0]=='src' and k[1]==q]
    if not src: continue
    src=sorted(src,key=lambda x:x[1]['s']/sum(x[1].values()))
    print(q,'worst sources:',[(c,round(100*v['s']/sum(v.values())),sum(v.values())) for c,v in src[:10]])
    bs=[(k[2],by[k]) for k in by if k[0]=='base' and k[1]==q]
    bs=sorted(bs,key=lambda x:x[1]['s']/sum(x[1].values()))
    print(q,'worst bases:',[(c,round(100*v['s']/sum(v.values())),sum(v.values())) for c,v in bs[:10]])
print(otherwho)
for q in ['language','capital','currency','calling_code']:
    print(q,[x for x in others.most_common() if x[0][0]==q][:15])
