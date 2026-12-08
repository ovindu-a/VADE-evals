import json,collections,sys,os
sys.path.insert(0,os.getcwd())
from pairs import get; from bpe import tok
items,rows=get()
R=[json.loads(l) for l in open('/Users/ovindu/Desktop/Repos/fyp/VADE-evals/results/text_entity_contrast/flags/rows.jsonl')]
assert all(rows[r['row_index']]['attribute']==r['attribute'] for r in R)
by=collections.defaultdict(dict)
for r in R: by[(r['cond'],r['row_index'])][r['arm']]=r
def el(c,i): d=by[(c,i)]; return d['clean']['base_hit'] and d['source_clean']['src_hit']
ntok=lambda c: len(tok(' '+items[c]['name']))
for c in ('image','text'):
  E=[i for i in range(len(rows)) if el(c,i)]
  print(c,len(E))
  for L in [0,1,2,20,21,22,23,24]:
    g=collections.defaultdict(lambda:[0,0])
    for i in E:
      k=(ntok(rows[i]['base']),ntok(rows[i]['source']))
      k=('b1' if k[0]==1 else 'b>1')+('s1' if k[1]==1 else 's>1')
      g[k][0]+=by[(c,i)]['entity@%d'%L]['src_hit']; g[k][1]+=1
    print('  entity@%d'%L, {k:'%d/%d'%tuple(v) for k,v in sorted(g.items())})
  # per attribute at 22,23 entity and readout
  for L in [22,23,24]:
    print('  L%d per attr entity/readout'%L, {at:'%.2f/%.2f'%(sum(by[(c,i)]['entity@%d'%L]['src_hit'] for i in E if rows[i]['attribute']==at)/max(1,sum(1 for i in E if rows[i]['attribute']==at)), sum(by[(c,i)]['readout@%d'%L]['src_hit'] for i in E if rows[i]['attribute']==at)/max(1,sum(1 for i in E if rows[i]['attribute']==at))) for at in ['capital','currency','language','calling_code']})
print('multi-token names', sorted((items[c]['name'],tok(' '+items[c]['name'])) for c in items if ntok(c)>1)[:40])
print('n multi',sum(ntok(c)>1 for c in items))
# rows: entity@0 text failures
E=[i for i in range(len(rows)) if el('text',i)]
print('text entity@0 fails',[(i,rows[i]['base'],items[rows[i]['base']]['name'],rows[i]['source'],items[rows[i]['source']]['name'],rows[i]['attribute']) for i in E if not by[('text',i)]['entity@0']['src_hit']])
# joint: L22 image vs text per row
both=[i for i in range(len(rows)) if el('image',i) and el('text',i)]
for L in [22,23]:
  t=collections.Counter((by[('image',i)]['entity@%d'%L]['src_hit'],by[('text',i)]['entity@%d'%L]['src_hit']) for i in both); print('L',L,'entity img x txt',dict(t))
  t=collections.Counter((by[('image',i)]['readout@%d'%L]['src_hit'],by[('text',i)]['readout@%d'%L]['src_hit']) for i in both); print('L',L,'readout img x txt',dict(t))
