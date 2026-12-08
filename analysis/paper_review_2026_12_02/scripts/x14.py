import json,sys,collections
sys.path.insert(0,'/Users/ovindu/Desktop/Repos/fyp/VADE-evals')
from methods.common.text_match import contains_label as m
V='/Users/ovindu/Desktop/Repos/fyp/VADE/data/celebrities/tuples'
R='/Users/ovindu/Desktop/Repos/fyp/VADE-evals/results/x11_hold_checks/full/raw/'
arms=['clean','full','readout','isolated','random']
tup={}
for a in ['nationality','occupation','native_language']:
  for r in map(json.loads,open(f'{V}/{a}/test.jsonl')): tup[(a,r['row_index'])]=r
for run in sys.argv[1:]:
  P={arm:{(d['attribute'],d['row_index']):d['generated_text'] for d in map(json.loads,open(R+run+'/'+arm+'.jsonl'))} for arm in arms}
  print('=====',run)
  for a in ['nationality','occupation','native_language']:
    keys=[k for k in P['clean'] if k[0]==a and tup[k]['rule']=='match_source']
    print(' target',a,'n_cause',len(keys), 'distinct (base,source) pairs',len({(tup[k]['base'],tup[k]['source']) for k in keys}))
    # base correct in clean?
    bc=[k for k in keys if m(P['clean'][k],tup[k]['base_label'])]
    print('   clean matches base label on cause rows: %.3f'%(len(bc)/len(keys)))
    for arm in arms:
      c=collections.Counter()
      for k in keys:
        t=P[arm][k];r=tup[k]
        s=m(t,r['source_label']);b=m(t,r['base_label'])
        c['src' if s else 'base' if b else 'other']+=1
        c['==clean']+= t==P['clean'][k]
      # restricted to rows where clean==base and full==source
      ok=[k for k in keys if m(P['clean'][k],tup[k]['base_label']) and m(P['full'][k],tup[k]['source_label'])]
      cc=sum(m(P[arm][k],tup[k]['source_label']) for k in ok)
      print('   %-9s src %.3f base %.3f other %.3f ==clean %.3f | cause on clean-ok&full-ok rows %d/%d'%(arm,c['src']/len(keys),c['base']/len(keys),c['other']/len(keys),c['==clean']/len(keys),cc,len(ok)))
