import json,sys
for f in sys.argv[1:]:
    d=json.load(open(f)); b=d['by_site_layer']
    ks=sorted([k for k in b if b[k]['site']=='residual'],key=lambda k:b[k]['layer'])
    print(f.split('/flags/ndm/')[-1][:120], d.get('positions'),'n',b[ks[0]].get('n_cause'),'base',round(d.get('unhooked_cause_matches_base',-1),3))
    print('  cause',' '.join(f"{b[k]['layer']}:{b[k]['cause_ceiling']*100:.0f}" for k in ks))
    print('  1-bk ',' '.join(f"{b[k]['layer']}:{(1-b[k]['base_kept'])*100:.0f}" for k in ks))
