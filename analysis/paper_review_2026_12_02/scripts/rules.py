import json,glob
for f in sorted(glob.glob('results/image_head_pipeline*/*/*/pipeline.json')):
    d=json.load(open(f)); h=d.get('handoff')
    if not h or 'image_curve' not in h: print(f,'no handoff'); continue
    ic={int(k):v for k,v in h['image_curve'].items()}; lc={int(k):v for k,v in h['last_token_curve'].items()}
    L=sorted(ic)
    drops={l:ic[l]-ic[l+1] for l in L[:-1]}
    p_drop=max(drops,key=drops.get)
    rises={l:lc[l+1]-lc[l] for l in L[:-1]}
    r_rise=max(rises,key=rises.get)
    # 3-layer smoothed plateau rule: last layer whose 3-layer running min >= 0.9*max
    mx=max(ic.values())
    sm={l:sorted([ic[x] for x in (l-1,l,l+1) if x in ic])[len([x for x in (l-1,l,l+1) if x in ic])//2] for l in L}  # median3
    p_med=max(l for l in L if all(sm[x]>=0.9*mx for x in L if x<=l)) if sm[L[0]]>=0.9*mx else None
    # top 2 drops
    top2=sorted(drops,key=drops.get,reverse=True)[:3]
    w=d.get('window',{})
    tag=f.replace('results/image_head_pipeline','').replace('/pipeline.json','')
    print(f"{tag:55s} rule p={h['patch_layer']:2d} read_end={h['read_end']:2d} win={w.get('label')} ovr={w.get('override',False)} | argmaxdrop={p_drop}({drops[p_drop]:.2f}) top3drops={[(t,round(drops[t],2)) for t in top2]} med3plateau={p_med} maxrise_lt={r_rise}({rises[r_rise]:.2f}) clean_base={d.get('scoring_check',{}).get('clean_base')} src={d.get('scoring_check',{}).get('source_read')}")
