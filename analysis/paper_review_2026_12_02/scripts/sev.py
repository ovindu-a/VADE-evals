import json,collections,sys
R='/Users/ovindu/Desktop/Repos/fyp/VADE-evals/results/'
for run in sys.argv[1:]:
  rows=[json.loads(l) for l in open(R+run+'/rows.jsonl')]
  print('=====',run,len(rows))
  atts=sorted({r['attribute'] for r in rows})
  arms=list(dict.fromkeys(r['arm'] for r in rows))
  for a in atts:
    print(' --',a)
    for arm in arms:
      rs=[r for r in rows if r['attribute']==a and r['arm']==arm]
      if not rs: continue
      n=len(rs)
      f=lambda k: sum(bool(r.get(k)) for r in rs)/n
      extra=''
      if 'third_first' in rs[0] or any('third_text' in r for r in rs): extra=f" third_txt {f('third_text'):.2f} third1st {f('third_first'):.2f}"
      if 'own_src_div' in rs[0]: extra+=f" ownsrc {f('own_src_div'):.2f} ownbase {f('own_base_div'):.2f}"
      top=collections.Counter(r['generated_text'].strip()[:18] for r in rs).most_common(3) if ('mean' in arm or arm.endswith('other')) else ''
      print(f'   {arm:26s} n={n} src1st {f("src_first"):.2f} srcTxt {f("src_text"):.2f} baseTxt {f("base_text"):.2f} other {f("other_text"):.2f}{extra} {top}')
