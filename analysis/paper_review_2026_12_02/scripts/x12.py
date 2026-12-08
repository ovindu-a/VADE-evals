import json,collections,re
R='/Users/ovindu/Desktop/Repos/fyp/VADE-evals/results/x11_hold_checks/full/raw/'
for ent,att in [('celebrities','birth_year'),('brands','founded_year'),('flags','calling_code'),('brands','hq_country'),('brands','industry')]:
  rows=[json.loads(l) for l in open(R+f'x12_{ent}/rows.jsonl')]
  clean={r['item']:r for r in rows if r['arm']=='clean' and r['attribute']==att}
  print('==',ent,att)
  for arm in ['attn_self','attn_zero','mlp_zero']:
    for L in [20,22,24,26]:
      rs=[r for r in rows if r['arm']==arm and r['cut_from']==L and r['attribute']==att]
      cc=[r for r in rs if clean[r['item']]['correct']]
      def pref(r):
        g=clean[r['item']]['generated'].strip().rstrip('.')
        return r['generated'].strip().startswith(g) if g else False
      empty=sum(r['generated'].strip()=='' for r in rs)
      print(f'  {arm:9s} L{L} correct {sum(r["correct"] for r in rs)}/{len(rs)}  starts-with-clean-answer (clean-correct items) {sum(pref(r) for r in cc)}/{len(cc)}  same-first {sum(r["first"]==clean[r["item"]]["first"] for r in rs)}  empty {empty}')
