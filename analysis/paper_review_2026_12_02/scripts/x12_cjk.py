import json,collections,re
R='/Users/ovindu/Desktop/Repos/fyp/VADE-evals/results/x11_hold_checks/full/raw/'
cjk=re.compile(r'[一-鿿]')
occ={'politician':['政治'],'scientist':['科学'],'actor':['演员'],'athlete':['运动员','足球','篮球'],'writer':['作家','作者'],'musician':['音乐','歌手'],'businessperson':['商人','企业'],'film director':['导演']}
gt=json.load(open('/Users/ovindu/Desktop/Repos/fyp/VADE/data/celebrities/ground_truth.json'))['people']
for ent in ['flags','brands','celebrities']:
  rows=[json.loads(l) for l in open(R+f'x12_{ent}/rows.jsonl')]
  for arm in ['clean','attn_self','attn_zero','mlp_zero']:
    for L in ([None] if arm=='clean' else [20,22,24,26]):
      rs=[r for r in rows if r['arm']==arm and r['cut_from']==L]
      n=len(rs); c=sum(bool(cjk.search(r['generated'])) for r in rs)
      print(f'{ent:11s} {arm:9s} L{L}: CJK in {c}/{n} = {c/n:.1%}')
rows=[json.loads(l) for l in open(R+'x12_celebrities/rows.jsonl')]
for L in [20,22,24,26]:
  rs=[r for r in rows if r['arm']=='mlp_zero' and r['cut_from']==L and r['attribute']=='occupation']
  sem=0;eng=0
  for r in rs:
    g=gt[r['item']]['occupation']; t=r['generated']
    first=t.strip().split()[0] if t.strip() else ''
    if r['correct']: eng+=1
    elif any(z in t[:12] for z in occ[g]) or g in t.lower()[:30]: sem+=1
  print(f'celeb occupation mlp_zero L{L}: VADE-correct {eng}/{len(rs)}, extra semantically-correct (Chinese/English in first chars) {sem}')
for L in [22,24,26]:
  rs=[r for r in rows if r['arm']=='mlp_zero' and r['cut_from']==L and r['attribute']=='nationality']
  us=[r for r in rs if gt[r['item']]['nationality']=='united states']
  said_us=sum('United States' in r['generated'] for r in rs)
  print(f'celeb nationality mlp_zero L{L}: correct {sum(r["correct"] for r in rs)}/{len(rs)}; of which US items {sum(r["correct"] for r in us)}/{len(us)}; outputs saying United States {said_us}')
