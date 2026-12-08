import json,re,unicodedata,collections,os
VADE='/Users/ovindu/Desktop/Repos/fyp/VADE'
EV='/Users/ovindu/Desktop/Repos/fyp/VADE-evals'
def normalize(s):
    folded = re.sub(r"\s+", " ", s.strip()).casefold()
    return "".join(c for c in unicodedata.normalize("NFKD", folded) if not unicodedata.combining(c))
def contains(t,l):
    if not t or not l: return False
    return re.search(r"\b"+re.escape(normalize(l))+r"\b", normalize(t)) is not None
def tuples(entity='flags',split='test',tdir=None):
    tdir=tdir or f'{VADE}/data/{entity}/tuples'
    out={}
    for a in os.listdir(tdir):
        p=f'{tdir}/{a}/{split}.jsonl'
        if not os.path.exists(p): continue
        for l in open(p):
            r=json.loads(l); out[(r.get('target_attribute',a),r['row_index'])]=r
    return out
def preds(path):
    d={}
    for l in open(path):
        r=json.loads(l); d[(r['attribute'],r['row_index'])]=r['generated_text']
    return d
GT=json.load(open(f'{VADE}/data/flags/ground_truth.json'))
