"""Extract manuscript tables. These are manuscript claims, not raw-run verification."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
s=(ROOT.parent/'VADE/main (1).tex').read_text();out={}
for table in re.findall(r'\\begin\{table\*\}(.*?)\\end\{table\*\}',s,re.S):
 m=re.search(r'Layer-wise results for \\textbf\{([^}]+)\}',table)
 if not m:continue
 entity=m.group(1);panel=None;attr=None;data={}
 for line in table.splitlines():
  pm=re.search(r'\\textit\{\(([a-d])\)',line)
  if pm:panel=pm.group(1)
  if not panel or '&' not in line:continue
  bits=[x.strip() for x in line.split('&')]
  if len(bits)!=16 or bits[1] not in ['DAS','DBM','RLAP','SAE']:continue
  if bits[0]:attr=bits[0]
  vals=[]
  for v in bits[2:]:
   nums=re.findall(r'\d+(?:\.\d+)?',v);vals.append(float(nums[0]) if nums else None)
  data.setdefault(attr,{}).setdefault(bits[1],{})[panel]=vals
 out[entity]=data
summary=[]
for e,aa in out.items():
 for a,methods in aa.items():
  peaks={m:max(x for x in d['d'] if x is not None) for m,d in methods.items() if 'd' in d}
  v=methods['DAS']['d'];peak=max(x for x in v if x is not None)
  summary.append({'entity':e,'attribute':a,'reported_peak_geometric_mean':peaks,'DAS_peak_layer':2*v.index(peak),'DAS_max_cause':max(x for x in methods['DAS']['a'] if x is not None),'methods_missing_geometric_mean':[m for m,d in methods.items() if 'd' not in d]})
p=Path(__file__).with_name('draft_tables.json');p.write_text(json.dumps({'provenance':'Manuscript tables only; original DAS/RLAP/SAE results not present in local VADE/results.','tables':out,'peak_summary':summary},indent=2)+'\n')
for r in summary:print(r)
