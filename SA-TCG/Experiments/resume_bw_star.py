from pathlib import Path
import csv, json, os, time, shutil, sys, traceback, concurrent.futures
from search_baselines import batch_pipeline as bp
from search_baselines.merge_rq5star_rq4_sa import read_star
base=Path(__file__).resolve().parent
os.chdir(base)
os.environ["PYTHONPATH"]=str(base)
root=base/'BipedalWalker/sa_star_rq5_mr45'
cfg=root/'config.json'
out=base/'RQ5_results/SA-TCG_star/BipedalWalker'
log=base/'rq5_run_logs/resume_bw_star'
log.mkdir(exist_ok=True)
conf=bp.read_json(cfg)
old=bp.read_json(root/'output/selection_manifest.json')['mutants']
mutants=bp.select_mutants(conf,bp.build_search_inventory(conf,cfg))
assert len(mutants)==120 and [(m['mutant_id'],m['sha256']) for m in mutants]==[(m['mutant_id'],m['sha256']) for m in old]
assert conf['method']=='SA-TCG*' and conf['candidate_budget']==1000 and conf['seed_base']==930000
orig=bp.read_json(root/'logs/_batch_manifests/AFR_seed42.json')
assert orig['parameters']==conf['sa_parameters']
hashes={k+'_sha256':bp.file_sha256(bp.resolve(root,conf[k])) for k in ['mr_config','rules','source_cases']}
plan={}
mrs=['MR4','MR5']
for i,m in enumerate(mutants):
 for mr in mrs:
  seed=930000+bp.RELATION_IDS.index(mr)*10000+i*100
  path=root/'output/data'/m['mutant_id']/mr/f'run_01_seed{seed}'/'result.json'
  plan[path]=dict(method='SA-TCG*',environment='BipedalWalker',relation=mr,seed=seed,budget=1000,model_sha256=m['sha256'],**hashes,case_split='evaluation',sampling_stratum=None,sampling_with_replacement=False,time_budget_seconds=None,algorithm_parameters=conf['sa_parameters'])
cache={}
def check(p,e):
 j=bp.read_json(p)
 assert bp._valid_result_payload(j,e) and j['method']=='SA-TCG*' and not j['diversity_objective_enabled'],p
 h=j['history']
 assert len(h)==j['evaluations']==j['executed_candidate_pairs'] and h[-1]['violated']==j['found'] and not any(t['violated'] for t in h[:-1]),p
 assert all(t['diversity_weight']==0 for t in h),p
def sync():
 for p,e in plan.items():
  if p in cache or not p.is_file():continue
  check(p,e)
  assert bp._complete_result(p,e),p
  row,ok=read_star(p,'BipedalWalker',e['relation'])
  assert ok,p
  cache[p]=row
 counts={}
 for mr in mrs:
  dest=out/mr/'run_records.csv'
  rows=[r for r in cache.values() if r['MR']==mr]
  rows.sort(key=lambda r:int(r['seed']))
  with dest.open(encoding='utf-8-sig',newline='') as f:
   reader=csv.DictReader(f);previous=list(reader);cols=reader.fieldnames
  assert len(cols)==37 and len(set(r['mutant_id'] for r in rows))==len(rows)
  temp=dest.with_suffix('.csv.tmp')
  with temp.open('w',encoding='utf8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
  with temp.open(encoding='utf8',newline='') as f: new=list(csv.DictReader(f))
  byid={r['mutant_id']:r for r in new}
  for r in previous:
   assert all(k=='record_status' or v==byid[r['mutant_id']][k] for k,v in r.items()),r
  if previous!=new:os.replace(temp,dest)
  else:temp.unlink()
  counts[mr]=len(new)
 bp.atomic_json(log/'progress.json',dict(pid=os.getpid(),updated=time.ctime(),counts=counts,remaining=240-len(cache)))
 print(time.ctime(),counts,flush=True)
existing=[p for p in plan if p.is_file()]
print('Existing',len(existing),'pending',240-len(existing),flush=True)
for p in existing:check(p,plan[p])
if '--check' in sys.argv:sys.exit()
for mr in mrs:
 backup=log/(mr+'_before.csv')
 if not backup.exists():shutil.copy2(out/mr/'run_records.csv',backup)
for f in [root/'logs/batch/AFR_seed48.log',root/'logs/_batch_manifests/AFR_seed48.json']:
 if not (log/f.name).exists():shutil.copy2(f,log/f.name)
sync()
with concurrent.futures.ThreadPoolExecutor(1) as pool:
 job=pool.submit(bp.experiment,cfg,1,None,1,'MR4,MR5')
 while not job.done():
  concurrent.futures.wait([job],timeout=60)
  if any(p not in cache and p.is_file() for p in plan):
   try:sync()
   except Exception:traceback.print_exc()
 sync()
 job.result()
assert len(cache)==240
print('COMPLETE',flush=True)
