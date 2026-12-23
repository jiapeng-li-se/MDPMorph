"""Frozen FetchReach-like mutant campaign. Only explicit run commands start training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CAMP = ROOT/'mutants'
ORIGINAL = ROOT.parent/'runs/20260925_143146_fast_seed42_original_agent'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def checked_plan():
    plan=read(CAMP/'manifest.json')
    for name,digest in plan['code_sha256'].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f'Campaign code changed: {name}. Preserve this campaign; use a separately documented new campaign.')
    return plan


def prepare(original):
    import numpy as np
    if CAMP.exists():
        raise FileExistsError(f'Refusing to overwrite {CAMP}; existing plans/results are preserved.')
    c=read(ROOT/'mutation_config.json')
    if c['total_timesteps']!=200000 or c.get('successful_episodes') is not None or c['n_envs']!=4 or c['gradient_steps']!=1:
        raise ValueError('Requires 200000 steps, no success stopping, 4 environments, gradient_steps=1.')
    train_seeds=set(np.random.default_rng(20260926).permutation(np.arange(42,62))[:10].tolist())
    jobs,sources=[],[]

    def add_job(job_id,config,role,op=None,changed=None,control=None):
        config_path=CAMP/'configs'/(job_id+'.json')
        save(config_path,config)
        jobs.append(dict(id=job_id,role=role,operator=op,changed_field=changed,
                         paired_control=control,seed=config['seed'],mr_threshold_eligible=False,
                         config=str(config_path.relative_to(CAMP)),config_sha256=sha(config_path),
                         output='runs/'+job_id))

    # Previous success-target runs do not meet this fixed-budget protocol. Retrain all sources.
    reused=None
    for seed in range(42,62):
        job_id=f'BASE_seed{seed}'
        config=dict(c,seed=seed)
        source=dict(id=job_id,seed=seed,split='threshold_train' if seed in train_seeds else 'evaluation',
                    model=str(CAMP/'runs'/job_id/'best_model.zip'),reused=None)
        if seed==42 and reused:
            source['model']=reused['model']
            source['reused']=reused
        else:
            add_job(job_id,config,'base')
        sources.append(source)
    variants=[('SDF','gamma',[.45,.90]),('SLS','learning_starts',[20000,100000]),
              ('NEI','total_timesteps',[20000,100000]),('SPV','tau',[.0005,.1])]
    for seed in range(500,505):
        control_id=f'CONTROL_seed{seed}'
        config=dict(c,seed=seed,validation_seed=71000,test_seed=81000)
        add_job(control_id,config,'control',control=control_id)
        for op,key,values in variants:
            for level,value in enumerate(values,1):
                add_job(f'{op}_L{level}_seed{seed}',dict(config,**{key:value}),
                        'fault_evaluation',op,key,control_id)
    code=['sac.py','mutation_campaign.py','model_mutants.py','evaluate_mutants.py']
    plan=dict(version=4,status='planned_not_trained',base_budget_steps=200000,
              reference_original_budget_steps=1000000,relative_budget=0.2,
              stopping_rule='Fixed training steps only; 200000 for bases/controls/SDF/SLS/SPV, 20000/100000 for NEI',
              expected_model_mutants=160,threshold_train=80,model_evaluation=80,
              fault_types=4,fault_configurations=8,fault_models=40,paired_controls=5,
              new_training_jobs=len(jobs),split_seed=20260926,mutation_seed=20260925,
              sources=sources,jobs=jobs,code_sha256={name:sha(ROOT/name) for name in code},
              diagnostic_seeds={'model':[63000,63099],'fault':[81000,81099]},
              final_evaluation_seeds=[91000,91199],
              budget_note='No time guarantee. All new sources retrained using FetchReach-like core SAC parameters; NEI uses 20k/100k steps. HER and goal features are not applicable.',
              no_fault_models_for_mr_threshold_training=True)
    save(CAMP/'manifest.json',plan)
    print(f"Prepared {len(jobs)} training jobs; reused old source: {bool(reused)}; NO training started.")


def run(group,job_id=None,limit=None):
    plan=checked_plan()
    roles={'bases':{'base'},'faults':{'control','fault_evaluation'},'all':{'base','control','fault_evaluation'}}[group]
    jobs=[j for j in plan['jobs'] if j['role'] in roles and (job_id is None or j['id']==job_id)]
    if job_id and not jobs: raise ValueError('Job not found in selected group')
    count=0
    for j in jobs:
        config=CAMP/j['config']
        if sha(config)!=j['config_sha256']: raise ValueError('Frozen config changed: '+j['id'])
        output=CAMP/j['output']
        if output.exists():
            if (output/'status.json').exists() and read(output/'status.json')['status']=='complete':
                if read(output/'config.json')!=read(config): raise ValueError('Completed config mismatch')
                print('SKIP completed: '+j['id'],flush=True)
                continue
            raise RuntimeError(f'Incomplete job: {output}. Preserve/rename it before restarting. No silent overwrite or resume.')
        env=os.environ.copy()
        for key,relative in [('MPLCONFIGDIR','cache/matplotlib'),('TEMP','tmp'),('TMP','tmp')]:
            path=ROOT/relative
            path.mkdir(parents=True,exist_ok=True)
            env[key]=str(path)
        logfile=CAMP/'logs'/(j['id']+'.log')
        logfile.parent.mkdir(exist_ok=True)
        print(f"TRAIN {j['id']} | fixed budget={read(config)['total_timesteps']} steps | {logfile}",flush=True)
        # Stream live output AND retain logs, avoiding an apparently frozen console.
        with logfile.open('w',encoding='utf-8') as f:
            process=subprocess.Popen([sys.executable,'-u',str(ROOT/'sac.py'),'train','--config',str(config),
                                      '--output',str(output)],cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            try:
                for line in process.stdout:
                    print(line,end='',flush=True)
                    f.write(line)
                    f.flush()
                rc=process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                raise
            finally:
                process.stdout.close()
        if rc: raise RuntimeError(f"Training failed: {j['id']}, exit={rc}. See {logfile}")
        count+=1
        if limit is not None and count>=limit: break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','run','status'])
    p.add_argument('--original',type=Path,default=ORIGINAL)
    p.add_argument('--group',choices=['bases','faults','all'],default='all')
    p.add_argument('--job')
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.limit is not None and args.limit<1: p.error('--limit must be positive')
    if args.command=='prepare': prepare(args.original)
    elif args.command=='run': run(args.group,args.job,args.limit)
    else:
        for j in checked_plan()['jobs']:
            path=CAMP/j['output']/'status.json'
            print(j['id'],read(path)['status'] if path.exists() else 'not_started')
