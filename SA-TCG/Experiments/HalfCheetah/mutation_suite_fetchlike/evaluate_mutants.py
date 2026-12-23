"""Paired task diagnostics for HalfCheetah mutants; no MR-threshold fitting."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from mutation_campaign import ROOT,CAMP,checked_plan,read,save,sha
from model_mutants import MutantPolicy
from sac import evaluate


def rows(path):
    with path.open(encoding='utf-8') as f: return list(csv.DictReader(f))


def paired(reference,mutant):
    assert [x['seed'] for x in reference]==[x['seed'] for x in mutant]
    a=np.array([float(x['episode_return']) for x in reference])
    b=np.array([float(x['episode_return']) for x in mutant])
    va=np.array([float(x['mean_velocity']) for x in reference])
    vb=np.array([float(x['mean_velocity']) for x in mutant])
    return dict(reference_mean_return=float(a.mean()),mutant_mean_return=float(b.mean()),
                mean_paired_return_drop=float((a-b).mean()),
                relative_mean_return_drop=float((a.mean()-b.mean())/max(abs(a.mean()),1.0)),
                lower_return_episodes=int((b<a).sum()),
                reference_positive_velocity_episodes=int((va>0).sum()),
                mutant_positive_velocity_episodes=int((vb>0).sum()),
                positive_to_nonpositive_velocity_episodes=int(((va>0)&(vb<=0)).sum()),
                mean_paired_velocity_drop=float((va-vb).mean()),
                note='Positive velocity is a weak custom proxy, not official success. Return differences are not MR kills.')


def evaluate_cached(model_path,folder,episodes,seed,kind,expected_hash,trajectories):
    # Source .zip sha256 and portable mutant semantic hashes use distinct kinds.
    receipt=dict(path=str(model_path),hash=expected_hash,episodes=episodes,seed=seed,kind=kind,trajectories=trajectories)
    if kind=='sac' and sha(model_path)!=expected_hash: raise ValueError('Source model changed')
    if folder.exists():
        if not (folder/'receipt.json').exists() or read(folder/'receipt.json')!=receipt:
            raise RuntimeError(f'Incomplete or incompatible evaluation: {folder}. Preserve/rename before retrying.')
        result=rows(folder/'episodes.csv')
        if len(result)!=episodes: raise ValueError('Corrupted cached episode count')
        return result
    if kind=='sac': policy=SAC.load(model_path,device='cpu')
    else: policy=MutantPolicy.load(model_path,expected_hash)
    evaluate(policy,folder,episodes,seed,'HalfCheetah-v5',trajectories=trajectories)
    save(folder/'receipt.json',receipt)
    return rows(folder/'episodes.csv')


def main(args):
    torch.set_num_threads(1)
    plan=checked_plan()
    corpus=CAMP/'model_level'
    if args.corpus=='model':
        manifest=read(corpus/'manifest.json')
        if manifest['plan_sha256']!=sha(CAMP/'manifest.json'): raise ValueError('Plan/corpus mismatch')
        jobs=[j for j in manifest['mutants'] if j['split']=='evaluation']
    else: jobs=[j for j in plan['jobs'] if j['role']=='fault_evaluation']
    if args.ids:
        ids=set(args.ids.split(','))
        jobs=[j for j in jobs if j['id'] in ids]
        if len(jobs)!=len(ids): raise ValueError('Unknown or non-evaluation mutant ID')
    seed=(63000 if args.corpus=='model' else 81000) if args.stage=='diagnostic' else 91000
    if not 1<=args.episodes<=(100 if args.stage=='diagnostic' else 200):
        raise ValueError('Episode count outside reserved seed range')
    output=args.output or CAMP/'diagnostics'/args.corpus
    protocol=dict(corpus=args.corpus,stage=args.stage,episodes=args.episodes,seed=seed,
                  ids=[j['id'] for j in jobs],trajectories=args.trajectories,plan_sha256=sha(CAMP/'manifest.json'))
    if output.exists():
        if not (output/'protocol.json').exists() or read(output/'protocol.json')!=protocol:
            raise ValueError('Use a new output directory for changed evaluation settings')
    else: save(output/'protocol.json',protocol)
    results=[]
    references={}
    for j in jobs:
        if args.corpus=='model':
            source_id=j['source_id']
            source_path=Path(j['source_model'])
            source_hash=j['source_sha256']
            mutant_path=corpus/j['path']
            mutant_hash=j['digest']
            kind='portable'
        else:
            source_id=j['paired_control']
            source_path=CAMP/'runs'/source_id/'best_model.zip'
            mutant_path=CAMP/j['output']/'best_model.zip'
            for path in [source_path,mutant_path]:
                if not (path.parent/'status.json').exists() or read(path.parent/'status.json')['status']!='complete':
                    raise ValueError('Train missing/incomplete fault/control first: '+str(path))
            source_hash,mutant_hash=sha(source_path),sha(mutant_path)
            kind='sac'
        if source_id not in references:
            references[source_id]=evaluate_cached(source_path,output/source_id,args.episodes,seed,'sac',source_hash,args.trajectories)
        observed=evaluate_cached(mutant_path,output/j['id'],args.episodes,seed,kind,mutant_hash,args.trajectories)
        stats=paired(references[source_id],observed)
        stats.update(id=j['id'],operator=j['operator'],paired_control=source_id,episodes=args.episodes)
        results.append(stats)
        save(output/'results.json',results)
        print(f"{j['id']}: mean return {stats['mutant_mean_return']:.2f}, paired drop {stats['mean_paired_return_drop']:.2f}",flush=True)
    save(output/'status.json',dict(status='complete',evaluated=len(results)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',choices=['model','fault'],default='model')
    p.add_argument('--stage',choices=['diagnostic','final'],default='diagnostic')
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--ids')
    p.add_argument('--trajectories',action='store_true')
    p.add_argument('--output',type=Path)
    main(p.parse_args())
