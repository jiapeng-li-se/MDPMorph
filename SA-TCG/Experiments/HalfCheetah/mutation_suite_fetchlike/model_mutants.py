"""Eight model-level operators; 20 independent source policies; frozen 80/80 split."""
import argparse
import copy
import hashlib
import json

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from mutation_campaign import ROOT,CAMP,checked_plan,read,save,sha

OPERATORS=['GF','WS','NEB','NAI','NS','LD','LA','AFR']


def digest(state,spec):
    h=hashlib.sha256(json.dumps(spec,sort_keys=True).encode())
    for key,value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


class MutantPolicy:
    """Deterministic actor-only inference; load .pt files with this class, not SAC.load."""
    def __init__(self,state,spec): self.state,self.spec=state,spec

    @classmethod
    def load(cls,path,expected_digest=None):
        b=torch.load(path,map_location='cpu',weights_only=True)
        computed=digest(b['state'],b['spec'])
        if computed!=b['digest'] or (expected_digest and computed!=expected_digest):
            raise ValueError('Mutant artifact hash mismatch')
        return cls(b['state'],b['spec'])

    def predict(self,observation,deterministic=True):
        if not deterministic: raise ValueError('Mutants support deterministic evaluation only')
        x=torch.as_tensor(observation,dtype=torch.float32)
        single=x.ndim==1
        if single: x=x.unsqueeze(0)
        if x.shape[-1]!=17: raise ValueError('Expected standard HalfCheetah-v5 17D observations')
        s,p=self.state,self.spec
        with torch.no_grad():
            for layer in range(2):
                if p.get('delete_layer')!=layer:
                    x=torch.nn.functional.linear(x,s[f'w{layer}'],s[f'b{layer}'])
                    if p.get('remove_activation')!=layer: x=x.relu()
                if p.get('add_after')==layer:
                    x=torch.nn.functional.linear(x,s['added_w'],s['added_b']).relu()
            action=torch.nn.functional.linear(x,s['w2'],s['b2']).tanh().numpy()
        return (action[0] if single else action),None


def extract(model):
    actor=model.actor
    if not isinstance(actor.latent_pi[1],torch.nn.ReLU) or not isinstance(actor.latent_pi[3],torch.nn.ReLU):
        raise ValueError('Expected two ReLU hidden layers')
    layers=[actor.latent_pi[0],actor.latent_pi[2],actor.mu]
    if [(x.in_features,x.out_features) for x in layers]!=[(17,128),(128,128),(128,6)]:
        raise ValueError('Unexpected source actor architecture')
    if not np.all(model.action_space.low==-1) or not np.all(model.action_space.high==1):
        raise ValueError('Expected standard action bounds')
    return {f'{key}{i}':getattr(layer,name).detach().cpu().clone()
            for i,layer in enumerate(layers) for key,name in [('w','weight'),('b','bias')]}


def mutate(original,op,rng):
    s,spec=copy.deepcopy(original),{}
    layer=int(rng.integers(2))
    neuron=int(rng.integers(128))
    detail=dict(layer=layer,neuron=neuron)
    if op=='GF':
        flat=s[f'w{layer}'].reshape(-1)
        indices=rng.choice(len(flat),max(1,int(.05*len(flat))),replace=False)
        sigma=float(flat.std(unbiased=False))*.5
        flat[indices]+=torch.tensor(rng.normal(0,sigma,len(indices)),dtype=flat.dtype)
        detail.update(indices=indices.tolist(),sigma=sigma)
    elif op=='WS':
        perm=rng.permutation(s[f'w{layer}'].shape[1])
        s[f'w{layer}'][neuron]=s[f'w{layer}'][neuron,perm].clone()
        detail['permutation']=perm.tolist()
    elif op=='NEB': s[f'w{layer+1}'][:,neuron]=0
    elif op=='NAI':
        s[f'w{layer}'][neuron]*=-1
        s[f'b{layer}'][neuron]*=-1
    elif op=='NS':
        pair=rng.choice(128,2,replace=False).tolist()
        s[f'w{layer}'][pair]=s[f'w{layer}'][pair[::-1]].clone()
        s[f'b{layer}'][pair]=s[f'b{layer}'][pair[::-1]].clone()
        detail['pair']=pair
    elif op=='LD':
        spec['delete_layer']=1
        detail={'skip_affine_and_relu':1}
    elif op=='LA':
        spec['add_after']=layer
        s['added_w']=torch.eye(128)+torch.tensor(rng.normal(0,.01,(128,128)),dtype=torch.float32)
        s['added_b']=torch.zeros(128)
        detail={'add_after':layer,'initialization':'I+N(0,0.01^2); zero bias; ReLU'}
    elif op=='AFR':
        spec['remove_activation']=layer
        detail={'remove_relu':layer}
    else: raise ValueError(op)
    return s,spec,detail


def source_ready(source):
    from pathlib import Path
    path=Path(source['model'])
    if not path.exists(): raise FileNotFoundError(f'Train missing source first: {path}')
    if source['reused']:
        if sha(path)!=source['reused']['sha256']: raise ValueError('Reused source changed')
        run=Path(source['reused']['original_run'])
    else: run=path.parent
    if read(run/'status.json')['status']!='complete': raise ValueError(f'Source not complete: {run}')
    if not source['reused']:
        config=read(run/'config.json')
        stop=read(run/'training_stop.json')
        if config.get('successful_episodes') is not None or stop['reason']!='step_limit' or stop['timesteps']!=config['total_timesteps']:
            raise ValueError(f'Source did not complete fixed training budget: {run}')
    return path


def generate():
    plan=checked_plan()
    out=CAMP/'model_level'
    if out.exists(): raise FileExistsError('Frozen corpus exists; refusing overwrite')
    for source in plan['sources']: source_ready(source)
    torch.set_num_threads(1)
    out.mkdir(parents=True)
    entries,seen=[],set()
    for source in plan['sources']:
        path=source_ready(source)
        model=SAC.load(path,device='cpu')
        if model.seed!=source['seed']: raise ValueError('Source training seed mismatch')
        if plan['base_budget_steps'] is not None and model.num_timesteps>plan['base_budget_steps']: raise ValueError('Source exceeds short training budget')
        if source['reused'] and model.num_timesteps!=source['reused']['selected_step']:
            raise ValueError('Wrong reused checkpoint step')
        original=extract(model)
        env=gym.make('HalfCheetah-v5')
        observations=[]
        try:
            for seed in range(61000,61002):
                obs,_=env.reset(seed=seed)
                for _ in range(1000):
                    observations.append(obs.copy())
                    obs,_,terminated,truncated,_=env.step(model.predict(obs,deterministic=True)[0])
                    if terminated or truncated: break
        finally: env.close()
        probes=np.asarray(observations)
        reference=model.predict(probes,deterministic=True)[0]
        exported=MutantPolicy(original,{}).predict(probes)[0]
        np.testing.assert_allclose(exported,reference,atol=2e-6,rtol=2e-6)
        np.savez_compressed(out/(source['id']+'_probe.npz'),observation=probes)
        rng=np.random.default_rng(plan['mutation_seed']+source['seed'])
        signatures={}
        for op in OPERATORS:
            state,spec,detail=mutate(original,op,rng)
            h=digest(state,spec)
            if h in seen: raise ValueError('Duplicate parameter artifact: do not pad counts with duplicates')
            seen.add(h)
            mid=f"{op}_seed{source['seed']}"
            file=out/source['split']/(mid+'.pt')
            file.parent.mkdir(exist_ok=True)
            torch.save(dict(state=state,spec=spec,digest=h),file)
            actions=MutantPolicy.load(file,h).predict(probes)[0]
            if not np.isfinite(actions).all() or (np.abs(actions)>1).any(): raise ValueError('Invalid mutant actions')
            signature=hashlib.sha256(np.round(actions,5).tobytes()).hexdigest()
            duplicate=signatures.get(signature)
            signatures.setdefault(signature,mid)
            entries.append(dict(id=mid,operator=op,split=source['split'],
                source_id=source['id'],source_model=str(path),source_sha256=sha(path),
                source_step=model.num_timesteps,path=str(file.relative_to(out)),digest=h,
                parameters=detail,spec=spec,probe_max_action_delta=float(np.max(np.abs(actions-reference))),
                probe_same_signature_as=duplicate,export_max_error=float(np.max(np.abs(exported-reference)))))
        print('Generated 8 mutants from '+source['id'],flush=True)
    assert len(entries)==160 and len(seen)==160
    assert all(sum(e['operator']==op for e in entries)==20 for op in OPERATORS)
    assert sum(e['split']=='threshold_train' for e in entries)==80
    assert not {e['source_id'] for e in entries if e['split']=='threshold_train'} & {
        e['source_id'] for e in entries if e['split']=='evaluation'}
    save(out/'manifest.json',dict(status='generated',count=160,threshold_train=80,evaluation=80,
         plan_sha256=sha(CAMP/'manifest.json'),mutants=entries,
         finite_probes_do_not_prove_equivalence_or_inequivalence=True))


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    generate()
