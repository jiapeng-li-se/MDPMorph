"""Mutation of the deterministic action path, preserving SB3 preprocessing."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from stable_baselines3 import A2C, SAC

OPERATORS=['GF','WS','NEB','NAI','NS','LD','LA','AFR']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_model(path,algorithm):
    return {'A2C':A2C,'SAC':SAC}[algorithm].load(path,device='cpu')

def parts(policy,algorithm):
    if algorithm=='SAC': return policy.actor.latent_pi,policy.actor.mu
    return policy.mlp_extractor.policy_net,policy.action_net

def set_sequence(policy,algorithm,seq):
    if algorithm=='SAC': policy.actor.latent_pi=seq
    else: policy.mlp_extractor.policy_net=seq

def check_arch(policy,algorithm):
    seq,out=parts(policy,algorithm)
    assert len(seq)==4 and isinstance(seq[0],nn.Linear) and isinstance(seq[2],nn.Linear)
    assert isinstance(seq[1],(nn.ReLU,nn.Tanh)) and type(seq[1])==type(seq[3])
    assert seq[2].in_features==seq[2].out_features==seq[0].out_features==out.in_features
    return seq,out

def structural(policy,algorithm,spec):
    seq,_=check_arch(policy,algorithm)
    layers=list(seq.children())
    if spec['operator']=='LD': layers[2:4]=[nn.Identity(),nn.Identity()]
    elif spec['operator']=='AFR': layers[2*spec['layer']+1]=nn.Identity()
    elif spec['operator']=='LA':
        width=seq[0].out_features
        at=2*spec['layer']+2
        layers[at:at]=[nn.Linear(width,width),copy.deepcopy(seq[1])]
    set_sequence(policy,algorithm,nn.Sequential(*layers))

def action_digest(policy,algorithm):
    seq,out=parts(policy,algorithm)
    h=hashlib.sha256(str(seq).encode())
    for module in (seq,out):
        for k,t in module.state_dict().items():
            h.update(k.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def mutate(policy,algorithm,op,rng):
    policy=copy.deepcopy(policy).to('cpu')
    seq,out=check_arch(policy,algorithm)
    layer=int(rng.integers(2)); linear=seq[layer*2]
    width=linear.out_features; neuron=int(rng.integers(width))
    following=seq[2] if layer==0 else out
    spec=dict(operator=op,layer=layer,neuron=neuron)
    with torch.no_grad():
        if op=='GF':
            flat=linear.weight.view(-1); indices=rng.choice(len(flat),max(1,int(.05*len(flat))),replace=False)
            sigma=float(flat.std(unbiased=False))*.5
            flat[indices]+=torch.tensor(rng.normal(0,sigma,len(indices)),dtype=flat.dtype)
            spec.update(indices=indices.tolist(),sigma=sigma)
        elif op=='WS':
            perm=rng.permutation(linear.in_features)
            linear.weight[neuron]=linear.weight[neuron,perm].clone(); spec['permutation']=perm.tolist()
        elif op=='NEB': following.weight[:,neuron]=0
        elif op=='NAI': linear.weight[neuron]*=-1; linear.bias[neuron]*=-1
        elif op=='NS':
            pair=rng.choice(width,2,replace=False).tolist()
            linear.weight[pair]=linear.weight[pair[::-1]].clone(); linear.bias[pair]=linear.bias[pair[::-1]].clone()
            spec['pair']=pair
        elif op in ['LD','AFR','LA']:
            structural(policy,algorithm,spec)
            if op=='LD': spec['layer']=1
            if op=='LA':
                seq,_=parts(policy,algorithm); added=seq[2*layer+2]
                added.weight.copy_(torch.eye(width)+torch.tensor(rng.normal(0,.01,(width,width)),dtype=added.weight.dtype))
                added.bias.zero_()
                spec['initialization']='I+N(0,0.01^2), zero bias, same hidden activation'
        else: raise ValueError(op)
    policy.set_training_mode(False)
    return policy,spec

class MutantPolicy:
    def __init__(self,policy): self.policy=policy
    def predict(self,observation,deterministic=True):
        if not deterministic: raise ValueError('Deterministic mutant evaluation only')
        return self.policy.predict(observation,deterministic=True)
    @classmethod
    def load(cls,path,expected_sha=None):
        if expected_sha and sha(path)!=expected_sha: raise ValueError('Mutant file changed')
        artifact=torch.load(path,map_location='cpu',weights_only=True)
        source=Path(artifact['source_model'])
        if sha(source)!=artifact['source_sha256']: raise ValueError('Source checkpoint changed')
        policy=load_model(source,artifact['algorithm']).policy
        if artifact['spec']['operator'] in ['LD','LA','AFR']:
            structural(policy,artifact['algorithm'],artifact['spec'])
        policy.load_state_dict(artifact['state'],strict=True)
        policy.set_training_mode(False)
        if action_digest(policy,artifact['algorithm'])!=artifact['action_digest']:
            raise ValueError('Action path checksum mismatch')
        return cls(policy)

def save_mutant(path,policy,spec,source,algorithm):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()},
                    spec=spec,source_model=str(Path(source).resolve()),source_sha256=sha(source),
                    algorithm=algorithm,action_digest=action_digest(policy,algorithm)),path)
