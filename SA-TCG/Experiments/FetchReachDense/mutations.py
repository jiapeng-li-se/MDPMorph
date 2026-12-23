"""Auditable model mutations of the frozen deterministic SAC actor (no retraining)."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from common import ROOT, make_env, write_json

BASE = ROOT / 'runs/20260925_090248_v4_seed42/best_model.zip'
OUT = ROOT / 'mutants/model_level'


def digest(state, spec):
    h = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


class MutantPolicy:
    """Portable inference artifact. Deliberately excludes unused critic/log_std."""
    def __init__(self, state, spec):
        self.state, self.spec = state, spec

    @classmethod
    def load(cls, path):
        bundle = torch.load(path, map_location='cpu', weights_only=True)
        if digest(bundle['state'], bundle['spec']) != bundle['digest']:
            raise ValueError('Artifact integrity mismatch')
        return cls(bundle['state'], bundle['spec'])

    def predict(self, obs, deterministic=True):
        if not deterministic:
            raise ValueError('These artifacts implement deterministic evaluation only')
        s, p = self.state, self.spec
        # Match SB3: cast each observation to float32 BEFORE subtraction.
        tensors = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in obs.items()}
        single = tensors['observation'].ndim == 1
        if single:
            tensors = {k: v.unsqueeze(0) for k, v in tensors.items()}
        with torch.no_grad():
            x = torch.cat((tensors['observation'], 10.0 *
                           (tensors['desired_goal'] - tensors['achieved_goal'])), dim=-1)
            for i in range(2):
                if p.get('delete_layer') != i:
                    x = torch.nn.functional.linear(x, s[f'w{i}'], s[f'b{i}'])
                    if p.get('remove_activation') != i:
                        x = torch.relu(x)
                if p.get('add_after') == i:
                    x = torch.relu(torch.nn.functional.linear(x, s['added_w'], s['added_b']))
            a = torch.tanh(torch.nn.functional.linear(x, s['w2'], s['b2'])).numpy()
        return (a[0] if single else a), None


def baseline(path=BASE):
    env = make_env()
    model = SAC.load(path, env=env, device='cpu')
    actor = model.actor
    assert str(actor.latent_pi[1]) == 'ReLU()' and str(actor.latent_pi[3]) == 'ReLU()'
    assert getattr(actor.features_extractor, 'displacement_scale', None) == 10.0
    layers = [actor.latent_pi[0], actor.latent_pi[2], actor.mu]
    assert [(x.in_features, x.out_features) for x in layers] == [(13, 128), (128, 128), (128, 4)]
    state = {f'{key}{i}': getattr(layer, name).detach().cpu().clone()
             for i, layer in enumerate(layers) for key, name in [('w', 'weight'), ('b', 'bias')]}
    return model, env, state


def candidate(original, op, index, rng):
    s, spec, detail = copy.deepcopy(original), {}, {}
    layer = int(rng.integers(2))
    neuron = int(rng.integers(128))
    detail.update(layer=layer, neuron=neuron)
    if op == 'GF':
        # One matrix; 5% weights, Gaussian sigma=0.5*original matrix std.
        flat = s[f'w{layer}'].reshape(-1)
        positions = rng.choice(len(flat), max(1, int(.05 * len(flat))), replace=False)
        sigma = float(flat.std(unbiased=False)) * .5
        flat[positions] += torch.tensor(rng.normal(0, sigma, len(positions)), dtype=flat.dtype)
        detail.update(positions=positions.tolist(), sigma=sigma)
    elif op == 'WS':
        perm = rng.permutation(s[f'w{layer}'].shape[1])
        s[f'w{layer}'][neuron] = s[f'w{layer}'][neuron, perm].clone()
        detail['permutation'] = perm.tolist()
    elif op == 'NEB':
        s[f'w{layer+1}'][:, neuron] = 0
    elif op == 'NAI':
        # Invert PRE-activation, per Ma et al.; not post-ReLU negation.
        s[f'w{layer}'][neuron] *= -1
        s[f'b{layer}'][neuron] *= -1
    elif op == 'NS':
        pair = rng.choice(128, 2, replace=False).tolist()
        s[f'w{layer}'][pair] = s[f'w{layer}'][pair[::-1]].clone()
        s[f'b{layer}'][pair] = s[f'b{layer}'][pair[::-1]].clone()
        detail['pair'] = pair
    elif op == 'LA':
        # Declared Fetch adaptation: new square affine+ReLU, near identity.
        spec['add_after'] = layer
        s['added_w'] = torch.eye(128) + torch.tensor(rng.normal(0, .02, (128, 128)), dtype=torch.float32)
        s['added_b'] = torch.zeros(128)
        detail = {'add_after': layer, 'initialization': 'I + N(0,0.02^2); bias=0; ReLU'}
    elif op == 'LD':
        spec['delete_layer'] = 1  # Only hidden layer with equal input/output dimensions.
        detail = {'delete_affine_and_activation': 1}
    elif op == 'AFR':
        spec['remove_activation'] = index
        detail = {'remove_activation': index}
    else:
        raise ValueError(op)
    return s, spec, detail


def generate(preview=False):
    campaign = json.loads((ROOT/'mutants/model_bases/manifest.json').read_text(encoding='utf-8'))
    sources = campaign['sources']
    output = ROOT/'mutants/preview_seed42' if preview else OUT
    if preview:
        sources = [s for s in sources if s['seed']==42]
    missing = [s['model'] for s in sources if not Path(s['model']).exists()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} source models are not trained. Run fault_campaign.py run --campaign bases first.')
    for source in sources:
        status = Path(source['model']).parent/'status.json'
        if not status.exists() or json.loads(status.read_text())['status'] != 'complete':
            raise RuntimeError(f"Source training is not complete: {source['id']}")
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite frozen corpus: {output}')
    torch.set_num_threads(2)
    output.mkdir(parents=True)
    manifest, seen, source_records = [], set(), []
    operators = ['GF', 'WS', 'NEB', 'NAI', 'NS', 'LA', 'LD', 'AFR']
    for source in sources:
        model, env, original = baseline(Path(source['model']))
        try:
            probe = {k: [] for k in ('observation','achieved_goal','desired_goal')}
            for seed in range(61000,61010):
                obs, _ = env.reset(seed=seed)
                for _ in range(50):
                    for k in probe:
                        probe[k].append(obs[k].copy())
                    obs, _, _, _, _ = env.step(model.predict(obs, deterministic=True)[0])
            probe = {k:np.asarray(v) for k,v in probe.items()}
            reference = model.predict(probe, deterministic=True)[0]
            portable = MutantPolicy(original, {}).predict(probe)[0]
            np.testing.assert_allclose(portable, reference, atol=2e-6, rtol=2e-6)
            np.savez_compressed(output/(source['id']+'_probe.npz'), **probe)
            source_records.append(dict(source,
                sha256=hashlib.sha256(Path(source['model']).read_bytes()).hexdigest(),
                export_max_abs_error=float(np.max(np.abs(reference-portable)))))
            rng = np.random.default_rng(20260925 + source['seed'])
            signatures = {}
            for op in operators:
                for _ in range(10000):
                    state, spec, detail = candidate(original,op,int(rng.integers(2)),rng)
                    key = digest(state,spec)
                    if key not in seen:
                        break
                else:
                    raise RuntimeError('Unique mutant space exhausted')
                seen.add(key)
                mutant_id = f"{op}_seed{source['seed']}"
                path = output/source['split']/(mutant_id+'.pt')
                path.parent.mkdir(exist_ok=True)
                torch.save({'state':state,'spec':spec,'digest':key},path)
                action = MutantPolicy.load(path).predict(probe)[0]
                assert np.isfinite(action).all() and (np.abs(action)<=1).all()
                sig = hashlib.sha256(np.round(action[:,:3],5).tobytes()).hexdigest()
                collision = signatures.get(sig)
                signatures.setdefault(sig,mutant_id)
                manifest.append({'id':mutant_id,'operator':op,'split':source['split'],
                    'source_id':source['id'],'source_model':source['model'],
                    'source_sha256':source_records[-1]['sha256'],
                    'path':str(path.relative_to(output)), 'artifact_digest':key,
                    'parameters':detail,'inference_spec':spec,
                    'probe_max_xyz_action_delta':float(np.max(np.abs(action[:,:3]-reference[:,:3]))),
                    'probe_same_signature_as':collision})
        finally:
            env.close()
    summary = {'status':'preview_only' if preview else 'generated',
        'target_count':160,'count':len(manifest),
        'threshold_train':sum(m['split']=='threshold_train' for m in manifest),
        'evaluation':sum(m['split']=='evaluation' for m in manifest),
        'design':'One mutant per operator per independently trained base; group-disjoint split.',
        'probe_only_not_equivalence_proof':True,'sources':source_records,'mutants':manifest}
    if not preview:
        assert len(manifest)==160 and summary['threshold_train']==80 and summary['evaluation']==80
        assert all(sum(m['operator']==op for m in manifest)==20 for op in operators)
    write_json(output/'manifest.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('mutants','sources')},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Generate only eight smoke-test mutants from existing seed42')
    args = parser.parse_args()
    generate(args.preview)
