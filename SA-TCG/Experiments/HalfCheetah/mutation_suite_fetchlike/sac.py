"""Local SAC training and reproducible evaluation; no API or LLM dependencies."""
import argparse
import csv
import copy
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'cache/matplotlib'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def evaluate(model, output, episodes, seed, env_id, trajectories=False, video=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    env = gym.make(env_id, render_mode='rgb_array' if video else None)
    rows = []
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=seed+i)
            initial_qpos = env.unwrapped.data.qpos.copy()
            initial_qvel = env.unwrapped.data.qvel.copy()
            initial_time = float(env.unwrapped.data.time)
            start_x = float(initial_qpos[0])
            rng = np.random.default_rng(seed+i+1000000)
            observations, actions, rewards, velocities, terms, truncs = [obs.copy()], [], [], [], [], []
            writer = None
            try:
                if video and i == 0:
                    import imageio.v2 as imageio
                    writer = imageio.get_writer(output/'episode_0000.mp4', fps=env.metadata['render_fps'], macro_block_size=1)
                    writer.append_data(env.render())
                while True:
                    action = (rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                              if model is None else model.predict(obs, deterministic=True)[0])
                    obs, reward, terminated, truncated, info = env.step(action)
                    if not np.isfinite(obs).all() or not np.isfinite(reward):
                        raise FloatingPointError('Non-finite environment trajectory')
                    observations.append(obs.copy())
                    actions.append(action.copy())
                    rewards.append(float(reward))
                    velocities.append(float(info['x_velocity']))
                    terms.append(terminated)
                    truncs.append(truncated)
                    if writer is not None:
                        writer.append_data(env.render())
                    if terminated or truncated:
                        break
            finally:
                if writer is not None:
                    writer.close()
            rows.append(dict(seed=seed+i, episode_return=sum(rewards), length=len(rewards),
                             mean_velocity=float(np.mean(velocities)),
                             displacement=float(env.unwrapped.data.qpos[0])-start_x,
                             mean_squared_action=float(np.mean(np.square(actions)))))
            if trajectories:
                directory = output/'trajectories'
                directory.mkdir(exist_ok=True)
                np.savez_compressed(directory/f'episode_{i:04d}.npz', observation=observations,
                                    action=actions, reward=rewards, x_velocity=velocities,
                                    terminated=terms, truncated=truncs, seed=seed+i,
                                    initial_qpos=initial_qpos, initial_qvel=initial_qvel, initial_time=initial_time)
        with (output/'episodes.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        returns = [r['episode_return'] for r in rows]
        summary = dict(episodes=episodes, seed_start=seed, env_id=env_id,
                       policy='random_uniform' if model is None else 'deterministic_sac',
                       mean_return=float(np.mean(returns)), std_return=float(np.std(returns)),
                       mean_velocity=float(np.mean([r['mean_velocity'] for r in rows])),
                       mean_displacement=float(np.mean([r['displacement'] for r in rows])))
        save(output/'summary.json', summary)
        return summary
    finally:
        env.close()


class TrainingMonitor(Monitor):
    def __init__(self,env,filename,config):
        super().__init__(env,filename)
        self.threshold=config.get('success_return_threshold',3000.0)

    def step(self,action):
        obs,reward,terminated,truncated,info=super().step(action)
        if terminated or truncated:
            total=self.episode_returns[-1]
            if not np.isfinite(total):
                raise FloatingPointError('Non-finite training episode return')
            info['training_return']=total
            info['training_success']=bool(total>=self.threshold)
        return obs,reward,terminated,truncated,info


class Validation(BaseCallback):
    def __init__(self, config, output):
        super().__init__()
        self.c, self.output = config, output
        self.best, self.history = -np.inf, []
        self.successes=0
        self.completed_episodes=0
        self.target=config.get('successful_episodes')
        self.last_eval = self.last_checkpoint = 0
        self.last_progress = time.perf_counter()
        self.last_progress_step = 0

    def _on_step(self):
        step = self.num_timesteps
        for index,(done,info) in enumerate(zip(self.locals['dones'],self.locals['infos'])):
            if not done:
                continue
            self.completed_episodes+=1
            success=bool(info['training_success'])
            self.successes+=int(success)
            row=dict(timesteps=step,env_index=index,episode=self.completed_episodes,
                     episode_return=info['training_return'],length=info['episode']['l'],
                     success=success,successful_episodes=self.successes)
            with (self.output/'training_episodes.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row)+'\n')
            save(self.output/'training_success.json',self.summary())
            print(f'Training episodes={self.completed_episodes}, reward-qualified episodes={self.successes}' + (f'/{self.target}' if self.target is not None else ' (diagnostic only)'),flush=True)
        if self.target is not None and self.successes>=self.target:
            print('STOP: successful training episode target reached.',flush=True)
            return False
        now = time.perf_counter()
        if now - self.last_progress >= 30:
            rate = (step-self.last_progress_step)/(now-self.last_progress)
            print(f'Progress steps={step}/{self.c.get("total_timesteps")}, success target={self.target}: {rate:.1f} env steps/s',flush=True)
            with (self.output/'speed.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'timesteps':step,'recent_steps_per_second':rate})+'\n')
            self.last_progress, self.last_progress_step = now, step
        if step-self.last_checkpoint >= self.c['checkpoint_freq']:
            self.last_checkpoint = step
            self.model.save(self.output/'checkpoints'/f'sac_{step}')
        if step-self.last_eval >= self.c['eval_freq']:
            self.validate_now()
        return True

    def summary(self):
        return dict(successful_episodes=self.successes,completed_training_episodes=self.completed_episodes,
                    target_successful_episodes=self.target,
                    target_reached=self.target is not None and self.successes>=self.target,
                    success_return_threshold=self.c.get('success_return_threshold',3000.0),
                    timesteps=self.num_timesteps)

    def validate_now(self):
        step=self.num_timesteps
        self.last_eval = step
        started = time.perf_counter()
        # Separate actor copy: never move the live training policy/optimizer.
        eval_actor = copy.deepcopy(self.model.actor).to('cpu')
        eval_actor.set_training_mode(False)
        metrics = evaluate(eval_actor, self.output/'validation'/f'step_{step}',
                           self.c['validation_episodes'], self.c['validation_seed'], self.c['env_id'])
        metrics['evaluation_seconds'] = time.perf_counter()-started
        metrics['timesteps'] = step
        self.history.append(metrics)
        save(self.output/'validation_history.json', self.history)
        if metrics['mean_return'] > self.best:
            self.best = metrics['mean_return']
            self.model.save(self.output/'best_model')
            save(self.output/'best_validation.json', metrics)
        print(f"Validation {step}: mean return {metrics['mean_return']:.2f}", flush=True)



def train(c, output):
    if c['device'].startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Run setup_gpu.ps1 first, or explicitly choose --device cpu.')
    if c.get('n_envs',1) < 1:
        raise ValueError('n_envs must be positive')
    budget=c.get('total_timesteps')
    target=c.get('successful_episodes')
    if (budget is None and target is None) or (budget is not None and budget<1) or (target is not None and target<1):
        raise ValueError('Positive step cap and/or successful episode target required')
    if min(c['eval_freq'],c['checkpoint_freq'])<1 or not np.isfinite(c.get('success_return_threshold',3000.0)):
        raise ValueError('Invalid validation frequency or success threshold')
    validation_seeds = set(range(c['validation_seed'],c['validation_seed']+c['validation_episodes']))
    test_seeds = set(range(c['test_seed'],c['test_seed']+c['test_episodes']))
    if min(c['validation_episodes'],c['test_episodes']) < 1 or validation_seeds & test_seeds:
        raise ValueError('Positive, disjoint validation/test seed sets required')
    output.mkdir(parents=True, exist_ok=False)
    for folder in ['checkpoints','source']:
        (output/folder).mkdir()
    for pattern in ['*.py','*.json','*.txt','*.ps1','*.md']:
        for file in ROOT.glob(pattern):
            shutil.copy2(file,output/'source'/file.name)
    save(output/'config.json', c)
    save(output/'runtime.json', {'python':sys.version, 'executable':sys.executable,
         'device_requested':c['device'], 'cuda_available':torch.cuda.is_available(),
         'torch_cuda_version':torch.version.cuda,
         'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
         'packages':{p:importlib.metadata.version(p) for p in ['torch','numpy','gymnasium','mujoco','stable-baselines3']}})
    torch.set_num_threads(c['torch_threads'])
    (output/'monitor').mkdir()
    def factory(index):
        return lambda: TrainingMonitor(gym.make(c['env_id']), str(output/'monitor'/f'env_{index}.monitor.csv'),c)
    env = DummyVecEnv([factory(i) for i in range(c.get('n_envs',1))])
    model = None
    started = time.perf_counter()
    try:
        model = SAC('MlpPolicy', env, seed=c['seed'], device=c['device'],
                    policy_kwargs={'net_arch':c['net_arch']}, verbose=0,
                    **{k:c[k] for k in ['learning_rate','buffer_size','learning_starts','batch_size',
                                       'gamma','tau','ent_coef','train_freq','gradient_steps']})
        model.set_logger(configure(str(output/'training_log'), ['csv']))
        print(f'Actual training device: {model.device}; replay capacity: {c["buffer_size"]}', flush=True)
        ratio = c['gradient_steps']/(c['train_freq']*c.get('n_envs',1)) if c['gradient_steps'] != -1 else 1
        print(f'Environments: {env.num_envs}; gradient updates per transition: {ratio}; evaluation: CPU',flush=True)
        save(output/'status.json', {'status':'training'})
        callback=Validation(c,output)
        model.learn(budget if budget is not None else sys.maxsize, callback=callback, log_interval=10)
        stop=callback.summary()
        stop['step_cap']=budget
        stop['reason']='success_target' if stop['target_reached'] else 'step_limit'
        save(output/'training_stop.json',stop)
        print('Training stopped: '+json.dumps(stop),flush=True)
        if not callback.history or callback.last_eval!=model.num_timesteps:
            callback.validate_now()
        model.save(output/'final_model')
        model.save_replay_buffer(output/'replay_buffer.pkl')
        learning_s = time.perf_counter()-started
        save(output/'status.json', {'status':'evaluating'})
        best = SAC.load(output/'best_model.zip', device='cpu')
        trained = evaluate(best,output/'test_best',c['test_episodes'],c['test_seed'],c['env_id'],trajectories=True)
        random = evaluate(None,output/'test_random',c['test_episodes'],c['test_seed'],c['env_id'],trajectories=True)
        result = dict(trained=trained, random=random, training_stop=stop, learning_and_validation_seconds=learning_s,
                      total_seconds=time.perf_counter()-started, training_timesteps=model.num_timesteps,
                      selection='Highest validation mean return; held-out test is never used for selection')
        save(output/'results.json', result)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        history = json.loads((output/'validation_history.json').read_text())
        fig, ax = plt.subplots()
        ax.plot([r['timesteps'] for r in history],[r['mean_return'] for r in history])
        ax.set(xlabel='Environment steps',ylabel='Validation mean return',title='HalfCheetah-v5 SAC')
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(output/'learning_curve.png',dpi=160)
        plt.close(fig)
        save(output/'status.json',{'status':'complete','timesteps':model.num_timesteps,'training_stop':stop})
        print(json.dumps(result,indent=2),flush=True)
        print(f'COMPLETE: {output}',flush=True)
    except BaseException as exc:
        save(output/'status.json',{'status':'failed_or_interrupted','error':repr(exc)})
        if model is not None:
            model.save(output/'interrupted_model')
        raise
    finally:
        env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate'])
    p.add_argument('--config',type=Path,default=ROOT/'config.json')
    p.add_argument('--output',type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--timesteps',type=int,help='Optional step cap')
    p.add_argument('--successful-episodes',type=int)
    p.add_argument('--success-return-threshold',type=float)
    p.add_argument('--model',type=Path)
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--video',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'])
    args = p.parse_args()
    c = json.loads(args.config.read_text(encoding='utf-8'))
    if args.device is not None: c['device']=args.device
    if args.command=='train':
        if args.seed is not None: c['seed']=args.seed
        if args.timesteps is not None: c['total_timesteps']=args.timesteps
        if args.successful_episodes is not None: c['successful_episodes']=args.successful_episodes
        if args.success_return_threshold is not None: c['success_return_threshold']=args.success_return_threshold
        output = args.output or ROOT/'runs'/(datetime.now().strftime('%Y%m%d_%H%M%S')+f"_seed{c['seed']}")
        train(c,output.resolve())
    else:
        if not args.model or not args.output or args.episodes < 1:
            p.error('Evaluation requires --model, --output and positive --episodes')
        torch.set_num_threads(c['torch_threads'])
        model = SAC.load(args.model,device=c['device'])
        print(evaluate(model,args.output,args.episodes,50000 if args.seed is None else args.seed,
                       c['env_id'],trajectories=True,video=args.video))
