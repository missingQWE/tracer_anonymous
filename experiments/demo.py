"""Portable adapters for the external DEMO implementation.

Pass --demo-root pointing to the official source directory containing nets.py,
my_model.py and util.py. That checkout and its compatible PyTorch Lightning
requirements are external dependencies; no upstream weights are bundled.
The offline-prior mode trains only on visible offline rows. The optional full
mode also trains a target prior using proxy-labelled pseudo designs.
"""

import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tracer.decision import seed_all
from tracer.storage import atomic_json, atomic_torch, load_torch
from .demo_engine import optimize, sample_prior


def require_external_source(root):
    """Load user-supplied upstream code, never a historical experiment directory."""
    from tracer.storage import file_hash
    root = Path(root).resolve()
    for name in ("nets.py", "my_model.py", "util.py"):
        if not (root / name).is_file():
            raise ValueError("--demo-root must contain the upstream " + name)
    try:
        import pytorch_lightning
    except ImportError as error:
        raise RuntimeError("DEMO requires the upstream-compatible PyTorch Lightning environment") from error
    for name in ("nets", "my_model", "util"):
        module = sys.modules.get(name)
        if module is not None:
            origin = Path(module.__file__).resolve()
            if root not in origin.parents:
                raise RuntimeError("A conflicting external module is loaded: " + name)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return {"external_demo/"+p.relative_to(root).as_posix(): file_hash(p)
            for p in sorted(root.rglob("*.py")) if ".git" not in p.parts}


def rng_state():
    return dict(torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy_rng=np.random.get_state(), python_rng=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch_rng'].cpu())
    if torch.cuda.is_available() and state['cuda_rng']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])

SETTINGS = dict(proxy_epochs=2000, proxy_lr=5e-05, proxy_batch=128, proxy_weight_decay=0.0, proxy_hidden=1024, target_search_steps=100, target_search_lr=0.01, diffusion_epochs=1000, diffusion_lr=0.001, diffusion_batch=256, diffusion_hidden=1024, validation_ratio=0.1, condition_dropout=0.15, beta_min=0.01, beta_max=2.0, T0=1.0, temp='90', gamma=2.0, lamda=0.0, sampling_steps=1000, edit_t=0.4, edit_condition=1.5, output_count=128)

def train_proxy(data, seed, directory, device='cpu'):
    from my_model import SimpleMLP
    seed_all(seed)
    model = SimpleMLP(data.data.x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-05, betas=(0.9, 0.999), weight_decay=0.0)
    x = torch.as_tensor(data.data.x, device=device)
    y = torch.as_tensor(data.data.y, device=device)
    permutation = torch.randperm(len(x))
    x, y = (x[permutation], y[permutation])
    resume = directory / 'proxy_resume.pt'
    best_file = directory / 'proxy_best.pt'
    begin, best_pcc, history = (0, -1.0, [])
    if resume.exists():
        saved = load_torch(resume, device=device)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        begin, best_pcc, history = (saved['epoch'], saved['best_pcc'], saved['history'])
        restore_rng(saved)
    for epoch in range(begin, SETTINGS['proxy_epochs']):
        lr = 5e-05 * (1 + math.cos(math.pi * epoch / SETTINGS['proxy_epochs'])) / 2
        for group in optimizer.param_groups:
            group['lr'] = lr
        permutation = torch.randperm(len(x))
        model.train()
        losses = []
        for indices in permutation.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(x[indices]) - y[indices]) ** 2)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite DEMO proxy loss')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(batch) for batch in x.split(4096)]).reshape(-1)
            centered_p, centered_y = (pred - pred.mean(), y.reshape(-1) - y.mean())
            pcc = float((centered_p * centered_y).sum() / torch.sqrt((centered_p.square().sum() + 1e-12) * (centered_y.square().sum() + 1e-12)))
        history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), train_pcc=pcc, lr=lr))
        if pcc > best_pcc:
            best_pcc = pcc
            atomic_torch(best_file, {'state_dict': model.state_dict(), 'epoch': epoch + 1, 'pcc': pcc})
        atomic_torch(resume, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1, best_pcc=best_pcc, history=history, **rng_state()))
        atomic_json(directory / 'proxy_epochs.json', history)
        atomic_json(directory / 'progress.json', dict(stage='proxy', epochs=SETTINGS['proxy_epochs'], **history[-1]))
        print('DEMO_PROXY_EPOCH', json.dumps(history[-1]), flush=True)
    model.load_state_dict(load_torch(best_file, device=device)['state_dict'])
    return model.eval()

def pseudo_target(data, proxy, seed, directory, device='cpu'):
    destination = directory / 'pseudo_target.npz'
    if destination.exists():
        with np.load(destination) as source:
            return (source['x'], source['pred_y'])
    seed_all(seed + 1)
    proxy.requires_grad_(False)
    order = torch.argsort(-torch.as_tensor(data.data.y.reshape(-1), device=device)).cpu().numpy()
    parts, values = ([], [])
    for rows in np.array_split(order, math.ceil(len(order) / 256)):
        x = torch.as_tensor(data.data.x[rows], device=device).clone().requires_grad_()
        optimizer = torch.optim.Adam([x], lr=0.01)
        for step in range(100):
            optimizer.zero_grad(set_to_none=True)
            (-proxy(x).sum()).backward()
            optimizer.step()
        with torch.no_grad():
            parts.append(x.cpu().numpy())
            values.append(proxy(x).reshape(-1).cpu().numpy())
    x, y = (np.concatenate(parts), np.concatenate(values))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise FloatingPointError('Nonfinite DEMO pseudo targets')
    np.savez(destination, x=x, pred_y=y, source_rows=order)
    atomic_json(directory / 'pseudo_target_protocol.json', {'intermediate_oracle_calls': 0, 'labels': 'proxy predictions', 'rows': len(x), 'search': 'official independent per-design Adam, vectorized in chunks of 256', 'source_row_order': 'descending existing offline labels'})
    return (x, y)

def diffusion_data(data, target_x, target_y, seed, target=False):
    from util import get_weights
    seed_all(seed)
    permutation = np.arange(len(data.data.x))
    np.random.shuffle(permutation)
    x, y = (data.data.x[permutation], data.data.y[permutation])
    weights = get_weights(y, temp='90')
    order = np.argsort(-y, axis=0).reshape(-1)
    x, y, weights = (x[order], y[order], weights[order])
    np.random.shuffle((order := np.arange(len(x))))
    x, y, weights = (x[order], y[order], weights[order])
    if target:
        x, y = (target_x, target_y.reshape(-1, 1))
        weights = get_weights(y, temp='90')
        size = len(x) // 3
        order = np.arange(size)
        np.random.shuffle(order)
        x, y, weights = (x[order], y[order], weights[order])
    split = len(x) - int(len(x) * 0.1)
    arrays = [torch.from_numpy(np.asarray(array, dtype=np.float32)) for array in (x, y, weights)]
    return (TensorDataset(*(array[:split] for array in arrays)), TensorDataset(*(array[split:] for array in arrays)))

def make_diffusion(task, name):
    from nets import DiffusionScore
    return DiffusionScore(taskname=name, task=task, learning_rate=0.001, hidden_size=1024, vtype='gaussian', beta_min=0.01, beta_max=2.0, simple_clip=False, T0=1.0, debias=False, dropout_p=0.15)

def train_diffusion(data, task, name, seed, target_x, target_y, directory, target=False, fast_check=False, device='cpu'):
    import pytorch_lightning as pl
    stage = 'target_diffusion' if target else 'source_diffusion'
    destination = directory / stage
    destination.mkdir(parents=True, exist_ok=True)
    train, valid = diffusion_data(data, target_x, target_y, seed, target)
    train_loader = DataLoader(train, batch_size=256, num_workers=0, pin_memory=True)
    valid_loader = DataLoader(valid, batch_size=256, num_workers=0, pin_memory=True)
    model = make_diffusion(task, name)

    class Progress(pl.Callback):

        def on_train_epoch_end(self, trainer, module):
            metrics = {k: float(v.detach()) for k, v in trainer.callback_metrics.items()}
            atomic_json(directory / 'progress.json', dict(stage=stage, epoch=trainer.current_epoch + 1, epochs=SETTINGS['diffusion_epochs'], metrics=metrics))

        def on_save_checkpoint(self, trainer, module, checkpoint):
            checkpoint['experiment_rng'] = rng_state()

        def on_load_checkpoint(self, trainer, module, checkpoint):
            if 'experiment_rng' in checkpoint:
                restore_rng(checkpoint['experiment_rng'])
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=destination / 'checkpoints', filename='best', monitor='elbo_estimator', mode='min', save_last=True, save_top_k=1)
    trainer = pl.Trainer(accelerator='gpu' if torch.device(device).type == 'cuda' else 'cpu', devices=1, max_epochs=SETTINGS['diffusion_epochs'], logger=pl.loggers.CSVLogger(str(destination), name='csv', version=0), callbacks=[checkpoint, Progress()], enable_progress_bar=False, log_every_n_steps=10, num_sanity_val_steps=0, inference_mode=False, fast_dev_run=fast_check)
    last = destination / 'checkpoints/last.ckpt'
    trainer.fit(model, train_loader, valid_loader, ckpt_path=str(last) if last.exists() else None)
    if fast_check:
        return (model.to(device).eval(), None)
    saved = load_torch(last, device=device)
    model.load_state_dict(saved['state_dict'])
    return (model.to(device).eval(), last)

@torch.no_grad()
def edit(source, target, target_x, seed, count=128, steps=1000, device='cpu'):
    seed_all(seed)
    device = device
    initial = torch.as_tensor(target_x[:count], device=device)
    t_prop = 0.4
    noise_time = torch.full((count, 1), t_prop, device=device)
    x, _, _, _ = source.gen_sde.base_sde.sample(noise_time, initial, return_noise=True)
    condition = torch.full((count,), 1.5, device=device)
    delta = float(target.gen_sde.T.cpu()) / steps
    ts = torch.linspace(0, 1, steps + 1) * float(target.gen_sde.T.cpu())
    t, next_t = (torch.zeros(count, 1, device=device), torch.zeros(count, 1, device=device))
    for step in range(int(steps * (1 - t_prop)), steps):
        t.fill_(float(ts[step]))
        mu = target.gen_sde.mu(t, x, condition, lmbd=0.0, gamma=2.0)
        sigma = target.gen_sde.sigma(t, x, lmbd=0.0)
        x = x + delta * mu + delta ** 0.5 * sigma * torch.randn_like(x)
        if step < steps - 1:
            next_t.fill_(float(ts[step + 1]))
            target.gen_sde.mu(next_t, x, condition, lmbd=0.0, gamma=2.0)
            sigma_next = target.gen_sde.sigma(next_t, x, lmbd=0.0)
            x = x + (sigma_next - sigma) / 2 * delta ** 0.5 * torch.randn_like(x)
    return x


def recommend(task, directory, method):
    """Train the selected prior from fresh weights and freeze its final 128 designs."""
    from .protocol import ANT, DKITTY, SUP, TF8, TF10
    aliases = {ANT: 'ant', DKITTY: 'dkitty', SUP: 'superconductor',
               TF8: 'tf-bind-8', TF10: 'tf-bind-10'}
    if task.key not in aliases:
        raise ValueError('No external DEMO task alias is defined for ' + task.key)
    device = task.device
    seed = task.config['seed']
    shape = (len(task.data.x),) + tuple(task.data.metadata['encoded_shape'])
    native_view = SimpleNamespace(x=task.data.x.reshape(shape), y=task.data.y,
                is_discrete=task.data.metadata['space']=='discrete', name=task.key)
    proxy = train_proxy(task, seed, directory, device=device)
    if method == 'demo_offline_prior':
        prior, _ = train_diffusion(task, native_view, aliases[task.key], seed,
                                   None, None, directory, target=False, device=device)
        prior.eval().requires_grad_(False)
        labels = torch.as_tensor(task.data.y.reshape(-1), device=device)
        starts = torch.argsort(-labels)[:128]
        initial = torch.as_tensor(task.data.x, device=device)[starts]
        learning_rate = .1 if native_view.is_discrete else .001
        pseudo = optimize(proxy, initial, learning_rate, 100)
        designs = sample_prior(prior, pseudo, float(labels.max()), seed,
                               steps=1000, noise_fraction=.6, gamma=2., lamda=0.)
    elif method == 'demo_full':
        target_x, target_y = pseudo_target(task, proxy, seed, directory, device=device)
        source, _ = train_diffusion(task, native_view, aliases[task.key], seed,
                                   target_x, target_y, directory, device=device)
        target, _ = train_diffusion(task, native_view, aliases[task.key], seed,
                                   target_x, target_y, directory, target=True, device=device)
        source.eval().requires_grad_(False)
        target.eval().requires_grad_(False)
        designs = edit(source, target, target_x, seed, count=128, steps=1000, device=device)
    else:
        raise ValueError('Unknown DEMO prior variant')
    if designs.shape != (128, task.data.x.shape[1]) or not torch.isfinite(designs).all():
        raise FloatingPointError('DEMO must deliver 128 finite normalized designs')
    atomic_torch(directory / 'recommendations.pt', dict(normalized=designs.cpu(),
                 decoded=task.decode(designs.cpu().numpy()), method=method,
                 frozen_before_oracle=True, source_prior_only=method=='demo_offline_prior'))
    return designs.detach()
