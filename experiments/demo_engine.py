"""The author's gradient/VP-SDE components, with Algorithm1's offline prior."""
import torch

from tracer.decision import seed_all


def optimize(proxy, initial, lr, steps):
    proxy.eval().requires_grad_(False)
    candidate = initial.detach().clone().requires_grad_()
    optimizer = torch.optim.Adam([candidate],lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        candidate.grad, = torch.autograd.grad(-proxy(candidate).sum(),candidate)
        optimizer.step()
    return candidate.detach()


@torch.no_grad()
def sample_prior(prior, pseudo, condition_value, seed, steps=1000, noise_fraction=.6, gamma=2., lamda=0.):
    seed_all(seed)
    prior.eval()
    count = len(pseudo)
    device = pseudo.device
    noise_time = torch.full((count,1),noise_fraction,device=device)
    x,_,_,_ = prior.gen_sde.base_sde.sample(noise_time,pseudo,return_noise=True)
    condition = torch.full((count,),condition_value,device=device)
    total_time = float(prior.gen_sde.T.cpu())
    delta = total_time/steps
    ts = torch.linspace(0,1,steps+1)*total_time
    t = torch.zeros(count,1,device=device)
    next_t = torch.zeros_like(t)
    start = int(round(steps*(1-noise_fraction)))
    for step in range(start,steps):
        t.fill_(float(ts[step]))
        mu = prior.gen_sde.mu(t,x,condition,lmbd=lamda,gamma=gamma)
        sigma = prior.gen_sde.sigma(t,x,lmbd=lamda)
        x = x+delta*mu+delta**.5*sigma*torch.randn_like(x)
        if step<steps-1:
            next_t.fill_(float(ts[step+1]))
            prior.gen_sde.mu(next_t,x,condition,lmbd=lamda,gamma=gamma)
            next_sigma = prior.gen_sde.sigma(next_t,x,lmbd=lamda)
            x = x+(next_sigma-sigma)/2*delta**.5*torch.randn_like(x)
    return x
