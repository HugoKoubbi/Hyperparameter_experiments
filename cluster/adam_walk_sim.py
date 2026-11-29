"""Adam on one coordinate, simulated: what makes the weights random-walk, and what the measured step sizes allow.

Per coordinate the gradient is g_t = mu_t + n_t (n unit-variance noise: Gaussian or Student-t; mu the per-coordinate
mean, constant or rotating with a persistence time). Adam (beta1 0.9, beta2 0.95, bias-corrected) gives U_t. Reported:
  rms(U)   per-step size (pure noise, Gaussian: sqrt((1-b1)/(1+b1)) = 0.229; heavy tails lower it)
  c        effective step of the walk: sqrt(<(sum_t U_t)^2> / N) over N = 2800 steps (pure noise: 1)
  N_eff    c^2 / rms(U)^2: steps over which updates stay correlated (pure momentum noise: (1+b1)/(1-b1) = 19)
Compared with the runs (cluster/weight_equilibrium.py): rms(U) 0.19-0.22, c 0.86-1.03, N_eff 16-24 (QKV late 32).

  .venv/bin/python cluster/adam_walk_sim.py   # -> results/weight_equilibrium/adam_walk_sim.json
"""
import json
from pathlib import Path

import numpy as np

rng=np.random.default_rng(0)
b1,b2,eps=0.9,0.95,1e-8
def sim(r=0.0,dist='gauss',df=3,N=3000,C=4000,persist=None,radial=0.0):
    # per-coordinate gradient g = mu_t + noise; mu = r (constant sign per coord) or a mean that rotates (AR(1) with persistence)
    m=np.zeros(C);v=np.zeros(C);S=np.zeros(C);us=[]
    mu=r*np.sign(rng.standard_normal(C))
    for t in range(1,N+1):
        if persist: mu=mu*(1-1/persist)+r*np.sqrt(2/persist)*rng.standard_normal(C)
        if dist=='gauss': n=rng.standard_normal(C)
        else: n=rng.standard_t(df,C)/np.sqrt(df/(df-2))
        g=mu+n
        m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
        u=(m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps)
        if t>200: S+=u; us.append(np.sqrt(np.mean(u*u)))
    n=N-200
    return np.mean(us), np.sqrt(np.mean(S*S)/n)
out = {'pure_noise_rms_u': float(np.sqrt((1 - b1) / (1 + b1))), 'rows': []}
print('pure-noise prediction rms(u)=', out['pure_noise_rms_u'])
for dist,df in (('gauss',0),('t',5),('t',3),('t',2.5)):
    for r in (0,0.03,0.1,0.3):
        a,c=sim(r,dist,df)
        out['rows'].append({'noise': f'{dist}{df or ""}', 'r': r, 'persist': None, 'rms_u': float(a), 'c': float(c)})
        print(f'{dist}{df or ""} r={r:<5} rms(u)={a:.3f} c(walk, N=2800)={c:.2f}  N_eff=c^2/rms^2={c*c/a/a:.1f}')
print('rotating mean (persistence 100 steps), gauss:')
for r in (0.1,0.3,1.0):
    a,c=sim(r,'gauss',persist=100); out['rows'].append({'noise': 'gauss', 'r': r, 'persist': 100, 'rms_u': float(a), 'c': float(c)}); print(f'   r={r} rms(u)={a:.3f} c={c:.2f} N_eff={c*c/a/a:.1f}')

Path(__file__).resolve().parent.parent.joinpath('results/weight_equilibrium/adam_walk_sim.json').write_text(json.dumps(out, indent=1) + '\n')
