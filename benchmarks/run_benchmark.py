"""Benchmark ANIS on non-convergent learning systems (reproduces docs/ANIS.md)."""
import time
import numpy as np
import stratchaos as sc

def resid(ctrl,steps,x0=None):
    s=ctrl.initial(); r=[]
    for t in range(steps):
        s=ctrl.step(s); r.append(np.linalg.norm(ctrl.g(s[:ctrl._n])))
    return np.array(r)
b=sc.bilinear(); g=sc.cournot()
cases=[('Cournot gradient learning, a(a-c)=2.7',sc.GradientPlay(g,2.7,proportional=True)),
('Cournot, 3 firms, a=1.9',sc.GradientPlay(sc.cournot(n_firms=3),1.9,proportional=True)),
('Bilinear zero-sum, GDA eta=0.1',sc.GradientPlay(b,0.1)),
('RPS, MWU eta=0.1, eps=0',sc.MultiplicativeWeights(sc.rps(0),0.1)),
('RPS, MWU eta=0.1, eps=0.3',sc.MultiplicativeWeights(sc.rps(0.3),0.1)),
('Matching pennies, MWU eta=0.3',sc.MultiplicativeWeights(sc.matching_pennies(),0.3)),
('Sato RPS (0.5,-0.5), replicator',sc.Replicator(sc.sato_rps(0.5,-0.5),dt=0.1)),
('Random 8x8 game, Q-learning (seed 0)',sc.BoltzmannQ(sc.random_game(8,-0.8,0),0.3,20)),
('Random 8x8 game, Q-learning (seed 1)',sc.BoltzmannQ(sc.random_game(8,-0.8,1),0.3,20)),
('Random 8x8 game, Q-learning (seed 5)',sc.BoltzmannQ(sc.random_game(8,-0.8,5),0.3,50)),
('Already stable: RPS MWU eps=-0.3',sc.MultiplicativeWeights(sc.rps(-0.3),0.1)),
('Already stable: Cournot a=1.5',sc.GradientPlay(g,1.5,proportional=True))]
rows=[]
for name,d in cases:
    t0=time.time()
    beh=sc.classify(d)
    r0=resid(sc.SpectralController(d),4000); r1=resid(sc.ANIS(d),4000)
    hit=np.argmax(r1<1e-8) if np.any(r1<1e-8) else None
    rows.append((name,beh,r0[-1],r1[-1],hit))
    print(f'{name:42s} | {beh:28s} | open {r0[-1]:.1e} | ANIS {r1[-1]:.1e} | steps to 1e-8: {hit} ({time.time()-t0:.0f}s)',flush=True)

