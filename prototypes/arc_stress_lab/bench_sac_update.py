import time, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
OBS, ACT, H, B = 40, 12, 256, 256
def mlp(i, o): return nn.Sequential(nn.Linear(i,H), nn.ReLU(), nn.Linear(H,H), nn.ReLU(), nn.Linear(H,o))
actor = mlp(OBS, 2*ACT); q1, q2 = mlp(OBS+ACT,1), mlp(OBS+ACT,1)
q1t, q2t = mlp(OBS+ACT,1), mlp(OBS+ACT,1); q1t.load_state_dict(q1.state_dict()); q2t.load_state_dict(q2.state_dict())
oa = torch.optim.Adam(actor.parameters(), 3e-4); oq = torch.optim.Adam(list(q1.parameters())+list(q2.parameters()), 3e-4)
N = 100_000
buf = [torch.randn(N,OBS), torch.randn(N,ACT), torch.randn(N,1), torch.randn(N,OBS), torch.zeros(N,1)]
def pi(o):
    mu, ls = actor(o).chunk(2,-1); std = ls.clamp(-5,2).exp()
    u = mu + std*torch.randn_like(mu); a = torch.tanh(u)
    lp = (-0.5*((u-mu)/std)**2 - std.log()).sum(-1,keepdim=True) - torch.log(1-a**2+1e-6).sum(-1,keepdim=True)
    return a, lp
def update():
    idx = torch.randint(0,N,(B,)); o,a,r,o2,d = [x[idx] for x in buf]
    with torch.no_grad():
        a2, lp2 = pi(o2); x2 = torch.cat([o2,a2],-1)
        y = r + 0.99*(1-d)*(torch.min(q1t(x2), q2t(x2)) - 0.2*lp2)
    x = torch.cat([o,a],-1); lq = F.mse_loss(q1(x),y) + F.mse_loss(q2(x),y)
    oq.zero_grad(); lq.backward(); oq.step()
    an, lp = pi(o); xn = torch.cat([o,an],-1); la = (0.2*lp - torch.min(q1(xn),q2(xn))).mean()
    oa.zero_grad(); la.backward(); oa.step()
    with torch.no_grad():
        for p,pt in zip(list(q1.parameters())+list(q2.parameters()), list(q1t.parameters())+list(q2t.parameters())): pt.mul_(0.995).add_(0.005*p)
for _ in range(50): update()
n=1000; t=time.perf_counter()
for _ in range(n): update()
dt=(time.perf_counter()-t)/n
print(f"threads={torch.get_num_threads()} SAC update {dt*1e3:.2f} ms")
print(f"1M steps at 1 update/step: {dt*1e6/3600:.2f} h of updates; at 20 updates/step (DroQ-style): {20*dt*1e6/3600:.1f} h")
