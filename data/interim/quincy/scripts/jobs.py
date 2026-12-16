import numpy as np, pandas as pd, json, sys
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
z = np.load("data/raw/quincy/quincy_600m.npz")["z"].astype(float)
C = 2
H, W = 300, 300
zc = z[:600, :600].reshape(H, C, W, C).mean(axis=(1, 3))
gy, gx = np.gradient(zc, float(C)); s = np.degrees(np.arctan(np.hypot(gx, gy)))
def risk(s, p0=1e-4, s50=30.0):  # prototype's ILLUSTRATIVE slope curve, not learned
    a = np.log(p0/(1-p0)); b = -a/s50; p = 1/(1+np.exp(-(a+b*s))); return np.clip(p,1e-6,1-1e-9)
r = -np.log1p(-risk(s))
idx = np.arange(H*W).reshape(H, W)
def graph(lam):
    rows, cols, w = [], [], []
    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
        m = C*np.hypot(dy, dx)
        ys = slice(max(0,-dy), H-max(0,dy)); xs = slice(max(0,-dx), W-max(0,dx))
        yt = slice(max(0,dy), H-max(0,-dy)); xt = slice(max(0,dx), W-max(0,-dx))
        rows.append(idx[ys,xs].ravel()); cols.append(idx[yt,xt].ravel()); w.append((m + lam*r[yt,xt]).ravel())
    return coo_matrix((np.concatenate(w),(np.concatenate(rows),np.concatenate(cols))),shape=(H*W,H*W)).tocsr()
def path(pred, g):
    p=[g]
    while pred[p[-1]]>=0: p.append(pred[p[-1]])
    return p[::-1]
def stats(p):
    yx=np.array(np.unravel_index(p,(H,W))).T
    L=float(np.sum(C*np.hypot(*np.diff(yx,axis=0).T))); R=float(r.flat[p[1:]].sum())
    return L, 1-np.exp(-R), yx
lam = float(sys.argv[1]) if len(sys.argv)>1 else 100.0
G0, G1 = graph(1e-3), graph(lam)
sw = pd.read_csv(sys.argv[2]); green = sw[sw.falls==0]
cent = [((r_+15)//C, (c_+15)//C) for r_, c_ in zip(green.row, green.col)]
best=[]
for st in cent:
    si=idx[st]
    d0,p0=dijkstra(G0,indices=si,return_predecessors=True)
    d1,p1=dijkstra(G1,indices=si,return_predecessors=True)
    for gl in cent:
        gi=idx[gl]; straight=C*np.hypot(st[0]-gl[0],st[1]-gl[1])
        if not 250<=straight<=450: continue
        L0,P0,_=stats(path(p0,gi)); L1,P1,_=stats(path(p1,gi))
        best.append(dict(start=st,goal=gl,L0=L0,P0=P0,L1=L1,P1=P1))
df=pd.DataFrame(best); df["dL"]=df.L1/df.L0-1; df["gain"]=df.P0-df.P1
cand=df[(df.dL<0.3)].sort_values("gain",ascending=False)
print(cand.head(8).round(3).to_string())
