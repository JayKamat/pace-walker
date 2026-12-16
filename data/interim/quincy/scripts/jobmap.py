import numpy as np, pandas as pd, sys
sys.argv=[sys.argv[0],"100",sys.argv[1]]
src=open(sys.argv[0].replace("jobmap","jobs")).read().split("best=[]")[0]
exec(src)
from pace.play import quincy_map
W0,N0=331900.0,4678800.0
def en(yx): return W0+yx[:,1]*C+1, N0-yx[:,0]*C-1
jobs={"A":((97,7),(97,187))}
routes=[];points=[]
for k,(st,gl) in jobs.items():
    si,gi=idx[st],idx[gl]
    for G,lab,col in ((G0,"shortest","#d64541"),(G1,"least cost (λ=100)","#1f6feb")):
        _,pr=dijkstra(G,indices=si,return_predecessors=True); L,P,yx=stats(path(pr,gi))
        e,n=en(yx); print(k,lab,round(L),round(P,3))
        routes.append((f"job {k} {lab}: {L:.0f} m, P(fall) {P:.2f}",col if k=="A" else ("#8e2b26" if col=="#d64541" else "#0b3d91"),e,n))
    se,sn=en(np.array([st])); ge,gn=en(np.array([gl]))
    points+= [(f"{k} start",se[0],sn[0]),(f"{k} goal",ge[0],gn[0])]
    print(k,"start",se[0],sn[0],"goal",ge[0],gn[0])
sw=pd.read_csv(sys.argv[2])
quincy_map(sys.argv[3] if len(sys.argv)>3 else "data/interim/quincy/jobs_map.png",None,sw.to_dict("records"),
  "Quincy jobs: shortest vs least-cost route (ILLUSTRATIVE risk curve; simulation only)",routes,points)
