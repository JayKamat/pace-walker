import numpy as np, json, sys
sys.argv=[sys.argv[0],"100","x"]
exec(open(sys.argv[0].replace("dump_routes","jobs")).read().split("sw = pd.read_csv")[0])
W0,N0=331900.0,4678800.0
st,gl=(97,7),(97,187); out={"job":"A","crs":"EPSG:26919","status":"ILLUSTRATIVE slope-risk curve (prototype), lambda=100 m","routes":{}}
for G,name in ((G0,"shortest"),(G1,"least_cost")):
    _,pr=dijkstra(G,indices=idx[st],return_predecessors=True); L,P,yx=stats(path(pr,idx[gl]))
    out["routes"][name]={"length_m":round(L,1),"p_fall_illustrative":round(float(P),3),
      "en":[[W0+x*C+1, N0-y*C-1] for y,x in yx.tolist()]}
json.dump(out,open("data/interim/quincy/job_A_routes.json","w"))
print({k:(v["length_m"],len(v["en"])) for k,v in out["routes"].items()})
