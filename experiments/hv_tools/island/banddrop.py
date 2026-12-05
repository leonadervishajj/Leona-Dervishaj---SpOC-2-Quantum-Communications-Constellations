import sys,json,glob,numpy as np
sys.path.insert(0,'experiments/hv_tools'); sys.path.insert(0,'.')
import struct_cma_v12 as v12
from common import udp
base,lo,hi,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
d=json.load(open(base)); X=d[0]["decisionVector"]
F=np.array([udp.fitness(x)[:2] for x in X])
keep=[(x,f) for x,f in zip(X,F) if not (lo<=f[1]<hi)]
drop_structs={tuple(int(t) for t in x[10:16]) for x,f in zip(X,F) if lo<=f[1]<hi}
pool=[]
seen=set()
for p in glob.glob('/tmp/gs/**/*.jsonl',recursive=True):
    for l in open(p):
        try: r=json.loads(l)
        except: continue
        if "J1" not in r or "J2" not in r or not (lo<=r["J2"]<hi): continue
        k=tuple(int(t) for t in r["x"][10:16])
        if k in drop_structs: continue
        kk=v12.vector_key(r["x"])
        if kk in seen: continue
        seen.add(kk); pool.append(r)
pool.sort(key=lambda r:r["J1"])
# DP over keep + pool estimates
P=np.array([f for _,f in keep]+[[r["J1"],r["J2"]] for r in pool])
sel=v12.best_subset_2d(P,100)
vec=[]
for i in sel:
    if i<len(keep): vec.append(keep[i][0])
    else:
        x=pool[i-len(keep)]["x"]; f=udp.fitness(x)
        if f[2]<=0 and f[3]<=0: vec.append(x)
for x,_ in keep:
    if len(vec)>=100: break
    if x not in vec: vec.append(x)
for r in pool:
    if len(vec)>=100: break
    f=udp.fitness(r["x"])
    if f[2]<=0 and f[3]<=0 and r["x"] not in vec: vec.append(r["x"])
d[0]["decisionVector"]=vec[:100]
Fv=np.array([udp.fitness(x)[:2] for x in vec[:100]])
print(f"band {lo}-{hi}: kept {len(keep)} pool {len(pool)} injected {sum(1 for i in sel if i>=len(keep))} hv {v12.hv2d(Fv[v12.best_subset_2d(Fv,100)]):.9f} n={len(vec[:100])}")
json.dump(d,open(out,'w'))
