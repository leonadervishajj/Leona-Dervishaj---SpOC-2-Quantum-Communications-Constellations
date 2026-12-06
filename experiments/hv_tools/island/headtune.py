import sys,json,numpy as np
sys.path.insert(0,'experiments/hv_tools'); sys.path.insert(0,'.')
import geometry_scan_v13b as gs
from common import udp
rows=[json.loads(l) for f in sys.argv[1:-1] for l in open(f)]
rows=[r for r in rows if r["J2"]>1.175]; rows.sort(key=lambda r:r["J1"])
r=rows[0]; print("start",r["J1"],r["J2"],r["x"][10:16],flush=True)
rng=np.random.default_rng(int(sys.argv[-1]))
x=np.array(r["x"]); j=r["J1"]
out=open('/tmp/gs/pool/v13_worker_headtune%s.jsonl'%sys.argv[-1],'a')
for k in range(40):
    j,x=gs.tune(x,j,500,rng); x=np.array(x)
    print(k,f"J1={j:.6f}",flush=True)
    out.write(json.dumps({"x":list(map(float,x)),"J1":float(j),"J2":r["J2"],"front":0.7187})+"\n"); out.flush()
