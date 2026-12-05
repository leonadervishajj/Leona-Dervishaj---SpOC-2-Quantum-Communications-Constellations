import sys,json,numpy as np
sys.path.insert(0,'experiments/hv_tools'); sys.path.insert(0,'.')
import phase_search_v13 as v13, geometry_scan_v13b as gs
from common import udp
d=json.load(open(sys.argv[1])); X=d[0]["decisionVector"]
F=[udp.fitness(x)[:2] for x in X]; h=X[int(np.argmin([f[0] for f in F]))]
rng=np.random.default_rng(int(sys.argv[2]))
structs=[(9,9,9,5),(9,9,10,4),(10,9,9,4),(9,10,9,4),(10,10,9,4),(9,9,8,5),(9,9,9,6),(10,9,10,4),(9,9,7,5)]
out=open('/tmp/gs/pool/v13_worker_headexp%s.jsonl'%sys.argv[2],'a')
for S1,P1,S2,P2 in structs[int(sys.argv[2])::int(sys.argv[3]) if len(sys.argv)>3 else 2]:
    N=S1*P1+S2*P2
    if N>139: continue
    for F1 in [1]:
      for F2 in range(0,S2):
        x=np.array(h,float); x[10],x[11],x[12],x[13],x[14],x[15]=S1,P1,F1,S2,P2,F2
        try:
            G=int(sys.argv[4]) if len(sys.argv)>4 else 16; j,y,_=v13.phase_optimum(x,G,12*G,6,rng)
        except Exception as e: print("err",e); continue
        if y is None: continue
        j2,y2=gs.tune(np.array(y),j,600,rng)
        print(f"S1P1={S1}x{P1} S2P2F2={S2}x{P2}/{F2} N={N} J2={N/100:.2f} J1={j:.5f} tuned={j2:.5f} (head 0.71870)",flush=True)
        out.write(json.dumps({"x":list(map(float,y2)),"J1":float(j2),"J2":N/100,"front":0.7187})+"\n"); out.flush()
