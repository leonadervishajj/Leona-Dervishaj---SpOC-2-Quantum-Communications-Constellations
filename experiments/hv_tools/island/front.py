import json,sys,numpy as np
sys.path.insert(0,'experiments/hv_tools'); sys.path.insert(0,'.')
from common import udp
d=json.load(open(sys.argv[1]))
X=d[0]["decisionVector"]
F=np.array([udp.fitness(np.array(x))[:2] for x in X])
o=np.argsort(F[:,0]); F=F[o]; X=[X[i] for i in o]
for i,(f,x) in enumerate(zip(F,X)):
    N1=x[10]*x[11]; N2=x[13]*x[14]
    print(f"{i:3d} f1={f[0]:.5f} f2={f[1]:.5f} S1P1F1={x[10:13]} S2P2F2={x[13:16]} N={N1:.0f}/{N2:.0f} eta={x[4]:.1f}/{x[9]:.1f} a={x[0]:.4f}/{x[5]:.4f} i={x[2]:.3f}/{x[7]:.3f}")
