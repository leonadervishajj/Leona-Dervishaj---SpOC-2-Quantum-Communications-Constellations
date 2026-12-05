import sys, json
sys.path.insert(0,'/tmp/repo/r/experiments/hv_tools')
from common import udp
src, out = sys.argv[1], sys.argv[2]
d=json.load(open(src)); o=d[0] if isinstance(d,list) else d
with open(out,'a') as f:
    for x in o['decisionVector']:
        fit=udp.fitness(x)
        if fit[2]<=0 and fit[3]<=0:
            f.write(json.dumps({"x":x,"J1":fit[0],"J2":fit[1],"front":fit[0]})+"\n")
