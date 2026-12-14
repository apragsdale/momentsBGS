import numpy as np, warnings, time, sys
import momentsBGS as mb
from momentsBGS import multipop
warnings.simplefilter("ignore")
TH=1e-3; nus=[1.0,2.0]
g = float(sys.argv[1]); Oref = int(sys.argv[2]); mig = float(sys.argv[3])
m=[[0,mig],[mig/2,0]]
def stats(y):
    v = y.basis.vars
    fs = {"DD00": v.D[0]**2, "DD11": v.D[1]**2, "DD01": v.D[0]*v.D[1], "Dz00": v.D[0]*v.P[0]*v.Q[0],
          "pi2_00": (1-v.P[0]**2)*(1-v.Q[0]**2)/16, "H00": (1-v.P[0]**2)/4, "H01": (1-v.P[0]*v.P[1])/4, "dl": (v.P[0]-v.P[1])/2}
    return {k: y.expectation(f) for k, f in fs.items()}
t=time.time(); ref = stats(multipop.steady_state(Oref, npops=2, nu=nus, gamma=g, rho=1.0, theta=TH, m=m, closure="truncate"))
print(f"g={g} m={mig} ref truncate O={Oref} ({time.time()-t:.0f}s):", {k: f"{x:.4e}" for k, x in ref.items()})
for O in (4, 8, 12, 16, 20, 28):
    y = stats(multipop.steady_state(O, npops=2, nu=nus, gamma=g, rho=1.0, theta=TH, m=m))
    print(f"  extrapolate O={O}:", {k: f"{y[k]/ref[k]-1:+.0e}" for k in ref})
