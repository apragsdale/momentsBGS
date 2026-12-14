import numpy as np, warnings, time, sys
from scipy.sparse.linalg import eigs
import momentsBGS as mb
from momentsBGS import multipop
warnings.simplefilter("ignore")
TH=1e-3
g = float(sys.argv[1]); mig = sys.argv[2] == "mig"
m = [[0,1.0],[0.5,0]] if mig else None; nus=[1.0,2.0]
for O in [8, 12, 16, 20, 28]:
    b = mb.MultiBasis(O, 2, "extrapolate")
    A, _ = multipop.generator(b, nus, g, 1.0, TH, None, m)
    if A.shape[0] < 2500:
        ev = np.linalg.eigvals(A.toarray()); top = ev[np.argsort(-ev.real)[:3]]
    else:
        top = eigs(A, k=3, sigma=5.0, return_eigenvectors=False)
    print(f"g={g} {'mig' if mig else 'no-mig'} O={O} n={A.shape[0]}: largest Re eig {np.round(top.real,3)}", flush=True)
