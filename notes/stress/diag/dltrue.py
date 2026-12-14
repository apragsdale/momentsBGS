import numpy as np, warnings, time, sys
from scipy.sparse.linalg import eigs
import momentsBGS as mb
from momentsBGS import multipop
warnings.simplefilter("ignore")
TH=1e-3; m=[[0,1.0],[0.5,0]]; nus=[1.0,2.0]
g = float(sys.argv[1])
for cl, O in [(c, int(o)) for c, o in (a.split(":") for a in sys.argv[2:])]:
    b = mb.MultiBasis(O, 2, cl)
    A, _ = multipop.generator(b, nus, g, 1.0, TH, None, m)
    t = time.time()
    w, V = eigs(A.tocsc(), k=10, sigma=0.0, which="LM")
    i = np.argsort(-w.real)
    k = b.index(("Hl", "d", (0, 0)))
    # dl weight: dl entry relative to the left-locus one-locus entries of that eigenvector
    left = [j for j, key in enumerate(b) if key.family == "Hl"]
    # dl entry relative to the largest entry of the eigenvector
    out = [f"{w[j].real:.3f}(dl {abs(V[k, j]) / np.abs(V[:, j]).max():.2f})" for j in i]
    print(f"g={g} {cl} O={O} ({time.time()-t:.0f}s): " + " ".join(out), flush=True)
