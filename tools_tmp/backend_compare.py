"""Compare the Python and C++ backends on random clouds; save the results."""
import platform, sys, time
import numpy as np
import ellphi
from ellphi import coef_from_cov, pdist_tangency, tangency, has_cpp_backend
from ellphi.grad import pdist_tangency_grad
import ellphi.grad as G
assert has_cpp_backend()
print(platform.platform(), sys.version.split()[0], "numpy", np.__version__, ellphi.build_info())
out = {}
def rd(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-300))
for d in (2, 3, 5):
    worst = {"pdist": 0.0, "nan": 0}
    for seed in range(30):
        rng = np.random.default_rng([d, seed])
        n = 25
        X = rng.uniform(-10, 10, (n, d))
        M = rng.standard_normal((n, d, d)); S = M @ M.transpose(0, 2, 1) + 10.0 ** rng.uniform(-3, 0) * np.eye(d)
        c = coef_from_cov(X, S)
        p = pdist_tangency(c, backend="python", parallel=False)
        q = pdist_tangency(c, backend="cpp", parallel=False)
        worst["pdist"] = max(worst["pdist"], rd(p, q)); worst["nan"] += int(np.isnan(p).sum() + np.isnan(q).sum())
        out[f"d{d}_{seed}"] = q; out[f"py_d{d}_{seed}"] = p; out[f"coef_d{d}_{seed}"] = c
    print("d", d, "max relative difference of distances, python vs cpp:", worst)
    methods = ("brentq+newton", "brentq", "bisect")
    for m in methods:
        w = [0, 0, 0]
        for i in range(0, 24):
            a = tangency(c[i], c[i + 1], method=m, backend="python"); b = tangency(c[i], c[i + 1], method=m, backend="cpp")
            w = [max(w[0], abs(a.t - b.t) / a.t), max(w[1], np.max(np.abs(a.point - b.point))), max(w[2], abs(a.mu - b.mu))]
        print("   tangency", m, "rel t %.2g  abs point %.2g  abs mu %.2g" % tuple(w))
rng = np.random.default_rng(7); n = 60
X = rng.uniform(-10, 10, (n, 3)); M = rng.standard_normal((n, 3, 3)); c = coef_from_cov(X, M @ M.transpose(0, 2, 1) + .1 * np.eye(3))
g = rng.standard_normal(n * (n - 1) // 2)
res = {}
for b in ("python", "cpp"):
    t = time.perf_counter()
    if b == "python":
        import ellphi._tangency_cpp as T
        lib, T._LIB = T._LIB, None
    D, vjp = pdist_tangency_grad(c); V = vjp(g)
    if b == "python": T._LIB = lib
    res[b] = (D, V, time.perf_counter() - t)
print("grad: rel dist %.2g, rel vjp (max norm) %.2g, seconds python %.3f cpp %.4f" % (rd(res["python"][0], res["cpp"][0]), np.max(np.abs(res["python"][1] - res["cpp"][1])) / np.max(np.abs(res["python"][1])), res["python"][2], res["cpp"][2]))
out["grad_d"], out["grad_v"] = res["cpp"][:2]
n = 80; X = rng.uniform(-10, 10, (n, 2)); M = rng.standard_normal((n, 2, 2)); c = coef_from_cov(X, M @ M.transpose(0, 2, 1) + .1 * np.eye(2))
for b in ("python", "cpp"):
    t = time.perf_counter(); pdist_tangency(c, backend=b, parallel=False); print("pdist n=80", b, "%.3f s" % (time.perf_counter() - t))
np.savez(sys.argv[1], **out)
