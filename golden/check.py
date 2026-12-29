"""Recomputes the VGICP cases from the formulas of the paper and compares them with the C++ dump."""
import pathlib
import numpy as np

D = pathlib.Path(__file__).parent / "data"
load = lambda p: np.load(D / p)


def hat(v):
    x, y, z = v.T
    o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(-1, 3, 3)


frames = [
    {k: load(f"frames/{i:06d}/{k}.npy") for k in ["points", "covs", "normals", "knn_indices", "knn_sq_dists"]}
    for i in range(5)
]
maps = {}
for i in range(5):
    for r in ["0.5", "1.0"]:
        c, m, C = [load(f"frames/{i:06d}/voxelmap_{r}/{k}.npy") for k in ["coords", "means", "covs"]]
        maps[i, float(r)] = ({tuple(x): j for j, x in enumerate(c)}, m, C)

v = {p.stem: np.load(p) for p in (D / "vgicp").glob("*.npy")}
cpu, gpu, surf = [{p.stem: np.load(p) for p in (D / "vgicp" / k).glob("*.npy")} for k in ["cpu", "gpu", "gpu_surface"]]
rel = lambda a, b: np.abs(a - b).max() / max(np.abs(b).max(), 1e-12)

worst = {}
for n in range(len(v["target"])):
    index, means, covs = maps[v["target"][n], v["resolution"][n]]
    src = frames[v["source"][n]]
    T = np.linalg.inv(v["t_target"][n]) @ v["t_source"][n]
    R, t = T[:3, :3], T[:3, 3]
    q = src["points"] @ R.T + t
    ids = np.array([index.get(tuple(c), -1) for c in np.floor(q / v["resolution"][n]).astype(int)])
    ok = ids >= 0
    a, q, CA, mB, CB = src["points"][ok], q[ok], src["covs"][ok], means[ids[ok]], covs[ids[ok]]
    W = np.linalg.inv(CB + R @ CA @ R.T)
    e = mB - q
    I = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    Jt = np.concatenate([-hat(q), I], 2)
    Js = np.concatenate([R @ hat(a), -np.broadcast_to(R, I.shape)], 2)
    T2 = np.linalg.inv(v["t_target_eval"][n]) @ v["t_source_eval"][n]
    e2 = mB - (a @ T2[:3, :3].T + T2[:3, 3])
    mine = {
        "h_tt": np.einsum("nji,njk,nkl->il", Jt, W, Jt),
        "h_ts": np.einsum("nji,njk,nkl->il", Jt, W, Js),
        "h_ss": np.einsum("nji,njk,nkl->il", Js, W, Js),
        "b_t": np.einsum("nji,njk,nk->i", Jt, W, e),
        "b_s": np.einsum("nji,njk,nk->i", Js, W, e),
        "error": np.einsum("ni,nij,nj->", e, W, e),
        "num_inliers": ok.sum(),
        "eval_error": np.einsum("ni,nij,nj->", e2, W, e2),
    }
    for k, x in mine.items():
        worst.setdefault(f"numpy vs cpu {k}", []).append(rel(x, cpu[k][n]))
        worst.setdefault(f"gpu vs cpu {k}", []).append(rel(gpu[k][n], cpu[k][n]))
    worst.setdefault("overlap = inliers / points", []).append(abs(v["overlap"][n] - ok.mean()))
    worst.setdefault("overlap gpu vs cpu", []).append(abs(v["overlap_gpu"][n] - v["overlap"][n]))
for k, x in worst.items():
    print(f"{k:32s} max {np.max(x):.2e}  median {np.median(x):.2e}")
print("overlap range", v["overlap"].min(), v["overlap"].max(), "| surface inliers / plain", (surf["num_inliers"] / gpu["num_inliers"]).min())
print("points", [len(f["points"]) for f in frames], "| nan", sum(int(np.isnan(np.load(p)).any()) for p in D.rglob("*.npy")))
f = frames[0]
print("knn self first", (f["knn_indices"][:, 0] == np.arange(len(f["points"]))).mean(), "dist sorted", (np.diff(f["knn_sq_dists"]) >= 0).all())
print("tied knn distances", sum(int((np.diff(f["knn_sq_dists"]) == 0).any(1).sum()) for f in frames))
