"""Map-variant sweep: does a richer map than (centred orthogonal Procrustes + one global scale) raise swap transfer?
  python scripts/map_sweep.py --pairs p410_s143000__llama,p160_s143000__llama,p410_s4000__llama [--out-root ...]
  python scripts/map_sweep.py --summary-only
Per (pair, fact set in {exact, RA, R}): baseline layer pairs are chosen on VAL by plato.probe.compare (unrestricted and recipient mid-band);
every map variant is fit on TRAIN facts only and evaluated at those SAME layer pairs on the SAME test pairs (variant hyper-parameters such as ridge lambda,
rank are chosen on VAL, 1-token top-1 minus mean-key).  Output: <out>/<pair>.json, <out>/summary_*.txt.  Resumable per (pair, set); entry done = <out>/<NAME>.done.

Variants: v1 baseline | v2a norm-match (ridge on log donor norm) | v2b norm-match (recipient mean norm per relation) | v3 per-dim std match after rotation |
v4 whitened Procrustes (drop top-3 variance dims, z-score both sides, rotate, un-standardise) | v5 per-relation rotations (>=30 train facts else global) |
v6r8 / v6r32 rotation + low-rank ridge residual | v7 3-adjacent-donor-layer concat + semi-orthogonal Procrustes | v8a ridge affine | v8b ridge affine rescaled to the
recipient mean norm | v9 2-layer MLP (hidden 1024, AdamW wd, early stopping on val).  Controls (random orthogonal R, shuffled pairing) for v1, v2a, v2b, v4."""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import dynamics as D
from dynamics_hf import info_cached, view, REFS
from plato import ROOT
from plato.backends import open_lm
from plato.core import Swapper, apply_map, fit_map, make_pairs, random_R
from plato.facts import load_facts, split_by_subject
from plato.probe import Info, boot, compare, grid_for, swap_stats

DEV = "cuda"
OUT = f"{ROOT}/runs/map_sweep"
CACHE = f"{ROOT}/cache/mapsweep"
SWEEP_BS, TEST_BS = 256, 128
PAIRS = {  # name: (donor key, recipient key)
    "p410_s143000__llama": ("p410_143000", "llama"),
    "olm275_main__llama": ("olm275_main", "llama"),
    "p160_s143000__llama": ("p160_143000", "llama"),
    "p410_s4000__llama": ("p410_4000", "llama"),
    "llama__olm275_main": ("llama", "olm275_main"),
}
MODELS = {"p410_143000": "hf:EleutherAI/pythia-410m@step143000", "p410_4000": "hf:EleutherAI/pythia-410m@step4000",
          "p160_143000": "hf:EleutherAI/pythia-160m@step143000", "olm275_main": "hf:allenai/olmicro-275m-base@main", "llama": REFS["llama"]}
VARIANTS = ["v1_baseline", "v2a_norm_ridge", "v2b_norm_relmean", "v3_perdim_std", "v4_whitened", "v5_perrelation", "v6r8_lowrank", "v6r32_lowrank",
            "v7_multilayer", "v8a_ridge", "v8b_ridge_normed", "v9_mlp",
            "v10a_med_carry", "v10b_med_reg", "v10c_trim_carry", "v10d_trim_reg", "v11_scaled_procrustes", "v12_pertoken", "v13_shift_only"]
CONTROLLED = {"v1_baseline", "v2a_norm_ridge", "v2b_norm_relmean", "v4_whitened", "v10a_med_carry", "v10b_med_reg", "v10c_trim_carry", "v10d_trim_reg"}


def get_info(key, facts):
    lm = open_lm(MODELS[key])
    layers = grid_for(lm.L, stride=2 if key == "llama" else 1)
    return info_cached(lm, facts, layers, f"{CACHE}/{key}.npz" if key != "llama" else f"{ROOT}/cache/refinfo/llama.npz")


def pick(ls, k):
    if len(ls) <= k: return list(ls)
    idx = sorted({int(round(i * (len(ls) - 1) / (k - 1))) for i in range(k)}); return [ls[i] for i in idx]


def ratio_ci(r, s, c, cl, n=500, seed=0):
    d1 = r["_succ"].astype(float) - c["_succ"].astype(float); d2 = s["_succ"].astype(float) - c["_succ"].astype(float)
    u, inv = np.unique(np.asarray(cl), return_inverse=True); C = np.bincount(inv).astype(float)
    S1, S2 = np.bincount(inv, d1), np.bincount(inv, d2)
    idx = np.random.RandomState(seed).randint(0, len(u), (n, len(u)))
    m1, m2 = S1[idx].sum(1) / C[idx].sum(1), S2[idx].sum(1) / C[idx].sum(1)
    rat = np.where(m2 > 0.005, m1 / np.maximum(m2, 1e-9), np.nan)
    full = S1.sum() / S2.sum() if S2.sum() > 0.005 * C.sum() else float("nan")
    return {"mean": float(full), "lo": float(np.nanpercentile(rat, 2.5)), "hi": float(np.nanpercentile(rat, 97.5))}


def top_drop(Z, k=3):  # indices of the dims kept after dropping the k highest-variance dims
    v = ((Z - Z.mean(0)) ** 2).sum(0); return torch.argsort(v, descending=True)[k:]


class Ctx:
    """everything needed to fit/evaluate maps for one (A, B, ids, layer pair)."""
    def __init__(self, A, B, facts, tr, va_ids, vpairs, tpairs, la, lb, sw, ctrl_v, ctrl_t, self_t, seed=0):
        self.A, self.B, self.facts, self.la, self.lb, self.sw, self.seed = A, B, facts, la, lb, sw, seed
        self.tr, self.va_ids, self.vpairs, self.tpairs = tr, va_ids, vpairs, tpairs
        self.ctrl_v, self.ctrl_t, self.self_t = ctrl_v, ctrl_t, self_t
        self.ZA, self.ZB = D.Kt(A, tr, la), D.Kt(B, tr, lb)
        self.ZAv_ids, self.ZBv_ids = D.Kt(A, va_ids, la), D.Kt(B, va_ids, lb)
        self.vsrc, self.tsrc = [s for s, _ in vpairs], [s for s, _ in tpairs]
        self.cl = [t for _, t in tpairs]
        self.muA, self.muB = self.ZA.mean(0), self.ZB.mean(0)
        self.rel_tr = np.array([facts[i].relation for i in tr])
        self.rel_of = lambda ids: np.array([facts[i].relation for i in ids])
        self.nA, self.nB = self.ZA.norm(dim=1), self.ZB.norm(dim=1)

    def src(self, which):
        ids = self.tsrc if which == "t" else self.vsrc
        return D.Kt(self.A, ids, self.la), ids

    def evaluate(self, vecs):
        r = self.sw.run(self.tpairs, vecs.float().cpu().numpy(), self.lb, bs=TEST_BS)
        st = swap_stats(r, self.ctrl_t, self.cl, self.seed)
        u, inv = np.unique(np.asarray(self.cl), return_inverse=True)
        return {"cl_s": np.bincount(inv, r["_succ"].astype(float)).astype(int).tolist(),
                "success_mm": st["success_minus_meankey"], "lp_gain_mm": st["lp_gain_minus_meankey"], "success": st["success"], "lp_gain": st["lp_gain"],
                "ratio": ratio_ci(r, self.self_t, self.ctrl_t, self.cl, seed=self.seed), "n_test_facts": st["success"]["n_facts"], "n_pairs": st["success"]["n_pairs"]}, r

    def val_score(self, vecs):
        r = self.sw.run(self.vpairs, vecs.float().cpu().numpy(), self.lb, max_new=1, bs=SWEEP_BS)
        return (r["top1"] - self.ctrl_v["top1"]) + 1e-3 * (r["lp_gain"] - self.ctrl_v["lp_gain"])


# ---------------- map builders: each returns f(Z_src [n,dA], src_ids) -> [n,dB] ----------------
def base_fit(c, ZA=None, ZB=None, rand=False, shuf=False):
    ZA = c.ZA if ZA is None else ZA; ZB = c.ZB if ZB is None else ZB
    muA, muB, R, s = fit_map(ZA, ZB, shuffle_seed=c.seed + 11 if shuf else None)
    if rand: R = random_R(R.shape[0], R.shape[1], c.seed + 7, DEV)
    return muA, muB, R, s


def b_baseline(c, rand=False, shuf=False):
    muA, muB, R, s = base_fit(c, rand=rand, shuf=shuf)
    return lambda Z, ids: apply_map(Z, muA, muB, R, s)


def b_norm_ridge(c, rand=False, shuf=False):
    base = b_baseline(c, rand, shuf)
    x, y = torch.log(c.nA), torch.log(c.nB)
    xm, ym = x.mean(), y.mean(); beta = ((x - xm) * (y - ym)).sum() / (((x - xm) ** 2).sum() + 1e-6 * len(x)); alpha = ym - beta * xm
    def f(Z, ids):
        M = base(Z, ids); tgt = torch.exp(alpha + beta * torch.log(Z.norm(dim=1)))
        return M * (tgt / (M.norm(dim=1) + 1e-9))[:, None]
    return f


def b_norm_relmean(c, rand=False, shuf=False):
    base = b_baseline(c, rand, shuf)
    gm = c.nB.mean(); relm = {r: c.nB[torch.as_tensor(c.rel_tr == r, device=DEV)].mean() for r in set(c.rel_tr)}
    def f(Z, ids):
        M = base(Z, ids); tgt = torch.stack([relm.get(c.facts[i].relation, gm) for i in ids])
        return M * (tgt / (M.norm(dim=1) + 1e-9))[:, None]
    return f


def b_perdim(c, rand=False, shuf=False):
    base = b_baseline(c)
    Mtr = base(c.ZA, None); r = (c.ZB.std(0) / (Mtr.std(0) + 1e-9)).clamp(0.1, 10.0)
    return lambda Z, ids: c.muB + (base(Z, ids) - c.muB) * r


def b_whitened(c, rand=False, shuf=False):
    kA, kB = top_drop(c.ZA), top_drop(c.ZB)
    muA, muB = c.ZA.mean(0), c.ZB.mean(0); sdA, sdB = c.ZA.std(0) + 1e-8, c.ZB.std(0) + 1e-8
    zA = ((c.ZA - muA) / sdA)[:, kA]; zB = ((c.ZB - muB) / sdB)[:, kB]
    mA, mB, R, s = fit_map(zA, zB, shuffle_seed=c.seed + 11 if shuf else None)
    if rand: R = random_R(R.shape[0], R.shape[1], c.seed + 7, DEV)
    def f(Z, ids):
        z = ((Z - muA) / sdA)[:, kA]; m = (z - mA) @ R.T * s + mB
        out = muB.repeat(len(Z), 1); out[:, kB] = m * sdB[kB] + muB[kB]; return out
    return f


def b_perrel(c, rand=False, shuf=False):
    g = base_fit(c); maps = {}
    for r in sorted(set(c.rel_tr)):
        m = torch.as_tensor(c.rel_tr == r, device=DEV)
        if int(m.sum()) >= 30: maps[r] = base_fit(c, c.ZA[m], c.ZB[m])
    def f(Z, ids):
        out = torch.empty(len(Z), c.ZB.shape[1], dtype=Z.dtype, device=DEV)
        rels = c.rel_of(ids)
        for r in set(rels):
            m = torch.as_tensor(rels == r, device=DEV); muA, muB, R, s = maps.get(r, g); out[m] = apply_map(Z[m], muA, muB, R, s)
        return out
    return f


def b_lowrank(c, rank):
    base = b_baseline(c); X = c.ZA - c.muA; E = c.ZB - base(c.ZA, None); K = X @ X.T; sc = K.diagonal().mean()
    Zv, _ = c.src("v"); best = None
    for lam in (0.1, 1.0, 10.0, 100.0):
        W = X.T @ torch.linalg.solve(K + lam * sc * 1e-2 * torch.eye(len(X), dtype=K.dtype, device=DEV), E)
        U, S, Vh = torch.linalg.svd(W, full_matrices=False); Wr = (U[:, :rank] * S[:rank]) @ Vh[:rank]
        f = lambda Z, ids, Wr=Wr: base(Z, ids) + (Z - c.muA) @ Wr
        sc_v = c.val_score(f(Zv, c.vsrc))
        if best is None or sc_v > best[0]: best = (sc_v, f, lam)
    return best[1], {"lambda_rel": best[2]}


def b_multilayer(c):
    gl = [-1] + c.A.layers; i = gl.index(c.la); ls = [gl[max(0, i - 1)], gl[i], gl[min(len(gl) - 1, i + 1)]]
    cat = lambda ids: torch.cat([D.Kt(c.A, ids, l) for l in ls], 1)
    Z3 = cat(c.tr); muA, muB, R, s = fit_map(Z3, c.ZB)
    return (lambda Z, ids: apply_map(cat(ids), muA, muB, R, s)), {"layers": ls}


def b_ridge(c, normed):
    X = c.ZA - c.muA; Y = c.ZB - c.muB; K = X @ X.T; sc = K.diagonal().mean(); Zv, _ = c.src("v"); gm = c.nB.mean(); best = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        W = X.T @ torch.linalg.solve(K + lam * sc * torch.eye(len(X), dtype=K.dtype, device=DEV), Y)
        def f(Z, ids, W=W):
            M = c.muB + (Z - c.muA) @ W
            return M * (gm / (M.norm(dim=1) + 1e-9))[:, None] if normed else M
        sc_v = c.val_score(f(Zv, c.vsrc))
        if best is None or sc_v > best[0]: best = (sc_v, f, lam)
    return best[1], {"lambda_rel": best[2]}


def b_mlp(c, hidden=1024, wd=1e-2, max_ep=500, patience=30):
    torch.manual_seed(c.seed)
    xm, xs = c.ZA.mean(0).float(), c.ZA.std(0).float() + 1e-6; ym, ys = c.ZB.mean(0).float(), c.ZB.std(0).float() + 1e-6
    X = (c.ZA.float() - xm) / xs; Y = (c.ZB.float() - ym) / ys; Xv = (c.ZAv_ids.float() - xm) / xs; Yv = (c.ZBv_ids.float() - ym) / ys
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, Y.shape[1])).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd); best, bad, state, ep_best = 1e9, 0, None, 0
    for ep in range(max_ep):
        net.train(); opt.zero_grad(); loss = ((net(X) - Y) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = ((net(Xv) - Yv) ** 2).mean().item()
        if v < best: best, bad, ep_best = v, 0, ep; state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); net.eval()
    def f(Z, ids):
        with torch.no_grad(): return (net((Z.float() - xm) / xs) * ys + ym).double()
    return f, {"best_epoch": ep_best, "val_mse_std": best}


# ---------------- v10-v13: robust shift + rotate + learned diagonal scale ----------------
def procrustes(M):
    if os.environ.get("PLATO_FAST_SVD") == "1":
        U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False, driver="gesvdj"); return (U @ Vh).double()
    U, S, Vh = torch.linalg.svd(M, full_matrices=False); return U @ Vh


def rloc(Z, trimmed):
    if trimmed:
        n = Z.norm(dim=1); return Z[n <= torch.quantile(n, 0.95)].mean(0)
    return Z.median(dim=0).values


def rprep(c, trimmed):
    P = {}
    for side, Z in (("A", c.ZA), ("B", c.ZB)):
        loc = rloc(Z, trimmed); mad = 1.4826 * (Z - loc).abs().median(dim=0).values
        mad = torch.maximum(mad, 1e-3 * mad.median() + 1e-8)
        v = ((Z - Z.mean(0)) ** 2).sum(0); order = torch.argsort(v, descending=True)
        P["loc" + side], P["mad" + side], P["out" + side], P["k" + side] = loc, mad, order[:3], order[3:]
    P["X"] = ((c.ZA - P["locA"]) / P["madA"])[:, P["kA"]]; P["Y"] = ((c.ZB - P["locB"]) / P["madB"])[:, P["kB"]]
    return P


def outlier_reg(c, P):
    Xo = c.ZA[:, P["outA"]]; Yo = c.ZB[:, P["outB"]]; mx, my = Xo.mean(0), Yo.mean(0)
    Xc = Xo - mx; W = torch.linalg.solve(Xc.T @ Xc + 1e-3 * torch.trace(Xc.T @ Xc) / 3 * torch.eye(3, dtype=Xc.dtype, device=DEV), Xc.T @ (Yo - my))
    return lambda Z: (Z[:, P["outA"]] - mx) @ W + my


def assemble(c, P, yh, Z, mode, oreg):
    out = P["locB"].repeat(len(Z), 1)
    out[:, P["kB"]] = P["locB"][P["kB"]] + P["madB"][P["kB"]] * yh
    if mode == "reg": out[:, P["outB"]] = oreg(Z)
    return out


def b_v10(c, trimmed, mode, rand=False, shuf=False, lam=None, want_parts=False):
    P = rprep(c, trimmed); X, Y = P["X"], P["Y"]; n = len(X)
    Xr = X[torch.randperm(n, generator=torch.Generator().manual_seed(c.seed + 11)).to(DEV)] if shuf else X
    R = random_R(Y.shape[1], X.shape[1], c.seed + 7, DEV) if rand else procrustes(Y.T @ Xr)
    Pm = Xr @ R.T; oreg = outlier_reg(c, P) if mode == "reg" else None
    Zv, _ = c.src("v")
    def mk(l):
        D = ((Y * Pm).sum(0) + l * n) / ((Pm ** 2).sum(0) + l * n)
        def f(Z, ids):
            x = ((Z - P["locA"]) / P["madA"])[:, P["kA"]]; return assemble(c, P, (x @ R.T) * D, Z, mode, oreg)
        return f, D
    if lam is None:
        best = None
        for l in (0.0, 1.0, 10.0, 100.0):
            f, D = mk(l); sc = c.val_score(f(Zv, c.vsrc))
            if best is None or sc > best[0]: best = (sc, l, f, D)
        _, lam, f, D = best
    else: f, D = mk(lam)
    info = {"lam_rel": lam, "D_mean": float(D.mean()), "D_std": float(D.std())}
    return (f, info, dict(P=P, R=R, D=D, oreg=oreg, mode=mode)) if want_parts else (f, info)


def b_v11(c, iters=10, mode="carry"):
    P = rprep(c, False); X, Y = P["X"], P["Y"]; n = len(X); oreg = outlier_reg(c, P) if mode == "reg" else None
    Zv, _ = c.src("v"); best = None
    for lam in (1.0, 10.0):
        s_ = torch.ones(X.shape[1], dtype=X.dtype, device=DEV); Dv = torch.ones(Y.shape[1], dtype=X.dtype, device=DEV)
        XtX, XtY = X.T @ X, X.T @ Y
        for it in range(iters):
            Xp = X * s_; R = procrustes((Y / Dv).T @ Xp); Pm = Xp @ R.T
            Dv = (((Y * Pm).sum(0) + lam * n) / ((Pm ** 2).sum(0) + lam * n)).clamp(0.05, 20.0)
            RD = Dv[:, None] * R; G = XtX * (RD.T @ RD); h = (XtY * RD.T).sum(1); lamS = lam * G.diagonal().mean()
            s_ = torch.linalg.solve(G + lamS * torch.eye(len(G), dtype=G.dtype, device=DEV), h + lamS).clamp(0.05, 20.0)
        def f(Z, ids, s_=s_, R=R, Dv=Dv):
            x = ((Z - P["locA"]) / P["madA"])[:, P["kA"]]; return assemble(c, P, ((x * s_) @ R.T) * Dv, Z, mode, oreg)
        sc = c.val_score(f(Zv, c.vsrc))
        if best is None or sc > best[0]: best = (sc, f, lam, float(s_.std()), float(Dv.std()))
    return best[1], {"lam_rel": best[2], "S_std": best[3], "D_std": best[4], "iters": iters}


def b_v12(c):
    f10, info, parts = b_v10(c, False, "carry", want_parts=True)
    P, R, D = parts["P"], parts["R"], parts["D"]; X, Y = P["X"], P["Y"]
    feat = lambda Z: torch.cat([torch.ones(len(Z), 1, dtype=Z.dtype, device=DEV), torch.log(Z.norm(dim=1, keepdim=True)),
                                (Z[:, P["outA"]] - c.ZA[:, P["outA"]].mean(0)) / (c.ZA[:, P["outA"]].std(0) + 1e-8)], 1)
    Yh = (X @ R.T) * D; rho = ((Y * Yh).sum(1) / (Yh ** 2).sum(1).clamp(min=1e-9)).clamp(0.25, 4.0)
    F = feat(c.ZA); w = torch.linalg.solve(F.T @ F + 1.0 * torch.eye(F.shape[1], dtype=F.dtype, device=DEV), F.T @ rho)
    def f(Z, ids):
        x = ((Z - P["locA"]) / P["madA"])[:, P["kA"]]; sc = (feat(Z) @ w).clamp(0.25, 4.0)[:, None]
        return assemble(c, P, (x @ R.T) * D * sc, Z, "carry", None)
    info["rho_mean"] = float(rho.mean()); info["rho_std"] = float(rho.std())
    return f, info


def b_v13(c):
    locA, locB = rloc(c.ZA, False), rloc(c.ZB, False); X, Y = c.ZA - locA, c.ZB - locB
    R = procrustes(Y.T @ X); s_ = Y.norm() / X.norm()
    return lambda Z, ids: locB + s_ * (Z - locA) @ R.T



def variant_done(v):
    return v is not None and "error" not in v and "cl_s" in v


def set_complete(sd):
    if "skipped" in sd: return True
    return all(ch in sd and all(variant_done(sd[ch]["variants"].get(v)) for v in VARIANTS) for ch in ("unr", "mid"))


def run_set(A, B, facts, ids, P_mask, seed=0, prev=None):
    """prev = an earlier result for this (pair, set): reuse its layer pairs and finished variants, compute only the missing ones."""
    out = dict(prev) if prev else {"n_ids": len(ids)}
    if prev is None:
        res = compare(view(A, pick(list(A.layers), 7)), view(B, pick(list(B.layers), 7)), facts, ids, ppf_target=300, max_sweep_pairs=256)
        if "skipped" in res: out["skipped"] = res["skipped"]; return out
        out["n_split"] = res["n_split"]; out["n_pairs"] = res["n_pairs"]
        out["compare_baseline"] = {k: {"la": res[k]["la"], "lb": res[k]["lb"], "transfer_mm": res[k]["stats"]["transfer"]["success_minus_meankey"],
                                       "self_mm": res[k]["stats"]["self_swap"]["success_minus_meankey"]} for k in ("best_unrestricted", "best_midband", "embed_floor")}
        pairs_of = {"unr": (res["best_unrestricted"]["la"], res["best_unrestricted"]["lb"]), "mid": (res["best_midband"]["la"], res["best_midband"]["lb"])}
    else:
        pairs_of = {ch: (prev[ch]["la"], prev[ch]["lb"]) for ch in ("unr", "mid")}
    sub = [facts[i] for i in ids]; tr, va, te = split_by_subject(sub, seed=seed)
    ppf = lambda n: max(1, min(8, math.ceil(300 / max(n, 1))))
    vpairs = make_pairs(facts, va, ppf(len(va)), seed + 1); tpairs = make_pairs(facts, te, ppf(len(te)), seed + 2)
    vpairs = random.Random(seed).sample(vpairs, 256) if len(vpairs) > 256 else vpairs
    sw = D.mk_swapper(B, facts, vpairs + tpairs)
    for choice in ("unr", "mid"):
        la, lb = pairs_of[choice]
        if choice == "mid" and pairs_of["mid"] == pairs_of["unr"] and "unr" in out:   # identical layer pair: identical results
            out["mid"] = out["unr"]; continue
        meanB = D.Kt(B, tr, lb).mean(0).float().cpu().numpy()
        ctrl_v = sw.run(vpairs, np.tile(meanB, (len(vpairs), 1)), lb, max_new=1, bs=SWEEP_BS)
        tsrc = [s_ for s_, _ in tpairs]
        ctrl_t = sw.run(tpairs, np.tile(meanB, (len(tpairs), 1)), lb, bs=TEST_BS)
        self_t = sw.run(tpairs, D.raw(B, tsrc, lb), lb, bs=TEST_BS)
        c = Ctx(A, B, facts, tr, va, vpairs, tpairs, la, lb, sw, ctrl_v, ctrl_t, self_t, seed)
        cl = c.cl
        e = out.get(choice) or {"la": la, "lb": lb, "self_mm": swap_stats(self_t, ctrl_t, cl, seed)["success_minus_meankey"],
                                "meankey_success": swap_stats(ctrl_t, ctrl_t, cl, seed)["success"], "variants": {}}
        u_, inv_ = np.unique(np.asarray(cl), return_inverse=True)   # per-target-fact sums for PAIRED bootstrap (same order for every variant)
        e["cl_n"] = np.bincount(inv_).astype(int).tolist()
        e["cl_ctrl"] = np.bincount(inv_, ctrl_t["_succ"].astype(float)).astype(int).tolist()
        e["cl_self"] = np.bincount(inv_, self_t["_succ"].astype(float)).astype(int).tolist()
        Zt, _ = c.src("t")
        builders = {"v1_baseline": b_baseline, "v2a_norm_ridge": b_norm_ridge, "v2b_norm_relmean": b_norm_relmean, "v3_perdim_std": b_perdim,
                    "v4_whitened": b_whitened, "v5_perrelation": b_perrel}
        v10 = {"v10a_med_carry": (False, "carry"), "v10b_med_reg": (False, "reg"), "v10c_trim_carry": (True, "carry"), "v10d_trim_reg": (True, "reg")}
        for name in VARIANTS:
            if variant_done(e["variants"].get(name)): continue
            t0 = time.time()
            try:
                info, ctl = {}, None
                if name in builders: f = builders[name](c); ctl = builders[name]
                elif name == "v6r8_lowrank": f, info = b_lowrank(c, 8)
                elif name == "v6r32_lowrank": f, info = b_lowrank(c, 32)
                elif name == "v7_multilayer": f, info = b_multilayer(c)
                elif name == "v8a_ridge": f, info = b_ridge(c, False)
                elif name == "v8b_ridge_normed": f, info = b_ridge(c, True)
                elif name == "v9_mlp": f, info = b_mlp(c)
                elif name in v10:
                    tm, md = v10[name]; f, info = b_v10(c, tm, md)
                    ctl = lambda c_, rand=False, shuf=False, tm=tm, md=md, lam=info["lam_rel"]: b_v10(c_, tm, md, rand=rand, shuf=shuf, lam=lam)[0]
                elif name == "v11_scaled_procrustes": f, info = b_v11(c)
                elif name == "v12_pertoken": f, info = b_v12(c)
                elif name == "v13_shift_only": f = b_v13(c)
                M = f(Zt, c.tsrc); v, _ = c.evaluate(M); v["info"] = info
                v["mapped_norm"] = float(M.norm(dim=1).mean()); v["recipient_norm"] = float(c.nB.mean())
                if name in CONTROLLED:
                    for ck, kw in (("control_random_R", dict(rand=True)), ("control_shuffled", dict(shuf=True))):
                        vc, _ = c.evaluate(ctl(c, **kw)(Zt, c.tsrc)); v[ck] = {"success": vc["success"], "success_mm": vc["success_mm"]}
                e["variants"][name] = v
                print(f"   [{choice} L{la}->L{lb}] {name}: ratio {v['ratio']['mean']:.2f} [{v['ratio']['lo']:.2f},{v['ratio']['hi']:.2f}] mm {v['success_mm']['mean']:+.3f} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as ex:
                e["variants"][name] = {"error": repr(ex)[:300]}; print(f"   [{choice}] {name} FAILED {ex!r:.200}", flush=True)
        out[choice] = e
    return out


def paired(e, v, n=2000, seed=0):
    """paired bootstrap over target facts of (variant - v1): delta ratio and delta success-minus-meankey."""
    a, b = e["variants"].get("v1_baseline"), e["variants"].get(v)
    if not a or not b or "cl_s" not in a or "cl_s" not in b or "cl_n" not in e: return None
    cn, cc, cs = np.array(e["cl_n"], float), np.array(e["cl_ctrl"], float), np.array(e["cl_self"], float)
    s1, sv = np.array(a["cl_s"], float), np.array(b["cl_s"], float)
    idx = np.random.RandomState(seed).randint(0, len(cn), (n, len(cn)))
    S = lambda x: x[idx].sum(1); N = S(cn)
    den = S(cs) - S(cc); ok = den / N > 0.005
    r1, rv = (S(s1) - S(cc)) / np.where(ok, den, np.nan), (S(sv) - S(cc)) / np.where(ok, den, np.nan)
    d_ratio = rv - r1; d_mm = (S(sv) - S(s1)) / N
    full_den = cs.sum() - cc.sum()
    dr = ((sv.sum() - cc.sum()) - (s1.sum() - cc.sum())) / full_den if full_den > 0 else float("nan")
    pc = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    return {"d_ratio": float(dr), "d_ratio_ci": pc(d_ratio), "d_mm": float((sv.sum() - s1.sum()) / cn.sum()), "d_mm_ci": pc(d_mm)}


def summarize(out_root):
    files = {p: f"{out_root}/{p}.json" for p in PAIRS if os.path.exists(f"{out_root}/{p}.json")}
    data = {p: json.load(open(f)) for p, f in files.items()}
    lines = []
    for sname in ("exact", "RA", "R"):
        for choice in ("unr", "mid"):
            lines.append(f"\n##### fact set {sname} | layer pair: {choice} (chosen on val for the baseline; all variants at the same pair)  cell = transfer/self ratio [95% CI] | success-minus-meankey (n_test_facts)")
            lines.append("variant".ljust(20) + "".join(p[:26].ljust(44) for p in data))
            hdr = "layer pair".ljust(20)
            for p, d in data.items():
                e = d.get("sets", {}).get(sname, {}).get(choice)
                hdr += (f"L{e['la']}->L{e['lb']} self {e['self_mm']['mean']:+.2f}" if e else "-").ljust(44)
            lines.append(hdr)
            for v in VARIANTS:
                row = v.ljust(20)
                for p, d in data.items():
                    e = d.get("sets", {}).get(sname, {}).get(choice); x = e["variants"].get(v) if e else None
                    if not x or "error" in x: cell = "-" if not x else "ERR"
                    else: cell = f"{x['ratio']['mean']:.2f} [{x['ratio']['lo']:.2f},{x['ratio']['hi']:.2f}] | {x['success_mm']['mean']:+.3f} ({x['n_test_facts']})"
                    row += cell.ljust(44)
                lines.append(row)
    for sname in ("exact", "RA", "R"):
        for choice in ("unr",):
            lines.append(f"\n##### PAIRED bootstrap (same test facts) of (variant - v1_baseline): delta transfer/self ratio [95% CI] | delta success-minus-meankey [95% CI]; * = ratio CI excludes 0  | fact set {sname}, layer pair {choice}")
            lines.append("variant".ljust(20) + "".join(p[:26].ljust(52) for p in data))
            for v in VARIANTS[1:]:
                row = v.ljust(20)
                for p, d in data.items():
                    e = d.get("sets", {}).get(sname, {}).get(choice); q = paired(e, v) if e else None
                    cell = "-" if not q else f"{q['d_ratio']:+.2f} [{q['d_ratio_ci'][0]:+.2f},{q['d_ratio_ci'][1]:+.2f}]{'*' if q['d_ratio_ci'][0] > 0 or q['d_ratio_ci'][1] < 0 else ' '} | {q['d_mm']:+.3f} [{q['d_mm_ci'][0]:+.3f},{q['d_mm_ci'][1]:+.3f}]"
                    row += cell.ljust(52)
                lines.append(row)
    open(f"{out_root}/summary.txt", "w").write("\n".join(lines) + "\n"); print("wrote", f"{out_root}/summary.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=",".join(PAIRS)); ap.add_argument("--out-root", default=OUT); ap.add_argument("--name", default="mapsweep")
    ap.add_argument("--min-ids", type=int, default=150); ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out_root, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    if a.summary_only: return summarize(a.out_root)
    facts = load_facts()
    nd = {}
    for f in facts: nd.setdefault(f.relation, set()).add(f.answer.lower())
    P_mask = np.array([len(nd[f.relation]) >= 10 for f in facts])
    infos = {}
    for pname in a.pairs.split(","):
        path = f"{a.out_root}/{pname}.json"
        data = json.load(open(path)) if os.path.exists(path) else {"pair": pname, "sets": {}}
        if all(s_ in data["sets"] and set_complete(data["sets"][s_]) for s_ in ("exact", "RA", "R")): print(f"[{pname}] complete", flush=True); continue
        dk, rk = PAIRS[pname]
        A = get_info(dk, facts); B = get_info(rk, facts) if rk != dk else A
        if A is not B and hasattr(A.lm, "model"): A.free()   # donor needs keys only
        print(f"[{pname}] donor {dk} recall {int(A.recall.sum())}, recipient {rk} recall {int(B.recall.sum())}", flush=True)
        sets = {"exact": A.recall & B.recall, "RA": B.recall & (A.rank < 10), "R": B.recall & (A.rank < 10) & P_mask}
        for sname in ("exact", "RA", "R"):
            if sname in data["sets"] and set_complete(data["sets"][sname]): continue
            ids = [int(i) for i in np.nonzero(sets[sname])[0]]
            t0 = time.time(); print(f"[{pname}] set {sname}: n={len(ids)}", flush=True)
            prevd = data["sets"].get(sname)
            data["sets"][sname] = run_set(A, B, facts, ids, P_mask, prev=prevd if prevd and "skipped" not in prevd else None) if len(ids) >= a.min_ids else {"n_ids": len(ids), "skipped": "n < min-ids"}
            json.dump(data, open(path + ".tmp", "w"), indent=1, default=float); os.replace(path + ".tmp", path)
            print(f"[{pname}] set {sname} done {time.time()-t0:.0f}s", flush=True)
        if hasattr(B.lm, "model"): B.free()
    if all(os.path.exists(f"{a.out_root}/{p}.json") and all(s_ in json.load(open(f"{a.out_root}/{p}.json"))["sets"] and set_complete(json.load(open(f"{a.out_root}/{p}.json"))["sets"][s_]) for s_ in ("exact", "RA", "R")) for p in a.pairs.split(",")):
        open(f"{a.out_root}/{a.name}.done", "w").write("done\n")
    summarize(a.out_root)


if __name__ == "__main__":
    main()
