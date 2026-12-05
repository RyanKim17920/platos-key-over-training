"""Geometry deep-dive: WHAT does a single global rotation miss?   python scripts/geom_deep.py --pairs A,B --name NAME  |  --summary-only
Pairs/sets/layer pairs are those of map_sweep (stored val-chosen unrestricted layer pair); fit on train, hyper-parameters on val, test pairs identical to map_sweep.
Analyses (each resumable per (pair,set) in <out>/<pair>.json; any failure is recorded and does not stop the run):
 1 align   : mapped-key nearest-recipient-key retrieval (top1/top5/rank) cross-tabbed with swap success, per relation
 2 cca     : SVCCA spectrum (train + held-out) and transfer through only the top-k shared directions (k=8..all), + random control
 3 readout : recipient readout metric M (Jacobian of answer log-prob wrt key, top-64 eig); error in M vs Euclid metric; weighted Procrustes; transfer
 4 local   : locally-weighted Procrustes per kNN neighbourhood (k=50,100,200,500) vs global
 5 isometry: Spearman of cosine / distance matrices, distortion of the rotation, principal angles between per-relation subspaces
 6 subject : mean over subject tokens vs last token; patch last only vs all subject positions (first-token top-1 / lp-gain metrics, own self-swap reference)"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import dynamics as D
import map_sweep as MS
from plato import ROOT
from plato.backends import open_lm
from plato.core import apply_map, fit_map, make_pairs, random_R
from plato.facts import load_facts, split_by_subject
from plato.probe import compare, swap_stats, boot
from scipy.stats import spearmanr

DEV = "cuda"
OUT = f"{ROOT}/runs/geom_deep"
PAIRS = dict(MS.PAIRS)
PAIRS["p410_s4000__p410_s143000"] = ("p410_4000", "p410_143000")   # early checkpoint into its own final checkpoint (analysis 2 only)
ONLY2 = {"p410_s4000__p410_s143000"}


def sub(x, n=4): return {k: (round(v, n) if isinstance(v, float) else v) for k, v in x.items()}
def ci(st): return {"mean": st["mean"], "lo": st["lo"], "hi": st["hi"]}


def procrustes_lowrank(X, Y):
    """semi-orthogonal R [dB,dA] = polar(Y^T X) for few rows (k < dims): thin SVDs of X [k,dA], Y [k,dB]."""
    Ux, Sx, Vxh = torch.linalg.svd(X, full_matrices=False); Uy, Sy, Vyh = torch.linalg.svd(Y, full_matrices=False)
    N = (Sy[:, None] * (Uy.T @ Ux)) * Sx[None, :]
    Un, Sn, Vnh = torch.linalg.svd(N)
    return Vyh.T @ (Un @ Vnh) @ Vxh


def get_layers(pair, sname, A, B, facts, ids, data_dir):
    p = f"{data_dir}/{pair}.json"
    if os.path.exists(p):
        e = json.load(open(p))["sets"].get(sname)
        if e and "unr" in e: return e["unr"]["la"], e["unr"]["lb"]
    res = compare(MS.view(A, MS.pick(list(A.layers), 7)), MS.view(B, MS.pick(list(B.layers), 7)), facts, ids, ppf_target=300, max_sweep_pairs=256)
    return res["best_unrestricted"]["la"], res["best_unrestricted"]["lb"]


class Setup:
    """one (pair, fact set): ctx identical to map_sweep's, plus convenience arrays."""
    def __init__(self, A, B, facts, ids, la, lb, seed=0):
        self.A, self.B, self.facts, self.ids, self.la, self.lb, self.seed = A, B, facts, ids, la, lb, seed
        subf = [facts[i] for i in ids]; self.tr, self.va, self.te = split_by_subject(subf, seed=seed)
        ppf = lambda n: max(1, min(8, math.ceil(300 / max(n, 1))))
        vpairs = make_pairs(facts, self.va, ppf(len(self.va)), seed + 1); tpairs = make_pairs(facts, self.te, ppf(len(self.te)), seed + 2)
        vpairs = random.Random(seed).sample(vpairs, 256) if len(vpairs) > 256 else vpairs
        self.vpairs, self.tpairs = vpairs, tpairs
        self.sw = D.mk_swapper(B, facts, vpairs + tpairs)
        meanB = D.Kt(B, self.tr, lb).mean(0).float().cpu().numpy(); self.meanB = meanB
        tsrc = [s for s, _ in tpairs]
        ctrl_v = self.sw.run(vpairs, np.tile(meanB, (len(vpairs), 1)), lb, max_new=1, bs=MS.SWEEP_BS)
        ctrl_t = self.sw.run(tpairs, np.tile(meanB, (len(tpairs), 1)), lb, bs=MS.TEST_BS)
        self_t = self.sw.run(tpairs, D.raw(B, tsrc, lb), lb, bs=MS.TEST_BS)
        self.c = MS.Ctx(A, B, facts, self.tr, self.va, vpairs, tpairs, la, lb, self.sw, ctrl_v, ctrl_t, self_t, seed)
        self.f1 = MS.b_baseline(self.c)
        self.rand = MS.b_baseline(self.c, rand=True)
        self.ctrl_t, self.self_t = ctrl_t, self_t
        self.Zt, _ = self.c.src("t")

    def ev(self, M, with_ctrl=False):
        v, r = self.c.evaluate(M); out = {"ratio": v["ratio"], "success_mm": ci(v["success_mm"]), "lp_gain_mm": ci(v["lp_gain_mm"]), "n_test_facts": v["n_test_facts"]}
        return out, r

    def ids_te(self): return self.te


# ---------------- 1. alignment vs readout ----------------
def a1_align(S):
    c = S.c; te = S.te; ZA = D.Kt(S.A, te, S.la); Y = D.Kt(S.B, te, S.lb)
    M = S.f1(ZA, te); mu = torch.as_tensor(S.meanB, dtype=M.dtype, device=DEV)
    Mn = torch.nn.functional.normalize(M - mu, dim=1); Yn = torch.nn.functional.normalize(Y - mu, dim=1)
    Sim = Mn @ Yn.T; diag = Sim.diagonal(); rank = (Sim > diag[:, None]).sum(1).cpu().numpy()
    rk = {int(i): int(r) for i, r in zip(te, rank)}
    # swap outcome per pair via map baseline on test pairs
    v, r = c.evaluate(S.f1(S.Zt, c.tsrc)); succ = r["_succ"].astype(bool)
    src = np.array(c.tsrc); aligned1 = np.array([rk[s] == 0 for s in src]); aligned5 = np.array([rk[s] < 5 for s in src])
    ctab = lambda al: {"aligned_swap_ok": int((al & succ).sum()), "aligned_swap_fail": int((al & ~succ).sum()),
                       "unaligned_swap_ok": int((~al & succ).sum()), "unaligned_swap_fail": int((~al & ~succ).sum())}
    rel_te = np.array([S.facts[i].relation for i in te]); per = {}
    rel_src = np.array([S.facts[s].relation for s in src])
    for rname in sorted(set(rel_te)):
        m = rel_te == rname; ms = rel_src == rname
        if m.sum() < 10: continue
        per[rname] = {"n_facts": int(m.sum()), "top1": float((rank[m] == 0).mean()), "top5": float((rank[m] < 5).mean()), "median_rank": float(np.median(rank[m])),
                      "swap_success": float(succ[ms].mean()) if ms.any() else None}
    return {"n_test_facts": len(te), "top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()), "median_rank": float(np.median(rank)),
            "mean_rank_frac": float(rank.mean() / len(te)), "chance_top1": 1.0 / len(te),
            "swap_success_exact": float(succ.mean()), "crosstab_top1": ctab(aligned1), "crosstab_top5": ctab(aligned5),
            "swap_ok_given_aligned_top1": float(succ[aligned1].mean()) if aligned1.any() else None,
            "swap_ok_given_unaligned_top1": float(succ[~aligned1].mean()) if (~aligned1).any() else None, "per_relation": per}


# ---------------- 2. SVCCA / top-k shared directions ----------------
def a2_cca(S, ps=(128,)):
    A, B, la, lb = S.A, S.B, S.la, S.lb
    XA, XB = D.Kt(A, S.tr, la), D.Kt(B, S.tr, lb); n = len(XA); p = min(ps[0], n // 3)
    muA, muB = XA.mean(0), XB.mean(0)
    def pca(X, mu):
        Xc = X - mu; U, Sv, Vh = torch.linalg.svd(Xc, full_matrices=False); return Vh[:p].T, Sv[:p] / math.sqrt(n - 1) + 1e-9
    PA, sA = pca(XA, muA); PB, sB = pca(XB, muB)
    w = lambda X, mu, P, s: ((X - mu) @ P) / s
    WA, WB = w(XA, muA, PA, sA), w(XB, muB, PB, sB)
    Uc, rho, Vch = torch.linalg.svd(WA.T @ WB / (n - 1)); Vc = Vch.T
    out = {"p": p, "n_train": n, "rho_train": [round(float(x), 3) for x in rho[:p].cpu().numpy()]}
    ho = {}
    for nm, ids_ in (("val", S.va), ("test", S.te)):
        a = w(D.Kt(A, ids_, la), muA, PA, sA) @ Uc; b = w(D.Kt(B, ids_, lb), muB, PB, sB) @ Vc
        a = (a - a.mean(0)) / (a.std(0) + 1e-9); b = (b - b.mean(0)) / (b.std(0) + 1e-9)
        ho[nm] = [round(float(x), 3) for x in (a * b).mean(0).cpu().numpy()]
    out["rho_heldout_val"], out["rho_heldout_test"] = ho["val"], ho["test"]
    ks = [k for k in (8, 16, 32, 64, 128) if k < p] + [p]; res = {}
    ZA_src = S.Zt
    for k in ks:
        def mapk(Z, rot=None):
            a = w(Z, muA, PA, sA) @ Uc[:, :k]
            if rot is not None: a = a @ rot
            wB = a @ Vc[:, :k].T
            return muB + (wB * sB) @ PB.T
        t, _ = S.ev(mapk(ZA_src))
        g = torch.Generator().manual_seed(S.seed + 7); Q, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64)); rr, _ = S.ev(mapk(ZA_src, Q.to(DEV)))
        res[str(k) if k < p else f"all({p})"] = {"transfer": t, "control_random_rot": {"ratio": rr["ratio"], "success_mm": rr["success_mm"]}}
    base, _ = S.ev(S.f1(ZA_src, S.c.tsrc))
    out["by_k"] = res; out["baseline_rotation"] = base
    return out


# ---------------- 3. readout-weighted metric ----------------
def answer_grad(B, facts, ids, layer, bs=32):
    """d logp(answer first token)/d key at its own key value (recipient B live): [n,d]."""
    lm = B.lm; lm.model.requires_grad_(False); items = {i: B.items[i] for i in ids}
    swapped = []   # OLMicro: fla's chunk_gated_delta_rule backward is wrong/unsupported on Hopper with this triton -> use the module's pure-torch implementation for the gradient pass
    for mod in lm.model.modules():
        if hasattr(mod, "chunk_gated_delta_rule"):
            fb = getattr(sys.modules[type(mod).__module__], "torch_chunk_gated_delta_rule", None)
            if fb is not None: swapped.append((mod, mod.chunk_gated_delta_rule)); mod.chunk_gated_delta_rule = fb
    try:
        return _answer_grad(B, lm, items, facts, ids, layer, bs)
    finally:
        for mod, fn in swapped: mod.chunk_gated_delta_rule = fn


def _answer_grad(B, lm, items, facts, ids, layer, bs):
    G = np.zeros((len(ids), lm.d), np.float32); pos = {i: k for k, i in enumerate(ids)}
    order = sorted(ids, key=lambda i: len(items[i][0]))
    for b in range(0, len(order), bs):
        sel = order[b:b + bs]; seqs = [items[i][0] for i in sel]; ar = torch.arange(len(sel), device=lm.device)
        vec = torch.as_tensor(D.raw(B, sel, layer), dtype=torch.float32, device=lm.device).clone().requires_grad_(True)
        want = torch.tensor([lm.answer_first_tok(facts[i]) for i in sel], device=lm.device)
        if lm.plain:
            ids_t, lens = lm._batch_right(seqs, 0); idxs = torch.tensor([items[i][1] for i in sel], device=lm.device); last = lens - 1
            h = lm._reg_patch(layer, ar, idxs, vec, prefill_only=False)
            try: o = lm.model(ids_t)
            finally: h.remove()
        else:
            ids_t, m, pos_t, T = lm._batch(seqs); idxs = torch.tensor([T - len(items[i][0]) + items[i][1] for i in sel], device=lm.device); last = torch.full((len(sel),), T - 1, device=lm.device)
            h = lm._reg_patch(layer, ar, idxs, vec, prefill_only=True)
            try: o = lm.model(input_ids=ids_t, attention_mask=m, position_ids=pos_t, use_cache=False)
            finally: h.remove()
        lg = (o.logits if hasattr(o, "logits") else o)[ar, last].float()
        lp = torch.log_softmax(lg, -1)[ar, want].sum(); lp.backward()
        g = vec.grad.cpu().numpy()
        for k, i in enumerate(sel): G[pos[i]] = g[k]
    return G


def wprocrustes(X, Y, s, W2, R0, iters=100):
    """minimise ||(s X R^T - Y) W||_F over semi-orthogonal R by projected gradient with polar retraction."""
    R = R0.clone(); sx = torch.linalg.matrix_norm(X, 2) ** 2
    eta = 1.0 / (2 * s * s * sx * float(torch.linalg.eigvalsh(W2).max()) + 1e-9)
    for _ in range(iters):
        E = s * X @ R.T - Y; Gd = 2 * s * (E @ W2).T @ X
        U, Sv, Vh = torch.linalg.svd((R - eta * Gd).float(), full_matrices=False, driver="gesvdj") if os.environ.get("PLATO_FAST_SVD") == "1" else torch.linalg.svd(R - eta * Gd, full_matrices=False)
        R = (U @ Vh).double()
    return R


def a3_readout(S, topk=64):
    B, lb, c = S.B, S.lb, S.c
    G = torch.as_tensor(answer_grad(B, S.facts, S.tr, lb), dtype=torch.float64, device=DEV)
    G = G[torch.isfinite(G).all(1)]
    U, Sv, Vh = torch.linalg.svd(G, full_matrices=False); E = Vh[:topk].T; lam = (Sv[:topk] ** 2 / len(G)); lamn = lam / lam[0]
    out = {"n_train_grads": len(G), "eig_normalised_top": [round(float(x), 4) for x in lamn[:16].cpu().numpy()],
           "energy_in_top64": float((Sv[:topk] ** 2).sum() / (Sv ** 2).sum())}
    te = S.te; ZA = D.Kt(S.A, te, S.la); Y = D.Kt(B, te, lb); mu = torch.as_tensor(S.meanB, dtype=Y.dtype, device=DEV)
    M = S.f1(ZA, te); e = M - Y; yt = Y - mu
    proj = lambda x: x @ E
    wM = lambda x: ((proj(x) ** 2) * lamn).sum(1)
    out["rel_err_euclid"] = float((e.norm(dim=1) ** 2 / (yt.norm(dim=1) ** 2)).mean())
    out["rel_err_Mmetric"] = float((wM(e) / wM(yt).clamp(min=1e-12)).mean())
    out["error_energy_in_readout_subspace"] = float((proj(e).norm(dim=1) ** 2 / (e.norm(dim=1) ** 2)).mean())
    out["true_key_energy_in_readout_subspace"] = float((proj(yt).norm(dim=1) ** 2 / (yt.norm(dim=1) ** 2)).mean())
    out["mapped_key_energy_in_readout_subspace"] = float((proj(M - mu).norm(dim=1) ** 2 / ((M - mu).norm(dim=1) ** 2)).mean())
    # weighted Procrustes
    ZA_tr, ZB_tr = S.c.ZA, S.c.ZB; muA, muB, R0, s = fit_map(ZA_tr, ZB_tr); X, Yt = ZA_tr - muA, ZB_tr - muB
    Zv, _ = c.src("v"); Zt = S.Zt; res = {}; best = None
    s0 = float(s)
    for alpha in (0.0, 0.01, 0.1, 1e4):   # W2 = M_norm + alpha*I ; alpha -> infinity is the plain rotation (alpha=0 is a PURE readout-subspace fit, NOT the plain rotation)
        W2 = E @ torch.diag(lamn) @ E.T + alpha * torch.eye(E.shape[0], dtype=E.dtype, device=DEV)
        R = wprocrustes(X, Yt, s0, W2, R0); P_ = X @ R.T
        sc_lsq = float(((P_ @ W2) * Yt).sum() / ((P_ @ W2) * P_).sum())   # weighted least-squares scale (regression-shrunk: < norm ratio)
        for sname, sc in (("lsq", sc_lsq), ("norm", s0)):                 # "norm" = same global norm-matching scale as the baseline map
            f = lambda Z, ids, R=R, sc=sc: muB + sc * (Z - muA) @ R.T
            vs = c.val_score(f(Zv, c.vsrc)); t, _ = S.ev(f(Zt, c.tsrc)); Me = f(ZA, te) - Y
            key = f"alpha={alpha}/scale={sname}"
            res[key] = {"val_score": vs, "scale": sc, "scale_over_baseline_s": sc / s0, "transfer": t, "rel_err_euclid": float((Me.norm(dim=1) ** 2 / (yt.norm(dim=1) ** 2)).mean()),
                        "rel_err_Mmetric": float((wM(Me) / wM(yt).clamp(min=1e-12)).mean())}
            if alpha < 1e3 and (best is None or vs > best[0]): best = (vs, key)
    out["weighted_procrustes"] = res; out["val_chosen"] = best[1]
    out["baseline_rotation"], _ = S.ev(S.f1(Zt, c.tsrc))
    return out


# ---------------- 4. local vs global ----------------
def a4_local(S, ks=(50, 100, 200, 500)):
    c = S.c; ZA, ZB = c.ZA, c.ZB; n = len(ZA); muA0, muB0 = ZA.mean(0), ZB.mean(0)
    uniq = sorted(set(c.tsrc)); Zu = D.Kt(S.A, uniq, S.la); An = torch.nn.functional.normalize(ZA - muA0, dim=1); Un = torch.nn.functional.normalize(Zu - muA0, dim=1)
    sim = Un @ An.T; out = {"n_train": n, "n_sources": len(uniq)}; pos = {i: k for k, i in enumerate(uniq)}
    for k in ks:
        if k >= n: continue
        nb = sim.topk(k, dim=1).indices; M = torch.empty(len(uniq), ZB.shape[1], dtype=ZA.dtype, device=DEV)
        for q in range(len(uniq)):
            Xl, Yl = ZA[nb[q]], ZB[nb[q]]; ma, mb = Xl.mean(0), Yl.mean(0); Xc, Yc = Xl - ma, Yl - mb
            R = procrustes_lowrank(Xc, Yc); sl = Yc.norm() / Xc.norm().clamp(min=1e-9)
            M[q] = mb + sl * (Zu[q] - ma) @ R.T
        Mpairs = M[[pos[s] for s in c.tsrc]]; t, _ = S.ev(Mpairs); out[f"k={k}"] = t
    out["global"], _ = S.ev(S.f1(S.Zt, c.tsrc))
    return out


# ---------------- 5. isometry / distortion ----------------
def a5_iso(S, nmax=600, topk=8):
    te = S.te[:nmax]; ZA = D.Kt(S.A, te, S.la); Y = D.Kt(S.B, te, S.lb); muA, muB = S.c.muA, S.c.muB
    cosm = lambda Z: (torch.nn.functional.normalize(Z, dim=1) @ torch.nn.functional.normalize(Z, dim=1).T)
    iu = torch.triu_indices(len(te), len(te), 1); flat = lambda M: M[iu[0], iu[1]].cpu().numpy()
    a, b = ZA - muA, Y - muB
    dA, dB = torch.cdist(a, a), torch.cdist(b, b)
    sp = lambda x, y: float(spearmanr(x, y).statistic)
    out = {"n_facts": len(te), "spearman_cos": sp(flat(cosm(a)), flat(cosm(b))), "spearman_dist": sp(flat(dA), flat(dB))}
    rel = np.array([S.facts[i].relation for i in te]); per = {}
    for r in sorted(set(rel)):
        m = np.nonzero(rel == r)[0]
        if len(m) < 20: continue
        mm = torch.as_tensor(m, device=DEV); ii = torch.triu_indices(len(m), len(m), 1)
        ca, cb = cosm(a[mm])[ii[0], ii[1]].cpu().numpy(), cosm(b[mm])[ii[0], ii[1]].cpu().numpy()
        per[r] = {"n": int(len(m)), "spearman_cos": sp(ca, cb), "spearman_dist": sp(dA[mm][:, mm][ii[0], ii[1]].cpu().numpy(), dB[mm][:, mm][ii[0], ii[1]].cpu().numpy())}
    out["per_relation"] = per
    muA_, muB_, R, s = fit_map(S.c.ZA, S.c.ZB); Mm = apply_map(ZA, muA_, muB_, R, s)
    rd = ((s * dA - dB).abs() / dB.clamp(min=1e-9))[iu[0], iu[1]].cpu().numpy()
    pe = ((Mm - Y).norm(dim=1) / (Y - muB_).norm(dim=1)).cpu().numpy()
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90, 99)}
    out["pairwise_rel_distance_error"] = q(rd); out["pointwise_rel_error"] = q(pe)
    # principal angles between per-relation top-k PC subspaces (train facts)
    tr = S.tr; rt = np.array([S.facts[i].relation for i in tr]); XA, XB = D.Kt(S.A, tr, S.la), D.Kt(S.B, tr, S.lb); sub_ = {}
    for r in sorted(set(rt)):
        m = torch.as_tensor(rt == r, device=DEV)
        if int(m.sum()) < 30: continue
        Pa = torch.linalg.svd(XA[m] - XA[m].mean(0), full_matrices=False)[2][:topk].T; Pb = torch.linalg.svd(XB[m] - XB[m].mean(0), full_matrices=False)[2][:topk].T
        sub_[r] = (Pa, Pb)
    names = sorted(sub_); nR = len(names)
    SA, SB = np.zeros((nR, nR)), np.zeros((nR, nR))
    for i, r1 in enumerate(names):
        for j, r2 in enumerate(names):
            SA[i, j] = float(torch.linalg.svdvals(sub_[r1][0].T @ sub_[r2][0]).mean()); SB[i, j] = float(torch.linalg.svdvals(sub_[r1][1].T @ sub_[r2][1]).mean())
    iu2 = np.triu_indices(nR, 1)
    if nR >= 3:
        out["relation_subspace_arrangement"] = {"n_relations": nR, "spearman_of_offdiag_mean_cos_principal_angles": sp(SA[iu2], SB[iu2]),
                                                "mean_abs_diff": float(np.abs(SA[iu2] - SB[iu2]).mean()), "mean_offdiag_donor": float(SA[iu2].mean()), "mean_offdiag_recipient": float(SB[iu2].mean())}
    return out


# ---------------- 6. subject token choice (mean over subject tokens, patch last vs all) ----------------
def spans(lm, facts, ids):
    out = {}
    for i in ids:
        f = facts[i]; enc = lm.tok(f.prompt, return_offsets_mapping=True); first = last = None
        for k, (s, e) in enumerate(enc["offset_mapping"]):
            if e > s and s < f.sub_end and e > f.sub_start:
                first = k if first is None else first; last = k
        out[i] = (enc["input_ids"], first, last)
    return out


def _run(lm, seqs, hook_fn, layer):
    """forward with a per-batch hook on `layer` output (hook_fn(h, offs)->h or None); returns logits at the last prompt position [B,V]."""
    ar = torch.arange(len(seqs), device=lm.device)
    if lm.plain:
        ids, lens = lm._batch_right(seqs, 0); offs = torch.zeros(len(seqs), dtype=torch.long, device=lm.device); kw = {}
    else:
        ids, m, pos, T = lm._batch(seqs); lens = torch.full((len(seqs),), T, device=lm.device); offs = T - torch.tensor([len(s) for s in seqs], device=lm.device); kw = dict(attention_mask=m, position_ids=pos, use_cache=False)
    def mk(mod, *a):
        pass
    if layer == -1:
        def pre(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]; r = hook_fn(h, offs)
            if r is None: return None
            return ((r,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": r})
        hd = lm.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
    else:
        def hook(mod, inp, outp):
            t = outp[0] if isinstance(outp, tuple) else outp; r = hook_fn(t, offs)
            if r is None: return None
            return (r,) + tuple(outp[1:]) if isinstance(outp, tuple) else r
        hd = lm.layers[layer].register_forward_hook(hook)
    try:
        o = lm.model(ids) if lm.plain else lm.model(input_ids=ids, **kw)
    finally:
        hd.remove()
    lg = (o.logits if hasattr(o, "logits") else o)
    return lg[ar, lens - 1].float()


@torch.no_grad()
def cap_last_mean(lm, sp, ids, layer, bs=64):
    last = np.zeros((len(ids), lm.d), np.float32); mean = np.zeros_like(last); order = sorted(range(len(ids)), key=lambda k: len(sp[ids[k]][0]))
    for b in range(0, len(order), bs):
        sel = order[b:b + bs]; seqs = [sp[ids[k]][0] for k in sel]; st = {}
        def hk(h, offs):
            for r, k in enumerate(sel):
                _, f, l = sp[ids[k]]; o = int(offs[r]); last[k] = h[r, o + l].float().cpu().numpy(); mean[k] = h[r, o + f:o + l + 1].float().mean(0).cpu().numpy()
            return None
        _run(lm, seqs, hk, layer)
    return last, mean


@torch.no_grad()
def patched_first(lm, sp, tgt_ids, vecs, layer, mode, want, bs=64):
    """first-token logp of `want` tokens with vecs patched at the last subject token ('last') or all subject positions ('all'); vecs=None -> unpatched."""
    n = len(tgt_ids); lp = np.zeros(n, np.float32); top1 = np.zeros(n, bool); order = sorted(range(n), key=lambda k: len(sp[tgt_ids[k]][0]))
    for b in range(0, n, bs):
        sel = order[b:b + bs]; seqs = [sp[tgt_ids[k]][0] for k in sel]
        def hk(h, offs):
            if vecs is None: return None
            h = h.clone()
            for r, k in enumerate(sel):
                _, f, l = sp[tgt_ids[k]]; o = int(offs[r]); v = torch.as_tensor(vecs[k], device=h.device, dtype=h.dtype)
                if mode == "last": h[r, o + l] = v
                else: h[r, o + f:o + l + 1] = v
            return h
        lg = torch.log_softmax(_run(lm, seqs, hk, layer), -1)
        for r, k in enumerate(sel):
            lp[k] = lg[r, want[k]].item(); top1[k] = int(lg[r].argmax()) == want[k]
    return lp, top1


def a6_subject(S, dkey=None, A_lm=None):
    own = A_lm is None
    A_lm = A_lm or open_lm(MS.MODELS[dkey]); B = S.B; lm = B.lm; facts = S.facts
    need = sorted(set(S.tr) | set(S.c.tsrc) | set(t for _, t in S.tpairs))
    spA, spB = spans(A_lm, facts, need), spans(lm, facts, need)
    la, lb = S.la, S.lb
    aL, aM = cap_last_mean(A_lm, spA, need, la)
    if own: del A_lm.model; torch.cuda.empty_cache()
    bL, bM = cap_last_mean(lm, spB, need, lb); pos = {i: k for k, i in enumerate(need)}
    tr = [pos[i] for i in S.tr]
    pairs = S.tpairs; src = [pos[s] for s, _ in pairs]; tgt = [t for _, t in pairs]; cl = tgt
    want = [lm.answer_first_tok(facts[s]) for s, _ in pairs]
    base_lp, _ = patched_first(lm, spB, tgt, None, lb, "last", want)
    def run(vec, mode):
        lp, top1 = patched_first(lm, spB, tgt, vec, lb, mode, want); return {"_succ": top1.astype(float), "_gain": lp - base_lp}
    def maps(Xa, Xb, rand=False):
        muA_, muB_, R, s = fit_map(torch.as_tensor(Xa[tr], dtype=torch.float64, device=DEV), torch.as_tensor(Xb[tr], dtype=torch.float64, device=DEV))
        if rand: R = random_R(R.shape[0], R.shape[1], S.seed + 7, DEV)
        return lambda idx: apply_map(torch.as_tensor(Xa[idx], dtype=torch.float64, device=DEV), muA_, muB_, R, s).float().cpu().numpy()
    mean_last = np.tile(bL[tr].mean(0), (len(pairs), 1)); mean_mean = np.tile(bM[tr].mean(0), (len(pairs), 1))
    multi = np.array([spB[t][2] > spB[t][1] for t in tgt]); out = {"n_pairs": len(pairs), "n_multitoken_target_pairs": int(multi.sum())}
    cfgs = {"last_key__patch_last": (aL, bL, "last", mean_last, bL[src]), "mean_key__patch_last": (aM, bM, "last", mean_last, bM[src]),
            "mean_key__patch_all": (aM, bM, "all", mean_mean, bM[src])}
    for name, (Xa, Xb, mode, ctrlv, selfv) in cfgs.items():
        ctrl = run(ctrlv, mode); selfr = run(selfv, mode); tr_ = run(maps(Xa, Xb)(src), mode); rr = run(maps(Xa, Xb, rand=True)(src), mode)
        e = {}
        for sub_name, msk in (("all", np.ones(len(pairs), bool)), ("multi_token_targets", multi)):
            if msk.sum() < 20: continue
            f = lambda r: {k: v[msk] for k, v in r.items()}; cls = [cl[k] for k in np.nonzero(msk)[0]]
            st = swap_stats(f(tr_), f(ctrl), cls, S.seed); ss = swap_stats(f(selfr), f(ctrl), cls, S.seed); sr = swap_stats(f(rr), f(ctrl), cls, S.seed)
            e[sub_name] = {"transfer_top1_mm": ci(st["success_minus_meankey"]), "self_top1_mm": ci(ss["success_minus_meankey"]), "ratio": MS.ratio_ci(f(tr_), f(selfr), f(ctrl), cls, seed=S.seed),
                           "lp_gain_mm": ci(st["lp_gain_minus_meankey"]), "control_random_R_top1_mm": ci(sr["success_minus_meankey"]), "n_facts": st["success"]["n_facts"]}
        out[name] = e
    return out


# ---------------- name-token consolidation dynamics ----------------
NT = {"pythia-410m": dict(repo="EleutherAI/pythia-410m", short="p410", csv=f"{ROOT}/runs/dynamics_pythia/pythia-410m.csv",
                          revs=["step4000", "step8000", "step16000", "step32000", "step64000", "step143000"]),
      "olmicro-275m": dict(repo="allenai/olmicro-275m-base", short="olm275", csv=f"{ROOT}/runs/dynamics_olmicro/olmicro-275m.csv",
                           revs=["stage1-step0001000", "stage1-step0003000", "stage1-step0008000", "stage1-step0021000", "stage1-step0058000", "stage1-step0161186", "main"])}


def key_layers(csv_path):
    import csv as _csv
    best = {}
    for r in _csv.DictReader(open(csv_path)):
        if r["metric"] == "selfswap_A_success_minus_meankey" and r["layer"] not in ("", "-1"):
            st = int(r["step"]); v = float(r["mean"])
            if st not in best or v > best[st][0]: best[st] = (v, int(r["layer"]))
    return {st: l for st, (v, l) in best.items()}


def compact(x):
    return {cfg: {sn: {"ratio": v["ratio"], "transfer_top1_mm": v["transfer_top1_mm"], "self_top1_mm": v["self_top1_mm"], "n_facts": v["n_facts"]} for sn, v in d.items()}
            for cfg, d in x.items() if isinstance(d, dict)}


def name_tokens_main(a, facts, P_mask):
    import dynamics_hf as H
    cfg = NT[a.nt_model]; out_path = f"{a.out_root}/name_tokens_dynamics{a.nt_suffix}.json"; kl = key_layers(cfg["csv"])
    fixed = [int(x) for x in a.nt_layers.split(",")] if a.nt_layers else None
    llama = MS.get_info("llama", facts)
    for rev in cfg["revs"]:
        data = json.load(open(out_path)) if os.path.exists(out_path) else {}
        md = data.setdefault(a.nt_model, {})
        if rev in md and "error" not in md[rev]: continue
        step, tokens = H.rev_info(cfg["repo"], rev); t0 = time.time()
        try:
            key = f"{cfg['short']}_{step}" if cfg["short"] == "p410" else (f"olm275_{'main' if rev == 'main' else rev.replace('stage1-step', '')}")
            lm = open_lm(f"hf:{cfg['repo']}@{rev}"); T = H.info_cached(lm, facts, MS.grid_for(lm.L, stride=1), f"{MS.CACHE}/{key}.npz")
            rec = {"step": step, "tokens": tokens, "key_layer": kl[step], "recall": float(T.recall.mean())}
            for la in (fixed or [kl[step]]):
                tgt = rec if fixed is None else rec.setdefault(f"L{la}", {})
                ids = [int(i) for i in np.nonzero(T.recall)[0]]
                if len(ids) >= a.min_ids:   # (a) self-swap in the model itself
                    S = Setup(T, T, facts, ids, la, la); tgt["self"] = {"n_ids": len(ids), **compact(a6_subject(S, A_lm=T.lm))}; del S
                else: tgt["self"] = {"n_ids": len(ids), "skipped": "too few exactly-recalled facts"}
                sets = {"exact": ([int(i) for i in np.nonzero(T.recall & llama.recall)[0]], 3), "R": ([int(i) for i in np.nonzero(llama.recall & (T.rank < 10) & P_mask)[0]], 5)}
                for sname, (ids2, lb) in sets.items():   # (b) transfer into Llama
                    if len(ids2) < a.min_ids: tgt[f"llama_{sname}"] = {"n_ids": len(ids2), "skipped": "too few"}; continue
                    S = Setup(T, llama, facts, ids2, la, lb); tgt[f"llama_{sname}"] = {"n_ids": len(ids2), "recipient_layer": lb, **compact(a6_subject(S, A_lm=T.lm))}; del S
            md[rev] = rec
            T.free() if hasattr(T.lm, "model") else None; torch.cuda.empty_cache()
        except Exception as ex:
            import traceback; traceback.print_exc(); md[rev] = {"error": repr(ex)[:300], "step": step}
        data[a.nt_model] = md; json.dump(data, open(out_path + ".tmp", "w"), indent=1, default=float); os.replace(out_path + ".tmp", out_path)
        print(f"[name_tokens/{a.nt_model}] {rev} {time.time()-t0:.0f}s", flush=True)
    data = json.load(open(out_path))
    if all(r in data.get(a.nt_model, {}) and "error" not in data[a.nt_model][r] for r in cfg["revs"]): open(f"{a.out_root}/{a.name}.done", "w").write("done\n")
    summarize(a.out_root)


ANALYSES = {"align": a1_align, "cca": a2_cca, "readout": a3_readout, "local": a4_local, "isometry": a5_iso}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="p410_s143000__llama,p410_s4000__llama,p410_s4000__p410_s143000,olm275_main__llama,llama__olm275_main")
    ap.add_argument("--out-root", default=OUT); ap.add_argument("--name", default="geomdeep"); ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--min-ids", type=int, default=150); ap.add_argument("--only", default=None)
    ap.add_argument("--redo", default=None, help="comma list of analyses to delete from existing results and recompute")
    ap.add_argument("--nt-layers", default=None, help="fixed donor layers for --name-tokens (comma list); default = each revision's best self-swap layer")
    ap.add_argument("--nt-suffix", default="")
    ap.add_argument("--name-tokens", action="store_true"); ap.add_argument("--nt-model", default="pythia-410m")
    a = ap.parse_args(); os.makedirs(a.out_root, exist_ok=True)
    if a.summary_only: return summarize(a.out_root)
    facts = load_facts(); nd = {}
    for f in facts: nd.setdefault(f.relation, set()).add(f.answer.lower())
    P_mask = np.array([len(nd[f.relation]) >= 10 for f in facts])
    if a.name_tokens:
        a.min_ids = min(a.min_ids, 100); return name_tokens_main(a, facts, P_mask)
    todo_names = list(ANALYSES) + ["subject"]
    if a.only: todo_names = a.only.split(",")
    complete = True
    for pname in a.pairs.split(","):
        path = f"{a.out_root}/{pname}.json"; data = json.load(open(path)) if os.path.exists(path) else {"pair": pname, "sets": {}}
        if a.redo:
            for sd_ in data["sets"].values():
                for n_ in a.redo.split(","): sd_.pop(n_, None)
        dk, rk = PAIRS[pname]; names = ["cca"] if pname in ONLY2 else todo_names
        want_sets = ["exact", "R"]
        A = B = None
        for sname in want_sets:
            sd = data["sets"].setdefault(sname, {})
            okn = lambda n: n in sd and not (isinstance(sd[n], dict) and 'error' in sd[n])
            if all(okn(n) for n in names): continue
            if A is None:
                A = MS.get_info(dk, facts); B = MS.get_info(rk, facts)
                if A is not B and hasattr(A.lm, "model"): A.free()
                P = {"exact": A.recall & B.recall, "RA": B.recall & (A.rank < 10), "R": B.recall & (A.rank < 10) & P_mask}
            sset = sname; ids = [int(i) for i in np.nonzero(P[sset])[0]]
            if len(ids) < a.min_ids and sname == "exact":
                sset = "RA"; ids = [int(i) for i in np.nonzero(P["RA"])[0]]; sd["_set_used"] = "RA (exact too small)"
            if len(ids) < a.min_ids: sd["_skipped"] = f"n={len(ids)}"; continue
            la, lb = get_layers(pname, sset, A, B, facts, ids, MS.OUT)
            if B.lm is None or not hasattr(B.lm, "model"): B = MS.get_info(rk, facts)
            t0 = time.time(); S = Setup(A, B, facts, ids, la, lb); sd["_info"] = {"n_ids": len(ids), "la": la, "lb": lb, "set_used": sset}
            for nm in names:
                if okn(nm): continue
                t1 = time.time()
                try:
                    sd[nm] = a6_subject(S, dk) if nm == "subject" else ANALYSES[nm](S)
                except Exception as ex:
                    import traceback; traceback.print_exc(); sd[nm] = {"error": repr(ex)[:300]}; complete = False
                json.dump(data, open(path + ".tmp", "w"), indent=1, default=float); os.replace(path + ".tmp", path)
                print(f"[{pname}/{sname}] {nm} {time.time()-t1:.0f}s", flush=True)
            torch.cuda.empty_cache()
        for X in (A, B):
            if X is not None and hasattr(X.lm, "model"): X.free()
    ok = all(all(n in data_sets for n in (["cca"] if p in ONLY2 else todo_names)) and all("error" not in data_sets[n] for n in (["cca"] if p in ONLY2 else todo_names))
             for p in a.pairs.split(",") if os.path.exists(f"{a.out_root}/{p}.json")
             for data_sets in json.load(open(f"{a.out_root}/{p}.json"))["sets"].values() if "_skipped" not in data_sets)
    if ok and all(os.path.exists(f"{a.out_root}/{p}.json") for p in a.pairs.split(",")): open(f"{a.out_root}/{a.name}.done", "w").write("done\n")
    summarize(a.out_root)


def fmt_r(r): return f"{r['mean']:.2f} [{r['lo']:.2f},{r['hi']:.2f}]"


def summarize(root):
    L = ["# Geometry deep-dive: what does a single global rotation miss?", "(auto-generated; cell = transfer/self ratio [95% CI over target facts] unless stated; n = test facts)"]
    D_ = {}
    for p in PAIRS:
        f = f"{root}/{p}.json"
        if os.path.exists(f): D_[p] = json.load(open(f))
    def setsof(d):
        for sn, sd in d["sets"].items():
            if "_info" in sd: yield sn, sd
    L.append("\n## 1. Alignment vs readout (retrieval in key space, baseline rotation)\npair/set | n | top1 | top5 | median rank | swap exact | swap ok | aligned (top1) | swap ok | unaligned (top1)")
    for p, d in D_.items():
        for sn, sd in setsof(d):
            x = sd.get("align")
            if x and "error" not in x: L.append(f"{p} / {sn} ({sd['_info']['set_used']}) | {x['n_test_facts']} | {x['top1']:.2f} | {x['top5']:.2f} | {x['median_rank']:.0f} | {x['swap_success_exact']:.2f} | {x['swap_ok_given_aligned_top1']} | | {x['swap_ok_given_unaligned_top1']} | crosstab {x['crosstab_top1']}")
    L.append("\n## 2. Top-k shared (CCA) directions: transfer ratio vs k\npair/set | rho_heldout_test top1..5 | " + " | ".join(["k"]) )
    for p, d in D_.items():
        for sn, sd in setsof(d):
            x = sd.get("cca")
            if x and "error" not in x:
                ks = " ; ".join(f"k={k}: {fmt_r(v['transfer']['ratio'])} (rand {v['control_random_rot']['ratio']['mean']:.2f})" for k, v in x["by_k"].items())
                L.append(f"{p} / {sn}: held-out rho(test) first5 {x['rho_heldout_test'][:5]} median {np.median(x['rho_heldout_test']):.2f}; baseline rotation {fmt_r(x['baseline_rotation']['ratio'])} | {ks}")
    L.append("\n## 3. Readout-weighted metric")
    for p, d in D_.items():
        for sn, sd in setsof(d):
            x = sd.get("readout")
            if x and "error" not in x:
                wp = " ; ".join(f"{k}: {fmt_r(v['transfer']['ratio'])} Merr {v['rel_err_Mmetric']:.2f} (scale/s {v.get('scale_over_baseline_s', 1.0):.2f})" for k, v in x["weighted_procrustes"].items())
                L.append(f"{p} / {sn}: top64 readout energy {x['energy_in_top64']:.2f}; rel err Euclid {x['rel_err_euclid']:.2f} vs M-metric {x['rel_err_Mmetric']:.2f}; error energy in readout subspace {x['error_energy_in_readout_subspace']:.3f} (true key {x['true_key_energy_in_readout_subspace']:.3f}, mapped {x['mapped_key_energy_in_readout_subspace']:.3f}); baseline {fmt_r(x['baseline_rotation']['ratio'])} | {wp} (val-chosen {x['val_chosen']})")
    L.append("\n## 4. Local vs global Procrustes")
    for p, d in D_.items():
        for sn, sd in setsof(d):
            x = sd.get("local")
            if x and "error" not in x:
                L.append(f"{p} / {sn}: " + " ; ".join(f"{k}: {fmt_r(v['ratio'])}" for k, v in x.items() if isinstance(v, dict)))
    L.append("\n## 5. Isometry / distortion / relation arrangement")
    for p, d in D_.items():
        for sn, sd in setsof(d):
            x = sd.get("isometry")
            if x and "error" not in x:
                ra = x.get("relation_subspace_arrangement", {})
                L.append(f"{p} / {sn}: spearman cos {x['spearman_cos']:.2f}, dist {x['spearman_dist']:.2f}; pairwise rel dist err median {x['pairwise_rel_distance_error']['p50']:.2f} (p90 {x['pairwise_rel_distance_error']['p90']:.2f}); pointwise rel err median {x['pointwise_rel_error']['p50']:.2f} (p90 {x['pointwise_rel_error']['p90']:.2f}); relation arrangement spearman {ra.get('spearman_of_offdiag_mean_cos_principal_angles')}, n_rel {ra.get('n_relations')}")
    L.append("\n## 6. Subject-token choice (first-token top-1 metric)")
    for p, d in D_.items():
        for sn, sd in setsof(d):
            x = sd.get("subject")
            if x and "error" not in x:
                for cfg in ("last_key__patch_last", "mean_key__patch_last", "mean_key__patch_all"):
                    for sub_name, v in x.get(cfg, {}).items():
                        L.append(f"{p} / {sn} / {cfg} / {sub_name}: ratio {fmt_r(v['ratio'])}, transfer {v['transfer_top1_mm']['mean']:+.3f}, self {v['self_top1_mm']['mean']:+.3f}, randR {v['control_random_R_top1_mm']['mean']:+.3f}, n_facts {v['n_facts']}")
    nt_path = f"{root}/name_tokens_dynamics.json"
    ntl_path = f"{root}/name_tokens_dynamics_layers.json"
    if os.path.exists(ntl_path):
        L.append("\n## 7b. Name-token consolidation at FIXED donor layers (removes the per-revision key-layer confound): ratio into Llama exact / R, last vs whole-name (patched at all subject positions); self-swap (top1 minus mean-key) in the model")
        for m, rv in json.load(open(ntl_path)).items():
            for rev, r in sorted(rv.items(), key=lambda kv: kv[1].get("step", 0)):
                if "error" in r: L.append(f"  {m} {rev}: ERROR {r['error'][:100]}"); continue
                for lk in sorted(k for k in r if k.startswith("L") and isinstance(r[k], dict)):
                    t = r[lk]
                    def v(sec, cfgn, f):
                        try: x = t[sec][cfgn]["all"][f]; return x["mean"] if isinstance(x, dict) else x
                        except Exception: return float("nan")
                    L.append(f"  {m} step {r['step']} {lk}: self last {v('self','last_key__patch_last','self_top1_mm'):+.2f} whole {v('self','mean_key__patch_all','self_top1_mm'):+.2f} (n_self {t['self'].get('n_ids')}) | Llama exact ratio last {v('llama_exact','last_key__patch_last','ratio'):.2f} whole {v('llama_exact','mean_key__patch_all','ratio'):.2f} | R last {v('llama_R','last_key__patch_last','ratio'):.2f} whole {v('llama_R','mean_key__patch_all','ratio'):.2f}")
    if os.path.exists(nt_path):
        L.append("\n## 7. Name-token consolidation over training: whole-name (mean over subject tokens, patched at ALL subject positions) vs last-token (patched at last)\n"
                 "first-token top-1 metric, minus mean-key. self = own key swapped within the model (n facts it recalls exactly); Llama = transfer ratio into Llama (exact / R sets); gap = whole-name minus last-token")
        for m, rv in json.load(open(nt_path)).items():
            L.append(f"\n{m}: step | tokens(B) | key layer | recall | self last | self whole-name | gap | ratio->Llama exact last | whole | gap | ratio R last | whole | gap | n")
            for rev, r in sorted(rv.items(), key=lambda kv: kv[1].get("step", 0)):
                if "error" in r: L.append(f"  {rev}: ERROR {r['error'][:100]}"); continue
                def g(sec, cfgn, f):
                    try: return r[sec][cfgn]["all"][f]
                    except Exception: return None
                def sw(sec, cfgn): v = g(sec, cfgn, "self_top1_mm"); return None if v is None else v["mean"]
                def rt(sec, cfgn): v = g(sec, cfgn, "ratio"); return None if v is None else v["mean"]
                f2 = lambda x: "-" if x is None else f"{x:+.2f}"
                sl, sa = sw("self", "last_key__patch_last"), sw("self", "mean_key__patch_all")
                row = f"  {r['step']} | {r['tokens']/1e9:.1f} | L{r['key_layer']} | {r['recall']*100:.1f}% | {f2(sl)} | {f2(sa)} | {f2(None if sl is None or sa is None else sa-sl)}"
                for sec in ("llama_exact", "llama_R"):
                    a1, a2 = rt(sec, "last_key__patch_last"), rt(sec, "mean_key__patch_all")
                    row += f" | {f2(a1)} | {f2(a2)} | {f2(None if a1 is None or a2 is None else a2-a1)}"
                row += f" | n self {r['self'].get('n_ids')} / exact {r.get('llama_exact', {}).get('n_ids')} / R {r.get('llama_R', {}).get('n_ids')}"
                L.append(row)
    errs = [(p, sn, k) for p, d in D_.items() for sn, sd in d["sets"].items() for k, v in sd.items() if isinstance(v, dict) and "error" in v]
    if errs: L.append("\nERRORS: " + str(errs))
    open(f"{root}/summary.md", "w").write("\n".join(L) + "\n"); print("wrote", f"{root}/summary.md")


if __name__ == "__main__":
    main()
