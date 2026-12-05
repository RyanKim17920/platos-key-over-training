"""Shared helpers for the analysis scripts (dynamics_hf.py, map_sweep.py, geom_deep.py): debiased linear CKA,
key views per layer, same-layer Procrustes transfer, answer NLL and attribute probes. Metric definitions: README."""
import math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plato.core import Swapper, apply_map, fit_map, make_pairs
from plato.facts import split_by_subject
from plato.probe import swap_stats

DEV = "cuda"
COLS = ["run", "depth_L", "step", "tokens", "layer", "layer_frac", "metric", "mean", "lo", "hi", "n"]


# ---------- debiased linear CKA (unbiased HSIC; Song et al. 2012 / Nguyen et al. 2021) ----------
def gram(X):
    x = torch.as_tensor(X, dtype=torch.float64, device=DEV)
    K = x @ x.T
    K.fill_diagonal_(0)
    return K


def hsic_u(K, L):
    n = K.shape[0]
    return ((K * L).sum() + K.sum() * L.sum() / ((n - 1) * (n - 2)) - 2.0 / (n - 2) * (K.sum(1) @ L.sum(1))) / (n * (n - 3))


def cka_u(K, L):
    h = hsic_u(K, L); a = hsic_u(K, K); b = hsic_u(L, L)
    return float(h / torch.sqrt(a * b)) if a > 0 and b > 0 else float("nan")


def cka_band(K, L, subs):
    """full-data debiased CKA + a subsampling band (lo/hi = 2.5/97.5 pct over random 80% subsets; NOT a bootstrap CI)."""
    full = cka_u(K, L)
    vals = []
    for idx in subs:
        ix = torch.as_tensor(idx, device=DEV)
        vals.append(cka_u(K[ix][:, ix], L[ix][:, ix]))
    vals = [v for v in vals if v == v]
    return full, (float(np.percentile(vals, 2.5)) if vals else float("nan")), (float(np.percentile(vals, 97.5)) if vals else float("nan"))


def full_keys(info):  # [n, 1+L, d]: layer order [-1, 0..L-1]
    return np.concatenate([info.embed[:, None], info.keys], 1)


def raw(X, ids, l):
    return X.embed[ids] if l == -1 else X.keys[ids, X.layers.index(l)]


def Kt(X, ids, l):
    return torch.as_tensor(raw(X, ids, l), dtype=torch.float64, device=DEV)


def split_pairs(facts, ids, seed, ppf_target=400, sets=("val", "test")):
    sub = [facts[i] for i in ids]
    tr, va, te = split_by_subject(sub, seed=seed)
    ppf = lambda n: max(1, min(8, math.ceil(ppf_target / max(n, 1))))
    out = {"train": tr, "val": va, "test": te}
    out["vpairs"] = make_pairs(facts, va, ppf(len(va)), seed + 1)
    out["tpairs"] = make_pairs(facts, te, ppf(len(te)), seed + 2)
    return out


def mk_swapper(B, facts, pairs):
    sw = Swapper(B.lm, facts, None, None)
    sw.items = B.items
    for i in set(x for p in pairs for x in p):
        sw.aft[i] = B.lm.answer_first_tok(facts[i])
    return sw


def diag_transfer(A, B, facts, ids, seed=0, min_split=(30, 10)):
    """donor A -> recipient B(model loaded), SAME layer (diagonal only). -> {layer: (transfer_stats, self_stats)}"""
    sp = split_pairs(facts, ids, seed)
    if len(sp["train"]) < min_split[0] or len(sp["tpairs"]) < min_split[1]:
        return {}
    tp = sp["tpairs"]
    sw = mk_swapper(B, facts, tp)
    src, cl = [s for s, _ in tp], [t for _, t in tp]
    res = {}
    for l in [-1] + A.layers:
        ZA, ZB = Kt(A, sp["train"], l), Kt(B, sp["train"], l)
        muA, muB, R, s = fit_map(ZA, ZB)
        mean = np.tile(ZB.mean(0).float().cpu().numpy(), (len(tp), 1))
        mapped = apply_map(Kt(A, src, l), muA, muB, R, s).float().cpu().numpy()
        c = sw.run(tp, mean, l, max_new=6)
        res[l] = (swap_stats(sw.run(tp, mapped, l, max_new=6), c, cl, seed),
                  swap_stats(sw.run(tp, raw(B, src, l), l, max_new=6), c, cl, seed))
    return res


# ---------- extra per-checkpoint metrics: answer NLL, attribute probes ----------
@torch.no_grad()
def answer_nll(lm, facts, items, bs=64):
    """total NLL (nats) of the full answer token sequence (" "+answer) given the cloze prompt, per fact; + n tokens."""
    ids = sorted(items)
    seqs, spans, keep = [], [], []
    for i in ids:
        p = items[i][0]
        full = lm.tok(facts[i].prompt + " " + facts[i].answer)["input_ids"]
        if len(full) > len(p) and full[:len(p)] == p:
            seqs.append(full); spans.append((len(p), len(full))); keep.append(i)
    nll = np.zeros(len(keep)); ntok = np.zeros(len(keep))
    order = sorted(range(len(keep)), key=lambda k: len(seqs[k]))
    for b in range(0, len(order), bs):
        sel = order[b:b + bs]
        x, lens = lm._batch_right([seqs[k] for k in sel], 0)
        lg = torch.log_softmax(lm.model(x).logits.float(), -1)
        for r, k in enumerate(sel):
            a0, a1 = spans[k]
            tgt = torch.tensor(seqs[k][a0:a1], device=x.device)
            nll[k] = -lg[r, torch.arange(a0 - 1, a1 - 1, device=x.device), tgt].sum().item()
            ntok[k] = a1 - a0
    return keep, nll, ntok


def _probe_fit(Xtr, ytr, Xev, yev, lam, C, steps=150):
    W = torch.zeros(Xtr.shape[1], C, device=DEV, requires_grad=True)
    b = torch.zeros(C, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + lam * (W ** 2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        return ((Xev @ W + b).argmax(1) == yev).float().cpu().numpy()


def probe_layer(X, facts, split, rels):
    """L2-regularised softmax probe per relation; lambda chosen on VAL; TEST correctness. Returns
    {rel: (correct[n_test], majority_correct[n_test], test_subjects)}."""
    out = {}
    for r in rels:
        sp = {k: [i for i in split[k] if facts[i].relation == r] for k in split}
        if len(sp["train"]) < 20 or len(sp["test"]) < 5:
            continue
        classes = {a: j for j, a in enumerate(sorted({facts[i].answer for i in sp["train"]}))}
        lab = lambda ids: torch.tensor([classes.get(facts[i].answer, -1) for i in ids], device=DEV)
        xt = torch.as_tensor(X[sp["train"]], device=DEV, dtype=torch.float32)
        mu, sd = xt.mean(0), xt.std(0) + 1e-6
        f = lambda ids: (torch.as_tensor(X[ids], device=DEV, dtype=torch.float32) - mu) / sd
        Xtr, Xva, Xte = f(sp["train"]), f(sp["val"]), f(sp["test"])
        ytr, yva, yte = lab(sp["train"]), lab(sp["val"]), lab(sp["test"])
        C = len(classes)
        best = max(((_probe_fit(Xtr, ytr, Xva, yva, lam, C).mean(), lam) for lam in (1e-3, 1e-2, 1e-1)))[1]
        corr = _probe_fit(Xtr, ytr, Xte, yte, best, C)
        maj = torch.bincount(ytr, minlength=C).argmax()
        out[r] = (corr, (yte == maj).float().cpu().numpy(), [facts[i].subject for i in sp["test"]])
    return out
