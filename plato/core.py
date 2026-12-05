"""Stage 1 (per-model recall + keys) and stage 2 (pair: fit, sweep, test, controls)."""
import json, os, time, math, random
import numpy as np, torch
from . import ROOT
from .facts import load_facts, split_by_subject
from .lm import LM, starts_with_answer

LM_FACTORY = None  # optional: callable(name)->LM for non-HF backends (e.g. lambda n: LM(n, loader=my_loader))


def _make_lm(name):
    return LM_FACTORY(name) if LM_FACTORY else LM(name)

DEPTH_FRAC = 0.65  # keys stored / swept for layers <= this fraction of depth


def slug(name):
    # fp32 runs (PLATO_DTYPE=fp32) get separate caches/results so they never mix with bf16
    return name.replace("/", "--") + ("-fp32" if os.environ.get("PLATO_DTYPE") == "fp32" else "")


def grid_layers(L, frac=0.6):
    """Layer indices (block outputs) for the sweep: all if L<24 else every 2nd; first `frac` of depth."""
    hi = max(1, int(round(frac * L)))
    step = 1 if L < 24 else 2
    return list(range(0, hi, step)) if step == 1 else list(range(1, hi, step))


def stage_keys(name, max_new=8, bs=64, force=False):
    d = f"{ROOT}/cache/{slug(name)}"
    if os.path.exists(f"{d}/keys.npy") and not force:
        return d
    os.makedirs(d, exist_ok=True)
    facts = load_facts()
    lm = _make_lm(name)
    t0 = time.time()
    items = lm.prep(facts)
    ok = [i for i, (ids, idx) in enumerate(items) if idx is not None]
    texts, _, _ = lm.generate([items[i] for i in ok], max_new=max_new, bs=bs)
    rec = [i for i, t in zip(ok, texts) if starts_with_answer(t, facts[i].answer)]
    gen = {facts[i].id: t for i, t in zip(ok, texts)}
    layers = list(range(0, min(lm.L, int(math.ceil(DEPTH_FRAC * lm.L)) + 1)))
    keys = lm.capture([items[i] for i in rec], layers, bs=bs)
    np.save(f"{d}/keys.npy", keys)
    json.dump({"model": name, "L": lm.L, "d": lm.d, "layers": layers, "fact_ids": rec, "n_facts": len(facts),
               "n_recalled": len(rec), "gen": {str(i): gen[i] for i in rec},
               "by_relation": _by_rel(facts, rec), "secs": time.time() - t0}, open(f"{d}/meta.json", "w"))
    print(f"[keys] {name}: recalled {len(rec)}/{len(facts)} in {time.time()-t0:.0f}s", flush=True)
    del lm
    torch.cuda.empty_cache()
    return d


def _by_rel(facts, rec):
    out = {}
    for i in rec:
        out[facts[i].relation] = out.get(facts[i].relation, 0) + 1
    return out


# ---------- map ----------
def fit_map(ZA, ZB, shuffle_seed=None):
    """ZA [n,dA], ZB [n,dB] float64 torch. Returns (muA, muB, R[dB,dA], s). Maps z -> muB + s*R(z-muA).
    s = ||ZB~||_F/||ZA~||_F so mapped donor keys have the recipient's scale (R is semi-orthogonal)."""
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = ZA - muA, ZB - muB
    if shuffle_seed is not None:
        g = torch.Generator().manual_seed(shuffle_seed)
        A = A[torch.randperm(A.shape[0], generator=g).to(A.device)]
    M = B.T @ A
    if os.environ.get("PLATO_FAST_SVD") == "1":  # fp32 gesvdj: ~10x faster than fp64 gesvd; R = U Vh is orthogonal either way
        U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False, driver="gesvdj")
        return muA, muB, (U @ Vh).to(A.dtype), B.norm() / ZA.sub(muA).norm()
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return muA, muB, U @ Vh, B.norm() / ZA.sub(muA).norm()


def random_R(dB, dA, seed, device):
    g = torch.Generator().manual_seed(seed)
    G = torch.randn(max(dB, dA), min(dB, dA), generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(G)
    Q = Q.to(device)
    return Q if dB >= dA else Q.T  # dB x dA with orthonormal columns/rows


def apply_map(Z, muA, muB, R, s):
    return muB + s * (Z - muA) @ R.T


def mknn(XA, XB, k=10):
    """Mutual kNN overlap (PRH): mean over points of |kNN_A ∩ kNN_B|/k, cosine on L2-normed features."""
    def nbrs(X):
        X = torch.nn.functional.normalize(X, dim=1)
        S = X @ X.T
        S.fill_diagonal_(-1e9)
        return S.topk(k, dim=1).indices
    na, nb = nbrs(XA), nbrs(XB)
    n = XA.shape[0]
    ma = torch.zeros(n, n, dtype=torch.bool, device=XA.device)
    mb = torch.zeros_like(ma)
    ma.scatter_(1, na, True)
    mb.scatter_(1, nb, True)
    return (ma & mb).sum(1).float().mean().item() / k


# ---------- pairs ----------
def make_pairs(facts, ids, ppf, seed):
    """(src, tgt) fact ids within `ids`: same relation, different answer & subject."""
    rng = random.Random(seed)
    byrel = {}
    for i in ids:
        byrel.setdefault(facts[i].relation, []).append(i)
    pairs = []
    for t in ids:
        cand = [s for s in byrel[facts[t].relation]
                if facts[s].answer.lower() != facts[t].answer.lower() and facts[s].subject != facts[t].subject]
        rng.shuffle(cand)
        pairs += [(s, t) for s in cand[:ppf]]
    return pairs


class Swapper:
    """Evaluates swap success on recipient B."""
    def __init__(self, lmB, facts, pos_in_B, KB_fn):
        self.lm, self.facts = lmB, facts
        self.items = {}
        self.aft = {}
        self.base_lp = {}

    def prep(self, ids):
        need = [i for i in ids if i not in self.items]
        for i, it in zip(need, self.lm.prep([self.facts[i] for i in need])):
            self.items[i] = it
            self.aft[i] = self.lm.answer_first_tok(self.facts[i])

    def baseline_lp(self, pairs):
        """logp of src-answer first token under unpatched tgt prompt."""
        todo = [p for p in pairs if p not in self.base_lp]
        if todo:
            _, lp, _ = self.lm.generate([self.items[t] for _, t in todo], max_new=1,
                                        want_first_logp=[self.aft[s] for s, _ in todo])
            for p, v in zip(todo, lp):
                self.base_lp[p] = float(v)
        return np.array([self.base_lp[p] for p in pairs])

    def run(self, pairs, vecs, layer, max_new=8, bs=64):
        texts, lp, top1 = self.lm.generate([self.items[t] for _, t in pairs], patch_layer=layer,
                                           patch_vecs=vecs.astype(np.float32), max_new=max_new, bs=bs,
                                           want_first_logp=[self.aft[s] for s, _ in pairs])
        succ = np.array([starts_with_answer(t, self.facts[s].answer) for t, (s, _) in zip(texts, pairs)])
        gain = lp - self.baseline_lp(pairs)
        return {"exact": float(succ.mean()), "top1": float(top1.mean()), "lp_gain": float(gain.mean()),
                "_succ": succ, "_top1": top1, "_gain": gain}


def breakdown(out, tpairs, facts, shared, min_distinct=10):
    """Per-relation metrics + chance floor + filtered (relations with >=min_distinct answers) aggregates."""
    from collections import Counter
    ans = {}
    for i in shared:
        ans.setdefault(facts[i].relation, Counter())[facts[i].answer.lower()] += 1
    rel = np.array([facts[t].relation for _, t in tpairs])
    chance = np.array([ans[facts[t].relation][facts[s].answer.lower()] / sum(ans[facts[t].relation].values())
                       for s, t in tpairs])
    res = {"per_relation": {}}
    keep = np.array([len(ans[r]) >= min_distinct for r in rel])
    for r in sorted(set(rel)):
        m = rel == r
        d = {"n_pairs": int(m.sum()), "n_distinct_answers": len(ans[r]), "chance_freq_src_answer": float(chance[m].mean())}
        for k in ("transfer", "self_swap", "control_random_R", "control_shuffled"):
            d[k] = float(out[k]["_succ"][m].mean())
        res["per_relation"][r] = d
    res["chance_overall"] = float(chance.mean())
    res[f"filtered_distinct_ge_{min_distinct}"] = {"n_pairs": int(keep.sum()), "chance": float(chance[keep].mean()) if keep.any() else None}
    for k in ("transfer", "self_swap", "control_random_R", "control_shuffled"):
        for mk, key in (("exact", "_succ"), ("top1", "_top1"), ("lp_gain", "_gain")):
            if keep.any():
                res[f"filtered_distinct_ge_{min_distinct}"][f"{k}_{mk}"] = float(out[k][key][keep].mean())
    return res


def run_pair(donor, recip, seed=0, ppf_target=400, max_sweep_pairs=500, tag=None, dev="cuda"):
    t0 = time.time()
    facts = load_facts()
    dA = stage_keys(donor)
    dB = stage_keys(recip)
    mA, mB = json.load(open(f"{dA}/meta.json")), json.load(open(f"{dB}/meta.json"))
    KA, KB = np.load(f"{dA}/keys.npy", mmap_mode="r"), np.load(f"{dB}/keys.npy", mmap_mode="r")
    posA = {f: j for j, f in enumerate(mA["fact_ids"])}
    posB = {f: j for j, f in enumerate(mB["fact_ids"])}
    shared = sorted(set(posA) & set(posB))
    out_dir = f"{ROOT}/runs/{tag or 'phase0'}/{slug(donor)}__to__{slug(recip)}"
    os.makedirs(out_dir, exist_ok=True)
    res = {"donor": donor, "recipient": recip, "L_donor": mA["L"], "L_recip": mB["L"],
           "n_recall_donor": mA["n_recalled"], "n_recall_recip": mB["n_recalled"], "n_total_facts": len(facts),
           "n_shared": len(shared), "by_relation_shared": _by_rel(facts, shared)}
    sub = [facts[i] for i in shared]
    tr, va, te = split_by_subject(sub, seed=seed)
    pass  # split_by_subject already returns global fact ids
    res["n_split"] = {"train": len(tr), "val": len(va), "test": len(te)}
    print(f"[pair] shared={len(shared)} train/val/test={len(tr)}/{len(va)}/{len(te)}", flush=True)
    if len(tr) < 20 or len(va) < 5 or len(te) < 5:
        res["error"] = "too few shared facts"
        json.dump(res, open(f"{out_dir}/result.json", "w"), indent=1)
        return res

    ppf = lambda n: max(1, min(8, math.ceil(ppf_target / max(n, 1))))
    vpairs = make_pairs(facts, va, ppf(len(va)), seed + 1)
    tpairs = make_pairs(facts, te, ppf(len(te)), seed + 2)
    rng = random.Random(seed)
    if len(vpairs) > max_sweep_pairs:
        vpairs = rng.sample(vpairs, max_sweep_pairs)
    res["n_pairs"] = {"val_sweep": len(vpairs), "test": len(tpairs)}

    layersA, layersB = mA["layers"], mB["layers"]
    gA = [l for l in grid_layers(mA["L"]) if l in layersA]
    gB = [l for l in grid_layers(mB["L"]) if l in layersB]

    def keys(K, pos, layers, ids, l):
        return torch.as_tensor(np.asarray(K[[pos[i] for i in ids], layers.index(l)]), dtype=torch.float64, device=dev)

    # mKNN (shared facts, capped)
    mk_ids = shared if len(shared) <= 3000 else rng.sample(shared, 3000)
    mk = np.zeros((len(gA), len(gB)))
    cacheB = {lb: keys(KB, posB, layersB, mk_ids, lb).float() for lb in gB}
    for a, la in enumerate(gA):
        XA = keys(KA, posA, layersA, mk_ids, la).float()
        for b, lb in enumerate(gB):
            mk[a, b] = mknn(XA, cacheB[lb])
    del cacheB
    res["mknn_best"] = {"la": gA[int(np.unravel_index(mk.argmax(), mk.shape)[0])],
                        "lb": gB[int(np.unravel_index(mk.argmax(), mk.shape)[1])], "val": float(mk.max())}
    np.save(f"{out_dir}/mknn.npy", mk)

    lm = _make_lm(recip)
    sw = Swapper(lm, facts, posB, None)
    sw.prep(list({x for p in vpairs + tpairs for x in p}) + [i for i in shared])
    # identity check (own key, same fact, at mid-grid layer and a later one)
    idc = {}
    ids_chk = shared[:: max(1, len(shared) // 400)][:400]
    base_txt, _, _ = lm.generate([sw.items[i] for i in ids_chk], max_new=8)
    for lb in sorted({gB[len(gB) // 2], gB[-1]}):
        v = np.asarray(KB[[posB[i] for i in ids_chk], layersB.index(lb)])
        t2, _, _ = lm.generate([sw.items[i] for i in ids_chk], patch_layer=lb, patch_vecs=v, max_new=8)
        idc[str(lb)] = float(np.mean([a == b for a, b in zip(base_txt, t2)]))
    res["identity_check"] = idc
    print("[identity]", idc, flush=True)

    # sweep on val
    ZtA = {la: keys(KA, posA, layersA, tr, la) for la in gA}
    ZtB = {lb: keys(KB, posB, layersB, tr, lb) for lb in gB}
    heat = {m: np.zeros((len(gA), len(gB))) for m in ("exact", "top1", "lp_gain")}
    vsrc = [s for s, _ in vpairs]
    for a, la in enumerate(gA):
        ZvA = keys(KA, posA, layersA, vsrc, la)
        for b, lb in enumerate(gB):
            muA, muB, R, s = fit_map(ZtA[la], ZtB[lb])
            vec = apply_map(ZvA, muA, muB, R, s).float().cpu().numpy()
            r = sw.run(vpairs, vec, lb, max_new=6)
            for m in heat: heat[m][a, b] = r[m]
        print(f"[sweep] la={la} best-so-far exact={heat['exact'].max():.3f} ({time.time()-t0:.0f}s)", flush=True)
    for m in heat: np.save(f"{out_dir}/val_heat_{m}.npy", heat[m])
    res["grid"] = {"A": gA, "B": gB}

    def pick(h, h2):
        key = h + 1e-3 * h2
        a, b = np.unravel_index(key.argmax(), key.shape)
        return gA[a], gB[b]

    def test_at(la, lb):
        tsrc = [s for s, _ in tpairs]
        ZeA, ZeB = ZtA.get(la) if la in ZtA else keys(KA, posA, layersA, tr, la), ZtB[lb]
        ZsA = keys(KA, posA, layersA, tsrc, la)
        muA, muB, R, s = fit_map(ZeA, ZeB)
        out = {"la": la, "lb": lb, "frac_depth_A": (la + 1) / mA["L"], "frac_depth_B": (lb + 1) / mB["L"]}
        out["transfer"] = sw.run(tpairs, apply_map(ZsA, muA, muB, R, s).float().cpu().numpy(), lb)
        own = np.asarray(KB[[posB[i] for i in tsrc], layersB.index(lb)])
        out["self_swap"] = sw.run(tpairs, own, lb)
        Rr = random_R(R.shape[0], R.shape[1], seed + 7, dev)
        out["control_random_R"] = sw.run(tpairs, apply_map(ZsA, muA, muB, Rr, s).float().cpu().numpy(), lb)
        _, _, Rs, ss = fit_map(ZeA, ZeB, shuffle_seed=seed + 11)
        out["control_shuffled"] = sw.run(tpairs, apply_map(ZsA, muA, muB, Rs, ss).float().cpu().numpy(), lb)
        out["breakdown"] = breakdown(out, tpairs, facts, shared)
        for k in ("transfer", "self_swap", "control_random_R", "control_shuffled"):
            out[k] = {a: b for a, b in out[k].items() if not a.startswith("_")}
        out["norms"] = {"mapped_donor_keys_mean_norm": float(apply_map(ZsA, muA, muB, R, s).norm(dim=1).mean()),
                        "recipient_keys_mean_norm_test_src": float(torch.as_tensor(own).norm(dim=1).mean()),
                        "donor_keys_mean_norm": float(ZsA.norm(dim=1).mean()),
                        "s": float(s), "recip_train_centered_fro_over_donor": float(s)}
        e = out["transfer"]["exact"]; ss_ = out["self_swap"]["exact"]
        out["ratio_transfer_over_self"] = e / ss_ if ss_ > 0 else None
        out["mknn_here"] = float(mk[gA.index(la), gB.index(lb)])
        out["scale_s"] = float(s)
        return out

    # per-recipient-layer curves (val): best transfer over lA, and self-swap at lB
    vown = {}
    curves = []
    for b, lb in enumerate(gB):
        v = np.asarray(KB[[posB[i] for i in vsrc], layersB.index(lb)])
        ss = sw.run(vpairs, v, lb, max_new=6)
        a_best = int(np.argmax(heat["exact"][:, b] + 1e-3 * heat["lp_gain"][:, b]))
        curves.append({"lb": lb, "frac_depth_B": (lb + 1) / mB["L"], "best_la": gA[a_best],
                       "best_transfer_exact": float(heat["exact"][a_best, b]),
                       "best_transfer_top1": float(heat["top1"][a_best, b]),
                       "best_transfer_lp_gain": float(heat["lp_gain"][a_best, b]),
                       "self_swap_exact": ss["exact"], "self_swap_top1": ss["top1"], "self_swap_lp_gain": ss["lp_gain"],
                       "mknn_best_over_la": float(mk[:, b].max())})
    res["layer_curves_val"] = curves
    la, lb = pick(heat["exact"], heat["lp_gain"])
    mid = [b for b, l in enumerate(gB) if 0.2 <= (l + 1) / mB["L"] <= 0.4]
    if not mid:
        mid = [int(np.argmin([abs((l + 1) / mB["L"] - 0.3) for l in gB]))]
    key = heat["exact"][:, mid] + 1e-3 * heat["lp_gain"][:, mid]
    am, bm = np.unravel_index(key.argmax(), key.shape)
    res["midband_B_frac_0.2_0.4"] = {"layers_B": [gB[b] for b in mid]}
    res["best_midband"] = test_at(gA[am], gB[mid[bm]])
    res["best_by_exact"] = test_at(la, lb) if (gA[am], gB[mid[bm]]) != (la, lb) else res["best_midband"]
    la2, lb2 = pick(heat["top1"], heat["lp_gain"])
    res["best_by_rank"] = res["best_by_exact"] if (la2, lb2) == (la, lb) else test_at(la2, lb2)
    res["val_best_exact"] = float(heat["exact"].max())
    res["secs"] = time.time() - t0
    json.dump(res, open(f"{out_dir}/result.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("n_shared", "n_split", "identity_check", "best_by_exact")}, indent=1))
    return res
