"""In-memory pair comparison for checkpoint probing (Phase 2). Reuses the Phase-0 pieces in core.py.

Fact-set definitions ("know" masks), per model per fact:
  recall = greedy continuation starts with the answer (exact);  rank = rank of the answer's first token at the
  end of the prompt (0 = argmax).  Modes for the shared set of a donor/recipient pair:
    exact : both models recall the fact exactly (the Phase-0 definition)
    topk  : both models have the answer's first token in their top-K (K=10) at the prompt  (works before exact recall)
    refmix: reference model recalls exactly AND the small model has rank < K   (used for the HF-reference comparisons)
"""
import math, random, time
import numpy as np, torch
from .core import fit_map, apply_map, random_R, mknn, make_pairs, Swapper, breakdown
from .facts import split_by_subject

TOPK = 10
SWEEP_BS = 256  # 1-token sweep generations: large batch (one call per cell for <=256 pairs)
TEST_BS = 128


def grid_for(L, legacy=False, stride=None):
    """Block-output layers to probe. v2 (default): EVERY block 0..L-1 for small models (L<24), every 2nd (odd) block
    for deep ones; the embedding output (layer -1) is added by the comparison code. legacy=True: v1 behaviour,
    blocks with (l+1)/L <= 0.7 (min 2 layers). stride overrides the default stride (1 small / 2 deep)."""
    if legacy:
        hi = max(min(L, 2), int(math.floor(0.7 * L + 1e-9)))
        ls = list(range(hi))
        return ls[1::2] if L >= 24 else ls
    stride = stride or (1 if L < 24 else 2)
    return list(range(0, L)) if stride == 1 else list(range(stride - 1, L, stride))


class Info:
    """A loaded model + its keys/recall/rank for one fact list (keys indexed by fact id)."""
    def __init__(self, lm, facts, layers, bs=128):
        self.lm, self.facts, self.layers, self.L, self.d = lm, facts, layers, lm.L, lm.d
        n = len(facts)
        items = lm.prep(facts)
        self.items = {i: it for i, it in enumerate(items) if it[1] is not None}
        valid = sorted(self.items)
        want = {i: lm.answer_first_tok(facts[i]) for i in valid}
        texts, lp, top1 = lm.generate([self.items[i] for i in valid], max_new=8, bs=bs,
                                      want_first_logp=[want[i] for i in valid])
        from .lm import starts_with_answer
        self.recall = np.zeros(n, bool)
        self.rank = np.full(n, 10 ** 9, dtype=np.int64)
        self.lp = np.full(n, -1e9, dtype=np.float32)
        for k, i in enumerate(valid):
            self.recall[i] = starts_with_answer(texts[k], facts[i].answer)
            self.rank[i] = lm.last_rank[k]
            self.lp[i] = lp[k]
        self.keys = np.zeros((n, len(layers), lm.d), np.float32)
        self.keys[valid] = lm.capture([self.items[i] for i in valid], layers, bs=bs)
        # embedding-output key (input of block 0) at the last subject token: the "identity floor" (layer -1)
        self.embed = np.zeros((n, lm.d), np.float32)
        self.embed[valid] = lm.capture([self.items[i] for i in valid], [-1], bs=bs)[:, 0]

    def free(self):
        del self.lm.model
        torch.cuda.empty_cache()


def select(A, B, mode, k=TOPK):
    if mode == "exact":  # PRIMARY: both models recall the fact exactly
        m = A.recall & B.recall
    elif mode == "topk":
        m = (A.rank < k) & (B.rank < k)
    elif mode == "refmix":  # A is the reference: exact recall; B (small) top-k rank
        m = A.recall & (B.rank < k)
    else:
        raise ValueError(mode)
    return [int(i) for i in np.nonzero(m)[0]]


def identity_check(info, n=300, layer_idx=None):
    """Patch the model's OWN key (same fact) back in; greedy output must be unchanged. Returns fraction unchanged."""
    lm = info.lm
    ids = sorted(info.items)[:: max(1, len(info.items) // n)][:n]
    its = [info.items[i] for i in ids]
    base, _, _ = lm.generate(its, max_new=8, bs=64)
    res = {}
    for j in sorted({0, len(info.layers) // 2, len(info.layers) - 1}):
        t2, _, _ = lm.generate(its, patch_layer=info.layers[j], patch_vecs=info.keys[ids, j], max_new=8, bs=64)
        res[str(info.layers[j])] = float(np.mean([a == b for a, b in zip(base, t2)]))
    return res


def boot(x, cl, n=500, seed=0):
    """Cluster bootstrap of the mean: resample clusters (= target FACTS), not pairs. -> {mean, lo, hi (95%), n_*}."""
    x = np.asarray(x, float)
    u, inv = np.unique(np.asarray(cl), return_inverse=True)
    S, C = np.bincount(inv, x), np.bincount(inv).astype(float)
    idx = np.random.RandomState(seed).randint(0, len(u), (n, len(u)))
    m = S[idx].sum(1) / C[idx].sum(1)
    return {"mean": float(S.sum() / C.sum()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
            "n_pairs": int(len(x)), "n_facts": int(len(u))}


def swap_stats(r, ctrl, clusters, seed=0):
    """r, ctrl: Swapper.run outputs on the SAME pairs (ctrl = mean-key control). Returns success / lp_gain with
    fact-cluster bootstrap CIs, for the swap, the control, and the paired difference (`*_minus_meankey`)."""
    s, c = r["_succ"].astype(float), ctrl["_succ"].astype(float)
    g, cg = r["_gain"].astype(float), ctrl["_gain"].astype(float)
    return {"success": boot(s, clusters, seed=seed), "lp_gain": boot(g, clusters, seed=seed),
            "meankey_success": boot(c, clusters, seed=seed), "meankey_lp_gain": boot(cg, clusters, seed=seed),
            "success_minus_meankey": boot(s - c, clusters, seed=seed),
            "lp_gain_minus_meankey": boot(g - cg, clusters, seed=seed)}


def _clean(d):
    return {a: b for a, b in d.items() if not a.startswith("_")}


def _cleaned_runs(out):
    for k in ("transfer", "self_swap", "control_random_R", "control_shuffled", "control_meankey"):
        if k in out:
            out[k] = _clean(out[k])


def _midband(layers, L, lo=0.2, hi=0.4):
    mid = [j for j, l in enumerate(layers) if lo <= (l + 1) / L <= hi]
    return mid or [int(np.argmin([abs((l + 1) / L - 0.3) for l in layers]))]


def compare(A, B, facts, ids, seed=0, ppf_target=400, max_sweep_pairs=400, min_split=(30, 10, 10), dev="cuda",
            legacy=False):
    """Donor A -> recipient B (B.lm loaded). ids = eligible fact ids (known to both; PRIMARY set = both recall exactly).
    Fit R on train; choose (lA,lB) on VAL (v2: top-1 swap success minus mean-key control, tie-break lp_gain; legacy:
    top-1); report TEST at the unrestricted best and at the best with recipient depth in [0.2,0.4]. Grid = embedding
    output (-1) + every block (v2). Test = exact swap success (8-token greedy), lp_gain, with controls: random R,
    shuffled pairing, and the recipient's mean key at that layer; `stats` holds *_minus_meankey with fact-bootstrap CIs."""
    t0 = time.time()
    res = {"n_shared": len(ids), "L_A": A.L, "L_B": B.L, "legacy": legacy}
    sub = [facts[i] for i in ids]
    tr, va, te = split_by_subject(sub, seed=seed) if sub else ([], [], [])
    res["n_split"] = {"train": len(tr), "val": len(va), "test": len(te)}
    if len(tr) < min_split[0] or len(va) < min_split[1] or len(te) < min_split[2]:
        res["skipped"] = "too few shared facts"
        return res
    rng = random.Random(seed)
    ppf = lambda n: max(1, min(8, math.ceil(ppf_target / max(n, 1))))
    vpairs = make_pairs(facts, va, ppf(len(va)), seed + 1)
    tpairs = make_pairs(facts, te, ppf(len(te)), seed + 2)
    if len(vpairs) > max_sweep_pairs:
        vpairs = rng.sample(vpairs, max_sweep_pairs)
    if len(vpairs) < 5 or len(tpairs) < 5:
        res["skipped"] = "too few pairs"
        return res
    res["n_pairs"] = {"val_sweep": len(vpairs), "test": len(tpairs)}
    gA = A.layers if legacy else [-1] + A.layers
    gB = B.layers if legacy else [-1] + B.layers
    res["grid"] = {"A": gA, "B": gB}

    def raw(X, ids_, l):  # l == -1: embedding output (input of block 0)
        return X.embed[ids_] if l == -1 else X.keys[ids_, X.layers.index(l)]
    K = lambda X, ids_, l: torch.as_tensor(raw(X, ids_, l), dtype=torch.float64, device=dev)

    mk_ids = ids if len(ids) <= 1500 else rng.sample(ids, 1500)
    mk = np.zeros((len(gA), len(gB)))
    XB = {lb: K(B, mk_ids, lb).float() for lb in gB}
    for a, la in enumerate(gA):
        XA = K(A, mk_ids, la).float()
        for b, lb in enumerate(gB):
            mk[a, b] = mknn(XA, XB[lb])
    del XB
    res["mknn_best"] = {"la": gA[int(np.unravel_index(mk.argmax(), mk.shape)[0])],
                        "lb": gB[int(np.unravel_index(mk.argmax(), mk.shape)[1])], "val": float(mk.max())}
    res["mknn_grid"] = mk.tolist()

    sw = Swapper(B.lm, facts, None, None)
    sw.items = B.items
    for i in set(x for p in vpairs + tpairs for x in p):
        sw.aft[i] = B.lm.answer_first_tok(facts[i])
    ZtA = {la: K(A, tr, la) for la in set(gA) | {-1}}
    ZtB = {lb: K(B, tr, lb) for lb in set(gB) | {-1}}
    meanB = {lb: ZtB[lb].mean(0).float().cpu().numpy() for lb in ZtB}  # recipient mean key (train facts) per layer
    vsrc = [s for s, _ in vpairs]
    heat = {m: np.zeros((len(gA), len(gB))) for m in ("top1", "lp_gain")}
    ctrl_v = {}
    for b, lb in enumerate(gB):  # mean-key control on VAL (independent of lA)
        ctrl_v[lb] = sw.run(vpairs, np.tile(meanB[lb], (len(vpairs), 1)), lb, max_new=1, bs=SWEEP_BS)
    for a, la in enumerate(gA):
        ZvA = K(A, vsrc, la)
        for b, lb in enumerate(gB):
            muA, muB, R, s = fit_map(ZtA[la], ZtB[lb])
            r = sw.run(vpairs, apply_map(ZvA, muA, muB, R, s).float().cpu().numpy(), lb, max_new=1, bs=SWEEP_BS)
            heat["top1"][a, b], heat["lp_gain"][a, b] = r["top1"], r["lp_gain"]
    res["val_heat"] = {m: h.tolist() for m, h in heat.items()}
    c1 = np.array([ctrl_v[lb]["top1"] for lb in gB])[None, :]
    cg = np.array([ctrl_v[lb]["lp_gain"] for lb in gB])[None, :]
    sel = heat["top1"] + 1e-4 * heat["lp_gain"] if legacy else (heat["top1"] - c1) + 1e-3 * (heat["lp_gain"] - cg)
    res["selection_rule"] = "val top1" if legacy else "val (top1 - meankey top1) + 1e-3*(lp_gain - meankey lp_gain)"

    curves = []
    for b, lb in enumerate(gB):
        own = raw(B, vsrc, lb)
        ss = sw.run(vpairs, own, lb, max_new=1, bs=SWEEP_BS)
        ab = int(np.argmax(sel[:, b]))
        curves.append({"lb": lb, "frac_depth_B": (lb + 1) / B.L, "best_la": gA[ab],
                       "transfer_top1": float(heat["top1"][ab, b]), "transfer_lp_gain": float(heat["lp_gain"][ab, b]),
                       "self_top1": ss["top1"], "self_lp_gain": ss["lp_gain"],
                       "meankey_top1": ctrl_v[lb]["top1"], "meankey_lp_gain": ctrl_v[lb]["lp_gain"],
                       "mknn_best_over_la": float(mk[:, b].max())})
    res["layer_curves_val"] = curves

    def test_at(la, lb):
        tsrc = [s for s, _ in tpairs]
        cl = [t for _, t in tpairs]
        ZeA, ZeB = ZtA[la], ZtB[lb]
        ZsA = K(A, tsrc, la)
        muA, muB, R, s = fit_map(ZeA, ZeB)
        out = {"la": la, "lb": lb, "frac_depth_A": (la + 1) / A.L, "frac_depth_B": (lb + 1) / B.L}
        mapped = apply_map(ZsA, muA, muB, R, s)
        out["transfer"] = sw.run(tpairs, mapped.float().cpu().numpy(), lb, bs=TEST_BS)
        own = raw(B, tsrc, lb)
        out["self_swap"] = sw.run(tpairs, own, lb, bs=TEST_BS)
        out["control_meankey"] = sw.run(tpairs, np.tile(meanB[lb], (len(tpairs), 1)), lb, bs=TEST_BS)
        Rr = random_R(R.shape[0], R.shape[1], seed + 7, dev)
        out["control_random_R"] = sw.run(tpairs, apply_map(ZsA, muA, muB, Rr, s).float().cpu().numpy(), lb, bs=TEST_BS)
        _, _, Rs, ss = fit_map(ZeA, ZeB, shuffle_seed=seed + 11)
        out["control_shuffled"] = sw.run(tpairs, apply_map(ZsA, muA, muB, Rs, ss).float().cpu().numpy(), lb, bs=TEST_BS)
        out["breakdown"] = breakdown(out, tpairs, facts, ids)
        out["stats"] = {"transfer": swap_stats(out["transfer"], out["control_meankey"], cl, seed),
                        "self_swap": swap_stats(out["self_swap"], out["control_meankey"], cl, seed),
                        "control_random_R": swap_stats(out["control_random_R"], out["control_meankey"], cl, seed),
                        "control_shuffled": swap_stats(out["control_shuffled"], out["control_meankey"], cl, seed)}
        _cleaned_runs(out)
        e, s_ = out["transfer"]["exact"], out["self_swap"]["exact"]
        out["ratio_transfer_over_self_exact"] = e / s_ if s_ > 0 else None
        t1, s1 = out["transfer"]["top1"], out["self_swap"]["top1"]
        out["ratio_transfer_over_self_top1"] = t1 / s1 if s1 > 0 else None
        out["mknn_here"] = float(mk[gA.index(la), gB.index(lb)]) if la in gA and lb in gB else None
        out["norms"] = {"mapped": float(mapped.norm(dim=1).mean()), "recipient": float(torch.as_tensor(own).norm(dim=1).mean())}
        return out

    res["embed_floor"] = test_at(-1, -1)  # swap at the embedding output: raw subject-token identity
    a, b = np.unravel_index(sel.argmax(), sel.shape)
    res["best_unrestricted"] = test_at(gA[a], gB[b])
    mid = _midband(gB, B.L)
    a2, b2 = np.unravel_index(sel[:, mid].argmax(), sel[:, mid].shape)
    res["midband_layers_B"] = [gB[j] for j in mid]
    res["best_midband"] = res["best_unrestricted"] if (gA[a2], gB[mid[b2]]) == (gA[a], gB[b]) else test_at(gA[a2], gB[mid[b2]])
    res["secs"] = time.time() - t0
    return res


def self_swap_curve(B, facts, ids, seed=0, max_pairs=600, dev="cuda"):
    """Does a key exist? Own-key swap (B's key for a source fact into a same-relation target prompt) at every layer
    (embedding output -1 .. last block), against the mean-key control at the same layer. ids should be facts B
    recalls EXACTLY. Facts are split by subject into VAL/TEST halves; the layer is chosen on VAL (unrestricted and
    mid-band 0.2-0.4 depth) and TEST is reported (with fact-cluster bootstrap CIs). Per-layer TEST curves included."""
    if len(ids) < 40:
        return {"n_facts": len(ids), "skipped": "too few facts"}
    sub = [facts[i] for i in ids]
    _, va, te = split_by_subject(sub, fracs=(0.0, 0.5, 0.5), seed=seed)
    ppf = lambda n: max(1, min(8, math.ceil(max_pairs / max(n, 1))))
    vp, tp = make_pairs(facts, va, ppf(len(va)), seed + 1), make_pairs(facts, te, ppf(len(te)), seed + 2)
    rng = random.Random(seed)
    vp = rng.sample(vp, max_pairs) if len(vp) > max_pairs else vp
    tp = rng.sample(tp, max_pairs) if len(tp) > max_pairs else tp
    if len(vp) < 10 or len(tp) < 10:
        return {"n_facts": len(ids), "skipped": "too few pairs"}
    sw = Swapper(B.lm, facts, None, None)
    sw.items = B.items
    for i in set(x for p in vp + tp for x in p):
        sw.aft[i] = B.lm.answer_first_tok(facts[i])
    out = {"n_facts": len(ids), "n_pairs": {"val": len(vp), "test": len(tp)}, "layers": []}
    layers = [-1] + B.layers
    for lb in layers:
        X = B.embed if lb == -1 else B.keys[:, B.layers.index(lb)]
        mean = X[ids].mean(0)
        row = {"layer": lb, "frac_depth": (lb + 1) / B.L}
        for name, pairs in (("val", vp), ("test", tp)):
            r = sw.run(pairs, X[[s for s, _ in pairs]], lb, max_new=6)
            c = sw.run(pairs, np.tile(mean, (len(pairs), 1)), lb, max_new=6)
            row[name] = swap_stats(r, c, [t for _, t in pairs], seed)
        out["layers"].append(row)
    key = lambda row: row["val"]["success_minus_meankey"]["mean"] + 1e-3 * row["val"]["lp_gain_minus_meankey"]["mean"]
    bu = max(out["layers"], key=key)
    mid = [out["layers"][j] for j in _midband(layers, B.L)]
    bm = max(mid, key=key)
    out["best_unrestricted"] = {"layer": bu["layer"], "frac_depth": bu["frac_depth"], "test": bu["test"], "val": bu["val"]}
    out["best_midband"] = {"layer": bm["layer"], "frac_depth": bm["frac_depth"], "test": bm["test"], "val": bm["val"]}
    out["embed_floor"] = out["layers"][0]
    return out
