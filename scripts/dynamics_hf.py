"""Training dynamics of REAL LLMs (HF repo + revisions, e.g. Pythia) on REAL facts (LRE), tidy CSV (columns: dynamics.COLS).
  python scripts/dynamics_hf.py --hf EleutherAI/pythia-160m --revisions step0,step64,... [--refs smol,qwen,llama|none]
         [--partners REPO[,REPO]] [--name NAME] [--out-root $PLATO_ROOT/runs/dynamics_pythia]
Resumable per revision (parts in <out>/<name>_parts/). Facts = LRE factual relations; PRIMARY = relations with >=10
distinct answers (set P), SECONDARY = all relations (set A) and the rank set R (ref recalls exactly AND checkpoint has the
donor answer's first token in its top-10; relations as P). Layers: embedding output (-1) + every block (transfer grids use
stride 2 when L>12 and for refs). See README "Training dynamics" for metric names. Metric name prefixes:
  selfswap_{P,A}_*            own-key swap on exactly-recalled facts (set P or A), TEST half, minus-mean-key variants
  plato_<ref>_<t_to_ref|ref_to_t>_<P|A|R>_<unr|mid|embed>_*   rotation transfer at the VAL-chosen layer pair (unr), mid-band
                              (recipient depth .2-.4) or embedding floor; layer = RECIPIENT layer; *_la = donor layer
  plato_<ref>_..._curve_*     per recipient layer: best transfer over donor layer (val) vs self-swap vs mean-key (val, top-1/lp_gain)
  plato_<ref>_..._n_shared    facts known to both (mask cells with n < 100)
  xm_<partner>_*              same-revision comparison with a partner model (cross-seed / cross-size)"""
import argparse, copy, csv, glob, json, math, os, re, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import dynamics as D
from plato import ROOT
from plato.backends import open_lm
from plato.facts import load_facts
from plato.probe import Info, boot, compare, grid_for, identity_check, select, self_swap_curve

DEV = "cuda"
COLS = D.COLS
REFS = {"smol": "HuggingFaceTB/SmolLM2-360M", "qwen": "Qwen/Qwen3.5-0.8B-Base", "llama": "meta-llama/Llama-3.2-1B-Instruct"}
TOK_PER_STEP = 2097152  # pythia: 1024 x 2048
OLM = {"olmicro-275m": dict(sps=2621440, s1=161186, total=623e9), "olmicro-450m": dict(sps=4194304, s1=179814, total=954e9)}  # model cards


def rev_info(repo, rev):
    """-> (step, tokens). pythia: stepN. olmicro: stage1-stepN (tokens = N*sps); stage2-stepN (cumulative: stage1 + N*100B/38147);
    main = after stage 3 (step = s1+38147+1, tokens = card total)."""
    for k, c in OLM.items():
        if k in repo:
            m = re.match(r"stage(\d)-step(\d+)", rev)
            if rev == "main": return c["s1"] + 38147 + 1, c["total"]
            st, n = int(m.group(1)), int(m.group(2))
            if st == 1: return n, n * c["sps"]
            return c["s1"] + n, c["s1"] * c["sps"] + n * (100e9 / 38147)
    m = re.search(r"step(\d+)", rev)
    return (int(m.group(1)) if m else 143000), (int(m.group(1)) if m else 143000) * TOK_PER_STEP


def nearest_rev(rev, partner_revs, repo, prepo):
    """partner revision matching `rev` (same stage; exact step if present, else nearest step). main -> main."""
    if rev in partner_revs: return rev
    if rev == "main" or "olmicro" not in repo: return None
    st = rev.split("-")[0]
    cand = [r for r in partner_revs if r.startswith(st)]
    if not cand: return None
    n = int(rev.split("step")[1])
    return min(cand, key=lambda r: abs(int(r.split("step")[1]) - n))


def view(info, layers):
    v = copy.copy(info)
    idx = [info.layers.index(l) for l in layers]
    v.keys, v.layers = info.keys[:, idx], list(layers)
    return v


def info_cached(lm, facts, layers, path):
    """Info with arrays cached on disk (refs are constant across checkpoints)."""
    if os.path.exists(path):
        z = np.load(path)
        o = Info.__new__(Info)
        o.lm, o.facts, o.layers, o.L, o.d = lm, facts, list(layers), lm.L, lm.d
        o.items = {i: it for i, it in enumerate(lm.prep(facts)) if it[1] is not None}
        o.keys, o.embed, o.recall, o.rank, o.lp = z["keys"], z["embed"], z["recall"], z["rank"], z["lp"]
        return o
    o = Info(lm, facts, layers)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, keys=o.keys, embed=o.embed, recall=o.recall, rank=o.rank, lp=o.lp)
    return o


def flatten(emit, prefix, R, Lrecip, nn_note=True):
    """compare() result -> tidy rows. layer = recipient layer."""
    emit(prefix + "_n_shared", None, float(R["n_shared"]))
    if "skipped" in R:
        return
    emit(prefix + "_n_test_pairs", None, float(R["n_pairs"]["test"]))
    for sel, key in (("unr", "best_unrestricted"), ("mid", "best_midband"), ("embed", "embed_floor")):
        E = R[key]; lb = E["lb"]; st = E["stats"]
        emit(f"{prefix}_{sel}_la", lb, float(E["la"]))
        for who, nm in (("transfer", "transfer"), ("self_swap", "self")):
            for m in ("success_minus_meankey", "lp_gain_minus_meankey", "success", "lp_gain", "meankey_success"):
                v = st[who][m]
                emit(f"{prefix}_{sel}_{nm}_{m}", lb, v["mean"], v["lo"], v["hi"], v["n_facts"])
        emit(f"{prefix}_{sel}_ratio_exact", lb, E["ratio_transfer_over_self_exact"] if E["ratio_transfer_over_self_exact"] is not None else float("nan"))
        ts, ss = st["transfer"]["success_minus_meankey"]["mean"], st["self_swap"]["success_minus_meankey"]["mean"]
        emit(f"{prefix}_{sel}_ratio_minus_meankey", lb, ts / ss if ss > 0.005 else float("nan"))
        for k in ("control_random_R", "control_shuffled"):
            v = st[k]["success"]; emit(f"{prefix}_{sel}_{k}_success", lb, v["mean"], v["lo"], v["hi"], v["n_facts"])
    for c in R["layer_curves_val"]:
        lb = c["lb"]
        emit(prefix + "_curve_transfer_top1_minus_meankey", lb, c["transfer_top1"] - c["meankey_top1"], nn=R["n_pairs"]["val_sweep"])
        emit(prefix + "_curve_self_top1_minus_meankey", lb, c["self_top1"] - c["meankey_top1"], nn=R["n_pairs"]["val_sweep"])
        emit(prefix + "_curve_transfer_lp_gain_minus_meankey", lb, c["transfer_lp_gain"] - c["meankey_lp_gain"], nn=R["n_pairs"]["val_sweep"])
        emit(prefix + "_curve_self_lp_gain_minus_meankey", lb, c["self_lp_gain"] - c["meankey_lp_gain"], nn=R["n_pairs"]["val_sweep"])
        emit(prefix + "_curve_best_la", lb, float(c["best_la"]))


def robust(X, k=3):
    """outlier-robust key matrix: centre, drop the k highest-variance dims (massive activations), z-score each remaining dim."""
    X = np.asarray(X, dtype=np.float64); X = X - X.mean(0); v = (X ** 2).sum(0)
    X = X[:, np.argsort(-v)[k:]]
    return X / (X.std(0) + 1e-8)


REF_KEYLAYER = {"smol": 9, "llama": 9, "qwen": 7}   # SmolLM2 L9; Llama/Qwen = Phase-0 val-chosen layers (Llama donor 9, Qwen recipient 7); all on the stride-2 grids
REF_GRID = {"smol": [-1] + list(range(1, 32, 2)), "qwen": [-1] + list(range(1, 24, 2)), "llama": [-1] + list(range(1, 16, 2))}


def mknn_t(XA, XB, k=10):
    def nb(X):
        X = torch.nn.functional.normalize(X, dim=1); S_ = X @ X.T; S_.fill_diagonal_(-1e9); return S_.topk(k, dim=1).indices
    na, nb_ = nb(XA), nb(XB); n = XA.shape[0]
    ma = torch.zeros(n, n, dtype=torch.bool, device=XA.device); mb = torch.zeros_like(ma)
    ma.scatter_(1, na, True); mb.scatter_(1, nb_, True)
    return (ma & mb).sum(1).float().mean().item() / k


def cka_refs_main(a, name, revs, parts):
    """CKA (debiased linear) and mutual-kNN (k=10, PRH) between each checkpoint's last-subject-token keys (per layer, -1=embedding)
    and the cached reference keys, SAME facts in the same order (the fixed ~3000-fact CKA sample S, minus facts a ref cannot tokenise)."""
    todo = [r for r in revs if (a.only is None or r in a.only.split(",")) and not os.path.exists(os.path.join(parts, r + ".csv"))]
    todo = sorted(todo, key=lambda r: -rev_info(a.hf, r)[0])
    print(f"[{name}] cka-refs-only: {len(revs)} revisions, {len(todo)} to do", flush=True)
    if not todo: concat(a.out_root, name); return
    facts = load_facts()
    flm = open_lm(f"hf:{a.hf}@{revs[-1]}"); items_f = flm.prep(facts); L = flm.L
    valid = [i for i in range(len(facts)) if items_f[i][1] is not None]
    S = sorted(np.random.RandomState(0).choice(valid, min(a.sample, len(valid)), replace=False).tolist())
    del flm.model; torch.cuda.empty_cache()
    refs = {}
    for k in a.refs.split(","):
        z = np.load(f"{ROOT}/cache/refinfo/{k}.npz")
        ok = z["keys"].reshape(len(facts), -1).any(1)
        refs[k] = (np.concatenate([z["embed"][:, None], z["keys"]], 1), ok)
    S = [i for i in S if all(refs[k][1][i] for k in refs)]
    print(f"[cka-refs] {len(S)} facts shared by checkpoint tokenizer and all refs", flush=True)
    RG = {k: [D.gram(refs[k][0][S][:, j]) for j in range(refs[k][0].shape[1])] for k in refs}
    RX = {k: torch.as_tensor(refs[k][0][S], dtype=torch.float32, device=DEV) for k in refs}
    RZ = {k: [robust(refs[k][0][S][:, j]) for j in range(refs[k][0].shape[1])] for k in refs}
    RGz = {k: [D.gram(x) for x in RZ[k]] for k in refs}
    RXz = {k: [torch.as_tensor(x, dtype=torch.float32, device=DEV) for x in RZ[k]] for k in refs}
    layers_all = [-1] + list(range(L))
    for rev in todo:
        t0 = time.time(); step, tokens = rev_info(a.hf, rev); rows = []
        def emit(metric, layer, mean, nn_=float("nan")):
            rows.append([name, L, step, tokens, "" if layer == "" else layer, "" if layer == "" else (layer + 1) / L, metric, mean, float("nan"), float("nan"), nn_])
        lm = open_lm(f"hf:{a.hf}@{rev}"); items = lm.prep(facts)
        kk = lm.capture([items[i] for i in S], layers_all, bs=64); del lm.model; torch.cuda.empty_cache()
        for j, l in enumerate(layers_all):
            G = D.gram(kk[:, j]); X = torch.as_tensor(kk[:, j], dtype=torch.float32, device=DEV)
            Zr = robust(kk[:, j]); Gz = D.gram(Zr); Xz = torch.as_tensor(Zr, dtype=torch.float32, device=DEV)
            for k in refs:
                grid = REF_GRID[k]; kl = REF_KEYLAYER[k]
                c = [D.cka_u(G, RG[k][q]) for q in range(len(grid))]
                m = [mknn_t(X, RX[k][:, q]) for q in range(len(grid))]
                b = int(np.nanargmax(c)); bm = int(np.nanargmax(m)); qk = grid.index(kl)
                emit(f"cka_ref_{k}_best", l, c[b], len(S)); emit(f"cka_ref_{k}_best_la", l, float(grid[b]))
                emit(f"cka_ref_{k}_keylayer", l, c[qk], len(S))
                emit(f"mknn_ref_{k}_best", l, m[bm], len(S)); emit(f"mknn_ref_{k}_best_la", l, float(grid[bm]))
                emit(f"mknn_ref_{k}_keylayer", l, m[qk], len(S))
                cz = [D.cka_u(Gz, RGz[k][q]) for q in range(len(grid))]; mz = [mknn_t(Xz, RXz[k][q]) for q in range(len(grid))]
                bz = int(np.nanargmax(cz)); bmz = int(np.nanargmax(mz))
                emit(f"cka_ref_{k}_z_best", l, cz[bz], len(S)); emit(f"cka_ref_{k}_z_best_la", l, float(grid[bz])); emit(f"cka_ref_{k}_z_keylayer", l, cz[qk], len(S))
                emit(f"mknn_ref_{k}_z_best", l, mz[bmz], len(S)); emit(f"mknn_ref_{k}_z_keylayer", l, mz[qk], len(S))
        emit("wallclock_s", "", time.time() - t0)
        with open(os.path.join(parts, rev + ".csv.tmp"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
        os.replace(os.path.join(parts, rev + ".csv.tmp"), os.path.join(parts, rev + ".csv"))
        print(f"[{name}] {rev} cka-refs rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
    concat(a.out_root, name)


def func_subspace(K, ids, facts, probe_rels, k, lam_rel=0.1):
    """top-k left singular directions of the stacked ridge-probe weights (answer class one-hot from the key), over relations. K[ids] -> [d,k] or None"""
    Ws = []
    for r in probe_rels:
        rid = [i for i in ids if facts[i].relation == r]
        if len(rid) < 30: continue
        cnt = {}
        for i in rid: cnt[facts[i].answer] = cnt.get(facts[i].answer, 0) + 1
        cl = {a: j for j, a in enumerate(sorted(a_ for a_, c in cnt.items() if c >= 3))}
        rid = [i for i in rid if facts[i].answer in cl]
        if len(rid) < 30 or len(cl) < 2: continue
        X = torch.as_tensor(K[rid], dtype=torch.float64, device=DEV); X = X - X.mean(0)
        Y = torch.zeros(len(rid), len(cl), dtype=torch.float64, device=DEV)
        for q, i in enumerate(rid): Y[q, cl[facts[i].answer]] = 1.0
        Y = Y - Y.mean(0)
        G = X.T @ X; lam = lam_rel * G.diagonal().mean()
        Ws.append(torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype, device=DEV), X.T @ Y))
    if not Ws: return None
    U, _, _ = torch.linalg.svd(torch.cat(Ws, 1), full_matrices=False)
    return U[:, :k]


def self_rotation_main(a, name, revs, parts):
    todo = [r for r in revs if (a.only is None or r in a.only.split(",")) and not os.path.exists(os.path.join(parts, r + ".csv"))]
    asc = sorted(revs, key=lambda r: rev_info(a.hf, r)[0]); final = asc[-1]
    todo = [r for r in asc if r in todo]
    print(f"[{name}] self-rotation: {len(revs)} revisions, {len(todo)} to do; final={final}", flush=True)
    if not todo: concat(a.out_root, name); return
    facts = load_facts()
    nd = {}
    for f in facts: nd.setdefault(f.relation, set()).add(f.answer.lower())
    probe_rels = sorted(r for r, s_ in nd.items() if 10 <= len(s_) <= 200 and sum(f.relation == r for f in facts) >= 200)
    spec = lambda rev: f"hf:{a.hf}@{rev}"
    flm = open_lm(spec(final)); items_f = flm.prep(facts); L = flm.L
    valid = [i for i in range(len(facts)) if items_f[i][1] is not None]
    S = sorted(np.random.RandomState(0).choice(valid, min(a.sample, len(valid)), replace=False).tolist())
    subs = [np.sort(np.random.RandomState(k).choice(len(S), int(0.8 * len(S)), replace=False)) for k in range(a.n_sub)]
    layers_all = [-1] + list(range(L))
    mk = lambda lm_: Info(lm_, facts, grid_for(L, stride=1))
    F = mk(flm); Kf = D.full_keys(F)
    print(f"[final {final}] recall {F.recall.mean():.3f}", flush=True)
    train = [i for i in D.split_by_subject(facts, seed=0)[0] if i in F.items]
    def pick(ls, kk):
        if len(ls) <= kk: return list(ls)
        idx = sorted({int(round(i * (len(ls) - 1) / (kk - 1))) for i in range(kk)}); return [ls[i] for i in idx]
    tg = lambda info, kk=7: view(info, pick(list(info.layers), kk))
    Uf = [func_subspace(Kf[:, j], train, facts, probe_rels, a.func_k) for j in range(len(layers_all))]
    Gf = [D.gram(Kf[S][:, j] @ Uf[j].cpu().numpy().astype(np.float32)) if Uf[j] is not None else None for j in range(len(layers_all))]
    Gfz = [D.gram(robust(Kf[S][:, j] @ Uf[j].cpu().numpy().astype(np.float32), k=0)) if Uf[j] is not None else None for j in range(len(layers_all))]
    Gfull_z = [D.gram(robust(Kf[S][:, j])) for j in range(len(layers_all))]
    prev = None   # (rev, Info) of the preceding checkpoint in step order
    for rev in asc:
        if rev not in todo:
            prev = None; continue
        t0 = time.time(); step, tokens = rev_info(a.hf, rev); rows = []
        def emit(metric, layer, mean, lo=float("nan"), hi=float("nan"), nn=float("nan")):
            rows.append([name, L, step, tokens, "" if layer is None else layer, "" if layer is None else (layer + 1) / L, metric, mean, lo, hi, nn])
        idx = asc.index(rev)
        if prev is None and idx > 0:   # resumed: reload the predecessor (keys only needed as donor)
            P0 = mk(open_lm(spec(asc[idx - 1]))); P0.free(); prev = (asc[idx - 1], P0)
        T = F if rev == final else mk(open_lm(spec(rev)))
        print(f"   [t] loaded {rev} {time.time()-t0:.0f}s", flush=True)
        emit("recall_em", None, float(T.recall.mean()), nn=len(facts))
        def diag(prefix, A_, B_, ids):
            if len(ids) < a.partner_min: emit(prefix + "_n_shared", None, float(len(ids))); return
            emit(prefix + "_n_shared", None, float(len(ids)))
            for l, (tr_, sf_) in D.diag_transfer(A_, B_, facts, ids).items():
                for m in ("success_minus_meankey", "lp_gain_minus_meankey", "success"):
                    emit(prefix + "_diag_transfer_" + m, l, tr_[m]["mean"], tr_[m]["lo"], tr_[m]["hi"], tr_[m]["n_facts"])
                    emit(prefix + "_diag_self_" + m, l, sf_[m]["mean"], sf_[m]["lo"], sf_[m]["hi"], sf_[m]["n_facts"])
        if rev != final:   # (1) t -> final
            for tag, m in (("F", F.recall), ("FR", F.recall & (T.rank < 10))):
                ids = [int(i) for i in np.nonzero(m)[0]]
                key = f"self_t2final_{tag}"
                if len(ids) >= a.partner_min:
                    res = compare(tg(T), tg(F), facts, ids, ppf_target=300, max_sweep_pairs=256)
                    flatten(emit, key, res, F.L)
                diag(key, T, F, ids)
            print(f"   [t] t2final {time.time()-t0:.0f}s", flush=True)
        if prev is not None:   # (2) previous checkpoint -> this one, same layer
            P_ = prev[1]; emit("self_t2next_donor_step", None, float(rev_info(a.hf, prev[0])[0]))
            for tag, m in (("N", T.recall), ("NR", T.recall & (P_.rank < 10))):
                diag(f"self_t2next_{tag}", P_, T, [int(i) for i in np.nonzero(m)[0]])
            print(f"   [t] t2next {time.time()-t0:.0f}s", flush=True)
        # (3) functional-subspace CKA vs final (per layer), and full CKA for the same facts
        Kt_ = D.full_keys(T)
        for j, l in enumerate(layers_all):
            Gt = D.gram(Kt_[S][:, j]); v, lo, hi = D.cka_band(Gt, D.gram(Kf[S][:, j]), subs); emit("cka_full_same_facts_to_final", l, v, lo, hi, len(S))
            v, lo, hi = D.cka_band(D.gram(robust(Kt_[S][:, j])), Gfull_z[j], subs); emit("cka_z_full_same_facts_to_final", l, v, lo, hi, len(S))
            U = func_subspace(Kt_[:, j], train, facts, probe_rels, a.func_k)
            if U is None or Gf[j] is None: continue
            Z = Kt_[S][:, j] @ U.cpu().numpy().astype(np.float32)
            v, lo, hi = D.cka_band(D.gram(Z), Gf[j], subs); emit("cka_func_to_final", l, v, lo, hi, len(S))
            v, lo, hi = D.cka_band(D.gram(robust(Z, k=0)), Gfz[j], subs); emit("cka_func_z_to_final", l, v, lo, hi, len(S))
        emit("wallclock_s", None, time.time() - t0)
        with open(os.path.join(parts, rev + ".csv.tmp"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
        os.replace(os.path.join(parts, rev + ".csv.tmp"), os.path.join(parts, rev + ".csv"))
        print(f"[{name}] {rev} self-rotation rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
        if T is not F: T.free()   # keys stay (donor for the next checkpoint); model freed
        prev = (rev, T)
    concat(a.out_root, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True); ap.add_argument("--revisions", required=True)
    ap.add_argument("--name", default=None); ap.add_argument("--refs", default="smol,qwen,llama")
    ap.add_argument("--partners", default=""); ap.add_argument("--out-root", default=f"{ROOT}/runs/dynamics_pythia")
    ap.add_argument("--sample", type=int, default=3000); ap.add_argument("--n-sub", type=int, default=10)
    ap.add_argument("--min-shared", type=int, default=400, help="skip a transfer comparison with fewer shared facts (test split ~20%%; mask n_test<100 downstream)")
    ap.add_argument("--a-min-step", type=int, default=16000, help="all-relations (A) transfer sets only from this step on")
    ap.add_argument("--partner-revs", default=None, help="file with the partner repo's revisions (nearest-step matching, olmicro)")
    ap.add_argument("--redo-partners", action="store_true", help="for finished revisions: keep all sections, drop xm_* rows and recompute only the partner section")
    ap.add_argument("--partner-min", type=int, default=250, help="skip a partner comparison with fewer shared facts (n_shared is always recorded)")
    ap.add_argument("--cka-refs-only", action="store_true", help="only compute CKA / mutual-kNN of each checkpoint's keys vs the cached ref keys (no recall/swap); output <name>_parts")
    ap.add_argument("--self-rotation-only", action="store_true", help="self-rotation analysis: Procrustes transfer checkpoint t -> final / t -> next within one model, and functional-subspace CKA; output <name>_parts")
    ap.add_argument("--func-k", type=int, default=32)
    ap.add_argument("--only", default=None, help="comma list of revisions to run (subset)")
    a = ap.parse_args()
    name = a.name or a.hf.split("/")[-1]
    revs = a.revisions.split(",")
    parts = os.path.join(a.out_root, name + "_parts"); os.makedirs(parts, exist_ok=True)
    if a.cka_refs_only:
        return cka_refs_main(a, name, revs, parts)
    if a.self_rotation_only:
        return self_rotation_main(a, name, revs, parts)
    if a.redo_partners:
        for r in revs:
            cp, pp = os.path.join(parts, r + ".csv"), os.path.join(parts, r + ".partial.json")
            if not os.path.exists(cp) or os.path.exists(cp + ".old"): continue
            rows = list(csv.reader(open(cp)))[1:]
            sec = {}
            for row in rows:
                m = row[6]; mm = re.match(r"(plato_.+?_(?:t_to_ref|ref_to_t)_(?:RA|[RPA]))_", m)
                if m.startswith("xm_") or m == "wallclock_s": continue
                if m == "layer_full_attention": k = "layer_types"
                elif m in ("recall_em", "recall_em_primary", "identity_check") or m.startswith("fact_answer_nll"): k = "basic"
                elif m.startswith("selfswap_"): k = "selfswap_" + m.split("_")[1]
                elif m in ("probe_acc", "probe_majority"): k = "probe"
                elif m.startswith("cka_to_"): k = "cka"
                elif mm: k = mm.group(1)
                else: raise SystemExit(f"unmapped metric {m}")
                sec.setdefault(k, []).append([row[0], int(float(row[1])), int(float(row[2])), float(row[3]), row[4] if row[4] == "" else int(row[4]),
                                              row[5] if row[5] == "" else float(row[5]), m] + [float(x) for x in row[7:11]])
            json.dump(sec, open(pp, "w")); os.rename(cp, cp + ".old")
            print(f"[redo-partners] {r}: kept {sum(map(len, sec.values()))} rows in {len(sec)} sections", flush=True)
    todo = [r for r in revs if (a.only is None or r in a.only.split(",")) and not os.path.exists(os.path.join(parts, r + ".csv"))]
    todo = sorted(todo, key=lambda r: -rev_info(a.hf, r)[0])  # latest first: exercises every code path immediately
    print(f"[{name}] {len(revs)} revisions, {len(todo)} to do (order: {todo[:3]}...)", flush=True)
    if not todo:
        concat(a.out_root, name); return
    facts = load_facts()
    nd = {}
    for f in facts: nd.setdefault(f.relation, set()).add(f.answer.lower())
    prim_rel = {r for r, s in nd.items() if len(s) >= 10}
    P_mask = np.array([f.relation in prim_rel for f in facts])
    probe_rels = sorted(r for r, s in nd.items() if 10 <= len(s) <= 200 and sum(f.relation == r for f in facts) >= 200)
    print(f"[facts] {len(facts)} total; primary relations {len(prim_rel)}; probe relations {probe_rels}", flush=True)
    spec = lambda repo, rev: f"hf:{repo}@{rev}"
    final = revs[-1]
    # ---- fixed sample for CKA / probe / NLL ----
    flm = open_lm(spec(a.hf, final))
    items_f = flm.prep(facts)
    valid = [i for i in range(len(facts)) if items_f[i][1] is not None]
    S = sorted(np.random.RandomState(0).choice(valid, min(a.sample, len(valid)), replace=False).tolist())
    subs = [np.sort(np.random.RandomState(k).choice(len(S), int(0.8 * len(S)), replace=False)) for k in range(a.n_sub)]
    layers_all = [-1] + list(range(flm.L))
    L = flm.L
    xl = lambda info: ([-1] + list(info.layers)) if info.L <= 12 else ([-1] + list(info.layers[1::2]))  # transfer grid (blocks)
    def pick(ls, k):  # k roughly evenly spaced layers (always incl. the last)
        if len(ls) <= k: return list(ls)
        idx = sorted({int(round(i * (len(ls) - 1) / (k - 1))) for i in range(k)})
        return [ls[i] for i in idx]

    def tgrid(info, k=7):
        return view(info, pick(list(info.layers), k))

    def full_keys_S(info):
        return D.full_keys(info)[S]

    Ffull = Info(flm, facts, grid_for(L, stride=1))
    G_final = [D.gram(full_keys_S(Ffull)[:, j]) for j in range(len(layers_all))]
    G_final_z = [D.gram(robust(full_keys_S(Ffull)[:, j])) for j in range(len(layers_all))]
    print(f"[final {final}] recall {Ffull.recall.mean():.3f}", flush=True)
    # ---- refs (cached arrays) ----
    refs = {}
    if a.refs != "none":
        for k in a.refs.split(","):
            try:
                rl = open_lm(REFS[k])
            except Exception as e:
                print(f"[ref {k}] cannot load under this env ({e!r:.120}); skipping", flush=True); continue
            info = info_cached(rl, facts, grid_for(rl.L, stride=2), f"{ROOT}/cache/refinfo/{k}.npz")
            refs[k] = info
            print(f"[ref {k}] {REFS[k]} L={rl.L} recall {int(info.recall.sum())}/{len(facts)}", flush=True)
    prev_keys = {}

    def keys_S(repo, rev):
        lm = open_lm(spec(repo, rev))
        items = lm.prep(facts)
        kk = lm.capture([items[i] for i in S], layers_all, bs=64)
        del lm.model; torch.cuda.empty_cache(); return kk

    import signal
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))  # sections are committed as they finish
    for rev in todo:
        if stop["flag"]:
            print("[sigterm] stopping before next revision", flush=True); sys.exit(143)
        t0 = time.time()
        step, tokens = rev_info(a.hf, rev)
        rows = []
        ppath = os.path.join(parts, rev + ".partial.json")
        done = json.load(open(ppath)) if os.path.exists(ppath) else {}   # section -> rows (SIGTERM/preemption-safe resume)
        marks = {}
        tl = [time.time()]

        def tp(label):
            print(f"   [t] {label} {time.time()-tl[0]:.0f}s (total {time.time()-t0:.0f}s)", flush=True); tl[0] = time.time()

        def todo_sec(key):
            if stop["flag"]:
                print(f"[sigterm] stopping inside {rev} before section {key}", flush=True); sys.exit(143)
            if key in done:
                rows.extend(done[key]); return False
            marks[key] = len(rows); return True

        def commit(key, label=None):
            done[key] = rows[marks[key]:]
            json.dump(done, open(ppath + ".tmp", "w")); os.replace(ppath + ".tmp", ppath)
            tp(label or key)

        def emit(metric, layer, mean, lo=float("nan"), hi=float("nan"), nn=float("nan"), Lx=None):
            Lx = Lx or L
            rows.append([name, L, step, tokens, "" if layer is None else layer, "" if layer is None else (layer + 1) / Lx, metric, mean, lo, hi, nn])

        T = Ffull if rev == final else Info(open_lm(spec(a.hf, rev)), facts, grid_for(L, stride=1))
        tp("load+Info")
        lt = getattr(getattr(T.lm.model, "config", None), "layer_types", None)
        if lt and todo_sec("layer_types"):
            for j, t_ in enumerate(lt): emit("layer_full_attention", j, float("full" in str(t_)))
            commit("layer_types")
        if todo_sec("basic"):
            emit("recall_em", None, float(T.recall.mean()), nn=len(facts))
            emit("recall_em_primary", None, float(T.recall[P_mask].mean()), nn=int(P_mask.sum()))
            idc = identity_check(T, n=200)
            emit("identity_check", None, float(np.mean(list(idc.values()))))
            keep, nll, ntok = D.answer_nll(T.lm, facts, {i: T.items[i] for i in S if i in T.items})
            b_ = boot(nll, np.arange(len(keep))); emit("fact_answer_nll", None, b_["mean"], b_["lo"], b_["hi"], len(keep))
            rel_of = np.array([facts[i].relation for i in keep])
            for r_ in sorted(set(rel_of)):
                m_ = rel_of == r_
                b_ = boot(nll[m_], np.arange(m_.sum())); emit(f"fact_answer_nll_{r_}", None, b_["mean"], b_["lo"], b_["hi"], int(m_.sum()))
            commit("basic", "basic+identity+nll")
        for tag, mask in (("P", P_mask), ("A", np.ones(len(facts), bool))):
            if not todo_sec(f"selfswap_{tag}"): continue
            ids = [int(i) for i in np.nonzero(T.recall & mask)[0]]
            ss = self_swap_curve(T, facts, ids)
            emit(f"selfswap_{tag}_n_recalled", None, float(len(ids)))
            if "layers" in ss:
                for r in ss["layers"]:
                    t = r["test"]
                    for m in ("success", "meankey_success", "success_minus_meankey", "lp_gain", "meankey_lp_gain", "lp_gain_minus_meankey"):
                        emit(f"selfswap_{tag}_{m}", r["layer"], t[m]["mean"], t[m]["lo"], t[m]["hi"], t[m]["n_facts"])
            commit(f"selfswap_{tag}")
        Kall = D.full_keys(T)
        if todo_sec("probe"):
            split = dict(zip(("train", "val", "test"), D.split_by_subject(facts, seed=0)))
            for j, l in enumerate(layers_all):
                pr = D.probe_layer(Kall[:, j], facts, split, probe_rels)
                if not pr: continue
                allc = np.concatenate([v[0] for v in pr.values()]); allm = np.concatenate([v[1] for v in pr.values()])
                subj = np.concatenate([v[2] for v in pr.values()])
                ba, bm = boot(allc, subj), boot(allm, subj)
                emit("probe_acc", l, float(np.mean([v[0].mean() for v in pr.values()])), ba["lo"], ba["hi"], ba["n_facts"])
                emit("probe_majority", l, float(np.mean([v[1].mean() for v in pr.values()])), bm["lo"], bm["hi"], bm["n_facts"])
            commit("probe")
        Kc = Kall[S]
        G = None
        if todo_sec("cka"):
            G = [D.gram(Kc[:, j]) for j in range(len(layers_all))]
            for j, l in enumerate(layers_all):
                v, lo, hi = D.cka_band(G[j], G_final[j], subs); emit("cka_to_final", l, v, lo, hi, len(S))
                v, lo, hi = D.cka_band(D.gram(robust(Kc[:, j])), G_final_z[j], subs); emit("cka_z_to_final", l, v, lo, hi, len(S))
            ci = revs.index(rev)
            if ci > 0:
                pk = prev_keys.get(revs[ci - 1])
                if pk is None: pk = keys_S(a.hf, revs[ci - 1])
                for j, l in enumerate(layers_all):
                    v, lo, hi = D.cka_band(G[j], D.gram(pk[:, j]), subs); emit("cka_to_prev", l, v, lo, hi, len(S))
                    v, lo, hi = D.cka_band(D.gram(robust(Kc[:, j])), D.gram(robust(pk[:, j])), subs); emit("cka_z_to_prev", l, v, lo, hi, len(S))
            commit("cka")
        prev_keys = {rev: Kc}
        Tg = tgrid(T)
        for k, R_ in refs.items():
            Rg = tgrid(R_, 8)
            def ref_ids(tag, A_, B_):  # DIRECTION-SPECIFIC: R/RA = recipient recalls exactly AND donor has the answer at rank<10 (primary / all relations)
                if tag == "P": m = T.recall & R_.recall & P_mask
                elif tag == "A": m = T.recall & R_.recall
                elif tag == "R": m = B_.recall & (A_.rank < 10) & P_mask
                else: m = B_.recall & (A_.rank < 10)
                return [int(i) for i in np.nonzero(m)[0]]
            for tag in ("R", "P", "A", "RA"):
                if tag in ("A", "RA") and step < a.a_min_step: continue
                for d, (A_, B_) in (("t_to_ref", (Tg, Rg)), ("ref_to_t", (Rg, Tg))):
                    key = f"plato_{k}_{d}_{tag}"
                    if not todo_sec(key): continue
                    ids = ref_ids(tag, A_, B_)
                    if len(ids) < a.min_shared:
                        emit(key + "_n_shared", None, float(len(ids))); commit(key, f"{key} n={len(ids)} < min_shared skipped"); continue
                    res = compare(A_, B_, facts, ids, ppf_target=300, max_sweep_pairs=256)
                    flatten(emit, key, res, B_.L)
                    commit(key, f"compare {k} {d} {tag} n={len(ids)} skipped={res.get('skipped')}")
        for pr_repo in [p for p in a.partners.split(",") if p]:
            pn = pr_repo.split("/")[-1]
            if not todo_sec(f"xm_{pn}"): continue
            prev_ = rev
            if a.partner_revs:
                prs = [x.strip() for x in open(a.partner_revs) if x.strip()]
                prev_ = nearest_rev(rev, prs, a.hf, pr_repo)
                if prev_ is None:
                    print(f"[partner {pn}] no matching revision for {rev}", flush=True); commit(f"xm_{pn}"); continue
                emit(f"xm_{pn}_partner_step", None, float(rev_info(pr_repo, prev_)[0]))
            try:
                plm = open_lm(spec(pr_repo, prev_))
            except Exception as e:
                print(f"[partner {pn}] {rev} unavailable: {e!r:.100}", flush=True); commit(f"xm_{pn}"); continue
            Pinf = Info(plm, facts, grid_for(plm.L, stride=1))
            emit(f"xm_{pn}_recall_em", None, float(Pinf.recall.mean()))
            if G is None: G = [D.gram(Kc[:, j]) for j in range(len(layers_all))]
            Pk = D.full_keys(Pinf)[S]
            for j, l in enumerate(layers_all):
                lp = max(-1, int(round((l + 1) / L * Pinf.L)) - 1)
                v, lo, hi = D.cka_band(G[j], D.gram(Pk[:, lp + 1]), subs); emit(f"xm_{pn}_cka_matched", l, v, lo, hi, len(S))
            both = T.recall & Pinf.recall
            # sets: P/A = both recall exactly (primary / all relations); R/RA = DIRECTION-SPECIFIC: recipient recalls exactly AND donor has the
            # answer at rank<10 (mirrors the ref definition; "both rank<10" gives ~0 because the recipient cannot produce the answer)
            def setids(tag, A_, B_):
                if tag == "P": m = both & P_mask
                elif tag == "A": m = both
                elif tag == "R": m = B_.recall & (A_.rank < 10) & P_mask
                else: m = B_.recall & (A_.rank < 10)
                return [int(i) for i in np.nonzero(m)[0]]
            for tag in ("P", "R", "A", "RA"):
                if tag in ("A", "RA") and step < a.a_min_step: continue
                for d, (A_, B_) in (("this_to_partner", (T, Pinf)), ("partner_to_this", (Pinf, T))):
                    ids = setids(tag, A_, B_)
                    if len(ids) < a.partner_min:
                        emit(f"xm_{pn}_{d}_{tag}_n_shared", None, float(len(ids))); continue
                    res = compare(tgrid(A_), tgrid(B_), facts, ids, ppf_target=300, max_sweep_pairs=256)
                    flatten(emit, f"xm_{pn}_{d}_{tag}", res, B_.L)
                if Pinf.L == L and tag in ("P", "R"):
                    for d, (A_, B_) in (("this_to_partner", (T, Pinf)), ("partner_to_this", (Pinf, T))):
                        ids = setids(tag, A_, B_)
                        if len(ids) < a.partner_min: continue
                        for l, (tr_, sf_) in D.diag_transfer(A_, B_, facts, ids).items():
                            for m in ("success_minus_meankey", "lp_gain_minus_meankey", "success"):
                                emit(f"xm_{pn}_{d}_diag{tag}_{m}", l, tr_[m]["mean"], tr_[m]["lo"], tr_[m]["hi"], tr_[m]["n_facts"])
            Pinf.free(); del Pinf, plm; torch.cuda.empty_cache()
            commit(f"xm_{pn}")
        emit("wallclock_s", None, time.time() - t0)
        with open(os.path.join(parts, rev + ".csv.tmp"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
        os.replace(os.path.join(parts, rev + ".csv.tmp"), os.path.join(parts, rev + ".csv"))
        if os.path.exists(ppath): os.remove(ppath)
        print(f"[{name}] {rev} recall={T.recall.mean():.3f} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
        if rev != final:
            T.free(); del T
        torch.cuda.empty_cache()
    concat(a.out_root, name)


def concat(root, name):
    parts = os.path.join(root, name + "_parts")
    allrows = []
    for f in glob.glob(os.path.join(parts, "*.csv")):
        allrows += list(csv.reader(open(f)))[1:]
    allrows.sort(key=lambda r: (int(r[2] or 0), r[6], float(r[4]) if r[4] != "" else -9))
    with open(os.path.join(root, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(allrows)
    comb = []
    for f in sorted(glob.glob(os.path.join(root, "*.csv"))):
        if os.path.basename(f) != "combined.csv":
            comb += list(csv.reader(open(f)))[1:]
    with open(os.path.join(root, "combined.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(comb)
    print(f"[done] {len(allrows)} rows -> {root}/{name}.csv", flush=True)


if __name__ == "__main__":
    main()
