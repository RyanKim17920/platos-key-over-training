"""Export compact CSVs for the "Plato's Key Over Training" dashboard.

  python3 scripts/export_dashboard.py   (needs pandas; light, fine on a login node)

Reads  $PLATO_ROOT/runs/dynamics_{pythia,olmicro}/combined.csv
Writes $PLATO_ROOT/runs/dashboard/{recall,selfswap,cka,transfer}.csv

Rules:
- Models: pythia-160m (main, not -seed1), olmicro-275m, pythia-410m. olmicro-450m only if >=10 revisions are done.
- Pythia plato_<ref>_ref_to_t_R rows are DEPRECATED (README) and dropped. OLMicro ref_to_t rows are valid.
- Transfer ratio = unr transfer_success_minus_meankey / unr self_success_minus_meankey (same as summary_tables.py);
  lo/hi is a rough range from the two 95% CIs (transfer lo / self hi, transfer hi / self lo), not a bootstrap CI.
- reliable = n_test >= 100. primary = the fact set drawn by default for a (model, partner, direction): the set with the
  most measured checkpoints, ties broken R > RA > A > P.
"""
import os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plato import ROOT

D = f"{ROOT}/runs/"
OUT = D + "dashboard/"
MODELS = {"pythia-160m": "Pythia-160M", "olmicro-275m": "OLMicro-275M", "pythia-410m": "Pythia-410M", "olmicro-450m": "OLMicro-450M"}
REFN = {"smol": "SmolLM2-360M", "llama": "Llama-3.2-1B", "qwen": "Qwen3.5-0.8B"}
XMN = {"pythia-160m-seed1": "Pythia-160M seed 1", "pythia-160m-seed2": "Pythia-160M seed 2",
       "pythia-410m": "Pythia-410M", "pythia-70m": "Pythia-70M"}
SET_PREF = {"R": 0, "RA": 1, "A": 2, "P": 3}


def load():
    p = pd.read_csv(D + "dynamics_pythia/combined.csv")
    o = pd.read_csv(D + "dynamics_olmicro/combined.csv")
    d = pd.concat([p, o], ignore_index=True)
    # main-model runs (+ the cross-size run, which is pythia-160m measured against 70m/410m)
    keep = ["pythia-160m", "pythia-160m_xsize", "olmicro-275m", "pythia-410m"]
    p450 = D + "dynamics_olmicro/olmicro-450m_parts/"
    if os.path.isdir(p450) and len([f for f in os.listdir(p450) if f.endswith(".csv") and f.startswith("stage")]) >= 10:
        keep.append("olmicro-450m")
    d = d[d.run.isin(keep)].copy()
    d["tokens_B"] = (d.tokens / 1e9).round(4)
    return d


def per_layer(d, metric, run):
    x = d[(d.run == run) & (d.metric == metric)].copy()
    x["layer"] = x.layer.astype(int)
    return x


def layer_types(d, run):
    lt = d[(d.run == run) & (d.metric == "layer_full_attention")]
    if lt.empty:
        return lambda l: "embedding" if l == -1 else "attention"
    full = {int(r.layer): r["mean"] == 1.0 for _, r in lt.iterrows()}
    return lambda l: "embedding" if l == -1 else ("full-attn" if full.get(l) else "DeltaNet")


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    runs = [r for r in ["pythia-160m", "olmicro-275m", "pythia-410m", "olmicro-450m"] if r in set(d.run)]

    rec, ss, ck, tr = [], [], [], []
    for run in runs:
        name = MODELS[run]
        x = d[d.run == run]
        w = x[x.metric.isin(["recall_em", "recall_em_primary", "fact_answer_nll"])].pivot_table(
            index=["step", "tokens_B"], columns="metric", values="mean").reset_index()
        w.insert(0, "model", name)
        rec.append(w.rename(columns={"fact_answer_nll": "nll"})[["model", "step", "tokens_B", "recall_em", "recall_em_primary", "nll"]])

        lt = layer_types(d, run)
        s = per_layer(d, "selfswap_A_success_minus_meankey", run)
        s = s.assign(model=name, layer_type=s.layer.map(lt))
        ss.append(s[["model", "step", "tokens_B", "layer", "layer_frac", "layer_type", "mean", "lo", "hi", "n"]])

        cf = per_layer(d, "cka_to_final", run)[["step", "tokens_B", "layer", "layer_frac", "mean", "lo", "hi"]]
        cp = per_layer(d, "cka_to_prev", run)[["step", "layer", "mean"]].rename(columns={"mean": "cka_prev"})
        c = cf.rename(columns={"mean": "cka_final", "lo": "cka_final_lo", "hi": "cka_final_hi"}).merge(cp, on=["step", "layer"], how="left")
        c.insert(0, "model", name)
        c["layer_type"] = c.layer.map(lt)
        ck.append(c)

    # transfer: unr cells. prefix -> (model, partner, kind, direction, set)
    pat_ref = re.compile(r"^plato_(smol|llama|qwen)_(t_to_ref|ref_to_t)_(R|RA|A|P)$")
    pat_xm = re.compile(r"^xm_(.+?)_(this_to_partner|partner_to_this)_(R|RA|A|P)$")
    u = d[d.metric.str.endswith("_unr_transfer_success_minus_meankey")].copy()
    u["pre"] = u.metric.str[: -len("_unr_transfer_success_minus_meankey")]
    for (run, pre), g in u.groupby(["run", "pre"]):
        model_run = "pythia-160m" if run == "pythia-160m_xsize" else run
        if model_run not in MODELS:
            continue
        m1, m2 = pat_ref.match(pre), pat_xm.match(pre)
        if m1:
            ref, dr, st = m1.groups()
            if model_run.startswith("pythia") and dr == "ref_to_t" and st == "R":
                continue  # DEPRECATED (README): computed on the t_to_ref fact set, ~0 by construction
            partner, kind, direction = REFN[ref], "reference", ("out" if dr == "t_to_ref" else "in")
        elif m2:
            pn, dr, st = m2.groups()
            if pn not in XMN:
                continue
            partner = XMN[pn]
            kind = "seed" if "seed" in pn else "size"
            direction = "out" if dr == "this_to_partner" else "in"
        else:
            continue
        x = d[d.run == run]
        for _, r in g.iterrows():
            stp, lay = r.step, r.layer
            def one(metric):
                q = x[(x.step == stp) & (x.metric == f"{pre}_{metric}")]
                return q.iloc[0] if len(q) else None
            sv = one("unr_self_success_minus_meankey")
            la = one("unr_la")
            ns = one("n_shared")
            if sv is None:
                continue
            ratio = r["mean"] / sv["mean"] if sv["mean"] > 0.005 else np.nan
            lo = r.lo / sv.hi if sv.hi > 0.005 else np.nan
            hi = r.hi / sv.lo if sv.lo > 0.005 else np.nan
            tr.append(dict(model=MODELS[model_run], step=int(stp), tokens_B=r.tokens_B, partner=partner, kind=kind,
                           direction=direction, set=st, recip_layer=int(lay), donor_layer=int(la["mean"]) if la is not None else None,
                           transfer=r["mean"], t_lo=r.lo, t_hi=r.hi, self=sv["mean"], s_lo=sv.lo, s_hi=sv.hi,
                           ratio=ratio, lo=lo, hi=hi, n_test=int(r.n), n_shared=int(ns["mean"]) if ns is not None else None,
                           reliable=int(r.n >= 100)))
    T = pd.DataFrame(tr)
    cnt = T.groupby(["model", "partner", "direction", "set"]).step.nunique().rename("k").reset_index()
    cnt["pref"] = cnt.set.map(SET_PREF)
    best = cnt.sort_values(["k", "pref"], ascending=[False, True]).groupby(["model", "partner", "direction"]).head(1)
    best["primary"] = 1
    T = T.merge(best[["model", "partner", "direction", "set", "primary"]], how="left", on=["model", "partner", "direction", "set"])
    T["primary"] = T.primary.fillna(0).astype(int)

    def fmt(df, cols4=()):
        df = df.copy()
        for c in df.columns:
            if df[c].dtype.kind == "f" and c not in ("tokens_B", "layer_frac"):
                df[c] = df[c].round(4)
        df["layer_frac"] = df.layer_frac.round(4) if "layer_frac" in df else None
        return df
    R = pd.concat(rec).round({"recall_em": 5, "recall_em_primary": 5, "nll": 3})
    S = fmt(pd.concat(ss)); S["n"] = S.n.astype("Int64")
    C = fmt(pd.concat(ck))
    T = T.round({"transfer": 4, "t_lo": 4, "t_hi": 4, "self": 4, "s_lo": 4, "s_hi": 4, "ratio": 4, "lo": 4, "hi": 4})
    T = T.sort_values(["model", "kind", "partner", "direction", "set", "step"])
    for nm, df in (("recall", R), ("selfswap", S.sort_values(["model", "step", "layer"])), ("cka", C.sort_values(["model", "step", "layer"])), ("transfer", T)):
        df.to_csv(OUT + nm + ".csv", index=False)
        print(nm, len(df), "rows", os.path.getsize(OUT + nm + ".csv"), "bytes")


SELFROT = {"pythia-160m": "dynamics_pythia/pythia-160m", "pythia-410m": "dynamics_pythia/pythia-410m",
           "olmicro-275m": "dynamics_olmicro/olmicro-275m"}


def export_selfrot_ckaref():
    """selfrot.csv: checkpoint key rotated into the SAME model's final checkpoint (unr, F fact set), plus
    outlier-robust CKA to final per layer (cka_z_full_same_facts_to_final; z = per-dim standardized, top-3 massive
    dims dropped) and functional CKA to final (cka_func_z_to_final).
    ckaref.csv: robust CKA / mutual-kNN to each reference family = max over this model's layers of
    cka_ref_<ref>_z_best / mknn_ref_<ref>_z_best (each already the best over reference layers)."""
    sr, lay, cr = [], [], []
    for run, pre in SELFROT.items():
        name = MODELS[run]
        s = pd.read_csv(D + pre + "_selfrot.csv"); s["tokens_B"] = (s.tokens / 1e9).round(4)
        for (stp, tb), g in s.groupby(["step", "tokens_B"]):
            m = g.drop_duplicates("metric").set_index("metric")
            t, sv = "self_t2final_F_unr_transfer_success_minus_meankey", "self_t2final_F_unr_self_success_minus_meankey"
            if t in m.index and sv in m.index:
                a, b = m.loc[t], m.loc[sv]
                sr.append(dict(model=name, step=int(stp), tokens_B=tb, layer=int(a.layer),
                               ratio=a["mean"] / b["mean"] if b["mean"] > 0.005 else np.nan,
                               lo=a.lo / b.hi if b.hi > 0.005 else np.nan, hi=a.hi / b.lo if b.lo > 0.005 else np.nan,
                               transfer=a["mean"], self=b["mean"], n=int(a.n) if pd.notna(a.n) else None))
        for met, col in (("cka_z_full_same_facts_to_final", "cka_z_final"), ("cka_func_z_to_final", "cka_func_z_final")):
            x = s[s.metric == met][["step", "tokens_B", "layer", "mean"]].rename(columns={"mean": col})
            x["layer"] = x.layer.astype(int); x.insert(0, "model", name); x["metric"] = col
            lay.append(x)
        c = pd.read_csv(D + pre + "_ckaref.csv"); c["tokens_B"] = (c.tokens / 1e9).round(4)
        for ref in REFN:
            for kind in ("cka", "mknn"):
                q = c[c.metric == f"{kind}_ref_{ref}_z_best"]
                best = q.loc[q.groupby("step")["mean"].idxmax()]
                for _, r in best.iterrows():
                    cr.append(dict(model=name, step=int(r.step), tokens_B=r.tokens_B, ref=REFN[ref], kind=kind,
                                   value=round(r["mean"], 4), layer=int(r.layer)))
    SR = pd.DataFrame(sr).round({"ratio": 4, "lo": 4, "hi": 4, "transfer": 4, "self": 4})
    L = pd.concat(lay)
    L = L.pivot_table(index=["model", "step", "tokens_B", "layer"], columns="metric", values=[c for c in ("cka_z_final", "cka_func_z_final") if c in L], aggfunc="first")
    L.columns = [b for _, b in L.columns]; L = L.reset_index().round(4)
    CR = pd.DataFrame(cr)
    for nm, df in (("selfrot", SR), ("selfrot_layers", L), ("ckaref", CR)):
        df.to_csv(OUT + nm + ".csv", index=False)
        print(nm, len(df), "rows", os.path.getsize(OUT + nm + ".csv"), "bytes")


if __name__ == "__main__":
    main()
    export_selfrot_ckaref()
