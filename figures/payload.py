"""Compute every series/number shown in the videos from data/ (via data.py). Writes payload.json + prints the number table."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from data import *

T = []  # (key, shown, value, expression)
def rec(key, val, fmt, expr):
    T.append((key, fmt.format(val), val, expr)); return val

# Hero: template mean series, both clipped to their COMMON range so both lines end at the same x.
lo = max(SELF_MEAN[0][0], OTHER_MEAN[0][0]); hi = min(SELF_MEAN[-1][0], OTHER_MEAN[-1][0])
def clip_to(pts):
    out = [(t, v) for t, v in pts if lo - 1e-9 <= t <= hi + 1e-9]
    if out[-1][0] < hi - 1e-9: out.append((hi, interp(pts, hi)))
    return out
hs, ho = clip_to(SELF_MEAN), clip_to(OTHER_MEAN)
rec("hero_t0", lo, "{:.1f}B", "max(SELF_MEAN[0].t, OTHER_MEAN[0].t) (= Pythia first key)")
rec("hero_t1", hi, "{:.0f}B", "min(SELF_MEAN[-1].t, OTHER_MEAN[-1].t) (= Pythia last self ckpt)")
rec("hero_self0", hs[0][1], "{:.2f}", "SELF_MEAN at t0")
rec("hero_self1", hs[-1][1], "{:.2f}", "SELF_MEAN at t1 (red end label)")
rec("hero_other0", ho[0][1], "{:.2f}", "OTHER_MEAN at t0")
rec("hero_other1", ho[-1][1], "{:.2f}", "OTHER_MEAN at t1 (blue end label; OTHER_MEAN point at t1)")
rec("hero_other_min", min(v for _, v in ho), "{:.2f}", "min OTHER_MEAN on [t0,t1]")
rec("hero_other_max", max(v for _, v in ho), "{:.2f}", "max OTHER_MEAN on [t0,t1]")
rec("first_lo", MARK[0], "{:.1f}B", "MARK[0] = min_m S[m].first")
rec("first_hi", MARK[1], "{:.1f}B", "MARK[1] = max_m S[m].first")

cs, co = CKA_SELF_MEAN, CKA_OTHER_MEAN
assert abs(cs[-1][0] - co[-1][0]) < 1e-6 and abs(cs[0][0] - co[0][0]) < 1e-6
rec("cka_t0", cs[0][0], "{:.1f}B", "CKA mean grid start"); rec("cka_t1", cs[-1][0], "{:.0f}B", "CKA mean grid end")
rec("cka_self1", cs[-1][1], "{:.2f}", "CKA_SELF_MEAN[-1].v (mean D.czl[m] @ modal layer)")
rec("cka_other1", co[-1][1], "{:.2f}", "CKA_OTHER_MEAN[-1].v (mean D.cr[Llama][m])")
rec("cka_self30", interp(cs, 30), "{:.2f}", "interp(CKA_SELF_MEAN, 30B)")
rec("cka_other30", interp(co, 30), "{:.2f}", "interp(CKA_OTHER_MEAN, 30B)")
rec("cka_self_gain30", cs[-1][1] - interp(cs, 30), "+{:.2f}", "end - 30B")
rec("cka_other_gain30", co[-1][1] - interp(co, 30), "+{:.2f}", "end - 30B")

maps = map_pairs()
for i, p in enumerate(maps):
    rec(f"map{i}_base", p["base"], "{:.2f}", f"D.maps.pairs[{i}].base.r ({p['label']})")
    rec(f"map{i}_best", p["best"], "{:.2f}", f"max allv[k].r -> {p['best_key']}")
    rec(f"map{i}_gain", p["best"] - p["base"], "+{:.2f}", "best - base")
small = [p for p in maps if p["kind"] == "small→big"]
rec("map_small_lo", min(p["base"] for p in small), "{:.2f}", "min base over small→big")
rec("map_small_hi", max(p["base"] for p in small), "{:.2f}", "max base over small→big")
rec("map_gain_lo", min(p["best"] - p["base"] for p in maps), "+{:.2f}", "min gain")
rec("map_gain_hi", max(p["best"] - p["base"] for p in maps), "+{:.2f}", "max gain")
rec("map_nvar", maps[0]["nvar"], "{}", "len(allv)")

geom = geom_rows()
for i, g in enumerate(geom):
    rec(f"geom{i}_last", g["last"], "{:.2f}", f"D.geom[{g['label']}].last.r")
    rec(f"geom{i}_whole", g["whole"], "{:.2f}", f"D.geom[{g['label']}].whole.r")
    rec(f"geom{i}_gain", g["whole"] - g["last"], "+{:.2f}", "whole - last")

pk = S["Pythia-160M"]["first"]; assert pk == S["Pythia-410M"]["first"]
rec("pythia_first", pk, "{:.1f}B", "S['Pythia-*'].first")
done = {}
for m in ["Pythia-160M", "Pythia-410M"]:
    pts = PILE_LOSS[m]; L0, Le, Lk = pts[0][1], pts[-1][1], interp(pts, pk)
    done[m] = rec(f"done_{m}", 100 * (L0 - Lk) / (L0 - Le), "{:.0f}%", f"100*(L0-L(key))/(L0-Lend) on PILE_LOSS[{m}] = 100*({L0}-{Lk:.4f})/({L0}-{Le})")
rec("done_lo", min(done.values()), "{:.0f}", "min of the two"); rec("done_hi", max(done.values()), "{:.0f}", "max of the two")
for m in MODELS:
    rec(f"layer_{m}", S[m]["modal"], "{}", f"S['{m}'].modal"); rec(f"nL_{m}", S[m]["nL"], "{}", f"S['{m}'].nL")

# LAMBADA (OpenAI) zero-shot accuracy, EleutherAI per-checkpoint evals; tokens = step * 2,097,152
_LAM = json.loads((REPO / "data" / "pythia_lambada.json").read_text())
TOK_PER_STEP = _LAM["tokens_per_step"]
lam = {}
for tag, m in [("160m", "Pythia-160M"), ("410m", "Pythia-410M")]:
    rows = sorted((r["step"], r["lambada_acc"]) for r in _LAM[m])
    lam[m] = [(s * TOK_PER_STEP / 1e9, a) for s, a in rows]
    assert any(s == 4000 for s, _ in rows) is False  # no eval at the first key itself
    get = lambda step: next(a for s, a in rows if s == step)
    fin_s, fin = rows[-1]
    pk_s, pkacc = max(rows, key=lambda r: r[1])
    for step in (1000, 3000, 13000):
        rec(f"lam_{m}_{step*TOK_PER_STEP/1e9:.2f}B", 100 * get(step), "{:.1f}%", f"results.lambada_openai.acc @ step {step} ({step*TOK_PER_STEP/1e9:.2f}B) in {tag}_step{step}.json")
    rec(f"lam_{m}_final", 100 * fin, "{:.1f}%", f"acc @ final step {fin_s} ({fin_s*TOK_PER_STEP/1e9:.2f}B)")
    rec(f"lam_{m}_peak", 100 * pkacc, "{:.1f}%", f"max acc over steps, at step {pk_s} ({pk_s*TOK_PER_STEP/1e9:.2f}B)")
    rec(f"lam_{m}_frac_final_6.29B", 100 * get(3000) / fin, "{:.0f}%", "acc(step 3000) / acc(final)")
    rec(f"lam_{m}_frac_peak_6.29B", 100 * get(3000) / pkacc, "{:.0f}%", "acc(step 3000) / acc(peak)")
    rec(f"lam_{m}_last_zero", max(s for s, a in rows if a == 0) * TOK_PER_STEP / 1e9, "{:.2f}B", "last checkpoint with acc == 0")
rec("first_key_step", S["Pythia-160M"]["first"] / (TOK_PER_STEP / 1e9), "{:.1f}", "Pythia first key tokens / 2,097,152 (= step 4000)")

for m in ["Pythia-160M", "Pythia-410M"]:
    cs_ = cr_series(m)
    for tt in (1.0737, 2.0972, 4.1943, 8.3886):
        v = next(v for t, v in cs_ if abs(t - tt) < 1e-3)
        rec(f"ckaP_{m}_{tt:.2f}B", v, "{:.2f}", f"D.cr['Llama-3.2-1B']['{m}'] value at {tt}B (best layer pair, outlier-trimmed CKA)")
    rec(f"ckaP_{m}_first", cs_[0][1], "{:.2f}", f"D.cr[Llama][{m}][0] at {cs_[0][0]:.2f}B")
    rec(f"ckaP_{m}_final", cs_[-1][1], "{:.2f}", f"D.cr[Llama][{m}][-1] at {cs_[-1][0]:.2f}B")
    rec(f"ckaP_{m}_max", max(v for _, v in cs_), "{:.2f}", "max over checkpoints")

# Both directions for Pythia: dynamics CSV at the final checkpoint (A fact set; R rows are deprecated, not used)
_OW = json.loads((REPO / "data" / "pythia_oneway.json").read_text())   # final-checkpoint rows of dynamics_pythia/pythia-<size>.csv
oneway = []
_maps = {p["label"]: p for p in map_pairs()}
for tag, m in [("160m", "Pythia-160M"), ("410m", "Pythia-410M")]:
    def final(metric):
        h = _OW[m][metric]
        return float(h["mean"]), float(h["tokens"]) / 1e9, h
    fwd, tf, rf = final("plato_llama_t_to_ref_A_unr_ratio_minus_meankey")
    rev, tr, rr = final("plato_llama_ref_to_t_A_unr_ratio_minus_meankey")
    nf = final("plato_llama_t_to_ref_A_n_shared")[0]; nr = final("plato_llama_ref_to_t_A_n_shared")[0]
    assert abs(fwd - _maps[f"{m} → Llama"]["base"]) < 1e-3   # same definition as the map sweep base
    rec(f"ow_{m}_to_llama", fwd, "{:.2f}", f"pythia-{tag}.csv plato_llama_t_to_ref_A_unr_ratio_minus_meankey @ {tf:.2f}B (layer {rf['layer']}); = D.maps base {_maps[f'{m} → Llama']['base']}")
    rec(f"ow_llama_to_{m}", rev, "{:.2f}", f"pythia-{tag}.csv plato_llama_ref_to_t_A_unr_ratio_minus_meankey @ {tr:.2f}B (layer {rr['layer']})")
    rec(f"ow_{m}_n_t_to_ref", nf, "{:.0f}", "plato_llama_t_to_ref_A_n_shared @ final")
    rec(f"ow_{m}_n_ref_to_t", nr, "{:.0f}", "plato_llama_ref_to_t_A_n_shared @ final")
    oneway.append(dict(model=m, short=m, fwd=fwd, rev=rev))
_o = [p for p in map_pairs() if "OLMicro" in p["label"]]
_of = next(p for p in _o if p["kind"] == "small→big"); _or = next(p for p in _o if p["kind"] != "small→big")
rec("ow_OLMicro_to_llama", _of["base"], "{:.2f}", "D.maps.pairs[OLMicro-275M → Llama].base.r")
rec("ow_llama_to_OLMicro", _or["base"], "{:.2f}", "D.maps.pairs[Llama → OLMicro-275M].base.r")
oneway.append(dict(model="OLMicro-275M", short="OLMicro", fwd=_of["base"], rev=_or["base"]))
rec("ow_fwd_lo", min(o["fwd"] for o in oneway), "{:.2f}", "min small→Llama"); rec("ow_fwd_hi", max(o["fwd"] for o in oneway), "{:.2f}", "max small→Llama")
rec("ow_rev_lo", min(o["rev"] for o in oneway), "{:.2f}", "min Llama→small"); rec("ow_rev_hi", max(o["rev"] for o in oneway), "{:.2f}", "max Llama→small")

# Mean LAMBADA over Pythia-160M and -410M at their shared eval checkpoints (hero top panel)
_t160 = {round(t, 4): a for t, a in lam["Pythia-160M"]}; _t410 = {round(t, 4): a for t, a in lam["Pythia-410M"]}
lam_mean = [(t, (_t160[t] + _t410[t]) / 2) for t in sorted(set(_t160) & set(_t410))]
assert len(lam_mean) == len(lam["Pythia-160M"]) == len(lam["Pythia-410M"])
_lm = dict(lam_mean)
rec("lam_mean_6.29B", 100 * _lm[round(3000 * TOK_PER_STEP / 1e9, 4)], "{:.0f}%", "mean of 160M/410M LAMBADA acc @ 6.29B")
rec("lam_mean_final", 100 * lam_mean[-1][1], "{:.0f}%", "mean LAMBADA acc @ 299.89B")

# Hero 4-strip figure: Pythia means (160M & 410M) on a union token grid, log-interpolated
def _mean_union(a, b):
    lo_, hi_ = max(a[0][0], b[0][0]), min(a[-1][0], b[-1][0])
    grid = sorted({t for t, _ in a + b if lo_ - 1e-9 <= t <= hi_ + 1e-9})
    return [(t, (interp(a, t) + interp(b, t)) / 2) for t in grid]
loss_mean = _mean_union([tuple(p) for p in PILE_LOSS["Pythia-160M"]], [tuple(p) for p in PILE_LOSS["Pythia-410M"]])
cka_mean = _mean_union(cr_series("Pythia-160M"), cr_series("Pythia-410M"))
_L0, _Le, _Lk = loss_mean[0][1], loss_mean[-1][1], interp(loss_mean, S["Pythia-160M"]["first"])
rec("loss_mean_done", 100 * (_L0 - _Lk) / (_L0 - _Le), "{:.0f}%", f"mean Pythia Pile loss: 100*(L0-L(8.39B))/(L0-Lend) = 100*({_L0:.4f}-{_Lk:.4f})/({_L0:.4f}-{_Le:.4f})")
rec("cka_mean_1.07B", interp(cka_mean, 1.0737), "{:.2f}", "mean(160M,410M) D.cr[Llama] CKA at 1.07B")
rec("cka_mean_8.39B", interp(cka_mean, 8.3886), "{:.2f}", "mean(160M,410M) D.cr[Llama] CKA at 8.39B")

# All 18 mapping variants vs. base rotation (post 3 heat table)
_vl = D["maps"]["vlabel"]
maps_full = dict(vlabel=_vl, pairs=[dict(label=p["label"].replace("-275M", ""), into_llama=p["kind"] == "small→big", base=p["base"]["r"],
                 cells={k: dict(r=v["r"], d=v["r"] - p["base"]["r"], d_stored=v["d"], sig=bool(v["sig"])) for k, v in p["allv"].items()})
                 for p in D["maps"]["pairs"]])
assert all(set(pp["cells"]) == set(_vl) for pp in maps_full["pairs"])
for pp in maps_full["pairs"]:
    for k, c in pp["cells"].items():
        assert abs(round(c["d"], 2) - c["d_stored"]) < 0.0101, (pp["label"], k, c)   # computed delta agrees with stored .d
_sm = [pp for pp in maps_full["pairs"] if pp["into_llama"]]
rec("maps_max_delta_small", max(c["d"] for pp in _sm for c in pp["cells"].values()), "+{:.2f}", "max over small→Llama pairs and 18 variants of allv[k].r - base.r")
rec("maps_max_delta_all", max(c["d"] for pp in maps_full["pairs"] for c in pp["cells"].values()), "+{:.2f}", "max over all 4 pairs")
rec("maps_n_sig", sum(c["sig"] for pp in maps_full["pairs"] for c in pp["cells"].values()), "{}", "count of bootstrap-significant cells (of 72)")
rec("maps_n_sig_pos", sum(c["sig"] and c["d"] > 0 for pp in maps_full["pairs"] for c in pp["cells"].values()), "{}", "significant and better")
rec("maps_n_sig_neg", sum(c["sig"] and c["d"] < 0 for pp in maps_full["pairs"] for c in pp["cells"].values()), "{}", "significant and worse")

# Five families of fixes (post 3): best delta per family and pair
FAMILIES = [
    ("Richer maps", "fit more than a rotation", ["v8a_ridge", "v8b_ridge_normed", "v9_mlp", "v6r8_lowrank", "v6r32_lowrank"]),
    ("Scale & shift fixes", "correct size and offset, keep the rotation", ["v11_scaled_procrustes", "v3_perdim_std", "v2a_norm_ridge", "v2b_norm_relmean", "v13_shift_only", "v10a_med_carry"]),
    ("Outlier handling", "tame the few huge dimensions", ["v4_whitened", "v10c_trim_carry", "v10d_trim_reg", "v10b_med_reg"]),
    ("More specific maps", "separate map per relation, token or layer", ["v5_perrelation", "v12_pertoken", "v7_multilayer"]),
]
_all = [k for _, _, ks in FAMILIES for k in ks]
assert sorted(_all) == sorted(_vl) and len(_all) == len(set(_all)) == 18
_geom = {g["label"].replace("-275M", ""): g for g in geom_rows()}
families = []
for name, expl, ks in FAMILIES:
    cells = []
    for pp in maps_full["pairs"]:
        kb = max(ks, key=lambda k: pp["cells"][k]["d"]); c = pp["cells"][kb]
        cells.append(dict(d=c["d"], sig=c["sig"], best=_vl[kb]))
    families.append(dict(name=name, expl=expl, members=[_vl[k] for k in ks], cells=cells))
_avg = []
for pp in maps_full["pairs"]:
    g = _geom.get(pp["label"])
    _avg.append(None if g is None else dict(d=g["whole"] - g["last"], sig=False, best="whole-subject average", last=g["last"], whole=g["whole"]))
families.append(dict(name="Better key", expl="average every subject token, not just the last", members=["Δ vs. its own last-token baseline"], cells=_avg))
for f in families:
    for pp, c in zip(maps_full["pairs"], f["cells"]):
        rec(f"fam_{f['name']}_{pp['label']}", float("nan") if c is None else c["d"], "{:+.2f}", f"best over family of (r - base){'; ' + c['best'] + (' *' if c['sig'] else '') if c else ' (no D.geom row)'}")
_smi = [i for i, pp in enumerate(maps_full["pairs"]) if pp["into_llama"]]
rec("fam_max_into_llama", max(f["cells"][i]["d"] for f in families for i in _smi if f["cells"][i] is not None), "+{:.2f}", "max over 5 families x 3 small->Llama pairs")

def short(l): return l.replace("-275M", "")
payload = dict(
    hero=dict(self=hs, other=ho),
    cka=dict(self=cs, other=co),
    maps=[dict(label=short(p["label"]), base=p["base"], best=p["best"], into_llama=p["kind"] == "small→big") for p in maps],
    nvar=maps[0]["nvar"],
    geom=[dict(label=short(g["label"]), last=g["last"], whole=g["whole"], into_llama=g["label"].endswith("Llama")) for g in geom],
    loss={m: PILE_LOSS[m] for m in ["Pythia-160M", "Pythia-410M"]},
    lambada=lam,
    lambada_mean=lam_mean,
    maps_full=maps_full, families=families,
    loss_mean=loss_mean, cka_mean=cka_mean,
    mark_lo=MARK[0],
    oneway=oneway,
    cka_pythia={m: cr_series(m) for m in ['Pythia-160M', 'Pythia-410M']},
    pythia_first=pk, done_lo=min(done.values()), done_hi=max(done.values()),
)
NUM = {k: (s, v) for k, s, v, e in T}
if __name__ == "__main__":
    (HERE / "payload.json").write_text(json.dumps(payload))
    for k, s, v, e in T: print(f"{k:28s} {s:>8s}  {v:10.4f}  {e}")
