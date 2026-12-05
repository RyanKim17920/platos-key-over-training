"""Build site/plato_key.html = site/template.html with the data blob injected (replaces /*DATA*/null).

  python3 site/build.py               inject data/plato_key_data.json (no dependencies)
  python3 site/build.py --from-runs   first rebuild data/plato_key_data.json from the analysis outputs under
                                      $PLATO_ROOT/runs (needs pandas): dashboard/*.csv (scripts/export_dashboard.py),
                                      dynamics_*/<model>_ckaref.csv, map_sweep/{*.json,summary.txt}, geom_deep/*.json"""
import json, os, re, sys
try:
    import pandas as pd   # only needed for --from-runs
except ImportError:
    pd = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(REPO, "data", "plato_key_data.json")
RUNS = os.path.join(os.environ.get("PLATO_ROOT", os.path.join(REPO, "work")), "runs") + "/"
D = RUNS + "dashboard/"
M = ["Pythia-160M", "Pythia-410M", "OLMicro-275M"]


def rn(x, k=4):
    return None if x is None or pd.isna(x) else round(float(x), k)


def base_data():
    r = pd.read_csv(D + "recall.csv"); s = pd.read_csv(D + "selfswap.csv"); t = pd.read_csv(D + "transfer.csv")
    sr = pd.read_csv(D + "selfrot.csv"); sl = pd.read_csv(D + "selfrot_layers.csv"); cr = pd.read_csv(D + "ckaref.csv")
    data = {"models": M, "recall": {}, "ss": {}, "tr": {}, "sr": {}, "czl": {}, "cr": {}}
    for m in M:
        data["recall"][m] = [[rn(a), rn(b * 100, 3)] for a, b in r[(r.model == m) & (r.tokens_B > 0)][["tokens_B", "recall_em"]].values]
        g = s[s.model == m]
        data["ss"][m] = [[rn(a), int(l), rn(f), rn(v), rn(lo), rn(hi), int(n)] for a, l, f, v, lo, hi, n in g[["tokens_B", "layer", "layer_frac", "mean", "lo", "hi", "n"]].values]
        g = sr[sr.model == m].sort_values("tokens_B")
        data["sr"][m] = [[rn(a), rn(x), rn(lo), rn(hi), int(n)] for a, x, lo, hi, n in g[["tokens_B", "ratio", "lo", "hi", "n"]].values]
        g = sl[(sl.model == m) & (sl.tokens_B > 0)]
        data["czl"][m] = [[rn(a), int(l), rn(v), rn(f)] for a, l, v, f in g[["tokens_B", "layer", "cka_z_final", "cka_func_z_final"]].values]
        for ref, h in cr[cr.model == m].groupby("ref"):
            w = h.pivot_table(index="tokens_B", columns="kind", values="value").reset_index()
            data["cr"].setdefault(ref, {})[m] = [[rn(a), rn(x), rn(y)] for a, x, y in w[w.tokens_B > 0][["tokens_B", "cka", "mknn"]].values]
        g = t[(t.model == m) & (t.kind == "reference") & (t.direction == "out") & (t.primary == 1)]
        for p, h in g.groupby("partner"):
            data["tr"].setdefault(p, {})[m] = [[rn(a), rn(x), rn(lo), rn(hi), int(n)] for a, x, lo, hi, n in h.sort_values("tokens_B")[["tokens_B", "ratio", "lo", "hi", "n_test"]].values]
    return data


# ---- new: key-layer CKA to Llama (all model layers; the page picks the modal key layer) ----
CKAREF = {"Pythia-160M": "dynamics_pythia/pythia-160m", "Pythia-410M": "dynamics_pythia/pythia-410m", "OLMicro-275M": "dynamics_olmicro/olmicro-275m"}


def keylayer():
    out = {}
    for m, p in CKAREF.items():
        c = pd.read_csv(RUNS + p + "_ckaref.csv"); c["t"] = (c.tokens / 1e9).round(4)
        q = c[(c.metric == "cka_ref_llama_z_keylayer") & (c.t > 0) & (c.layer >= 0)]
        out[m] = [[rn(a), int(l), rn(v)] for a, l, v in q[["t", "layer", "mean"]].values]
    return out


# ---- new: map sweep (fact set "exact", layer pair "unr") ----
PAIRS = [("p160_s143000__llama", "Pythia-160M → Llama", "small→big"), ("p410_s143000__llama", "Pythia-410M → Llama", "small→big"),
         ("olm275_main__llama", "OLMicro-275M → Llama", "small→big"), ("llama__olm275_main", "Llama → OLMicro-275M", "big→small")]
MAPS = [("v13_shift_only", "Shift only"), ("v3_perdim_std", "Per-dimension scale"), ("v11_scaled_procrustes", "Scaled Procrustes"),
        ("v10a_med_carry", "Shift + rotate + learned scale"), ("v6r32_lowrank", "Low-rank residual (r=32)"),
        ("v8b_ridge_normed", "Ridge, rescaled"), ("v9_mlp", "MLP"), ("v5_perrelation", "Per-relation rotation")]
VLABEL = {"v2a_norm_ridge": "Norm match (ridge)", "v2b_norm_relmean": "Norm match (per relation)", "v3_perdim_std": "Per-dimension scale",
          "v4_whitened": "Whitened Procrustes", "v5_perrelation": "Per-relation rotation", "v6r8_lowrank": "Low-rank residual (r=8)",
          "v6r32_lowrank": "Low-rank residual (r=32)", "v7_multilayer": "Multi-layer donor", "v8a_ridge": "Ridge regression",
          "v8b_ridge_normed": "Ridge, rescaled", "v9_mlp": "MLP", "v10a_med_carry": "Shift + rotate + learned scale",
          "v10b_med_reg": "Shift + rotate + learned scale (outliers regressed)", "v10c_trim_carry": "Trimmed shift + rotate + learned scale",
          "v10d_trim_reg": "Trimmed shift + rotate + learned scale (outliers regressed)", "v11_scaled_procrustes": "Scaled Procrustes",
          "v12_pertoken": "Per-token rotation", "v13_shift_only": "Shift only"}
# Readout-weighted results computed with the old least-squares scale (keys "alpha=..." without "/scale=norm") are marked pending:
# that scale shrank mapped keys vs the baseline's norm-matched scale; a matched-scale rerun is queued.
TRIP = r"([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\](\*?)"


def parse_paired(txt):
    """PAIRED bootstrap section for fact set exact / unr -> {variant: [ (d,lo,hi,sig) or None per column ]}, columns."""
    lines = txt.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("##### PAIRED") and "fact set exact, layer pair unr" in l)
    cols = lines[i + 1].split()[1:]
    out = {}
    for l in lines[i + 2:]:
        if not l.startswith("v"): break
        m = re.match(r"^(v\d+[a-z]?\d*_[a-z_]+)(.*)$", l)
        name, rest = m.group(1), m.group(2)
        toks = re.findall(TRIP + r"|(?:(?<=\s)|^)-(?=\s|$)", rest)
        vals, k = [], 0
        while k < len(toks):
            tk = toks[k]
            if tk[0] == "":           # standalone '-'
                vals.append(None); k += 1
            else:
                vals.append((float(tk[0]), float(tk[1]), float(tk[2]), tk[3] == "*")); k += 2   # skip the success-mm triple
        assert len(vals) == len(cols), (name, len(vals), cols)
        out[name] = vals
    return out, cols


def maps():
    txt = open(RUNS + "map_sweep/summary.txt").read()
    paired, cols = parse_paired(txt)
    res = []
    for pid, label, kind in PAIRS:
        j = json.load(open(RUNS + f"map_sweep/{pid}.json"))["sets"]["exact"]["unr"]
        b = j["variants"]["v1_baseline"]
        ci = cols.index(pid)
        res.append({"id": pid, "label": label, "kind": kind,
                    "base": {"r": rn(b["ratio"]["mean"]), "lo": rn(b["ratio"]["lo"]), "hi": rn(b["ratio"]["hi"]), "n": b["n_test_facts"]},
                    "self_mm": rn(j["self_mm"]["mean"]),
                    "best": {v: rn(j["variants"][v]["ratio"]["mean"]) for v, _ in MAPS},
                    "d": {v: (None if paired[v][ci] is None else {"d": paired[v][ci][0], "lo": paired[v][ci][1], "hi": paired[v][ci][2], "sig": paired[v][ci][3]}) for v, _ in MAPS},
                    "allv": {v: {"r": rn(j["variants"][v]["ratio"]["mean"]), "d": None if paired[v][ci] is None else paired[v][ci][0],
                                 "sig": None if paired[v][ci] is None else paired[v][ci][3]} for v in paired}})
    return {"pairs": res, "maps": [{"id": v, "label": l} for v, l in MAPS], "vlabel": {v: VLABEL[v] for v in paired}}


# ---- new: geometry deep-dive ----
GPAIRS = [("p410_s143000__llama", "Pythia-410M → Llama"), ("olm275_main__llama", "OLMicro-275M → Llama"),
          ("p410_s4000__llama", "Pythia-410M step 4000 → Llama"), ("llama__olm275_main", "Llama → OLMicro-275M")]


def ratio(o):
    return {"r": rn(o["mean"]), "lo": rn(o["lo"]), "hi": rn(o["hi"])}


def geom():
    out = []
    for pid, label in GPAIRS:
        js = json.load(open(RUNS + f"geom_deep/{pid}.json"))["sets"]
        e = js["exact"]
        g = {"id": pid, "label": label, "set_used": e["_info"]["set_used"],
             "base": ratio(e["cca"]["baseline_rotation"]["ratio"]),
             "cca": [{"k": "all" if k.startswith("all") else k, "t": ratio(v["transfer"]["ratio"]), "rand": rn(v["control_random_rot"]["ratio"]["mean"])} for k, v in e["cca"]["by_k"].items()],
             "last": ratio(e["subject"]["last_key__patch_last"]["all"]["ratio"]),
             "whole": ratio(e["subject"]["mean_key__patch_all"]["all"]["ratio"]),
             "local": {k: rn(v["ratio"]["mean"]) for k, v in e["local"].items() if isinstance(v, dict) and "ratio" in v},
             "align": {s: {"top1": rn(js[s]["align"]["top1"]), "swap": rn(js[s]["align"]["swap_success_exact"])} for s in ("exact", "R")}}
        ro = e.get("readout", {})
        if "weighted_procrustes" in ro and not any("scale=norm" in k for k in ro["weighted_procrustes"]):
            g["readout"] = {"pending": True, "chosen": ro["val_chosen"], "r": rn(ro["weighted_procrustes"][ro["val_chosen"]]["transfer"]["ratio"]["mean"]),
                            "base": rn(ro["baseline_rotation"]["ratio"]["mean"])}
        elif "weighted_procrustes" in ro:
            # matched-scale rerun: validation-chosen alpha among the scale=norm fits (alpha=1e4 is the sanity setting, reported separately)
            wp = ro["weighted_procrustes"]
            cand = [(k, v) for k, v in wp.items() if k.endswith("/scale=norm") and not k.startswith("alpha=10000")]
            k_best, v_best = max(cand, key=lambda kv: kv[1]["val_score"])   # first wins on ties
            san = wp.get("alpha=10000.0/scale=norm")
            g["readout"] = {"chosen": k_best.split("/")[0], "r": rn(v_best["transfer"]["ratio"]["mean"]),
                            "base": rn(ro["baseline_rotation"]["ratio"]["mean"]),
                            "sanity": rn(san["transfer"]["ratio"]["mean"]) if san else None}
        out.append(g)
    return out


def name_dyn():
    """Whole-name vs last-token key over training (run in progress). Read whatever is present at build time."""
    p = RUNS + "geom_deep/name_tokens_dynamics.json"
    if not os.path.exists(p): return None
    d = json.load(open(p)); out = {"expected": ["pythia-410m", "olmicro-275m"], "models": {},
                                   "done": {m: os.path.exists(RUNS + f"geom_deep/nametokens_{sh}.done") for m, sh in (("pythia-410m", "pythia"), ("olmicro-275m", "olm"))}}
    for m, steps in d.items():
        rows = []
        for v in sorted(steps.values(), key=lambda v: v["step"]):
            r = {"step": v["step"], "t": rn(v["tokens"] / 1e9)}
            for s in ("llama_exact", "llama_R"):
                x = v.get(s, {})
                if "last_key__patch_last" in x:
                    L, Wh = x["last_key__patch_last"]["all"], x["mean_key__patch_all"]["all"]
                    r[s] = {"last": ratio(L["ratio"]), "whole": ratio(Wh["ratio"]), "n": L.get("n_facts")}
                else:
                    r[s] = {"skipped": x.get("skipped", "missing")}
            rows.append(r)
        out["models"][m] = rows
    return out


def name_layers():
    """Whole-name vs last-token key at FIXED donor layers over training (geom_deep/name_tokens_dynamics_layers.json).
    rows: {step, t, L: {layer: {"llama": [last, whole, n] | None, "R": [...] | None, "self": [last, whole, n]}}}"""
    p = RUNS + "geom_deep/name_tokens_dynamics_layers.json"
    if not os.path.exists(p): return None
    d = json.load(open(p)); out = {"models": {}, "done": {}}
    for m, sh in (("pythia-410m", "pythia"), ("olmicro-275m", "olm")):
        out["done"][m] = os.path.exists(RUNS + f"geom_deep/nametokensL_{sh}.done")
        if m not in d: continue
        rows = []
        for v in sorted(d[m].values(), key=lambda v: v["step"]):
            r = {"step": v["step"], "t": rn(v["tokens"] / 1e9), "L": {}}
            for L, x in v.items():
                if not (L.startswith("L") and isinstance(x, dict)): continue
                def pick(sec, field):
                    y = x.get(sec, {})
                    if "last_key__patch_last" not in y: return None
                    a, b = y["last_key__patch_last"]["all"], y["mean_key__patch_all"]["all"]
                    return [rn(a[field]["mean"]), rn(b[field]["mean"]), a.get("n_facts")]
                r["L"][L] = {"llama": pick("llama_exact", "ratio"), "R": pick("llama_R", "ratio"), "self": pick("self", "self_top1_mm")}
            rows.append(r)
        out["models"][m] = rows
    return out


def collect():
    data = base_data()
    data["kl"] = keylayer()
    data["maps"] = maps()
    data["geom"] = geom()
    data["ndl"] = name_layers()
    # data["nd"] = name_dyn()   # whole-name dynamics: disabled until re-measured at fixed layers (argmax key layer confounded it)
    return data


def main():
    if "--from-runs" in sys.argv[1:]:
        js = json.dumps(collect(), separators=(",", ":"))
        open(DATA, "w").write(js)
    js = open(DATA).read().strip()
    tpl = open(os.path.join(HERE, "template.html")).read()
    assert tpl.count("/*DATA*/null") == 1
    html = tpl.replace("/*DATA*/null", js)
    open(os.path.join(HERE, "plato_key.html"), "w").write(html)
    print(len(js), "data bytes;", len(html), "page bytes")


if __name__ == "__main__":
    main()
