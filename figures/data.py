"""Single source of truth: replicate site/template.html derivations from the D blob (data/plato_key_data.json)."""
import json, math, re, statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
D = json.loads((REPO / "data" / "plato_key_data.json").read_text())
_tpl = (REPO / "site" / "template.html").read_text()
PILE_LOSS = json.loads(re.search(r"const PILE_LOSS = (\{.*?\});", _tpl).group(1))
MODELS = D["models"]
REF = "Llama-3.2-1B"

def mode_low(arr):
    c = {}
    for a in arr: c[a] = c.get(a, 0) + 1
    best, bc = None, -1
    for k in sorted(c):
        if c[k] > bc: bc, best = c[k], k
    return best

S = {}
for m in MODELS:
    rows = D["ss"][m]
    ts = sorted({r[0] for r in rows})
    key = []
    for t in ts:
        g = [r for r in rows if r[0] == t]
        emb = next(r for r in g if r[1] == -1)
        cand = [r for r in g if r[1] >= 0]
        best = cand[0]
        for b in cand[1:]:
            if b[3] > best[3]: best = b
        key.append(dict(t=t, layer=best[1], v=best[3] - emb[3]))
    modal = mode_low([k["layer"] for k in key])
    first = ts[0]
    czl = [r for r in D["czl"][m] if r[1] == modal]
    S[m] = dict(ts=ts, key=key, modal=modal, first=first,
                nL=max(r[1] for r in rows) + 1,
                ckaSelf=[(r[0], r[2]) for r in czl],
                self=[(r[0], r[1]) for r in D["sr"][m] if r[0] >= first - 1e-6 and r[1] is not None])

def tr_series(m, rf=REF): return [(r[0], r[1]) for r in D["tr"].get(rf, {}).get(m, [])]
def cr_series(m, rf=REF): return [(r[0], r[1]) for r in D["cr"].get(rf, {}).get(m, [])]

FIRSTS = [S[m]["first"] for m in MODELS]
MARK = (min(FIRSTS), max(FIRSTS))

def interp(arr, t):
    if not arr or t < arr[0][0] * 0.999 or t > arr[-1][0] * 1.001: return None
    for i, (ti, vi) in enumerate(arr):
        if abs(ti - t) < 1e-6: return vi
        if ti > t:
            (a_t, a_v), (b_t, b_v) = arr[i - 1], arr[i]
            return a_v + math.log(t / a_t) / math.log(b_t / a_t) * (b_v - a_v)
    return arr[-1][1]

def mean_series(per):
    lo = max(s[0][0] for s in per); hi = min(s[-1][0] for s in per)
    if lo > hi: return []
    grid = sorted({t for s in per for t, _ in s if lo * 0.999 <= t <= hi * 1.001})
    return [(t, statistics.fmean(interp(s, t) for s in per)) for t in grid]

SELF_MEAN = mean_series([S[m]["self"] for m in MODELS])
OTHER_MEAN = mean_series([tr_series(m) for m in MODELS])
CKA_SELF_MEAN = mean_series([S[m]["ckaSelf"] for m in MODELS])
CKA_OTHER_MEAN = mean_series([cr_series(m) for m in MODELS])

def map_pairs():
    out = []
    for p in D["maps"]["pairs"]:
        src = p.get("allv") or p["best"]
        bk, bv = None, -1e9
        for k, v in src.items():
            r = v["r"] if isinstance(v, dict) else v
            if r > bv: bk, bv = k, r
        out.append(dict(label=p["label"], kind=p.get("kind"), base=p["base"]["r"], best=bv,
                        best_key=bk, best_name=D["maps"].get("vlabel", {}).get(bk, bk),
                        nvar=len(src), n=p["base"].get("n")))
    return out

def geom_rows():
    return [dict(label=g["label"], last=g["last"]["r"], whole=g["whole"]["r"])
            for g in D["geom"] if "step 4000" not in g["label"]]

def fmt_t(t):
    if t < 1: return f"{t:.2f}".rstrip("0").rstrip(".") + "B"
    if t < 10: return f"{t:.1f}B"
    return f"{t:,.0f}B"
