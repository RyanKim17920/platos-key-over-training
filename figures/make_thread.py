"""v3 thread_final.md (4 posts). Every number comes from payload.py (computed from D / EleutherAI evals)."""
from pathlib import Path
from payload import NUM, T, payload as P
HERE = Path(__file__).parent
n = lambda k: NUM[k][0]
def rng(k1, k2):
    a, b = sorted([NUM[k1][0], NUM[k2][0]], key=lambda s: float(s.rstrip('%B+')))
    return a if a == b else f"{a}–{b}"
L1, L4 = "Pythia-160M", "Pythia-410M"
lam1 = P["lambada"][L1]
tB = max(t for t, a in lam1 if t < P["pythia_first"]); tC = min(t for t, a in lam1 if t > P["pythia_first"])
first = f"{NUM['first_lo'][1]:.1f}–{n('first_hi')}"
ck0 = rng(f"ckaP_{L1}_1.07B", f"ckaP_{L4}_1.07B"); ck1 = rng(f"ckaP_{L1}_8.39B", f"ckaP_{L4}_8.39B")
l63 = f"{NUM[f'lam_{L1}_6.29B'][1]:.0f}–{NUM[f'lam_{L4}_6.29B'][1]:.0f}%"
mp = P["maps"]; g = {x["label"]: x for x in P["geom"]}
lay = "layers " + ", ".join(f"{n('layer_' + m)}/{n('nL_' + m)}" for m in ["Pythia-160M", "Pythia-410M", "OLMicro-275M"])

posts = [
 ("`post1_hero.mp4` · Quote-tweet Hazy Research's Plato's key post",
  "Is Plato's key just the shared semantics of English?\n\nWe tracked it through pretraining. The shared key appears right as models learn basic language, then stops growing; everything after is model-specific. That fits the idea, though runs this small can't settle it.",
  f"Animation. It opens on the claim \"Plato's key forms as language ability switches on, then stalls.\" A three-step method follows. Extract: the donor model's hidden state at \"Pizza\" in \"Pizza originates from\" is highlighted. Map: a rotation and scale aligns the donor's point cloud with the recipient's. Swap: the mapped state is patched over \"Sushi\" in \"Sushi originates from\", and the recipient's answer changes from Japan to Italy. Then a 2-by-2 figure on one shared log training-token axis, swept by a playhead in three stages (to 1B, to {n('pythia_first')}, to 300B). Top left: Pythia LAMBADA zero-shot accuracy (mean of 160M and 410M), 0% through {n('lam_Pythia-160M_last_zero')} and {n('lam_mean_6.29B')} by the first key. Top right: Pile training loss (mean of Pythia-160M and 410M), {n('loss_mean_done')} of the mean curve's drop done by the first key. Bottom left: CKA to Llama-3.2-1B with no rotation fitted (mean of Pythia-160M and 410M), {n('cka_mean_1.07B')} at 1B to {n('cka_mean_8.39B')} at {n('pythia_first')}, labelled \"before 1B: flat\". A dashed first-key line at {n('pythia_first')} drops through all four panels, labelled \"first measurable key, 8.4B in Pythia\" (the earliest checkpoint with enough recalled facts to measure a key); a grey band starting at {n('first_lo')} marks where OLMicro's first key appears. Bottom right: transfer ratio, mean of Pythia-160M, Pythia-410M and OLMicro-275M from {n('hero_t0')} to {n('hero_t1')} (where all three have data): into Llama (blue) it stays between {n('hero_other_min')} and {n('hero_other_max')}, ending at {n('hero_other1')} (\"shared part stalls\"); into the model's own final checkpoint (red) it rises from {n('hero_self0')} to {n('hero_self1')} (\"own key keeps climbing\"). A dashed line at 1.0 marks the recipient's own key."),
 ("`post2_oneway.mp4`",
  f"Sharing is one-way. On the same facts, Llama → small transfers {n('ow_rev_lo')}–{n('ow_rev_hi')} vs small → Llama {n('ow_fwd_lo')}–{n('ow_fwd_hi')} (1.0 = as good as the recipient's own key).",
  "Animation. Dot chart of transfer ratio with the base rotation, in both directions for each small model, each model separately at its final checkpoint on the same facts (no averaging across models); a dashed line at 1.0 marks the recipient's own key. " + "; ".join(f"{o['short']}: to Llama {o['fwd']:.2f}, Llama to {o['short']} {o['rev']:.2f}" for o in P["oneway"]) + "."),
 ("`post3_maps.mp4`",
  f"Better maps don't recover the rest. We tried {len(P['families'])} kinds of fixes, from richer maps (ridge, MLP) to better keys (averaging every subject token). Into Llama, the best adds at most {n('fam_max_into_llama')}, so the missing part isn't just a mapping problem.",
  "Animation. A table of five kinds of fixes (rows) against the four model pairs (columns), each pair separately at final checkpoints; each cell shows the family's best variant's change in transfer ratio versus the base rotation, blue for better, red for worse, bold where bootstrap-significant. Base ratios on top: " + "; ".join(f"{p['label'].replace(' → ', ' to ')} {p['base']:.2f}" for p in P["maps_full"]["pairs"]) + ". " + " ".join(f"{f['name']} ({f['expl']}): " + ", ".join("no data" if c is None else f"{c['d']:+.2f}" for c in f["cells"]) + "." for f in P["families"]) + f" The averaging row is measured against its own last-token baseline rather than the map-sweep base. Into Llama nothing adds more than {n('fam_max_into_llama')}; the best cell in each column is outlined."),
 ("no image · Only post with a link",
  "Caveats: small models, timing evidence only. Next: do keys cross languages, when does the key align with vision models, and does it hold at scale on fact-dense curated data?\n\nPythia-160M/410M + OLMicro-275M, ~9.6k facts, into Llama-3.2-1B. Write-up: [link]",
  None),
]
out = ["# X thread (ready to paste), v3: 4 posts, 1600x900 media",
       "Numbers come from `payload.py` (the `D` blob in plato_key.html plus EleutherAI evals and W&B loss). Post 3 groups all 18 mapping variants plus subject averaging into 5 kinds of fixes. No hero still.", ""]
for i, (att, body, alt) in enumerate(posts, 1):
    L = len(body.replace("[link]", "x" * 23))
    assert L <= 280, (i, L)
    out += ["---", "", f"**{i}/{len(posts)}** · attach {att}  ({L}/280)", "", body, ""]
    if alt: out += [f"> Alt text: {alt}", ""]
(HERE / "thread_final.md").write_text("\n".join(out))
for i, (_, b, _) in enumerate(posts, 1): print(f"post {i}: {len(b.replace('[link]', 'x'*23))} chars")
print(f"\n{'key':32s} {'shown':>8s} {'value':>10s}  expression")
for k, s, v, e in T: print(f"{k:32s} {s:>8s} {v:10.4f}  {e}")
