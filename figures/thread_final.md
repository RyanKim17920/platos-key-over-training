# X thread (ready to paste), v3: 4 posts, 1600x900 media
Numbers come from `payload.py` (the `D` blob in plato_key.html plus EleutherAI evals and W&B loss). Post 3 groups all 18 mapping variants plus subject averaging into 5 kinds of fixes. No hero still.

---

**1/4** · attach `post1_hero.mp4` · Quote-tweet Hazy Research's Plato's key post  (265/280)

Is Plato's key just the shared semantics of English?

We tracked it through pretraining. The shared key appears right as models learn basic language, then stops growing; everything after is model-specific. That fits the idea, though runs this small can't settle it.

> Alt text: Animation. It opens on the claim "Plato's key forms as language ability switches on, then stalls." A three-step method follows. Extract: the donor model's hidden state at "Pizza" in "Pizza originates from" is highlighted. Map: a rotation and scale aligns the donor's point cloud with the recipient's. Swap: the mapped state is patched over "Sushi" in "Sushi originates from", and the recipient's answer changes from Japan to Italy. Then a 2-by-2 figure on one shared log training-token axis, swept by a playhead in three stages (to 1B, to 8.4B, to 300B). Top left: Pythia LAMBADA zero-shot accuracy (mean of 160M and 410M), 0% through 1.07B and 25% by the first key. Top right: Pile training loss (mean of Pythia-160M and 410M), 94% of the mean curve's drop done by the first key. Bottom left: CKA to Llama-3.2-1B with no rotation fitted (mean of Pythia-160M and 410M), 0.35 at 1B to 0.47 at 8.4B, labelled "before 1B: flat". A dashed first-key line at 8.4B drops through all four panels, labelled "first measurable key, 8.4B in Pythia" (the earliest checkpoint with enough recalled facts to measure a key); a grey band starting at 2.6B marks where OLMicro's first key appears. Bottom right: transfer ratio, mean of Pythia-160M, Pythia-410M and OLMicro-275M from 8.4B to 268B (where all three have data): into Llama (blue) it stays between 0.37 and 0.56, ending at 0.54 ("shared part stalls"); into the model's own final checkpoint (red) it rises from 0.58 to 0.91 ("own key keeps climbing"). A dashed line at 1.0 marks the recipient's own key.

---

**2/4** · attach `post2_oneway.mp4`  (143/280)

Sharing is one-way. On the same facts, Llama → small transfers 0.87–1.00 vs small → Llama 0.48–0.69 (1.0 = as good as the recipient's own key).

> Alt text: Animation. Dot chart of transfer ratio with the base rotation, in both directions for each small model, each model separately at its final checkpoint on the same facts (no averaging across models); a dashed line at 1.0 marks the recipient's own key. Pythia-160M: to Llama 0.48, Llama to Pythia-160M 0.98; Pythia-410M: to Llama 0.64, Llama to Pythia-410M 0.87; OLMicro: to Llama 0.69, Llama to OLMicro 1.00.

---

**3/4** · attach `post3_maps.mp4`  (231/280)

Better maps don't recover the rest. We tried 5 kinds of fixes, from richer maps (ridge, MLP) to better keys (averaging every subject token). Into Llama, the best adds at most +0.14, so the missing part isn't just a mapping problem.

> Alt text: Animation. A table of five kinds of fixes (rows) against the four model pairs (columns), each pair separately at final checkpoints; each cell shows the family's best variant's change in transfer ratio versus the base rotation, blue for better, red for worse, bold where bootstrap-significant. Base ratios on top: Pythia-160M to Llama 0.48; Pythia-410M to Llama 0.64; OLMicro to Llama 0.69; Llama to OLMicro 1.00. Richer maps (fit more than a rotation): +0.14, +0.08, +0.10, -0.05. Scale & shift fixes (correct size and offset, keep the rotation): +0.13, +0.03, +0.02, +0.12. Outlier handling (tame the few huge dimensions): +0.03, +0.03, +0.03, +0.13. More specific maps (separate map per relation, token or layer): +0.04, +0.02, +0.01, -0.01. Better key (average every subject token, not just the last): no data, +0.01, +0.12, +0.19. The averaging row is measured against its own last-token baseline rather than the map-sweep base. Into Llama nothing adds more than +0.14; the best cell in each column is outlined.

---

**4/4** · attach no image · Only post with a link  (273/280)

Caveats: small models, timing evidence only. Next: do keys cross languages, when does the key align with vision models, and does it hold at scale on fact-dense curated data?

Pythia-160M/410M + OLMicro-275M, ~9.6k facts, into Llama-3.2-1B. Write-up: [link]
