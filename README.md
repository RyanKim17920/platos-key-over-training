# Plato's key over training

**TL;DR.** The fact "key" that different LLMs share forms early in pretraining, right as basic language ability
switches on, and then stops growing. Everything after that is each model refining its own private version.

[![Hero animation](figures/post1_hero.gif)](figures/post1_hero.mp4)

**Background.** Hazy Research's [Plato's key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) shows that
the hidden state a model builds at a subject's last token ("Pizza" in "Pizza originates from") can be mapped into
another model with a rotation plus a global scale, patched over a different subject ("Sushi originates from"), and the
other model then gives the donor's answer ("Italy").

**What we did.** We ran that test at every public pretraining checkpoint of Pythia-160M, Pythia-410M and OLMicro-275M,
mapping each checkpoint into (a) its own final checkpoint and (b) Llama-3.2-1B-Instruct, on about 9.6k facts from LRE.

Videos: [hero](figures/post1_hero.mp4) · [one-way transfer](figures/post2_oneway.mp4) ·
[mapping fixes](figures/post3_maps.mp4) · [full story](figures/full_story.mp4).
Write-up page: [`site/plato_key.html`](site/plato_key.html) (open it locally).

## Results

- **The key appears with language ability.** The first measurable key is at 8.4B tokens in Pythia (2.6B in OLMicro,
  its first checkpoint). Between 1B and 8.4B tokens, Pythia's LAMBADA accuracy goes from 0% to 25%, 94% of its Pile-loss
  drop is done, and its CKA to Llama (no rotation fitted) rises from 0.35 to 0.47.
- **Then the shared part stalls.** From 8.4B to 268B tokens, transfer into Llama stays between 0.37 and 0.56 and ends
  at 0.54. Transfer into the model's own final checkpoint rises from 0.58 to 0.91.
- **Transfer is one-way.** On the same facts, Llama → small transfers 0.87–1.00, but small → Llama transfers only
  0.48–0.69.
- **Better maps don't recover the rest.** We tried 18 map variants in 4 families, plus averaging every subject token
  instead of using only the last one. None adds more than +0.14 into Llama.

**Transfer ratio** = (swap success with the mapped donor key − mean-key control) / (swap success with the recipient's
own key − mean-key control). 1.0 means the transferred key works as well as the recipient's own key; 0.0 means no
better than swapping in the average key.

**Scope of the numbers.** LAMBADA, Pile loss and CKA are means over Pythia-160M and Pythia-410M; LAMBADA comes from
EleutherAI's evals, and the Pile loss from EleutherAI's public W&B project (`eleutherai/pythia-extra-seeds`). The transfer curves in the hero figure are means over
all three models on 8.4B–268B, where all three have data. The one-way and map results are per model, at final
checkpoints.

## Caveats

Small models only (160M–410M donors, a 1B recipient), and the evidence is about timing only: the key appearing at the
same time as language ability does not show that one causes the other.

## Future work

- Do keys transfer across languages?
- When does the key align with vision models?
- Does the stall hold at scale on fact-dense, curated pretraining data?

## Layout

```
plato/      library: LRE facts, model wrapper (key capture and patching), Procrustes fit, swap evaluation
scripts/    dynamics_hf.py (per-checkpoint recall, swap, CKA, transfer), map_sweep.py, geom_deep.py,
            export_dashboard.py, run_all.sh (the full pipeline)
site/       template.html + build.py -> plato_key.html (the write-up page)
figures/    payload.py (every number in the videos), stage.html + capture.py + encode.py + stitch.py (render),
            make_thread.py -> thread_final.md, the four mp4s
data/       plato_key_data.json (all page data), pythia_lambada.json, pythia_oneway.json
```

## Reproduce

From the shipped data (no GPU):

```
python site/build.py              # data/plato_key_data.json -> site/plato_key.html
python figures/payload.py         # -> figures/payload.json + a table of every number with its derivation
python figures/make_thread.py     # -> figures/thread_final.md
```

Render the videos (needs `pip install -e ".[figures]"` and `playwright install chromium`), from `figures/`:

```
python capture.py video 30 26.8 video:hero   | python encode.py post1_hero.mp4   30 1600 900
python capture.py video 30 11.7 video:oneway | python encode.py post2_oneway.mp4 30 1600 900
python capture.py video 30 17.4 video:maps   | python encode.py post3_maps.mp4   30 1600 900
python stitch.py                  # -> full_story.mp4
```

Everything from scratch (GPUs; about one GPU per `dynamics_hf.py` run): `pip install -e ".[olmicro,site]"`, then
`scripts/run_all.sh`. It clones the [LRE relations data](https://github.com/evandez/relations), runs every analysis
into `$PLATO_ROOT` (default `./work`), and rebuilds `data/plato_key_data.json` and the page.

## Credits

- The method and the question come from Hazy Research's
  [Plato's key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
- Models: [Pythia](https://github.com/EleutherAI/pythia) (EleutherAI), OLMicro (AllenAI), Llama-3.2-1B-Instruct (Meta).
  Facts: LRE (Hernandez et al., 2023).
- LAMBADA accuracies in `data/pythia_lambada.json` are taken from the per-checkpoint zero-shot evals in EleutherAI's
  [pythia](https://github.com/EleutherAI/pythia) repository.
- Fonts in `figures/fonts/`: DM Sans and DM Serif Display, SIL Open Font License 1.1 (licence files included).
