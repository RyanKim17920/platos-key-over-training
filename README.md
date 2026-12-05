# Plato's key over training

The fact "key" that different LLMs share ([Plato's key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key),
Hazy Research) forms early in pretraining, right as basic language ability switches on, and then stops growing.
Everything after that is each model refining its own version.

[![Hero animation](figures/post1_hero.gif)](figures/post1_hero.mp4)

We tracked it across the public checkpoints of Pythia-160M, Pythia-410M and OLMicro-275M, mapping each into its own
final checkpoint and into Llama-3.2-1B-Instruct. Full results and discussion: **[ryankim.me/blog/plato-key](https://ryankim.me/blog/plato-key/)**.

## Layout

```
plato/     library (facts, key capture and patching, Procrustes fit, swap evaluation)
scripts/   analyses; run_all.sh runs everything (GPU)
site/      source of the interactive charts
figures/   videos and the code that renders them
data/      all numbers used by the page and videos
```

## Reproduce

```
python site/build.py          # rebuild the interactive charts from data/
python figures/payload.py     # recompute every number in the videos
scripts/run_all.sh            # rerun the analyses from scratch (GPUs)
```

## Credits

Method: Hazy Research's [Plato's key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). Models: Pythia
(EleutherAI), OLMicro (AllenAI), Llama-3.2-1B-Instruct (Meta). Facts: LRE (Hernandez et al., 2023). LAMBADA evals:
EleutherAI's [pythia](https://github.com/EleutherAI/pythia) repo. Fonts: DM Sans and DM Serif Display (OFL).
