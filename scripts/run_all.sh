#!/bin/bash
# Full pipeline that produced data/plato_key_data.json. Each dynamics_hf.py call needs one GPU and is resumable
# per revision. Outputs go to $PLATO_ROOT (default: <repo>/work). Run the OLMicro steps in an environment with
# flash-linear-attention installed (pip install -e ".[olmicro]").
set -euo pipefail
cd "$(dirname "$0")/.."
export PLATO_FAST_SVD=1                       # fp32 gesvdj Procrustes (what the reported runs used)
R=${PLATO_ROOT:-work}/runs
[ -d "${PLATO_ROOT:-work}/relations" ] || git clone https://github.com/evandez/relations "${PLATO_ROOT:-work}/relations"

P160=step0,step64,step256,step512,step1000,step2000,step4000,step5000,step6000,step7000,step8000,step10000,step12000,step14000,step16000,step32000,step48000,step64000,step96000,step128000,step143000
P410=step0,step64,step256,step512,step1000,step2000,step4000,step8000,step16000,step32000,step48000,step64000,step96000,step128000,step143000
OLM=stage1-step0000000,stage1-step0001000,stage1-step0002000,stage1-step0003000,stage1-step0004000,stage1-step0005000,stage1-step0008000,stage1-step0011000,stage1-step0015000,stage1-step0021000,stage1-step0030000,stage1-step0042000,stage1-step0058000,stage1-step0082000,stage1-step0115000,stage1-step0161186,stage2-step0038147,main

dyn() { python -u scripts/dynamics_hf.py "$@"; }
# 1. recall, own-key swap, transfer to/from the reference models, per checkpoint
dyn --hf EleutherAI/pythia-160m --name pythia-160m --revisions $P160 --refs smol,qwen,llama --a-min-step 4000 --out-root $R/dynamics_pythia
dyn --hf EleutherAI/pythia-410m --name pythia-410m --revisions $P410 --refs smol,qwen,llama --out-root $R/dynamics_pythia
dyn --hf allenai/olmicro-275m-base --name olmicro-275m --revisions $OLM --refs smol,qwen,llama --out-root $R/dynamics_olmicro
# 2. CKA of each checkpoint's keys to the reference models, and self-rotation (checkpoint -> own final checkpoint)
for m in "EleutherAI/pythia-160m pythia-160m $P160 dynamics_pythia" "EleutherAI/pythia-410m pythia-410m $P410 dynamics_pythia" \
         "allenai/olmicro-275m-base olmicro-275m $OLM dynamics_olmicro"; do
  set -- $m
  dyn --hf $1 --name ${2}_ckaref --revisions $3 --cka-refs-only --refs smol,qwen,llama --out-root $R/$4
  dyn --hf $1 --name ${2}_selfrot --revisions $3 --self-rotation-only --partner-min 150 --out-root $R/$4
done
# 3. map variants and geometry at final checkpoints
python -u scripts/map_sweep.py --pairs p410_s143000__llama,p160_s143000__llama,p410_s4000__llama,olm275_main__llama,llama__olm275_main
python -u scripts/geom_deep.py --pairs p410_s143000__llama,p410_s4000__llama,p410_s4000__p410_s143000,olm275_main__llama,llama__olm275_main
python -u scripts/geom_deep.py --name-tokens --nt-model pythia-410m --nt-layers 5,14,23 --nt-suffix _layers
python -u scripts/geom_deep.py --name-tokens --nt-model olmicro-275m --nt-layers 2,5,8 --nt-suffix _layers
# 4. tidy CSVs -> data blob -> page
python scripts/export_dashboard.py
python site/build.py --from-runs
