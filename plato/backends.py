"""Model backends: HF models at a given revision, plus custom-code OLMicro (Gated DeltaNet) models."""
import torch
from .lm import LM


def open_lm(spec, device="cuda"):
    """spec: 'hf:<repo>@<revision>' | '<hf name or path>'. Everything in fp32 (identity check is exact there)."""
    if spec.startswith("hf:") and "olmicro" in spec:  # custom-code hybrid (Gated DeltaNet) models: run via the cache-free plain path
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name, _, rev = spec[3:].partition("@")

        def _load(_):
            tok = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=True)
            m = AutoModelForCausalLM.from_pretrained(name, revision=rev, trust_remote_code=True, torch_dtype=torch.float32)
            return m, tok
        return LM(spec, device=device, loader=_load, blocks_fn=lambda m: m.model.layers)
    if spec.startswith("hf:"):  # hf:<repo>@<revision>
        name, _, rev = spec[3:].partition("@")
        return LM(name, dtype=torch.float32, device=device, revision=rev or None)
    return LM(spec, dtype=torch.float32, device=device)
