"""Model wrapper: batched greedy generation, key extraction, key patching."""
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer


def find_layers(model):
    best = None
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and (best is None or len(m) > len(best[1])):
            best = (n, m)
    return best[1]


def last_subject_token(tok, fact):
    enc = tok(fact.prompt, return_offsets_mapping=True)
    idx = None
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e > s and s < fact.sub_end and e > fact.sub_start:
            idx = i
    return enc["input_ids"], idx


class LM:
    def __init__(self, name, dtype=None, device="cuda", loader=None, blocks_fn=None, d=None, revision=None):
        """HF backend by default. Pluggable backend: loader(path)->(model, tokenizer); model(input_ids[B,T])
        -> logits [B,T,V] (or obj with .logits), causal; blocks_fn(model)->ModuleList of per-block modules
        (default model.blocks). Tokenizer needs __call__(text, return_offsets_mapping=True)['input_ids'|
        'offset_mapping'] and batch_decode/decode. See README."""
        import os
        dtype = dtype or {"fp32": torch.float32, "bf16": torch.bfloat16}[os.environ.get("PLATO_DTYPE", "bf16")]
        self.name = name
        self.device = device
        self.plain = loader is not None
        if self.plain:
            self.model, self.tok = loader(name)
            self.model = self.model.to(device).eval()
            self.layers = blocks_fn(self.model) if blocks_fn else self.model.blocks
            self.d = d or getattr(self.model, "d_model", None) or self.model.config.hidden_size
        else:
            try:
                self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
            except Exception:
                self.tok = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, revision=revision).to(device).eval()
            self.layers = find_layers(self.model)
            self.d = self.model.config.get_text_config().hidden_size
        self.L = len(self.layers)
        self.pad = self.tok.pad_token_id if getattr(self.tok, "pad_token_id", None) is not None else (getattr(self.tok, "eos_token_id", None) or 0)

    def prep(self, facts):
        """-> list of (ids, last_subject_idx); drops nothing (idx None flagged)."""
        return [last_subject_token(self.tok, f) for f in facts]

    def answer_first_tok(self, f):
        p = self.tok(f.prompt)["input_ids"]
        full = self.tok(f.prompt + " " + f.answer)["input_ids"]
        if len(full) > len(p) and full[:len(p)] == p:
            return full[len(p)]
        return self.tok(" " + f.answer)["input_ids"][0]

    def _batch(self, seqs):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.pad, dtype=torch.long)
        m = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, T - len(s):] = torch.tensor(s)
            m[i, T - len(s):] = 1
        pos = (m.cumsum(1) - 1).clamp(min=0)
        return ids.to(self.device), m.to(self.device), pos.to(self.device), T

    @torch.no_grad()
    def capture(self, items, layers, bs=64):
        """items: [(ids, idx)] -> float32 array [n, len(layers), d] of block outputs at idx."""
        out = np.zeros((len(items), len(layers), self.d), dtype=np.float32)
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        for b in range(0, len(order), bs):
            sel = order[b:b + bs]
            if self.plain:
                ids, lens = self._batch_right([items[i][0] for i in sel], 0)
                m = pos = None
                idxs = torch.tensor([items[i][1] for i in sel], device=self.device)
            else:
                ids, m, pos, T = self._batch([items[i][0] for i in sel])
                idxs = torch.tensor([T - len(items[i][0]) + items[i][1] for i in sel], device=self.device)
            ar = torch.arange(len(sel), device=self.device)
            store = {}
            hs = []
            for li in layers:
                hs.append(self._reg_capture(li, store, ar, idxs))
            try:
                if self.plain:
                    self.model(ids)
                else:
                    self.model(input_ids=ids, attention_mask=m, position_ids=pos, use_cache=False)
            finally:
                for h in hs: h.remove()
            for j, li in enumerate(layers):
                out[sel, j] = store[li].numpy()
        return out

    # layer == -1 means the embedding output (input of block 0): hooked with a forward PRE-hook on block 0.
    def _reg_capture(self, li, store, ar, idxs):
        if li == -1:
            def pre(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                store[-1] = h[ar, idxs].float().cpu()
            return self.layers[0].register_forward_pre_hook(pre, with_kwargs=True)

        def hook(mod, inp, outp):
            h = outp[0] if isinstance(outp, tuple) else outp
            store[li] = h[ar, idxs].float().cpu()
        return self.layers[li].register_forward_hook(hook)

    def _reg_patch(self, layer, ar, idxs, vec, prefill_only):
        """Overwrite the state at (row, idxs[row]) with vec during the prompt pass. HF/KV-cache decode: only forwards
        with seq_len>1 are patched (prefill); cache-free plain decode re-applies at the same absolute position."""
        if layer == -1:
            def pre(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                if prefill_only and h.shape[1] <= 1:
                    return None
                h = h.clone()
                h[ar, idxs] = vec.to(h.dtype)
                if args:
                    return (h,) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs); kwargs["hidden_states"] = h
                return args, kwargs
            return self.layers[0].register_forward_pre_hook(pre, with_kwargs=True)

        def hook(mod, inp, outp):
            t = outp[0] if isinstance(outp, tuple) else outp
            if prefill_only and t.shape[1] <= 1:
                return None
            t = t.clone()
            t[ar, idxs] = vec.to(t.dtype)
            return (t,) + tuple(outp[1:]) if isinstance(outp, tuple) else t
        return self.layers[layer].register_forward_hook(hook)

    def _batch_right(self, seqs, extra):
        T = max(len(s) for s in seqs) + extra
        ids = torch.full((len(seqs), T), self.pad, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        return ids.to(self.device), torch.tensor([len(s) for s in seqs], device=self.device)

    @torch.no_grad()
    def _gen_plain(self, items, sel, patch_layer, patch_vecs, max_new, want, texts, lp, top1):
        """Cache-free greedy decode for plain causal models (right-padded; no attention mask needed).
        The patch is re-applied at the same absolute position on every forward (equivalent to prefill-only)."""
        ids, lens = self._batch_right([items[i][0] for i in sel], max_new)
        ar = torch.arange(len(sel), device=self.device)
        start = lens.clone()
        h = None
        if patch_layer is not None:
            idxs = torch.tensor([items[i][1] for i in sel], device=self.device)
            vec = torch.as_tensor(np.asarray(patch_vecs)[sel], device=self.device)
            h = self._reg_patch(patch_layer, ar, idxs, vec, prefill_only=False)
        try:
            for step in range(max_new):
                o = self.model(ids)
                lg = (o.logits if hasattr(o, "logits") else o)[ar, lens - 1].float()
                if step == 0 and want is not None:
                    l = torch.log_softmax(lg, -1).cpu()
                    for k, i in enumerate(sel):
                        lp[i] = l[k, want[i]].item(); top1[i] = int(l[k].argmax()) == want[i]
                        self.last_rank[i] = int((l[k] > l[k, want[i]]).sum())
                ids[ar, lens] = lg.argmax(-1)
                lens = lens + 1
        finally:
            if h: h.remove()
        for k, i in enumerate(sel):
            texts[i] = self.tok.decode(ids[k, start[k]:lens[k]].tolist())

    @torch.no_grad()
    def generate(self, items, patch_layer=None, patch_vecs=None, max_new=8, bs=64, want_first_logp=None):
        """Greedy continuation. If patch_layer given, overwrite block-output at idx during prefill with
        patch_vecs[i] (float array [n,d]). Returns (texts, first_logprobs[n,V]-selected if want_first_logp
        = list of token ids else None)."""
        n = len(items)
        self.last_rank = np.zeros(n, dtype=np.int64)  # rank of the wanted first token (0 = argmax), if want_first_logp
        texts = [None] * n
        lp = np.zeros(n, dtype=np.float32) if want_first_logp is not None else None
        top1 = np.zeros(n, dtype=bool) if want_first_logp is not None else None
        order = sorted(range(n), key=lambda i: len(items[i][0]))
        for b in range(0, n, bs):
            sel = order[b:b + bs]
            if self.plain:
                self._gen_plain(items, sel, patch_layer, patch_vecs, max_new, want_first_logp, texts, lp, top1)
                continue
            ids, m, pos, T = self._batch([items[i][0] for i in sel])
            h = None
            if patch_layer is not None:
                idxs = torch.tensor([T - len(items[i][0]) + items[i][1] for i in sel], device=self.device)
                ar = torch.arange(len(sel), device=self.device)
                vec = torch.as_tensor(np.asarray(patch_vecs)[sel], device=self.device)

                h = self._reg_patch(patch_layer, ar, idxs, vec, prefill_only=True)
            try:
                g = self.model.generate(input_ids=ids, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                                        pad_token_id=self.pad, output_scores=want_first_logp is not None,
                                        return_dict_in_generate=True)
            finally:
                if h: h.remove()
            dec = self.tok.batch_decode(g.sequences[:, T:], skip_special_tokens=True)
            for k, i in enumerate(sel):
                texts[i] = dec[k]
            if want_first_logp is not None:
                sc = torch.log_softmax(g.scores[0].float(), -1).cpu()
                for k, i in enumerate(sel):
                    lp[i] = sc[k, want_first_logp[i]].item()
                    top1[i] = int(sc[k].argmax()) == want_first_logp[i]
                    self.last_rank[i] = int((sc[k] > sc[k, want_first_logp[i]]).sum())
        return texts, lp, top1


def _lm_patch_hook(ar, idxs, vec, always=True):
    def hook(mod, inp, outp):
        t = outp[0] if isinstance(outp, tuple) else outp
        t = t.clone()
        t[ar, idxs] = vec.to(t.dtype)
        return (t,) + tuple(outp[1:]) if isinstance(outp, tuple) else t
    return hook


def norm(s):
    return " ".join(s.lower().split())


def starts_with_answer(text, ans):
    return norm(text).startswith(norm(ans))
