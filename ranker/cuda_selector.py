"""Offline Japanese GPT-2 rescoring. Imported only by the CUDA worker."""

from .parallel import search_depth, split_choice
from .repairs import hints
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import threading
import time
import unicodedata
from sudachipy import Dictionary
from threading import Lock
import numpy as np
import sentencepiece as spm
from safetensors import safe_open
import torch
import torch.nn.functional as F

OOV_CJK_PENALTY = 6.0
OOV_SYMBOL_PENALTY = 12.0


class _SentencePieceAdapter:
    """Zero-transformers SentencePiece tokenizer matching legacy T5Tokenizer."""

    def __init__(self, directory: Path):
        self.sp_model = spm.SentencePieceProcessor(
            model_file=str(directory / "spiece.model")
        )
        special_path = directory / "special_tokens_map.json"
        specials = {}
        if special_path.is_file():
            raw = json.loads(special_path.read_text(encoding="utf8"))
            for token in raw.values():
                if isinstance(token, str) and token:
                    tid = self.sp_model.piece_to_id(token)
                    if tid >= 0:
                        specials[token] = tid
        self._specials = specials
        if specials:
            ordered = sorted(specials, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")")
        else:
            self._special_re = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        if self._special_re is None or not any(tok in text for tok in self._specials):
            return self.sp_model.encode(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            tid = self._specials.get(part)
            if tid is not None:
                out.append(tid)
            else:
                out.extend(self.sp_model.encode(part))
        return out


@lru_cache(maxsize=8192)
def _encode_tokens_cached(s):
    sp = getattr(tok, "sp_model", None)
    if sp is not None:
        return tuple(
            sp.encode(s)
            if "<" not in s and "[" not in s
            else tok.encode(s, add_special_tokens=False)
        )
    fast = getattr(tok, "_tokenizer", None)
    if fast is not None:
        return tuple(fast.encode(s, add_special_tokens=False).ids)
    return tuple(tok.encode(s, add_special_tokens=False))


def _encode_tokens(s):
    return list(_encode_tokens_cached(s))


def oov_surprisal(text, include_cjk=True, sp_model=None):
    """Compensate missing OOV surprisal for SentencePiece <unk> (ID=0).

    Symbols, emoji, astral characters, and non-CJK OOVs are always penalized;
    CJK OOVs are penalized in standard NLL scoring while short-context PMI
    preserves rare literary kanji.
    """
    sp = sp_model if sp_model is not None else getattr(globals().get("tok"), "sp_model", None)
    if sp is None or not text or "<" in text or "[" in text:
        return 0.0
    if 0 not in sp.encode(text):
        return 0.0
    pen = 0.0
    for ch in text:
        if ch.isspace():
            continue
        if 0 in sp.encode(ch):
            cp = ord(ch)
            cat = unicodedata.category(ch)
            if cp > 0xFFFF or cat.startswith(("S", "C", "P")) or not (0x4E00 <= cp <= 0x9FFF):
                pen += OOV_SYMBOL_PENALTY
            elif include_cjk:
                pen += OOV_CJK_PENALTY
    return pen


@lru_cache(maxsize=4096)
def _cached_oov_surprisal(text, include_cjk):
    return oov_surprisal(text, include_cjk=include_cjk)


@lru_cache(maxsize=1024)
def _short_prompts(ctx):
    prompts = [ctx]
    tokens = an.tokenize(ctx) if ctx.strip() else None
    genitive = (
        tokens
        and len(tokens) >= 2
        and len(ctx) >= 3
        and tokens[-1].surface() == "の"
        and tokens[-1].part_of_speech()[0] == "助詞"
    )
    noun = ctx[:-1] if genitive else ctx
    if tokens and tokens[-2 if genitive else -1].part_of_speech()[0] == "名詞":
        prompts += [noun + "といえば、", noun + "に関連する言葉は「"]
        if not genitive:
            prompts.append(noun + "の")
    return tuple(prompts)


class _FastGPT2:
    """Direct FP16 GPT-2 forward with fused tanh-GELU and shared-prefix KV cache."""

    def __init__(self, cfg, tensors):
        self.n_layer = int(cfg["n_layer"])
        self.n_head = int(cfg["n_head"])
        self.n_embd = int(cfg["n_embd"])
        self.head_dim = self.n_embd // self.n_head
        self.eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        self.vocab_size = int(cfg["vocab_size"])
        self.max_pos = int(cfg.get("n_positions", 1024)) - 1
        self.wte = tensors["transformer.wte.weight"]
        self.wpe = tensors["transformer.wpe.weight"]
        self.ln_f_w = tensors["transformer.ln_f.weight"]
        self.ln_f_b = tensors["transformer.ln_f.bias"]
        self.lm_w = tensors.get("lm_head.weight", self.wte)
        layers = []
        for i in range(self.n_layer):
            p = f"transformer.h.{i}."
            layers.append(
                (
                    tensors[p + "ln_1.weight"],
                    tensors[p + "ln_1.bias"],
                    tensors[p + "attn.c_attn.weight"].t().contiguous(),
                    tensors[p + "attn.c_attn.bias"],
                    tensors[p + "attn.c_proj.weight"].t().contiguous(),
                    tensors[p + "attn.c_proj.bias"],
                    tensors[p + "ln_2.weight"],
                    tensors[p + "ln_2.bias"],
                    tensors[p + "mlp.c_fc.weight"].t().contiguous(),
                    tensors[p + "mlp.c_fc.bias"],
                    tensors[p + "mlp.c_proj.weight"].t().contiguous(),
                    tensors[p + "mlp.c_proj.bias"],
                )
            )
        self.layers = tuple(layers)

    @classmethod
    def from_safetensors(cls, directory: Path, cfg: dict):
        tensors = {}
        with safe_open(str(directory / "model.safetensors"), framework="pt", device="cuda") as f:
            for key in f.keys():
                if key.endswith((".attn.bias", ".attn.masked_bias")):
                    continue
                tensors[key] = f.get_tensor(key).to(dtype=torch.float16)
        return cls(cfg, tensors)

    def forward_direct(self, x):
        B, L = x.shape
        T = L - 1
        inp = x[:, :-1].clamp_min(0)
        h = F.embedding(inp, self.wte) + self.wpe[:T]
        for (
            ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b,
            ln2_w, ln2_b, fc_w, fc_b, mproj_w, mproj_b,
        ) in self.layers:
            u = F.layer_norm(h, (self.n_embd,), ln1_w, ln1_b, self.eps)
            qkv = F.linear(u, qkv_w, qkv_b).view(B, T, 3, self.n_head, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            a = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            h = h + F.linear(a.transpose(1, 2).reshape(B, T, self.n_embd), proj_w, proj_b)
            u = F.layer_norm(h, (self.n_embd,), ln2_w, ln2_b, self.eps)
            h = h + F.linear(F.gelu(F.linear(u, fc_w, fc_b), approximate="tanh"), mproj_w, mproj_b)
        h = F.layer_norm(h, (self.n_embd,), self.ln_f_w, self.ln_f_b, self.eps)
        logits = F.linear(h, self.lm_w)
        target = x[:, 1:]
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target.reshape(-1),
            reduction="none",
            ignore_index=-100,
        )
        return loss.view(B, T).float().sum(1)

    def prefill_base(self, px, k_buf, v_buf, cum_nll_buf, lsm_buf):
        B, T = px.shape
        h = F.embedding(px, self.wte) + self.wpe[:T]
        for i, (
            ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b,
            ln2_w, ln2_b, fc_w, fc_b, mproj_w, mproj_b,
        ) in enumerate(self.layers):
            u = F.layer_norm(h, (self.n_embd,), ln1_w, ln1_b, self.eps)
            qkv = F.linear(u, qkv_w, qkv_b).view(B, T, 3, self.n_head, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            k_t, v_t = k.transpose(1, 2), v.transpose(1, 2)
            k_buf[i, :, :, :T, :].copy_(k_t)
            v_buf[i, :, :, :T, :].copy_(v_t)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k_t, v_t, is_causal=True)
            h = h + F.linear(a.transpose(1, 2).reshape(B, T, self.n_embd), proj_w, proj_b)
            u = F.layer_norm(h, (self.n_embd,), ln2_w, ln2_b, self.eps)
            h = h + F.linear(F.gelu(F.linear(u, fc_w, fc_b), approximate="tanh"), mproj_w, mproj_b)
        h = F.layer_norm(h, (self.n_embd,), self.ln_f_w, self.ln_f_b, self.eps)
        logits = F.linear(h, self.lm_w)
        lsm = F.log_softmax(logits[0], dim=-1, dtype=torch.float32)
        lsm_buf[:T].copy_(lsm)
        cum_nll_buf[0].zero_()
        if T > 1:
            step_nll = -lsm[:-1].gather(1, px[0, 1:].unsqueeze(-1)).squeeze(-1)
            cum_nll_buf[1:T].copy_(torch.cumsum(step_nll, dim=0))

    def score_suffixes_varprefix(
        self, sx, lp, k_buf, v_buf, cum_nll_buf, lsm_buf, kv_range, ts_range, causal_s, max_kv
    ):
        B, Ls = sx.shape
        lp_m1 = lp - 1
        prefix_nll = cum_nll_buf[lp_m1]
        first_tok = sx[:, 0]
        first_nll = -lsm_buf[lp_m1, first_tok.clamp_min(0)].masked_fill(first_tok < 0, 0.0)
        if Ls <= 1:
            return prefix_nll + first_nll
        Ts = Ls - 1
        inp = sx[:, :-1].clamp_min(0)
        pos_ids = (lp.unsqueeze(1) + ts_range.unsqueeze(0)).clamp_max(self.max_pos)
        h = F.embedding(inp, self.wte) + F.embedding(pos_ids, self.wpe)
        p_mask = (kv_range < lp.view(B, 1, 1, 1)).expand(B, 1, Ts, max_kv)
        attn_mask = torch.cat([p_mask, causal_s], dim=-1)
        for i, (
            ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b,
            ln2_w, ln2_b, fc_w, fc_b, mproj_w, mproj_b,
        ) in enumerate(self.layers):
            u = F.layer_norm(h, (self.n_embd,), ln1_w, ln1_b, self.eps)
            qkv = F.linear(u, qkv_w, qkv_b).view(B, Ts, 3, self.n_head, self.head_dim)
            q, k_new, v_new = qkv.unbind(dim=2)
            k_full = torch.cat([k_buf[i].expand(B, -1, -1, -1), k_new.transpose(1, 2)], dim=2)
            v_full = torch.cat([v_buf[i].expand(B, -1, -1, -1), v_new.transpose(1, 2)], dim=2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k_full, v_full, attn_mask=attn_mask)
            h = h + F.linear(a.transpose(1, 2).reshape(B, Ts, self.n_embd), proj_w, proj_b)
            u = F.layer_norm(h, (self.n_embd,), ln2_w, ln2_b, self.eps)
            h = h + F.linear(F.gelu(F.linear(u, fc_w, fc_b), approximate="tanh"), mproj_w, mproj_b)
        h = F.layer_norm(h, (self.n_embd,), self.ln_f_w, self.ln_f_b, self.eps)
        logits = F.linear(h, self.lm_w)
        target = sx[:, 1:]
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target.reshape(-1),
            reduction="none",
            ignore_index=-100,
        )
        return prefix_nll + first_nll + loss.view(B, Ts).float().sum(1)


def load(directory):
    global tok, model, fast_gpt2, an, bos_id, is_large_lm
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    directory = Path(directory)
    cfg_path = directory / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf8")) if cfg_path.is_file() else {}
    model_type = cfg.get("model_type", "")
    _cached_oov_surprisal.cache_clear()
    _encode_tokens_cached.cache_clear()
    _short_prompts.cache_clear()
    fast_gpt2 = None
    if (model_type == "gpt2" or not model_type) and (directory / "spiece.model").is_file() and (directory / "model.safetensors").is_file():
        # Fast direct path: avoids importing HuggingFace transformers (~3-4s saved).
        tok = _SentencePieceAdapter(directory)
        fast_gpt2 = _FastGPT2.from_safetensors(directory, cfg)
        model = None
        bos_id = int(cfg.get("bos_token_id", 1))
        is_large_lm = False
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel, T5Tokenizer

        if model_type == "gpt2" or not model_type:
            tok = T5Tokenizer.from_pretrained(
                str(directory), legacy=True, local_files_only=True
            )
            model = (
                GPT2LMHeadModel.from_pretrained(
                    str(directory), local_files_only=True, use_safetensors=True
                )
                .eval()
                .half()
                .cuda()
            )
            bos_id = 1
            is_large_lm = False
        else:
            tok = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model = (
                AutoModelForCausalLM.from_pretrained(
                    str(directory), local_files_only=True, dtype=dtype
                )
                .eval()
                .cuda()
            )
            bos_id = tok.bos_token_id if tok.bos_token_id is not None else 1
            is_large_lm = sum(p.numel() for p in model.parameters()) > 250_000_000
    an = Dictionary().create()
    selector = Selector()
    selector.backend.warmup()
    return selector


@torch.inference_mode()
def eager(strings):
    ids = [[bos_id] + _encode_tokens(s) for s in strings]
    out = np.zeros(len(ids))
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    step = 24 if is_large_lm else 48
    fg = globals().get("fast_gpt2")
    for j in range(0, len(ids), step):
        idx = order[j : j + step]
        n = max(len(ids[i]) for i in idx)
        a = torch.tensor(
            [ids[i] + [-100] * (n - len(ids[i])) for i in idx], device="cuda"
        )
        if fg is not None:
            out[idx] = fg.forward_direct(a).cpu().numpy()
        else:
            logits = model(a[:, :-1].clamp(min=0), use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1).float(), a[:, 1:].flatten(), reduction="none"
            ).view(len(idx), -1)
            out[idx] = loss.sum(1).cpu().numpy()
    return out


def beam(slots, fs, width=16):
    beam = [(0.0, "")]
    for opts, f in zip(slots, fs):
        costs = (
            [0.0] if f is None else [a[-1] + 2 * math.log1p(i) for i, a in enumerate(f)]
        )
        beam = sorted((v + w, t + c) for v, t in beam for w, c in zip(costs, opts))[:width]
    return [s for _, s in beam]


def marks(s):
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", s)
        if unicodedata.category(ch).startswith("P")
    )


def katakana(s):
    return re.findall("[ァ-ヿー]{3,}", unicodedata.normalize("NFKC", s))


def choose_guard(reading, first, proposed, loanwords=False):
    # Preserve punctuation supplied by the user when the first output retained it.
    if marks(reading) == marks(first) and marks(proposed) != marks(first):
        return first
    if loanwords and any(proposed.count(w) < first.count(w) for w in katakana(first)):
        return first
    return proposed


LENGTHS = (8, 12, 16, 24, 32, 48, 64)
BATCHES = (8, 16, 24, 32, 48, 64)

MAX_KV = 48
PREFILL_LENS = (16, 32, 48)
SUFFIX_LENS = (4, 8, 12, 16, 24)
SUFFIX_BATCHES = (8, 16, 24, 32, 48, 64)


def batch_limit(n):
    if globals().get("is_large_lm", False):
        return 32 if n <= 32 else 16
    if n <= 16:
        return 64
    return 48 if n <= 32 else 32


def _suffix_batch_limit(ls):
    if ls <= 16:
        return 64
    return 48 if ls <= 24 else 32


class Replay:
    def __init__(self):
        self.fast = globals().get("fast_gpt2")
        self.graphs = {}
        self.prefill_graphs = {}
        self.suffix_graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.lock = Lock()
        self.base_tokens = ()
        self._last_score_at = 0.0
        if self.fast is not None:
            self.k_buf = torch.zeros(
                (self.fast.n_layer, 1, self.fast.n_head, MAX_KV, self.fast.head_dim),
                dtype=torch.float16,
                device="cuda",
            )
            self.v_buf = torch.zeros(
                (self.fast.n_layer, 1, self.fast.n_head, MAX_KV, self.fast.head_dim),
                dtype=torch.float16,
                device="cuda",
            )
            self.cum_nll_buf = torch.zeros((MAX_KV,), dtype=torch.float32, device="cuda")
            self.lsm_buf = torch.zeros(
                (MAX_KV, self.fast.vocab_size), dtype=torch.float32, device="cuda"
            )
            self.kv_range = torch.arange(MAX_KV, dtype=torch.long, device="cuda").view(
                1, 1, 1, MAX_KV
            )

    @torch.inference_mode()
    def warmup(self):
        # Capture on the initialization worker, before publishing the selector.
        # Capturing a new shape on a keystroke can exceed the live deadline.
        with self.lock, torch.cuda.stream(self.stream):
            first_direct = True
            for n in LENGTHS:
                limit = batch_limit(n)
                for b in BATCHES:
                    if b <= limit:
                        self.capture(b, n, warmup_runs=2 if first_direct else 0)
                        first_direct = False
            if self.fast is not None:
                first_pre = True
                for t in PREFILL_LENS:
                    self._capture_prefill(t, warmup_runs=2 if first_pre else 0)
                    first_pre = False
                first_suf = True
                for ls in SUFFIX_LENS:
                    limit = _suffix_batch_limit(ls)
                    for b in SUFFIX_BATCHES:
                        if b <= limit:
                            self._capture_suffix(b, ls, warmup_runs=2 if first_suf else 0)
                            first_suf = False
        torch.cuda.synchronize()

    def forward(self, x):
        if self.fast is not None:
            return self.fast.forward_direct(x)
        logits = model(x[:, :-1].clamp_min(0), use_cache=False).logits
        target = x[:, 1:]
        probs = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32)
        token = probs.gather(2, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return -token.masked_fill(target < 0, 0).sum(1)

    def capture(self, b, n, warmup_runs=2):
        x = torch.ones((b, n + 1), dtype=torch.long, device="cuda")
        pin = torch.empty((b, n + 1), dtype=torch.long, pin_memory=True)
        for _ in range(warmup_runs):
            self.forward(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, stream=self.stream):
            y = self.forward(x)
        self.graphs[b, n] = (g, x, y, pin)

    def _capture_prefill(self, t, warmup_runs=2):
        px = torch.ones((1, t), dtype=torch.long, device="cuda")
        pin = torch.empty((1, t), dtype=torch.long, pin_memory=True)
        for _ in range(warmup_runs):
            self.fast.prefill_base(
                px, self.k_buf, self.v_buf, self.cum_nll_buf, self.lsm_buf
            )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, stream=self.stream):
            self.fast.prefill_base(
                px, self.k_buf, self.v_buf, self.cum_nll_buf, self.lsm_buf
            )
        self.prefill_graphs[t] = (g, px, pin)

    def _capture_suffix(self, b, ls, warmup_runs=2):
        sx = torch.ones((b, ls), dtype=torch.long, device="cuda")
        lp = torch.ones((b,), dtype=torch.long, device="cuda")
        pin_s = torch.empty((b, ls), dtype=torch.long, pin_memory=True)
        pin_lp = torch.empty((b,), dtype=torch.long, pin_memory=True)
        ts = ls - 1
        ts_range = torch.arange(ts, dtype=torch.long, device="cuda")
        causal_s = (
            torch.tril(torch.ones((1, 1, ts, ts), dtype=torch.bool, device="cuda"))
            .expand(b, 1, ts, ts)
            .contiguous()
        )
        for _ in range(warmup_runs):
            self.fast.score_suffixes_varprefix(
                sx, lp, self.k_buf, self.v_buf, self.cum_nll_buf, self.lsm_buf,
                self.kv_range, ts_range, causal_s, MAX_KV,
            )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, stream=self.stream):
            y = self.fast.score_suffixes_varprefix(
                sx, lp, self.k_buf, self.v_buf, self.cum_nll_buf, self.lsm_buf,
                self.kv_range, ts_range, causal_s, MAX_KV,
            )
        # Keep ts_range and causal_s alive for the lifetime of the CUDA graph.
        self.suffix_graphs[b, ls] = (g, sx, lp, y, pin_s, pin_lp, ts_range, causal_s)

    def _ensure_base(self, base_toks):
        n_b = len(base_toks)
        if len(self.base_tokens) >= n_b and self.base_tokens[:n_b] == base_toks:
            return
        t_buck = next(k for k in PREFILL_LENS if k >= n_b)
        if t_buck not in self.prefill_graphs:
            self._capture_prefill(t_buck)
        pg, px, pin = self.prefill_graphs[t_buck]
        arr = pin.numpy()
        arr.fill(1)
        arr[0, :n_b] = base_toks
        px.copy_(pin, non_blocking=True)
        pg.replay()
        self.base_tokens = base_toks

    def _run_direct_ids(self, ids, order):
        pending = []
        used_pins = set()
        bos = globals().get("bos_id", 1)
        while order:
            n = next(k for k in LENGTHS if k >= len(ids[order[-1]]))
            limit = batch_limit(n)
            b = next(k for k in BATCHES if k >= min(limit, len(order)))
            idx = order[-b:]
            del order[-b:]
            if (b, n) not in self.graphs:
                self.capture(b, n)
            graph, x, y, pin = self.graphs[b, n]
            if (b, n) in used_pins:
                # Avoid overwriting a pinned buffer still being DMA-read on this stream.
                inp = np.full((b, n + 1), -100, dtype=np.int64)
                inp[:, 0] = bos
                for i, k in enumerate(idx):
                    row = ids[k]
                    inp[i, 1 : 1 + len(row)] = row
                x.copy_(torch.from_numpy(inp), non_blocking=True)
            else:
                used_pins.add((b, n))
                arr = pin.numpy()
                arr.fill(-100)
                arr[:, 0] = bos
                for i, k in enumerate(idx):
                    row = ids[k]
                    arr[i, 1 : 1 + len(row)] = row
                x.copy_(pin, non_blocking=True)
            graph.replay()
            pending.append((idx, y[: len(idx)].clone() if order or pending else y[: len(idx)]))
        return pending

    @torch.inference_mode()
    def score(self, texts, *, base_hint=None):
        if not texts:
            return np.empty(0)
        ids = [_encode_tokens_cached(s) for s in texts]
        unique = {}
        back = [unique.setdefault(row, len(unique)) for row in ids]
        ids = list(unique)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        if len(ids[order[-1]]) > LENGTHS[-1] or not ids[order[0]]:
            return eager(texts)
        result = np.empty(len(ids))
        bos = globals().get("bos_id", 1)
        self._last_score_at = time.monotonic()
        with self.lock, torch.cuda.stream(self.stream):
            pending = None
            if self.fast is not None and base_hint is not None:
                bt = (bos,) + _encode_tokens_cached(base_hint)
                already_cached = (
                    len(self.base_tokens) >= len(bt)
                    and self.base_tokens[: len(bt)] == bt
                )
                if 6 <= len(bt) <= MAX_KV and (len(ids) >= 8 or already_cached):
                    lps = []
                    max_s = 0
                    tot_saved = 0
                    bt_m1 = len(bt) - 1
                    for row in ids:
                        k = 0
                        lim = min(len(row) - 1, bt_m1)
                        while k < lim and row[k] == bt[k + 1]:
                            k += 1
                        lps.append(k + 1)
                        s_len = len(row) - k
                        if s_len > max_s:
                            max_s = s_len
                        tot_saved += k
                    if tot_saved >= len(ids) * 6 and max_s <= SUFFIX_LENS[-1]:
                        self._ensure_base(bt)
                        s_order = sorted(
                            range(len(ids)), key=lambda i: len(ids[i]) - (lps[i] - 1)
                        )
                        pending = []
                        used_pins = set()
                        while s_order:
                            last_i = s_order[-1]
                            s_max = len(ids[last_i]) - (lps[last_i] - 1)
                            ls = next(k for k in SUFFIX_LENS if k >= s_max)
                            limit = _suffix_batch_limit(ls)
                            b = next(k for k in SUFFIX_BATCHES if k >= min(limit, len(s_order)))
                            idx = s_order[-b:]
                            del s_order[-b:]
                            if (b, ls) not in self.suffix_graphs:
                                self._capture_suffix(b, ls)
                            sg, sx, lp_t, y, pin_s, pin_lp, _, _ = self.suffix_graphs[b, ls]
                            if (b, ls) in used_pins:
                                s_arr = np.full((b, ls), -100, dtype=np.int64)
                                lp_arr = np.ones((b,), dtype=np.int64)
                                for i, k in enumerate(idx):
                                    suf = ids[k][lps[k] - 1 :]
                                    s_arr[i, : len(suf)] = suf
                                    lp_arr[i] = lps[k]
                                sx.copy_(torch.from_numpy(s_arr), non_blocking=True)
                                lp_t.copy_(torch.from_numpy(lp_arr), non_blocking=True)
                            else:
                                used_pins.add((b, ls))
                                s_arr = pin_s.numpy()
                                lp_arr = pin_lp.numpy()
                                s_arr.fill(-100)
                                lp_arr.fill(1)
                                for i, k in enumerate(idx):
                                    suf = ids[k][lps[k] - 1 :]
                                    s_arr[i, : len(suf)] = suf
                                    lp_arr[i] = lps[k]
                                sx.copy_(pin_s, non_blocking=True)
                                lp_t.copy_(pin_lp, non_blocking=True)
                            sg.replay()
                            pending.append(
                                (idx, y[: len(idx)].clone() if s_order or pending else y[: len(idx)])
                            )
            if pending is None:
                pending = self._run_direct_ids(ids, order)
            if len(pending) == 1:
                idx, tensor = pending[0]
                result[idx] = tensor.cpu().numpy()
            else:
                vals = torch.cat([v for _, v in pending]).cpu().numpy()
                result[[k for idx, _ in pending for k in idx]] = vals
        return result[back]


class Selector:
    def __init__(self):
        self.backend = Replay()

    def _score_backend(self, texts, *, base_hint=None):
        if base_hint is not None:
            try:
                return self.backend.score(texts, base_hint=base_hint)
            except TypeError:
                pass
        return self.backend.score(texts)

    def prepare(self, reading, left, slots, incumbent):
        """Precompute candidate scores independent of final CPU incumbent."""
        if not slots or any(not s for s in slots):
            return None
        depth = search_depth(slots, reading, left)
        slots = [s[:depth] for s in slots]
        base = "".join(s[0] for s in slots)
        ctx = left[-64:]
        short = bool(ctx) and len(ctx) <= 8 and len(reading) <= 12
        memo = {}
        # Preserve a complete idiom even if the independent slot scores prune it.
        phrase = dict(hints(reading, ctx))
        local = []
        prefix = ctx
        for key, row in zip(getattr(self, "readings", ()), slots):
            local.append(dict(hints(key, prefix)))
            prefix = (prefix + row[0])[-24:]

        use_local = len(slots) > 1 and any(local)
        has_sp = getattr(globals().get("tok"), "sp_model", None) is not None
        include_cjk_oov = not short

        def bonus(text):
            value = phrase.get(text, 0.0)
            if use_local:
                path = split_choice(text, slots)
                if path is not None:
                    value = max(
                        value,
                        sum(d.get(row[j], 0.0) for d, row, j in zip(local, slots, path)),
                    )
            return value

        def score(texts, base_hint=None):
            todo = list(dict.fromkeys(s for s in texts if s not in memo))
            if todo:
                vals = self._score_backend(todo, base_hint=base_hint)
                if has_sp:
                    vals = np.asarray(vals, dtype=np.float64) + np.array(
                        [_cached_oov_surprisal(s, include_cjk_oov) for s in todo],
                        dtype=np.float64,
                    )
                memo.update(zip(todo, vals))
            return np.array([memo[s] for s in texts])

        if len(slots) == 1:
            alts = list(slots[0])
        else:
            base_str = left[-40:] + base
            use_shared_base = 6 <= len(base_str) <= 120
            forms = []
            for i, opts_i in enumerate(slots):
                if use_shared_base:
                    l = left[-40:] + "".join(s[0] for s in slots[:i])
                else:
                    l = (left + "".join(s[0] for s in slots[:i]))[-40:]
                r = "".join(s[0] for s in slots[i + 1 :])[:24]
                forms.append([l + c + r for c in opts_i] if len(opts_i) > 1 else [])
            pool = [s for group in forms for s in group]
            if not all(pool):
                return None
            score(pool, base_hint=base_str if use_shared_base else None)
            features = [
                [[memo[c] - memo[g[0]]] for c in g] if g else None for g in forms
            ]
            for row, feats, boosts in zip(slots, features, local):
                if feats:
                    for word, feature in zip(row, feats):
                        feature[0] -= boosts.get(word, 0.0)
            alts = beam(slots, features, 32 if phrase or any(local) else 16)
            alts.extend(text for text in phrase if split_choice(text, slots) is not None)

        base_opts = list(dict.fromkeys(alts + [base, incumbent]))
        plan = {
            "reading": reading,
            "slots": slots,
            "base": base,
            "ctx": ctx,
            "short": short,
            "alts": alts,
            "bonus": bonus,
            "score": score,
            "memo": memo,
        }
        if len(base_opts) == 1:
            plan["trivial"] = True
            return plan
        plan["trivial"] = False

        if not short:
            ctx_hint = (ctx + base) if len(ctx) >= 6 else None
            nll = dict(zip(base_opts, score([ctx + c for c in base_opts], base_hint=ctx_hint)))
            if len(slots) > 1:
                for text in base_opts:
                    ranks = split_choice(text, slots)
                    if ranks is not None:
                        nll[text] += 0.8 * sum(map(math.log1p, ranks))
            for text in base_opts:
                nll[text] -= bonus(text)
            plan["nll"] = nll
            plan["best_alt"] = min(alts + [base], key=nll.get)
            plan["ctx_hint"] = ctx_hint
        else:
            prompts = list(_short_prompts(ctx))
            score([p + c for p in prompts + [""] for c in base_opts])
            plan["prompts"] = prompts
            plan["related"] = len(slots) == 1 and len(prompts) > 1
            plan["bonuses"] = {c: bonus(c) for c in base_opts}
        return plan

    def select(self, plan, incumbent):
        """Resolve final winner for *incumbent*, reusing precomputed scores."""
        if plan is None:
            return incumbent
        slots = plan["slots"]
        reading = plan["reading"]
        if plan["trivial"] and incumbent == plan["base"]:
            return incumbent

        if not plan["short"]:
            nll = plan["nll"]
            if incumbent not in nll:
                val = float(
                    plan["score"]([plan["ctx"] + incumbent], base_hint=plan["ctx_hint"])[0]
                )
                if len(slots) > 1:
                    ranks = split_choice(incumbent, slots)
                    if ranks is not None:
                        val += 0.8 * sum(map(math.log1p, ranks))
                val -= plan["bonus"](incumbent)
                nll[incumbent] = val
            best = plan["best_alt"]
            selected = best if nll[best] < nll[incumbent] else incumbent
        else:
            opts = list(dict.fromkeys(plan["alts"] + [plan["base"], incumbent]))
            if len(opts) == 1:
                return incumbent
            prompts = plan["prompts"]
            z = plan["score"]([p + c for p in prompts + [""] for c in opts]).reshape(
                -1, len(opts)
            )
            related = plan["related"]
            context_loss = z[:-1].mean(0)
            if related:
                context_loss = 0.75 * context_loss + 0.25 * z[0]
            bonuses = plan["bonuses"]
            b_arr = np.array(
                [
                    float(c == incumbent) + (bonuses[c] if c in bonuses else plan["bonus"](c))
                    for c in opts
                ]
            )
            selected = opts[np.argmin(context_loss - (0.8 if related else 0.7) * z[-1] - b_arr)]

        # SentencePiece collapses some spelling differences. Preserve the
        # incumbent in ties, then prefer the earlier Mozc surfaces.
        form = unicodedata.normalize("NFKC", selected)
        if unicodedata.normalize("NFKC", incumbent) == form:
            return incumbent
        if selected != incumbent:
            pos = 0
            rebuilt = []
            for opts_i in slots:
                c = next((v for v in opts_i if selected.startswith(v, pos)), None)
                if not c:
                    break
                pos += len(c)
                rebuilt.append(
                    next(
                        v
                        for v in opts_i
                        if unicodedata.normalize("NFKC", v)
                        == unicodedata.normalize("NFKC", c)
                    )
                )
            if pos == len(selected) and len(rebuilt) == len(slots):
                selected = "".join(rebuilt)
        return choose_guard(reading, incumbent, selected)

    def choose(self, reading, left, slots, incumbent):
        plan = self.prepare(reading, left, slots, incumbent)
        return self.select(plan, incumbent)
