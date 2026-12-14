"""Ultra-low latency Dual-Encoder ONNX Runtime backend for Yamatana AI IME.

Operates purely with onnxruntime and tokenizers (no PyTorch/Transformers required),
achieving <10ms inference latency with safe boundaries, grammatical particle rules,
and resident in-memory candidate vector cache.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
from functools import lru_cache
import logging
import json
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from product_settings import load_settings, normalize_settings, product_data_dir
from ranker.custom_rules import (
    CustomInstructionProfile,
    match_custom_rule,
    parse_custom_instruction_profile,
    parse_custom_instruction_rules,
    score_custom_instruction_profile,
)
from ranker.scoring import (
    contextual_candidate_bonus,
    idiom_numeral_corruption_penalty,
    is_likely_loanword_katakana,
    katakana_passthrough_penalty,
    loanword_context_adjustment,
    modeless_width_adjustment,
    orthographic_style_bonus,
    rank_prior_penalty,
    reading_identity_penalty,
    seamless_english_adjustment,
    contextual_english_evidence,
    is_ambiguous_english,
    should_block_katakana_demotion,
    should_protect_hiragana_mozc_top,
)
from ranker.persistent_embedding_store import PersistentEmbeddingStore
from ranker.user_dictionary import (
    build_reading_lookup,
    load_user_dictionary,
    normalize_reading,
)

LOG = logging.getLogger("yamatana_ai_ime.onnx_dual_encoder")

_CJK_RE = re.compile(r"[一-龯々〆ヵヶ]")
_HIRAGANA_RE = re.compile(r"^[ぁ-ゖー・]+$")
_CONTEXT_NOISE_CHARS = set("これそれあれこのそのあの \t\r\n、。,.!?！？「」『』（）()［］[]【】{}・:：;；")


def estimate_mora_length(reading: str) -> int:
    """Approximate the mora count of Japanese reading (hiragana)."""
    if not reading:
        return 0
    small_kana = set("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ")
    return sum(1 for char in reading if char not in small_kana)


def select_safe_local_context(preceding_text: str, max_chars: int = 36) -> str:
    """Safely select local context window without prematurely severing at recent commas.
    
    Safety Policy:
    - Full sentence terminations (。, ！？, newlines) are absolute boundaries.
    - Commas (、) are weak boundaries: NEVER cut at a comma within the last 18-20 characters!
    - Retain up to max_chars (default 36 chars) of recent context.
    """
    if not preceding_text or max_chars <= 0:
        return ""
    
    text = str(preceding_text).strip()
    hard_terminators = "\r\n。！？!?"
    last_hard = max((text.rfind(c) for c in hard_terminators), default=-1)
    if last_hard >= 0:
        text = text[last_hard + 1:].strip()
        
    if len(text) > 20:
        comma_positions = [i for i, c in enumerate(text) if c in "、,"]
        safe_commas = [pos for pos in comma_positions if (len(text) - pos) >= 18]
        if safe_commas:
            text = text[safe_commas[-1] + 1:].strip()

    if len(text) > max_chars:
        text = text[-max_chars:].strip()

    return text


def select_safe_following_context(following_text: str, max_chars: int = 18) -> str:
    """Keep the leading clause after the conversion point up to sentence end."""
    if not following_text or max_chars <= 0:
        return ""
    text = str(following_text).strip()
    hard_terminators = "\r\n。！？!?"
    first_hard = min(
        (pos for ch in hard_terminators if (pos := text.find(ch)) >= 0),
        default=-1,
    )
    if first_hard >= 0:
        text = text[:first_hard].strip()
    if len(text) > max_chars:
        text = text[:max_chars].strip()
    return text


def content_signal_length(text: str) -> int:
    """Calculate meaningful semantic signal length excluding noise and demonstratives."""
    return sum(1 for c in str(text) if c not in _CONTEXT_NOISE_CHARS)


def compose_context_query(
    preceding_text: str,
    following_text: str = "",
    *,
    max_chars: int = 36,
    domain_hint: str = "",
) -> str:
    """Build a bidirectional context query for Dual-Encoder retrieval.

    - When preceding_text has strong signal and following_text is empty or short
      (<=2 signal chars), keep preceding_text verbatim for 100% prefetch cache hit.
    - When preceding_text is empty/weak (sentence-start SOV phrases like
      ``はな + が綺麗に咲いた``), use following_text so the model can disambiguate.
    - When both preceding and a substantial following clause (>=3 signal chars)
      exist, combine them in one query so single-pass encoding captures both sides.
    """
    safe_pre = select_safe_local_context(preceding_text, max_chars=max_chars)
    safe_suf = select_safe_following_context(following_text, max_chars=18)
    pre_sig = content_signal_length(safe_pre)
    suf_sig = content_signal_length(safe_suf)

    if pre_sig >= 2 and suf_sig >= 3:
        core = f"{safe_pre} {safe_suf}"
    elif pre_sig >= 2:
        core = safe_pre
    elif suf_sig >= 3:
        core = safe_suf
    else:
        return ""

    hint = str(domain_hint).strip()
    if hint:
        return f"{hint} {core}"
    return core


_DOMAIN_CONTEXT_HINTS = {
    "general": "",
    "medical": "医療・診療",
    "legal": "法律・契約",
    "business": "ビジネス・業務",
    "software": "IT・開発",
    "academic": "学術・研究",
    "creative": "会話・小説",
    "custom": "",
}


def _runtime_roots() -> list[Path]:
    roots: list[Path] = []
    if getattr(sys, "_MEIPASS", None):
        roots.append(Path(getattr(sys, "_MEIPASS")))
    roots.extend((Path(sys.executable).parent, Path(__file__).resolve().parents[1]))
    return roots


def _resolve_first(relative_paths: tuple[str, ...]) -> Optional[Path]:
    for root in _runtime_roots():
        for relative in relative_paths:
            candidate = root / relative
            if candidate.exists():
                return candidate
    return None


def _model_fingerprint(path: Path) -> str:
    """Identify model weights across source, bundled and installed locations."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# CPU-only specialization produced by scripts/optimize_multislot_graph.py.
_MULTISLOT_SOURCE = "e1618fe5920c0bb070db11392f1d7ae328a179ff15659b62b1fc34f30e3b3225"
_MULTISLOT_OPT = "9c9d7338db04dfb9a01921fa11043def411716b4b2bad63d69f90e111fba4e8e"


def _cpu_graph(model: Path, digest: str) -> Path:
    if digest != _MULTISLOT_SOURCE or os.getenv("YAMATANA_DISABLE_GRAPH_OPT") == "1":
        return model
    name = "dual-encoder-v2-130m-int8.opt.onnx"
    for candidate in (model.with_name(name), Path(__file__).resolve().parents[1] / "build" / name):
        try:
            if candidate.is_file() and _model_fingerprint(candidate) == _MULTISLOT_OPT:
                return candidate
        except OSError:
            LOG.warning("Cannot read optimized graph %s", candidate)
    return model


class OnnxDualEncoderIMEReranker:
    """Ultra-low latency IME reranker based on Dual-Encoder ONNX, dot-product vector search,
    safe boundary selection, and multi-segment batch dot-product."""

    def __init__(
        self,
        settings: Optional[Mapping[str, Any]] = None,
        settings_path: Optional[str | Path] = None,
        model_path: Optional[str | Path] = None,
        context_chars: int = 36,
        execution_providers: Optional[Sequence[str]] = None,
        candidate_store_path: Optional[str | Path] = None,
        candidate_warmup_limit: Optional[int] = None,
        bundled_dictionary: bool = True,
        cpu_threads: Optional[int] = None,
    ) -> None:
        self.settings = normalize_settings(settings) if settings is not None else load_settings(settings_path)
        self.context_enabled = bool(self.settings.get("context_enabled", True))
        self.context_chars = int(self.settings.get("context_chars", context_chars))
        self.document_domain = str(self.settings.get("document_domain", "general"))
        self.custom_instruction = str(self.settings.get("custom_instruction", "")).strip()
        self.custom_profile = parse_custom_instruction_profile(self.custom_instruction)
        self.custom_rules = dict(self.custom_profile.replace_rules)
        self.domain_hint = self._build_domain_hint(self.document_domain, self.custom_profile)
        self.enable_lexical_grounding = bool(self.settings.get("lexical_grounding", True))
        self.katakana_guard = bool(self.settings.get("katakana_guard", True))
        self.user_correction_priority = bool(
            self.settings.get("user_correction_priority", True)
        )
        self.modeless_halfwidth = bool(self.settings.get("modeless_halfwidth", True))
        self.seamless_english = bool(self.settings.get("seamless_english", True))
        self.auto_english_phrase = self.settings["auto_english_phrase"]
        self.typo_auto_commit_live = self.settings["typo_correction"] and self.settings["typo_auto_commit_live"]

        available = set(ort.get_available_providers())
        requested = str(self.settings.get("compute_mode", "auto"))
        provider_override = list(execution_providers or [])
        has_cuda = "CUDAExecutionProvider" in available
        has_dml = "DmlExecutionProvider" in available
        # On the 2.4.7 Multi-Slot weights, CPU beats DirectML for the batch-one
        # context pass. Auto starts with CPU for Multi-Slot and explicit GPU
        # remains available for comparing providers on other systems.
        if provider_override:
            gpu_provider = next(
                (p for p in provider_override
                 if p in {"CUDAExecutionProvider", "DmlExecutionProvider"}),
                None,
            )
            use_gpu = gpu_provider is not None
        elif requested == "gpu":
            gpu_provider = (
                "CUDAExecutionProvider" if has_cuda
                else ("DmlExecutionProvider" if has_dml else None)
            )
            use_gpu = gpu_provider is not None
        elif requested == "auto":
            gpu_provider = "CUDAExecutionProvider" if has_cuda else None
            use_gpu = gpu_provider is not None
        else:
            gpu_provider = None
            use_gpu = False

        prefer_int8 = os.environ.get("YAMATANA_PREFER_INT8", "").strip() in {"1", "true", "yes"}
        if model_path is not None:
            resolved_model = Path(model_path)
        elif os.environ.get("YAMATANA_MULTISLOT_MODEL"):
            resolved_model = Path(os.environ["YAMATANA_MULTISLOT_MODEL"])
        elif prefer_int8 and (bundled := _resolve_first((
            "models/onnx/dual-encoder-v2-130m-int8.onnx",
            "models/onnx/dual-encoder-v2-70m-int8.onnx",
            "models/onnx/dual-encoder-v2-70m-fp16.onnx",
        ))) is not None:
            resolved_model = bundled
        elif (bundled := _resolve_first((
            "models/onnx/dual-encoder-v2-130m-int8.onnx",
            "models/onnx/dual-encoder-v2-70m-int8.onnx",
            "models/onnx/dual-encoder-v2-70m-fp16.onnx",
        ))) is not None:
            resolved_model = bundled
        elif use_gpu or not prefer_int8:
            resolved_model = _resolve_first((
                "build/onnx-model-70m-dual-encoder/dual-encoder-70m-fp16.onnx",
                "models/onnx/dual-encoder-70m-fp16.onnx",
                "build/onnx-model-70m-dual-encoder/dual-encoder-70m-fp32.onnx",
                "models/onnx/dual-encoder-70m-fp32.onnx",
                "build/onnx-model-70m-dual-encoder/dual-encoder-70m-int8.onnx",
                "models/onnx/dual-encoder-70m-int8.onnx",
            ))
        else:
            resolved_model = _resolve_first((
                "build/onnx-model-70m-dual-encoder/dual-encoder-70m-int8.onnx",
                "models/onnx/dual-encoder-70m-int8.onnx",
                "build/onnx-model-70m-dual-encoder/dual-encoder-70m-fp16.onnx",
                "models/onnx/dual-encoder-70m-fp16.onnx",
            ))

        if resolved_model is None or not resolved_model.exists():
            raise FileNotFoundError(f"Dual-Encoder ONNX model not found (searched roots: {_runtime_roots()})")
        is_multislot_model = resolved_model.with_name("proj_heads.npz").is_file()
        is_int8_model = "int8" in resolved_model.name.lower()
        if not provider_override and (is_multislot_model or is_int8_model):
            # Dynamic INT8 and Multi-Slot models run ~35-40x slower on DirectML
            # (290-510 ms vs 7.4 ms on CPU) due to host/device quantization
            # fallbacks. Only CUDA may accelerate them on GPU; otherwise use CPU.
            if gpu_provider == "DmlExecutionProvider":
                LOG.info(
                    "Bypassing DmlExecutionProvider for %s (INT8/Multi-Slot is ~38x faster on CPU)",
                    resolved_model.name,
                )
                use_gpu = False
                gpu_provider = None
            elif requested == "auto" and is_multislot_model:
                use_gpu = False
                gpu_provider = None

        self.model_path = str(resolved_model.resolve())
        adjacent_tokenizer = resolved_model.with_name("tokenizer.json")
        tokenizer_path = adjacent_tokenizer if adjacent_tokenizer.is_file() else _resolve_first((
            "build/onnx-model-70m-dual-encoder/tokenizer.json",
            "models/onnx/tokenizer.json",
            "build/dual-encoder-70m/tokenizer.json",
            "build/onnx-model-70m/tokenizer.json",
        ))
        if tokenizer_path is None or not tokenizer_path.exists():
            raise FileNotFoundError("Dual-Encoder tokenizer.json not found")

        LOG.info("Loading Dual-Encoder tokenizer from %s...", tokenizer_path)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=64)
        self.tokenizer.enable_padding(pad_id=3, pad_token="<pad>")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = min(8, max(2, os.cpu_count() or 2))
        options.inter_op_num_threads = 1
        if not use_gpu and is_multislot_model:
            # Batch-1 Multi-Slot INT8 peaks at 4 threads on desktop CPUs (~7.4ms
            # vs ~21ms with 6+ threads due to thread-pool/E-core coordination).
            options.intra_op_num_threads = min(4, max(2, (os.cpu_count() or 2) // 2))
            # Brief busy-waiting reduces wakeup delays between small INT8 operators.
            spin = os.getenv("FUMIORI_CPU130_TRIAL") == "1" and os.getenv("FUMIORI_SPIN") != "0"
            options.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
        self._idle_multislot_prefetch = False
        if not use_gpu and is_multislot_model and os.getenv("FUMIORI_CPU130_TRIAL") == "1":
            self._idle_multislot_prefetch = True
            depth = os.getenv("FUMIORI_INLINE_DEPTH", "")
            self._inline_depth = int(depth) if depth in ("1", "2", "3", "4", "6") else 0
            try:
                from ranker.fast_cores import use_fast_cores
                cores = use_fast_cores()
                if cores:
                    # With eight physical performance cores, leave two for
                    # tokenization and the parallel GPU worker.
                    if cores >= 8 and "130m" in resolved_model.name.lower():
                        options.intra_op_num_threads = 6
                    LOG.info("CPU130 trial: %d performance cores", cores)
            except (AttributeError, OSError, ImportError) as exc:
                LOG.warning("CPU130 affinity unchanged: %s", exc)
        if cpu_threads is not None:
            options.intra_op_num_threads = cpu_threads

        if provider_override:
            providers = provider_override
            if "CPUExecutionProvider" not in providers:
                providers.append("CPUExecutionProvider")
        elif use_gpu:
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = [gpu_provider, "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        # Retain the source fingerprint for the bundled candidate vectors.
        model = Path(self.model_path)
        model_key = _model_fingerprint(model)
        graph = _cpu_graph(model, model_key) if providers == ["CPUExecutionProvider"] else model
        LOG.info("Initializing Dual-Encoder ONNX session from %s with providers %s...", graph, providers)
        try:
            self.session = ort.InferenceSession(str(graph), options, providers=providers)
        except Exception:
            if graph == model:
                raise
            LOG.warning("Optimized graph failed to load, retrying original", exc_info=True)
            self.session = ort.InferenceSession(self.model_path, options, providers=providers)
        self.device = "gpu" if any(provider in self.session.get_providers() for provider in (
            "CUDAExecutionProvider", "DmlExecutionProvider",
        )) else "cpu"
        self._context_pool = None
        mode = os.getenv("FUMIORI_CPU130_OVERLAP")
        if self._idle_multislot_prefetch and self.device == "cpu" and mode in ("shared", "split"):
            from concurrent.futures import ThreadPoolExecutor
            self._context_session = (
                ort.InferenceSession(self.model_path, options, providers=providers)
                if mode == "split" else self.session
            )
            self._context_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slot-context")
        self.model_architecture = "v1"
        self._slot_tokenizer = None
        self._proj_dim = 384
        outputs = {output.name: output for output in self.session.get_outputs()}
        if "embeddings" not in outputs and "last_hidden_state" in outputs:
            from ranker.multislot import RuntimeTokenizer

            path = resolved_model.with_name("proj_heads.npz")
            width = outputs["last_hidden_state"].shape[-1]
            self._slot_tokenizer = RuntimeTokenizer(Tokenizer.from_file(str(tokenizer_path)))
            with np.load(path, allow_pickle=False) as heads:
                self._projection_heads = {
                    head: (
                        heads[f"{head}_weight"].astype(np.float32),
                        heads[f"{head}_bias"].astype(np.float32),
                    )
                    for head in ("slot_head", "candidate_head")
                }
            proj_dims = set()
            for weight, bias in self._projection_heads.values():
                if (weight.ndim != 2 or bias.ndim != 1
                        or weight.shape[1] != width or bias.shape != (weight.shape[0],)
                        or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                    raise ValueError(f"Invalid Multi-Slot projection heads in {path}")
                proj_dims.add(int(weight.shape[0]))
            if len(proj_dims) != 1:
                raise ValueError(f"Mismatched Multi-Slot projection output dims in {path}: {proj_dims}")
            self._proj_dim = next(iter(proj_dims))
            self.model_architecture = "v2-multislot"
        elif "embeddings" not in outputs:
            raise ValueError(f"No supported outputs in ONNX model {resolved_model}")

        # In-memory candidate embedding cache (word -> 384-dim numpy array).
        # The persistent store below is float16 on disk; scoring remains
        # float32 so the dot-product path does not lose precision.
        self.candidate_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bundled_misses: set[str] = set()
        self._candidate_lookup_lock = threading.Lock()
        # Bounded LRU cache for context vectors keyed by exact safe context
        # string.  Never cleared wholesale on minor edits so cursor moves,
        # backspaces, and multi-segment revisions keep hitting cache.
        self.max_context_cache = 512
        self.context_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.context_cache_signature: tuple[str, ...] = ()
        self._cache_lock = threading.RLock()
        self._model_condition = threading.Condition()
        self._model_busy = False
        self._waiting_context = 0
        self._stats_lock = threading.Lock()
        self._cache_stats: dict[str, int] = {
            "context_hits": 0,
            "context_misses": 0,
            "candidate_hits": 0,
            "candidate_misses": 0,
            "realtime_hits": 0,
            "realtime_misses": 0,
            "katakana_blocks": 0,
            "user_correction_hits": 0,
            "custom_rule_hits": 0,
            "modeless_hits": 0,
            "english_auto_hits": 0,
            "typo_correction_hits": 0,
            "user_dict_hits": 0,
        }
        self._timings = {
            name: deque(maxlen=512)
            for name in ("model_lock_wait_ms", "context_onnx_ms", "candidate_onnx_ms")
        }
        if self._slot_tokenizer is not None:
            model_key += ":" + _model_fingerprint(path) + ":" + _model_fingerprint(tokenizer_path)
        store_override = os.environ.get("YAMATANA_CANDIDATE_STORE")
        store_path = Path(
            candidate_store_path
            or store_override
            or (product_data_dir() / "candidate_embeddings.sqlite3")
        )
        self.candidate_store = PersistentEmbeddingStore(store_path, model_key, dimension=self._proj_dim)
        self.bundled_candidate_store = None
        dictionary = resolved_model.with_name("candidate_vectors.sqlite3")
        if self._slot_tokenizer is not None and bundled_dictionary and dictionary.is_file():
            self.bundled_candidate_store = PersistentEmbeddingStore(
                dictionary, model_key, dimension=self._proj_dim, read_only=True,
            )
        self._morph = None
        self._morph_split = None
        if self.bundled_candidate_store and os.getenv("FUMIORI_MORPH_SUFFIX")=="1":
            try:
                import fugashi
                tagger = fugashi.Tagger()
                self._morph = tagger

                @lru_cache(maxsize=8192)
                def _morph_split(word: str) -> Optional[tuple[str, ...]]:
                    if len(word) <= 1 or word.isascii():
                        return None
                    tokens = list(tagger(word))
                    if (
                        len(tokens) > 1
                        and "".join(t.surface for t in tokens) == word
                        and all(t.feature.pos1 in ("助詞", "助動詞") for t in tokens[1:])
                    ):
                        return tuple(t.surface for t in tokens)
                    return None

                self._morph_split = _morph_split
            except (ImportError, RuntimeError, OSError):
                LOG.warning("Morphology unavailable, using original candidate encoder")
        self.user_corrections: dict[tuple[str, str], str] = (
            self.candidate_store.load_user_corrections()
        )
        self.user_dictionary_lookup: dict[str, list[str]] = build_reading_lookup(
            load_user_dictionary()
        )
        # Fast two-phase pre-hydration: load top 10k immediately (<150ms) so the
        # named pipe opens fast, then stream up to 50k in a background thread.
        if self._slot_tokenizer is None and self.candidate_store.enabled:
            fast_preloaded = self.candidate_store.load_recent(limit=10_000)
            if fast_preloaded:
                self.candidate_cache.update(fast_preloaded)
            threading.Thread(
                target=self._hydrate_candidate_cache_async,
                name="yamatana-cache-hydrate",
                daemon=True,
            ).start()
        configured_warmup = os.environ.get("YAMATANA_CANDIDATE_WARMUP_LIMIT")
        if candidate_warmup_limit is not None:
            self.candidate_warmup_limit = max(0, int(candidate_warmup_limit))
        elif configured_warmup is not None:
            try:
                self.candidate_warmup_limit = max(0, int(configured_warmup))
            except ValueError:
                self.candidate_warmup_limit = 500_000
        else:
            # Standalone/unit-test construction stays lazy.  The resident
            # named-pipe process opts into the 500k background warmup explicitly
            # below, so one-shot callers never launch a bulk ONNX worker.
            self.candidate_warmup_limit = 0

        self._prefetch_state_lock = threading.Lock()
        self._prefetch_condition = threading.Condition(self._prefetch_state_lock)
        self._pending_context_prefetch: Optional[Dict[str, Any]] = None
        self._context_prefetch_worker: Optional[threading.Thread] = None
        self._pending_candidate_prefetch: Optional[Dict[str, Any]] = None
        self._candidate_prefetch_worker: Optional[threading.Thread] = None
        self._multislot_async_words: deque[str] = deque()
        self._multislot_async_lock = threading.Lock()
        self._multislot_async_worker: Optional[threading.Thread] = None
        self._context_prefetch_signature: tuple[str, ...] = ()
        self._last_live_activity_at: float = 0.0

        # This is deliberately best-effort and daemonized.  It fills the
        # on-disk dictionary from the packaged homophone vocabulary while
        # yielding to live candidate/context prefetch.
        self._candidate_warmup_worker: Optional[threading.Thread] = None
        if self._slot_tokenizer is None and self.candidate_warmup_limit > 0:
            self._candidate_warmup_worker = threading.Thread(
                target=self._warm_candidate_dictionary,
                name="yamatana-candidate-warmup",
                daemon=True,
            )
            self._candidate_warmup_worker.start()

    def encode_texts(self, texts: list[str], max_length: int = 48) -> np.ndarray:
        """Encode a batch of texts into normalized embedding vectors (N x proj_dim)."""
        if not texts:
            return np.empty((0, getattr(self, "_proj_dim", 384)), dtype=np.float32)

        # Tokenizer truncation is mutable, so serialize model calls while
        # allowing the pipe thread and the latest-prefetch worker to coexist.
        with self._model_access(context=False):
            self.tokenizer.enable_truncation(max_length=max_length)
            encodings = self.tokenizer.encode_batch(texts)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            ort_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if self._slot_tokenizer is not None:
                hidden = self._run_onnx("last_hidden_state", ort_inputs, context=False).astype(np.float32, copy=False)
                pooled = (hidden * attention_mask[..., None]).sum(axis=1)
                pooled /= np.maximum(attention_mask.sum(axis=1, keepdims=True), 1)
                return self._project_multislot(pooled, "candidate_head")
            outputs = self._run_onnx("embeddings", ort_inputs, context=False)
        return outputs.astype(np.float32)

    def _project_multislot(self, vectors: np.ndarray, head: str) -> np.ndarray:
        weight, bias = self._projection_heads[head]
        centered = vectors - vectors.mean(axis=-1, keepdims=True)
        scaled = centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
        # Keep projection single-threaded (einsum avoids spawning OpenBLAS's
        # thread pool while ONNX Runtime is spinning on pinned P-cores).
        projected = np.einsum("...i,ji->...j", scaled, weight, optimize=False) + bias
        norms = np.linalg.norm(projected, axis=-1, keepdims=True)
        return projected / np.maximum(norms, 1e-12)

    def encode_slots(self, before: str, readings: Sequence[str], after: str) -> np.ndarray:
        from ranker.multislot import pack_slots

        ids, positions = pack_slots(self._slot_tokenizer, before, readings, after)
        attention = np.ones((1, len(ids)), dtype=np.int64)
        with self._model_access(context=True):
            hidden = self._run_onnx("last_hidden_state", {
                "input_ids": np.asarray([ids], dtype=np.int64), "attention_mask": attention,
            }, context=True)[0, positions].astype(np.float32)
        return self._project_multislot(hidden, "slot_head")

    def encode_slots_batch(
        self, items: Sequence[tuple[str, Sequence[str], str]]
    ) -> list[np.ndarray]:
        """Batch-encode multiple (before, readings, after) paths in one ONNX forward."""
        from ranker.multislot import pack_slots

        if not items:
            return []
        if len(items) == 1:
            b, r, a = items[0]
            return [self.encode_slots(b, r, a)]
        packed = [pack_slots(self._slot_tokenizer, b, r, a) for b, r, a in items]
        pad_id = int(getattr(self._slot_tokenizer, "pad_token_id", 0) or 0)
        max_len = max(len(ids) for ids, _ in packed)
        batch_ids = np.full((len(packed), max_len), pad_id, dtype=np.int64)
        batch_mask = np.zeros((len(packed), max_len), dtype=np.int64)
        for row_idx, (ids, _) in enumerate(packed):
            batch_ids[row_idx, :len(ids)] = ids
            batch_mask[row_idx, :len(ids)] = 1
        with self._model_access(context=True):
            hidden = self._run_onnx(
                "last_hidden_state",
                {"input_ids": batch_ids, "attention_mask": batch_mask},
                context=True,
            ).astype(np.float32)
        out: list[np.ndarray] = []
        for row_idx, (_, positions) in enumerate(packed):
            out.append(self._project_multislot(hidden[row_idx, positions], "slot_head"))
        return out

    @contextmanager
    def _model_access(self, *, context: bool):
        if context and getattr(self, "_context_pool", None) is not None:
            yield
            return
        started = time.perf_counter()
        with self._model_condition:
            self._waiting_context += int(context)
            try:
                self._model_condition.wait_for(
                    lambda: not self._model_busy and (context or not self._waiting_context)
                )
                self._model_busy = True
            finally:
                self._waiting_context -= int(context)
        try:
            self._record_timing("model_lock_wait_ms", started)
            yield
        finally:
            with self._model_condition:
                self._model_busy = False
                self._model_condition.notify_all()

    def _run_onnx(self, output: str, inputs: dict, *, context: bool) -> np.ndarray:
        started = time.perf_counter()
        session = getattr(self, "_context_session", self.session) if context else self.session
        result = session.run([output], inputs)[0]
        self._record_timing("context_onnx_ms" if context else "candidate_onnx_ms", started)
        return result

    def _record_timing(self, name: str, started: float) -> None:
        elapsed = (time.perf_counter() - started) * 1000
        with self._stats_lock:
            self._timings[name].append(elapsed)

    def preload_candidates(self, words: Sequence[str], *, persist: bool = True) -> None:
        """Pre-compute and cache candidate embeddings in memory and on disk."""
        if getattr(self, "_slot_tokenizer", None) is not None:
            self._multislot_candidate_embeddings(words, persist=persist)
            return
        with self._cache_lock:
            missing = [w for w in set(words) if w and w not in self.candidate_cache]
        if not missing:
            return
        persisted = self.candidate_store.get_many(missing) if persist else {}
        if persisted:
            with self._cache_lock:
                self.candidate_cache.update(persisted)
            missing = [word for word in missing if word not in persisted]
        if not missing:
            return
        embeddings = self.encode_texts(missing, max_length=24 if self._slot_tokenizer else 16)
        with self._cache_lock:
            for w, emb in zip(missing, embeddings):
                self.candidate_cache[w] = emb
        if persist:
            self.candidate_store.put_many(missing, embeddings)

    def _queue_multislot_candidate_prefetch(self, words: Sequence[str], *, persist: bool = True) -> None:
        if not words:
            return
        with self._multislot_async_lock:
            existing = set(self._multislot_async_words)
            for word in words:
                if word and word not in existing:
                    self._multislot_async_words.append(word)
                    existing.add(word)
            while len(self._multislot_async_words) > 256:
                self._multislot_async_words.popleft()
            if self._multislot_async_worker is None or not self._multislot_async_worker.is_alive():
                self._multislot_async_worker = threading.Thread(
                    target=self._run_multislot_candidate_prefetch,
                    kwargs={"persist": persist},
                    name="yamatana-multislot-cand-prefetch",
                    daemon=True,
                )
                self._multislot_async_worker.start()

    def _run_multislot_candidate_prefetch(self, *, persist: bool = True) -> None:
        while True:
            if getattr(self, "_idle_multislot_prefetch", False):
                self._wait_for_live_prefetch()
            batch: list[str] = []
            with self._multislot_async_lock:
                if not self._multislot_async_words:
                    self._multislot_async_worker = None
                    return
                while self._multislot_async_words and len(batch) < 16:
                    batch.append(self._multislot_async_words.popleft())
            try:
                self._multislot_candidate_embeddings(batch, persist=persist, max_inline_encode=None)
            except Exception:
                LOG.debug("multislot background candidate prefetch failed", exc_info=True)
                return

    def _multislot_candidate_embeddings(
        self,
        words: Sequence[str],
        *,
        persist: bool = True,
        max_inline_encode: Optional[int] = None,
        inline_allowed: Optional[set[str]] = None,
    ) -> dict[str, np.ndarray]:
        # Serialize the lookup/encode/persist sequence for true misses. Context
        # inference runs before entering this lock and between encoder batches.
        with self._candidate_lookup_lock:
            unique = list(dict.fromkeys(word for word in words if word))
            with self._cache_lock:
                vectors = {word: self.candidate_cache[word] for word in unique
                           if word in self.candidate_cache}
                for word in vectors:
                    self.candidate_cache.move_to_end(word)
            self._bump_stat("candidate_ram_hits", len(vectors))
            missing = [word for word in unique if word not in vectors]
            bundled_misses = getattr(self, "_bundled_misses", None)
            if self.bundled_candidate_store:
                query_bundled = (
                    [word for word in missing if word not in bundled_misses]
                    if bundled_misses is not None
                    else missing
                )
                supplied = self.bundled_candidate_store.get_many(query_bundled) if query_bundled else {}
                if bundled_misses is not None and query_bundled:
                    for word in query_bundled:
                        if word not in supplied:
                            bundled_misses.add(word)
                    if len(bundled_misses) > 65_536:
                        bundled_misses.clear()
            else:
                supplied = {}
            self._bump_stat("candidate_bundled_ssd_hits", len(supplied))
            pending = [word for word in missing if word not in supplied]
            persisted = self.candidate_store.get_many(pending)
            self._bump_stat("candidate_user_ssd_hits", len(persisted))
            pending = [word for word in pending if word not in persisted]
            self._bump_stat("candidate_misses", len(pending))
            self._bump_stat("candidate_hits", len(unique) - len(pending))
            supplied.update(persisted)
            deferred: list[str] = []
            if inline_allowed is not None:
                deferred = [word for word in pending if word not in inline_allowed]
                pending = [word for word in pending if word in inline_allowed]
            if max_inline_encode is not None and len(pending) > max_inline_encode:
                deferred = pending[max_inline_encode:] + deferred
                pending = pending[:max_inline_encode]
            if deferred:
                self._bump_stat("candidate_deferred_async", len(deferred))
            for start in range(0, len(pending), 16):
                batch = pending[start:start + 16]
                if getattr(self, "_morph", None) is not None and max_inline_encode is not None:
                    morph_split = getattr(self, "_morph_split", None)
                    groups = {}
                    if morph_split is not None:
                        for word in batch:
                            split = morph_split(word)
                            if split is not None:
                                groups[word] = split
                    else:
                        for word in batch:
                            tokens = list(self._morph(word))
                            if (len(tokens)>1 and "".join(t.surface for t in tokens)==word
                                and all(t.feature.pos1 in ("助詞", "助動詞") for t in tokens[1:])):
                                groups[word] = [t.surface for t in tokens]
                    parts = self.bundled_candidate_store.get_many(
                        [t for g in groups.values() for t in g]) if groups else {}
                    for word, group in groups.items():
                        if all(t in parts for t in group):
                            v = sum(parts[t] for t in group) + 2*parts[group[0]]
                            n = np.linalg.norm(v)
                            if n>1e-8:
                                supplied[word] = (v/n).astype(np.float16).astype(np.float32)
                    # Persist only vectors computed by the original encoder.
                    batch = [word for word in batch if word not in supplied]
                    if not batch:
                        continue
                embeddings = self.encode_texts(batch, max_length=24)
                # Use the same precision for new, packaged and persisted rows.
                embeddings = embeddings.astype(np.float16).astype(np.float32)
                if persist:
                    try:
                        self.candidate_store.put_many(batch, embeddings, async_write=True)
                    except TypeError:
                        self.candidate_store.put_many(batch, embeddings)
                supplied.update(zip(batch, embeddings))
            with self._cache_lock:
                self.candidate_cache.update(supplied)
                while len(self.candidate_cache) > 65_536:
                    self.candidate_cache.popitem(last=False)
            vectors.update(supplied)
        if deferred:
            self._queue_multislot_candidate_prefetch(deferred, persist=persist)
        return vectors

    def get_candidate_embedding(self, word: str) -> np.ndarray:
        """Get candidate embedding with transparent in-memory caching."""
        if getattr(self, "_slot_tokenizer", None) is not None:
            return self._multislot_candidate_embeddings([word])[word]
        with self._cache_lock:
            cached = self.candidate_cache.get(word)
        if cached is not None:
            return cached
        persisted = self.candidate_store.get_many([word]).get(word)
        if persisted is not None:
            with self._cache_lock:
                self.candidate_cache[word] = persisted
            return persisted
        emb = self.encode_texts([word], max_length=24 if self._slot_tokenizer else 16)[0]
        with self._cache_lock:
            self.candidate_cache[word] = emb
        self.candidate_store.put_many([word], emb.reshape(1, -1))
        return emb

    @staticmethod
    def _build_domain_hint(domain: str, profile: CustomInstructionProfile) -> str:
        base_hint = _DOMAIN_CONTEXT_HINTS.get(str(domain), "")
        free_hint = profile.free_context.strip() if profile else ""
        return " ".join(part for part in (base_hint, free_hint) if part).strip()

    def _hydrate_candidate_cache_async(self) -> None:
        try:
            time.sleep(0.15)
            if not self.candidate_store.enabled:
                return
            extra = self.candidate_store.load_recent(limit=50_000)
            if extra:
                items = list(extra.items())
                for start in range(0, len(items), 1000):
                    with self._cache_lock:
                        for word, vec in items[start:start + 1000]:
                            self.candidate_cache.setdefault(word, vec)
        except Exception:
            LOG.debug("background cache hydration skipped", exc_info=True)

    def set_custom_instruction(
        self, instruction: str, document_domain: Optional[str] = None
    ) -> CustomInstructionProfile:
        """Update custom instruction & rules in-place without reloading ONNX."""
        if document_domain is not None:
            self.document_domain = str(document_domain)
        self.custom_instruction = str(instruction or "").strip()
        self.custom_profile = parse_custom_instruction_profile(self.custom_instruction)
        self.custom_rules = dict(self.custom_profile.replace_rules)
        self.domain_hint = self._build_domain_hint(self.document_domain, self.custom_profile)
        with self._cache_lock:
            self.context_cache.clear()
        return self.custom_profile

    def reload_user_dictionary(
        self,
        path: Optional[str | Path] = None,
        *,
        warm_embeddings: bool = True,
    ) -> int:
        """Reload local user dictionary and immediately warm its candidate embeddings."""
        entries = load_user_dictionary(path)
        lookup = build_reading_lookup(entries)
        with self._cache_lock:
            self.user_dictionary_lookup = lookup
        if warm_embeddings and entries:
            words = [entry.word for entry in entries if entry.word]
            try:
                self.preload_candidates(words)
            except Exception:
                LOG.warning("could not pre-encode user dictionary words", exc_info=True)
        return len(entries)

    def _lookup_user_dictionary(
        self, reading: str, candidate_words: Sequence[str]
    ) -> Optional[str]:
        if not reading or not candidate_words:
            return None
        norm_reading = normalize_reading(reading)
        if not norm_reading:
            return None
        with self._cache_lock:
            registered = self.user_dictionary_lookup.get(norm_reading)
        if not registered:
            return None
        candidate_set = set(candidate_words)
        for word in registered:
            if word in candidate_set:
                return word
        return None

    def _deterministic_rank_without_context(
        self,
        prefix: str,
        suffix: str,
        reading: str,
        candidates: List[Dict[str, Any]],
        *,
        use_user_correction: bool = True,
    ) -> Optional[List[Dict[str, Any]]]:
        """Apply user corrections, user dictionary, custom instruction rules, and
        modeless width/English rules even when external sentence context is empty."""
        words = [str(c.get("text", c.get("word", ""))) for c in candidates]
        if not words:
            return None
        user_preferred = (
            self._lookup_user_correction(reading, prefix, words)
            if use_user_correction and getattr(self, "user_corrections", True) else None
        )
        user_dict_preferred = (
            self._lookup_user_dictionary(reading, words)
            if user_preferred is None and getattr(self, "user_dictionary_lookup", True) else None
        )
        custom_winner, custom_bonuses = (
            score_custom_instruction_profile(self.custom_profile, reading, words)
            if user_preferred is None and user_dict_preferred is None and self.custom_profile.has_any_rule()
            else (None, {})
        )
        explicit_preferred = user_preferred or user_dict_preferred or custom_winner

        # Fast-path: skip O(N^2) NFKC width comparisons when no candidate has fullwidth alnum.
        has_any_fullwidth = self.modeless_halfwidth and any(
            any("０" <= ch <= "９" or "Ａ" <= ch <= "Ｚ" or "ａ" <= ch <= "ｚ" for ch in w)
            for w in words
        )
        if has_any_fullwidth:
            has_japanese = any(not word.isascii() and not is_ambiguous_english(word)
                               for word in words)
            width_scores = [
                0.0 if has_japanese and is_ambiguous_english(w, reading) else modeless_width_adjustment(
                    w,
                    words,
                    modeless_halfwidth=self.modeless_halfwidth,
                    digit_style=self.custom_profile.digit_style,
                    alpha_width=self.custom_profile.alpha_width,
                )
                for w in words
            ]
        else:
            width_scores = [0.0] * len(words)
        if self.seamless_english and any(w.isascii() for w in words):
            english_scores = [
                seamless_english_adjustment(
                    w, reading, prefix, suffix, words, seamless_english=self.seamless_english
                )
                if w.isascii() else 0.0
                for w in words
            ]
        else:
            english_scores = [0.0] * len(words)
        has_custom_bonus = any(abs(v) > 1e-6 for v in custom_bonuses.values())
        has_width_signal = any(abs(v) > 1e-6 for v in width_scores)
        has_english_signal = any(v > 0.0 for v in english_scores)
        if (
            explicit_preferred is None
            and not has_custom_bonus
            and not has_english_signal
            and has_width_signal
            and (prefix or suffix)
        ):
            # When multiple semantically distinct non-kana NFKC candidates exist
            # (e.g. 中5日 vs 15日, 3時 vs 惨事), never short-circuit the AI ranker
            # solely because one candidate has a fullwidth twin (中5日 / 中５日).
            distinct_content = {
                unicodedata.normalize("NFKC", w)
                for w in words
                if w and not all("\u3040" <= ch <= "\u30ff" or ch == "ー" for ch in w)
            }
            if len(distinct_content) >= 2:
                has_width_signal = False
        has_modeless_signal = has_width_signal or has_english_signal
        if explicit_preferred is None and not has_custom_bonus and not has_modeless_signal:
            return None

        if user_preferred is not None:
            self._bump_stat("user_correction_hits")
        elif user_dict_preferred is not None:
            self._bump_stat("user_dict_hits")
        elif custom_winner is not None or has_custom_bonus:
            self._bump_stat("custom_rule_hits")
        if has_modeless_signal:
            self._bump_stat("modeless_hits")

        scored = []
        for idx, cand in enumerate(candidates):
            word = words[idx]
            original_rank = int(cand.get("rank", idx + 1))
            base = -rank_prior_penalty(original_rank - 1, 0.12)
            bonus = float(custom_bonuses.get(word, 0.0)) + width_scores[idx] + english_scores[idx]
            if explicit_preferred is not None and word == explicit_preferred:
                bonus += 10.0
            scored.append({
                "id": str(cand["id"]),
                "text": word,
                "score": float(round(base + bonus, 4)),
                "final_score": float(round(base + bonus, 4)),
                "orig_rank": original_rank,
            })
        scored.sort(key=lambda x: (x["final_score"], -x["orig_rank"]), reverse=True)
        for new_rank, item in enumerate(scored, start=1):
            item["rank"] = new_rank
        return scored

    def _bump_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._cache_stats[key] = self._cache_stats.get(key, 0) + int(delta)

    def cache_stats(self) -> Dict[str, Any]:
        """Return live cache hit/miss and safety-gate telemetry."""
        with self._stats_lock:
            stats = dict(self._cache_stats)
            timings = {name: list(values) for name, values in self._timings.items()}
        stats["model_architecture"] = getattr(self, "model_architecture", "v1")
        with self._cache_lock:
            if stats["model_architecture"] == "v2-multislot" and hasattr(self, "_multislot_cache"):
                stats["context_cache_size"] = len(self._multislot_cache)
            else:
                stats["context_cache_size"] = len(self.context_cache)
            stats["candidate_cache_size"] = len(self.candidate_cache)
            stats["user_corrections_count"] = len(self.user_corrections)
        ctx_total = stats["context_hits"] + stats["context_misses"]
        cand_total = stats["candidate_hits"] + stats["candidate_misses"]
        stats["context_hit_rate"] = round(
            (stats["context_hits"] / ctx_total) if ctx_total else 1.0, 4
        )
        stats["candidate_hit_rate"] = round(
            (stats["candidate_hits"] / cand_total) if cand_total else 1.0, 4
        )
        if stats["model_architecture"] == "v2-multislot":
            for tier in ("ram", "bundled_ssd", "user_ssd"):
                hits = stats.get(f"candidate_{tier}_hits", 0)
                stats[f"candidate_{tier}_hit_rate"] = round(hits / cand_total, 4) if cand_total else None
            stats["candidate_ssd_hit_rate"] = round(
                (stats.get("candidate_bundled_ssd_hits", 0) + stats.get("candidate_user_ssd_hits", 0))
                / cand_total, 4,
            ) if cand_total else None
            requests = stats.get("multislot_requests", 0)
            attempts = stats.get("multislot_context_onnx_started", 0)
            stats["actual_context_onnx_success_rate"] = round(
                stats.get("multislot_context_onnx_completed", 0) / attempts, 4,
            ) if attempts else None
            for counter, rate in (
                ("multislot_evaluated", "ai_evaluation_success_rate"),
                ("multislot_context_inferred", "ai_new_context_inference_rate"),
                ("multislot_abandoned_cache", "cache_abandonment_rate"),
                ("multislot_promoted", "ai_proposal_rate"),
            ):
                stats[rate] = round(stats.get(counter, 0) / requests, 4) if requests else None
        for name, values in timings.items():
            stats[name] = {"samples": len(values), "p50": round(float(np.median(values)), 3),
                           "p95": round(float(np.percentile(values, 95)), 3)} if values else None
        return stats

    def _correction_context_key(self, preceding_text: str) -> str:
        safe = select_safe_local_context(preceding_text, max_chars=16)
        return safe.strip()

    def record_user_correction(
        self,
        reading: str,
        preceding_text: str,
        preferred_surface: str,
        rejected_surface: str = "",
    ) -> None:
        """Record an explicit human override so AI respects it immediately."""
        reading = str(reading).strip()
        preferred_surface = str(preferred_surface).strip()
        rejected_surface = str(rejected_surface).strip()
        if not reading or not preferred_surface:
            return
        ctx_key = self._correction_context_key(preceding_text)
        with self._cache_lock:
            self.user_corrections[(reading, ctx_key)] = preferred_surface
        self.candidate_store.record_user_correction(
            reading, ctx_key, preferred_surface, rejected_surface
        )

    def _lookup_user_correction(
        self, reading: str, local_prefix: str, candidate_words: Sequence[str]
    ) -> Optional[str]:
        if not self.user_correction_priority or not reading or not candidate_words:
            return None
        ctx_key = self._correction_context_key(local_prefix)
        candidate_set = set(candidate_words)
        with self._cache_lock:
            exact = self.user_corrections.get((reading, ctx_key))
            if exact and exact in candidate_set:
                return exact
            # Also match a shorter suffix-aligned context key if present.
            best_len = -1
            best_surface: Optional[str] = None
            for (stored_reading, stored_ctx), surface in self.user_corrections.items():
                if stored_reading != reading or surface not in candidate_set:
                    continue
                if stored_ctx and ctx_key.endswith(stored_ctx) and len(stored_ctx) > best_len:
                    best_len = len(stored_ctx)
                    best_surface = surface
            if best_surface is not None:
                return best_surface
            fallback = self.user_corrections.get((reading, ""))
            if fallback and fallback in candidate_set:
                return fallback
        return None

    def _get_context_vectors(self, context_queries: Sequence[str]) -> np.ndarray:
        """Return LRU-cached context vectors, encoding only cache misses."""
        queries = tuple(str(query) for query in context_queries)
        with self._cache_lock:
            self.context_cache_signature = queries
            unique_queries = list(dict.fromkeys(queries))
            missing = []
            for query in unique_queries:
                if query in self.context_cache:
                    self.context_cache.move_to_end(query)
                    self._bump_stat("context_hits")
                else:
                    missing.append(query)
                    self._bump_stat("context_misses")
        if missing:
            embeddings = self.encode_texts(missing, max_length=self.context_chars)
            with self._cache_lock:
                for query, embedding in zip(missing, embeddings):
                    self.context_cache[query] = embedding
                    self.context_cache.move_to_end(query)
                while len(self.context_cache) > self.max_context_cache:
                    self.context_cache.popitem(last=False)
        if not queries:
            return np.empty((0, 384), dtype=np.float32)
        with self._cache_lock:
            return np.stack([self.context_cache[query] for query in queries], axis=0)

    def _get_cached_context_vectors(
        self, context_queries: Sequence[str]
    ) -> Optional[np.ndarray]:
        """Read context vectors without encoding or evicting the LRU cache.

        This is the Space/realtime zero-block path.  It only reads the cache;
        if every query is present it records cache hits and returns immediately.
        """
        queries = tuple(str(query) for query in context_queries)
        if not queries:
            return np.empty((0, 384), dtype=np.float32)
        with self._cache_lock:
            if any(query not in self.context_cache for query in queries):
                return None
            for query in dict.fromkeys(queries):
                self.context_cache.move_to_end(query)
                self._bump_stat("context_hits")
            return np.stack([self.context_cache[query] for query in queries], axis=0)

    def _clear_context_cache(self) -> None:
        with self._cache_lock:
            self.context_cache.clear()
            self.context_cache_signature = ()

    def _wait_for_prefetch_cache(
        self,
        context_queries: Sequence[str],
        candidate_words: Sequence[str],
        *,
        timeout_seconds: float = 0.35,
    ) -> bool:
        """Wait for an already-running prefetch, without doing model work here."""
        contexts = tuple(str(query) for query in context_queries)
        words = tuple(str(word) for word in candidate_words if str(word))
        deadline = time.perf_counter() + max(0.0, float(timeout_seconds))

        while True:
            with self._cache_lock:
                ready = (
                    all(query in self.context_cache for query in contexts)
                    and all(word in self.candidate_cache for word in words)
                )
            if ready:
                return True

            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return False
            with self._prefetch_condition:
                context_needed = any(
                    query not in self.context_cache for query in contexts
                )
                candidate_needed = any(
                    word not in self.candidate_cache for word in words
                )
                context_active = (
                    self._context_prefetch_worker is not None
                    and self._context_prefetch_worker.is_alive()
                ) or self._pending_context_prefetch is not None
                candidate_active = (
                    self._candidate_prefetch_worker is not None
                    and self._candidate_prefetch_worker.is_alive()
                ) or self._pending_candidate_prefetch is not None
                if ((not context_needed or not context_active) and
                        (not candidate_needed or not candidate_active)):
                    return False
                self._prefetch_condition.wait(timeout=remaining)

    def _prefetch_active(self) -> bool:
        """Return whether a background prefetch is queued or running."""
        with self._prefetch_condition:
            return (
                self._pending_context_prefetch is not None
                or self._pending_candidate_prefetch is not None
                or (self._context_prefetch_worker is not None
                    and self._context_prefetch_worker.is_alive())
                or (self._candidate_prefetch_worker is not None
                    and self._candidate_prefetch_worker.is_alive())
            )

    def _candidate_vocabulary_path(self) -> Optional[Path]:
        override = os.environ.get("YAMATANA_CANDIDATE_VOCABULARY")
        if override:
            path = Path(override)
            if path.exists():
                return path
        return _resolve_first((
            "data/candidate_vocabulary.txt",
            "data/massive_homophone_database.json",
        ))

    def _iter_candidate_vocabulary(self):
        """Yield unique surfaces from the packaged candidate vocabulary."""
        path = self._candidate_vocabulary_path()
        if path is None:
            return
        seen: set[str] = set()
        try:
            if path.suffix.lower() == ".json":
                with path.open("r", encoding="utf-8") as handle:
                    database = json.load(handle)
                for entry in database.values():
                    for candidate in entry.get("candidates", []):
                        word = str(candidate).strip()
                        if word and word not in seen:
                            seen.add(word)
                            yield word
                return
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    word = line.strip()
                    if word and not word.startswith("#") and word not in seen:
                        seen.add(word)
                        yield word
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError) as exc:
            LOG.warning("could not read candidate vocabulary %s: %s", path, exc)

    def _mark_live_activity(self) -> None:
        """Record recent interactive IME traffic so background warmup yields."""
        self._last_live_activity_at = time.monotonic()

    def _warm_candidate_dictionary(self) -> None:
        max_length = 24 if getattr(self, "model_architecture", "v1") == "v2-multislot" else 16
        """Fill the persistent candidate dictionary opportunistically."""
        # Let startup and initial interactive typing settle before doing bulk work.
        time.sleep(2.0)
        if not self.candidate_store.enabled:
            LOG.warning("candidate dictionary warmup skipped: persistent store unavailable")
            return
        is_gpu = getattr(self, "device", "cpu") == "gpu"
        batch_size = 256 if is_gpu else 16
        configured_warmup = os.environ.get("YAMATANA_CANDIDATE_WARMUP_LIMIT")
        effective_limit = self.candidate_warmup_limit
        if not is_gpu and configured_warmup is None:
            # Top 25k candidates already achieve ~100% cache hit rate on daily
            # Japanese input; avoid pegging CPU for 20+ minutes on 500k rare words.
            effective_limit = min(effective_limit, 25_000)
        batch: list[str] = []
        seen_count = 0
        try:
            for word in self._iter_candidate_vocabulary():
                if seen_count >= effective_limit:
                    break
                batch.append(word)
                seen_count += 1
                if len(batch) < batch_size:
                    continue
                self._wait_for_live_prefetch()
                missing = self.candidate_store.missing_words(batch)
                if missing:
                    self.candidate_store.put_many(
                        missing, self.encode_texts(missing, max_length=max_length)
                    )
                    if not is_gpu:
                        # Keep idle background CPU gentle and prevent _model_lock starvation.
                        time.sleep(0.20)
                batch.clear()
            if batch:
                self._wait_for_live_prefetch()
                missing = self.candidate_store.missing_words(batch)
                if missing:
                    self.candidate_store.put_many(
                        missing, self.encode_texts(missing, max_length=max_length)
                    )
            LOG.info(
                "candidate dictionary warmup complete: %s words, persistent=%s, stored=%s",
                seen_count, self.candidate_store.enabled, self.candidate_store.count(),
            )
        except Exception:
            LOG.exception("candidate dictionary warmup failed")

    def _wait_for_live_prefetch(self) -> None:
        """Yield bulk work while live typing or prefetch is active."""
        while True:
            with self._prefetch_condition:
                active = (
                    self._pending_context_prefetch is not None
                    or self._pending_candidate_prefetch is not None
                    or (self._context_prefetch_worker is not None
                        and self._context_prefetch_worker.is_alive())
                    or (self._candidate_prefetch_worker is not None
                        and self._candidate_prefetch_worker.is_alive())
                )
            last_activity = getattr(self, "_last_live_activity_at", 0.0)
            recently_typing = last_activity > 0.0 and (time.monotonic() - last_activity) < 3.0
            if not active and not recently_typing:
                return
            time.sleep(0.05)

    def compute_length_and_mora_penalty(self, word: str, reading: str) -> float:
        """Penalize candidate words whose character length departs from expected reading."""
        if not reading or not word:
            return 0.0
        mora = estimate_mora_length(reading)
        kanji_count = sum(1 for c in word if _CJK_RE.match(c))
        word_len = len(word)

        penalty = 0.0
        expected_kanji = max(1, int(math.ceil(mora / 2.0)))
        if kanji_count > expected_kanji + 1:
            penalty += (kanji_count - expected_kanji) * 0.25

        if word_len > mora + 2:
            penalty += (word_len - mora - 1) * 0.20

        return penalty

    def compute_grammatical_particle_bonus(self, prefix: str, word: str) -> float:
        """Apply linguistic rules for case particles (格助詞) and delicate homophones."""
        bonus = 0.0
        p = prefix.strip()
        if not p or not word:
            return 0.0

        # Rule 1: Accusative [〜を] takes Transitive verbs (他動詞)
        if p.endswith("を") or p.endswith("を、"):
            if word in {"空ける", "揚げる", "治す", "収める", "決裁", "精算", "清算", "校正", "制作", "映す", "侵す"}:
                bonus += 0.20
            if word in {"明ける", "上がる", "直る", "治まる"}:
                bonus -= 0.35

        # Rule 2: Nominative [〜が] takes Intransitive verbs (自動詞)
        if p.endswith("が") or p.endswith("が、"):
            if word in {"明ける", "上がる", "直る", "治まる", "降る", "鳴る", "開く", "閉まる"}:
                bonus += 0.20
            if word in {"空ける", "揚げる", "治す", "収める"}:
                bonus -= 0.35

        # Rule 3: Locative/Directional [〜に]
        if p.endswith("に") or p.endswith("に、"):
            if word in {"移行", "参加", "行く", "着く", "入る", "住む", "写す"}:
                bonus += 0.15
            if word in {"以降"}:
                bonus -= 0.30

        # Rule 4: Deliberate homophone contextual pairs
        if "クラウド" in p or "サーバー" in p or "システム" in p or "環境" in p:
            if word == "移行":
                bonus += 0.30
            elif word == "以降":
                bonus -= 0.25

        if "稟議" in p or "役員" in p or "上長" in p or "申請" in p or "承認" in p:
            if word == "決裁":
                bonus += 0.35
            elif word == "決済":
                bonus -= 0.25

        if "病気" in p or "風邪" in p or "怪我" in p or "医師" in p or "薬" in p:
            if word == "治す":
                bonus += 0.35
            elif word == "直す":
                bonus -= 0.25

        if "顔" in p or "目" in p or "口" in p or "耳" in p:
            if word == "鼻":
                bonus += 0.35
            elif word == "花":
                bonus -= 0.25

        if "法律" in p or "制度" in p or "改正" in p or "条例" in p:
            if word == "施行":
                bonus += 0.35
            elif word == "思考":
                bonus -= 0.25

        if "天気" in p or "雨" in p or "雪" in p or "空" in p or "外" in p:
            if word == "降る":
                bonus += 0.35
            elif word == "フル":
                bonus -= 0.30

        return bonus

    def _score_segment_candidates(
        self,
        prefix: str,
        suffix: str,
        reading: str,
        candidates: List[Dict[str, Any]],
        ctx_vector: np.ndarray,
        *,
        allow_encode: bool = True,
    ) -> Optional[List[Dict[str, Any]]]:
        words = [str(c.get("text", c.get("word", ""))) for c in candidates]
        if allow_encode:
            self.preload_candidates(words)
        with self._cache_lock:
            missing = (words if not allow_encode
                       else [word for word in words if word])
            if any(word not in self.candidate_cache for word in missing):
                self._bump_stat("candidate_misses")
                return None
            self._bump_stat("candidate_hits", len(words))

        cand_vectors = np.stack([self.get_candidate_embedding(w) for w in words], axis=0)  # (K, 384)
        cos_sims = np.dot(cand_vectors, ctx_vector)  # (K,)
        user_preferred = self._lookup_user_correction(reading, prefix, words)
        if user_preferred is not None:
            self._bump_stat("user_correction_hits")
        user_dict_preferred = (
            self._lookup_user_dictionary(reading, words) if user_preferred is None else None
        )
        if user_dict_preferred is not None:
            self._bump_stat("user_dict_hits")
        custom_winner, custom_bonuses = (
            score_custom_instruction_profile(self.custom_profile, reading, words)
            if user_preferred is None and user_dict_preferred is None
            else (None, {})
        )
        if custom_winner is not None or any(abs(v) > 1e-6 for v in custom_bonuses.values()):
            self._bump_stat("custom_rule_hits")
        explicit_preferred = user_preferred or user_dict_preferred or custom_winner

        scored_candidates = []
        any_modeless = False
        for idx, cand in enumerate(candidates):
            word = words[idx]
            original_rank = int(cand.get("rank", idx + 1))
            raw_sim = float(cos_sims[idx])

            gram_bonus = self.compute_grammatical_particle_bonus(prefix, word)
            context_bonus = (
                contextual_candidate_bonus(prefix, suffix, word)
                if self.enable_lexical_grounding
                else 0.0
            )
            style_bonus = (
                0.0
                if self.custom_profile.digit_style in {"full", "kanji"}
                else orthographic_style_bonus(word, words) * 0.65
            )
            loanword_adj = (
                0.0
                if self.custom_profile.script_style in {"english", "japanese_no_katakana"}
                else loanword_context_adjustment(word, reading, prefix, suffix, words)
            )
            width_adj = modeless_width_adjustment(
                word,
                words,
                modeless_halfwidth=self.modeless_halfwidth,
                digit_style=self.custom_profile.digit_style,
                alpha_width=self.custom_profile.alpha_width,
            )
            english_adj = seamless_english_adjustment(
                word, reading, prefix, suffix, words, seamless_english=self.seamless_english
            )
            if self.seamless_english and is_ambiguous_english(word, reading) and any(
                not other.isascii() and not is_ambiguous_english(other) for other in words
            ):
                evidence = contextual_english_evidence(word, prefix, suffix)
                english_adj += 1.0 * evidence if evidence else -0.6
            if abs(width_adj) > 1e-6 or english_adj > 0.0:
                any_modeless = True
            idiom_penalty = idiom_numeral_corruption_penalty(word, words)
            mora_penalty = self.compute_length_and_mora_penalty(word, reading)
            # Never penalize a hiragana Mozc rank-1 candidate unless a clear
            # loanword katakana alternative exists (e.g. ぱそこん -> パソコン).
            if idx == 0 and _HIRAGANA_RE.fullmatch(word):
                has_loanword_alt = any(is_likely_loanword_katakana(w) for w in words[1:])
                reading_penalty = (
                    reading_identity_penalty(word, reading, words) if has_loanword_alt else 0.0
                )
            else:
                reading_penalty = reading_identity_penalty(word, reading, words)
            katakana_penalty = (
                katakana_passthrough_penalty(word, reading, words)
                if self.katakana_guard
                else 0.0
            )
            # Sublinear Mozc rank prior: preserves a correct Mozc rank-1 candidate
            # against tiny cosine noise while letting genuine homophone/loanword
            # context matches win cleanly.
            rank_prior = -rank_prior_penalty(original_rank - 1, 0.08)
            custom_bonus = float(custom_bonuses.get(word, 0.0))
            user_bonus = 10.0 if (explicit_preferred is not None and word == explicit_preferred) else 0.0

            final_score = (
                raw_sim * 2.0
                + gram_bonus
                + context_bonus
                + style_bonus
                + loanword_adj
                + width_adj
                + english_adj
                + custom_bonus
                - idiom_penalty
                - mora_penalty
                - reading_penalty
                - katakana_penalty
                + rank_prior
                + user_bonus
            )

            scored_item = dict(cand)
            scored_item["score"] = round(raw_sim, 4)
            scored_item["final_score"] = round(final_score, 4)
            scored_item["cosine_sim"] = round(raw_sim, 4)
            scored_item["gram_bonus"] = round(gram_bonus, 4)
            scored_item["context_bonus"] = round(context_bonus, 4)
            scored_item["mora_penalty"] = round(mora_penalty, 4)
            scored_item["reading_penalty"] = round(reading_penalty, 4)
            scored_item["katakana_penalty"] = round(katakana_penalty, 4)
            scored_item["user_bonus"] = round(user_bonus, 4)
            scored_candidates.append(scored_item)

        if any_modeless:
            self._bump_stat("modeless_hits")
        scored_candidates.sort(key=lambda x: x["final_score"], reverse=True)

        # Hard safety guards (skipped if the user explicitly taught a preference,
        # or if modeless half-width / English promotion intentionally won):
        # 1. Never corrupt natural hiragana functional words / inflectional stems
        #    (e.g. し+ている -> 知, 何し+ている -> 何知, ので -> 野出, 精度改善 -> 精度かいぜん).
        # 2. Never demote an inflected kanji phrase or compound to raw katakana
        #    (e.g. 雨だ -> アメダ, 精度改善 -> 精度カイゼン), while preserving loanwords.
        if explicit_preferred is None and not any_modeless and scored_candidates and words:
            mozc_top_word = words[0]
            top_word = str(scored_candidates[0].get("text", scored_candidates[0].get("word", "")))
            if should_protect_hiragana_mozc_top(
                top_word, mozc_top_word, reading, suffix
            ):
                mozc_idx = next(
                    (
                        i for i, item in enumerate(scored_candidates)
                        if str(item.get("text", item.get("word", ""))) == mozc_top_word
                    ),
                    None,
                )
                if mozc_idx is not None and mozc_idx > 0:
                    promoted = scored_candidates.pop(mozc_idx)
                    scored_candidates.insert(0, promoted)
            elif self.katakana_guard and should_block_katakana_demotion(
                top_word, mozc_top_word, reading, words
            ):
                self._bump_stat("katakana_blocks")
                safe_index = next(
                    (
                        i for i, item in enumerate(scored_candidates)
                        if not should_block_katakana_demotion(
                            str(item.get("text", item.get("word", ""))),
                            mozc_top_word,
                            reading,
                            words,
                        )
                    ),
                    None,
                )
                if safe_index is not None and safe_index > 0:
                    promoted = scored_candidates.pop(safe_index)
                    scored_candidates.insert(0, promoted)

        for new_rank, item in enumerate(scored_candidates, start=1):
            item["rank"] = new_rank
            item["score"] = float(item["final_score"])
        return scored_candidates

    def rank(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Rank a single conversion segment using safe local context and dot-product."""
        started = time.perf_counter()
        request_id = request.get("request_id", 0)
        prefix = str(request.get("preceding_text", request.get("prefix", "")))
        suffix = str(request.get("following_text", request.get("suffix", "")))
        reading = str(request.get("read", request.get("reading", "")))
        candidates = request.get("candidates", [])

        if not candidates:
            return {"request_id": request_id, "candidates": []}

        # 1. Safe Bidirectional Context Selection
        local_prefix = select_safe_local_context(prefix, max_chars=self.context_chars)
        context_query = compose_context_query(
            prefix, suffix, max_chars=self.context_chars, domain_hint=self.domain_hint
        )

        # Zero or ambiguous context safety gate (do not wipe LRU cache!).
        # Still honor explicit user corrections, user dictionary, custom
        # instruction rules, and modeless half-width/English preferences.
        if not context_query or content_signal_length(context_query) < 2:
            deterministic = self._deterministic_rank_without_context(
                local_prefix, suffix, reading, candidates
            )
            if deterministic is not None:
                return {
                    "request_id": request_id,
                    "candidates": [
                        {
                            "id": str(item["id"]),
                            "score": float(item["score"]),
                            "rank": int(item["rank"]),
                        }
                        for item in deterministic
                    ],
                }
            clean_fallback = [
                {
                    "id": str(c["id"]),
                    "score": float(c.get("score", -int(c.get("rank", idx + 1)))),
                    "rank": int(c.get("rank", idx + 1)),
                }
                for idx, c in enumerate(candidates)
            ]
            return {
                "request_id": request_id,
                "candidates": clean_fallback,
            }

        # 2. Context Vector Encoding (or predictor-prefetched cache hit)
        ctx_vector = self._get_context_vectors([context_query])[0]

        # 3. Dot-Product Scoring
        scored = self._score_segment_candidates(local_prefix, suffix, reading, candidates, ctx_vector)

        clean_scored = [
            {
                "id": str(c["id"]),
                "score": float(c["score"]),
                "rank": int(c["rank"]),
            }
            for c in scored
        ]
        return {
            "request_id": request_id,
            "candidates": clean_scored,
        }

    def rank_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Rank multiple segments simultaneously using ONE-SHOT batch context encoding and ALL-DOT-PRODUCT."""
        request_id = request.get("request_id", "batch")
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request_id, "segments": []}

        # 1. Collect safe context for every segment.  Keep a stable query key
        # for each segment so a batch-size change does not evict a still-valid
        # prefetched context vector.
        context_queries = []
        safe_prefixes = []
        for seg in segments:
            p = str(seg.get("preceding_text", ""))
            safe_p = select_safe_local_context(p, max_chars=self.context_chars)
            safe_prefixes.append(safe_p)
            context_queries.append(
                safe_p if content_signal_length(safe_p) >= 2 else "文脈"
            )

        # 2. ONE-SHOT Context Matrix Encoding for misses only.
        context_matrix = self._get_context_vectors(context_queries)

        # 3. Batch Dot-Product Scoring for ALL segments
        output_segments = []

        for s_idx, seg in enumerate(segments):
            seg_id = seg.get("id", f"s{s_idx}")
            reading = str(seg.get("read", ""))
            candidates = seg.get("candidates", [])
            ctx_vec = context_matrix[s_idx]
            local_prefix = safe_prefixes[s_idx]
            suffix = str(seg.get("following_text", ""))

            if not local_prefix or not candidates or content_signal_length(local_prefix) < 2:
                winner_id = str(candidates[0].get("id", "c0")) if candidates else ""
                output_segments.append({
                    "id": seg_id,
                    "winner_id": winner_id,
                    "confidence": 0.5,
                })
                continue

            scored = self._score_segment_candidates(local_prefix, suffix, reading, candidates, ctx_vec)

            # Softmax confidence scaled by temperature factor (x4) so sharp margin yields >0.65
            scores = [float(item["final_score"]) * 4.0 for item in scored]
            max_s = max(scores)
            exp_s = [math.exp(s - max_s) for s in scores]
            sum_exp = sum(exp_s)
            confidence = (exp_s[0] / sum_exp) if sum_exp > 0 else 0.5
            confidence = max(0.0, min(1.0, float(confidence)))

            output_segments.append({
                "id": seg_id,
                "winner_id": str(scored[0]["id"]),
                "confidence": round(confidence, 4),
            })

        return {
            "request_id": request_id,
            "segments": output_segments,
        }

    @staticmethod
    def _prefetch_response(request: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "request_id": request.get("request_id", "prefetch"),
            "segments": [
                {
                    "id": str(seg["id"]),
                    "winner_id": str(seg["candidates"][0]["id"]),
                    "confidence": 0.0,
                }
                for seg in request.get("segments", [])
            ],
        }

    def prefetch_context_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Warm only context vectors for the current conversion snapshot."""
        request_id = request.get("request_id", "prefetch")
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request_id, "segments": []}

        context_queries = []
        for seg in segments:
            safe_prefix = select_safe_local_context(
                str(seg.get("preceding_text", "")), max_chars=self.context_chars
            )
            context_queries.append(
                safe_prefix if content_signal_length(safe_prefix) >= 2 else "文脈"
            )
        signature = tuple(context_queries)
        with self._cache_lock:
            self._context_prefetch_signature = signature
        self._get_context_vectors(context_queries)
        return self._prefetch_response(request)

    def prefetch_candidate_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Warm only candidate vectors; context encoding is never triggered."""
        segments = request.get("segments", [])
        if not segments:
            return {"request_id": request.get("request_id", "prefetch"),
                    "segments": []}
        candidate_words = [
            str(candidate.get("text", candidate.get("word", "")))
            for seg in segments
            for candidate in seg.get("candidates", [])
            if str(candidate.get("text", candidate.get("word", "")))
        ]
        self.preload_candidates(candidate_words)
        return self._prefetch_response(request)

    def prefetch_batch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Backward-compatible combined prefetch for older Mozc binaries."""
        self.prefetch_context_batch(request)
        return self.prefetch_candidate_batch(request)

    def prefetch_batch_async(self, request: Dict[str, Any]) -> None:
        """Queue both sides for compatibility with older clients."""
        self.prefetch_context_batch_async(request)
        self.prefetch_candidate_batch_async(request)

    def prefetch_context_batch_async(self, request: Dict[str, Any]) -> None:
        """Queue the newest context snapshot without blocking the pipe."""
        self._queue_prefetch(request, context=True)

    def prefetch_candidate_batch_async(self, request: Dict[str, Any]) -> None:
        """Queue the newest candidate range without blocking the pipe."""
        self._queue_prefetch(request, context=False)

    def _queue_prefetch(self, request: Dict[str, Any], *, context: bool) -> None:
        with self._prefetch_condition:
            if context:
                self._pending_context_prefetch = request
                worker = self._context_prefetch_worker
            else:
                self._pending_candidate_prefetch = request
                worker = self._candidate_prefetch_worker
            if worker is not None and worker.is_alive():
                return
            worker = threading.Thread(
                target=self._run_pending_prefetch,
                args=(context,),
                name="yamatana-context-prefetch" if context
                else "yamatana-candidate-prefetch",
                daemon=True,
            )
            if context:
                self._context_prefetch_worker = worker
            else:
                self._candidate_prefetch_worker = worker
            worker.start()

    def _run_pending_prefetch(self, context: bool) -> None:
        while True:
            with self._prefetch_state_lock:
                if context:
                    request = self._pending_context_prefetch
                    self._pending_context_prefetch = None
                else:
                    request = self._pending_candidate_prefetch
                    self._pending_candidate_prefetch = None
            if request is None:
                with self._prefetch_condition:
                    if context:
                        self._context_prefetch_worker = None
                    else:
                        self._candidate_prefetch_worker = None
                    self._prefetch_condition.notify_all()
                return
            try:
                if context:
                    self.prefetch_context_batch(request)
                else:
                    self.prefetch_candidate_batch(request)
            except Exception:
                LOG.exception(
                    "%s prefetch failed",
                    "context" if context else "candidate",
                )
            finally:
                with self._prefetch_condition:
                    self._prefetch_condition.notify_all()
