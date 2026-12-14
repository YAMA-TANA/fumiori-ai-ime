"""Speculatively score Mozc surfaces while the caller runs Multi-Slot on CPU."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import logging
import os
from pathlib import Path
from threading import Event, RLock
from time import monotonic
from .repairs import hints

LOG = logging.getLogger(__name__)


def model_directory(settings):
    if settings.get("compute_mode") == "cpu" or os.getenv("FUMIORI_PARALLEL") == "0":
        return None
    path = Path(
        os.getenv("FUMIORI_GPT_DIR")
        or Path(__file__).resolve().parents[1] / "models/gpt"
    )
    return path if (path / "model.safetensors").is_file() else None


class Memo:
    """Share only the scores for this request between speculation and refinement."""

    def __init__(self, backend):
        self.backend = backend
        self.values = {}

    def score(self, texts, *, base_hint=None):
        missing = list(dict.fromkeys(t for t in texts if t not in self.values))
        if missing:
            if base_hint is not None:
                try:
                    vals = self.backend.score(missing, base_hint=base_hint)
                except TypeError:
                    vals = self.backend.score(missing)
            else:
                vals = self.backend.score(missing)
            self.values.update(zip(missing, vals))
        return [self.values[t] for t in texts]


def search_depth(slots, reading, left):
    # A single homophone list has no combinatorial expansion.
    if len(slots) == 1 and 0 < len(left) <= 8 and len(reading) <= 12:
        return 20 if any(hints(reading, left)) else 16
    if len(slots) <= 6 and any(hints(reading, left)):
        return 20
    return 8


def split_choice(text, slots):
    # Prefix-sharing candidates require backtracking. Reject ambiguous paths.
    paths = {0: ()}
    for slot in slots:
        following = {}
        for pos, path in paths.items():
            for i, word in enumerate(slot):
                if word and text.startswith(word, pos):
                    end = pos + len(word)
                    following[end] = (
                        None if path is None or end in following else path + (i,)
                    )
        paths = following
    return paths.get(len(text))


class Request:
    def __init__(self, reading, left, slots, budget):
        self.reading, self.left, self.slots = reading, left, slots
        self.deadline = monotonic() + budget
        self.ready = Event()
        self.cancelled = Event()
        self.prior = None
        self.scored = False

    def run(self, selector):
        if self.cancelled.is_set() or monotonic() >= self.deadline:
            return None
        local = copy(selector)
        local.backend = Memo(selector.backend)
        local.readings = [seg["read"] for seg in self.segments]
        first = self.prior or "".join(row[0] for row in self.slots)
        if hasattr(local, "prepare") and hasattr(local, "select"):
            plan = local.prepare(self.reading, self.left, self.slots, first)
            if (
                not self.ready.wait(max(0, self.deadline - monotonic()))
                or self.cancelled.is_set()
            ):
                return None
            return local.select(plan, self.prior)
        answer = local.choose(self.reading, self.left, self.slots, first)
        if (
            not self.ready.wait(max(0, self.deadline - monotonic()))
            or self.cancelled.is_set()
        ):
            return None
        if self.prior != first:
            answer = local.choose(self.reading, self.left, self.slots, self.prior)
        return answer

    def cancel(self):
        self.cancelled.set()
        self.ready.set()
        self.future.cancel()
        with self.owner.lock:
            if self.owner.last is self:
                self.owner.last = None

    def finish(self, rows):
        indices = [
            next(i for i, c in enumerate(s["candidates"]) if c["id"] == r["winner_id"])
            for s, r in zip(self.segments, rows)
        ]
        self.prior = "".join(slot[i] for slot, i in zip(self.slots, indices))
        self.ready.set()
        try:
            answer = self.future.result(timeout=max(0, self.deadline - monotonic()))
            if self.cancelled.is_set():
                return None
        except Exception:
            if self.future.done() and not self.future.cancelled():
                LOG.warning("GPU scoring failed, keeping CPU result", exc_info=True)
            return None
        finally:
            self.cancel()
        self.scored = bool(answer)
        if not answer or answer == self.prior:
            return None
        depth = search_depth(self.slots, self.reading, self.left)
        choice = split_choice(answer, [row[:depth] for row in self.slots])
        if not choice:
            return None
        for i, (old, new) in enumerate(zip(indices, choice)):
            if old == new:
                continue
            segment = self.segments[i]
            if any(
                segment["candidates"][k].get("typing_correction") for k in (old, new)
            ):
                return None
        return choice


class ParallelScorer:
    def __init__(self, directory):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ime-cuda")
        self.lock = RLock()
        self.last = None
        self.loaded = self.pool.submit(self._load, directory)

    @staticmethod
    def _load(directory):
        try:
            from .cuda_selector import load

            selector = load(directory)
            LOG.info("Fumiori 2.8.0 CUDA rescoring ready")
            return selector
        except Exception:
            LOG.warning("CUDA unavailable, continuing with CPU", exc_info=True)
            return None

    def start(self, segments, words, left, budget):
        if not self.loaded.done() or self.loaded.result() is None:
            return None
        if any(not row or not all(row) for row in words):
            return None
        if sum(max(map(len, row)) for row in words) > 128:
            return None
        job = Request("".join(s["read"] for s in segments), left, words, budget)
        job.segments = segments
        job.owner = self
        with self.lock:
            if self.last is not None:
                self.last.cancel()
            job.future = self.pool.submit(job.run, self.loaded.result())
            self.last = job
        return job
