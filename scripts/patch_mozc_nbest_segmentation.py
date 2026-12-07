"""Patch Mozc Converter to add AI-guided N-best & local boundary segmentation reranking.

Idempotently patches:
- src/converter/converter.h
- src/converter/converter.cc
- src/converter/BUILD.bazel
"""

from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        return text
    if old not in text:
        raise RuntimeError(f"unexpected Mozc source while patching {label}")
    return text.replace(old, new, 1)


NBEST_SEG_HELPERS = r"""
#include "rewriter/ai_ranker_client.h"

#include <cstdlib>
#include <deque>
#include <mutex>
#include <set>
#include <unordered_map>

namespace {

std::wstring ResolveAiRankerPipeName() {
  std::wstring pipe_name = L"\\\\.\\pipe\\ai_ime_ranker";
#ifdef _WIN32
  if (const wchar_t* override_pipe = _wgetenv(L"YAMATANA_RANKER_PIPE")) {
    const std::wstring candidate(override_pipe);
    if (candidate.starts_with(L"\\\\.\\pipe\\") && candidate.size() > 9) {
      pipe_name = candidate;
    }
  }
#endif
  return pipe_name;
}

class AiSegDecisionCache {
 public:
  bool Get(const std::string& key, std::vector<uint8_t>* sizes) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = map_.find(key);
    if (it == map_.end()) return false;
    *sizes = it->second;
    return true;
  }

  void Put(const std::string& key, std::vector<uint8_t> sizes) {
    std::lock_guard<std::mutex> lock(mu_);
    if (map_.find(key) == map_.end()) {
      order_.push_back(key);
      if (order_.size() > 256) {
        map_.erase(order_.front());
        order_.pop_front();
      }
    }
    map_[key] = std::move(sizes);
  }

 private:
  std::mutex mu_;
  std::unordered_map<std::string, std::vector<uint8_t>> map_;
  std::deque<std::string> order_;
};

AiSegDecisionCache& SharedAiSegCache() {
  static AiSegDecisionCache* const cache = new AiSegDecisionCache();
  return *cache;
}

}  // namespace
"""

NBEST_SEG_METHOD = r"""
bool Converter::MaybeApplyAiNBestSegmentation(const ConversionRequest& request,
                                              Segments* segments) const {
  if (segments == nullptr || segments->resized() ||
      request.request_type() != ConversionRequest::CONVERSION) {
    return false;
  }
  const bool live = request.options().used_in_predictor_realtime_conversion;
  if (request.options().skip_slow_rewriters && !live) {
    return false;
  }
  const size_t nseg = segments->conversion_segments_size();
  if (nseg < 2 || nseg > 12) {
    return false;
  }

  std::string full_key;
  std::vector<uint8_t> base_sizes;
  base_sizes.reserve(nseg);
  size_t total_chars = 0;
  for (size_t i = 0; i < nseg; ++i) {
    const Segment& seg = segments->conversion_segment(i);
    if (seg.candidates_size() == 0) return false;
    full_key.append(seg.key());
    const size_t clen = Util::CharsLen(seg.key());
    if (clen == 0 || clen > 64) return false;
    base_sizes.push_back(static_cast<uint8_t>(clen));
    total_chars += clen;
  }
  if (total_chars < 5 || total_chars > 48) {
    return false;
  }

  std::string preceding_text(request.context().preceding_text());
  if (preceding_text.empty()) {
    preceding_text = segments->history_value();
  }
  const std::string trailing_text(request.context().following_text());
  const std::wstring pipe_name = ResolveAiRankerPipeName();
  const std::string cache_key =
      std::string(pipe_name.begin(), pipe_name.end()) + "\x1f" +
      preceding_text + "\x1f" + full_key;

  auto apply_sizes = [&](const std::vector<uint8_t>& winner_sizes) -> bool {
    if (winner_sizes.empty() || winner_sizes == base_sizes) {
      return false;
    }
    const size_t history_size = segments->history_segments_size();
    if (!segments->Resize(history_size, winner_sizes)) {
      return false;
    }
    if (!immutable_converter_->Convert(request.options(), segments)) {
      return false;
    }
    segments->set_resized(false);
    for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
      segments->mutable_conversion_segment(i)->set_segment_type(Segment::FREE);
    }
    return true;
  };

  std::vector<uint8_t> cached_sizes;
  if (SharedAiSegCache().Get(cache_key, &cached_sizes)) {
    return apply_sizes(cached_sizes);
  }

  // Never run synchronous boundary probes or RankPaths IPC on the live
  // keystroke thread. Live conversion must remain 100% non-blocking; cached
  // boundary decisions (above) still apply in <0.01ms, and Space conversion
  // runs the full N-best path check.
  if (live) {
    return false;
  }

  // Compute per-char wcost to spot awkward/rare segments in 0.0001ms.
  std::vector<std::pair<int, size_t>> ranked_segs;
  ranked_segs.reserve(nseg);
  for (size_t i = 0; i < nseg; ++i) {
    const int wc = segments->conversion_segment(i).candidate(0).wcost;
    const int clen = std::max<int>(1, static_cast<int>(base_sizes[i]));
    ranked_segs.emplace_back(wc / clen, i);
  }
  std::sort(ranked_segs.begin(), ranked_segs.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

  // Collect distinct candidate segment boundary vectors.
  std::vector<std::vector<uint8_t>> candidate_boundaries;
  std::set<std::vector<uint8_t>> seen;
  seen.insert(base_sizes);

  const std::vector<std::string> full_chars = Util::SplitStringToUtf8Chars(full_key);
  auto is_bad_seg_head = [](const std::string& ch) -> bool {
    static const char* const kBad[] = {
        "っ", "ゃ", "ゅ", "ょ", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ", "ん", "ー",
    };
    for (const char* b : kBad) {
      if (ch == b) return true;
    }
    return false;
  };

  auto add_boundary = [&](std::vector<uint8_t> sizes) {
    if (sizes.empty() || sizes.size() > 14) return;
    size_t sum = 0;
    for (uint8_t s : sizes) {
      if (s == 0) return;
      if (sum < full_chars.size() && is_bad_seg_head(full_chars[sum])) return;
      sum += s;
    }
    if (sum != total_chars) return;
    if (seen.insert(sizes).second) {
      candidate_boundaries.push_back(std::move(sizes));
    }
  };

  // Source A (Highest priority): Local +/-1 char boundary shifts around the
  // top-3 highest wcost/char segments.
  {
    const size_t inspect_shifts = std::min<size_t>(3, ranked_segs.size());
    for (size_t r = 0; r < inspect_shifts; ++r) {
      const size_t i = ranked_segs[r].second;
      // Shift left boundary right (+1): e.g. "くも|がすを" -> "くもが|すを", "それ|であってる" -> "それで|あってる"
      if (i > 0 && base_sizes[i] >= 2) {
        auto s = base_sizes;
        s[i - 1] += 1;
        s[i] -= 1;
        add_boundary(std::move(s));
      }
      // Shift left boundary left (-1): e.g. "あけたままで|かけた" -> "あけたまま|でかけた"
      if (i > 0 && base_sizes[i - 1] >= 2) {
        auto s = base_sizes;
        s[i - 1] -= 1;
        s[i] += 1;
        add_boundary(std::move(s));
      }
      // Shift right boundary right (+1)
      if (i + 1 < nseg && base_sizes[i + 1] >= 2) {
        auto s = base_sizes;
        s[i] += 1;
        s[i + 1] -= 1;
        add_boundary(std::move(s));
      }
      // Shift right boundary left (-1)
      if (i + 1 < nseg && base_sizes[i] >= 2) {
        auto s = base_sizes;
        s[i] -= 1;
        s[i + 1] += 1;
        add_boundary(std::move(s));
      }
    }
    // Merge / split for the top-2 highest wcost/char segments.
    const size_t inspect_ms = std::min<size_t>(2, ranked_segs.size());
    for (size_t r = 0; r < inspect_ms; ++r) {
      const size_t i = ranked_segs[r].second;
      if (i > 0 && base_sizes[i - 1] + base_sizes[i] <= 10) {
        auto s = base_sizes;
        s[i - 1] = static_cast<uint8_t>(s[i - 1] + s[i]);
        s.erase(s.begin() + static_cast<ptrdiff_t>(i));
        add_boundary(std::move(s));
      }
      if (base_sizes[i] >= 4 && base_sizes[i] <= 12) {
        for (uint8_t split_at : {uint8_t{2}, uint8_t{3}, uint8_t{4}}) {
          if (split_at < base_sizes[i] && base_sizes[i] - split_at >= 2) {
            auto s = base_sizes;
            const uint8_t rem = static_cast<uint8_t>(s[i] - split_at);
            s[i] = split_at;
            s.insert(s.begin() + static_cast<ptrdiff_t>(i + 1), rem);
            add_boundary(std::move(s));
          }
        }
      }
    }
  }

  // Source B: Mozc NBestGenerator (single-segment A* lattice paths).
  if (candidate_boundaries.size() < 10) {
    Segments nbest_segs;
    nbest_segs.InitForConvert(full_key);
    ConversionRequest::Options nbest_opts = request.options();
    nbest_opts.request_type = ConversionRequest::PREDICTION;
    nbest_opts.max_conversion_candidates_size = 16;
    nbest_opts.create_partial_candidates = false;
    if (immutable_converter_->Convert(nbest_opts, &nbest_segs) &&
        nbest_segs.conversion_segments_size() == 1) {
      const Segment& s0 = nbest_segs.conversion_segment(0);
      for (size_t c = 0; c < s0.candidates_size() && candidate_boundaries.size() < 10; ++c) {
        const Candidate& cand = s0.candidate(c);
        if (cand.key != full_key || cand.inner_segment_boundary.size() < 2) {
          continue;
        }
        std::vector<uint8_t> sizes;
        bool ok = true;
        for (const auto& inner : cand.inner_segments()) {
          const size_t klen = Util::CharsLen(inner.GetKey());
          if (klen == 0 || klen > 64) {
            ok = false;
            break;
          }
          sizes.push_back(static_cast<uint8_t>(klen));
        }
        if (ok) add_boundary(std::move(sizes));
      }
    }
  }

  if (candidate_boundaries.empty()) {
    SharedAiSegCache().Put(cache_key, {});
    return false;
  }
  if (candidate_boundaries.size() > 5) {
    candidate_boundaries.resize(5);
  }

  auto extract_top_cands = [](const Segment& seg) -> std::vector<std::string> {
    std::vector<std::string> out;
    for (size_t c = 0; c < seg.candidates_size() && out.size() < 4; ++c) {
      const std::string val(seg.candidate(c).value);
      if (val.empty()) continue;
      if (std::find(out.begin(), out.end(), val) == out.end()) {
        out.push_back(val);
      }
    }
    return out;
  };

  // Build PathCandidateInput list: p0 = Mozc 1-best, p1..pK = alt boundaries.
  std::vector<ai_ranker::PathCandidateInput> paths;
  std::vector<std::vector<uint8_t>> path_sizes;
  paths.reserve(candidate_boundaries.size() + 1);
  path_sizes.reserve(candidate_boundaries.size() + 1);

  {
    ai_ranker::PathCandidateInput p0;
    p0.id = "p0";
    int total_cost = 0;
    for (size_t i = 0; i < nseg; ++i) {
      const Segment& seg = segments->conversion_segment(i);
      total_cost += seg.candidate(0).cost;
      p0.segments.push_back({std::string(seg.key()),
                             std::string(seg.candidate(0).value),
                             extract_top_cands(seg)});
    }
    p0.cost = total_cost;
    paths.push_back(std::move(p0));
    path_sizes.push_back(base_sizes);
  }

  ConversionRequest::Options eval_opts = request.options();
  eval_opts.request_type = ConversionRequest::CONVERSION;
  eval_opts.max_conversion_candidates_size = 4;
  eval_opts.fumiori_live_rank = nullptr;

  for (const auto& sizes : candidate_boundaries) {
    Segments probe;
    probe.InitForConvert(full_key);
    if (!probe.Resize(0, sizes)) continue;
    if (!immutable_converter_->Convert(eval_opts, &probe)) continue;
    if (probe.conversion_segments_size() != sizes.size()) continue;
    ai_ranker::PathCandidateInput pk;
    pk.id = "p" + std::to_string(paths.size());
    int total_cost = 0;
    bool valid = true;
    for (size_t i = 0; i < probe.conversion_segments_size(); ++i) {
      const Segment& seg = probe.conversion_segment(i);
      if (seg.candidates_size() == 0) {
        valid = false;
        break;
      }
      total_cost += seg.candidate(0).cost;
      pk.segments.push_back({std::string(seg.key()),
                             std::string(seg.candidate(0).value),
                             extract_top_cands(seg)});
    }
    if (valid) {
      pk.cost = total_cost;
      paths.push_back(std::move(pk));
      path_sizes.push_back(sizes);
    }
  }

  if (paths.size() < 2) {
    SharedAiSegCache().Put(cache_key, {});
    return false;
  }

  ai_ranker::Client client(pipe_name);
  std::string winner_id;
  if (!client.RankPaths(preceding_text, trailing_text, paths, 120, &winner_id) ||
      winner_id == "p0") {
    SharedAiSegCache().Put(cache_key, {});
    return false;
  }

  for (size_t idx = 1; idx < paths.size(); ++idx) {
    if (paths[idx].id == winner_id) {
      SharedAiSegCache().Put(cache_key, path_sizes[idx]);
      return apply_sizes(path_sizes[idx]);
    }
  }
  SharedAiSegCache().Put(cache_key, {});
  return false;
}
"""


def patch_checkout(checkout: Path) -> None:
    src = checkout / "src"

    # 1. converter/converter.h
    conv_h = src / "converter" / "converter.h"
    h_text = conv_h.read_text(encoding="utf-8")
    h_text = replace_once(
        h_text,
        "  void MaybeApplyPostCorrection(const ConversionRequest& request,\n"
        "                                Segments* segments) const;\n",
        "  bool MaybeApplyAiNBestSegmentation(const ConversionRequest& request,\n"
        "                                     Segments* segments) const;\n\n"
        "  void MaybeApplyPostCorrection(const ConversionRequest& request,\n"
        "                                Segments* segments) const;\n",
        "converter.h declaration",
    )
    conv_h.write_text(h_text, encoding="utf-8", newline="\n")

    # 2. converter/converter.cc
    conv_cc = src / "converter" / "converter.cc"
    cc_text = conv_cc.read_text(encoding="utf-8")
    cc_text = replace_once(
        cc_text,
        '#include "rewriter/rewriter_interface.h"\n',
        '#include "rewriter/rewriter_interface.h"\n' + NBEST_SEG_HELPERS + "\n",
        "converter.cc include and cache helpers",
    )
    cc_text = replace_once(
        cc_text,
        "  MaybeApplyUserHistoryPredictorToConversion(request, segments);\n"
        "  MaybeApplyPostCorrection(request, segments);\n"
        "  ApplyPostProcessing(request, segments);\n"
        "}\n",
        "  MaybeApplyAiNBestSegmentation(request, segments);\n"
        "  MaybeApplyUserHistoryPredictorToConversion(request, segments);\n"
        "  MaybeApplyPostCorrection(request, segments);\n"
        "  ApplyPostProcessing(request, segments);\n"
        "}\n"
        + NBEST_SEG_METHOD,
        "converter.cc ApplyConversion hook",
    )
    conv_cc.write_text(cc_text, encoding="utf-8", newline="\n")

    # 3. converter/BUILD.bazel
    conv_build = src / "converter" / "BUILD.bazel"
    b_text = conv_build.read_text(encoding="utf-8")
    b_text = replace_once(
        b_text,
        '        "//rewriter:rewriter_interface",\n',
        '        "//rewriter:ai_ranker_client",\n'
        '        "//rewriter:rewriter_interface",\n',
        "converter/BUILD.bazel ai_ranker_client dep",
    )
    conv_build.write_text(b_text, encoding="utf-8", newline="\n")
    print("Patched Mozc Converter for AI N-best & local boundary segmentation reranking.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", required=True, type=Path)
    args = parser.parse_args()
    patch_checkout(args.checkout.resolve())


if __name__ == "__main__":
    main()
