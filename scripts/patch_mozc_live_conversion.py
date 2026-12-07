"""Patch Mozc EngineConverter & Predictor for seamless long-sentence live conversion.

When ``%LOCALAPPDATA%\\YamatanaAIIME\\settings.json`` has
``"live_conversion": true`` (or when ``YAMATANA_LIVE_CONVERSION=1``):
- During HIRAGANA typing (SUGGESTION state), searches all suggestion candidates
  for the best exact-key live conversion candidate (preferring REALTIME_TOP /
  REALTIME_CONVERSION and matching either ``GetQueryForPrediction()`` or
  ``GetQueryForConversion()`` so pending Romaji consonants never snap back to
  raw hiragana).
- Displays that converted text directly in the preedit while preserving any
  trailing pending Romaji ASCII characters.
- When the user presses Enter in COMPOSITION state, commits that exact live
  conversion candidate index instead of raw hiragana.
- Raises ``kMaxRealtimeKeySize`` from 300 bytes (100 chars) to 900 bytes (300 chars)
  and ensures desktop ``Predictor::PredictForDesktop`` always invokes
  ``dictionary_predictor_`` for at least one realtime conversion candidate even
  when user-history suggestions fill ``suggestions_size``.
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


LIVE_CONVERSION_HELPERS = r"""
namespace {

bool IsLiveConversionSettingEnabled() {
#ifdef _WIN32
  wchar_t env_override[16] = {};
  const DWORD override_length =
      GetEnvironmentVariableW(L"YAMATANA_LIVE_CONVERSION", env_override, 16);
  if (override_length > 0 && override_length < 16) {
    return env_override[0] == L'1' || env_override[0] == L't' ||
           env_override[0] == L'T';
  }
  static std::mutex mu;
  static ULONGLONG last_check_ms = 0;
  static bool cached_enabled = false;
  const ULONGLONG now = GetTickCount64();
  std::lock_guard<std::mutex> lock(mu);
  if (last_check_ms != 0 && (now - last_check_ms) < 500) {
    return cached_enabled;
  }
  last_check_ms = now;

  wchar_t local_appdata[MAX_PATH] = {};
  const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", local_appdata, MAX_PATH);
  if (len == 0 || len >= MAX_PATH) {
    cached_enabled = false;
    return cached_enabled;
  }
  std::wstring path(local_appdata, len);
  path.append(L"\\YamatanaAIIME\\settings.json");

  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    cached_enabled = false;
    return cached_enabled;
  }
  std::string content;
  char buffer[4096];
  DWORD bytes_read = 0;
  while (ReadFile(file, buffer, sizeof(buffer), &bytes_read, nullptr) &&
         bytes_read > 0) {
    content.append(buffer, bytes_read);
    if (content.size() > 65536) break;
  }
  CloseHandle(file);

  const size_t key_pos = content.find("\"live_conversion\"");
  if (key_pos == std::string::npos) {
    // Settings file exists from a Fumiori install: default live_conversion ON.
    cached_enabled = true;
    return cached_enabled;
  }
  const size_t colon = content.find(':', key_pos);
  if (colon == std::string::npos) {
    cached_enabled = true;
    return cached_enabled;
  }
  size_t val = colon + 1;
  while (val < content.size() &&
         (content[val] == ' ' || content[val] == '\t' ||
          content[val] == '\r' || content[val] == '\n')) {
    ++val;
  }
  cached_enabled = (content.compare(val, 4, "true") == 0);
  return cached_enabled;
#else
  return false;
#endif
}

std::string ExtractTrailingPendingAscii(const std::string& preedit) {
  size_t pos = preedit.size();
  while (pos > 0) {
    const unsigned char ch = static_cast<unsigned char>(preedit[pos - 1]);
    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
      --pos;
    } else {
      break;
    }
  }
  return preedit.substr(pos);
}

int FindLiveConversionCandidateIndex(
    const Segments& segments, const composer::Composer& composer) {
  if (!IsLiveConversionSettingEnabled()) return -1;
  if (composer.Empty()) return -1;
  if (composer.GetInputMode() != transliteration::HIRAGANA) return -1;
  if (segments.conversion_segments_size() == 0) return -1;
  const converter::Segment& seg = segments.conversion_segment(0);
  if (seg.candidates_size() == 0) return -1;

  const std::string pred_query = composer.GetQueryForPrediction();
  const std::string conv_query = composer.GetQueryForConversion();
  if ((pred_query.empty() || Util::CharsLen(pred_query) < 2) &&
      (conv_query.empty() || Util::CharsLen(conv_query) < 2)) {
    return -1;
  }

  auto matches_query = [&](const std::string& key) -> bool {
    if (!pred_query.empty() && Util::CharsLen(pred_query) >= 2 &&
        key == pred_query) {
      return true;
    }
    if (!conv_query.empty() && Util::CharsLen(conv_query) >= 2 &&
        key == conv_query) {
      return true;
    }
    return false;
  };

  int realtime_top_idx = -1;
  int realtime_idx = -1;
  int exact_idx = -1;
  for (size_t i = 0; i < seg.candidates_size(); ++i) {
    const converter::Candidate& cand = seg.candidate(i);
    if (cand.attributes & converter::Attribute::COMMAND_CANDIDATE) continue;
    if (cand.value.empty()) continue;
    if (!matches_query(cand.key)) continue;
    if (realtime_top_idx < 0 &&
        (cand.attributes & converter::Attribute::REALTIME_TOP)) {
      realtime_top_idx = static_cast<int>(i);
    }
    if (realtime_idx < 0 &&
        (cand.attributes & converter::Attribute::REALTIME_CONVERSION)) {
      realtime_idx = static_cast<int>(i);
    }
    if (exact_idx < 0) {
      exact_idx = static_cast<int>(i);
    }
  }
  if (realtime_top_idx >= 0) return realtime_top_idx;
  if (realtime_idx >= 0) return realtime_idx;
  return exact_idx;
}

bool HasLiveConversionCandidateForSegments(
    const Segments& segments, const composer::Composer& composer) {
  return FindLiveConversionCandidateIndex(segments, composer) >= 0;
}

void FillLiveConversionPreeditFromSegments(
    const Segments& segments, const composer::Composer& composer,
    commands::Preedit* preedit) {
  if (preedit == nullptr) return;
  const int idx = FindLiveConversionCandidateIndex(segments, composer);
  if (idx < 0) return;
  preedit->Clear();
  const converter::Candidate& cand =
      segments.conversion_segment(0).candidate(static_cast<size_t>(idx));
  const std::string raw_preedit = composer.GetStringForPreedit();
  const std::string pending_ascii = ExtractTrailingPendingAscii(raw_preedit);
  std::string display = cand.value;
  if (!pending_ascii.empty()) {
    display.append(pending_ascii);
  }
  const size_t display_len = Util::CharsLen(display);
  commands::Preedit::Segment* segment = preedit->add_segment();
  segment->set_annotation(commands::Preedit::Segment::UNDERLINE);
  segment->set_value(display);
  segment->set_value_length(static_cast<uint32_t>(display_len));
  segment->set_key(raw_preedit);
  preedit->set_cursor(static_cast<uint32_t>(display_len));
}

}  // namespace
"""


def patch_checkout(checkout: Path) -> None:
    # 1. EngineConverter live preedit & Enter commit
    cc_path = checkout / "src/engine/engine_converter.cc"
    text = cc_path.read_text(encoding="utf-8")

    if "FindLiveConversionCandidateIndex" not in text:
        if '#include <mutex>\n' not in text:
            text = replace_once(
                text,
                '#include <cstddef>\n',
                '#include <cstddef>\n#include <mutex>\n#ifdef _WIN32\n#include <windows.h>\n#endif\n',
                "engine_converter includes",
            )
        text = replace_once(
            text,
            "void EngineConverter::CommitPreedit(const composer::Composer& composer,\n"
            "                                    const commands::Context& context) {\n",
            LIVE_CONVERSION_HELPERS
            + "\nvoid EngineConverter::CommitPreedit(const composer::Composer& composer,\n"
            "                                    const commands::Context& context) {\n"
            "  if (CheckState(SUGGESTION)) {\n"
            "    const int live_idx = FindLiveConversionCandidateIndex(segments_, composer);\n"
            "    if (live_idx >= 0) {\n"
            "      size_t consumed_key_size = 0;\n"
            "      if (CommitSuggestionById(live_idx, composer, context, &consumed_key_size)) {\n"
            "        return;\n"
            "      }\n"
            "      const std::string& target_val =\n"
            "          segments_.conversion_segment(0).candidate(static_cast<size_t>(live_idx)).value;\n"
            "      for (size_t ci = 0; ci < candidate_list_.size(); ++ci) {\n"
            "        const int cid = candidate_list_.candidate(ci).id();\n"
            "        if (cid >= 0 && static_cast<size_t>(cid) < segments_.conversion_segment(0).candidates_size() &&\n"
            "            segments_.conversion_segment(0).candidate(static_cast<size_t>(cid)).value == target_val) {\n"
            "          if (CommitSuggestionById(cid, composer, context, &consumed_key_size)) {\n"
            "            return;\n"
            "          }\n"
            "          break;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n",
            "EngineConverter::CommitPreedit live conversion",
        )
        text = replace_once(
            text,
            "  // Composition on Suggestion\n"
            "  if (CheckState(SUGGESTION)) {\n"
            "    // When the suggestion comes from zero query suggestion, the\n"
            "    // composer is empty.  In that case, preedit is not rendered.\n"
            "    if (!composer.Empty()) {\n"
            "      output::FillPreedit(composer, output->mutable_preedit());\n"
            "    }\n"
            "  }",
            "  // Composition on Suggestion\n"
            "  if (CheckState(SUGGESTION)) {\n"
            "    // When the suggestion comes from zero query suggestion, the\n"
            "    // composer is empty.  In that case, preedit is not rendered.\n"
            "    if (!composer.Empty()) {\n"
            "      if (HasLiveConversionCandidateForSegments(segments_, composer)) {\n"
            "        FillLiveConversionPreeditFromSegments(segments_, composer,\n"
            "                                              output->mutable_preedit());\n"
            "      } else {\n"
            "        output::FillPreedit(composer, output->mutable_preedit());\n"
            "      }\n"
            "    }\n"
            "  }",
            "EngineConverter::FillOutput live conversion",
        )
        cc_path.write_text(text, encoding="utf-8", newline="\n")
        print("MOZC_LIVE_CONVERSION_PATCH_PASS")
    else:
        print("MOZC_LIVE_CONVERSION_PATCH_ALREADY_APPLIED")

    # 2. Raise kMaxRealtimeKeySize from 300 bytes (~100 chars) to 900 bytes (~300 chars)
    agg_path = checkout / "src/prediction/dictionary_prediction_aggregator.cc"
    agg_text = agg_path.read_text(encoding="utf-8")
    if "kMaxRealtimeKeySize = 900;" not in agg_text:
        agg_text = replace_once(
            agg_text,
            "constexpr size_t kMaxRealtimeKeySize = 300;  // 300 bytes in UTF8",
            "constexpr size_t kMaxRealtimeKeySize = 900;  // 900 bytes (~300 Japanese chars) for long live conversion",
            "kMaxRealtimeKeySize",
        )
        agg_path.write_text(agg_text, encoding="utf-8", newline="\n")
        print("MOZC_REALTIME_KEY_SIZE_PATCH_PASS")

    # 3. Ensure Predictor::PredictForDesktop never starves RealtimeDecoder when history suggestions fill suggestions_size
    pred_path = checkout / "src/prediction/predictor.cc"
    pred_text = pred_path.read_text(encoding="utf-8")
    if "YAMATANA_LIVE_PREDICTOR_PATCH" not in pred_text:
        pred_text = replace_once(
            pred_text,
            "  // Do not call dictionary_predictor if the size of candidates get\n"
            "  // >= suggestions_size.\n"
            "  if (user_history_results.size() < prediction_size) {\n"
            "    ConversionRequest::Options options2 = request_for_prediction.options();\n"
            "    options2.max_dictionary_prediction_candidates_size =\n"
            "        prediction_size - user_history_results.size();\n"
            "    const ConversionRequest request_for_prediction2 =\n"
            "        ConversionRequestBuilder()\n"
            "            .SetConversionRequestView(request_for_prediction)\n"
            "            .SetOptions(std::move(options2))\n"
            "            .Build();\n"
            "    dictionary_results =\n"
            "        dictionary_predictor_->Predict(request_for_prediction2);\n"
            "  }",
            "  // YAMATANA_LIVE_PREDICTOR_PATCH: Always reserve at least 1 slot for\n"
            "  // dictionary/realtime conversion when realtime conversion is enabled\n"
            "  // so user-history completions never starve live conversion.\n"
            "  const bool need_realtime_slot =\n"
            "      request.config().use_realtime_conversion() &&\n"
            "      request.request_type() == ConversionRequest::SUGGESTION &&\n"
            "      !request.key().empty();\n"
            "  if (user_history_results.size() < prediction_size || need_realtime_slot) {\n"
            "    if (need_realtime_slot && prediction_size > 1 &&\n"
            "        user_history_results.size() >= static_cast<size_t>(prediction_size)) {\n"
            "      user_history_results.resize(static_cast<size_t>(prediction_size - 1));\n"
            "    }\n"
            "    ConversionRequest::Options options2 = request_for_prediction.options();\n"
            "    options2.max_dictionary_prediction_candidates_size =\n"
            "        user_history_results.size() < static_cast<size_t>(prediction_size)\n"
            "            ? (prediction_size - user_history_results.size())\n"
            "            : 1;\n"
            "    const ConversionRequest request_for_prediction2 =\n"
            "        ConversionRequestBuilder()\n"
            "            .SetConversionRequestView(request_for_prediction)\n"
            "            .SetOptions(std::move(options2))\n"
            "            .Build();\n"
            "    dictionary_results =\n"
            "        dictionary_predictor_->Predict(request_for_prediction2);\n"
            "  }",
            "Predictor::PredictForDesktop realtime slot",
        )
        pred_path.write_text(pred_text, encoding="utf-8", newline="\n")
        print("MOZC_PREDICTOR_REALTIME_SLOT_PATCH_PASS")

    # 4. Ensure DictionaryPredictor::RerankAndFilterResults never drops exact-key
    # REALTIME_TOP candidates behind prefix completions during Desktop SUGGESTION.
    dp_path = checkout / "src/prediction/dictionary_predictor.cc"
    dp_text = dp_path.read_text(encoding="utf-8")
    if "YAMATANA_KEEP_REALTIME_TOP" not in dp_text:
        dp_text = replace_once(
            dp_text,
            "  // Instead of sorting all the results, we construct a heap.\n"
            "  // This is done in linear time and\n"
            "  // we can pop as many results as we need efficiently.\n"
            "  std::make_heap(results.begin(), results.end(),\n",
            "  // YAMATANA_KEEP_REALTIME_TOP: Preserve the exact-key REALTIME_TOP\n"
            "  // (or exact-key REALTIME) conversion candidate during Desktop\n"
            "  // SUGGESTION so prefix-completion unigrams never starve live\n"
            "  // conversion on short 2-4 char Sino-Japanese readings.\n"
            "  std::optional<Result> guaranteed_realtime_top;\n"
            "  const bool keep_realtime_top =\n"
            "      request.config().use_realtime_conversion() &&\n"
            "      request.request_type() == ConversionRequest::SUGGESTION &&\n"
            "      !request.key().empty();\n"
            "  if (keep_realtime_top) {\n"
            "    const Result* fallback_rt = nullptr;\n"
            "    for (const Result& r : results) {\n"
            "      if (r.removed || r.value.empty() || r.key != request.key()) continue;\n"
            "      if (r.attributes & Attribute::REALTIME_TOP) {\n"
            "        guaranteed_realtime_top = r;\n"
            "        break;\n"
            "      }\n"
            "      if ((r.attributes & Attribute::REALTIME_CONVERSION) &&\n"
            "          (fallback_rt == nullptr || r.cost < fallback_rt->cost)) {\n"
            "        fallback_rt = &r;\n"
            "      }\n"
            "    }\n"
            "    if (!guaranteed_realtime_top.has_value() && fallback_rt != nullptr) {\n"
            "      guaranteed_realtime_top = *fallback_rt;\n"
            "    }\n"
            "  }\n\n"
            "  // Instead of sorting all the results, we construct a heap.\n"
            "  // This is done in linear time and\n"
            "  // we can pop as many results as we need efficiently.\n"
            "  std::make_heap(results.begin(), results.end(),\n",
            "DictionaryPredictor::RerankAndFilterResults capture realtime top",
        )
        dp_text = replace_once(
            dp_text,
            "    final_results.emplace_back(std::move(result));\n"
            "  }\n\n"
            "  MaybeApplyPostCorrection(request, final_results);\n",
            "    final_results.emplace_back(std::move(result));\n"
            "  }\n\n"
            "  if (guaranteed_realtime_top.has_value()) {\n"
            "    bool has_exact_rt = false;\n"
            "    for (const Result& r : final_results) {\n"
            "      if (r.key == request.key() &&\n"
            "          ((r.attributes & Attribute::REALTIME_TOP) ||\n"
            "           (r.attributes & Attribute::REALTIME_CONVERSION))) {\n"
            "        has_exact_rt = true;\n"
            "        break;\n"
            "      }\n"
            "    }\n"
            "    if (!has_exact_rt) {\n"
            "      bool merged = false;\n"
            "      for (Result& r : final_results) {\n"
            "        if (r.key == request.key() && r.value == guaranteed_realtime_top->value) {\n"
            "          r.attributes |= Attribute::REALTIME_TOP | Attribute::REALTIME_CONVERSION;\n"
            "          merged = true;\n"
            "          break;\n"
            "        }\n"
            "      }\n"
            "      if (!merged) {\n"
            "        if (final_results.size() < max_candidates_size ||\n"
            "            final_results.empty()) {\n"
            "          final_results.emplace_back(std::move(*guaranteed_realtime_top));\n"
            "        } else {\n"
            "          final_results.back() = std::move(*guaranteed_realtime_top);\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n\n"
            "  MaybeApplyPostCorrection(request, final_results);\n",
            "DictionaryPredictor::RerankAndFilterResults retain realtime top",
        )
        dp_path.write_text(dp_text, encoding="utf-8", newline="\n")
        print("MOZC_DICTIONARY_PREDICTOR_REALTIME_TOP_PATCH_PASS")

    # 5. Never suppress exact-key REALTIME_TOP live conversion via bad-suggestion filter.
    rf_path = checkout / "src/prediction/result_filter.cc"
    rf_text = rf_path.read_text(encoding="utf-8")
    if "YAMATANA_SKIP_FILTER_REALTIME_TOP" not in rf_text:
        rf_text = replace_once(
            rf_text,
            "  if (include_exact_key) {\n",
            "  // YAMATANA_SKIP_FILTER_REALTIME_TOP: An exact-key REALTIME_TOP\n"
            "  // candidate is the converter/AI conversion of what the user typed,\n"
            "  // never an unsolicited completion suggestion.\n"
            "  if ((result.attributes & Attribute::REALTIME_TOP) &&\n"
            "      result.key == request_key) {\n"
            "    return kSkipFilter;\n"
            "  }\n\n"
            "  if (include_exact_key) {\n",
            "ResultFilter::SelectSuggestionFilterStrategies skip realtime top",
        )
        rf_path.write_text(rf_text, encoding="utf-8", newline="\n")
        print("MOZC_RESULT_FILTER_REALTIME_TOP_PATCH_PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", required=True, type=Path)
    args = parser.parse_args()
    patch_checkout(args.checkout.resolve())


if __name__ == "__main__":
    main()
