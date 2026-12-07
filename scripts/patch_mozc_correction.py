"""Connect correction ranking and Fumiori shortcuts to the Mozc engine."""

import argparse
from pathlib import Path

from patch_mozc_input_features import edit


SHORTCUT = r"""
bool FillFumioriShortcut(const composer::Composer& composer, bool live,
                         Segments* segments) {
  if (composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() != commands::Context::NORMAL ||
      composer.GetCursor() != composer.GetLength()) {
    return false;
  }
  const std::string key = composer.GetQueryForConversion();
  // Wait for Space on symbol and emoji requests so ordinary prose keeps typing.
  if (live && key != kEstimateReading) return false;
  const auto values = FindFumioriShortcut(key);
  if (values.empty()) return false;

  segments->InitForConvert(key);
  auto* segment = segments->mutable_conversion_segment(0);
  for (const auto& value : values) {
    auto* candidate = segment->add_candidate();
    candidate->key = candidate->content_key = key;
    candidate->value = candidate->content_value = value;
    candidate->attributes = converter::Attribute::NO_LEARNING |
                            converter::Attribute::NO_VARIANTS_EXPANSION;
  }
  if (live) {
    segment->mutable_candidate(0)->attributes |= converter::Attribute::REALTIME_TOP;
  }
  return true;
}

"""


TESTS = r"""
TEST_F(FumioriInputFeatureTest, ConvertsFumioriShortcutsOnSpace) {
  struct Example {
    const char* input;
    const char* expected;
  };
  const Example examples[] = {
      {"ru-to2", "√2"}, {"ekkusunijou", "x²"}, {"eichitu-o-", "H₂O"},
      {"siguma", "Σ"}, {"bunsuu3bunnno1", "⅓"}, {"maru20", "⑳"},
      {"migiyajirusi", "→"}, {"ha-to", "♡"},
      {"waratterukao", "😂"}, {"arigatounoemoji", "🙏"},
      {"aimitumori", "相見積もり"},
  };
  for (const auto& [input, expected] : examples) {
    SCOPED_TRACE(input);
    Session session(*mock_data_engine_);
    InitSessionToPrecomposition(&session);
    commands::Command command;
    InsertCharacterChars(input, &session, &command);
    ASSERT_TRUE(SendKey("Space", &session, &command));
    ASSERT_EQ(command.output().preedit().segment_size(), 1)
        << command.output().preedit().ShortDebugString();
    EXPECT_EQ(command.output().preedit().segment(0).value(), expected);
    ASSERT_TRUE(SendKey("Enter", &session, &command));
    EXPECT_EQ(command.output().result().value(), expected);
  }
}

TEST_F(FumioriInputFeatureTest, NaturalEmojiQueryKeepsAlternativeCandidates) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("oiwainokurakka-", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  ASSERT_TRUE(SendKey("Space", &session, &command));
  const auto& candidates = command.output().candidate_window().candidate();
  ASSERT_GE(candidates.size(), 3);
  EXPECT_EQ(candidates.Get(0).value(), "🎉");
  EXPECT_EQ(candidates.Get(1).value(), "🎊");
  EXPECT_EQ(candidates.Get(2).value(), "🥳");
}

"""


def patch_checkout(checkout):
    edit(checkout, "request/options.h", [
        ("  bool skip_slow_rewriters = false;",
         "  bool skip_slow_rewriters = false;\n\n"
         "  // Rank alternatives for the segment just resized by the user.\n"
         "  int fumiori_correction_segment = -1;"),
    ])
    edit(checkout, "engine/BUILD.bazel", [
        ('    hdrs = ["engine_converter.h"],',
         '    hdrs = ["engine_converter.h", "fumiori_shortcuts.h"],'),
        ('        "//rewriter:fumiori_english",',
         '        "//rewriter:fumiori_english",\n        "//base:japanese_util",'),
    ])
    edit(checkout, "engine/engine_converter.h", [
        ("  size_t segment_index_;",
         "  size_t segment_index_;\n  commands::Context composition_context_;"),
    ])
    edit(checkout, "engine/engine_converter.cc", [
        ('#include "engine/engine_converter.h"',
         '#include "engine/engine_converter.h"\n#include "engine/fumiori_shortcuts.h"'),
        ("bool FillFumioriMixedConversion(", SHORTCUT + "bool FillFumioriMixedConversion("),
        ("  const auto english = fumiori::FindMixedEnglishSpans(raw);",
         "  if (composer.GetQueryForConversion().find(kEstimateReading) != std::string::npos) {\n"
         "    return false;\n"
         "  }\n"
         "  const auto english = fumiori::FindMixedEnglishSpans(raw);"),
        ("  if (!FillFumioriMixedConversion(composer, conversion_request, *converter_, false, &segments_) &&",
         "  if (!FillFumioriShortcut(composer, false, &segments_) &&\n"
         "      !FillFumioriMixedConversion(composer, conversion_request, *converter_, false, &segments_) &&"),
        ("  options.enable_user_history_for_conversion = preferences.use_history;\n"
         "  SetRequestType(ConversionRequest::CONVERSION, options);\n"
         "  const ConversionRequest conversion_request =\n"
         "      ConversionRequestBuilder()\n"
         "          .SetComposer(composer)\n"
         "          .SetRequestView(*request_)\n"
         "          .SetConfigView(*config_)",
         "  options.enable_user_history_for_conversion = preferences.use_history;\n"
         "  SetRequestType(ConversionRequest::CONVERSION, options);\n"
         "  const ConversionRequest conversion_request =\n"
         "      ConversionRequestBuilder()\n"
         "          .SetComposer(composer)\n"
         "          .SetRequestView(*request_)\n"
         "          .SetContextView(composition_context_)\n"
         "          .SetConfigView(*config_)"),
        ("  bool result = FillFumioriEnglishCandidates(composer, true, &segments_) ||",
         "  bool result = FillFumioriShortcut(composer, true, &segments_) ||\n"
         "                FillFumioriEnglishCandidates(composer, true, &segments_) ||"),
        ("  const ConversionRequest conversion_request = ConversionRequestBuilder()\n"
         "                                                   .SetComposer(composer)\n"
         "                                                   .SetRequestView(*request_)\n"
         "                                                   .SetConfigView(*config_)\n"
         "                                                   .Build();\n"
         "  if (!converter_->ResizeSegment(",
         "  ConversionRequest::Options options;\n"
         "  options.fumiori_correction_segment = static_cast<int>(segment_index_);\n"
         "  const auto conversion_request = ConversionRequestBuilder()\n"
         "                                      .SetComposer(composer)\n"
         "                                      .SetRequestView(*request_)\n"
         "                                      .SetContextView(composition_context_)\n"
         "                                      .SetConfigView(*config_)\n"
         "                                      .SetOptions(options)\n"
         "                                      .Build();\n"
         "  if (!converter_->ResizeSegment("),
        ("void EngineConverter::OnStartComposition(const commands::Context& context) {\n",
         "void EngineConverter::OnStartComposition(const commands::Context& context) {\n"
         "  composition_context_ = context;\n"),
    ])
    edit(checkout, "data/dictionary_manual/words.tsv", [
        ("あいてぃー\tIT\t名詞\n",
         "あいてぃー\tIT\t名詞\nあいみつもり\t相見積もり\t名詞\n"),
    ])
    edit(checkout, "session/session_test.cc", [
        ("TEST_F(FumioriInputFeatureTest, SpaceStillConvertsJapanese) {",
         TESTS + "TEST_F(FumioriInputFeatureTest, SpaceStillConvertsJapanese) {"),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    patch_checkout(parser.parse_args().checkout)
