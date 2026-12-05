"""Wire Fumiori's English phrase and typing correction into pinned Mozc."""

import argparse
from pathlib import Path

from patch_mozc_live_conversion import replace_once


def edit(checkout, relative, replacements):
    path = checkout / "src" / relative
    text = path.read_text(encoding="utf-8")
    for old, new in replacements:
        text = replace_once(text, old, new, relative)
    path.write_text(text, encoding="utf-8")


ENGLISH_CANDIDATES = r'''
namespace {

void AddEnglishValue(Segment* segment, std::string_view value) {
  for (const auto* existing : segment->candidates()) {
    if (existing->value == value) return;
  }
  auto* candidate = segment->add_candidate();
  candidate->key = candidate->content_key = segment->key();
  candidate->value = candidate->content_value = value;
  candidate->attributes = converter::Attribute::NO_LEARNING |
                          converter::Attribute::NO_VARIANTS_EXPANSION |
                          converter::Attribute::ENGLISH;
}

bool FillFumioriMixedConversion(const composer::Composer& composer,
                               const ConversionRequest& request,
                               const ConverterInterface& converter,
                               bool prediction, Segments* segments) {
  if (!fumiori::GetInputSettings().auto_english_phrase ||
      composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() != commands::Context::NORMAL ||
      composer.GetCursor() != composer.GetLength()) return false;
  const std::string raw = composer.GetRawString();
  const auto english = fumiori::FindMixedEnglishSpans(raw);
  if (english.empty()) return false;
  const std::string key = composer.GetQueryForConversion();
  const size_t key_length = Util::CharsLen(key);
  if (key.empty()) return false;

  // Romanization may consume letters on BOTH sides of an English boundary
  // (e.g. the final b of GitHub and the following Japanese n). In that case
  // no exact kana-coordinate split exists. Re-compose only the Japanese raw
  // ranges in private copies, keeping the actual composer and its raw keys
  // untouched. Use a whole-composition candidate to preserve commit offsets.
  auto raw_fallback = [&]() {
    if (!std::all_of(raw.begin(), raw.end(),
                     [](unsigned char c) { return c >= 32 && c < 127; })) {
      return false;
    }
    std::string best;
    auto append_raw_japanese = [&](size_t first, size_t last) {
      if (first == last) return;
      composer::Composer slice = composer;
      slice.Reset();
      slice.SetInputMode(transliteration::HIRAGANA);
      for (size_t i = first; i < last; ++i) {
        slice.InsertCharacter(std::string(1, raw[i]));
      }
      const auto kana = slice.GetQueryForConversion();
      if (kana.empty()) {
        best += slice.GetStringForPreedit();
        return;
      }
      auto options = request.options();
      options.request_type = ConversionRequest::CONVERSION;
      options.skip_slow_rewriters = true;
      options.used_in_predictor_realtime_conversion = false;
      const auto local = ConversionRequestBuilder().SetConversionRequestView(request)
                             .SetComposer(slice).SetOptions(std::move(options))
                             .SetKey(kana).Build();
      Segments japanese = *segments;
      if (!converter.StartConversion(local, &japanese) ||
          japanese.conversion_segments_size() == 0) {
        best += slice.GetStringForPreedit();
        return;
      }
      std::string converted;
      for (const Segment& segment : japanese.conversion_segments()) {
        if (segment.candidates_size() == 0) {
          best += slice.GetStringForPreedit();
          return;
        }
        converted += segment.candidate(0).value;
      }
      best += converted;
    };
    size_t from = 0;
    for (const auto& span : english) {
      if (span.begin < from || span.end > raw.size()) return false;
      append_raw_japanese(from, span.begin);
      best += span.value;
      from = span.end;
    }
    append_raw_japanese(from, raw.size());
    if (best.empty()) return false;
    Segments result = *segments;
    result.InitForConvert(key);
    auto* segment = result.mutable_conversion_segment(0);
    AddEnglishValue(segment, best);
    if (prediction) {
      segment->mutable_candidate(0)->attributes |= converter::Attribute::REALTIME_TOP;
    }
    AddEnglishValue(segment, composer.GetStringForPreedit());
    *segments = std::move(result);
    return true;
  };
  if (key_length != composer.GetLength()) return raw_fallback();

  // Keep raw key spans aligned with Mozc's reading and cursor positions.
  std::vector<size_t> raw_offsets;
  raw_offsets.reserve(key_length + 1);
  for (size_t i = 0; i <= key_length; ++i) {
    raw_offsets.push_back(composer.GetRawSubString(0, i).size());
  }
  const auto key_position = [&](size_t raw_position) -> std::optional<size_t> {
    const auto it = std::lower_bound(raw_offsets.begin(), raw_offsets.end(), raw_position);
    if (it == raw_offsets.end() || *it != raw_position) return std::nullopt;
    return it - raw_offsets.begin();
  };

  Segments result = *segments;
  result.clear_conversion_segments();
  auto append_japanese = [&](size_t first, size_t last) {
    if (first == last) return true;
    const auto kana = Util::Utf8SubString(key, first, last - first);
    if (std::all_of(kana.begin(), kana.end(), [](unsigned char c) { return c < 128; })) {
      return false;
    }
    composer::Composer slice = composer;
    if (last < key_length) slice.DeleteRange(last, key_length - last);
    if (first > 0) slice.DeleteRange(0, first);
    if (slice.GetQueryForConversion() != kana) return false;
    auto options = request.options();
    options.request_type = ConversionRequest::CONVERSION;
    options.skip_slow_rewriters = true;
    options.used_in_predictor_realtime_conversion = false;
    const auto local = ConversionRequestBuilder().SetConversionRequestView(request)
                           .SetComposer(slice).SetOptions(std::move(options))
                           .SetKey(kana).Build();
    Segments japanese = *segments;
    if (!converter.StartConversion(local, &japanese)) return false;
    for (const Segment& segment : japanese.conversion_segments()) {
      if (segment.candidates_size() == 0) return false;
      *result.add_segment() = segment;
    }
    return true;
  };

  size_t start = 0;
  for (const auto& span : english) {
    const auto first = key_position(span.begin);
    const auto last = key_position(span.end);
    if (!first || !last || *last <= *first || *first < start ||
        !append_japanese(start, *first)) return raw_fallback();
    auto* segment = result.add_segment();
    segment->set_key(Util::Utf8SubString(key, *first, *last - *first));
    AddEnglishValue(segment, span.value);
    AddEnglishValue(segment, std::string_view(raw).substr(span.begin, span.end - span.begin));
    AddEnglishValue(segment, segment->key());
    start = *last;
  }
  if (!append_japanese(start, key_length)) return raw_fallback();

  if (prediction) {
    std::string best;
    for (const auto& segment : result.conversion_segments()) best += segment.candidate(0).value;
    result.InitForConvert(key);
    auto* segment = result.mutable_conversion_segment(0);
    AddEnglishValue(segment, best);
    segment->mutable_candidate(0)->attributes |= converter::Attribute::REALTIME_TOP;
    AddEnglishValue(segment, composer.GetStringForPreedit());
  }
  *segments = result;
  return true;
}

bool AddFumioriCompactSuggestion(const composer::Composer& composer, Segments* segments) {
  if (!fumiori::GetInputSettings().auto_english_phrase ||
      composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() != commands::Context::NORMAL ||
      composer.GetCursor() != composer.GetLength() ||
      segments->conversion_segments_size() > 1) return false;
  const auto raw = composer.GetRawString();
  const auto key = composer.GetQueryForConversion();
  const auto alias = fumiori::EnglishAliasForJapaneseName(raw);
  constexpr std::string_view kLatin = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  if (alias.empty() && key.find_first_of(kLatin) == std::string::npos) return false;
  const auto value = alias.empty() ? fumiori::SegmentCompactEnglish(raw) : std::string(alias);
  if (value.empty()) return false;
  if (segments->conversion_segments_size() == 0) {
    segments->InitForConvert(key);
    AddEnglishValue(segments->mutable_conversion_segment(0), composer.GetStringForPreedit());
  }
  auto* segment = segments->mutable_conversion_segment(0);
  if (segment->key() != key) return false;
  AddEnglishValue(segment, value);
  return true;
}

bool FillFumioriEnglishCandidates(const composer::Composer& composer,
                                  bool allow_partial, Segments* segments) {
  const auto settings = fumiori::GetInputSettings();
  if (!settings.auto_english_phrase ||
      composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() == commands::Context::PASSWORD ||
      composer.GetCursor() != composer.GetLength()) return false;
  const std::string raw = composer.GetRawString();
  const auto phrase = fumiori::AnalyzeEnglishPhrase(
      raw, settings.typo_correction, allow_partial);
  if (phrase.japanese_tail != std::string::npos) return false;
  const auto completion = phrase.value.empty()
                              ? fumiori::CompleteEnglishName(raw) : std::string_view{};
  if (phrase.value.empty() && completion.empty()) return false;

  const std::string key = composer.GetQueryForConversion();
  segments->InitForConvert(key);
  auto* segment = segments->mutable_conversion_segment(0);
  auto add = [&](const std::string& value, bool correction, bool english = true) {
    for (const auto* existing : segment->candidates()) {
      if (value == existing->value) return;
    }
    auto* candidate = segment->add_candidate();
    candidate->key = key;
    candidate->content_key = key;
    candidate->value = value;
    candidate->content_value = value;
    candidate->attributes = converter::Attribute::NO_LEARNING |
                            converter::Attribute::NO_VARIANTS_EXPANSION;
    if (english) candidate->attributes |= converter::Attribute::ENGLISH;
    if (segment->candidates_size() == 1) {
      candidate->attributes |= converter::Attribute::REALTIME_TOP;
    }
    if (correction) {
      candidate->attributes |= converter::Attribute::TYPING_CORRECTION;
      candidate->description = "誤字補正";
    }
  };
  if (!completion.empty()) {
    if (allow_partial) add(composer.GetStringForPreedit(), false, false);
    add(std::string(completion), false);
    add(raw, false);
    add(composer.GetStringForPreedit(), false, false);
    return true;
  }
  if (phrase.corrected && !settings.typo_auto_commit_live) add(raw, false);
  add(phrase.value, phrase.corrected);
  if (phrase.literal) return true;
  add(raw, false);
  add(fumiori::EnglishTitleCase(phrase.value), false);
  add(fumiori::EnglishUpperCase(phrase.value), false);
  if (raw.find(' ') == std::string::npos) {
    add(composer.GetStringForPreedit(), false, false);
  }
  return true;
}

}  // namespace

'''

SESSION_HELPERS = r'''
bool FumioriEnglishAvailable(const ImeContext& context) {
  const auto& composer = context.composer();
  return fumiori::GetInputSettings().auto_english_phrase &&
         composer.GetInputMode() == transliteration::HIRAGANA &&
         composer.GetInputFieldType() == commands::Context::NORMAL &&
         composer.GetCursor() == composer.GetLength();
}

bool FumioriAsciiLetter(const commands::KeyEvent& key) {
  const uint32_t code = key.key_code();
  return !key.has_special_key() &&
         key.input_style() != commands::KeyEvent::DIRECT_INPUT &&
         ((code >= 'a' && code <= 'z') || (code >= 'A' && code <= 'Z'));
}

'''

SESSION_TESTS = r'''
#ifdef _WIN32
class FumioriInputFeatureTest : public SessionTest {
 protected:
  void SetUp() override {
    SessionTest::SetUp();
    _putenv_s("YAMATANA_TEST_INPUT_FEATURES", "1");
    // Tests can run directly as well as under Bazel.
    previous_test_tmpdir_ = std::getenv("TEST_TMPDIR") == nullptr ? "" : std::getenv("TEST_TMPDIR");
    if (previous_test_tmpdir_.empty()) _putenv_s("TEST_TMPDIR", ".");
    _putenv_s("YAMATANA_LIVE_CONVERSION", "1");
  }

  void TearDown() override {
    _putenv_s("TEST_TMPDIR", previous_test_tmpdir_.c_str());
    _putenv_s("YAMATANA_TEST_INPUT_FEATURES", "");
    _putenv_s("YAMATANA_LIVE_CONVERSION", "");
    SessionTest::TearDown();
  }

 private:
  std::string previous_test_tmpdir_;
};

TEST_F(FumioriInputFeatureTest, EnglishPhraseStaysUncommittedUntilEnter) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("japan", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  EXPECT_FALSE(command.output().has_result());
  InsertCharacterChars("as", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  InsertCharacterChars("number", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  InsertCharacterChars("one", &session, &command);
  EXPECT_EQ(session.context().composer().GetRawString(), "japan as number one");
  EXPECT_SINGLE_SEGMENT("japan as number one", command);
  EXPECT_FALSE(command.output().has_result());
  ASSERT_TRUE(SendKey("Enter", &session, &command));
  EXPECT_RESULT("japan as number one", command);
}

TEST_F(FumioriInputFeatureTest, SpaceStillConvertsJapanese) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("aiueo", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  ASSERT_TRUE(command.output().has_preedit());
  EXPECT_FALSE(command.output().has_result());
}

TEST_F(FumioriInputFeatureTest, EnglishCandidatesIncludeTitleCase) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("japan", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  InsertCharacterChars("as", &session, &command);
  ASSERT_TRUE(SendKey("Tab", &session, &command));
  EXPECT_TRUE(command.output().has_candidate_window());
  EXPECT_NE(command.output().DebugString().find("Japan As"), std::string::npos);
}

TEST_F(FumioriInputFeatureTest, EnglishPhraseCanReturnToJapanese) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  for (const char* word : {"japan", "as", "number"}) {
    InsertCharacterChars(word, &session, &command);
    ASSERT_TRUE(SendKey("Space", &session, &command));
  }
  InsertCharacterChars("one", &session, &command);
  for (char ch : std::string("woyonde")) {
    InsertCharacterChars(std::string(1, ch), &session, &command);
    EXPECT_FALSE(command.output().has_result());
  }
  EXPECT_EQ(session.context().composer().GetRawString(), "japan as number onewoyonde");
  ASSERT_TRUE(SendKey("Enter", &session, &command));
  ASSERT_TRUE(command.output().has_result());
  EXPECT_TRUE(command.output().result().value().starts_with("japan as number one"));
}

TEST_F(FumioriInputFeatureTest, TechnicalNamesAndCompactPhrasesStayUncommitted) {
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"python", "Python"},
        {"html", "HTML"}, {"pdf", "PDF"}, {"office", "Office"},
        {"reddit", "Reddit"}, {"youtube", "YouTube"},
        {"japanasnumberone", "Japan as Number One"},
        {"thedieiscast", "The Die Is Cast"}, {"thediascast", "The Die Is Cast"}}) {
    SCOPED_TRACE(raw);
    Session session(*mock_data_engine_);
    InitSessionToPrecomposition(&session);
    commands::Command command;
    InsertCharacterChars(std::string(raw), &session, &command);
    EXPECT_SINGLE_SEGMENT(expected, command);
    EXPECT_FALSE(command.output().has_result());
    ASSERT_TRUE(SendKey("Enter", &session, &command));
    EXPECT_RESULT(expected, command);
  }
}

TEST_F(FumioriInputFeatureTest, OffersPythonCompletionFromPytho) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("pytho", &session, &command);
  EXPECT_FALSE(command.output().has_result());
  ASSERT_TRUE(SendKey("Space", &session, &command));
  EXPECT_SINGLE_SEGMENT("Python", command);
  ASSERT_TRUE(SendKey("Enter", &session, &command));
  EXPECT_RESULT("Python", command);
}

TEST_F(FumioriInputFeatureTest, HtmlAndPdfThenJapaneseWithoutModeSwitch) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("html", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  InsertCharacterChars("pdf", &session, &command);
  EXPECT_SINGLE_SEGMENT("HTML PDF", command);
  EXPECT_FALSE(command.output().has_result());
  for (char ch : std::string("woyomu")) {
    InsertCharacterChars(std::string(1, ch), &session, &command);
    EXPECT_FALSE(command.output().has_result());
  }
  EXPECT_EQ(session.context().composer().GetRawString(), "html pdfwoyomu");
  ASSERT_TRUE(SendKey("Enter", &session, &command));
  ASSERT_TRUE(command.output().has_result());
  EXPECT_TRUE(command.output().result().value().starts_with("HTML PDF"));
}

TEST_F(FumioriInputFeatureTest, EnglishNameInsideJapaneseStaysEditable) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  for (char ch : std::string("kinougithubactionsdehasiraseta")) {
    InsertCharacterChars(std::string(1, ch), &session, &command);
    EXPECT_FALSE(command.output().has_result());
  }
  EXPECT_EQ(session.context().composer().GetRawString(), "kinougithubactionsdehasiraseta");
  EXPECT_NE(command.output().DebugString().find("GitHub Actions"), std::string::npos);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  EXPECT_FALSE(command.output().has_result());
  EXPECT_NE(command.output().DebugString().find("GitHub Actions"), std::string::npos);
  ASSERT_TRUE(SendKey("Enter", &session, &command));
  ASSERT_TRUE(command.output().has_result());
  EXPECT_NE(command.output().result().value().find("GitHub Actions"), std::string::npos);
}

TEST_F(FumioriInputFeatureTest, MixedEnglishTechnicalTermsInPreedit) {
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"githubactionsdewindowsmuke", "GitHub Actions"},
        {"cpuyorimodirectmlnohougaosoi", "DirectML"},
        {"pythondecodewokaitegithubnipushshita", "push"}}) {
    SCOPED_TRACE(raw);
    Session session(*mock_data_engine_);
    InitSessionToPrecomposition(&session);
    commands::Command command;
    for (char ch : raw) {
      InsertCharacterChars(std::string(1, ch), &session, &command);
      ASSERT_FALSE(command.output().has_result());
    }
    ASSERT_TRUE(command.output().has_preedit());
    std::string displayed;
    for (const auto& part : command.output().preedit().segment()) displayed += part.value();
    EXPECT_NE(displayed.find(expected), std::string::npos) << displayed;
    EXPECT_EQ(session.context().composer().GetRawString(), raw);
  }
}

TEST_F(FumioriInputFeatureTest, CompactEnglishAndJapaneseNamesOfferAlternatives) {
  for (const auto [raw, expected] :
       {std::pair<std::string_view, std::string_view>{"canyousendmethefile", "can you send me the file"},
        {"yokohama", "Yokohama"}}) {
    SCOPED_TRACE(raw);
    Session session(*mock_data_engine_);
    InitSessionToPrecomposition(&session);
    commands::Command command;
    InsertCharacterChars(std::string(raw), &session, &command);
    EXPECT_EQ(command.output().DebugString().find(expected), std::string::npos);
    ASSERT_TRUE(SendKey("Tab", &session, &command));
    EXPECT_FALSE(command.output().has_result());
    EXPECT_NE(command.output().DebugString().find(expected), std::string::npos);
  }
}

TEST_F(FumioriInputFeatureTest, AiIsOfferedAlongsideJapaneseConversion) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("ai", &session, &command);
  ASSERT_TRUE(SendKey("Space", &session, &command));
  ASSERT_TRUE(SendKey("Space", &session, &command));
  EXPECT_FALSE(command.output().has_result());
  EXPECT_NE(command.output().DebugString().find("\"AI\""), std::string::npos);
}
#endif

'''


def patch_checkout(checkout):
    edit(checkout, "session/BUILD.bazel", [
        ('        "//composer",\n', '        "//composer",\n        "//rewriter:fumiori_english",\n        "//rewriter:fumiori_input_settings",\n'),
    ])
    engine_build = checkout / "src/engine/BUILD.bazel"
    build = engine_build.read_text(encoding="utf-8")
    start = build.index('    name = "engine_converter",')
    build = build[:start] + replace_once(
        build[start:], '    deps = [\n',
        '    deps = [\n        "//rewriter:fumiori_english",\n        "//rewriter:fumiori_input_settings",\n',
        "engine_converter dependencies",
    )
    engine_build.write_text(build, encoding="utf-8")
    edit(checkout, "session/session_test.cc", [
        ('#include "session/session.h"', '#include "session/session.h"\n\n#include <cstdlib>'),
        ('TEST_F(SessionTest, TestSendKey) {', SESSION_TESTS + 'TEST_F(SessionTest, TestSendKey) {'),
    ])
    edit(checkout, "session/session.h", [
        ('  std::unique_ptr<ImeContext> context_;',
         '  std::unique_ptr<ImeContext> context_;\n  std::string pending_english_space_;'),
    ])
    edit(checkout, "session/session.cc", [
        ('#include "session/session.h"',
         '#include "session/session.h"\n\n#include "rewriter/english_detector.h"\n#include "rewriter/fumiori_input_settings.h"'),
        ('// Set session state to the given state', SESSION_HELPERS + '// Set session state to the given state'),
        ('bool Session::SendCommand(commands::Command* command) {\n',
         'bool Session::SendCommand(commands::Command* command) {\n  pending_english_space_.clear();\n'),
        ('  // To support indirect IME on/off by using KeyEvent::activated, use effective',
         '''  if (!FumioriAsciiLetter(command->input().key())) {
    pending_english_space_.clear();
  }
  // To support indirect IME on/off by using KeyEvent::activated, use effective'''),
        ('''  const std::string composition = context_->composer().GetQueryForConversion();
  bool should_commit = (context_->state() == ImeContext::CONVERSION);''',
         '''  const std::string pending = std::exchange(pending_english_space_, {});
  if (!pending.empty() && context_->state() == ImeContext::CONVERSION &&
      FumioriEnglishAvailable(*context_) && FumioriAsciiLetter(key) &&
      pending == context_->composer().GetRawString()) {
    const std::string initial(1, static_cast<char>(key.key_code()));
    if (fumiori::IsEnglishPrefix(initial)) {
      context_->mutable_converter()->Cancel();
      SetSessionState(ImeContext::COMPOSITION, context_.get());
      context_->mutable_composer()->InsertCharacterPreedit(" ");
    }
  }
  const std::string composition = context_->composer().GetQueryForConversion();
  bool should_commit = (context_->state() == ImeContext::CONVERSION);'''),
        ('''bool Session::Convert(commands::Command* command) {
  command->mutable_output()->set_consumed(true);''',
         '''bool Session::Convert(commands::Command* command) {
  command->mutable_output()->set_consumed(true);
  if (context_->state() == ImeContext::COMPOSITION &&
      command->input().key().special_key() == commands::KeyEvent::SPACE &&
      FumioriEnglishAvailable(*context_)) {
    const std::string raw = context_->composer().GetRawString();
    const auto settings = fumiori::GetInputSettings();
    const bool spelling = settings.typo_correction && settings.typo_auto_commit_live;
    const auto phrase = fumiori::AnalyzeEnglishPhrase(raw, spelling, false);
    if (raw.ends_with(' ') &&
        !fumiori::AnalyzeEnglishPhrase(
            std::string_view(raw).substr(0, raw.size() - 1), spelling, false).value.empty()) {
      context_->mutable_composer()->Backspace();
    }
    if (!phrase.value.empty() && !raw.ends_with(' ') &&
        phrase.japanese_tail == std::string::npos) {
      context_->mutable_composer()->InsertCharacterPreedit(" ");
      ClearUndoContext();
      if (Suggest(command->input())) {
        Output(command);
      } else {
        OutputComposition(command);
      }
      return true;
    }
    if (fumiori::CanStartEnglishPhrase(raw, spelling)) {
      pending_english_space_ = raw;
    }
  }'''),
    ])
    edit(checkout, "engine/engine_converter.cc", [
        ('#include "engine/engine_converter.h"',
         '#include "engine/engine_converter.h"\n\n#include "rewriter/english_detector.h"\n#include "rewriter/fumiori_input_settings.h"'),
        ('bool EngineConverter::Convert(const composer::Composer& composer) {',
         ENGLISH_CANDIDATES + 'bool EngineConverter::Convert(const composer::Composer& composer) {'),
        ('''  if (!converter_->StartConversion(conversion_request, &segments_)) {''',
         '''  if (!FillFumioriMixedConversion(composer, conversion_request, *converter_, false, &segments_) &&
      !FillFumioriEnglishCandidates(composer, false, &segments_) &&
      !converter_->StartConversion(conversion_request, &segments_)) {'''),
        ('''  bool result = converter_->StartPrediction(conversion_request, &segments_);''',
         '''  bool result = FillFumioriEnglishCandidates(composer, true, &segments_) ||
                FillFumioriMixedConversion(composer, conversion_request, *converter_, true, &segments_) ||
                converter_->StartPrediction(conversion_request, &segments_);'''),
        ('''  if (predict_expand || predict_first) {''',
         '''  const bool english_phrase = FillFumioriEnglishCandidates(composer, true, &segments_) ||
      FillFumioriMixedConversion(composer, conversion_request, *converter_, true, &segments_);
  if (!english_phrase && (predict_expand || predict_first)) {'''),
        ('''    if (!result && predict_first) {''',
         '''    if (!result && predict_first && !AddFumioriCompactSuggestion(composer, &segments_)) {'''),
        ('''  } else {
    converter_->PrependCandidates(conversion_request, previous_suggestions_,
                                  &segments_);
  }''',
         '''  } else if (!english_phrase) {
    converter_->PrependCandidates(conversion_request, previous_suggestions_,
                                  &segments_);
  }
  if (!english_phrase) AddFumioriCompactSuggestion(composer, &segments_);'''),
        ('''  if (!IsLiveConversionSettingEnabled()) return -1;
  if (composer.Empty()) return -1;''',
         '''  const bool ordinary_live_enabled = IsLiveConversionSettingEnabled();
  if (composer.Empty()) return -1;'''),
        ('''  if (seg.candidates_size() == 0) return -1;

  const std::string pred_query''',
         '''  if (seg.candidates_size() == 0) return -1;
  if (!ordinary_live_enabled) {
    const auto settings = fumiori::GetInputSettings();
    const auto& candidate = seg.candidate(0);
    const bool english = settings.auto_english_phrase &&
        (candidate.attributes & converter::Attribute::NO_LEARNING) &&
        (candidate.attributes & converter::Attribute::ENGLISH);
    const bool correction = settings.typo_auto_commit_live &&
        (candidate.attributes & converter::Attribute::TYPING_CORRECTION);
    if ((!english && !correction) ||
        !(candidate.attributes & converter::Attribute::REALTIME_TOP) ||
        candidate.key != composer.GetQueryForConversion()) return -1;
    return 0;
  }

  const std::string pred_query'''),
        ('''  if (!pending_ascii.empty()) {
    display.append(pending_ascii);
  }''',
         '''  if (!pending_ascii.empty() && cand.key != composer.GetQueryForConversion()) {
    display.append(pending_ascii);
  }'''),
    ])
    edit(checkout, "rewriter/language_aware_rewriter.cc", [
        ('#include "rewriter/language_aware_rewriter.h"',
         '#include "rewriter/language_aware_rewriter.h"\n\n#include "rewriter/fumiori_input_settings.h"\n#include "rewriter/typo_corrector.h"'),
        ('''  if (!IsEnabled(request)) {
    return RewriterInterface::NOT_AVAILABLE;
  }''',
         '''  if (!IsEnabled(request) &&
      (IsMobileRequest(request) || !fumiori::GetInputSettings().typo_correction)) {
    return RewriterInterface::NOT_AVAILABLE;
  }'''),
        ('''  if (!IsEnabled(request)) {
    return false;
  }
  return FillRawText(request, segments);''',
         '''  const auto settings = fumiori::GetInputSettings();
  const auto& composer = request.composer();
  if (settings.typo_correction && !IsMobileRequest(request) &&
      composer.GetInputMode() == transliteration::HIRAGANA &&
      composer.GetCursor() == composer.GetLength() &&
      segments->conversion_segments_size() == 1 &&
      fumiori::AddJapaneseTypingCorrections(
          composer.GetRawString(), composer.GetQueryForConversion(), *dictionary_,
          settings.typo_auto_commit_live, segments->mutable_conversion_segment(0))) {
    return true;
  }
  return IsEnabled(request) && FillRawText(request, segments);'''),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    patch_checkout(parser.parse_args().checkout)

