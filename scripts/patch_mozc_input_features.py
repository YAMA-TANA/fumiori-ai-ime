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

bool FillFumioriEnglishCandidates(const composer::Composer& composer,
                                  bool allow_partial, Segments* segments) {
  if (!fumiori::GetInputSettings().auto_english_phrase ||
      composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() == commands::Context::PASSWORD ||
      composer.GetCursor() != composer.GetLength()) return false;
  const std::string raw = composer.GetRawString();
  if (raw.find(' ') == std::string::npos) return false;
  const auto settings = fumiori::GetInputSettings();
  const auto phrase = fumiori::AnalyzeEnglishPhrase(
      raw, settings.typo_correction, allow_partial);
  if (phrase.value.empty() || phrase.japanese_tail != std::string::npos) return false;

  const std::string key = composer.GetQueryForConversion();
  segments->InitForConvert(key);
  auto* segment = segments->mutable_conversion_segment(0);
  auto add = [&](const std::string& value, bool correction) {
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
    if (segment->candidates_size() == 1) {
      candidate->attributes |= converter::Attribute::REALTIME_TOP;
    }
    if (correction) {
      candidate->attributes |= converter::Attribute::TYPING_CORRECTION;
      candidate->description = "誤字補正";
    }
  };
  if (phrase.corrected && !settings.typo_auto_commit_live) add(raw, false);
  add(phrase.value, phrase.corrected);
  if (phrase.corrected) add(raw, false);
  add(fumiori::EnglishTitleCase(phrase.value), false);
  add(fumiori::EnglishUpperCase(phrase.value), false);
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
  std::string committed;
  for (char ch : std::string("woyonde")) {
    InsertCharacterChars(std::string(1, ch), &session, &command);
    if (command.output().has_result()) committed += command.output().result().value();
  }
  EXPECT_EQ(committed, "japan as number one");
  EXPECT_EQ(session.context().composer().GetRawString(), "woyonde");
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
        ('''  SetSessionState(ImeContext::COMPOSITION, context_.get());
  if (CanStartAutoConversion(key)) {''',
         '''  SetSessionState(ImeContext::COMPOSITION, context_.get());
  if (FumioriAsciiLetter(key) && FumioriEnglishAvailable(*context_)) {
    const std::string raw = context_->composer().GetRawString();
    if (raw.find(' ') != std::string::npos) {
      const auto settings = fumiori::GetInputSettings();
      const auto phrase = fumiori::AnalyzeEnglishPhrase(
          raw, settings.typo_correction && settings.typo_auto_commit_live, true);
      if (phrase.japanese_tail != std::string::npos) {
        PushUndoContext();
        CommitStringDirectly(raw.substr(0, phrase.japanese_tail), phrase.value, command);
        for (char ch : raw.substr(phrase.japanese_tail)) {
          context_->mutable_composer()->InsertCharacter(std::string(1, ch));
        }
        SetSessionState(ImeContext::COMPOSITION, context_.get());
      }
    }
  }
  if (CanStartAutoConversion(key)) {'''),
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
         '''  if (!FillFumioriEnglishCandidates(composer, false, &segments_) &&
      !converter_->StartConversion(conversion_request, &segments_)) {'''),
        ('''  bool result = converter_->StartPrediction(conversion_request, &segments_);''',
         '''  bool result = FillFumioriEnglishCandidates(composer, true, &segments_) ||
                converter_->StartPrediction(conversion_request, &segments_);'''),
        ('''  if (predict_expand || predict_first) {''',
         '''  const bool english_phrase = FillFumioriEnglishCandidates(composer, true, &segments_);
  if (!english_phrase && (predict_expand || predict_first)) {'''),
        ('''  } else {
    converter_->PrependCandidates(conversion_request, previous_suggestions_,
                                  &segments_);
  }''',
         '''  } else if (!english_phrase) {
    converter_->PrependCandidates(conversion_request, previous_suggestions_,
                                  &segments_);
  }'''),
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
        candidate.value.find(' ') != std::string::npos;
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

