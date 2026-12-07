"""Start live conversion corrections on an ambiguous interior segment."""

import argparse
from pathlib import Path

from patch_mozc_input_features import edit


SELECT_FOCUS = r"""
bool IsLiveConversionSettingEnabled();
int FindLiveConversionCandidateIndex(const Segments& segments,
                                     const composer::Composer& composer);

size_t SelectLiveCorrectionSegment(const Segments& segments) {
  const size_t count = segments.conversion_segments_size();
  const size_t middle = (count - 1) / 2;
  const size_t begin = count > 2 ? 1 : 0;
  const size_t end = count > 2 ? count - 1 : count;
  size_t best = middle;
  std::optional<int> best_gap;
  const auto distance = [count](size_t index) {
    return index * 2 < count - 1 ? count - 1 - index * 2
                                 : index * 2 - (count - 1);
  };
  for (size_t index = begin; index < end; ++index) {
    const auto gap = segments.conversion_segment(index).correction_score_gap();
    if (gap && (!best_gap || *gap < *best_gap ||
                (*gap == *best_gap && distance(index) < distance(best)))) {
      best = index;
      best_gap = gap;
    }
  }
  return best;
}

"""


FOCUS_TEST = r"""
#ifdef _WIN32

TEST_F(EngineConverterTest, FumioriCompletionPredictsOnlyTheTailAndTabAdoptsIt) {
  const char* previous = std::getenv("YAMATANA_LIVE_CONVERSION");
  struct RestoreLive {
    std::string value;
    ~RestoreLive() { _putenv_s("YAMATANA_LIVE_CONVERSION", value.c_str()); }
  } restore{previous ? previous : ""};
  _putenv_s("YAMATANA_LIVE_CONVERSION", "1");
  config_->set_use_dictionary_suggest(true);
  config_->set_use_realtime_conversion(true);
  composer_->SetPreeditTextForTestOnly("ほんじつはどうもありがと");

  Segments live;
  AddSegmentWithSingleCandidate(&live, "ほんじつはどうもありがと", "本日はどうもありがと");
  live.mutable_conversion_segment(0)->mutable_candidate(0)->attributes =
      converter::Attribute::REALTIME_TOP;
  FillT13Ns(&live, composer_.get());

  Segments completion;
  auto* comp_seg = completion.add_segment();
  comp_seg->set_key("ありがと");
  auto* c0 = comp_seg->add_candidate();
  c0->key = "ありがとうございます";
  c0->value = "ありがとうございます";
  auto* c1 = comp_seg->add_candidate();
  c1->key = "ありがとうございました";
  c1->value = "ありがとうございました";

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter engine(mock_converter, request_, config_);
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce([&](const ConversionRequest& request, Segments* segments) {
        EXPECT_EQ(request.key(), "ほんじつはどうもありがと");
        *segments = live;
        return true;
      })
      .WillOnce([&](const ConversionRequest& request, Segments* segments) {
        EXPECT_EQ(request.key(), "ありがと");
        EXPECT_EQ(request.context().preceding_text(), "本日はどうも");
        *segments = completion;
        return true;
      });
  ASSERT_TRUE(engine.Suggest(*composer_, Context::default_instance()));
  commands::Output output;
  engine.FillOutput(*composer_, &output);
  ASSERT_TRUE(output.preedit().has_input_strip());
  EXPECT_EQ(output.preedit().input_strip().prediction_suffix(), "うございます");
  EXPECT_EQ(output.preedit().segment(0).value(), "本日はどうもありがと");
  EXPECT_FALSE(output.has_result());
  // Candidate window must show only the tail predictions anchored at the tail,
  // never echoing the live-converted sentence itself.
  ASSERT_TRUE(output.has_candidate_window());
  ASSERT_EQ(output.candidate_window().candidate_size(), 2);
  EXPECT_EQ(output.candidate_window().position(), 6);
  EXPECT_EQ(output.candidate_window().candidate(0).value(), "ありがとうございます");
  EXPECT_EQ(output.candidate_window().candidate(1).value(), "ありがとうございました");

  // Pressing Tab adopts the first prediction immediately and keeps the list open
  // so another Tab cycles to the next prediction.
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _)).Times(0);
  ASSERT_TRUE(engine.Predict(*composer_));
  output.Clear();
  engine.FillOutput(*composer_, &output);
  EXPECT_EQ(output.preedit().segment(0).value(), "本日はどうもありがとうございます");
  EXPECT_FALSE(output.has_result());
  EXPECT_FALSE(output.preedit().has_input_strip());
  ASSERT_TRUE(output.has_candidate_window());
  EXPECT_EQ(output.candidate_window().focused_index(), 0);

  engine.CandidateNext(*composer_);
  output.Clear();
  engine.FillOutput(*composer_, &output);
  EXPECT_EQ(output.preedit().segment(0).value(), "本日はどうもありがとうございました");
  ASSERT_TRUE(output.has_candidate_window());
  EXPECT_EQ(output.candidate_window().focused_index(), 1);
}

TEST_F(EngineConverterTest, FumioriTailPredictionSupportsKanjiReplacementAndHidesMirror) {
  const char* previous = std::getenv("YAMATANA_LIVE_CONVERSION");
  struct RestoreLive {
    std::string value;
    ~RestoreLive() { _putenv_s("YAMATANA_LIVE_CONVERSION", value.c_str()); }
  } restore{previous ? previous : ""};
  _putenv_s("YAMATANA_LIVE_CONVERSION", "1");
  config_->set_use_dictionary_suggest(true);
  config_->set_use_realtime_conversion(true);
  composer_->SetPreeditTextForTestOnly("きょうのかいぎをかくに");

  Segments live;
  AddSegmentWithSingleCandidate(&live, "きょうのかいぎをかくに", "今日の会議を角に");
  auto* live_cand = live.mutable_conversion_segment(0)->mutable_candidate(0);
  live_cand->attributes = converter::Attribute::REALTIME_TOP;
  live_cand->inner_segment_boundary.push_back(
      converter::EncodeLengths(12, 9, 9, 6).value());  // きょうの / 今日の
  live_cand->inner_segment_boundary.push_back(
      converter::EncodeLengths(12, 9, 9, 6).value());  // かいぎを / 会議を
  live_cand->inner_segment_boundary.push_back(
      converter::EncodeLengths(9, 6, 6, 3).value());   // かくに / 角に
  FillT13Ns(&live, composer_.get());

  Segments tail_preds;
  auto* seg = tail_preds.add_segment();
  seg->set_key("かくに");
  auto* p0 = seg->add_candidate();
  p0->key = "かくにん";
  p0->value = "確認";
  auto* p1 = seg->add_candidate();
  p1->key = "かくにんします";
  p1->value = "確認します";

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter engine(mock_converter, request_, config_);
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce([&](const ConversionRequest& request, Segments* segments) {
        *segments = live;
        return true;
      })
      .WillOnce([&](const ConversionRequest& request, Segments* segments) {
        EXPECT_EQ(request.key(), "かくに");
        EXPECT_EQ(request.context().preceding_text(), "今日の会議を");
        *segments = tail_preds;
        return true;
      });
  ASSERT_TRUE(engine.Suggest(*composer_, Context::default_instance()));
  commands::Output output;
  engine.FillOutput(*composer_, &output);
  EXPECT_EQ(output.preedit().segment(0).value(), "今日の会議を角に");
  ASSERT_EQ(output.preedit().input_strip().segments_size(), 3);
  EXPECT_EQ(output.preedit().input_strip().segments(0).reading(), "きょうの");
  EXPECT_EQ(output.preedit().input_strip().segments(1).reading(), "かいぎを");
  EXPECT_EQ(output.preedit().input_strip().segments(2).reading(), "かくに");
  ASSERT_TRUE(output.has_candidate_window());
  ASSERT_EQ(output.candidate_window().candidate_size(), 2);
  EXPECT_EQ(output.candidate_window().position(), 6);
  EXPECT_EQ(output.candidate_window().candidate(0).value(), "確認");
  EXPECT_EQ(output.candidate_window().candidate(1).value(), "確認します");

  ASSERT_TRUE(engine.Predict(*composer_));
  output.Clear();
  engine.FillOutput(*composer_, &output);
  EXPECT_EQ(output.preedit().segment(0).value(), "今日の会議を確認");
}

TEST_F(EngineConverterTest, FumioriHidesCandidateWindowWhenOnlyLiveMirrorExists) {
  const char* previous = std::getenv("YAMATANA_LIVE_CONVERSION");
  struct RestoreLive {
    std::string value;
    ~RestoreLive() { _putenv_s("YAMATANA_LIVE_CONVERSION", value.c_str()); }
  } restore{previous ? previous : ""};
  _putenv_s("YAMATANA_LIVE_CONVERSION", "1");
  config_->set_use_dictionary_suggest(true);
  config_->set_use_realtime_conversion(true);
  composer_->SetPreeditTextForTestOnly("きょうは");

  Segments live;
  AddSegmentWithSingleCandidate(&live, "きょうは", "今日は");
  live.mutable_conversion_segment(0)->mutable_candidate(0)->attributes =
      converter::Attribute::REALTIME_TOP;
  FillT13Ns(&live, composer_.get());

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter engine(mock_converter, request_, config_);
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce([&](const ConversionRequest& request, Segments* segments) {
        *segments = live;
        return true;
      });
  ASSERT_TRUE(engine.Suggest(*composer_, Context::default_instance()));
  commands::Output output;
  engine.FillOutput(*composer_, &output);
  EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
  EXPECT_FALSE(output.has_candidate_window());
}

TEST_F(EngineConverterTest, LiveCorrectionSelectsAnAmbiguousInteriorSegment) {
  const char* previous = std::getenv("YAMATANA_LIVE_CONVERSION");
  const std::string saved = previous ? previous : "";
  _putenv_s("YAMATANA_LIVE_CONVERSION", "1");
  composer_->InsertCharacterPreedit("あいうえお");
  Segments live;
  SetAiueo(&live);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  SetState(EngineConverterInterface::SUGGESTION, &converter);
  SetSegments(live, &converter);

  Segments converted;
  const std::array<int, 5> gaps{0, 70, 50, 10, 1};
  for (int gap : gaps) {
    auto* segment = converted.add_segment();
    segment->set_key("あ");
    segment->add_candidate()->value = "亜";
    segment->set_correction_score_gap(gap);
  }
  FillT13Ns(&converted, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(converted), Return(true)));
  const bool ok = converter.Convert(*composer_);
  _putenv_s("YAMATANA_LIVE_CONVERSION", saved.c_str());
  ASSERT_TRUE(ok);
  EXPECT_EQ(GetSegmentIndex(converter), 3);
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_EQ(output.preedit().cursor(), 3);
  EXPECT_EQ(output.preedit().segment(3).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);
}

TEST_F(EngineConverterTest, LiveCorrectionFocusesTheMiddleInIncognito) {
  const char* previous = std::getenv("YAMATANA_LIVE_CONVERSION");
  const std::string saved = previous ? previous : "";
  _putenv_s("YAMATANA_LIVE_CONVERSION", "1");
  config_->set_incognito_mode(true);
  composer_->InsertCharacterPreedit("あいうえお");
  Segments live;
  SetAiueo(&live);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  SetState(EngineConverterInterface::SUGGESTION, &converter);
  SetSegments(live, &converter);

  Segments converted;
  for (const auto* word : {"あい", "う", "えお"}) {
    auto* segment = converted.add_segment();
    segment->set_key(word);
    segment->add_candidate()->value = word;
  }
  FillT13Ns(&converted, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(converted), Return(true)));
  const bool ok = converter.Convert(*composer_);
  _putenv_s("YAMATANA_LIVE_CONVERSION", saved.c_str());
  ASSERT_TRUE(ok);
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_EQ(GetSegmentIndex(converter), 1);
  EXPECT_EQ(output.preedit().cursor(), 2);
  EXPECT_EQ(output.preedit().segment(1).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);
}
#endif

"""


def patch_checkout(checkout):
    edit(checkout, "converter/segments.h", [
        ("#include <memory>", "#include <memory>\n#include <optional>"),
        ("  // For debug. Candidate words removed through conversion process.",
         "  std::optional<int> correction_score_gap() const { return correction_score_gap_; }\n"
         "  void set_correction_score_gap(std::optional<int> gap) { correction_score_gap_ = gap; }\n\n"
         "  // For debug. Candidate words removed through conversion process."),
        ("  SegmentType segment_type_ = FREE;",
         "  SegmentType segment_type_ = FREE;\n  std::optional<int> correction_score_gap_;"),
    ])
    edit(checkout, "converter/segments.cc", [
        ("      segment_type_(x.segment_type_) {",
         "      segment_type_(x.segment_type_),\n"
         "      correction_score_gap_(x.correction_score_gap_) {"),
        ("  clear_candidates();\n  DeepCopyCandidates(x.candidates_);",
         "  clear_candidates();\n  correction_score_gap_ = x.correction_score_gap_;\n"
         "  DeepCopyCandidates(x.candidates_);"),
        ("void Segment::clear_candidates() {\n",
         "void Segment::clear_candidates() {\n  correction_score_gap_.reset();\n"),
    ])
    edit(checkout, "engine/engine_converter.h", [
        ("  size_t segment_index_;", "  size_t segment_index_;\n  bool live_correction_ = false;"),
    ])
    edit(checkout, "engine/engine_converter.cc", [
        ("// Calculate cursor offset for committed text.",
         SELECT_FOCUS + "// Calculate cursor offset for committed text."),
        ("  options.enable_user_history_for_conversion = preferences.use_history;",
         "  const bool correcting_live_input = CheckState(SUGGESTION) &&\n"
         "      composer.GetInputFieldType() == commands::Context::NORMAL &&\n"
         "      IsLiveConversionSettingEnabled() &&\n"
         "      FindLiveConversionCandidateIndex(segments_, composer) >= 0;\n"
         "  options.enable_user_history_for_conversion = preferences.use_history;"),
        ("  segment_index_ = 0;\n  state_ = CONVERSION;\n  // If TalkBack",
         "  live_correction_ = correcting_live_input && segments_.conversion_segments_size() > 1;\n"
         "  segment_index_ = live_correction_ ? SelectLiveCorrectionSegment(segments_) : 0;\n"
         "  state_ = CONVERSION;\n  // If TalkBack"),
        ("void EngineConverter::ResetState() {\n",
         "void EngineConverter::ResetState() {\n  live_correction_ = false;\n"),
        ("                         candidate_list_.focused_id(), preedit);",
         "                         candidate_list_.focused_id(), preedit);\n"
         "  if (live_correction_ && CheckState(CONVERSION) && preedit->has_highlighted_position()) {\n"
         "    preedit->set_cursor(preedit->highlighted_position());\n"
         "  }"),
    ])
    edit(checkout, "engine/engine_converter_test.cc", [
        ("#include <cstdint>", "#include <cstdint>\n#include <cstdlib>"),
        ("TEST_F(EngineConverterTest, MultiSegmentsConversion) {",
         FOCUS_TEST + "TEST_F(EngineConverterTest, MultiSegmentsConversion) {"),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    patch_checkout(parser.parse_args().checkout)
