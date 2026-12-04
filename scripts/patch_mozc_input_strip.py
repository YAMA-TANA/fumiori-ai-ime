"""Wire the input strip through the Mozc composer, TSF and renderer."""

import argparse
from pathlib import Path

from patch_mozc_input_features import edit


STRIP_PROTOCOL = """
  // Offsets count Unicode characters in reading + pending_romaji.
  message InputStrip {
    optional string reading = 1;
    optional string pending_romaji = 2;
    optional uint32 converted_length = 3;
    optional uint32 cursor = 4;
    optional string recent_keys = 5;
    optional string backspace_target = 6;
    optional uint32 last_input_index = 7;
  }
  optional InputStrip input_strip = 5;
"""

COMPOSER_PENDING = r"""
std::string Composer::GetPendingRomaji() const {
  const std::string visible = composition_.GetStringWithTrimMode(ASIS);
  const std::string complete = composition_.GetStringWithTrimMode(TRIM);
  if (!visible.starts_with(complete) || visible == complete) return {};
  const auto pending = japanese_util::FullWidthAsciiToHalfWidthAscii(
      absl::string_view(visible).substr(complete.size()));
  if (Util::GetScriptType(pending) != Util::ALPHABET ||
      Util::CharsLen(pending) != pending.size()) return {};
  return pending;
}

"""

FILL_STRIP = r"""
void FillInputStrip(const composer::Composer& composer,
                    const converter::Candidate* displayed,
                    commands::Preedit* preedit) {
  if (composer.Empty() || composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() != commands::Context::NORMAL ||
      !IsLiveConversionSettingEnabled()) return;

  const std::string raw_reading = composer.GetStringForPreedit();
  const std::string pending = composer.GetPendingRomaji();
  const size_t length = Util::CharsLen(raw_reading);
  if (length == 0 || pending.size() > length) return;
  const size_t reading_length = length - pending.size();
  const size_t cursor = std::min(composer.GetCursor(), length);
  auto* strip = preedit->mutable_input_strip();
  strip->set_reading(std::string(Util::Utf8SubString(raw_reading, 0, reading_length)));
  strip->set_pending_romaji(pending);
  strip->set_cursor(cursor);
  if (displayed != nullptr && displayed->value != displayed->key) {
    strip->set_converted_length(std::min(reading_length, Util::CharsLen(displayed->key)));
  }
  if (cursor > 0) {
    if (cursor > reading_length) {
      strip->set_backspace_target(pending.substr(cursor - reading_length - 1, 1));
    } else {
      strip->set_backspace_target(
          std::string(Util::Utf8SubString(raw_reading, cursor - 1, 1)));
    }
  }
  const std::string raw_keys = composer.GetRawSubString(0, composer.GetCursor());
  const size_t raw_length = Util::CharsLen(raw_keys);
  constexpr size_t kRecentKeys = 4;
  strip->set_recent_keys(std::string(
      Util::Utf8SubString(raw_keys, raw_length > kRecentKeys ? raw_length - kRecentKeys : 0)));
}

"""

CARET = r"""
bool FillInputStripCaret(ITfContext* context, TfEditCookie cookie,
                         ApplicationInfo* app_info) {
  auto caret = GetSelectionRange(context, cookie);
  wil::com_ptr_nothrow<ITfContextView> view;
  if (!caret || FAILED(context->GetActiveView(&view)) || !view ||
      FAILED(caret->Collapse(cookie, TF_ANCHOR_END))) return false;
  RECT rect = {};
  const auto read_extent = [&] {
    bool clipped = false;
    return SUCCEEDED(TipRangeUtil::GetTextExt(view.get(), cookie, caret.get(),
                                             &rect, &clipped)) &&
           !clipped && rect.bottom > rect.top;
  };
  if (!read_extent()) {
    // Some text stores only return a rectangle for a nonempty range.
    LONG shifted = 0;
    if (FAILED(caret->ShiftStart(cookie, -1, &shifted, nullptr)) || shifted != -1 ||
        !read_extent()) return false;
    rect.left = rect.right;
  }
  auto* anchor = app_info->mutable_input_strip_caret();
  anchor->set_left(rect.left);
  anchor->set_top(rect.top);
  anchor->set_right(rect.right);
  anchor->set_bottom(rect.bottom);
  return true;
}

"""

RENDER_STRIP = r"""
  const auto update_strip = [&](const RECT* candidate = nullptr) {
    const auto& preedit = output.preedit();
    if (!preedit.has_input_strip() || is_convert_or_predict) {
      input_strip_.Hide();
      return;
    }
    const auto& anchor = app_info.input_strip_caret();
    const auto& composition = app_info.composition_target();
    const auto& point = composition.top_left();
    RECT logical{};
    if (app_info.has_input_strip_caret() && anchor.bottom() > anchor.top()) {
      logical = {anchor.left(), anchor.top(), anchor.right(), anchor.bottom()};
    } else if (point.has_x() && point.has_y() && composition.line_height() > 0) {
      const LONG height = static_cast<LONG>(composition.line_height());
      const LONG left = composition.vertical_writing() ? point.x() - height
                                                       : point.x();
      logical = {left, point.y(), point.x(), point.y() + height};
    } else {
      input_strip_.Hide();
      return;
    }
    const HWND target =
        ::mozc::WinUtil::DecodeWindowHandle(app_info.target_window_handle());
    RECT physical{};
    layout_manager_->GetRectInPhysicalCoords(target, logical, &physical);
    CRect work_area;
    if (GetWorkingAreaFromPoint(CPoint(physical.left, physical.top), &work_area)) {
      const int dpi = GetDpiForPoint(physical.left, physical.top);
      input_strip_.Update(preedit.input_strip(), physical, work_area, dpi, candidate);
    } else {
      input_strip_.Hide();
    }
  };

"""

SHOW_STRIP_WITH_CANDIDATES = r"""
  const RECT candidate_rect{main_window_rect.Left(), main_window_rect.Top(),
                            main_window_rect.Right(), main_window_rect.Bottom()};
  update_strip(&candidate_rect);
"""

SESSION_TESTS = r"""
TEST_F(FumioriInputFeatureTest, InputStripReflectsCompositionAndBackspace) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("nihonnnosak", &session, &command);
  ASSERT_TRUE(command.output().preedit().has_input_strip());
  const auto& pending = command.output().preedit().input_strip();
  EXPECT_EQ(pending.reading(), "にほんのさ");
  EXPECT_EQ(pending.pending_romaji(), "k");
  EXPECT_EQ(pending.backspace_target(), "k");
  EXPECT_TRUE(pending.has_last_input_index());
  EXPECT_EQ(pending.recent_keys(), "osak");
  InsertCharacterChars("u", &session, &command);
  const auto& complete = command.output().preedit().input_strip();
  EXPECT_EQ(complete.reading(), "にほんのさく");
  EXPECT_TRUE(complete.pending_romaji().empty());
  EXPECT_EQ(complete.recent_keys(), "saku");
  EXPECT_EQ(complete.backspace_target(), "く");
  ASSERT_TRUE(SendKey("Backspace", &session, &command));
  ASSERT_TRUE(command.output().preedit().has_input_strip());
  EXPECT_EQ(command.output().preedit().input_strip().backspace_target(), "さ");
  EXPECT_FALSE(command.output().preedit().input_strip().has_last_input_index());
  ASSERT_TRUE(SendKey("Space", &session, &command));
  EXPECT_FALSE(command.output().preedit().has_input_strip());
  ASSERT_TRUE(SendKey("Enter", &session, &command));
  EXPECT_FALSE(command.output().preedit().has_input_strip());
}

TEST_F(FumioriInputFeatureTest, InputStripUsesActualLiveConversionAndSetting) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("github", &session, &command);
  ASSERT_TRUE(command.output().preedit().has_input_strip());
  EXPECT_GT(command.output().preedit().input_strip().converted_length(), 0);
  _putenv_s("YAMATANA_LIVE_CONVERSION", "0");
  InsertCharacterChars("s", &session, &command);
  EXPECT_FALSE(command.output().preedit().has_input_strip());
}

TEST_F(FumioriInputFeatureTest, InputStripKeepsUnfinishedNAndTracksTheCursor) {
  Session session(*mock_data_engine_);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("kan", &session, &command);
  ASSERT_TRUE(command.output().preedit().has_input_strip());
  EXPECT_EQ(command.output().preedit().input_strip().reading(), "か");
  EXPECT_EQ(command.output().preedit().input_strip().pending_romaji(), "n");
  EXPECT_EQ(command.output().preedit().input_strip().backspace_target(), "n");
  ASSERT_TRUE(SendKey("Left", &session, &command));
  ASSERT_TRUE(command.output().preedit().has_input_strip());
  EXPECT_EQ(command.output().preedit().input_strip().backspace_target(), "か");
}

"""


def patch_checkout(checkout):
    edit(checkout, "protocol/commands.proto", [
        ("  optional bool is_toggleable = 4 [default = false];\n",
         "  optional bool is_toggleable = 4 [default = false];\n" + STRIP_PROTOCOL),
    ])
    edit(checkout, "protocol/renderer_command.proto", [
        ("    optional IndicatorInfo indicator_info = 14;",
         "    optional IndicatorInfo indicator_info = 14;\n"
         "    optional Rectangle input_strip_caret = 15;"),
    ])
    edit(checkout, "composer/composer.h", [
        ("  void MoveCursorToEnd();",
         "  void MoveCursorToEnd();\n  std::string GetPendingRomaji() const;"),
    ])
    edit(checkout, "composer/composer.cc", [
        ("void Composer::MoveCursorLeft() {", COMPOSER_PENDING + "void Composer::MoveCursorLeft() {"),
    ])
    edit(checkout, "engine/engine_converter.cc", [
        ("bool HasLiveConversionCandidateForSegments(\n"
         "    const Segments& segments, const composer::Composer& composer) {\n"
         "  return FindLiveConversionCandidateIndex(segments, composer) >= 0;\n}\n",
         FILL_STRIP),
        ("void FillLiveConversionPreeditFromSegments(\n"
         "    const Segments& segments, const composer::Composer& composer,\n"
         "    commands::Preedit* preedit) {\n"
         "  if (preedit == nullptr) return;\n"
         "  const int idx = FindLiveConversionCandidateIndex(segments, composer);\n"
         "  if (idx < 0) return;\n"
         "  preedit->Clear();\n"
         "  const converter::Candidate& cand =\n"
         "      segments.conversion_segment(0).candidate(static_cast<size_t>(idx));",
         "void FillLiveConversionPreedit(const converter::Candidate& cand,\n"
         "                               const composer::Composer& composer,\n"
         "                               commands::Preedit* preedit) {\n"
         "  preedit->Clear();"),
        ("  output::FillPreedit(composer, preedit);\n}\n\nvoid EngineConverter::FillOutput",
         "  output::FillPreedit(composer, preedit);\n"
         "  if (!config_->incognito_mode()) FillInputStrip(composer, nullptr, preedit);\n"
         "}\n\nvoid EngineConverter::FillOutput"),
        ("      output::FillPreedit(composer, output->mutable_preedit());\n"
         "    }\n  }\n\n  MaybeFillConfig",
         "      FillPreedit(composer, output->mutable_preedit());\n"
         "    }\n  }\n\n  MaybeFillConfig"),
        ("      if (HasLiveConversionCandidateForSegments(segments_, composer)) {\n"
         "        FillLiveConversionPreeditFromSegments(segments_, composer,\n"
         "                                              output->mutable_preedit());\n"
         "      } else {\n"
         "        output::FillPreedit(composer, output->mutable_preedit());\n"
         "      }",
         "      const int live_index = FindLiveConversionCandidateIndex(segments_, composer);\n"
         "      if (live_index >= 0) {\n"
         "        const auto& candidate = segments_.conversion_segment(0).candidate(live_index);\n"
         "        auto* preedit = output->mutable_preedit();\n"
         "        FillLiveConversionPreedit(candidate, composer, preedit);\n"
         "        if (!config_->incognito_mode()) FillInputStrip(composer, &candidate, preedit);\n"
         "      } else {\n"
         "        FillPreedit(composer, output->mutable_preedit());\n"
         "      }"),
    ])
    edit(checkout, "session/session.cc", [
        ("  context_->mutable_composer()->InsertCharacterKeyEvent(key);\n  ClearUndoContext();\n"
         "  if (context_->mutable_composer()->ShouldCommit())",
         "  const bool inserted = context_->mutable_composer()->InsertCharacterKeyEvent(key);\n"
         "  ClearUndoContext();\n"
         "  if (context_->mutable_composer()->ShouldCommit())"),
        ("  if (Suggest(command->input())) {\n    Output(command);\n    return true;\n  }\n\n"
         "  OutputComposition(command);\n  return true;\n}\n\nbool Session::IsFullWidthInsertSpace",
         "  if (Suggest(command->input())) {\n    Output(command);\n  } else {\n"
         "    OutputComposition(command);\n  }\n"
         "  auto* output = command->mutable_output();\n"
         "  if (inserted && output->preedit().has_input_strip()) {\n"
         "    auto* strip = output->mutable_preedit()->mutable_input_strip();\n"
         "    if (strip->cursor() > 0) strip->set_last_input_index(strip->cursor() - 1);\n"
         "  }\n  return true;\n}\n\nbool Session::IsFullWidthInsertSpace"),
    ])
    edit(checkout, "session/session_test.cc", [
        ("#endif\n\nTEST_F(SessionTest, TestSendKey)", SESSION_TESTS +
         "#endif\n\nTEST_F(SessionTest, TestSendKey)"),
    ])
    edit(checkout, "win32/tip/tip_ui_handler_conventional.cc", [
        ("void UpdateCommand(TipTextService* text_service",
         CARET + "void UpdateCommand(TipTextService* text_service"),
        ("                   command->output().has_preedit(), app_info, no_layout);",
         "                   command->output().has_preedit(), app_info, no_layout);\n"
         "  if (command->output().preedit().has_input_strip()) {\n"
         "    const auto& composition = app_info->composition_target();\n"
         "    if (FillInputStripCaret(context, read_cookie, app_info) ||\n"
         "        (composition.top_left().has_x() && composition.top_left().has_y() &&\n"
         "         composition.line_height() > 0)) {\n"
         "      command->set_visible(true);\n"
         "      if (no_layout) *no_layout = false;\n"
         "    } else {\n"
         "      command->mutable_output()->mutable_preedit()->clear_input_strip();\n"
         "    }\n"
         "  }"),
    ])
    edit(checkout, "renderer/win32/window_manager.h", [
        ('#include "renderer/win32/infolist_window.h"',
         '#include "renderer/win32/infolist_window.h"\n#include "renderer/win32/input_strip_window.h"'),
        ("  std::unique_ptr<InfolistWindow> infolist_window_;",
         "  std::unique_ptr<InfolistWindow> infolist_window_;\n  InputStripWindow input_strip_;"),
    ])
    edit(checkout, "renderer/win32/window_manager.cc", [
        ('#include "base/coordinates.h"',
         '#include "base/coordinates.h"\n#include "base/win32/win_util.h"'),
        ("void WindowManager::AsyncHideAllWindows() {\n",
         "void WindowManager::AsyncHideAllWindows() {\n  input_strip_.AsyncHide();\n"),
        ("void WindowManager::AsyncQuitAllWindows() {\n",
         "void WindowManager::AsyncQuitAllWindows() {\n  input_strip_.AsyncClose();\n"),
        ("void WindowManager::DestroyAllWindows() {\n",
         "void WindowManager::DestroyAllWindows() {\n  input_strip_.Destroy();\n"),
        ("void WindowManager::HideAllWindows() {\n",
         "void WindowManager::HideAllWindows() {\n  input_strip_.Hide();\n"),
        ("  if (!command.visible()) {\n",
         "  if (!command.visible()) {\n    input_strip_.Hide();\n"),
        ("  if (!output.has_candidate_window()) {\n", RENDER_STRIP +
         "  if (!output.has_candidate_window()) {\n    update_strip();\n"),
        *[(branch, branch + "    update_strip();\n") for branch in (
            "  if (is_suggest && !show_suggest) {\n",
            "  if (is_convert_or_predict && !show_candidate) {\n",
            "  if (candidate_window.candidate_size() == 0) {\n",
            "  if (!candidate_layout.initialized()) {\n    cascading_window_->ShowWindow(SW_HIDE);\n",
        )],
        ("    cascading_window_->ShowWindow(SW_HIDE);\n  }\n}\n\n"
         "bool WindowManager::IsAvailable() const {",
         "    cascading_window_->ShowWindow(SW_HIDE);\n  }\n" +
         SHOW_STRIP_WITH_CANDIDATES + "}\n\nbool WindowManager::IsAvailable() const {"),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    patch_checkout(parser.parse_args().checkout)
