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
    // Display only: never part of the host application's preedit.
    optional string prediction_suffix = 8;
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

bool IsFumioriExtension(const converter::Candidate& candidate,
                        absl::string_view key, absl::string_view value) {
  constexpr uint32_t kExcluded = converter::Attribute::COMMAND_CANDIDATE |
      converter::Attribute::PARTIALLY_KEY_CONSUMED |
      converter::Attribute::TYPING_CORRECTION |
      converter::Attribute::SPELLING_CORRECTION |
      converter::Attribute::ENGLISH |
      converter::Attribute::NUMBER;
  return !(candidate.attributes & kExcluded) &&
         candidate.key.size() > key.size() &&
         candidate.value.size() > value.size() &&
         absl::string_view(candidate.key).starts_with(key) &&
         absl::string_view(candidate.value).starts_with(value);
}

// Probe at most two short suffixes using Mozc's own dictionary/history
// predictor. Never commit the probe or replace the existing live candidate.
int FindFumioriCompletion(const composer::Composer& composer,
                          const ConversionRequest& request,
                          const ConverterInterface& converter,
                          Segments* segments) {
  if (!IsLiveConversionSettingEnabled() || !request.config().use_dictionary_suggest() ||
      request.request().mixed_conversion() ||
      composer.GetInputMode() != transliteration::HIRAGANA ||
      composer.GetInputFieldType() != commands::Context::NORMAL ||
      composer.GetCursor() != composer.GetLength() ||
      !composer.GetPendingRomaji().empty() ||
      !request.context().following_text().empty() ||
      segments->conversion_segments_size() != 1) return -1;
  const int live_index = FindLiveConversionCandidateIndex(*segments, composer);
  if (live_index < 0) return -1;
  auto* segment = segments->mutable_conversion_segment(0);
  const converter::Candidate live = segment->candidate(live_index);
  if (live.key != composer.GetQueryForConversion() ||
      live.key != composer.GetQueryForPrediction() ||
      (live.attributes & (converter::Attribute::ENGLISH |
                          converter::Attribute::TYPING_CORRECTION))) return -1;
  // Prefer a native whole-composition prediction whenever it extends the
  // visible surface, not simply a different conversion of the typed reading.
  for (int i = 0; i < segment->candidates_size(); ++i) {
    if (IsFumioriExtension(segment->candidate(i), live.key, live.value)) return i;
  }
  if (Util::CharsLen(live.key) < 5) return -1;

  std::vector<std::pair<std::string, std::string>> tails;
  auto add_tail = [&](absl::string_view key, absl::string_view value) {
    const size_t length = Util::CharsLen(key);
    if (length < 3 || length > 14 || key.size() >= live.key.size() ||
        value.empty() || value.size() >= live.value.size() ||
        !absl::string_view(live.key).ends_with(key) ||
        !absl::string_view(live.value).ends_with(value) ||
        Util::GetScriptType(key) != Util::HIRAGANA) return;
    for (const auto& item : tails) if (item.first == key) return;
    tails.emplace_back(std::string(key), std::string(value));
  };
  const auto inner = live.inner_segments();
  for (int count : {1, 2}) {
    if (inner.size() > static_cast<size_t>(count)) {
      const auto [key, value] = inner.GetSuffixKeyAndValue(count);
      add_tail(key, value);
    }
  }
  // Some candidates do not carry inner-segment boundaries. A literal
  // kana tail still gives us a safe surface-aligned boundary.
  const size_t key_length = Util::CharsLen(live.key);
  const size_t value_length = Util::CharsLen(live.value);
  for (size_t n = std::min<size_t>(14, std::min(key_length, value_length)); n >= 3; --n) {
    const auto key = Util::Utf8SubString(live.key, key_length - n, n);
    const auto value = Util::Utf8SubString(live.value, value_length - n, n);
    if (key == value) {
      if (n > 4) {
        add_tail(Util::Utf8SubString(key, n - 4, 4),
                 Util::Utf8SubString(value, n - 4, 4));
      }
      add_tail(key, value);
      break;
    }
  }

  int probes = 0;
  for (const auto& [tail_key, tail_value] : tails) {
    const std::string prefix_key = live.key.substr(0, live.key.size() - tail_key.size());
    const std::string prefix_value = live.value.substr(0, live.value.size() - tail_value.size());
    composer::Composer tail = composer;
    tail.DeleteRange(0, Util::CharsLen(prefix_key));
    tail.MoveCursorToEnd();
    if (tail.GetQueryForPrediction() != tail_key) continue;
    if (++probes > 2) break;

    auto options = request.options();
    options.use_actual_converter_for_realtime_conversion = false;
    options.skip_slow_rewriters = true;
    options.fumiori_live_rank = nullptr;
    options.max_dictionary_prediction_candidates_size = 12;
    commands::Context context = request.context();
    context.set_preceding_text(context.preceding_text() + prefix_value);
    const auto probe_request = ConversionRequestBuilder()
        .SetConversionRequestView(request)
        .SetComposer(tail)
        .SetContext(context)
        .SetOptions(options)
        .SetRequestType(ConversionRequest::SUGGESTION)
        .SetKey(tail_key)
        .Build();
    Segments probe = *segments;
    probe.clear_conversion_segments();
    if (!converter.StartPrediction(probe_request, &probe) ||
        probe.conversion_segments_size() != 1) continue;
    const auto& predicted = probe.conversion_segment(0);
    for (int i = 0; i < predicted.candidates_size(); ++i) {
      const auto& completion = predicted.candidate(i);
      if (!IsFumioriExtension(completion, tail_key, tail_value)) continue;
      // A synthetic whole-sentence candidate must not train the history
      // model as if the user had entered that entire dictionary reading.
      converter::Candidate combined;
      combined.key = prefix_key + completion.key;
      combined.value = prefix_value + completion.value;
      combined.content_key = combined.key;
      combined.content_value = combined.value;
      combined.lid = live.lid;
      combined.rid = completion.rid;
      combined.cost = completion.cost;
      combined.attributes = converter::Attribute::NO_LEARNING;
      const int index = segment->candidates_size();
      *segment->add_candidate() = std::move(combined);
      return index;
    }
  }
  return -1;
}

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
bool ReadInputStripCaret(ITfContext* context, TfEditCookie cookie,
                         ITfContextView* view, RECT* result) {
  auto caret = GetSelectionRange(context, cookie);
  if (!caret || FAILED(caret->Collapse(cookie, TF_ANCHOR_END))) {
    InputStripDebug(L"TSF selection unavailable");
    return false;
  }
  RECT rect = {};
  const auto read_extent = [&] {
    bool clipped = false;
    rect = {};
    const HRESULT hr = TipRangeUtil::GetTextExt(view, cookie, caret.get(),
                                               &rect, &clipped);
    if (FAILED(hr)) {
      InputStripDebug(L"TSF caret GetTextExt failed", hr);
    } else if (clipped || rect.bottom <= rect.top) {
      InputStripDebug(L"TSF caret extent clipped or empty");
    }
    return SUCCEEDED(hr) && !clipped && rect.bottom > rect.top;
  };
  if (!read_extent()) {
    // Some text stores only return a rectangle for a nonempty range.
    LONG shifted = 0;
    if (FAILED(caret->ShiftStart(cookie, -1, &shifted, nullptr)) || shifted != -1 ||
        !read_extent()) return false;
    rect.left = rect.right;
  }
  *result = rect;
  return true;
}

void SetInputStripAnchor(const RECT& rect, ApplicationInfo* app_info) {
  auto* anchor = app_info->mutable_input_strip_caret();
  anchor->set_left(rect.left);
  anchor->set_top(rect.top);
  anchor->set_right(rect.right);
  anchor->set_bottom(rect.bottom);
}

bool ReadNativeCaret(const GUITHREADINFO& gui, RECT* rect) {
  if (!gui.hwndCaret ||
      (gui.hwndCaret != gui.hwndFocus && !::IsChild(gui.hwndFocus, gui.hwndCaret))) {
    return false;
  }
  POINT top{gui.rcCaret.left, gui.rcCaret.top};
  POINT bottom{gui.rcCaret.right, gui.rcCaret.bottom};
  if (!::ClientToScreen(gui.hwndCaret, &top) ||
      !::ClientToScreen(gui.hwndCaret, &bottom) || bottom.y <= top.y) {
    return false;
  }
  *rect = {top.x, top.y, bottom.x, bottom.y};
  return true;
}

void UpdateInputStrip(TipTextService* text_service, ITfContext* context,
                      TfEditCookie cookie, TipPrivateContext* private_context,
                      const RECT& composition_anchor, RendererCommand* command) {
  auto* app_info = command->mutable_application_info();
  app_info->set_show_input_strip(false);
  if (!private_context) return;
  auto& cached = private_context->input_strip_anchor();
  if (!command->output().preedit().has_input_strip()) {
    cached = {};
    InputStripDebug(L"TSF no input strip data");
    return;
  }

  auto* thread_manager = text_service->GetThreadManager();
  wil::com_ptr_nothrow<ITfDocumentMgr> document;
  wil::com_ptr_nothrow<ITfContext> focused_context;
  BOOL thread_focus = FALSE;
  if (FAILED(thread_manager->IsThreadFocus(&thread_focus)) || !thread_focus ||
      FAILED(thread_manager->GetFocus(&document)) || !document ||
      FAILED(document->GetTop(&focused_context)) || focused_context.get() != context) {
    cached = {};
    InputStripDebug(L"TSF input context lost focus");
    return;
  }

  GUITHREADINFO gui{};
  gui.cbSize = sizeof(gui);
  const HWND foreground = ::GetForegroundWindow();
  const HWND target = WinUtil::DecodeWindowHandle(app_info->target_window_handle());
  if (!foreground || ::IsIconic(foreground) ||
      !::GetGUIThreadInfo(::GetCurrentThreadId(), &gui) || !gui.hwndFocus ||
      ::GetAncestor(gui.hwndFocus, GA_ROOT) != foreground ||
      (target && ::GetAncestor(target, GA_ROOT) != foreground)) {
    cached = {};
    InputStripDebug(L"TSF no foreground input window");
    return;
  }
  app_info->set_show_input_strip(true);
  app_info->set_input_strip_window_handle(
      WinUtil::EncodeWindowHandle(target ? target : gui.hwndFocus));

  wil::com_ptr_nothrow<ITfContextView> view;
  const HRESULT view_result = context->GetActiveView(&view);
  if (FAILED(view_result) || !view) {
    InputStripDebug(L"TSF GetActiveView failed", view_result);
  }

  RECT bounds{};
  const bool has_bounds = ::GetWindowRect(gui.hwndFocus, &bounds);
  const int revision = text_service->GetThreadContext()->GetFocusRevision();
  if (!has_bounds || cached.window != gui.hwndFocus ||
      cached.focus_revision != revision || !::EqualRect(&cached.bounds, &bounds)) {
    cached = {};
  }

  // Anchor the reading to the beginning of the live composition rather
  // than chasing the caret on each keystroke.
  // Keep the true caret separately; the reading and prediction have
  // intentionally different anchors.
  if (view && !command->output().preedit().input_strip().prediction_suffix().empty()) {
    RECT prediction{};
    if (ReadInputStripCaret(context, cookie, view.get(), &prediction)) {
      auto* anchor = app_info->mutable_input_prediction_caret();
      anchor->set_left(prediction.left);
      anchor->set_top(prediction.top);
      anchor->set_right(prediction.right);
      anchor->set_bottom(prediction.bottom);
    }
  }
  RECT rect = composition_anchor;
  const bool composition = rect.bottom > rect.top;
  if (!composition && view) ReadInputStripCaret(context, cookie, view.get(), &rect);
  if (rect.bottom > rect.top) {
    if (has_bounds) cached = {gui.hwndFocus, revision, bounds, rect};
    SetInputStripAnchor(rect, app_info);
    InputStripDebug(composition ? L"TSF composition anchor" : L"TSF caret anchor");
    return;
  }

  RECT document_bounds{};
  const HRESULT bounds_result = view ? view->GetScreenExt(&document_bounds) : E_FAIL;
  if (SUCCEEDED(bounds_result) && ::IsRectEmpty(&document_bounds)) {
    cached = {};
    InputStripDebug(L"TSF document is off screen");
  } else if (cached.window) {
    SetInputStripAnchor(cached.rect, app_info);
    InputStripDebug(L"TSF reusing caret from the focused context");
  } else if (ReadNativeCaret(gui, &rect)) {
    SetInputStripAnchor(rect, app_info);
    InputStripDebug(L"Win32 caret anchor");
  } else {
    // A document edge is not a text position. Wait for a valid layout
    // rather than displaying the reading somewhere unrelated to the input.
    app_info->set_show_input_strip(false);
    InputStripDebug(L"TSF no text anchor; waiting for layout", bounds_result);
  }
}

"""

RENDER_STRIP = r"""
void WindowManager::UpdateInputStrip(const commands::RendererCommand& command) {
  const auto& output = command.output();
  const auto& app_info = command.application_info();
  const auto& preedit = output.preedit();
  const auto& candidate_window = output.candidate_window();
  const bool converting = candidate_window.has_category() &&
      (candidate_window.category() == commands::CONVERSION ||
       candidate_window.category() == commands::PREDICTION);
  if (!preedit.has_input_strip() || converting ||
      (app_info.has_show_input_strip() && !app_info.show_input_strip())) {
    InputStripDebug(L"Renderer strip disabled or no live preedit");
    input_strip_.Hide();
    inline_prediction_.Hide();
    return;
  }
  const auto& anchor = app_info.input_strip_caret();
  const auto& composition = app_info.composition_target();
  const auto& point = composition.top_left();
  RECT logical{};
  if (app_info.has_input_strip_caret() && anchor.bottom() > anchor.top()) {
    logical = {anchor.left(), anchor.top(), anchor.right(), anchor.bottom()};
  } else if (!app_info.has_show_input_strip() && point.has_x() &&
             point.has_y() && composition.line_height() > 0) {
    // Compatibility with a TIP from before strip visibility was signaled.
    const LONG height = static_cast<LONG>(composition.line_height());
    const LONG left = composition.vertical_writing() ? point.x() - height
                                                     : point.x();
    logical = {left, point.y(), point.x(), point.y() + height};
  } else {
    InputStripDebug(L"Renderer waiting for an anchor");
    input_strip_.Hide();
    inline_prediction_.Hide();
    return;
  }

  const HWND target = WinUtil::DecodeWindowHandle(
      app_info.has_input_strip_window_handle() ? app_info.input_strip_window_handle()
                                               : app_info.target_window_handle());
  if (app_info.has_input_strip_window_handle() &&
      (!::IsWindow(target) || ::GetAncestor(target, GA_ROOT) != ::GetForegroundWindow())) {
    InputStripDebug(L"Renderer input window is no longer in the foreground");
    input_strip_.Hide();
    inline_prediction_.Hide();
    return;
  }
  RECT physical{};
  layout_manager_->GetRectInPhysicalCoords(target, logical, &physical);
  CRect work_area;
  if (!GetWorkingAreaFromPoint(CPoint(physical.left, physical.top), &work_area)) {
    InputStripDebug(L"Renderer monitor work area unavailable");
    input_strip_.Hide();
    inline_prediction_.Hide();
    return;
  }
  RECT candidate{};
  const bool avoid_candidate = ::IsWindowVisible(main_window_->m_hWnd) &&
                               ::GetWindowRect(main_window_->m_hWnd, &candidate);
  input_strip_.Update(preedit.input_strip(), physical, work_area,
                      GetDpiForPoint(physical.left, physical.top),
                      avoid_candidate ? &candidate : nullptr);

  if (preedit.input_strip().prediction_suffix().empty() ||
      !app_info.has_input_prediction_caret() || composition.vertical_writing()) {
    inline_prediction_.Hide();
    return;
  }
  const auto& prediction = app_info.input_prediction_caret();
  RECT prediction_logical{prediction.left(), prediction.top(),
                          prediction.right(), prediction.bottom()};
  RECT prediction_physical{};
  layout_manager_->GetRectInPhysicalCoords(target, prediction_logical, &prediction_physical);
  CRect prediction_work;
  if (!GetWorkingAreaFromPoint(CPoint(prediction_physical.left,
                                     prediction_physical.top), &prediction_work)) {
    inline_prediction_.Hide();
    return;
  }
  commands::Preedit::InputStrip ghost;
  ghost.set_reading(preedit.input_strip().prediction_suffix());
  inline_prediction_.Update(ghost, prediction_physical, prediction_work,
      GetDpiForPoint(prediction_physical.left, prediction_physical.top),
      avoid_candidate ? &candidate : nullptr);
}

"""


RENDER_PREVIEW = r"""
namespace {

int ShowInputStripPreview() {
  using mozc::renderer::win32::GetDpiForPoint;
  using mozc::renderer::win32::InputStripWindow;
  POINT cursor{};
  if (!::GetCursorPos(&cursor)) return 1;
  MONITORINFO monitor{};
  monitor.cbSize = sizeof(monitor);
  if (!::GetMonitorInfoW(::MonitorFromPoint(cursor, MONITOR_DEFAULTTONEAREST),
                         &monitor)) return 1;

  mozc::commands::Preedit::InputStrip sample;
  sample.set_reading("にほんごのにゅうりょ");
  sample.set_pending_romaji("k");
  sample.set_converted_length(4);
  sample.set_cursor(10);
  sample.set_last_input_index(9);
  sample.set_recent_keys("ryok");
  sample.set_backspace_target("k");

  InputStripWindow strip;
  const RECT anchor{cursor.x, cursor.y, cursor.x, cursor.y + 18};
  const RECT displayed = strip.Update(sample, anchor, monitor.rcWork,
                                     GetDpiForPoint(cursor.x, cursor.y));
  if (::IsRectEmpty(&displayed)) return 1;
  const UINT_PTR timer = ::SetTimer(nullptr, 0, 5000, nullptr);
  if (timer == 0) return 1;
  MSG message{};
  while (::GetMessageW(&message, nullptr, 0, 0) > 0) {
    if (message.message == WM_TIMER && message.wParam == timer) break;
    ::DispatchMessageW(&message);
  }
  ::KillTimer(nullptr, timer);
  return 0;
}

}  // namespace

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

TEST_F(FumioriInputFeatureTest, IncognitoStillShowsTheCurrentCompositionStrip) {
  Session session(*mock_data_engine_);
  auto config = std::make_shared<mozc::config::Config>();
  config->set_incognito_mode(true);
  config->set_use_realtime_conversion(true);
  config->set_use_dictionary_suggest(true);
  session.SetConfig(config);
  InitSessionToPrecomposition(&session);
  commands::Command command;
  InsertCharacterChars("kan", &session, &command);
  ASSERT_TRUE(command.output().preedit().has_input_strip());
  const auto& strip = command.output().preedit().input_strip();
  EXPECT_EQ(strip.reading(), "か");
  EXPECT_EQ(strip.pending_romaji(), "n");
  ASSERT_TRUE(SendKey("Enter", &session, &command));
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
         "    optional Rectangle input_strip_caret = 15;\n"
         "    optional bool show_input_strip = 16;\n"
         "    optional uint32 input_strip_window_handle = 17;\n"
         "    optional bool keep_candidate_layout = 18;\n"
         "    optional Rectangle input_prediction_caret = 19;"),
    ])
    edit(checkout, "composer/composer.h", [
        ("  void MoveCursorToEnd();",
         "  void MoveCursorToEnd();\n  std::string GetPendingRomaji() const;"),
    ])
    edit(checkout, "composer/composer.cc", [
        ("void Composer::MoveCursorLeft() {", COMPOSER_PENDING + "void Composer::MoveCursorLeft() {"),
    ])
    edit(checkout, "engine/engine_converter.h", [
        ("  size_t segment_index_;", "  int fumiori_completion_id_ = -1;\n  size_t segment_index_;"),
    ])
    edit(checkout, "engine/engine_converter.cc", [
        ("using ::mozc::commands::Request;",
         "bool IsLiveConversionSettingEnabled();\n"
         "int FindFumioriCompletion(const composer::Composer&, const ConversionRequest&,\n"
         "                          const ConverterInterface&, Segments*);\n\n"
         "using ::mozc::commands::Request;"),
        ("  // Copy current suggestions so that we can merge\n",
         "  fumiori_completion_id_ = FindFumioriCompletion(composer, conversion_request,\n"
         "                                                *converter_, &segments_);\n"
         "  // Copy current suggestions so that we can merge\n"),
        ("  state_ = SUGGESTION;\n  UpdateCandidateList();\n  candidate_list_visible_ = true;",
         "  state_ = SUGGESTION;\n  UpdateCandidateList();\n"
         "  candidate_list_visible_ = fumiori_completion_id_ < 0;"),
        ("bool EngineConverter::PredictWithPreferences(\n    const composer::Composer& composer,\n    const ConversionPreferences& preferences) {",
         "bool EngineConverter::PredictWithPreferences(\n    const composer::Composer& composer,\n    const ConversionPreferences& preferences) {\n"
         "  if (IsLiveConversionSettingEnabled() && CheckState(SUGGESTION) && fumiori_completion_id_ >= 0 &&\n"
         "      composer.GetCursor() == composer.GetLength() &&\n"
         "      composer.GetPendingRomaji().empty() &&\n"
         "      candidate_list_.MoveToId(fumiori_completion_id_)) {\n"
         "    ResetResult();\n"
         "    fumiori_completion_id_ = -1;\n"
         "    state_ = PREDICTION;\n"
         "    request_type_ = ConversionRequest::PREDICTION;\n"
         "    UpdateSelectedCandidateIndex();\n"
         "    candidate_list_visible_ = false;\n"
         "    return true;\n"
         "  }"),
        ("void EngineConverter::ResetState() {\n",
         "void EngineConverter::ResetState() {\n  fumiori_completion_id_ = -1;\n"),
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
         "  FillInputStrip(composer, nullptr, preedit);\n"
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
         "        FillInputStrip(composer, &candidate, preedit);\n"
         "        if (preedit->has_input_strip() && fumiori_completion_id_ >= 0 &&\n"
         "            fumiori_completion_id_ < segments_.conversion_segment(0).candidates_size()) {\n"
         "          const auto& predicted = segments_.conversion_segment(0).candidate(fumiori_completion_id_);\n"
         "          if (IsFumioriExtension(predicted, candidate.key, candidate.value)) {\n"
         "            preedit->mutable_input_strip()->set_prediction_suffix(\n"
         "                predicted.value.substr(candidate.value.size()));\n"
         "          }\n"
         "        }\n"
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
    edit(checkout, "base/win32/BUILD.bazel", [
        ('mozc_cc_library(\n    name = "scoped_com",',
         'mozc_cc_library(\n'
         '    name = "input_strip_diagnostics",\n'
         '    hdrs = ["input_strip_diagnostics.h"],\n'
         '    target_compatible_with = ["@platforms//os:windows"],\n'
         ')\n\nmozc_cc_library(\n    name = "scoped_com",'),
    ])
    edit(checkout, "win32/tip/BUILD.bazel", [
        ('        "//renderer/win32:win32_renderer_client",',
         '        "//renderer/win32:win32_renderer_client",\n'
         '        "//base/win32:input_strip_diagnostics",\n'
         '        "//bazel/win32:user32",'),
    ])
    edit(checkout, "win32/tip/tip_private_context.h", [
        ("  void EnsureInitialized();",
         "  struct InputStripAnchor {\n"
         "    HWND window = nullptr;\n"
         "    int focus_revision = 0;\n"
         "    RECT bounds{};\n"
         "    RECT rect{};\n"
         "  };\n"
         "  InputStripAnchor& input_strip_anchor() { return input_strip_anchor_; }\n\n"
         "  void EnsureInitialized();"),
        ("  std::unique_ptr<InternalState> state_;",
         "  std::unique_ptr<InternalState> state_;\n"
         "  InputStripAnchor input_strip_anchor_;"),
    ])
    edit(checkout, "win32/tip/tip_text_service.cc", [
        ("  STDMETHODIMP OnKillThreadFocus() override {",
         "  STDMETHODIMP OnKillThreadFocus() override {\n"
         "    GetThreadContext()->IncrementFocusRevision();"),
    ])
    edit(checkout, "win32/tip/tip_ui_handler_conventional.cc", [
        ('#include "base/win32/com.h"',
         '#include "base/win32/com.h"\n#include "base/win32/input_strip_diagnostics.h"'),
        ("ApplicationInfo* app_info, bool* no_layout) {",
         "ApplicationInfo* app_info, bool* no_layout, RECT* strip_anchor) {"),
        ("  if (hr == TF_E_NOLAYOUT) {",
         "  if (strip_anchor && FAILED(hr)) {\n"
         "    InputStripDebug(L\"TSF composition GetTextExt failed\", hr);\n"
         "  }\n"
         "  if (hr == TF_E_NOLAYOUT) {"),
        ("  RendererCommand::Rectangle* area =",
         "  if (strip_anchor && !clipped && !::IsRectEmpty(&text_rect)) {\n"
         "    *strip_anchor = text_rect;\n"
         "  }\n\n"
         "  RendererCommand::Rectangle* area ="),
        ("void UpdateCommand(TipTextService* text_service",
         CARET + "void UpdateCommand(TipTextService* text_service"),
        ("                   TfEditCookie read_cookie, RendererCommand* command,\n"
         "                   bool* no_layout) {",
         "                   TfEditCookie read_cookie, RendererCommand* command) {"),
        ("  FillCharPosition(private_context, context, read_cookie,\n"
         "                   command->output().has_preedit(), app_info, no_layout);",
         "  const bool has_strip = command->output().preedit().has_input_strip();\n"
         "  bool no_layout = false;\n"
         "  RECT composition_anchor{};\n"
         "  FillCharPosition(private_context, context, read_cookie,\n"
         "                   command->output().has_preedit(), app_info, &no_layout,\n"
         "                   has_strip ? &composition_anchor : nullptr);\n"
         "  app_info->set_keep_candidate_layout(no_layout && command->visible());\n"
         "  UpdateInputStrip(text_service, context, read_cookie, private_context,\n"
         "                   composition_anchor, command);\n"
         "  if (app_info->show_input_strip()) command->set_visible(true);"),
        ("    bool no_layout = false;\n"
         "    UpdateCommand(text_service_.get(), context_.get(), edit_cookie, &command,\n"
         "                  &no_layout);\n"
         "    if (!no_layout || !command.visible()) {\n"
         "      Win32RendererClient::OnUpdated(command);\n    }",
         "    UpdateCommand(text_service_.get(), context_.get(), edit_cookie, &command);\n"
         "    Win32RendererClient::OnUpdated(command);"),
        ("  bool no_layout = false;\n"
         "  UpdateCommand(text_service, context, read_cookie, &command, &no_layout);\n"
         "  if (!no_layout || !command.visible()) {\n"
         "    Win32RendererClient::OnUpdated(command);\n  }",
         "  UpdateCommand(text_service, context, read_cookie, &command);\n"
         "  Win32RendererClient::OnUpdated(command);"),
        ("focused_document_manager->GetBase(&context)",
         "focused_document_manager->GetTop(&context)"),
    ])
    edit(checkout, "renderer/win32/win32_renderer_main.cc", [
        ('#include "base/win32/scoped_com.h"',
         '#include <windows.h>\n\n#include <string_view>\n\n'
         '#include "base/win32/scoped_com.h"'),
        ('#include "renderer/win32/win32_server.h"',
         '#include "protocol/commands.pb.h"\n'
         '#include "renderer/win32/input_strip_window.h"\n'
         '#include "renderer/win32/win32_dpi_util.h"\n'
         '#include "renderer/win32/win32_server.h"'),
        ('int main(int argc, char* argv[]) {',
         RENDER_PREVIEW + 'int main(int argc, char* argv[]) {\n'
         '  if (argc == 2 && std::string_view(argv[1]) == "--fumiori-input-strip-preview") {\n'
         '    return ShowInputStripPreview();\n'
         '  }'),
    ])
    edit(checkout, "renderer/win32/window_manager.h", [
        ('#include "renderer/win32/infolist_window.h"',
         '#include "renderer/win32/infolist_window.h"\n#include "renderer/win32/input_strip_window.h"'),
        ("  std::unique_ptr<CandidateWindow> main_window_;",
         "  void UpdateCandidateLayout(const commands::RendererCommand& command);\n"
         "  void UpdateInputStrip(const commands::RendererCommand& command);\n\n"
         "  std::unique_ptr<CandidateWindow> main_window_;"),
        ("  std::unique_ptr<InfolistWindow> infolist_window_;",
         "  std::unique_ptr<InfolistWindow> infolist_window_;\n  InputStripWindow input_strip_;\n  InputStripWindow inline_prediction_{true};"),
    ])
    edit(checkout, "renderer/win32/window_manager.cc", [
        ('#include "base/coordinates.h"',
         '#include "base/coordinates.h"\n#include "base/win32/input_strip_diagnostics.h"\n'
         '#include "base/win32/win_util.h"'),
        ("void WindowManager::AsyncHideAllWindows() {\n",
         "void WindowManager::AsyncHideAllWindows() {\n  input_strip_.AsyncHide();\n  inline_prediction_.AsyncHide();\n"),
        ("void WindowManager::AsyncQuitAllWindows() {\n",
         "void WindowManager::AsyncQuitAllWindows() {\n  input_strip_.AsyncClose();\n  inline_prediction_.AsyncClose();\n"),
        ("void WindowManager::DestroyAllWindows() {\n",
         "void WindowManager::DestroyAllWindows() {\n  input_strip_.Destroy();\n  inline_prediction_.Destroy();\n"),
        ("void WindowManager::HideAllWindows() {\n",
         "void WindowManager::HideAllWindows() {\n  input_strip_.Hide();\n  inline_prediction_.Hide();\n"),
        ("// TODO(yukawa): Refactor this method by making a new method in LayoutManager",
         "void WindowManager::UpdateLayout(const commands::RendererCommand& command) {\n"
         "  if (!command.visible()) {\n"
         "    HideAllWindows();\n"
         "    return;\n"
         "  }\n"
         "  if (!command.application_info().keep_candidate_layout()) {\n"
         "    UpdateCandidateLayout(command);\n"
         "  }\n"
         "  UpdateInputStrip(command);\n"
         "}\n" + RENDER_STRIP +
         "// TODO(yukawa): Refactor this method by making a new method in LayoutManager"),
        ("void WindowManager::UpdateLayout(const commands::RendererCommand& command) {\n"
         "  typedef mozc::commands::RendererCommand::ApplicationInfo ApplicationInfo;\n\n"
         "  // Hide all UI elements if |command.visible()| is false.\n"
         "  if (!command.visible()) {\n"
         "    cascading_window_->ShowWindow(SW_HIDE);\n"
         "    main_window_->ShowWindow(SW_HIDE);\n"
         "    indicator_window_->Hide();\n"
         "    infolist_window_->DelayHide(0);\n"
         "    return;\n"
         "  }\n",
         "void WindowManager::UpdateCandidateLayout(const commands::RendererCommand& command) {\n"
         "  typedef mozc::commands::RendererCommand::ApplicationInfo ApplicationInfo;\n"),
    ])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    patch_checkout(parser.parse_args().checkout)
