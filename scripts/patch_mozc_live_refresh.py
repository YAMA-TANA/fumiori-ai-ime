"""Wire revision-scoped live ranking from the Mozc converter to Windows TSF."""

import argparse
from pathlib import Path

from patch_mozc_ai_prefetch import replace_once


def change(root, relative, *replacements):
    path = root / relative
    source = path.read_text(encoding="utf-8")
    for old, new in replacements:
        source = replace_once(source, old, new, relative)
    path.write_text(source, encoding="utf-8", newline="\n")


def patch_checkout(checkout):
    root = checkout / "src"
    change(root, "protocol/commands.proto",
        ("    REQUEST_NWP = 27;", "    REQUEST_NWP = 27;\n    FUMIORI_REFRESH_LIVE = 28;"),
        ("  repeated CompositionEvent composition_events = 11;",
         "  repeated CompositionEvent composition_events = 11;\n  optional uint64 fumiori_live_revision = 12;"),
        ("  optional int32 revision = 5 [default = 0];",
         "  optional int32 revision = 5 [default = 0];\n  optional bool fumiori_async_live = 6;"),
        ("  optional VersionInfo server_version = 26;",
         "  optional VersionInfo server_version = 26;\n"
         "  optional uint64 fumiori_live_revision = 27;\n"
         "  optional bool fumiori_live_pending = 28;\n"
         "  optional bool fumiori_live_adopted = 29;"),
    )
    change(root, "request/options.h",
        ("#include <cstddef>", "#include <atomic>\n#include <cstddef>\n#include <memory>"),
        ("namespace mozc {\n", """namespace mozc {

namespace ai_ranker {
struct LiveRankJob;
}  // namespace ai_ranker

// Owned by EngineConverter for a single composition revision. The request
// borrows this state only during synchronous candidate generation.
struct FumioriLiveRankState {
  std::shared_ptr<ai_ranker::LiveRankJob> job;
  std::shared_ptr<std::atomic<bool>> ready;
  bool adopted = false;
};
"""),
        ("  bool used_in_predictor_realtime_conversion = false;",
         "  bool used_in_predictor_realtime_conversion = false;\n"
         "  FumioriLiveRankState* fumiori_live_rank = nullptr;"),
    )
    change(root, "prediction/realtime_decoder.cc",
        ("  options.skip_slow_rewriters = true;",
         "  options.skip_slow_rewriters = true;\n"
         "  options.fumiori_live_rank = request.options().fumiori_live_rank;"),
    )
    change(root, "engine/engine_converter_interface.h",
        ("  virtual bool SuggestWithPreferences(",
         "  virtual bool RefreshFumioriLive(const composer::Composer&,\n"
         "                                  const commands::Context&, bool* pending) {\n"
         "    *pending = false;\n"
         "    return false;\n"
         "  }\n\n"
         "  virtual bool SuggestWithPreferences("),
    )
    change(root, "engine/engine_converter.h",
        ("  void ResetState();", """  bool RefreshFumioriLive(const composer::Composer& composer,
                          const commands::Context& current, bool* pending) override;
  bool SuggestInternal(const composer::Composer& composer,
                       const commands::Context& context,
                       const ConversionPreferences& preferences, bool refresh);
  FumioriLiveRankState fumiori_live_;
  commands::Context fumiori_live_context_;
  ConversionPreferences fumiori_live_preferences_;

  void ResetState();"""),
    )
    change(root, "engine/engine_converter.cc",
        ("""    const ConversionPreferences& preferences) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION));""", """    const ConversionPreferences& preferences) {
  return SuggestInternal(composer, context, preferences, false);
}

bool EngineConverter::RefreshFumioriLive(const composer::Composer& composer,
                                         const commands::Context& current,
                                         bool* pending) {
  *pending = false;
  if (!CheckState(SUGGESTION) || composer.Empty() || !fumiori_live_.ready) {
    return false;
  }
  if ((current.has_preceding_text() && fumiori_live_context_.has_preceding_text() &&
       current.preceding_text() != fumiori_live_context_.preceding_text()) ||
      (current.has_following_text() && fumiori_live_context_.has_following_text() &&
       current.following_text() != fumiori_live_context_.following_text())) {
    fumiori_live_ = {};
    return false;
  }
  if (!fumiori_live_.ready->load()) {
    *pending = true;
    return false;
  }
  const bool updated = SuggestInternal(composer, fumiori_live_context_,
                                       fumiori_live_preferences_, true);
  fumiori_live_.job.reset();
  fumiori_live_.ready.reset();
  return updated;
}

bool EngineConverter::SuggestInternal(
    const composer::Composer& composer, const commands::Context& context,
    const ConversionPreferences& preferences, bool refresh) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION));"""),
        ("""  // Normalize the current state by resetting the previous state.
  ResetState();

  // If we are on a password field, suppress suggestion.""", """  // Preserve the submitted job only while refreshing its own revision.
  auto live = refresh ? std::move(fumiori_live_) : FumioriLiveRankState{};
  ResetState();
  if (refresh) fumiori_live_ = std::move(live);

  // If we are on a password field, suppress suggestion."""),
        ("""  // Initialize the conversion request and segments for suggestion.
  ConversionRequest::Options options;""", """  // Initialize the conversion request and segments for suggestion.
  ConversionRequest::Options options;
  if (context.fumiori_async_live() && !composer.Empty()) {
    options.fumiori_live_rank = &fumiori_live_;
    if (!refresh) {
      fumiori_live_context_ = context;
      fumiori_live_preferences_ = preferences;
    }
  }"""),
        ("    incognito_options.incognito_mode = true;",
         "    incognito_options.incognito_mode = true;\n    incognito_options.fumiori_live_rank = nullptr;"),
        ("  *engine_converter = *this;", "  *engine_converter = *this;\n  engine_converter->fumiori_live_ = {};"),
        ("void EngineConverter::ResetState() {\n", "void EngineConverter::ResetState() {\n  fumiori_live_ = {};\n"),
        ("  // Composition on Suggestion\n  if (CheckState(SUGGESTION)) {",
         "  // Composition on Suggestion\n  if (CheckState(SUGGESTION)) {\n"
         "    if (fumiori_live_.job) output->set_fumiori_live_pending(true);\n"
         "    if (fumiori_live_.adopted) output->set_fumiori_live_adopted(true);"),
    )
    change(root, "session/session.h",
        ("#include <cstddef>", "#include <cstddef>\n#include <cstdint>"),
        ("  std::unique_ptr<ImeContext> context_;",
         "  std::unique_ptr<ImeContext> context_;\n  uint64_t fumiori_live_revision_ = 0;\n"
         "  bool RefreshFumioriLive(commands::Command* command);"),
    )
    change(root, "session/session.cc",
        ("bool Session::SendCommand(commands::Command* command) {\n",
         """bool Session::SendCommand(commands::Command* command) {
  if (command->input().has_command() &&
      command->input().command().type() == commands::SessionCommand::FUMIORI_REFRESH_LIVE) {
    return RefreshFumioriLive(command);
  }
  ++fumiori_live_revision_;
"""),
        ("bool Session::SendKey(commands::Command* command) {\n",
         "bool Session::SendKey(commands::Command* command) {\n  ++fumiori_live_revision_;\n"),
        ("void Session::OutputFromState(commands::Command* command) {",
         """bool Session::RefreshFumioriLive(commands::Command* command) {
  const auto& request = command->input().command();
  if (!request.has_fumiori_live_revision() ||
      request.fumiori_live_revision() != fumiori_live_revision_ ||
      context_->state() != ImeContext::COMPOSITION) {
    return true;
  }
  bool pending = false;
  if (context_->mutable_converter()->RefreshFumioriLive(
          context_->composer(), command->input().context(), &pending)) {
    command->mutable_output()->set_consumed(true);
    Output(command);
  }
  command->mutable_output()->set_fumiori_live_revision(fumiori_live_revision_);
  command->mutable_output()->set_fumiori_live_pending(pending);
  return true;
}

void Session::OutputFromState(commands::Command* command) {"""),
        ("""  context_->mutable_converter()->PopOutput(context_->composer(),
                                           command->mutable_output());""",
         """  context_->mutable_converter()->PopOutput(context_->composer(),
                                           command->mutable_output());
  if (command->output().fumiori_live_pending()) {
    command->mutable_output()->set_fumiori_live_revision(fumiori_live_revision_);
  }"""),
    )
    change(root, "session/session_handler_tool.h",
        ("  bool Reload();", "  bool RefreshFumioriLive(uint64_t revision, commands::Output* output);\n"
         "  bool Reload();"),
    )
    change(root, "session/session_handler_tool.cc",
        ("#include <cstdint>", "#include <chrono>\n#include <cstdint>\n#include <thread>"),
        ("bool SessionHandlerTool::ClearUserHistory() {",
         """bool SessionHandlerTool::RefreshFumioriLive(uint64_t revision, commands::Output* output) {
  Input input;
  input.set_type(commands::Input::SEND_COMMAND);
  input.mutable_command()->set_type(commands::SessionCommand::FUMIORI_REFRESH_LIVE);
  input.mutable_command()->set_fumiori_live_revision(revision);
  return EvalCommand(&input, output);
}

bool SessionHandlerTool::ClearUserHistory() {"""),
        ('  } else if (command == "SEND_KEYS") {',
         '''  } else if (command == "FUMIORI_ASSERT_STALE") {
    MOZC_ASSERT_EQ(1, args.size());
    MOZC_ASSERT_TRUE(last_output_->fumiori_live_pending());
    const uint64_t revision = last_output_->fumiori_live_revision();
    commands::Output output;
    MOZC_ASSERT_TRUE(client_->RefreshFumioriLive(revision - 1, &output));
    MOZC_ASSERT_TRUE(!output.has_preedit() && !output.has_result() &&
                     !output.fumiori_live_pending());
    return absl::OkStatus();
  } else if (command == "FUMIORI_WAIT") {
    MOZC_ASSERT_EQ(1, args.size());
    if (!last_output_->fumiori_live_pending()) return absl::OkStatus();
    const uint64_t revision = last_output_->fumiori_live_revision();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      commands::Output output;
      MOZC_ASSERT_TRUE(client_->RefreshFumioriLive(revision, &output));
      MOZC_ASSERT_EQ(revision, output.fumiori_live_revision());
      if (!output.fumiori_live_pending()) {
        if (output.has_preedit()) *last_output_ = std::move(output);
        return absl::OkStatus();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return absl::DeadlineExceededError("Fumiori live rank did not finish");
  } else if (command == "SEND_KEYS") {'''),
    )

    change(root, "win32/tip/tip_text_service.h",
        ("  virtual void PostUIUpdateMessage() = 0;",
         "  virtual void PostUIUpdateMessage() = 0;\n"
         "  virtual void ScheduleFumioriLive(ITfContext*, uint64_t) {}"),
    )
    change(root, "win32/tip/tip_keyevent_handler.cc",
        ("  FillMozcContextCommon(text_service, context, mozc_context);\n  TipSurroundingTextInfo info;",
         "  FillMozcContextCommon(text_service, context, mozc_context);\n"
         "  mozc_context->set_fumiori_async_live(true);\n  TipSurroundingTextInfo info;"),
    )
    # Invalidate the previous display revision before an asynchronous TSF
    # key-handling edit can apply the new response.
    keyhandler = root / "win32/tip/tip_keyevent_handler.cc"
    source = keyhandler.read_text(encoding="utf-8")
    start = source.index("HRESULT OnKey(TipTextService*")
    old = "  BYTE key_state[256] = {};"
    new = """  if (is_key_down) {
    private_context->mutable_last_output()->clear_fumiori_live_revision();
    private_context->fumiori_key_tick = ::GetTickCount64();
  }

  BYTE key_state[256] = {};"""
    keyhandler.write_text(source[:start] + replace_once(source[start:], old, new, str(keyhandler)),
                          encoding="utf-8", newline="\n")

    change(root, "win32/tip/tip_private_context.h",
        ("  commands::Output* mutable_last_output();",
         "  commands::Output* mutable_last_output();\n  uint64_t fumiori_key_tick = 0;"),
    )
    change(root, "win32/tip/tip_surrounding_text.h",
        ("  // A variant of TipSurroundingText::Get.",
         """  // Read under an edit session that already holds the context lock.
  static bool ReadWithCookie(ITfContext* context, TfEditCookie cookie,
                             TipSurroundingTextInfo* info);

  // A variant of TipSurroundingText::Get."""),
    )
    change(root, "win32/tip/tip_surrounding_text.cc",
        ("""  const TipSurroundingTextInfo& result() const { return result_; }

 private:
  STDMETHODIMP DoEditSession(TfEditCookie edit_cookie) override {
    HRESULT result = S_OK;
    {
      wil::com_ptr_nothrow<ITfCompositionView> composition_view =
          TipCompositionUtil::GetCompositionView(context_.get(), edit_cookie);
      result_.in_composition = !!composition_view;
    }""",
         """  const TipSurroundingTextInfo& result() const { return result_; }

  STDMETHODIMP DoEditSession(TfEditCookie edit_cookie) override {
    HRESULT result = S_OK;
    wil::com_ptr_nothrow<ITfRange> composition_range;
    {
      wil::com_ptr_nothrow<ITfCompositionView> composition_view =
          TipCompositionUtil::GetCompositionView(context_.get(), edit_cookie);
      result_.in_composition = !!composition_view;
      if (composition_view && !move_anchor_) {
        composition_view->GetRange(&composition_range);
      }
    }"""),
        ("    const TF_HALTCOND halt_cond = {nullptr, TF_ANCHOR_START, TF_HF_OBJECT};\n\n    {",
         """    // Document context starts outside the preedit, even with its caret inside it.
    ITfRange* context_range = composition_range ? composition_range.get() : selected_range.get();
    const TF_HALTCOND halt_cond = {nullptr, TF_ANCHOR_START, TF_HF_OBJECT};
    {"""),
        ("SUCCEEDED(selected_range->Clone(&preceding_range))",
         "SUCCEEDED(context_range->Clone(&preceding_range))"),
        ("SUCCEEDED(selected_range->Clone(&following_range))",
         "SUCCEEDED(context_range->Clone(&following_range))"),
        ("  wil::com_ptr_nothrow<ITfContext> context_;\n  TipSurroundingTextInfo result_;",
         " private:\n  wil::com_ptr_nothrow<ITfContext> context_;\n  TipSurroundingTextInfo result_;"),
        ("bool TipSurroundingText::Get(TipTextService* text_service, ITfContext* context,",
         """bool TipSurroundingText::ReadWithCookie(ITfContext* context, TfEditCookie cookie,
                                        TipSurroundingTextInfo* info) {
  auto reader = MakeComPtr<SurroudingTextUpdater>(
      wil::com_ptr_nothrow<ITfContext>(context), false);
  if (FAILED(reader->DoEditSession(cookie))) return false;
  *info = reader->result();
  return true;
}

bool TipSurroundingText::Get(TipTextService* text_service, ITfContext* context,"""),
    )
    change(root, "win32/tip/tip_edit_session_impl.h",
        ("  // A core logic of UI handler.", """  static bool PollFumioriLive(TipTextService* text_service, ITfContext* context,
                             TfEditCookie write_cookie, uint64_t revision);

  // A core logic of UI handler."""),
    )
    change(root, "win32/tip/tip_edit_session_impl.cc",
        ('#include "win32/tip/tip_status.h"',
         '#include "win32/tip/tip_status.h"\n#include "win32/tip/tip_surrounding_text.h"'),
        ("  UpdateUI(text_service, context, write_cookie);\n  return result;\n}\n\nvoid TipEditSessionImpl::UpdateUI",
         """  UpdateUI(text_service, context, write_cookie);
  if (SUCCEEDED(result) && output.fumiori_live_pending()) {
    text_service->ScheduleFumioriLive(context, output.fumiori_live_revision());
  }
  return result;
}

bool TipEditSessionImpl::PollFumioriLive(TipTextService* text_service,
                                        ITfContext* context,
                                        TfEditCookie write_cookie,
                                        uint64_t revision) {
  auto* state = text_service->GetPrivateContext(context);
  if (state == nullptr || !state->last_output().fumiori_live_pending() ||
      state->last_output().fumiori_live_revision() != revision ||
      !TipCompositionUtil::GetComposition(context, write_cookie)) {
    return false;
  }
  SessionCommand command;
  command.set_type(SessionCommand::FUMIORI_REFRESH_LIVE);
  command.set_fumiori_live_revision(revision);
  commands::Context document;
  TipSurroundingTextInfo surrounding;
  if (TipSurroundingText::ReadWithCookie(context, write_cookie, &surrounding)) {
    if (surrounding.has_preceding_text) {
      document.set_preceding_text(WideToUtf8(surrounding.preceding_text));
    }
    if (surrounding.has_following_text) {
      document.set_following_text(WideToUtf8(surrounding.following_text));
    }
  }
  Output output;
  if (!state->GetClient()->SendCommandWithContext(command, document, &output) ||
      output.fumiori_live_revision() != revision) {
    return false;
  }
  if (output.fumiori_live_pending()) return true;
  if (output.has_preedit()) {
    const auto key_tick = state->fumiori_key_tick;
    if (SUCCEEDED(UpdateContext(text_service, context, write_cookie, output))) {
      wchar_t enabled[2] = {};
      if (::GetEnvironmentVariableW(L"YAMATANA_LIVE_METRICS", enabled, 2) == 1 &&
          enabled[0] == L'1' && key_tick != 0) {
        wchar_t message[128];
        swprintf_s(message, L"[Fumiori live] revision=%llu adopted=%d key_to_display_ms=%llu\\n",
                   revision, static_cast<int>(output.fumiori_live_adopted()),
                   ::GetTickCount64() - key_tick);
        ::OutputDebugStringW(message);
      }
    }
  }
  return false;
}

void TipEditSessionImpl::UpdateUI"""),
    )
    change(root, "win32/tip/tip_text_service.cc",
        ("class UpdateUiEditSessionImpl final",
         """constexpr UINT_PTR kFumioriLiveTimer = 54;

class FumioriLiveEditSession final : public TipComImplements<ITfEditSession> {
 public:
  FumioriLiveEditSession(TipTextService* service, ITfContext* context,
                        uint64_t revision, int32_t focus_revision)
      : service_(service), context_(context), revision_(revision),
        focus_revision_(focus_revision) {}

  STDMETHODIMP DoEditSession(TfEditCookie cookie) override {
    if (service_->GetThreadContext()->GetFocusRevision() != focus_revision_) {
      return S_OK;
    }
    if (TipEditSessionImpl::PollFumioriLive(service_.get(), context_.get(), cookie,
                                          revision_)) {
      service_->ScheduleFumioriLive(context_.get(), revision_);
    }
    return S_OK;
  }

 private:
  wil::com_ptr_nothrow<TipTextService> service_;
  wil::com_ptr_nothrow<ITfContext> context_;
  uint64_t revision_;
  int32_t focus_revision_;
};

class UpdateUiEditSessionImpl final"""),
        ("  void OnUpdateUI() {", """  void ScheduleFumioriLive(ITfContext* context, uint64_t revision) override {
    if (!task_window_handle_) return;
    fumiori_live_context_ = context;
    fumiori_live_revision_ = revision;
    fumiori_live_focus_ = GetThreadContext()->GetFocusRevision();
    ::SetTimer(task_window_handle_, kFumioriLiveTimer, 15, nullptr);
  }

  void PollFumioriLive() {
    ::KillTimer(task_window_handle_, kFumioriLiveTimer);
    auto context = std::move(fumiori_live_context_);
    if (!context || GetThreadContext()->GetFocusRevision() != fumiori_live_focus_) return;
    auto edit = MakeComPtr<FumioriLiveEditSession>(this, context.get(),
        fumiori_live_revision_, fumiori_live_focus_);
    HRESULT edit_result;
    context->RequestEditSession(client_id_, edit.get(),
                                TF_ES_ASYNC | TF_ES_READWRITE, &edit_result);
  }

  void OnUpdateUI() {"""),
        ("      if (message == kUpdateUIMessage) {",
         "      if (message == WM_TIMER && wparam == kFumioriLiveTimer) {\n"
         "        self->PollFumioriLive();\n"
         "        return 0;\n"
         "      }\n"
         "      if (message == kUpdateUIMessage) {"),
        ("  HWND task_window_handle_;",
         "  wil::com_ptr_nothrow<ITfContext> fumiori_live_context_;\n"
         "  uint64_t fumiori_live_revision_ = 0;\n"
         "  int32_t fumiori_live_focus_ = 0;\n"
         "  HWND task_window_handle_;"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    patch_checkout(parser.parse_args().checkout.resolve())
