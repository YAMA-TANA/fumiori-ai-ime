#include "renderer/win32/input_strip_window.h"

#include <windows.h>

#include <fstream>
#include <vector>

#include <wil/resource.h>

#include "protocol/renderer_command.pb.h"
#include "renderer/win32/window_manager.h"
#include "testing/gunit.h"

namespace mozc::renderer::win32 {
namespace {

void SavePreviewIfRequested(HWND window, const RECT& screen_rect) {
  char path[MAX_PATH]{};
  const DWORD length = GetEnvironmentVariableA("YAMATANA_INPUT_STRIP_PREVIEW", path, MAX_PATH);
  if (length == 0 || length >= MAX_PATH) return;

  const int width = screen_rect.right - screen_rect.left;
  const int height = screen_rect.bottom - screen_rect.top;
  BITMAPINFO info{};
  info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  info.bmiHeader.biWidth = width;
  info.bmiHeader.biHeight = -height;
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  void* pixels = nullptr;
  wil::unique_hdc memory(CreateCompatibleDC(nullptr));
  wil::unique_hbitmap bitmap(CreateDIBSection(memory.get(), &info, DIB_RGB_COLORS,
                                             &pixels, nullptr, 0));
  ASSERT_TRUE(memory && bitmap && pixels);
  const auto old = SelectObject(memory.get(), bitmap.get());
  SendMessageW(window, WM_PRINTCLIENT, reinterpret_cast<WPARAM>(memory.get()), PRF_CLIENT);
  GdiFlush();
  SelectObject(memory.get(), old);

  BITMAPFILEHEADER file{};
  file.bfType = 0x4d42;
  file.bfOffBits = sizeof(file) + sizeof(info.bmiHeader);
  const DWORD bytes = width * height * 4;
  file.bfSize = file.bfOffBits + bytes;
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(&file), sizeof(file));
  output.write(reinterpret_cast<const char*>(&info.bmiHeader), sizeof(info.bmiHeader));
  output.write(static_cast<const char*>(pixels), bytes);
  EXPECT_TRUE(output.good());
}

TEST(InputStripWindowTest, FollowsCaretWithoutActivatingAndHidesOnEmptyInput) {
  InputStripWindow window;
  commands::Preedit::InputStrip reading;
  reading.set_reading("にほんのけいざいせいさ");
  reading.set_pending_romaji("k");
  reading.set_converted_length(8);
  reading.set_cursor(12);
  reading.set_last_input_index(11);
  reading.set_recent_keys("isak");
  reading.set_backspace_target("k");
  auto* seg0 = reading.add_segments();
  seg0->set_reading("にほんの");
  seg0->set_surface_chars(3);
  auto* seg1 = reading.add_segments();
  seg1->set_reading("けいざい");
  seg1->set_surface_chars(2);
  auto* seg2 = reading.add_segments();
  seg2->set_reading("せいさ");
  seg2->set_surface_chars(3);

  const RECT work{0, 0, 1000, 600};
  const RECT caret{120, 100, 120, 123};
  const RECT initial = window.Update(reading, caret, work, 96);
  EXPECT_EQ(initial.left, caret.left);
  EXPECT_LT(initial.bottom, caret.top);
  EXPECT_GE(initial.bottom - initial.top, 24);
  EXPECT_LE(initial.bottom - initial.top, 36);
  const HWND handle = FindWindowW(L"FumioriInputStrip", nullptr);
  ASSERT_NE(handle, nullptr);
  EXPECT_TRUE(IsWindowVisible(handle));
  const auto style = GetWindowLongPtrW(handle, GWL_EXSTYLE);
  EXPECT_NE(style & WS_EX_NOACTIVATE, 0);
  EXPECT_NE(style & WS_EX_TRANSPARENT, 0);
  SavePreviewIfRequested(handle, initial);

  const RECT bottom_caret{995, 568, 995, 590};
  const RECT moved = window.Update(reading, bottom_caret, work, 144);
  EXPECT_LE(moved.right, work.right);
  EXPECT_LT(moved.bottom, bottom_caret.top);
  EXPECT_GT(moved.bottom - moved.top, initial.bottom - initial.top);

  const RECT empty = window.Update({}, caret, work, 96);
  EXPECT_TRUE(IsRectEmpty(&empty));
  EXPECT_FALSE(IsWindowVisible(handle));
}

TEST(InputStripWindowTest, CentersAndMatchesWidthOverCompositionAnchor) {
  InputStripWindow window;
  commands::Preedit::InputStrip reading;
  reading.set_reading("きょうは");
  const RECT work{0, 0, 1000, 600};

  // Wide composition: strip expands to match the composition span and centers cleanly.
  const RECT wide_comp{200, 120, 420, 144};
  const RECT wide_bounds = window.Update(reading, wide_comp, work, 96);
  EXPECT_EQ(wide_bounds.left, wide_comp.left);
  EXPECT_EQ(wide_bounds.right, wide_comp.right);
  EXPECT_LT(wide_bounds.bottom, wide_comp.top);

  // Narrow composition: strip centers horizontally around the composition midpoint.
  const RECT narrow_comp{300, 120, 336, 144};
  const RECT narrow_bounds = window.Update(reading, narrow_comp, work, 96);
  const int comp_mid = (narrow_comp.left + narrow_comp.right) / 2;
  const int strip_mid = (narrow_bounds.left + narrow_bounds.right) / 2;
  EXPECT_NEAR(strip_mid, comp_mid, 1);
}

TEST(InputStripWindowTest, CompactReadingHandlesLongInputAndPendingRomaji) {
  InputStripWindow window;
  commands::Preedit::InputStrip reading;
  const RECT work{0, 0, 800, 600};
  const RECT anchor{100, 200, 120, 223};
  reading.set_reading("に");
  reading.set_pending_romaji("h");
  const RECT short_bounds = window.Update(reading, anchor, work, 96);
  EXPECT_LT(short_bounds.right - short_bounds.left, 90);
  EXPECT_LT(short_bounds.bottom, anchor.top);
  std::string long_reading;
  for (int i = 0; i < 100; ++i) long_reading += "にほんご";
  reading.set_reading(long_reading);
  const RECT long_bounds = window.Update(reading, anchor, work, 144);
  EXPECT_FALSE(IsRectEmpty(&long_bounds));
  EXPECT_GE(long_bounds.left, work.left);
  EXPECT_LE(long_bounds.right, work.right);
  EXPECT_LT(long_bounds.bottom, anchor.top);
  EXPECT_GT(long_bounds.bottom - long_bounds.top, short_bounds.bottom - short_bounds.top);
}

TEST(InputStripWindowTest, PredictionIsInlineAndDoesNotMoveToAnotherLine) {
  InputStripWindow ghost(true);
  commands::Preedit::InputStrip data;
  data.set_reading("うございます");
  const RECT work{0, 0, 1000, 600};
  const RECT caret{250, 100, 251, 123};
  const RECT bounds = ghost.Update(data, caret, work, 96);
  EXPECT_EQ(bounds.left, caret.right);
  EXPECT_EQ(bounds.top, caret.top);
  EXPECT_EQ(bounds.bottom, caret.bottom);
  EXPECT_NE(FindWindowW(L"FumioriInlinePrediction", nullptr), nullptr);
  const RECT empty = ghost.Update({}, caret, work, 96);
  EXPECT_TRUE(IsRectEmpty(&empty));
}

TEST(InputStripWindowTest, FindsRoomBesideCandidateWindow) {
  InputStripWindow window;
  commands::Preedit::InputStrip reading;
  reading.set_reading("にほんのけいざいせいさく");
  const RECT work{0, 0, 1000, 600};
  const RECT caret{925, 568, 925, 590};
  const RECT candidate{650, 0, 1000, 600};
  const RECT initial = window.Update(reading, caret, work, 96);
  RECT overlap{};
  ASSERT_TRUE(IntersectRect(&overlap, &initial, &candidate));

  const RECT beside = window.Update(reading, caret, work, 96, &candidate);
  EXPECT_FALSE(IsRectEmpty(&beside));
  EXPECT_FALSE(IntersectRect(&overlap, &beside, &candidate));
  EXPECT_GE(beside.left, work.left);
  EXPECT_LE(beside.right, candidate.left);

  // Even if the candidate window fills the working area, the strip stays up.
  const RECT crowded = window.Update(reading, caret, work, 96, &work);
  EXPECT_TRUE(EqualRect(&crowded, &initial));
  const HWND handle = FindWindowW(L"FumioriInputStrip", nullptr);
  ASSERT_NE(handle, nullptr);
  EXPECT_TRUE(IsWindowVisible(handle));
}

TEST(InputStripWindowTest, UsesCompositionTargetWhenNoCaretIsAvailable) {
  WindowManager manager;
  manager.Initialize();
  ASSERT_TRUE(manager.IsAvailable());

  commands::RendererCommand command;
  command.set_type(commands::RendererCommand::UPDATE);
  command.set_visible(true);
  auto* target = command.mutable_application_info()->mutable_composition_target();
  target->mutable_top_left()->set_x(120);
  target->mutable_top_left()->set_y(100);
  target->set_line_height(23);
  command.mutable_output()->mutable_preedit()->mutable_input_strip()->set_reading(
      "わたしのいのち");

  manager.UpdateLayout(command);
  const HWND handle = FindWindowW(L"FumioriInputStrip", nullptr);
  ASSERT_NE(handle, nullptr);
  EXPECT_TRUE(IsWindowVisible(handle));

  command.mutable_output()->clear_preedit();
  manager.UpdateLayout(command);
  EXPECT_FALSE(IsWindowVisible(handle));
}

TEST(InputStripWindowTest, WaitsForAnAnchorIndependentlyOfCandidateLayout) {
  WindowManager manager;
  manager.Initialize();
  ASSERT_TRUE(manager.IsAvailable());

  commands::RendererCommand command;
  command.set_type(commands::RendererCommand::UPDATE);
  command.set_visible(true);
  auto* application = command.mutable_application_info();
  application->set_show_input_strip(true);
  application->set_keep_candidate_layout(true);
  auto* output = command.mutable_output();
  output->mutable_preedit()->mutable_input_strip()->set_reading("にほんご");
  manager.UpdateLayout(command);
  EXPECT_EQ(nullptr, FindWindowW(L"FumioriInputStrip", nullptr));
  EXPECT_TRUE(output->preedit().has_input_strip());

  auto* anchor = application->mutable_input_strip_caret();
  anchor->set_left(120);
  anchor->set_right(120);
  anchor->set_top(100);
  anchor->set_bottom(123);
  manager.UpdateLayout(command);
  const HWND handle = FindWindowW(L"FumioriInputStrip", nullptr);
  ASSERT_NE(nullptr, handle);
  EXPECT_TRUE(IsWindowVisible(handle));

  application->set_show_input_strip(false);
  manager.UpdateLayout(command);
  EXPECT_FALSE(IsWindowVisible(handle));
}

}  // namespace
}  // namespace mozc::renderer::win32
