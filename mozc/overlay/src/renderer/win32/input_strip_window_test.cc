#include "renderer/win32/input_strip_window.h"

#include <windows.h>

#include <fstream>
#include <vector>

#include <wil/resource.h>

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

  const RECT work{0, 0, 1000, 600};
  const RECT caret{120, 100, 120, 123};
  const RECT initial = window.Update(reading, caret, work, 96);
  EXPECT_EQ(initial.left, caret.left);
  EXPECT_GT(initial.top, caret.bottom);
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

}  // namespace
}  // namespace mozc::renderer::win32
