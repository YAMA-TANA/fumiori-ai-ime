#ifndef MOZC_RENDERER_WIN32_INPUT_STRIP_WINDOW_H_
#define MOZC_RENDERER_WIN32_INPUT_STRIP_WINDOW_H_

#include <windows.h>

#include "protocol/commands.pb.h"

namespace mozc::renderer::win32 {

// A display-only window owned by the renderer thread.
class InputStripWindow {
 public:
  explicit InputStripWindow(bool prediction = false) : prediction_(prediction) {}
  ~InputStripWindow();
  InputStripWindow(const InputStripWindow&) = delete;
  InputStripWindow& operator=(const InputStripWindow&) = delete;

  RECT Update(const commands::Preedit::InputStrip& strip, const RECT& caret,
              const RECT& work_area, int dpi, const RECT* candidate = nullptr);
  void Hide();
  void AsyncHide();
  void AsyncClose();
  void Destroy();

 private:
  bool Create();
  void Paint(HDC dc, const RECT& client) const;
  static LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM wparam,
                                     LPARAM lparam);

  HWND window_ = nullptr;
  int dpi_ = 96;
  int font_size_ = 14;
  int composition_width_ = 0;
  const bool prediction_;
  commands::Preedit::InputStrip strip_;
};

}  // namespace mozc::renderer::win32

#endif  // MOZC_RENDERER_WIN32_INPUT_STRIP_WINDOW_H_
