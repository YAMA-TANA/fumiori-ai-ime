#include "renderer/win32/input_strip_window.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

#include <wil/resource.h>

#include "base/util.h"
#include "base/win32/input_strip_diagnostics.h"
#include "base/win32/wide_char.h"

namespace mozc::renderer::win32 {
namespace {

constexpr wchar_t kStripClass[] = L"FumioriInputStrip";
constexpr int kLabelEnd = 43;
constexpr int kCell = 19;
constexpr int kHeight = 56;
constexpr int kMaxCells = 23;

RECT PositionStrip(const RECT& caret, const RECT& work, int width, int height,
                   int gap, const RECT* candidate) {
  const LONG x = std::clamp<LONG>(caret.left, work.left, work.right - width);
  const LONG below = caret.bottom + gap;
  const LONG above = caret.top - height - gap;
  const LONG preferred_y = std::clamp(below + height <= work.bottom ? below : above,
                                      work.top, work.bottom - height);
  const RECT preferred{x, preferred_y, x + width, preferred_y + height};
  RECT overlap{};
  if (candidate == nullptr || !IntersectRect(&overlap, candidate, &preferred)) {
    return preferred;
  }

  // Keep the candidate list in its normal position. Try keeping the strip
  // below the caret, then use the opposite side of the composition.
  const std::array<POINT, 6> positions{{
      {x, candidate->bottom + gap},
      {candidate->right + gap, preferred_y},
      {candidate->left - width - gap, preferred_y},
      {x, above},
      {x, below},
      {x, candidate->top - height - gap},
  }};
  for (const auto& p : positions) {
    const RECT place{p.x, p.y, p.x + width, p.y + height};
    if (place.left < work.left || place.right > work.right ||
        place.top < work.top || place.bottom > work.bottom) continue;
    if (!IntersectRect(&overlap, candidate, &place)) return place;
  }
  // On a very small display there may be no free position. The strip is
  // shown above the candidate window and remains click-through.
  return preferred;
}

void Fill(HDC dc, const RECT& rect, COLORREF color) {
  wil::unique_hbrush brush(CreateSolidBrush(color));
  if (brush) FillRect(dc, &rect, brush.get());
}

void Text(HDC dc, const RECT& bounds, std::wstring_view value, COLORREF color,
          UINT align = DT_CENTER) {
  RECT rect = bounds;
  SetTextColor(dc, color);
  DrawTextW(dc, value.data(), static_cast<int>(value.size()), &rect,
            align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX);
}

}  // namespace

InputStripWindow::~InputStripWindow() { Destroy(); }

bool InputStripWindow::Create() {
  if (window_) return true;
  const auto instance = GetModuleHandleW(nullptr);
  WNDCLASSW window_class{};
  window_class.lpfnWndProc = WindowProc;
  window_class.hInstance = instance;
  window_class.lpszClassName = kStripClass;
  if (!RegisterClassW(&window_class) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
    return false;
  }
  window_ = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE |
                                 WS_EX_LAYERED | WS_EX_TRANSPARENT,
                            kStripClass, L"", WS_POPUP | WS_DISABLED, 0, 0, 0, 0,
                            nullptr, nullptr, instance, this);
  if (window_) SetLayeredWindowAttributes(window_, 0, 255, LWA_ALPHA);
  return window_ != nullptr;
}

RECT InputStripWindow::Update(const commands::Preedit::InputStrip& strip,
                              const RECT& caret, const RECT& work_area, int dpi,
                              const RECT* candidate) {
  const size_t length = Util::CharsLen(strip.reading()) + Util::CharsLen(strip.pending_romaji());
  if (length == 0 || length > 256) {
    InputStripDebug(L"Renderer strip text length out of range");
    Hide();
    return {};
  }
  if (!Create()) {
    InputStripDebug(L"Renderer window creation failed", HRESULT_FROM_WIN32(::GetLastError()));
    Hide();
    return {};
  }
  dpi_ = dpi > 0 ? dpi : 96;
  const auto px = [this](int dip) { return MulDiv(dip, dpi_, 96); };
  const int cells = static_cast<int>(std::min<size_t>(length, kMaxCells));
  const int width = std::min<int>(work_area.right - work_area.left,
                                 px(std::max(216, kLabelEnd + kCell * cells + 12)));
  const int height = px(kHeight);
  if (width < px(160) || height > work_area.bottom - work_area.top) {
    InputStripDebug(L"Renderer insufficient space for strip");
    Hide();
    return {};
  }
  const RECT bounds = PositionStrip(caret, work_area, width, height, px(5), candidate);
  strip_ = strip;
  if (!SetWindowPos(window_, HWND_TOPMOST, bounds.left, bounds.top, width, height,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW)) {
    InputStripDebug(L"Renderer SetWindowPos failed", HRESULT_FROM_WIN32(::GetLastError()));
    Hide();
    return {};
  }
  InvalidateRect(window_, nullptr, FALSE);
  return bounds;
}

void InputStripWindow::Hide() {
  if (window_) ShowWindow(window_, SW_HIDE);
  strip_.Clear();
}

void InputStripWindow::AsyncHide() {
  if (window_) PostMessageW(window_, WM_APP, 0, 0);
}

void InputStripWindow::AsyncClose() {
  if (window_) PostMessageW(window_, WM_CLOSE, 0, 0);
}

void InputStripWindow::Destroy() {
  if (window_) DestroyWindow(window_);
}

void InputStripWindow::Paint(HDC dc, const RECT& client) const {
  const auto px = [this](int dip) { return MulDiv(dip, dpi_, 96); };
  HIGHCONTRASTW contrast{sizeof(HIGHCONTRASTW)};
  const bool system_colors =
      SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof(contrast), &contrast, 0) &&
      (contrast.dwFlags & HCF_HIGHCONTRASTON);
  const COLORREF background = system_colors ? GetSysColor(COLOR_WINDOW) : RGB(251, 252, 255);
  const COLORREF ink = system_colors ? GetSysColor(COLOR_WINDOWTEXT) : RGB(28, 42, 64);
  const COLORREF muted = system_colors ? ink : RGB(86, 99, 120);
  const COLORREF border = system_colors ? ink : RGB(198, 210, 226);
  const COLORREF selection = system_colors ? GetSysColor(COLOR_HIGHLIGHT) : RGB(35, 87, 166);
  const COLORREF selected_text = system_colors ? GetSysColor(COLOR_HIGHLIGHTTEXT) : RGB(255, 255, 255);
  const COLORREF converted = system_colors ? background : RGB(229, 239, 255);
  const COLORREF pending = system_colors ? background : RGB(255, 239, 210);
  const COLORREF active_pending = system_colors ? selection : RGB(151, 75, 13);
  const COLORREF key_background = system_colors ? background : RGB(237, 242, 249);
  const COLORREF delete_line = system_colors ? ink : RGB(171, 83, 26);
  Fill(dc, client, background);
  wil::unique_hbrush frame(CreateSolidBrush(border));
  if (frame) FrameRect(dc, &client, frame.get());
  SetBkMode(dc, TRANSPARENT);

  wil::unique_hfont reading_font(CreateFontW(-px(16), 0, 0, 0, FW_MEDIUM, FALSE, FALSE,
      FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
      DEFAULT_PITCH, L"Yu Gothic UI"));
  wil::unique_hfont label_font(CreateFontW(-px(12), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE,
      FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
      DEFAULT_PITCH, L"Yu Gothic UI"));
  const HGDIOBJ old_font = GetCurrentObject(dc, OBJ_FONT);
  if (label_font) SelectObject(dc, label_font.get());
  Text(dc, {px(9), px(3), px(kLabelEnd), px(29)}, L"読み", muted, DT_LEFT);
  Text(dc, {px(9), px(32), px(kLabelEnd), px(52)}, L"KEY", muted, DT_LEFT);
  Fill(dc, {px(8), px(30), client.right - px(8), px(30) + 1}, border);

  const std::string text = strip_.reading() + strip_.pending_romaji();
  const size_t length = Util::CharsLen(text);
  const size_t reading_length = Util::CharsLen(strip_.reading());
  const size_t cursor = std::min<size_t>(strip_.cursor(), length);
  const size_t boundary = std::min<size_t>(strip_.converted_length(), reading_length);
  const int capacity = std::max(1, (static_cast<int>(client.right) - px(kLabelEnd + 8)) / px(kCell));
  const size_t visible_count = std::min<size_t>(capacity, length);
  const size_t start = cursor >= visible_count && visible_count > 0
                           ? std::min(length - visible_count, cursor - visible_count + 1) : 0;
  const size_t end = start + visible_count;
  if (reading_font) SelectObject(dc, reading_font.get());
  int x = px(kLabelEnd);
  for (size_t i = start; i < end; ++i, x += px(kCell)) {
    const RECT cell{x, px(4), x + px(kCell), px(27)};
    const bool last = strip_.has_last_input_index() && i == strip_.last_input_index();
    const auto glyph = (i == start && start > 0) || (i + 1 == end && end < length)
                           ? std::wstring(L"…") : ::mozc::win32::Utf8ToWide(Util::Utf8SubString(text, i, 1));
    if (last) Fill(dc, cell, i >= reading_length ? active_pending : selection);
    else if (i < boundary) Fill(dc, cell, converted);
    else if (i >= reading_length) Fill(dc, cell, pending);
    Text(dc, cell, glyph, last ? selected_text : ink);
    if (boundary > 0 && i + 1 == boundary) {
      Fill(dc, {cell.right - 1, cell.top, cell.right, cell.bottom}, border);
    }
    if (cursor > 0 && i + 1 == cursor) {
      Fill(dc, {cell.left + px(3), cell.bottom - px(2), cell.right - px(3), cell.bottom},
           last ? selected_text : delete_line);
    }
  }

  if (label_font) SelectObject(dc, label_font.get());
  x = px(kLabelEnd);
  const size_t keys = Util::CharsLen(strip_.recent_keys());
  for (size_t i = 0; i < std::min<size_t>(4, keys); ++i, x += px(21)) {
    const RECT chip{x, px(35), x + px(17), px(51)};
    const bool last_key = strip_.has_last_input_index() && i + 1 == keys;
    Fill(dc, chip, last_key ? selection : key_background);
    if (system_colors && frame && !last_key) FrameRect(dc, &chip, frame.get());
    Text(dc, chip, ::mozc::win32::Utf8ToWide(Util::Utf8SubString(strip_.recent_keys(), i, 1)),
         last_key ? selected_text : ink);
  }
  if (!strip_.backspace_target().empty()) {
    Text(dc, {x + px(5), px(33), client.right - px(8), px(53)},
         L"⌫ " + ::mozc::win32::Utf8ToWide(strip_.backspace_target()), muted, DT_RIGHT);
  }
  if (old_font) SelectObject(dc, old_font);
}

LRESULT CALLBACK InputStripWindow::WindowProc(HWND window, UINT message,
                                              WPARAM wparam, LPARAM lparam) {
  if (message == WM_NCCREATE) {
    const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lparam);
    SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
  }
  auto* self = reinterpret_cast<InputStripWindow*>(GetWindowLongPtrW(window, GWLP_USERDATA));
  if (self) {
    switch (message) {
      case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
      case WM_NCHITTEST: return HTTRANSPARENT;
      case WM_ERASEBKGND: return 1;
      case WM_APP:
        self->Hide();
        return 0;
      case WM_NCDESTROY:
        self->window_ = nullptr;
        self->strip_.Clear();
        break;
      case WM_PRINTCLIENT: {
        RECT client{};
        GetClientRect(window, &client);
        self->Paint(reinterpret_cast<HDC>(wparam), client);
        return 0;
      }
      case WM_PAINT: {
        PAINTSTRUCT paint{};
        const HDC target = BeginPaint(window, &paint);
        if (target) {
          RECT client{};
          GetClientRect(window, &client);
          wil::unique_hdc buffer(CreateCompatibleDC(target));
          wil::unique_hbitmap bitmap(CreateCompatibleBitmap(target, client.right, client.bottom));
          if (buffer && bitmap) {
            const auto old = SelectObject(buffer.get(), bitmap.get());
            self->Paint(buffer.get(), client);
            BitBlt(target, 0, 0, client.right, client.bottom, buffer.get(), 0, 0, SRCCOPY);
            SelectObject(buffer.get(), old);
          } else {
            self->Paint(target, client);
          }
        }
        EndPaint(window, &paint);
        return 0;
      }
    }
  }
  return DefWindowProcW(window, message, wparam, lparam);
}

}  // namespace mozc::renderer::win32
