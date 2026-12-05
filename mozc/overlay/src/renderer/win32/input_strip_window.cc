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
constexpr wchar_t kPredictionClass[] = L"FumioriInlinePrediction";
constexpr int kFontSize = 12;
constexpr int kHeight = 19;
constexpr int kPadding = 3;

wil::unique_hfont ReadingFont(int dpi, int font_size) {
  return wil::unique_hfont(CreateFontW(
      -MulDiv(font_size, dpi, 96), 0, 0, 0, FW_NORMAL, FALSE, FALSE,
      FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
      CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Yu Gothic UI"));
}

int Measure(HDC dc, std::wstring_view value) {
  SIZE size{};
  return GetTextExtentPoint32W(dc, value.data(),
                               static_cast<int>(value.size()), &size)
             ? static_cast<int>(size.cx) : 0;
}

// Keep the newest reading visible when the complete composition is wider
// than the available screen. Cut by Unicode character, not UTF-8 byte.
std::wstring VisibleReading(HDC dc, const std::string& reading, int width) {
  const auto full = ::mozc::win32::Utf8ToWide(reading);
  if (Measure(dc, full) <= width) return full;
  const size_t length = Util::CharsLen(reading);
  size_t lo = 0, hi = length;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const auto tail = std::wstring(L"…") +
        ::mozc::win32::Utf8ToWide(Util::Utf8SubString(reading, mid, length - mid));
    if (Measure(dc, tail) <= width) hi = mid;
    else lo = mid + 1;
  }
  return std::wstring(L"…") +
      ::mozc::win32::Utf8ToWide(Util::Utf8SubString(reading, lo, length - lo));
}

RECT PositionStrip(const RECT& caret, const RECT& work, int width, int height,
                   int gap, const RECT* candidate) {
  const LONG x = std::clamp<LONG>(caret.left, work.left, work.right - width);
  const LONG below = caret.bottom + gap;
  const LONG above = caret.top - height - gap;
  const LONG preferred_y = std::clamp(above >= work.top ? above : below,
                                      work.top, work.bottom - height);
  const RECT preferred{x, preferred_y, x + width, preferred_y + height};
  RECT overlap{};
  if (candidate == nullptr || !IntersectRect(&overlap, candidate, &preferred)) {
    return preferred;
  }

  // Prefer the composition's line; avoid a distant jump when possible.
  const std::array<POINT, 4> positions{{
      {x, above},
      {x, below},
      {candidate->right + gap, preferred_y},
      {candidate->left - width - gap, preferred_y},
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
  window_class.lpszClassName = prediction_ ? kPredictionClass : kStripClass;
  if (!RegisterClassW(&window_class) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
    return false;
  }
  window_ = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_NOACTIVATE |
                                 WS_EX_LAYERED | WS_EX_TRANSPARENT,
                            window_class.lpszClassName, L"", WS_POPUP | WS_DISABLED, 0, 0, 0, 0,
                            nullptr, nullptr, instance, this);
  if (window_) SetLayeredWindowAttributes(window_, 0, 255, LWA_ALPHA);
  return window_ != nullptr;
}

RECT InputStripWindow::Update(const commands::Preedit::InputStrip& strip,
                              const RECT& caret, const RECT& work_area, int dpi,
                              const RECT* candidate) {
  const size_t length = Util::CharsLen(strip.reading()) + Util::CharsLen(strip.pending_romaji());
  if (length == 0) {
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
  const auto reading = ::mozc::win32::Utf8ToWide(strip.reading() + strip.pending_romaji());
  wil::unique_hdc dc(CreateCompatibleDC(nullptr));
  font_size_ = prediction_ ? std::clamp(MulDiv(caret.bottom - caret.top, 96, dpi_) * 4 / 5, 10, 32) : kFontSize;
  const auto font = ReadingFont(dpi_, font_size_);
  int measured = px(font_size_) * static_cast<int>(std::min<size_t>(length, 4096));
  if (dc && font) {
    const HGDIOBJ previous = SelectObject(dc.get(), font.get());
    measured = Measure(dc.get(), reading);
    if (previous) SelectObject(dc.get(), previous);
  }
  const int padding = prediction_ ? 0 : px(kPadding * 2);
  const LONG prediction_left = std::max(caret.right, work_area.left);
  const int available = prediction_ ? work_area.right - prediction_left :
                                      work_area.right - work_area.left;
  const int width = std::min(available, std::max(px(12), measured + padding));
  const int height = prediction_ ? caret.bottom - caret.top : px(kHeight);
  if (width < px(12) || height <= 0 || height > work_area.bottom - work_area.top) {
    InputStripDebug(L"Renderer insufficient space for strip");
    Hide();
    return {};
  }
  const RECT bounds = prediction_
      ? RECT{prediction_left, caret.top, prediction_left + width, caret.bottom}
      : PositionStrip(caret, work_area, width, height, px(2), candidate);
  RECT overlap{};
  if (prediction_ && (bounds.top < work_area.top || bounds.bottom > work_area.bottom ||
                      (candidate && IntersectRect(&overlap, &bounds, candidate)))) {
    Hide();
    return {};
  }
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
  const COLORREF background = GetSysColor(COLOR_WINDOW);
  const COLORREF foreground = GetSysColor(COLOR_WINDOWTEXT);
  const int strength = prediction_ ? 4 : 7;
  const auto muted_channel = [strength](int ink, int bg) {
    return (ink * strength + bg * (10 - strength)) / 10;
  };
  const COLORREF muted = system_colors ? foreground : RGB(
      muted_channel(GetRValue(foreground), GetRValue(background)),
      muted_channel(GetGValue(foreground), GetGValue(background)),
      muted_channel(GetBValue(foreground), GetBValue(background)));
  Fill(dc, client, background);
  SetBkMode(dc, TRANSPARENT);
  const auto font = ReadingFont(dpi_, font_size_);
  const HGDIOBJ old = font ? SelectObject(dc, font.get()) : nullptr;
  const int padding = prediction_ ? 0 : px(kPadding);
  const int available = std::max(0, static_cast<int>(client.right) - padding * 2);
  const std::string reading = strip_.reading() + strip_.pending_romaji();
  const auto visible = prediction_ ? ::mozc::win32::Utf8ToWide(reading)
                                   : VisibleReading(dc, reading, available);
  Text(dc, {padding, 0, client.right - padding, client.bottom},
       visible, muted, DT_LEFT | (prediction_ ? DT_END_ELLIPSIS : 0));
  if (old) SelectObject(dc, old);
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
