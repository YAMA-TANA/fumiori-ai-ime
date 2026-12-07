#include "renderer/win32/input_strip_window.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <wil/resource.h>

#include "base/util.h"
#include "base/win32/input_strip_diagnostics.h"
#include "base/win32/wide_char.h"

namespace mozc::renderer::win32 {
namespace {

constexpr wchar_t kStripClass[] = L"FumioriInputStrip";
constexpr wchar_t kPredictionClass[] = L"FumioriInlinePrediction";
constexpr int kMinStripFontDip = 14;
constexpr int kMaxStripFontDip = 18;
constexpr int kPadXDip = 10;
constexpr int kPadYDip = 5;
constexpr int kCornerRadiusDip = 6;
constexpr int kBaseCharExtraDip = 1;
constexpr int kMaxJustifyCharExtraDip = 5;
constexpr int kBaseSegmentGapDip = 10;
constexpr int kMaxJustifySegmentGapDip = 22;
constexpr int kPendingGapDip = 3;
constexpr int kMinCompositionAnchorDip = 16;

wil::unique_hfont ReadingFont(int dpi, int font_size, bool medium_weight) {
  return wil::unique_hfont(CreateFontW(
      -MulDiv(font_size, dpi, 96), 0, 0, 0,
      medium_weight ? FW_MEDIUM : FW_NORMAL, FALSE, FALSE, FALSE,
      DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
      CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Yu Gothic UI"));
}

// Measure width including current SetTextCharacterExtra, subtracting the
// trailing extra space after the last glyph so centering is visually exact.
int MeasureWithExtra(HDC dc, std::wstring_view value, int char_extra) {
  if (value.empty()) return 0;
  const int prev = SetTextCharacterExtra(dc, char_extra);
  SIZE size{};
  const bool ok = GetTextExtentPoint32W(dc, value.data(),
                                        static_cast<int>(value.size()), &size);
  if (prev != 0x80000000) SetTextCharacterExtra(dc, prev);
  if (!ok) return 0;
  return std::max(0, static_cast<int>(size.cx) - char_extra);
}

struct StripRun {
  std::wstring text;
  bool is_pending = false;
  int width = 0;
};

struct StripLayout {
  std::vector<StripRun> runs;
  int char_extra = 0;
  int segment_gap = 0;
  int pending_gap = 0;
  int total_width = 0;
  bool truncated = false;
};

std::vector<std::wstring> ExtractReadingSegments(
    const commands::Preedit::InputStrip& strip) {
  std::vector<std::wstring> result;
  if (strip.segments_size() > 1) {
    std::string joined;
    result.reserve(strip.segments_size());
    for (const auto& seg : strip.segments()) {
      if (seg.reading().empty()) continue;
      joined.append(seg.reading());
      result.push_back(::mozc::win32::Utf8ToWide(seg.reading()));
    }
    if (joined == strip.reading() && result.size() > 1) {
      return result;
    }
    result.clear();
  }
  if (!strip.reading().empty()) {
    result.push_back(::mozc::win32::Utf8ToWide(strip.reading()));
  }
  return result;
}

std::wstring VisibleReading(HDC dc, const std::string& reading, int width,
                            int char_extra) {
  const auto full = ::mozc::win32::Utf8ToWide(reading);
  if (MeasureWithExtra(dc, full, char_extra) <= width) return full;
  const size_t length = Util::CharsLen(reading);
  size_t lo = 0, hi = length;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const auto tail =
        std::wstring(L"…") +
        ::mozc::win32::Utf8ToWide(Util::Utf8SubString(reading, mid, length - mid));
    if (MeasureWithExtra(dc, tail, char_extra) <= width) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return std::wstring(L"…") +
         ::mozc::win32::Utf8ToWide(Util::Utf8SubString(reading, lo, length - lo));
}

StripLayout ComputeStripLayout(HDC dc, const commands::Preedit::InputStrip& strip,
                               int available_inner_width, int target_inner_width,
                               int dpi) {
  const auto px = [dpi](int dip) { return MulDiv(dip, dpi, 96); };
  StripLayout layout;
  layout.char_extra = std::max(1, px(kBaseCharExtraDip));
  layout.segment_gap = px(kBaseSegmentGapDip);
  layout.pending_gap = px(kPendingGapDip);

  const auto segments = ExtractReadingSegments(strip);
  const std::wstring pending = ::mozc::win32::Utf8ToWide(strip.pending_romaji());

  auto measure_runs = [&](int char_extra, int seg_gap, int pend_gap) {
    layout.runs.clear();
    int total = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
      if (i > 0) total += seg_gap;
      StripRun run;
      run.text = segments[i];
      run.width = MeasureWithExtra(dc, run.text, char_extra);
      total += run.width;
      layout.runs.push_back(std::move(run));
    }
    if (!pending.empty()) {
      if (!layout.runs.empty()) total += pend_gap;
      StripRun run;
      run.text = pending;
      run.is_pending = true;
      run.width = MeasureWithExtra(dc, run.text, char_extra);
      total += run.width;
      layout.runs.push_back(std::move(run));
    }
    layout.char_extra = char_extra;
    layout.segment_gap = seg_gap;
    layout.pending_gap = pend_gap;
    layout.total_width = total;
  };

  measure_runs(layout.char_extra, layout.segment_gap, layout.pending_gap);

  // If the full reading overflows the monitor width, truncate gracefully from the
  // left so the newest typed characters stay readable.
  if (available_inner_width > 0 && layout.total_width > available_inner_width) {
    layout.runs.clear();
    layout.truncated = true;
    const std::string combined = strip.reading() + strip.pending_romaji();
    StripRun run;
    run.text = VisibleReading(dc, combined, available_inner_width, layout.char_extra);
    run.width = MeasureWithExtra(dc, run.text, layout.char_extra);
    layout.total_width = run.width;
    layout.runs.push_back(std::move(run));
    return layout;
  }

  // When the live composition underneath is wider than our natural reading
  // width, gently expand segment gaps and inter-character tracking (within
  // tasteful caps) so the reading aligns cleanly across the composition.
  const int capped_target =
      available_inner_width > 0 ? std::min(target_inner_width, available_inner_width)
                                : target_inner_width;
  if (capped_target > layout.total_width) {
    int slack = capped_target - layout.total_width;
    int seg_gap = layout.segment_gap;
    int char_extra = layout.char_extra;

    const int seg_gap_count =
        segments.size() > 1 ? static_cast<int>(segments.size() - 1) : 0;
    if (seg_gap_count > 0 && slack > 0) {
      const int max_seg_gap = px(kMaxJustifySegmentGapDip);
      const int add_per_gap = std::min(max_seg_gap - seg_gap, slack / seg_gap_count);
      if (add_per_gap > 0) {
        seg_gap += add_per_gap;
        slack -= add_per_gap * seg_gap_count;
      }
    }

    int char_gap_count = 0;
    for (const auto& run : layout.runs) {
      if (run.text.size() > 1) {
        char_gap_count += static_cast<int>(run.text.size() - 1);
      }
    }
    if (char_gap_count > 0 && slack > 0) {
      const int max_char_extra = px(kMaxJustifyCharExtraDip);
      const int add_per_char = std::min(max_char_extra - char_extra, slack / char_gap_count);
      if (add_per_char > 0) {
        char_extra += add_per_char;
      }
    }

    if (seg_gap != layout.segment_gap || char_extra != layout.char_extra) {
      measure_runs(char_extra, seg_gap, layout.pending_gap);
    }
  }
  return layout;
}

RECT PositionStrip(const RECT& caret, const RECT& work, int width, int height,
                   int gap, int min_anchor_width, const RECT* candidate) {
  const int comp_width = caret.right - caret.left;
  LONG preferred_x = caret.left;
  if (comp_width >= min_anchor_width) {
    const LONG comp_center = caret.left + comp_width / 2;
    preferred_x = comp_center - width / 2;
  }
  const LONG x = std::clamp<LONG>(preferred_x, work.left, work.right - width);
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

void DrawRoundedCard(HDC dc, const RECT& rect, COLORREF fill_color,
                     COLORREF border_color, int radius) {
  wil::unique_hbrush brush(CreateSolidBrush(fill_color));
  wil::unique_hpen pen(CreatePen(PS_SOLID, 1, border_color));
  if (!brush || !pen) {
    Fill(dc, rect, fill_color);
    return;
  }
  const HGDIOBJ old_brush = SelectObject(dc, brush.get());
  const HGDIOBJ old_pen = SelectObject(dc, pen.get());
  RoundRect(dc, rect.left, rect.top, rect.right, rect.bottom,
            radius * 2, radius * 2);
  SelectObject(dc, old_pen);
  SelectObject(dc, old_brush);
}

void DrawRun(HDC dc, int x, const RECT& client, std::wstring_view value,
             COLORREF color, int char_extra) {
  if (value.empty()) return;
  const int prev = SetTextCharacterExtra(dc, char_extra);
  SetTextColor(dc, color);
  RECT rect{x, client.top, client.right, client.bottom};
  DrawTextW(dc, value.data(), static_cast<int>(value.size()), &rect,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX);
  if (prev != 0x80000000) SetTextCharacterExtra(dc, prev);
}

void DrawSeparatorDot(HDC dc, int center_x, int center_y, int diameter,
                      COLORREF color) {
  wil::unique_hbrush brush(CreateSolidBrush(color));
  wil::unique_hpen pen(CreatePen(PS_SOLID, 1, color));
  if (!brush || !pen) return;
  const HGDIOBJ old_brush = SelectObject(dc, brush.get());
  const HGDIOBJ old_pen = SelectObject(dc, pen.get());
  const int r = std::max(1, diameter / 2);
  Ellipse(dc, center_x - r, center_y - r, center_x + r + 1, center_y + r + 1);
  SelectObject(dc, old_pen);
  SelectObject(dc, old_brush);
}

void Text(HDC dc, const RECT& bounds, std::wstring_view value, COLORREF color,
          UINT align = DT_CENTER) {
  RECT rect = bounds;
  SetTextColor(dc, color);
  DrawTextW(dc, value.data(), static_cast<int>(value.size()), &rect,
            align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX);
}

void ApplyRoundedRegion(HWND window, int width, int height, int radius) {
  if (!window || width <= 0 || height <= 0) return;
  HRGN region = CreateRoundRectRgn(0, 0, width + 1, height + 1,
                                   radius * 2, radius * 2);
  if (region && SetWindowRgn(window, region, FALSE) == 0) {
    DeleteObject(region);
  }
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
  if (window_) {
    SetLayeredWindowAttributes(window_, 0, prediction_ ? 255 : 248, LWA_ALPHA);
  }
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
  wil::unique_hdc dc(CreateCompatibleDC(nullptr));

  const int caret_height_dip =
      caret.bottom > caret.top ? MulDiv(caret.bottom - caret.top, 96, dpi_) : 0;
  if (prediction_) {
    font_size_ = std::clamp(caret_height_dip * 4 / 5, 10, 32);
  } else {
    font_size_ = std::clamp(std::max(kMinStripFontDip, caret_height_dip * 3 / 4),
                            kMinStripFontDip, kMaxStripFontDip);
  }
  const auto font = ReadingFont(dpi_, font_size_, !prediction_);

  const LONG prediction_left = std::max(caret.right, work_area.left);
  const int available = prediction_ ? work_area.right - prediction_left
                                    : work_area.right - work_area.left;
  const int pad_x = prediction_ ? 0 : px(kPadXDip);
  const int comp_width = std::max<int>(0, static_cast<int>(caret.right - caret.left));
  composition_width_ = prediction_ ? 0 : comp_width;

  int width = px(24);
  int height = prediction_ ? caret.bottom - caret.top
                           : px(font_size_ + kPadYDip * 2 + 4);

  if (prediction_) {
    const auto reading =
        ::mozc::win32::Utf8ToWide(strip.reading() + strip.pending_romaji());
    int measured = px(font_size_) * static_cast<int>(std::min<size_t>(length, 4096));
    if (dc && font) {
      const HGDIOBJ previous = SelectObject(dc.get(), font.get());
      measured = MeasureWithExtra(dc.get(), reading, 0);
      if (previous) SelectObject(dc.get(), previous);
    }
    width = std::min(available, std::max(px(12), measured));
  } else {
    int measured_inner = px(font_size_) * static_cast<int>(std::min<size_t>(length, 4096));
    const int available_inner = std::max(px(12), available - pad_x * 2);
    const int target_inner =
        comp_width >= px(kMinCompositionAnchorDip) ? std::max(0, comp_width - pad_x * 2) : 0;
    if (dc && font) {
      const HGDIOBJ previous = SelectObject(dc.get(), font.get());
      const StripLayout layout =
          ComputeStripLayout(dc.get(), strip, available_inner, target_inner, dpi_);
      measured_inner = layout.total_width;
      if (previous) SelectObject(dc.get(), previous);
    }
    int desired_width = measured_inner + pad_x * 2;
    if (comp_width >= px(kMinCompositionAnchorDip)) {
      desired_width = std::max(desired_width, comp_width);
    }
    width = std::min(available, std::max(px(28), desired_width));
  }

  if (width < px(12) || height <= 0 || height > work_area.bottom - work_area.top) {
    InputStripDebug(L"Renderer insufficient space for strip");
    Hide();
    return {};
  }
  const RECT bounds = prediction_
      ? RECT{prediction_left, caret.top, prediction_left + width, caret.bottom}
      : PositionStrip(caret, work_area, width, height, px(4),
                      px(kMinCompositionAnchorDip), candidate);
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
  if (!prediction_) {
    ApplyRoundedRegion(window_, width, height, px(kCornerRadiusDip));
  }
  InvalidateRect(window_, nullptr, FALSE);
  return bounds;
}

void InputStripWindow::Hide() {
  if (window_) ShowWindow(window_, SW_HIDE);
  strip_.Clear();
  composition_width_ = 0;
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
  const COLORREF sys_bg = GetSysColor(COLOR_WINDOW);
  const COLORREF sys_fg = GetSysColor(COLOR_WINDOWTEXT);
  const int luma = (GetRValue(sys_bg) * 299 + GetGValue(sys_bg) * 587 +
                    GetBValue(sys_bg) * 114) /
                   1000;
  const bool dark_theme = !system_colors && luma < 128;

  if (prediction_) {
    const auto muted_channel = [](int ink, int bg) {
      return (ink * 4 + bg * 6) / 10;
    };
    const COLORREF muted = system_colors ? sys_fg : RGB(
        muted_channel(GetRValue(sys_fg), GetRValue(sys_bg)),
        muted_channel(GetGValue(sys_fg), GetGValue(sys_bg)),
        muted_channel(GetBValue(sys_fg), GetBValue(sys_bg)));
    Fill(dc, client, sys_bg);
    SetBkMode(dc, TRANSPARENT);
    const auto font = ReadingFont(dpi_, font_size_, false);
    const HGDIOBJ old = font ? SelectObject(dc, font.get()) : nullptr;
    const auto visible = ::mozc::win32::Utf8ToWide(strip_.reading() + strip_.pending_romaji());
    Text(dc, client, visible, muted, DT_LEFT | DT_END_ELLIPSIS);
    if (old) SelectObject(dc, old);
    return;
  }

  const COLORREF card_bg = system_colors
                               ? sys_bg
                               : (dark_theme ? RGB(36, 39, 46) : RGB(250, 251, 253));
  const COLORREF card_border = system_colors
                                   ? sys_fg
                                   : (dark_theme ? RGB(75, 85, 99) : RGB(196, 206, 220));
  const COLORREF primary_ink = system_colors
                                   ? sys_fg
                                   : (dark_theme ? RGB(241, 245, 249) : RGB(28, 37, 52));
  const COLORREF pending_ink = system_colors
                                   ? GetSysColor(COLOR_HIGHLIGHT)
                                   : (dark_theme ? RGB(96, 165, 250) : RGB(37, 99, 235));
  const COLORREF separator_ink = system_colors
                                     ? sys_fg
                                     : (dark_theme ? RGB(130, 142, 160) : RGB(148, 163, 184));

  Fill(dc, client, card_bg);
  DrawRoundedCard(dc, client, card_bg, card_border, px(kCornerRadiusDip));
  SetBkMode(dc, TRANSPARENT);

  const auto font = ReadingFont(dpi_, font_size_, true);
  const HGDIOBJ old = font ? SelectObject(dc, font.get()) : nullptr;

  const int pad_x = px(kPadXDip);
  const int available_inner = std::max(0, static_cast<int>(client.right - client.left) - pad_x * 2);
  const int target_inner =
      composition_width_ >= px(kMinCompositionAnchorDip)
          ? std::max(0, std::min<int>(composition_width_, client.right - client.left) - pad_x * 2)
          : 0;
  const StripLayout layout =
      ComputeStripLayout(dc, strip_, available_inner, target_inner, dpi_);

  // Center the laid-out reading block horizontally inside the card.
  int x = pad_x + std::max(0, (available_inner - layout.total_width) / 2);
  const int center_y = (client.top + client.bottom) / 2;
  const int dot_size = std::max(2, px(2));

  for (size_t i = 0; i < layout.runs.size(); ++i) {
    const auto& run = layout.runs[i];
    if (i > 0) {
      if (run.is_pending) {
        x += layout.pending_gap;
      } else {
        DrawSeparatorDot(dc, x + layout.segment_gap / 2, center_y, dot_size,
                         separator_ink);
        x += layout.segment_gap;
      }
    }
    DrawRun(dc, x, client, run.text, run.is_pending ? pending_ink : primary_ink,
            layout.char_extra);
    x += run.width;
  }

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
        self->composition_width_ = 0;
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
