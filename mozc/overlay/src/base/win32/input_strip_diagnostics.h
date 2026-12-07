#ifndef MOZC_BASE_WIN32_INPUT_STRIP_DIAGNOSTICS_H_
#define MOZC_BASE_WIN32_INPUT_STRIP_DIAGNOSTICS_H_

#include <windows.h>

#include <cwchar>

namespace mozc {

// Available in release builds. Log only decisions and status codes.
inline void InputStripDebug(const wchar_t* reason, HRESULT status = S_OK) {
  wchar_t enabled[2] = {};
  if (::GetEnvironmentVariableW(L"YAMATANA_INPUT_STRIP_DEBUG", enabled, 2) != 1 ||
      enabled[0] != L'1') {
    return;
  }
  wchar_t message[192];
  swprintf_s(message, L"[Fumiori input strip] %ls (0x%08lX)\n", reason,
             static_cast<unsigned long>(status));
  ::OutputDebugStringW(message);
}

}  // namespace mozc

#endif  // MOZC_BASE_WIN32_INPUT_STRIP_DIAGNOSTICS_H_
