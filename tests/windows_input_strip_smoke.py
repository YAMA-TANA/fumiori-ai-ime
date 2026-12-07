"""Interactive end-to-end check of the installed Fumiori Windows IME.

Run with `python tests/windows_input_strip_smoke.py` after installing the
build under test. Use an empty document in Notepad and VS Code and a normal
text field in Chrome. Select Fumiori in hiragana mode and enable live
conversion before running the test.
"""

import ctypes
from ctypes import wintypes
from pathlib import PureWindowsPath
import sys
import time


def main() -> int:
    if sys.platform != "win32":
        print("Windows の対話デスクトップで実行してください。")
        return 2

    user = ctypes.WinDLL("user32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    user.GetForegroundWindow.restype = wintypes.HWND
    user.FindWindowExW.argtypes = (
        wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR
    )
    user.FindWindowExW.restype = wintypes.HWND
    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
    )
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

    def owner(window):
        if not window:
            return ""
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(window, ctypes.byref(pid))
        process = kernel.OpenProcess(0x1000, False, pid.value)
        if not process:
            return ""
        try:
            path = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(path))
            if kernel.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
                return PureWindowsPath(path.value).name.lower()
            return ""
        finally:
            kernel.CloseHandle(process)

    def strip_visible():
        window = None
        while window := user.FindWindowExW(None, window, "FumioriInputStrip", None):
            if user.IsWindowVisible(window) and owner(window) == "mozc_renderer.exe":
                return True
        return False

    def wait_for(condition, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if condition():
                return True
            time.sleep(0.05)
        return False

    failures = []
    for app, process in (
        ("メモ帳", "notepad.exe"),
        ("Chrome", "chrome.exe"),
        ("VS Code", "code.exe"),
    ):
        input(f"{app}のテストを始めるには、ここで Enter を押してください。")
        print(
            f"{app}に切り替えて nihonngononyuuryoku と入力し、バーが出たら"
            " 1 秒待って Enter で確定してください。",
            flush=True,
        )
        foreground = lambda: owner(user.GetForegroundWindow()) == process
        if not wait_for(lambda: foreground() and not strip_visible(), 40):
            failures.append(f"{app}で入力前の非表示を確認できませんでした")
            continue
        if not wait_for(lambda: foreground() and strip_visible(), 30):
            failures.append(f"{app}で打鍵後の表示を確認できませんでした")
            continue
        if not wait_for(lambda: foreground() and not strip_visible(), 30):
            failures.append(f"{app}で確定後の非表示を確認できませんでした")
            continue
        print(f"PASS {app}", flush=True)

    for failure in failures:
        print(f"FAIL {failure}")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
