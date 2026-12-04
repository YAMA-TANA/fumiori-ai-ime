"""Windows Named Pipe clients (single-shot + Keep-Alive persistent + control).

Uses kernel OVERLAPPED I/O + WaitForSingleObject so response wakeup takes
sub-millisecond time without Windows' 15.6 ms timer-tick sleep penalty.
"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
from typing import Any, Dict, Optional

from ranker.protocol import loads_strict, validate_request, validate_response

_PIPE_PREFIX = "\\\\.\\pipe\\"
_FILE_FLAG_OVERLAPPED = 0x40000000
_ERROR_IO_PENDING = 997
_WAIT_OBJECT_0 = 0


class _Overlapped(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


def _normalize_pipe(pipe_name: str) -> str:
    name = str(pipe_name).strip()
    while name.startswith(_PIPE_PREFIX):
        name = name[len(_PIPE_PREFIX):]
    name = name.lstrip("\\")
    return _PIPE_PREFIX + name


def _bind_kernel32() -> Any:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.WaitNamedPipeW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
    k32.WaitNamedPipeW.restype = ctypes.c_int
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    k32.CreateEventW.restype = ctypes.c_void_p
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32
    k32.GetOverlappedResult.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_Overlapped), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int
    ]
    k32.GetOverlappedResult.restype = ctypes.c_int
    k32.CancelIoEx.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Overlapped)]
    k32.CancelIoEx.restype = ctypes.c_int
    k32.WriteFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(_Overlapped),
    ]
    k32.WriteFile.restype = ctypes.c_int
    k32.ReadFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(_Overlapped),
    ]
    k32.ReadFile.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    return k32


def _open_pipe(k32: Any, pipe_name: str, timeout_ms: int) -> int:
    invalid = ctypes.c_void_p(-1).value
    deadline = time.perf_counter() + max(1, timeout_ms) / 1000.0
    while time.perf_counter() < deadline:
        handle = k32.CreateFileW(
            pipe_name, 0xC0000000, 0, None, 3, _FILE_FLAG_OVERLAPPED, None
        )
        if handle and handle != invalid:
            return handle
        remaining_ms = max(1, int((deadline - time.perf_counter()) * 1000))
        if k32.WaitNamedPipeW(pipe_name, min(remaining_ms, 50)):
            handle = k32.CreateFileW(
                pipe_name, 0xC0000000, 0, None, 3, _FILE_FLAG_OVERLAPPED, None
            )
            if handle and handle != invalid:
                return handle
        else:
            time.sleep(0.001)
    raise TimeoutError("ranker pipe is not ready")


def _exchange_line(k32: Any, handle: int, payload: bytes, timeout_ms: int) -> bytes:
    deadline = time.perf_counter() + max(1, timeout_ms) / 1000.0
    event = k32.CreateEventW(None, 1, 0, None)
    if not event:
        raise OSError("CreateEventW failed")
    try:
        # 1. Overlapped write
        ov = _Overlapped(hEvent=event)
        written = ctypes.c_uint32()
        ok = k32.WriteFile(handle, payload, len(payload), ctypes.byref(written), ctypes.byref(ov))
        if not ok:
            err = ctypes.get_last_error()
            if err != _ERROR_IO_PENDING:
                raise OSError(f"WriteFile failed: {err}")
            rem = max(1, int((deadline - time.perf_counter()) * 1000))
            if k32.WaitForSingleObject(event, rem) != _WAIT_OBJECT_0:
                k32.CancelIoEx(handle, ctypes.byref(ov))
                k32.WaitForSingleObject(event, 1000)
                raise TimeoutError("ranker write timed out")
            if not k32.GetOverlappedResult(handle, ctypes.byref(ov), ctypes.byref(written), 0):
                raise OSError("GetOverlappedResult(write) failed")

        # 2. Overlapped read until newline (zero sleep, instant kernel wakeup)
        data = bytearray()
        buf = ctypes.create_string_buffer(8192)
        while True:
            ov = _Overlapped(hEvent=event)
            read = ctypes.c_uint32()
            ok = k32.ReadFile(handle, buf, len(buf), ctypes.byref(read), ctypes.byref(ov))
            if not ok:
                err = ctypes.get_last_error()
                if err != _ERROR_IO_PENDING:
                    raise OSError(f"ReadFile failed: {err}")
                rem = max(0, int((deadline - time.perf_counter()) * 1000))
                if rem == 0 or k32.WaitForSingleObject(event, rem) != _WAIT_OBJECT_0:
                    k32.CancelIoEx(handle, ctypes.byref(ov))
                    k32.WaitForSingleObject(event, 1000)
                    raise TimeoutError("ranker response timed out")
                if not k32.GetOverlappedResult(handle, ctypes.byref(ov), ctypes.byref(read), 0):
                    raise OSError("GetOverlappedResult(read) failed")
            if read.value == 0:
                raise OSError("pipe closed")
            data.extend(buf.raw[: read.value])
            nl = data.find(b"\n")
            if nl >= 0:
                return bytes(data[:nl])
    finally:
        k32.CloseHandle(event)


class PersistentPipeClient:
    """Keep-Alive Windows Named Pipe client reusing one handle across requests."""

    def __init__(self, pipe_name: str) -> None:
        if sys.platform != "win32":
            raise OSError("Windows Named Pipes are unavailable on this platform")
        self.pipe_name = _normalize_pipe(pipe_name)
        self._k32 = _bind_kernel32()
        self._handle: Optional[int] = None
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._k32.CloseHandle(self._handle)
                except Exception:
                    pass
                self._handle = None

    def _ensure_open(self, timeout_ms: int) -> int:
        if self._handle is None:
            self._handle = _open_pipe(self._k32, self.pipe_name, timeout_ms)
        return self._handle

    def send_raw(self, message: Dict[str, Any], timeout_ms: int = 500) -> Dict[str, Any]:
        payload = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            for attempt in range(2):
                try:
                    handle = self._ensure_open(timeout_ms)
                    raw = _exchange_line(self._k32, handle, payload, timeout_ms)
                    return loads_strict(raw.decode("utf-8"))
                except OSError:
                    if self._handle is not None:
                        try:
                            self._k32.CloseHandle(self._handle)
                        except Exception:
                            pass
                        self._handle = None
                    if attempt == 1:
                        raise
            raise OSError("persistent pipe failed")

    def rank(self, request: Dict[str, Any], timeout_ms: int = 200) -> Dict[str, Any]:
        validated = validate_request(request)
        response = self.send_raw(validated, timeout_ms=timeout_ms)
        return validate_response(response, validated)


def rank_once(pipe_name: str, request: Dict[str, Any], timeout_ms: int = 200) -> Dict[str, Any]:
    if sys.platform != "win32":
        raise OSError("Windows Named Pipes are unavailable on this platform")
    request = validate_request(request)
    k32 = _bind_kernel32()
    normalized = _normalize_pipe(pipe_name)
    handle = _open_pipe(k32, normalized, timeout_ms)
    try:
        payload = (json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        raw = _exchange_line(k32, handle, payload, timeout_ms)
        response = loads_strict(raw.decode("utf-8"))
        return validate_response(response, request)
    finally:
        k32.CloseHandle(handle)


def send_control_command(
    pipe_name: str,
    command: str,
    timeout_ms: int = 1500,
) -> Dict[str, Any]:
    """Send a local control command (e.g. ``sync_user_dictionary``) to the resident ranker."""
    if sys.platform != "win32":
        raise OSError("Windows Named Pipes are unavailable on this platform")
    k32 = _bind_kernel32()
    normalized = _normalize_pipe(pipe_name)
    handle = _open_pipe(k32, normalized, timeout_ms)
    try:
        req = {
            "request_id": f"ctrl-{time.time_ns()}",
            "command": str(command),
        }
        payload = (json.dumps(req, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        raw = _exchange_line(k32, handle, payload, timeout_ms)
        return loads_strict(raw.decode("utf-8"))
    finally:
        k32.CloseHandle(handle)
