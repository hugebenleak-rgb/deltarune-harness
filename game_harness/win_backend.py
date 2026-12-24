from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from PIL import Image, ImageGrab

# Make current process DPI-aware so GetClientRect/ClientToScreen match physical pixels.
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

# Win32 constants
SW_RESTORE = 9
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
SRCCOPY = 0x00CC0020
PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002

# Map normalized key names -> (virtual_key, is_extended)
KEY_MAP = {
    "left": (0x25, True),
    "up": (0x26, True),
    "right": (0x27, True),
    "down": (0x28, True),
    "enter": (0x0D, False),
    "return": (0x0D, False),
    "z": (0x5A, False),
    "x": (0x58, False),
    "c": (0x43, False),
    "shift": (0x10, False),
    "lshift": (0xA0, False),
    "ctrl": (0x11, False),
    "lctrl": (0xA2, False),
    "alt": (0x12, False),
    "esc": (0x1B, False),
    "escape": (0x1B, False),
    "space": (0x20, False),
    "f4": (0x73, False),
    "w": (0x57, False),
    "a": (0x41, False),
    "s": (0x53, False),
    "d": (0x44, False),
    "tab": (0x09, False),
    "backspace": (0x08, False),
    "delete": (0x2E, True),
    "insert": (0x2D, True),
    "home": (0x24, True),
    "end": (0x23, True),
    "pageup": (0x21, True),
    "pagedown": (0x22, True),
    "f1": (0x70, False),
    "f2": (0x71, False),
    "f3": (0x72, False),
}

# Every letter is a valid key (scan code == virtual key for A-Z); add the missing ones.
for _letter in "abcdefghijklmnopqrstuvwxyz":
    KEY_MAP.setdefault(_letter, (ord(_letter.upper()), False))

# Struct definitions for SendInput
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


@dataclass
class WindowInfo:
    hwnd: int
    pid: int
    title: str
    class_name: str
    client_rect: Tuple[int, int, int, int]  # (left, top, right, bottom) in screen px
    width: int
    height: int
    minimized: bool


def _get_window_text(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def get_client_screen_rect(hwnd: int) -> Tuple[int, int, int, int]:
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    pt_tl = wintypes.POINT(rect.left, rect.top)
    pt_br = wintypes.POINT(rect.right, rect.bottom)
    user32.ClientToScreen(hwnd, ctypes.byref(pt_tl))
    user32.ClientToScreen(hwnd, ctypes.byref(pt_br))
    return (pt_tl.x, pt_tl.y, pt_br.x, pt_br.y)


def _get_process_image_name(pid: int) -> str:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not hproc:
        return ""
    try:
        size = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(size.value)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(hproc)


IGNORED_WINDOW_CLASSES = {
    "CabinetWClass",
    "Chrome_WidgetWin_1",
    "Chrome_WidgetWin_0",
    "ConsoleWindowClass",
    "CASCADIA_HOSTING_WINDOW_CLASS",
    "ApplicationFrameWindow",
    "Progman",
}


def find_game_window(
    title_substring: str = "DELTARUNE",
    process_name: Optional[str] = "DELTARUNE.exe",
) -> Optional[WindowInfo]:
    """Find the game window, matching process_name / YYGameMakerYY first."""
    matches: List[Tuple[int, WindowInfo]] = []
    target_lower = title_substring.lower()
    proc_lower = process_name.lower() if process_name else None

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        cls = _get_class_name(hwnd)
        if cls in IGNORED_WINDOW_CLASSES:
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        pname = _get_process_image_name(int(pid.value)).lower()
        title = _get_window_text(hwnd)
        proc_match = bool(proc_lower and pname == proc_lower)
        title_match = bool(title and target_lower in title.lower())
        if not (proc_match or title_match):
            return True
        crect = get_client_screen_rect(hwnd)
        w = max(0, crect[2] - crect[0])
        h = max(0, crect[3] - crect[1])
        if w < 100 and h < 100 and not user32.IsIconic(hwnd):
            return True
        score = 0
        if proc_match:
            score += 10
        if "gamemaker" in cls.lower():
            score += 8
        if title_match:
            score += 4
        matches.append(
            (
                score,
                WindowInfo(
                    hwnd=int(hwnd),
                    pid=int(pid.value),
                    title=title,
                    class_name=cls,
                    client_rect=crect,
                    width=w,
                    height=h,
                    minimized=bool(user32.IsIconic(hwnd)),
                ),
            )
        )
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1].width * item[1].height), reverse=True)
    return matches[0][1]


def launch_executable(exe_path: str, cwd: Optional[str] = None) -> int:
    if cwd is None:
        cwd = os.path.dirname(os.path.abspath(exe_path))
    proc = subprocess.Popen([exe_path], cwd=cwd)
    return proc.pid


def activate_window(hwnd: int) -> bool:
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
        time.sleep(0.15)
    fg_hwnd = user32.GetForegroundWindow()
    if fg_hwnd == hwnd:
        return True

    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    time.sleep(0.08)
    return user32.GetForegroundWindow() == hwnd


def is_foreground(hwnd: int) -> bool:
    """True when `hwnd` currently owns keyboard focus (SendInput goes to it)."""
    return int(user32.GetForegroundWindow()) == int(hwnd)


# --- input language (IME) handling -------------------------------------------------
# A Chinese/Japanese/Korean IME turns letter keys (x = run/cancel, c = menu, z = confirm)
# into a composition and then swallows the arrow keys as candidate navigation, which
# freezes the game and blinds the battle reflex.  Switching the game window's thread to
# the US layout disables the IME for that window only; other windows keep the user's IME.
WM_INPUTLANGCHANGEREQUEST = 0x0050
KLF_ACTIVATE = 0x00000001
KLF_NOTELLACTIVE = 0x00000080
ENGLISH_US_LAYOUT = "00000409"

user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
user32.GetKeyboardLayout.restype = wintypes.HKL
user32.LoadKeyboardLayoutW.argtypes = [wintypes.LPCWSTR, wintypes.UINT]
user32.LoadKeyboardLayoutW.restype = wintypes.HKL
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.PostMessageW.restype = wintypes.BOOL


def get_window_thread_id(hwnd: int) -> int:
    """Thread that owns `hwnd` (GetWindowThreadProcessId returns the thread id, fills the pid)."""
    pid = wintypes.DWORD()
    return int(user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) or 0)


def get_keyboard_layout(hwnd: int) -> int:
    """HKL (input language) currently active for the window's thread."""
    return int(user32.GetKeyboardLayout(get_window_thread_id(hwnd)) or 0)


def set_keyboard_layout(hwnd: int, hkl: int) -> bool:
    """Ask the window's thread to switch its input language to `hkl`."""
    if not hkl:
        return False
    return bool(user32.PostMessageW(hwnd, WM_INPUTLANGCHANGEREQUEST, 0, hkl))


def ensure_english_input(hwnd: int) -> Optional[int]:
    """Make sure no IME is active for `hwnd` (switch its thread to the US layout).

    Returns the previous HKL when a switch was made (pass it to `set_keyboard_layout` to
    restore the user's layout), or None when the window already uses an English layout.
    """
    current = get_keyboard_layout(hwnd)
    if (current & 0x3FF) == 0x09:  # primary language id: English
        return None
    hkl = user32.LoadKeyboardLayoutW(ENGLISH_US_LAYOUT, KLF_ACTIVATE | KLF_NOTELLACTIVE)
    if not hkl or not set_keyboard_layout(hwnd, hkl):
        return None
    return current


class _GdiGrabber:
    """Per-thread cached GDI screen capture into a DIBSection (screen DC + BitBlt).

    PIL's `ImageGrab.grab` costs ~55-65 ms per call regardless of region size; a cached
    screen DC + BitBlt + DIBSection costs ~5 ms for a bullet-box ROI and ~23 ms for a
    1920x1440 client.  The window's own DC must NOT be used: this GameMaker window is
    presented through D3D, so BitBlt from `GetDC(hwnd)` returns a stale surface (verified
    against the real screen: the window DC kept showing the overworld after the game had
    entered a battle).
    """

    def __init__(self) -> None:
        self.w = 0
        self.h = 0
        self.screen_dc = 0
        self.mem_dc = 0
        self.bmp = 0
        self.old = 0
        self.buf: Optional[ctypes.Array] = None

    def _release(self) -> None:
        if self.mem_dc:
            gdi32.SelectObject(self.mem_dc, self.old)
            gdi32.DeleteObject(self.bmp)
            gdi32.DeleteDC(self.mem_dc)
        if self.screen_dc:
            user32.ReleaseDC(None, self.screen_dc)
        self.screen_dc = self.mem_dc = self.bmp = self.old = 0
        self.buf = None
        self.w = self.h = 0

    def _ensure(self, w: int, h: int) -> None:
        if self.buf is not None and self.w == w and self.h == h:
            return
        self._release()
        screen_dc = user32.GetDC(None)
        if not screen_dc:
            raise RuntimeError("GetDC(NULL) failed")
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        bits = ctypes.c_void_p()
        bmp = gdi32.CreateDIBSection(screen_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not bmp or not bits.value:
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)
            raise RuntimeError("CreateDIBSection failed")
        self.screen_dc, self.mem_dc, self.bmp = screen_dc, mem_dc, bmp
        self.w, self.h = w, h
        self.old = gdi32.SelectObject(mem_dc, bmp)
        self.buf = (ctypes.c_ubyte * (w * h * 4)).from_address(bits.value)

    def grab(self, sx: int, sy: int, rw: int, rh: int, w: int, h: int) -> Image.Image:
        """Grab a `rw x rh` screen rectangle at screen coordinates `(sx, sy)`."""
        self._ensure(w, h)
        if not gdi32.BitBlt(self.mem_dc, 0, 0, rw, rh, self.screen_dc, sx, sy, SRCCOPY):
            raise RuntimeError("BitBlt failed")
        # BGRX rows of the top-left rw x rh area of the top-down DIBSection; the source
        # row pitch is the DIB width (w * 4), so pass it as the raw decoder's stride.
        return Image.frombuffer("RGB", (rw, rh), self.buf, "raw", "BGRX", w * 4, 1)


_tls = threading.local()


def _grabber() -> _GdiGrabber:
    grabber = getattr(_tls, "grabber", None)
    if grabber is None:
        grabber = _tls.grabber = _GdiGrabber()
    return grabber


def capture_window_region(
    hwnd: int,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Image.Image, Tuple[int, int]]:
    """Capture a client-area ROI `(x0, y0, x1, y1)` in client pixels (None = whole client).

    Returns `(rgb_image, (x0, y0))` where `(x0, y0)` is the client-space offset of the
    returned image's top-left corner.  The fast path blits from the window's own DC; the
    screen `ImageGrab` and `PrintWindow` remain as fallbacks.
    """
    crect = get_client_screen_rect(hwnd)
    w = crect[2] - crect[0]
    h = crect[3] - crect[1]
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Window client rect is empty: {crect}")

    if roi is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0 = max(0, min(w, int(roi[0])))
        y0 = max(0, min(h, int(roi[1])))
        x1 = max(0, min(w, int(roi[2])))
        y1 = max(0, min(h, int(roi[3])))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise RuntimeError(f"ROI too small after clamping to client {w}x{h}: {(x0, y0, x1, y1)}")

    # Fast path: cached screen DC -> DIBSection (fresh pixels; the window DC is stale for D3D)
    try:
        return _grabber().grab(crect[0] + x0, crect[1] + y0, x1 - x0, y1 - y0, w, h), (x0, y0)
    except Exception:
        pass

    # Fallback: screen ImageGrab on the region
    try:
        img = ImageGrab.grab(bbox=(crect[0] + x0, crect[1] + y0, crect[0] + x1, crect[1] + y1), all_screens=True)
        if img.size[0] > 0 and img.size[1] > 0:
            return img.convert("RGB"), (x0, y0)
    except Exception:
        if roi is not None:
            raise

    # Last resort: PrintWindow with PW_RENDERFULLCONTENT (whole client area only)
    hwnd_dc = user32.GetDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_bmp = gdi32.SelectObject(mem_dc, bmp)
    try:
        ok = user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        if not ok:
            gdi32.BitBlt(mem_dc, 0, 0, w, h, hwnd_dc, 0, 0, SRCCOPY)
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
        return Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).copy(), (0, 0)
    finally:
        gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


def capture_window_client(hwnd: int) -> Image.Image:
    """Capture the whole client area of a window (see `capture_window_region`)."""
    return capture_window_region(hwnd, None)[0]


class KeyboardController:
    """Reliable hardware scan-code keyboard controller for Windows games."""

    def __init__(self) -> None:
        self._held: set[str] = set()

    def _send_key_event(self, key: str, key_up: bool) -> None:
        key = key.lower()
        if key not in KEY_MAP:
            raise ValueError(f"Unsupported key '{key}'. Allowed: {sorted(KEY_MAP.keys())}")
        vk, is_ext = KEY_MAP[key]
        scan = user32.MapVirtualKeyW(vk, 0)
        flags = KEYEVENTF_SCANCODE
        if is_ext:
            flags |= KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= KEYEVENTF_KEYUP

        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.union.ki = KEYBDINPUT(wVk=0, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
        sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            # Fallback to keybd_event with virtual key + scan code
            fb_flags = (KEYEVENTF_KEYUP if key_up else 0) | (KEYEVENTF_EXTENDEDKEY if is_ext else 0)
            user32.keybd_event(vk, scan, fb_flags, 0)

    def key_down(self, key: str) -> None:
        key = key.lower()
        self._send_key_event(key, key_up=False)
        self._held.add(key)

    def key_up(self, key: str) -> None:
        key = key.lower()
        self._send_key_event(key, key_up=True)
        self._held.discard(key)

    def release_all(self) -> None:
        for k in list(self._held):
            try:
                self._send_key_event(k, key_up=True)
            except Exception:
                pass
        self._held.clear()

    def set_held(self, keys: Iterable[str]) -> None:
        """Make the currently held set exactly `keys` (release dropped first, then press new)."""
        want = {k.lower() for k in keys}
        for k in list(self._held - want):
            self.key_up(k)
        for k in sorted(want - self._held):
            self.key_down(k)

    def tap(self, key: str, hold_ms: int = 90) -> None:
        self.key_down(key)
        try:
            time.sleep(max(0.03, hold_ms / 1000.0))
        finally:
            self.key_up(key)

    def hold_combo(self, keys: List[str], duration_ms: int) -> None:
        if not keys:
            time.sleep(max(0.0, duration_ms / 1000.0))
            return
        try:
            for k in keys:
                self.key_down(k)
            time.sleep(max(0.03, duration_ms / 1000.0))
        finally:
            for k in reversed(keys):
                try:
                    self.key_up(k)
                except Exception:
                    pass
