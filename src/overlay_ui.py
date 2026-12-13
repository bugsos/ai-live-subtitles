import ctypes
import ctypes.wintypes
import os
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QSizeGrip,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from audio_capture import LoopbackDevice
from glossary import GlossaryProfile


# Windows extended window styles & global hotkey constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
HOTKEY_LOCK_ID = 0xD201
VK_L = 0x4C
RESIZE_MARGIN = 7


def set_win_click_through(hwnd: int, enable: bool) -> None:
    if os.name != "nt" or not hwnd:
        return
    user32 = ctypes.windll.user32
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    if enable:
        style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
    else:
        style &= ~WS_EX_TRANSPARENT
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)


def make_tray_icon(locked: bool = False) -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    bg = QColor(45, 130, 215) if locked else QColor(215, 48, 39)
    p.setBrush(bg)
    p.setPen(QPen(QColor(255, 220, 120), 3))
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    p.setPen(QColor(255, 255, 255))
    f = QFont("Microsoft YaHei UI", 22, QFont.Weight.Bold)
    p.setFont(f)
    p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "锁" if locked else "译")
    p.end()
    return QIcon(pix)


@dataclass
class CaptionRow:
    line_id: int
    en: str
    zh: str = ""
    is_direct_zh: bool = False


def _draw_stroked_line(
    painter: QPainter,
    x: float,
    baseline_y: float,
    font: QFont,
    text: str,
    fill_color: QColor,
    outline_color: QColor,
    outline_width: float,
) -> None:
    if not text:
        return
    path = QPainterPath()
    path.addText(x, baseline_y, font, text)

    shadow = QPainterPath()
    shadow.addText(x, baseline_y + 1.4, font, text)
    painter.setPen(
        QPen(
            QColor(0, 0, 0, min(140, outline_color.alpha())),
            outline_width + 1.4,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(shadow)

    painter.setPen(
        QPen(
            outline_color,
            outline_width,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill_color)
    painter.drawPath(path)


def _fit_single_line(text: str, fm: QFontMetrics, max_w: int, keep_tail: bool = False) -> str:
    if not text or fm.horizontalAdvance(text) <= max_w:
        return text
    if keep_tail:
        words = text.split(" ")
        kept: List[str] = []
        for w in reversed(words):
            cand = " ".join([w] + kept)
            if fm.horizontalAdvance("… " + cand) <= max_w:
                kept.insert(0, w)
            else:
                break
        if kept:
            return "… " + " ".join(kept)
    return fm.elidedText(text, Qt.TextElideMode.ElideRight, max_w)


class RollingSubtitleCanvas(QWidget):
    """
    Height-adaptive, scrollable rolling bilingual subtitle renderer:
    - Automatically displays as many sentence rows as fit the current window height
    - Smooth vertical scroll + mouse-wheel support to browse full match history
    - Auto-follows newest live sentences at bottom; scrolling up pauses auto-follow cleanly
    - Chinese translations backfill directly into their exact matching line_id
    """

    sig_scroll_changed = Signal(int, int, int, bool)  # (value, max_val, page_step, auto_follow)

    def __init__(
        self,
        font_family: str = "Microsoft YaHei UI",
        en_size: int = 16,
        zh_size: int = 17,
        show_en: bool = True,
        max_history: int = 500,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._font_family = font_family
        self._en_size = en_size
        self._zh_size = zh_size
        self._show_en = show_en

        self._rows: Deque[CaptionRow] = deque(maxlen=max(50, max_history))
        self._live_en: str = ""
        self._placeholder: str = "正在加载本地模型 (Whisper-v3-Turbo + HY-MT1.5-7B)..."
        self._scroll_y: int = 0
        self._max_scroll: int = 0
        self._auto_follow: bool = True
        self._rebuild_fonts()

    def _rebuild_fonts(self) -> None:
        self._f_en = QFont(self._font_family, self._en_size, QFont.Weight.DemiBold)
        self._f_zh = QFont(self._font_family, self._zh_size, QFont.Weight.Bold)
        self._f_live = QFont(self._font_family, max(12, self._en_size - 1), QFont.Weight.Medium)

    def _metrics(self):
        fm_en = QFontMetrics(self._f_en)
        fm_zh = QFontMetrics(self._f_zh)
        fm_live = QFontMetrics(self._f_live)
        en_h = fm_en.height()
        zh_h = fm_zh.height()
        live_h = fm_live.height()
        pair_gap = 2
        row_gap = 10
        row_block_h = (en_h + pair_gap + zh_h) if self._show_en else zh_h
        row_stride = row_block_h + row_gap
        live_area_h = (live_h + 10) if self._show_en else 0
        viewport_h = max(row_block_h, self.height() - live_area_h - 4)
        return fm_en, fm_zh, fm_live, en_h, zh_h, live_h, pair_gap, row_gap, row_block_h, row_stride, live_area_h, viewport_h

    def _row_height(self, row: CaptionRow, en_h: int, zh_h: int, pair_gap: int) -> int:
        if row.is_direct_zh or not self._show_en or not row.en:
            return zh_h
        return en_h + pair_gap + zh_h

    def _sync_scroll_bounds(self) -> None:
        (_, _, _, en_h, zh_h, _, pair_gap, row_gap, _, _, _, viewport_h) = self._metrics()
        n = len(self._rows)
        if n > 0:
            content_h = sum(self._row_height(r, en_h, zh_h, pair_gap) for r in self._rows) + row_gap * (n - 1)
        else:
            content_h = 0
        self._max_scroll = max(0, int(content_h - viewport_h))

        if self._auto_follow:
            self._scroll_y = self._max_scroll
        else:
            self._scroll_y = max(0, min(self._scroll_y, self._max_scroll))
            if self._max_scroll == 0 or self._scroll_y >= self._max_scroll - 2:
                self._auto_follow = True
                self._scroll_y = self._max_scroll

        self.sig_scroll_changed.emit(
            self._scroll_y, self._max_scroll, max(20, int(viewport_h)), self._auto_follow
        )

    def set_scroll_y(self, value: int) -> None:
        clamped = max(0, min(int(value), self._max_scroll))
        self._scroll_y = clamped
        self._auto_follow = (self._max_scroll == 0) or (clamped >= self._max_scroll - 2)
        self.sig_scroll_changed.emit(
            self._scroll_y, self._max_scroll, max(20, int(self._metrics()[-1])), self._auto_follow
        )
        self.update()

    def scroll_to_bottom(self) -> None:
        self._auto_follow = True
        self._sync_scroll_bounds()
        self.update()

    def is_auto_follow(self) -> bool:
        return self._auto_follow

    def max_scroll(self) -> int:
        return self._max_scroll

    def set_font_sizes(self, en_size: int, zh_size: int) -> None:
        self._en_size = en_size
        self._zh_size = zh_size
        self._rebuild_fonts()
        self._sync_scroll_bounds()
        self.update()

    def set_show_en(self, show_en: bool) -> None:
        self._show_en = show_en
        self._sync_scroll_bounds()
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_live_en(self, text: str) -> None:
        self._live_en = text.strip()
        if text:
            self._placeholder = ""
        self.update()

    def add_final_en(self, line_id: int, en_text: str) -> None:
        clean = en_text.strip()
        if not clean:
            return
        self._placeholder = ""
        was_full = len(self._rows) == self._rows.maxlen
        dropped_h = 0
        if was_full and not self._auto_follow:
            (_, _, _, en_h, zh_h, _, pair_gap, row_gap, _, _, _, _) = self._metrics()
            dropped_h = self._row_height(self._rows[0], en_h, zh_h, pair_gap) + row_gap
        self._rows.append(CaptionRow(line_id=line_id, en=clean, zh="", is_direct_zh=False))
        if dropped_h > 0:
            self._scroll_y = max(0, self._scroll_y - dropped_h)
        self._sync_scroll_bounds()
        self.update()

    def add_direct_zh(self, line_id: int, zh_text: str) -> None:
        """Add a direct Mandarin Simplified Chinese row (single-line, no translation needed)."""
        clean = zh_text.strip()
        if not clean:
            return
        self._placeholder = ""
        was_full = len(self._rows) == self._rows.maxlen
        dropped_h = 0
        if was_full and not self._auto_follow:
            (_, _, _, en_h, zh_h, _, pair_gap, row_gap, _, _, _, _) = self._metrics()
            dropped_h = self._row_height(self._rows[0], en_h, zh_h, pair_gap) + row_gap
        self._rows.append(CaptionRow(line_id=line_id, en="", zh=clean, is_direct_zh=True))
        if dropped_h > 0:
            self._scroll_y = max(0, self._scroll_y - dropped_h)
        self._sync_scroll_bounds()
        self.update()

    def set_line_zh(self, line_id: int, zh_text: str) -> None:
        clean = zh_text.strip()
        if not clean:
            return
        for row in reversed(self._rows):
            if row.line_id == line_id:
                row.zh = clean
                self.update()
                return
        if self._rows and not self._rows[-1].zh:
            self._rows[-1].zh = clean
            self.update()

    def clear_all(self) -> None:
        self._rows.clear()
        self._live_en = ""
        self._placeholder = "监听音频中，播放英文直播即可出字幕"
        self._auto_follow = True
        self._sync_scroll_bounds()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_scroll_bounds()

    def wheelEvent(self, event) -> None:
        if self._max_scroll <= 0:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        step = max(28, self._metrics()[9] // 2)
        new_y = self._scroll_y - (step if delta > 0 else -step)
        self.set_scroll_y(new_y)
        event.accept()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        (
            fm_en,
            fm_zh,
            fm_live,
            en_h,
            zh_h,
            live_h,
            pair_gap,
            row_gap,
            row_block_h,
            row_stride,
            live_area_h,
            viewport_h,
        ) = self._metrics()

        pad_x = 12.0
        max_w = max(200, int(self.width() - pad_x * 2))

        def center_x(text: str, fm: QFontMetrics) -> float:
            w = fm.horizontalAdvance(text)
            return max(pad_x, (self.width() - w) / 2.0)

        # Empty / startup placeholder (centered)
        if not self._rows and not self._live_en:
            if self._placeholder:
                msg = _fit_single_line(self._placeholder, fm_zh, max_w)
                by = (self.height() + fm_zh.ascent() - fm_zh.descent()) / 2.0
                _draw_stroked_line(
                    painter,
                    center_x(msg, fm_zh),
                    by,
                    self._f_zh,
                    msg,
                    QColor("#ffe082"),
                    QColor(0, 0, 0, 235),
                    2.5,
                )
            return

        # 1. Draw bottom-pinned live streaming English row (centered, outside scroll clip)
        if self._show_en:
            live_baseline = float(self.height() - 4 - fm_live.descent())
            if self._live_en:
                live_str = _fit_single_line(f"▸ {self._live_en}", fm_live, max_w, keep_tail=True)
                _draw_stroked_line(
                    painter,
                    center_x(live_str, fm_live),
                    live_baseline,
                    self._f_live,
                    live_str,
                    QColor(143, 211, 255, 240),
                    QColor(0, 0, 0, 225),
                    2.1,
                )

        # 2. Draw height-adaptive scrollable history rows inside viewport clip (centered + recency fade)
        n = len(self._rows)
        if n == 0:
            return

        rows_list = list(self._rows)
        heights = [self._row_height(r, en_h, zh_h, pair_gap) for r in rows_list]
        content_h = sum(heights) + row_gap * (n - 1)
        base_top = max(0.0, float(viewport_h - content_h))

        painter.save()
        painter.setClipRect(QRect(0, 0, self.width(), int(viewport_h)))

        y_cursor = base_top - self._scroll_y
        for idx, row in enumerate(rows_list):
            rh = heights[idx]
            y_top = y_cursor
            y_bottom = y_top + rh
            y_cursor = y_bottom + row_gap

            if y_bottom < 0:
                continue
            if y_top > viewport_h:
                break

            dist_from_latest = (n - 1) - idx
            if not self._auto_follow:
                alpha_scale = 0.96
            else:
                if dist_from_latest == 0:
                    alpha_scale = 1.00
                elif dist_from_latest == 1:
                    alpha_scale = 0.90
                elif dist_from_latest == 2:
                    alpha_scale = 0.56
                elif dist_from_latest == 3:
                    alpha_scale = 0.38
                elif dist_from_latest == 4:
                    alpha_scale = 0.25
                else:
                    alpha_scale = max(0.16, 0.25 - 0.04 * (dist_from_latest - 4))

                if y_top < 24 and dist_from_latest >= 2:
                    edge_factor = max(0.35, min(1.0, (y_top + rh * 0.5) / (rh * 0.5 + 24)))
                    alpha_scale *= edge_factor

            if dist_from_latest <= 1 or not self._auto_follow:
                zh_color = QColor(255, 224, 130, int(255 * alpha_scale))
                en_color = QColor(244, 248, 255, int(255 * alpha_scale))
            else:
                zh_color = QColor(235, 215, 165, int(255 * alpha_scale))
                en_color = QColor(210, 222, 238, int(255 * alpha_scale))

            wait_color = QColor(180, 195, 215, int(155 * alpha_scale))
            outline_zh = QColor(0, 0, 0, int(240 * alpha_scale))
            outline_en = QColor(0, 0, 0, int(230 * alpha_scale))

            show_src = self._show_en and (not row.is_direct_zh) and bool(row.en)
            if show_src:
                en_baseline = y_top + fm_en.ascent()
                en_str = _fit_single_line(row.en, fm_en, max_w)
                _draw_stroked_line(
                    painter,
                    center_x(en_str, fm_en),
                    en_baseline,
                    self._f_en,
                    en_str,
                    en_color,
                    outline_en,
                    2.2,
                )
                zh_top = y_top + en_h + pair_gap
            else:
                zh_top = y_top

            zh_baseline = zh_top + fm_zh.ascent()
            if row.zh:
                zh_str = _fit_single_line(row.zh, fm_zh, max_w)
                _draw_stroked_line(
                    painter,
                    center_x(zh_str, fm_zh),
                    zh_baseline,
                    self._f_zh,
                    zh_str,
                    zh_color,
                    outline_zh,
                    2.5,
                )
            else:
                ph = "翻译中…"
                _draw_stroked_line(
                    painter,
                    center_x(ph, fm_live),
                    zh_baseline,
                    self._f_live,
                    ph,
                    wait_color,
                    outline_en,
                    1.8,
                )

        painter.restore()


class UnlockPillWindow(QWidget):
    """Floating '🔓 解锁' pill that appears on hover when subtitles are locked."""

    sig_unlock = Signal()

    def __init__(self):
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(96, 30)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.btn = QPushButton("🔓 解锁", self)
        self.btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn.setStyleSheet(
            "QPushButton {"
            "  background: rgba(20, 26, 38, 225);"
            "  color: #ffffff;"
            "  border: 1px solid rgba(110, 175, 255, 200);"
            "  border-radius: 13px;"
            "  padding: 2px 10px;"
            "  font-family: 'Microsoft YaHei UI';"
            "  font-size: 12px;"
            "  font-weight: 600;"
            "}"
            "QPushButton:hover {"
            "  background: rgba(56, 139, 253, 240);"
            "  border-color: #ffffff;"
            "}"
        )
        self.btn.clicked.connect(self.sig_unlock.emit)
        layout.addWidget(self.btn)


class SubtitleOverlayWindow(QWidget):
    """
    Frameless, always-on-top rolling bilingual subtitle overlay:
    - Drag any edge/corner to resize height -> automatically shows more/fewer sentences
    - Scrollbar + mouse wheel to review match history; auto-follows live captions at bottom
    - One sentence = 1 crisp EN line + paired ZH line directly below via line_id
    - QQ Music-style Lock button + hover Unlock pill + Ctrl+Alt+L global hotkey
    """

    sig_device_changed = Signal(int)
    sig_glossary_changed = Signal(str)
    sig_language_changed = Signal(str)
    sig_pause_toggled = Signal(bool)
    sig_reload_glossary = Signal()
    sig_clear = Signal()
    sig_quit = Signal()

    def __init__(self, ui_cfg: dict, glossary_dir: Path):
        super().__init__()
        self.ui_cfg = ui_cfg
        self.glossary_dir = glossary_dir
        self._idle_bg_opacity = int(ui_cfg.get("idle_bg_opacity", 0))
        self._hover_bg_opacity = int(ui_cfg.get("bg_opacity", 195))
        self._en_size = int(ui_cfg.get("en_font_size", 16))
        self._zh_size = int(ui_cfg.get("zh_font_size", 17))
        self._font_family = str(ui_cfg.get("font_family", "Microsoft YaHei UI"))
        self._show_en = bool(ui_cfg.get("show_en", True))
        self._max_history = int(ui_cfg.get("max_history_items", 500))

        self._last_asr_ms: float = 0.0
        self._last_mt_ms: float = 0.0
        self._paused = False
        self._locked = False
        self._hovered = False
        self._drag_pos: Optional[QPoint] = None
        self._devices: List[LoopbackDevice] = []
        self._glossaries: List[GlossaryProfile] = []
        self._active_glossary: str = ""
        self._active_lang: str = "auto"
        self._updating_devices = False
        self._updating_glossaries = False
        self._updating_lang = False
        self._updating_scrollbar = False
        self._hotkey_registered = False

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(450)
        self._hide_timer.timeout.connect(self._apply_chrome_visibility)

        self._unlock_pill = UnlockPillWindow()
        self._unlock_pill.sig_unlock.connect(lambda: self.set_locked(False, notify=False))
        self._lock_cooldown_ticks = 0
        self._pill_grace_ticks = 0
        self._lock_hover_timer = QTimer(self)
        self._lock_hover_timer.setInterval(80)
        self._lock_hover_timer.timeout.connect(self._poll_locked_hover)

        self._init_window()
        self._build_ui()
        self._init_tray()
        self._register_global_hotkey()

        if ui_cfg.get("click_through_default", False):
            QTimer.singleShot(300, lambda: self.set_locked(True, notify=False))
        else:
            self._hovered = True
            self._apply_chrome_visibility()

    def _init_window(self) -> None:
        self.setWindowTitle("AI 实时双语字幕")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumSize(720, 145)

        w = int(self.ui_cfg.get("window_width", 1200))
        h = int(self.ui_cfg.get("window_height", 220))
        self.resize(w, h)

        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            px = self.ui_cfg.get("pos_x")
            py = self.ui_cfg.get("pos_y")
            if px is None:
                px = geo.x() + (geo.width() - w) // 2
            if py is None:
                py = geo.y() + geo.height() - h - 42
            self.move(int(px), int(py))

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 8, 12, 6)
        root_layout.setSpacing(4)

        # Top control bar (retains vertical space when hidden so subtitles never jump)
        self.toolbar = QWidget(self)
        sp_tb = self.toolbar.sizePolicy()
        sp_tb.setRetainSizeWhenHidden(True)
        self.toolbar.setSizePolicy(sp_tb)

        tb_layout = QHBoxLayout(self.toolbar)
        tb_layout.setContentsMargins(0, 0, 0, 2)
        tb_layout.setSpacing(6)

        self.lbl_status = QLabel("● 初始化中...", self)
        self.lbl_status.setStyleSheet("color: #f6c453; font-size: 12px; font-weight: 600;")

        self.vu_bar = QProgressBar(self)
        self.vu_bar.setRange(0, 100)
        self.vu_bar.setValue(0)
        self.vu_bar.setTextVisible(False)
        self.vu_bar.setFixedSize(58, 8)
        self.vu_bar.setStyleSheet(
            "QProgressBar { background: rgba(255,255,255,28); border-radius: 4px; border: none; }"
            "QProgressBar::chunk { background: #3ddc84; border-radius: 4px; }"
        )

        self.cmb_device = QComboBox(self)
        self.cmb_device.setMaximumWidth(180)
        self.cmb_device.setToolTip("选择系统音频内录设备")
        combo_style = (
            "QComboBox { background: rgba(255,255,255,22); color: #e8eaed; border: 1px solid rgba(255,255,255,35);"
            " border-radius: 5px; padding: 2px 6px; font-size: 11px; }"
            "QComboBox QAbstractItemView { background: #1e2128; color: #f1f3f4; selection-background-color: #3a4a63; }"
        )
        self.cmb_device.setStyleSheet(combo_style)
        self.cmb_device.currentIndexChanged.connect(self._on_device_selected)

        self.cmb_glossary = QComboBox(self)
        self.cmb_glossary.setMaximumWidth(155)
        self.cmb_glossary.setToolTip("切换翻译词典：选择「通用翻译」或特定领域场景词典")
        self.cmb_glossary.setStyleSheet(combo_style)
        self.cmb_glossary.currentIndexChanged.connect(self._on_glossary_selected)

        self._lang_options = [
            ("auto", "语种:自动"),
            ("en", "语种:英语"),
            ("yue", "语种:粤语"),
            ("ja", "语种:日语"),
            ("ko", "语种:韩语"),
            ("zh", "语种:普通话"),
        ]
        self.cmb_lang = QComboBox(self)
        self.cmb_lang.setMaximumWidth(100)
        self.cmb_lang.setToolTip("自动识别（粤语/日语/英语等自动翻译，普通话直出简体中文），也可手动锁定源语种")
        self.cmb_lang.setStyleSheet(combo_style)
        for code, label in self._lang_options:
            self.cmb_lang.addItem(label, code)
        self.cmb_lang.currentIndexChanged.connect(self._on_lang_selected)

        self.lbl_latency = QLabel("ASR --ms | MT --ms", self)
        self.lbl_latency.setStyleSheet("color: rgba(220,230,245,175); font-size: 11px;")

        btn_style = (
            "QPushButton { background: rgba(255,255,255,20); color: #f1f3f4; border: 1px solid rgba(255,255,255,32);"
            " border-radius: 5px; padding: 2px 8px; font-size: 11px; }"
            "QPushButton:hover { background: rgba(255,255,255,44); }"
        )

        self.btn_back_live = QPushButton("↓ 回最新", self)
        self.btn_back_live.setToolTip("当前正在翻看历史记录，点击回到实时最新字幕")
        self.btn_back_live.setStyleSheet(
            "QPushButton { background: rgba(255, 193, 7, 195); color: #111; border: none;"
            " border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 700; }"
            "QPushButton:hover { background: rgba(255, 213, 79, 235); }"
        )
        self.btn_back_live.clicked.connect(self._jump_to_live)
        self.btn_back_live.setVisible(False)

        self.btn_pause = QPushButton("暂停", self)
        self.btn_pause.setStyleSheet(btn_style)
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.btn_en_toggle = QPushButton("双语" if self._show_en else "纯中文", self)
        self.btn_en_toggle.setToolTip("切换显示「中英双语」或「纯中文」")
        self.btn_en_toggle.setStyleSheet(btn_style)
        self.btn_en_toggle.clicked.connect(self._toggle_show_en)

        self.btn_glossary = QPushButton("刷新词典", self)
        self.btn_glossary.setToolTip("修改或新增 glossary 目录下的 JSON 词典后点击刷新")
        self.btn_glossary.setStyleSheet(btn_style)
        self.btn_glossary.clicked.connect(self.sig_reload_glossary.emit)

        self.btn_font_down = QPushButton("A-", self)
        self.btn_font_down.setStyleSheet(btn_style)
        self.btn_font_down.clicked.connect(lambda: self._adjust_font(-1))

        self.btn_font_up = QPushButton("A+", self)
        self.btn_font_up.setStyleSheet(btn_style)
        self.btn_font_up.clicked.connect(lambda: self._adjust_font(1))

        self.btn_bg = QPushButton(self._bg_button_text(), self)
        self.btn_bg.setToolTip("切换锁定/无悬停时的字幕底色（纯透明 / 浅黑底 / 深黑底）")
        self.btn_bg.setStyleSheet(btn_style)
        self.btn_bg.clicked.connect(self._cycle_idle_bg)

        self.btn_lock = QPushButton("🔒 锁定", self)
        self.btn_lock.setToolTip("隐藏操作条并锁定字幕；鼠标移到字幕上会浮现「🔓 解锁」按钮，也可按 Ctrl+Alt+L 解锁")
        self.btn_lock.setStyleSheet(
            "QPushButton { background: rgba(56, 139, 253, 175); color: #fff; border: 1px solid rgba(140,195,255,140);"
            " border-radius: 5px; padding: 2px 9px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background: rgba(76, 159, 255, 225); }"
        )
        self.btn_lock.clicked.connect(lambda: self.set_locked(True, notify=True))

        self.btn_clear = QPushButton("清屏", self)
        self.btn_clear.setStyleSheet(btn_style)
        self.btn_clear.clicked.connect(self._on_clear_clicked)

        self.btn_quit = QPushButton("退出", self)
        self.btn_quit.setStyleSheet(
            "QPushButton { background: rgba(215,48,39,155); color: #fff; border: none;"
            " border-radius: 5px; padding: 2px 8px; font-size: 11px; }"
            "QPushButton:hover { background: rgba(235,68,59,225); }"
        )
        self.btn_quit.clicked.connect(self.sig_quit.emit)

        tb_layout.addWidget(self.lbl_status)
        tb_layout.addWidget(self.vu_bar)
        tb_layout.addWidget(self.cmb_device)
        tb_layout.addWidget(self.cmb_lang)
        tb_layout.addWidget(self.cmb_glossary)
        tb_layout.addStretch(1)
        tb_layout.addWidget(self.btn_back_live)
        tb_layout.addWidget(self.lbl_latency)
        tb_layout.addWidget(self.btn_pause)
        tb_layout.addWidget(self.btn_en_toggle)
        tb_layout.addWidget(self.btn_glossary)
        tb_layout.addWidget(self.btn_font_down)
        tb_layout.addWidget(self.btn_font_up)
        tb_layout.addWidget(self.btn_bg)
        tb_layout.addWidget(self.btn_lock)
        tb_layout.addWidget(self.btn_clear)
        tb_layout.addWidget(self.btn_quit)

        root_layout.addWidget(self.toolbar)

        # Center area: height-adaptive rolling canvas + sleek history scrollbar
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(4)

        self.canvas = RollingSubtitleCanvas(
            font_family=self._font_family,
            en_size=self._en_size,
            zh_size=self._zh_size,
            show_en=self._show_en,
            max_history=self._max_history,
            parent=self,
        )
        self.canvas.setMouseTracking(True)
        self.canvas.sig_scroll_changed.connect(self._on_canvas_scroll_changed)

        self.scrollbar = QScrollBar(Qt.Orientation.Vertical, self)
        self.scrollbar.setFixedWidth(10)
        self.scrollbar.setRange(0, 0)
        sp_sb = self.scrollbar.sizePolicy()
        sp_sb.setRetainSizeWhenHidden(True)
        self.scrollbar.setSizePolicy(sp_sb)
        self.scrollbar.setStyleSheet(
            "QScrollBar:vertical {"
            "  background: rgba(255, 255, 255, 16);"
            "  width: 10px;"
            "  border-radius: 5px;"
            "  margin: 2px 0 24px 0;"
            "}"
            "QScrollBar::handle:vertical {"
            "  background: rgba(210, 225, 245, 130);"
            "  min-height: 24px;"
            "  border-radius: 5px;"
            "}"
            "QScrollBar::handle:vertical:hover {"
            "  background: rgba(255, 224, 130, 220);"
            "}"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {"
            "  height: 0px;"
            "}"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {"
            "  background: none;"
            "}"
        )
        self.scrollbar.valueChanged.connect(self._on_scrollbar_moved)
        self.scrollbar.setVisible(False)

        body_row.addWidget(self.canvas, 1)
        body_row.addWidget(self.scrollbar)
        root_layout.addLayout(body_row, 1)

        # Bottom-right resize grip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch(1)
        self.size_grip = QSizeGrip(self)
        self.size_grip.setFixedSize(14, 14)
        sp_grip = self.size_grip.sizePolicy()
        sp_grip.setRetainSizeWhenHidden(True)
        self.size_grip.setSizePolicy(sp_grip)
        grip_row.addWidget(self.size_grip)
        root_layout.addLayout(grip_row)

    def _init_tray(self) -> None:
        self.tray = QSystemTrayIcon(make_tray_icon(False), self)
        self.tray.setToolTip("AI 实时双语字幕（Ctrl+Alt+L 锁定/解锁）")
        menu = QMenu()

        self.act_lock = QAction("🔒 锁定字幕 (Ctrl+Alt+L)", self)
        self.act_lock.setCheckable(True)
        self.act_lock.toggled.connect(lambda checked: self.set_locked(checked, notify=False))
        menu.addAction(self.act_lock)

        self.act_show_en = QAction("显示英文原文（中英双语）", self)
        self.act_show_en.setCheckable(True)
        self.act_show_en.setChecked(self._show_en)
        self.act_show_en.toggled.connect(self._set_show_en)
        menu.addAction(self.act_show_en)

        self.act_pause = QAction("暂停识别", self)
        self.act_pause.setCheckable(True)
        self.act_pause.toggled.connect(self._set_paused_from_tray)
        menu.addAction(self.act_pause)

        menu.addSeparator()
        self.glossary_menu = menu.addMenu("📚 切换场景词典")

        act_open_gdir = QAction("打开词典目录 (glossary)", self)
        act_open_gdir.triggered.connect(self._open_glossary_dir)
        menu.addAction(act_open_gdir)

        act_reload = QAction("刷新词典列表", self)
        act_reload.triggered.connect(self.sig_reload_glossary.emit)
        menu.addAction(act_reload)

        act_clear = QAction("清空字幕", self)
        act_clear.triggered.connect(self._on_clear_clicked)
        menu.addAction(act_clear)

        menu.addSeparator()
        act_quit = QAction("退出程序", self)
        act_quit.triggered.connect(self.sig_quit.emit)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _register_global_hotkey(self) -> None:
        if os.name != "nt":
            return
        try:
            hwnd = int(self.winId())
            ok = ctypes.windll.user32.RegisterHotKey(
                hwnd, HOTKEY_LOCK_ID, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_L
            )
            self._hotkey_registered = bool(ok)
        except Exception:
            self._hotkey_registered = False

    def _unregister_global_hotkey(self) -> None:
        if os.name == "nt" and self._hotkey_registered:
            try:
                ctypes.windll.user32.UnregisterHotKey(int(self.winId()), HOTKEY_LOCK_ID)
            except Exception:
                pass
            self._hotkey_registered = False

    def nativeEvent(self, eventType, message):
        if os.name == "nt" and eventType == b"windows_generic_MSG":
            try:
                msg = ctypes.wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_LOCK_ID:
                    self.set_locked(not self._locked, notify=False)
                    return True, 0
            except Exception:
                pass
        return super().nativeEvent(eventType, message)

    def _on_tray_activated(self, reason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            if self._locked:
                self.set_locked(False, notify=False)
            else:
                self._hovered = True
                self._apply_chrome_visibility()
                self.raise_()

    def _open_glossary_dir(self) -> None:
        if self.glossary_dir.exists():
            try:
                os.startfile(str(self.glossary_dir))
            except Exception:
                subprocess.Popen(["explorer.exe", str(self.glossary_dir)])

    def _adjust_font(self, delta: int) -> None:
        self._en_size = max(12, min(28, self._en_size + delta))
        self._zh_size = max(13, min(30, self._zh_size + delta))
        self.canvas.set_font_sizes(self._en_size, self._zh_size)

    def _bg_button_text(self) -> str:
        if self._idle_bg_opacity <= 0:
            return "底色:纯透"
        if self._idle_bg_opacity < 140:
            return "底色:浅黑"
        return "底色:深黑"

    def _cycle_idle_bg(self) -> None:
        levels = [0, 110, 185]
        nxt = levels[0]
        for idx, lv in enumerate(levels):
            if self._idle_bg_opacity <= lv + 10:
                nxt = levels[(idx + 1) % len(levels)]
                break
        self._idle_bg_opacity = nxt
        self.btn_bg.setText(self._bg_button_text())
        self.update()

    def _toggle_show_en(self) -> None:
        self._set_show_en(not self._show_en)

    def _set_show_en(self, show: bool) -> None:
        self._show_en = show
        self.canvas.set_show_en(show)
        self.btn_en_toggle.setText("双语" if show else "纯中文")
        if self.act_show_en.isChecked() != show:
            self.act_show_en.blockSignals(True)
            self.act_show_en.setChecked(show)
            self.act_show_en.blockSignals(False)

    @Slot(int, int, int, bool)
    def _on_canvas_scroll_changed(self, value: int, max_val: int, page_step: int, auto_follow: bool) -> None:
        self._updating_scrollbar = True
        self.scrollbar.setRange(0, max_val)
        self.scrollbar.setPageStep(page_step)
        self.scrollbar.setValue(value)
        self._updating_scrollbar = False
        self.btn_back_live.setVisible(not auto_follow)
        self._update_scrollbar_visibility()

    def _on_scrollbar_moved(self, value: int) -> None:
        if self._updating_scrollbar:
            return
        self.canvas.set_scroll_y(value)

    def _jump_to_live(self) -> None:
        self.canvas.scroll_to_bottom()

    def _update_scrollbar_visibility(self) -> None:
        has_overflow = self.canvas.max_scroll() > 0
        reading_history = not self.canvas.is_auto_follow()
        show_sb = (not self._locked) and has_overflow and (self._hovered or reading_history)
        self.scrollbar.setVisible(show_sb)

    def _apply_chrome_visibility(self) -> None:
        if not self._locked and (
            self.cmb_device.view().isVisible()
            or self.cmb_glossary.view().isVisible()
            or self.cmb_lang.view().isVisible()
        ):
            return
        reading_history = not self.canvas.is_auto_follow()
        show_chrome = (not self._locked) and (self._hovered or reading_history)
        self.toolbar.setVisible(show_chrome)
        self.size_grip.setVisible(show_chrome)
        self._update_scrollbar_visibility()
        self.update()

    def _position_unlock_pill(self) -> None:
        geo = self.frameGeometry()
        px = geo.x() + (geo.width() - self._unlock_pill.width()) // 2
        py = max(4, geo.y() + 2)
        self._unlock_pill.move(px, py)

    def _poll_locked_hover(self) -> None:
        if not self._locked:
            self._unlock_pill.hide()
            self._lock_hover_timer.stop()
            return

        if self._lock_cooldown_ticks > 0:
            self._lock_cooldown_ticks -= 1
            return

        pos = QCursor.pos()
        in_sub = self.frameGeometry().contains(pos)
        in_pill = self._unlock_pill.isVisible() and self._unlock_pill.frameGeometry().contains(pos)

        if in_sub or in_pill:
            self._pill_grace_ticks = 4
            if not self._unlock_pill.isVisible():
                self._position_unlock_pill()
                self._unlock_pill.show()
                self._unlock_pill.raise_()
        else:
            if self._unlock_pill.isVisible():
                if self._pill_grace_ticks > 0:
                    self._pill_grace_ticks -= 1
                else:
                    self._unlock_pill.hide()

    def set_locked(self, enable: bool, notify: bool = False) -> None:
        if enable == self._locked:
            return
        self._locked = enable
        set_win_click_through(int(self.winId()), enable)
        self.tray.setIcon(make_tray_icon(enable))
        self.tray.setToolTip(
            "AI 实时双语字幕【已锁定】鼠标移到字幕处点「🔓 解锁」或按 Ctrl+Alt+L"
            if enable
            else "AI 实时双语字幕（Ctrl+Alt+L 锁定/解锁）"
        )
        if enable:
            # Snap back to latest live sentences when locking
            self.canvas.scroll_to_bottom()
            self._hovered = False
            self._unlock_pill.hide()
            self._lock_cooldown_ticks = 7
            self._pill_grace_ticks = 0
            self._lock_hover_timer.start()
        else:
            self._lock_hover_timer.stop()
            self._unlock_pill.hide()
            self._hovered = True

        self._apply_chrome_visibility()

        if self.act_lock.isChecked() != enable:
            self.act_lock.blockSignals(True)
            self.act_lock.setChecked(enable)
            self.act_lock.blockSignals(False)

        if enable and notify:
            self.tray.showMessage(
                "字幕已锁定",
                "鼠标移回字幕区域会自动浮现「🔓 解锁」按钮（也可按 Ctrl+Alt+L 随时解锁）。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self.btn_pause.setText("继续" if self._paused else "暂停")
        self.act_pause.blockSignals(True)
        self.act_pause.setChecked(self._paused)
        self.act_pause.blockSignals(False)
        self.sig_pause_toggled.emit(self._paused)

    def _set_paused_from_tray(self, checked: bool) -> None:
        if checked != self._paused:
            self._toggle_pause()

    def _on_clear_clicked(self) -> None:
        self.canvas.clear_all()
        self.sig_clear.emit()

    def _on_device_selected(self, idx: int) -> None:
        if self._updating_devices or idx < 0 or idx >= len(self._devices):
            return
        self.sig_device_changed.emit(self._devices[idx].index)

    def _on_glossary_selected(self, idx: int) -> None:
        if self._updating_glossaries or idx < 0 or idx >= len(self._glossaries):
            return
        prof = self._glossaries[idx]
        if prof.filename == self._active_glossary:
            return
        self._active_glossary = prof.filename
        self._sync_tray_glossary_checks()
        self.sig_glossary_changed.emit(prof.filename)

    def _select_glossary_from_tray(self, filename: str) -> None:
        for i, p in enumerate(self._glossaries):
            if p.filename == filename:
                self.cmb_glossary.setCurrentIndex(i)
                break

    def _sync_tray_glossary_checks(self) -> None:
        for act in self.glossary_menu.actions():
            fname = act.data()
            if fname is not None:
                act.blockSignals(True)
                act.setChecked(fname == self._active_glossary)
                act.blockSignals(False)

    @Slot(list, str)
    def set_glossaries(self, profiles: List[GlossaryProfile], active_filename: str) -> None:
        self._updating_glossaries = True
        self._glossaries = profiles
        self._active_glossary = active_filename
        self.cmb_glossary.clear()
        self.glossary_menu.clear()

        select_row = 0
        for i, p in enumerate(profiles):
            label = f"{p.name} ({p.term_count}词)" if p.term_count > 0 else p.name
            self.cmb_glossary.addItem(label)
            if p.description:
                self.cmb_glossary.setItemData(i, p.description, Qt.ItemDataRole.ToolTipRole)
            if p.filename == active_filename:
                select_row = i

            act = QAction(label, self)
            act.setCheckable(True)
            act.setChecked(p.filename == active_filename)
            act.setData(p.filename)
            act.triggered.connect(lambda _chk=False, fn=p.filename: self._select_glossary_from_tray(fn))
            self.glossary_menu.addAction(act)

        if profiles:
            self.cmb_glossary.setCurrentIndex(select_row)
        self._updating_glossaries = False

    @Slot(list, int)
    def set_devices(self, devices: List[LoopbackDevice], active_index: int) -> None:
        self._updating_devices = True
        self._devices = devices
        self.cmb_device.clear()
        select_row = 0
        for i, d in enumerate(devices):
            tag = " [默认]" if d.is_default else ""
            self.cmb_device.addItem(f"{d.name}{tag}")
            if d.index == active_index:
                select_row = i
        if devices:
            self.cmb_device.setCurrentIndex(select_row)
        self._updating_devices = False

    @Slot(str, str)
    def set_status(self, text: str, color: str = "#3ddc84") -> None:
        self.lbl_status.setText(f"● {text}")
        self.lbl_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        if text.startswith("运行中"):
            self.canvas.set_placeholder("监听音频中，播放英文直播即可出字幕")

    @Slot(float)
    def set_audio_level(self, rms: float) -> None:
        val = int(min(100, max(0, (rms ** 0.55) * 220)))
        self.vu_bar.setValue(val)

    def _update_latency_label(self) -> None:
        asr_s = f"{self._last_asr_ms:.0f}ms" if self._last_asr_ms > 0 else "--"
        mt_s = f"{self._last_mt_ms:.0f}ms" if self._last_mt_ms > 0 else "--"
        self.lbl_latency.setText(f"ASR {asr_s} | MT {mt_s}")

    @Slot(str, float)
    def on_live_en(self, en_text: str, asr_ms: float) -> None:
        if asr_ms > 0:
            self._last_asr_ms = asr_ms
            self._update_latency_label()
        self.canvas.set_live_en(en_text)

    def _on_lang_selected(self, idx: int) -> None:
        if self._updating_lang or idx < 0 or idx >= len(self._lang_options):
            return
        code = self._lang_options[idx][0]
        if code == self._active_lang:
            return
        self._active_lang = code
        self.sig_language_changed.emit(code)

    @Slot(str)
    def set_language(self, lang_code: str) -> None:
        self._updating_lang = True
        self._active_lang = lang_code or "auto"
        for i, (code, _) in enumerate(self._lang_options):
            if code == self._active_lang:
                self.cmb_lang.setCurrentIndex(i)
                break
        self._updating_lang = False

    @Slot(int, str, float)
    def on_line_final_en(self, line_id: int, en_text: str, asr_ms: float) -> None:
        if asr_ms > 0:
            self._last_asr_ms = asr_ms
            self._update_latency_label()
        self.canvas.add_final_en(line_id, en_text)

    @Slot(int, str, float)
    def on_line_direct_zh(self, line_id: int, zh_text: str, asr_ms: float) -> None:
        if asr_ms > 0:
            self._last_asr_ms = asr_ms
            self._update_latency_label()
        self.canvas.add_direct_zh(line_id, zh_text)

    @Slot(int, str, float)
    def on_line_zh(self, line_id: int, zh_text: str, mt_ms: float) -> None:
        if mt_ms > 0:
            self._last_mt_ms = mt_ms
            self._update_latency_label()
        self.canvas.set_line_zh(line_id, zh_text)

    def _edge_at(self, pos: QPoint) -> Qt.Edge:
        edges = Qt.Edge(0)
        if pos.x() <= RESIZE_MARGIN:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - RESIZE_MARGIN:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= RESIZE_MARGIN:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - RESIZE_MARGIN:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _update_cursor_for_edge(self, edges: Qt.Edge) -> None:
        if edges in (
            Qt.Edge.TopEdge | Qt.Edge.LeftEdge,
            Qt.Edge.BottomEdge | Qt.Edge.RightEdge,
        ):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif edges in (
            Qt.Edge.TopEdge | Qt.Edge.RightEdge,
            Qt.Edge.BottomEdge | Qt.Edge.LeftEdge,
        ):
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.unsetCursor()

    def enterEvent(self, event) -> None:
        if not self._locked:
            self._hide_timer.stop()
            self._hovered = True
            self._apply_chrome_visibility()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._locked:
            self.unsetCursor()
            self._hovered = False
            self._hide_timer.start()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        reading_history = not self.canvas.is_auto_follow()
        show_chrome = (not self._locked) and (self._hovered or reading_history)
        alpha = self._hover_bg_opacity if show_chrome else self._idle_bg_opacity
        if alpha <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        rect = self.rect().adjusted(2, 2, -2, -2)
        path.addRoundedRect(rect, 14, 14)
        painter.fillPath(path, QColor(12, 16, 24, alpha))
        if show_chrome:
            painter.setPen(QPen(QColor(255, 255, 255, 45), 1))
            painter.drawPath(path)

    def mousePressEvent(self, event) -> None:
        if not self._locked and event.button() == Qt.MouseButton.LeftButton:
            edges = self._edge_at(event.position().toPoint())
            if edges and self.windowHandle() is not None:
                self.windowHandle().startSystemResize(edges)
                event.accept()
                return
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._locked:
            return
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        self._update_cursor_for_edge(self._edge_at(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None
        event.accept()

    def closeEvent(self, event) -> None:
        self._lock_hover_timer.stop()
        self._unlock_pill.close()
        self._unregister_global_hotkey()
        super().closeEvent(event)
