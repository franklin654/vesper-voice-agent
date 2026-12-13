"""PySide6 tray icon and frameless listening/prompt/candidates overlay (ADR 0002).

Layer:
    Clients / Desktop UI. Hosts `Popup` (frameless, translucent,
    `WindowDoesNotAcceptFocus` widget titled `"Vesper Popup"`) and
    `VesperOverlayClient` (`QSystemTrayIcon` + `QWebSocket` client speaking
    Vesper's local `/ws` protocol).

Boundaries:
    - Pure thin client; never imports daemon, audio, router, or handler
      internals.
    - Docs builds use static analysis only (`allow_inspection: false`) so
      `PySide6` is never imported when building documentation.

Feature flags:
    - None (`--notify` CLI flag switches display to replaceable
      `notify-send` notifications).

Concurrency:
    - Single Qt GUI event loop (`QApplication`); `QWebSocket` and `QTimer`
      handle async I/O and reconnects (`RECONNECT_MS = 1500` ms) without
      extra threads.

Invariants:
    - Window title `"Vesper Popup"` matches the KWin Window Rule documented
      in ADR 0002 and `docs/setup.md`.
    - `ANSWER_LINGER_MS = 4000` ms auto-hides completed answers.

Failure modes:
    - Missing token file or dropped WebSocket schedules a reconnect timer
      and greys out the tray dot icon (`STATE_COLORS["disconnected"]`).

Side effects:
    - Renders Qt overlay and StatusNotifier tray icon, opens `/ws` to
      `127.0.0.1:8765`, and tray menu actions can launch `vesper-tui` or
      restart `vesperd.service`.

References:
    - ADR 0002 (Listening Popup Mechanism), Phase 2 Guide v2.0.6 (§7).
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWebSockets import QWebSocket
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ...config import load_config
from ...protocol import PROTOCOL_VERSION

STATE_COLORS = {
    "IDLE": "#4ade80",  # green
    "LISTENING": "#38bdf8",  # cyan
    "THINKING": "#facc15",  # amber
    "AWAITING_REPLY": "#c084fc",  # purple
    "COMMAND_SESSION": "#22d3ee",  # teal
    "CONVERSATION": "#60a5fa",  # blue
    "disconnected": "#9ca3af",  # gray
}
NOTIFY_REPLACE_ID = "987654"
ANSWER_LINGER_MS = 4000
RECONNECT_MS = 1500


def make_dot_icon(color_hex: str) -> QIcon:
    """Render a 32x32 anti-aliased coloured status dot `QIcon` for the system tray."""
    pix = QPixmap(32, 32)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor(color_hex))
    painter.setPen(QPen(QColor("#0f172a"), 2))
    painter.drawEllipse(4, 4, 24, 24)
    painter.end()
    return QIcon(pix)


class Popup(QWidget):
    """Frameless, non-focusing listening, thinking, candidates & confirmation overlay."""

    def __init__(self) -> None:
        """Initialise the frameless, translucent, non-focus-stealing `"Vesper Popup"` widget."""
        super().__init__()
        self.setObjectName("vesper-popup")
        self.setWindowTitle("Vesper Popup")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.badge = QLabel("Vesper")
        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setMaximumWidth(540)

        self.actions_box = QWidget(self)
        self.actions_layout = QVBoxLayout(self.actions_box)
        self.actions_layout.setContentsMargins(0, 6, 0, 0)
        self.actions_layout.setSpacing(4)
        self.actions_box.setVisible(False)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setMaximumWidth(540)
        self.status_label.setVisible(False)

        self.container = QWidget(self)
        inner = QVBoxLayout(self.container)
        inner.setContentsMargins(18, 12, 18, 14)
        inner.setSpacing(4)
        inner.addWidget(self.badge)
        inner.addWidget(self.label)
        inner.addWidget(self.actions_box)
        inner.addWidget(self.status_label)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.container)
        self._apply_style("#38bdf8")

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def _apply_style(self, accent: str) -> None:
        self.container.setStyleSheet(
            f"background: rgba(15, 23, 42, 235); border-radius: 14px; "
            f"border-left: 5px solid {accent};"
        )
        self.badge.setStyleSheet(
            f"color: {accent}; font-size: 12px; font-weight: 700; "
            "background: transparent; border: none;"
        )
        self.label.setStyleSheet(
            "color: #f8fafc; font-size: 16px; background: transparent; border: none;"
        )
        self.status_label.setStyleSheet(
            "color: #94a3b8; font-size: 13px; background: transparent; border: none; "
            "padding-top: 4px;"
        )

    def _clear_status(self) -> None:
        self.status_label.setText("")
        self.status_label.setVisible(False)

    def set_live_transcript(self, text: str, *, final: bool = False) -> None:
        """Render a live transcript subtitle below active prompt buttons without clearing them."""
        cleaned = text.strip()
        if not cleaned:
            return
        prefix = "Heard: " if final else "Listening: "
        self.status_label.setText(f"{prefix}{cleaned}")
        self.status_label.setVisible(True)
        self._reposition()

    def _clear_actions(self) -> None:
        while self.actions_layout.count():
            item = self.actions_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.actions_box.setVisible(False)
        self._clear_status()

    def _reposition(self) -> None:
        self.adjustSize()
        screen = self.screen()
        if screen is not None:
            geom = screen.availableGeometry()
            self.move(geom.center().x() - self.width() // 2, geom.top() + 60)

    def show_text(
        self,
        title: str,
        text: str,
        *,
        accent: str = "#38bdf8",
        linger_ms: int | None = None,
    ) -> float:
        """Show a status badge and caption text, returning render latency in milliseconds."""
        t0 = time.perf_counter()
        self._hide_timer.stop()
        self._clear_actions()
        self._apply_style(accent)
        self.badge.setText(title)
        self.label.setText(text)
        self.label.setVisible(bool(text))
        self._reposition()
        self.show()
        if linger_ms is not None:
            self._hide_timer.start(linger_ms)
        return (time.perf_counter() - t0) * 1000

    def show_candidates(
        self,
        title: str,
        prompt_text: str,
        items: list[dict[str, Any]],
        on_pick: Callable[[int, str], None],
    ) -> None:
        """Display up to 8 clickable numbered candidate buttons for disambiguation."""
        self._hide_timer.stop()
        self._clear_actions()
        self._apply_style(STATE_COLORS["AWAITING_REPLY"])
        self.badge.setText(title)
        self.label.setText(prompt_text)
        self.label.setVisible(bool(prompt_text))

        btn_style = (
            "QPushButton { color: #f8fafc; background: rgba(30, 41, 59, 220); "
            "border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; "
            "text-align: left; font-size: 14px; } "
            "QPushButton:hover { background: rgba(56, 189, 248, 80); }"
        )
        for i, item in enumerate(items[:8], 1):
            n = int(item.get("n", i))
            item_id = str(item.get("id", ""))
            label = str(item.get("label", item_id))
            btn = QPushButton(f"{n}. {label}", self.actions_box)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setStyleSheet(btn_style)
            btn.clicked.connect(
                lambda _checked=False, idx=n, eid=item_id: on_pick(idx, eid)
            )
            self.actions_layout.addWidget(btn)
        self.actions_box.setVisible(bool(items))
        self._reposition()
        self.show()

    def show_confirm(
        self,
        title: str,
        text: str,
        on_answer: Callable[[bool], None],
    ) -> None:
        """Display a Yes / No confirmation overlay invoking `on_answer(bool)`."""
        self._hide_timer.stop()
        self._clear_actions()
        self._apply_style(STATE_COLORS["AWAITING_REPLY"])
        self.badge.setText(title)
        self.label.setText(text)
        self.label.setVisible(bool(text))

        row = QWidget(self.actions_box)
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)

        yes_btn = QPushButton("Yes", row)
        yes_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        yes_btn.setStyleSheet(
            "QPushButton { color: #0f172a; background: #4ade80; border: none; "
            "border-radius: 6px; padding: 6px 16px; font-weight: 700; }"
        )
        yes_btn.clicked.connect(lambda _checked=False: on_answer(True))

        no_btn = QPushButton("No", row)
        no_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        no_btn.setStyleSheet(
            "QPushButton { color: #f8fafc; background: #475569; border: none; "
            "border-radius: 6px; padding: 6px 16px; font-weight: 700; }"
        )
        no_btn.clicked.connect(lambda _checked=False: on_answer(False))

        h.addWidget(yes_btn)
        h.addWidget(no_btn)
        h.addStretch(1)
        self.actions_layout.addWidget(row)
        self.actions_box.setVisible(True)
        self._reposition()
        self.show()

    def show_reminder(
        self,
        title: str,
        text: str,
        on_ack: Callable[[], None],
        on_snooze: Callable[[int], None],
    ) -> None:
        """Display a fired reminder with Acknowledge and Snooze 10m action buttons."""
        self._hide_timer.stop()
        self._clear_actions()
        self._apply_style(STATE_COLORS["THINKING"])
        self.badge.setText(title)
        self.label.setText(text)
        self.label.setVisible(bool(text))

        row = QWidget(self.actions_box)
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)

        ack_btn = QPushButton("Acknowledge", row)
        ack_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        ack_btn.setStyleSheet(
            "QPushButton { color: #0f172a; background: #4ade80; border: none; "
            "border-radius: 6px; padding: 6px 14px; font-weight: 700; }"
        )
        ack_btn.clicked.connect(lambda _checked=False: (on_ack(), self.hide_now()))

        snz_btn = QPushButton("Snooze 10m", row)
        snz_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        snz_btn.setStyleSheet(
            "QPushButton { color: #f8fafc; background: #475569; border: none; "
            "border-radius: 6px; padding: 6px 14px; font-weight: 700; }"
        )
        snz_btn.clicked.connect(lambda _checked=False: (on_snooze(10), self.hide_now()))

        h.addWidget(ack_btn)
        h.addWidget(snz_btn)
        h.addStretch(1)
        self.actions_layout.addWidget(row)
        self.actions_box.setVisible(True)
        self._reposition()
        self.show()

    def clear_prompt(self) -> None:
        """Remove any interactive buttons currently shown in the popup."""
        self._clear_actions()

    def hide_now(self) -> None:
        """Hide the popup immediately unless an answer linger timer is active."""
        if not self._hide_timer.isActive():
            self._clear_actions()
            self.hide()


class VesperOverlayClient:
    """Connects QWebSocket to vesperd and drives both the tray icon and popup."""

    def __init__(self, app: QApplication, *, use_notify: bool = False) -> None:
        """Initialise the tray icon, popup overlay, and reconnecting `QWebSocket` client."""
        self.app = app
        self.cfg = load_config()
        self.use_notify = use_notify
        self.notify_bin = shutil.which("notify-send")
        self.last_seq: int | None = None
        self._connected = False
        self._state = "IDLE"
        self._last_question = ""
        self._stt_degraded = False

        self.popup = Popup()

        self.tray = QSystemTrayIcon(make_dot_icon(STATE_COLORS["disconnected"]), app)
        self.tray.setToolTip("Vesper: disconnected")
        menu = QMenu()
        self._add_action(menu, "Push-to-Talk", self._send_ptt)
        self._add_action(menu, "Open TUI", self._open_tui)
        self._add_action(menu, "Restart Daemon", self._restart_daemon)
        menu.addSeparator()
        self._add_action(menu, "Quit", app.quit)
        self.tray.setContextMenu(menu)
        self.tray.show()

        self.ws = QWebSocket()
        self.ws.connected.connect(self._on_connected)
        self.ws.disconnected.connect(self._on_disconnected)
        self.ws.errorOccurred.connect(lambda _err: self._schedule_reconnect())
        self.ws.textMessageReceived.connect(self._on_message)

        self._reconnect_timer = QTimer(app)
        self._reconnect_timer.setSingleShot(True)
        self._reconnect_timer.timeout.connect(self.connect)
        self.connect()

    def _add_action(self, menu: QMenu, title: str, callback) -> None:
        act = QAction(title, menu)
        act.triggered.connect(callback)
        menu.addAction(act)

    def _send_cmd(self, cmd_type: str, data: dict[str, Any]) -> None:
        if self._connected:
            self.ws.sendTextMessage(
                json.dumps({"v": PROTOCOL_VERSION, "type": cmd_type, "data": data})
            )

    def connect(self) -> None:
        """Read `api.token_file` and open `/ws` (appending `since=<last_seq>` if set)."""
        try:
            token = Path(self.cfg.api.token_file).read_text(encoding="utf-8").strip()
        except OSError:
            self._schedule_reconnect()
            return
        url = f"ws://{self.cfg.api.host}:{self.cfg.api.port}/ws?token={token}"
        if self.last_seq is not None:
            url += f"&since={self.last_seq}"
        self.ws.open(QUrl(url))

    def _on_connected(self) -> None:
        self._connected = True
        self._reconnect_timer.stop()

    def _on_disconnected(self) -> None:
        self._connected = False
        self._set_state("disconnected")
        self.popup.hide()
        self._schedule_reconnect()

    def _schedule_reconnect(self) -> None:
        if not self._reconnect_timer.isActive():
            self._reconnect_timer.start(RECONNECT_MS)

    def _set_state(self, state: str) -> None:
        self._state = state
        color = STATE_COLORS.get(state, STATE_COLORS["disconnected"])
        self.tray.setIcon(make_dot_icon(color))
        self.tray.setToolTip(f"Vesper: {state}")

    def _display(
        self,
        title: str,
        text: str,
        *,
        accent: str = "#38bdf8",
        linger_ms: int | None = None,
        log_latency: bool = False,
    ) -> None:
        if self.use_notify and self.notify_bin:
            body = f"{title}: {text}" if text else title
            subprocess.Popen(
                [
                    self.notify_bin,
                    "-r",
                    NOTIFY_REPLACE_ID,
                    "-t",
                    str(linger_ms or 8000),
                    "Vesper",
                    body,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        ms = self.popup.show_text(title, text, accent=accent, linger_ms=linger_ms)
        if log_latency:
            print(f"[popup] wake-to-visible: {ms:.1f} ms", flush=True)

    def _on_message(self, raw: str) -> None:
        ev = json.loads(raw)
        self.last_seq = ev.get("seq", self.last_seq)
        t, d = ev["type"], ev["data"]
        if t == "state_changed":
            state = d["state"]
            self._set_state(state)
            if state == "IDLE":
                self._last_question = ""
                self.popup.hide_now()
            elif state == "LISTENING":
                self._display(
                    "LISTENING",
                    "Speak now...",
                    accent=STATE_COLORS["LISTENING"],
                    log_latency=True,
                )
            elif state == "THINKING":
                self._display(
                    "THINKING",
                    "Working on it...",
                    accent=STATE_COLORS["THINKING"],
                )
            elif state == "AWAITING_REPLY" and not self.popup.actions_box.isVisible():
                self._display(
                    "WAITING FOR REPLY (speak or type)",
                    self._last_question or "Listening for your answer...",
                    accent=STATE_COLORS["AWAITING_REPLY"],
                )
            elif state == "COMMAND_SESSION":
                self._display(
                    "COMMAND MODE",
                    "Listening for commands (say 'that's all' to exit)",
                    accent=STATE_COLORS["COMMAND_SESSION"],
                )
            elif state == "CONVERSATION":
                self._display(
                    "CONVERSATION",
                    "Listening for follow-up...",
                    accent=STATE_COLORS["CONVERSATION"],
                )
        elif t == "transcript_partial":
            if (
                not self.use_notify
                and self._state == "AWAITING_REPLY"
                and self.popup.actions_box.isVisible()
            ):
                self.popup.set_live_transcript(d["text"], final=False)
            else:
                src = d.get("source", "cloud")
                badge = "LISTENING ☁" if src == "cloud" else "LISTENING"
                self._display(badge, d["text"], accent=STATE_COLORS["LISTENING"])
        elif t == "transcript_final":
            if (
                not self.use_notify
                and self._state == "AWAITING_REPLY"
                and self.popup.actions_box.isVisible()
            ):
                self.popup.set_live_transcript(d["text"], final=True)
            else:
                src = d.get("source", "cloud")
                badge = "HEARD ☁" if src == "cloud" else "HEARD"
                self._display(badge, d["text"], accent=STATE_COLORS["THINKING"])
        elif t == "health":
            if d.get("component") == "stt":
                degraded = d.get("status") == "degraded"
                self._stt_degraded = degraded
                if degraded:
                    self.tray.setToolTip("Vesper: Offline: basic commands only")
                    self._display(
                        "OFFLINE",
                        "Offline: basic commands only",
                        accent="#fb923c",
                        linger_ms=ANSWER_LINGER_MS,
                    )
        elif t == "ask_user":
            self._last_question = d["question"]
            self._display(
                "WAITING FOR REPLY (speak or type)",
                d["question"],
                accent=STATE_COLORS["AWAITING_REPLY"],
            )
        elif t == "confirm_request":
            prompt_id = str(d.get("prompt_id", ""))
            self._last_question = d["text"]
            if self.use_notify:
                self._display(
                    "CONFIRM (say yes or no)",
                    d["text"],
                    accent=STATE_COLORS["AWAITING_REPLY"],
                )
            else:
                self.popup.show_confirm(
                    "CONFIRM (say yes/no or click)",
                    d["text"],
                    lambda accepted, pid=prompt_id: self._send_cmd(
                        "confirm" if accepted else "deny", {"prompt_id": pid}
                    ),
                )
        elif t == "candidates":
            prompt_id = str(d.get("prompt_id", ""))
            items = list(d.get("items", []))
            prompt_text = d.get("text", "Choose one:")
            if self.use_notify:
                lines = [prompt_text] + [
                    f"{it.get('n', i)}. {it.get('label', it.get('id', ''))}"
                    for i, it in enumerate(items, 1)
                ]
                self._last_question = "\n".join(lines)
                self._display(
                    "CHOOSE ONE (say a number)",
                    self._last_question,
                    accent=STATE_COLORS["AWAITING_REPLY"],
                )
            else:
                self._last_question = prompt_text
                self.popup.show_candidates(
                    "CHOOSE ONE (say a number or click)",
                    prompt_text,
                    items,
                    lambda n, eid, pid=prompt_id: self._send_cmd(
                        "select_candidate", {"prompt_id": pid, "n": n, "id": eid}
                    ),
                )
        elif t == "prompt_closed":
            self._last_question = ""
            self.popup.clear_prompt()
        elif t == "reminder_fired":
            job_id = str(d.get("job_id", ""))
            title = "REMINDER (LATE)" if d.get("late") else "REMINDER"
            if self.use_notify:
                self._display(
                    title,
                    d["text"],
                    accent=STATE_COLORS["THINKING"],
                    linger_ms=ANSWER_LINGER_MS * 2,
                )
            else:
                self.popup.show_reminder(
                    title,
                    d["text"],
                    lambda jid=job_id: self._send_cmd("ack_reminder", {"job_id": jid}),
                    lambda mins, jid=job_id: self._send_cmd(
                        "snooze", {"job_id": jid, "minutes": mins}
                    ),
                )
        elif t == "answer":
            self._display(
                "VESPER",
                d["text"],
                accent=STATE_COLORS["IDLE"],
                linger_ms=ANSWER_LINGER_MS,
            )
        elif t == "error":
            if (
                not self.use_notify
                and d.get("code") == "unrecognized_reply"
                and self.popup.actions_box.isVisible()
            ):
                self.popup.set_live_transcript(
                    d.get("message") or "Didn't catch that — try again.", final=True
                )
            else:
                self._display(
                    "ERROR",
                    d.get("message") or d["code"],
                    accent="#f87171",
                    linger_ms=ANSWER_LINGER_MS,
                )

    def _send_ptt(self) -> None:
        self._send_cmd("push_to_talk", {"action": "toggle"})

    def _open_tui(self) -> None:
        for term in ("konsole", "kitty", "alacritty", "xterm"):
            bin_path = shutil.which(term)
            if bin_path:
                subprocess.Popen(
                    [bin_path, "-e", "uv", "run", "vesper-tui"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return

    def _restart_daemon(self) -> None:
        subprocess.Popen(
            ["systemctl", "--user", "restart", "vesperd.service"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> int:
    """Parse `--notify` and run the `QApplication` tray and popup event loop."""
    ap = argparse.ArgumentParser(description="Vesper Qt tray + listening popup")
    ap.add_argument(
        "--notify",
        action="store_true",
        help="use notify-send desktop notifications instead of the Qt popup",
    )
    args = ap.parse_args()
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    _client = VesperOverlayClient(app, use_notify=args.notify)
    return app.exec()
