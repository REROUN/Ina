"""Ina's typed-conversation window (Qt). Created on the UI thread; shows nothing by itself.

The window only passes typed text to ``control.submit_chat`` and shows what
``control.chat_take`` returns. The conversation exists in this window and in
memory only; user_memory keeps short notes about the user, never the text.
"""

import ctypes
from ctypes import wintypes
import html
import threading

_STYLE = """
QWidget#chat { background: #0b0f1a; }
QWidget { font-family: "Malgun Gothic", "Segoe UI", sans-serif; }
QTextBrowser { background: #0f1524; color: #dfe6ff; border: 1px solid #25304f; border-radius: 8px;
               padding: 8px; font-size: 14px; }
QLineEdit { background: #141c30; color: #f2f5ff; border: 1px solid #33508f; border-radius: 8px;
            padding: 8px; font-size: 14px; }
QLineEdit:focus { border: 1px solid #5b86ff; }
QPushButton { background: #2947a8; color: white; border: none; border-radius: 8px; padding: 8px 14px; font-size: 14px; }
QPushButton:hover { background: #3558cc; }
QPushButton:disabled { background: #232b44; color: #7c86a8; }
QCheckBox, QLabel { color: #9fb0e0; font-size: 12px; }
"""
_BUBBLES = {
    "me": '<p align="right" style="margin:6px 0;"><span style="color:#8fb0ff;">나</span><br>{}</p>',
    "ina": '<p style="margin:6px 0;"><span style="color:#6fe0c8;">이나</span><br>{}</p>',
    "note": '<p style="margin:6px 0;color:#7f8bb0;font-size:12px;">{}</p>',
}


def create_chat_window(control, settings=None):
    """Build the (hidden) chat window. Call ``open_chat`` on it to show it."""
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QTextCursor
    from PySide6.QtWidgets import (QApplication, QCheckBox, QHBoxLayout, QLabel, QLineEdit,
                                   QPushButton, QTextBrowser, QVBoxLayout, QWidget)
    settings = settings or {}

    class ChatWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setObjectName("chat")
            self.setWindowTitle("Ina · 글자로 대화")
            self.setStyleSheet(_STYLE)
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(settings.get("chat_on_top", True)))
            self.resize(430, 560)
            self.last_role = None
            self.log = QTextBrowser()
            self.log.setOpenExternalLinks(False)
            self.entry = QLineEdit()
            self.entry.setPlaceholderText("이나에게 보낼 말을 입력하고 Enter")
            self.entry.setMaxLength(4000)
            self.send = QPushButton("보내기")
            self.speak = QCheckBox("소리로도 답하기")
            self.speak.setChecked(bool(control.chat_speak))
            self.speak.toggled.connect(lambda on: setattr(control, "chat_speak", bool(on)))
            self.quiet = QCheckBox("마이크 끄기")
            self.quiet.setToolTip("켜면 마이크를 닫아 아무 소리도 듣지 않습니다. '이나'라고 불러도 깨어나지 않고, 글자 대화는 그대로 됩니다.")
            self.quiet.setChecked(bool(control.text_only))
            self.quiet.toggled.connect(lambda on: setattr(control, "text_only", bool(on)))
            self.state = QLabel("")
            row = QHBoxLayout()
            row.addWidget(self.entry, 1)
            row.addWidget(self.send)
            options = QHBoxLayout()
            options.addWidget(self.speak)
            options.addWidget(self.quiet)
            options.addStretch(1)
            options.addWidget(self.state)
            layout = QVBoxLayout(self)
            layout.addWidget(self.log, 1)
            layout.addLayout(row)
            layout.addLayout(options)
            self.entry.returnPressed.connect(self.submit)
            self.send.clicked.connect(self.submit)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(150)
            self.add("note", "여기에 입력하면 이나가 글로 답해요. 대화 원문은 저장하지 않고, 나에 대해 기억할 만한 점만 이 PC에 짧게 적어 둬요.")

        def add(self, role, text):
            body = html.escape(text).replace("\n", "<br>")
            if role == "ina" and self.last_role == "ina":
                # Sentences of one answer arrive one by one: keep them in one bubble.
                cursor = self.log.textCursor()
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.insertText(" " + text)
            else:
                self.log.append(_BUBBLES.get(role, _BUBBLES["note"]).format(body))
            self.last_role = role
            bar = self.log.verticalScrollBar()
            bar.setValue(bar.maximum())

        def submit(self):
            text = self.entry.text().strip()
            if not text:
                return
            if control.submit_chat(text):
                self.add("me", text)
                self.entry.clear()
            elif not control.enabled.is_set():
                self.add("note", "감지가 일시 정지되어 있어요. 트레이 메뉴에서 일시 정지를 풀어 주세요.")
            else:
                self.add("note", "지금은 받을 수 없어요. 음성 대화 중이면 끝난 뒤 다시 보내 주세요.")

        def refresh(self):
            for role, text in control.chat_take():
                self.add(role, text)
            if not self.isVisible():
                return
            self.state.setText(control.status if control.awake.is_set() else "")
            # Keep the boxes in step with changes made from the tray menu.
            for box, value in ((self.speak, control.chat_speak), (self.quiet, control.text_only)):
                if box.isChecked() != bool(value):
                    box.blockSignals(True)
                    box.setChecked(bool(value))
                    box.blockSignals(False)

        def open_chat(self):
            screen = QApplication.primaryScreen().availableGeometry()
            if not self.isVisible():
                self.move(screen.right() - self.width() - 24, screen.bottom() - self.height() - 24)
            self.show()
            self.raise_()
            self.activateWindow()
            self.entry.setFocus()

        def closeEvent(self, event):
            # Closing only hides it; the conversation in the window stays until Ina exits.
            event.ignore()
            self.hide()

        def keyPressEvent(self, event):
            if event.key() == Qt.Key.Key_Escape:
                self.hide()
            else:
                super().keyPressEvent(event)

    return ChatWindow()


_MODIFIERS = {"alt": 0x0001, "ctrl": 0x0002, "control": 0x0002, "shift": 0x0004, "win": 0x0008}
_KEYS = {"space": 0x20, "enter": 0x0D, "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
         "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B}


def parse_hotkey(text):
    """'ctrl+alt+i' -> (modifier flags, virtual key), or None for no/invalid hotkey."""
    if not isinstance(text, str) or not text.strip():
        return None
    modifiers, key = 0, None
    for part in (item.strip().lower() for item in text.split("+")):
        if part in _MODIFIERS:
            modifiers |= _MODIFIERS[part]
        elif part in _KEYS and key is None:
            key = _KEYS[part]
        elif len(part) == 1 and part.isascii() and part.isalnum() and key is None:
            key = ord(part.upper())
        else:
            return None
    # A bare key would steal ordinary typing from every program.
    return (modifiers, key) if modifiers and key is not None else None


def watch_hotkey(text, on_pressed):
    """Call ``on_pressed`` whenever the global hotkey is pressed. Returns False if unusable."""
    parsed = parse_hotkey(text)
    if parsed is None:
        return False
    registered = threading.Event()
    result = {}

    def run():
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        # 0x4000 = MOD_NOREPEAT: holding the keys down fires once.
        result["ok"] = bool(user32.RegisterHotKey(None, 1, parsed[0] | 0x4000, parsed[1]))
        registered.set()
        if not result["ok"]:
            return
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            if message.message == 0x0312:       # WM_HOTKEY
                try:
                    on_pressed()
                except Exception:
                    pass

    threading.Thread(target=run, name="ina-chat-hotkey", daemon=True).start()
    registered.wait(2)
    return bool(result.get("ok"))
