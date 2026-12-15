"""A separate native approval dialog. Importing this module launches nothing."""

import json
import math
from pathlib import Path
import subprocess
import sys
import time


_MAX_BYTES = 65536


def _payload(value):
    if not isinstance(value, dict) or set(value) != {
        'task', 'page_url', 'page_title', 'page_context', 'action', 'target_label', 'summary', 'token'
    }:
        raise ValueError('Invalid review request')
    limits = {'task': 1200, 'page_url': 8192, 'page_title': 300,
              'page_context': 4500, 'target_label': 300, 'summary': 1000, 'token': 128}
    for key, limit in limits.items():
        if not isinstance(value[key], str) or len(value[key]) > limit or '\x00' in value[key]:
            raise ValueError('Invalid review text')
    if not 20 <= len(value['token']) <= 128 or not isinstance(value['action'], dict):
        raise ValueError('Invalid review action')
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
    if len(encoded) > _MAX_BYTES:
        raise ValueError('Oversized review request')
    return encoded


def _kill(process):
    try:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        pass


def review_action(payload, cancelled=None, timeout=90):
    """Show one exact action, defaulting to denial on close, error, or timeout."""
    cancelled = cancelled or (lambda: False)
    token = payload.get('token', '') if isinstance(payload, dict) else ''
    denied = {'approved': False, 'token': token}
    if cancelled():
        return denied
    try:
        encoded = _payload(payload)
        seconds = float(timeout)
        if not math.isfinite(seconds) or not 0 < seconds <= 180:
            return denied
        executable = Path(sys.executable)
        if executable.name.lower() == 'pythonw.exe':
            executable = executable.with_name('python.exe')
        process = subprocess.Popen(
            [str(executable), '-s', '-B', str(Path(__file__).resolve()), '--dialog'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    except (OSError, ValueError, TypeError):
        return denied
    deadline = time.monotonic() + seconds
    try:
        first = True
        while True:
            if cancelled() or time.monotonic() >= deadline:
                return denied
            try:
                output, _ = process.communicate(input=encoded if first else None, timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                first = False
        if cancelled() or process.returncode != 0 or not isinstance(output, bytes) or len(output) > 1024:
            return denied
        try:
            result = json.loads(output)
        except (ValueError, UnicodeError):
            return denied
        if (isinstance(result, dict) and set(result) == {'approved', 'token'}
                and result.get('approved') is True and result.get('token') == token):
            return {'approved': True, 'token': token}
        return denied
    except OSError:
        return denied
    finally:
        if process.poll() is None:
            _kill(process)


def _review_text(payload):
    action = payload['action']
    label = payload['target_label'] or '페이지의 선택된 항목'
    kind = action.get('type')
    if kind == 'fill':
        description = label + '에 다음 내용을 입력합니다.\n' + str(action.get('value', ''))
    elif kind == 'select':
        description = label + '에서 다음 항목을 선택합니다.\n' + str(action.get('value', ''))
    else:
        description = label + ' 버튼 또는 링크를 누릅니다.'
    return ('요청\n' + payload['task'] + '\n\n페이지\n' + payload['page_title'] + '\n' + payload['page_url']
            + '\n\n진행할 작업\n' + description + '\n\n확인할 내용\n' + payload['summary']
            + '\n\n현재 페이지에 표시된 내용\n' + payload['page_context'])


def _dialog(payload):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QTextEdit, QVBoxLayout

    app = QApplication.instance() or QApplication(['Ina Browser Review'])
    dialog = QDialog()
    dialog.setWindowTitle('Ina · 브라우저 작업 승인')
    # Opened by a background program, so Windows would leave it behind Chrome.
    dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    dialog.resize(650, 540)
    layout = QVBoxLayout(dialog)
    heading = QLabel('이 작업을 진행할까요?')
    heading.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(heading)
    description = QTextEdit()
    description.setReadOnly(True)
    description.setPlainText(_review_text(payload))
    layout.addWidget(description)
    note = QLabel('이번 작업 한 번만 승인합니다. 창을 닫거나 응답하지 않으면 실행하지 않습니다.')
    note.setWordWrap(True)
    note.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(note)
    buttons = QDialogButtonBox()
    deny = buttons.addButton('거절', QDialogButtonBox.ButtonRole.RejectRole)
    approve = buttons.addButton('이 작업 승인', QDialogButtonBox.ButtonRole.AcceptRole)
    approve.setAutoDefault(False)
    approve.setDefault(False)
    deny.setDefault(True)
    buttons.rejected.connect(dialog.reject)
    buttons.accepted.connect(dialog.accept)
    layout.addWidget(buttons)
    deny.setFocus()
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    app.beep()
    approved = dialog.exec() == QDialog.DialogCode.Accepted
    return {'approved': approved, 'token': payload['token']}


def main():
    token = ''
    try:
        raw = sys.stdin.buffer.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError('Oversized review request')
        payload = json.loads(raw)
        _payload(payload)
        token = payload['token']
        result = _dialog(payload)
    except Exception:
        result = {'approved': False, 'token': token}
    sys.stdout.write(json.dumps(result, separators=(',', ':')) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
