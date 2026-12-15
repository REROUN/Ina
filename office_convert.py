"""Convert a document with the Office or Hangul program installed on this PC.

``convert`` runs this file as a short-lived child process, so a program that
stops answering cannot hold up Ina. The program stays hidden, macros and link
updates are off, and only instances started here are ever closed.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

TIMEOUT = 90
PROGRAMS = {'.doc': 'word', '.docx': 'word', '.rtf': 'word', '.xls': 'excel', '.xlsx': 'excel',
            '.ppt': 'powerpoint', '.pptx': 'powerpoint', '.hwp': 'hangul', '.hwpx': 'hangul'}
TARGETS = {'word': {'.pdf': 17, '.docx': 16, '.doc': 0},
           'excel': {'.pdf': 0, '.xlsx': 51, '.xls': 56},
           'powerpoint': {'.pdf': 32, '.pptx': 24, '.ppt': 1},
           'hangul': {'.pdf': 'PDF', '.hwpx': 'HWPX', '.hwp': 'HWP'}}
IMAGES = {'word': 'WINWORD.EXE', 'excel': 'EXCEL.EXE', 'powerpoint': 'POWERPNT.EXE', 'hangul': 'Hwp.exe'}
_LOCK = threading.Lock()
_QUIET = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def can_convert(source, target):
    return source != target and target in TARGETS.get(PROGRAMS.get(source), ())


def _close_stuck(image, since):
    """End only an automation instance of this program that began during our call."""
    script = ("Get-CimInstance Win32_Process -Filter ('Name=''' + $env:INA_IMAGE + '''') | Where-Object { "
              "$_.CommandLine -match '(?i)[-/](automation|embedding)' -and "
              "([DateTimeOffset]$_.CreationDate).ToUnixTimeSeconds() -ge [long]$env:INA_SINCE } | "
              "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
    powershell = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    try:
        subprocess.run([str(powershell), '-NoProfile', '-NonInteractive', '-Command', script], timeout=20, creationflags=_QUIET,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env=dict(os.environ, INA_IMAGE=image, INA_SINCE=str(int(since))))
    except (OSError, subprocess.TimeoutExpired):
        pass


def convert(source, target, cancelled=lambda: False):
    """True when ``target`` was written. Both are absolute paths; the source is opened read-only."""
    source, target = Path(source), Path(target)
    program = PROGRAMS[source.suffix.lower()]
    while not _LOCK.acquire(timeout=.2):
        if cancelled():
            return False
    try:
        # A program still closing after the previous conversion can refuse the
        # next one. Nothing but the new file is written, so one retry is safe.
        for attempt in range(2):
            if attempt:
                time.sleep(3)
            began = time.time()
            child = subprocess.Popen([sys.executable, '-s', '-B', str(Path(__file__).resolve()), json.dumps([str(source), str(target)])],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_QUIET)
            while child.poll() is None:
                if cancelled() or time.time() - began > TIMEOUT:
                    child.kill()
                    child.wait(10)
                    _close_stuck(IMAGES[program], began)
                    return False
                time.sleep(.1)
            if child.returncode == 0 and target.is_file() and target.stat().st_size > 0:
                return True
            _close_stuck(IMAGES[program], began)
            if cancelled():
                return False
        return False
    finally:
        _LOCK.release()


def _word(source, target, code):
    from comtypes.client import CreateObject
    app = CreateObject('Word.Application', dynamic=True)
    try:
        app.Visible, app.DisplayAlerts, app.AutomationSecurity = False, 0, 3
        # A wrong password makes a protected file fail instead of asking on screen.
        document = app.Documents.Open(source, False, True, False, 'ina')
        if code == 17:
            document.ExportAsFixedFormat(target, code)
        else:
            document.SaveAs2(target, code)
        document.Close(0)
    finally:
        app.Quit(0)


def _excel(source, target, code):
    from comtypes.client import CreateObject
    app = CreateObject('Excel.Application', dynamic=True)
    try:
        app.Visible, app.DisplayAlerts, app.AutomationSecurity = False, False, 3
        book = app.Workbooks.Open(source, 0, True, 5, 'ina')
        if target.lower().endswith('.pdf'):
            book.ExportAsFixedFormat(0, target)
        else:
            book.SaveAs(target, code)
        book.Close(False)
    finally:
        app.Quit()


def _powerpoint(source, target, code):
    from comtypes.client import CreateObject, GetActiveObject
    # PowerPoint has one instance: if the user's is open, use it and leave it as it was.
    try:
        GetActiveObject('PowerPoint.Application', dynamic=True)
        shared = True
    except OSError:
        shared = False
    app = CreateObject('PowerPoint.Application', dynamic=True)
    security = app.AutomationSecurity
    try:
        app.AutomationSecurity = 3
        deck = app.Presentations.Open(source, -1, 0, 0)
        deck.SaveCopyAs(target, code)
        deck.Close()
    finally:
        app.AutomationSecurity = security
        if not shared and app.Presentations.Count == 0:
            app.Quit()


def _hangul(source, target, code):
    from comtypes.client import CreateObject
    app = CreateObject('HWPFrame.HwpObject', dynamic=True)
    try:
        if not app.Open(source, '', '') or not app.SaveAs(target, code, ''):
            raise RuntimeError('conversion failed')
    finally:
        try:
            app.Clear(1)
            app.Quit()
        except Exception:
            pass            # the saved file decides the outcome


if __name__ == '__main__':
    origin, destination = json.loads(sys.argv[1])
    kind = PROGRAMS[Path(origin).suffix.lower()]
    try:
        {'word': _word, 'excel': _excel, 'powerpoint': _powerpoint, 'hangul': _hangul}[kind](
            origin, destination, TARGETS[kind][Path(destination).suffix.lower()])
    except Exception:
        sys.exit(1)
