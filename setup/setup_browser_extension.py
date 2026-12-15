"""One-time local masked token entry; never paste a token into chat."""

import json
import os
from pathlib import Path
import queue
import tempfile
import threading

from agents.web.browser_extension import EXTENSION_URL, ExtensionBridge, _credential_path, normalize_token_input, save_extension_token
from agents.web.chrome_profile import ChromeProfileError, open_chrome_url, profile_from_settings
from core.paths import ROOT



def _restore_credentials(path, previous):
    """Rollback only encrypted bytes; never decrypt a previous credential."""
    if previous is None:
        path.unlink(missing_ok=True)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.credentials-rollback-',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(previous)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_and_enable(profile, token, root=ROOT, cancelled=None):
    """Validate the real official connection before replacing any credentials."""
    from playwright.sync_api import sync_playwright
    root = Path(root)
    token = normalize_token_input(token)
    bridge = ExtensionBridge(profile, root=root, token=token)
    manager = None
    try:
        endpoint = bridge.start(cancelled=cancelled)
        manager = sync_playwright().start()
        browser = manager.chromium.connect(endpoint, timeout=5000)
        if not browser.contexts:
            raise ChromeProfileError('chrome_extension_connection_failed')
        # The profile-specific token plus explicit launch directory select the
        # requested profile; this is not an independent chrome://version check.
        # Test only an owned blank page, without reading any logged-in website.
        context = browser.contexts[0]
        page = next((item for item in context.pages
                     if not item.is_closed() and item.url == 'about:blank'), None)
        if page is None:
            page = context.new_page()
        try:
            page.goto('about:blank', wait_until='domcontentloaded', timeout=5000)
        finally:
            page.close()
        if cancelled is not None and cancelled():
            raise ChromeProfileError('cancelled')
        settings_path = root / 'ina_settings.json'
        settings = json.loads(settings_path.read_text(encoding='utf-8-sig'))
        current = profile_from_settings(settings)
        if current.profile_path != profile.profile_path:
            raise ChromeProfileError('chrome_extension_profile_mismatch')
        settings['browser_mode'] = 'chrome_extension'
        temporary = None
        credential_path = _credential_path(root)
        previous_credentials = credential_path.read_bytes() if credential_path.exists() else None
        credentials_saved = False
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=root,
                                             prefix='.browser-settings-', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(settings, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            if cancelled is not None and cancelled():
                raise ChromeProfileError('cancelled')
            save_extension_token(profile, token, root)
            credentials_saved = True
            os.replace(temporary, settings_path)
        except Exception:
            if credentials_saved:
                try:
                    _restore_credentials(credential_path, previous_credentials)
                except OSError:
                    raise ChromeProfileError('chrome_extension_settings_rollback_failed') from None
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except ChromeProfileError:
        raise
    except Exception:
        raise ChromeProfileError('chrome_extension_connection_failed') from None
    finally:
        if manager is not None:
            try:
                manager.stop()
            except Exception:
                pass
        bridge.stop()


def main():
    import tkinter as tk
    from tkinter import ttk

    settings = json.loads((ROOT / 'ina_settings.json').read_text(encoding='utf-8-sig'))
    profile = profile_from_settings(settings)
    window = tk.Tk()
    window.title('Ina · Chrome 연결 설정 · 복사 입력 지원')
    window.geometry('600x370')
    window.resizable(False, False)
    panel = ttk.Frame(window, padding=20)
    panel.pack(fill='both', expand=True)
    ttk.Label(panel, text='Chrome 반복 승인 없는 연결', font=('', 15, 'bold')).pack(anchor='w')
    ttk.Label(panel, text=f'선택한 계정: {profile.gaia_name or profile.name} · {profile.directory}').pack(anchor='w', pady=(10, 8))
    ttk.Label(panel, text='이근 계정의 Playwright 확장 → Manage clients에서 Copy를 누른 뒤\n복사한 문구 전체를 아래에 붙여넣으세요. 토큰 값만 자동으로 추출합니다.').pack(anchor='w')
    value = tk.StringVar()
    entry = ttk.Entry(panel, textvariable=value, show='●', width=72)
    message = tk.StringVar(value='토큰은 이 PC에 암호화하여 저장합니다.')
    status_label = ttk.Label(panel, textvariable=message, wraplength=550)
    results = queue.Queue()
    cancelled = threading.Event()
    busy = False

    def open_store():
        try:
            open_chrome_url(settings, EXTENSION_URL)
            message.set('이근 Chrome에서 설치를 마친 뒤, 확장 아이콘을 눌러 토큰을 복사하세요.')
        except ChromeProfileError:
            message.set('설치 페이지를 열지 못했습니다. 이근 Chrome 계정이 선택되어 있는지 확인해 주세요.')

    store_button = ttk.Button(panel, text='이근 Chrome에서 공식 확장 설치 페이지 열기', command=open_store)
    store_button.pack(anchor='w', pady=(10, 0))
    ttk.Label(panel, text='토큰은 채팅에 보내지 말고 아래 입력칸에만 붙여넣으세요.').pack(anchor='w', pady=(7, 0))
    entry.pack(fill='x', pady=12)
    status_label.pack(anchor='w')

    def submit():
        nonlocal busy
        if busy:
            return
        busy = True
        token = value.get()
        value.set('')
        button.configure(state='disabled')
        store_button.configure(state='disabled')
        message.set('같은 Chrome 계정의 확장 연결을 확인하고 있습니다…')

        def work():
            try:
                verify_and_enable(profile, token, cancelled=cancelled.is_set)
                results.put('ok')
            except ChromeProfileError as error:
                results.put(error.code)
            except Exception:
                # Never leave the window disabled on an unexpected failure.
                results.put('chrome_connection_failed')
        threading.Thread(target=work, name='ina-extension-setup', daemon=True).start()

    def poll():
        nonlocal busy
        try:
            result = results.get_nowait()
        except queue.Empty:
            pass
        else:
            busy = False
            button.configure(state='normal')
            store_button.configure(state='normal')
            if result == 'ok':
                message.set('연결 확인 및 암호화 저장 완료. Ina를 다시 실행하면 적용됩니다.')
            elif result == 'chrome_extension_not_installed':
                message.set('이근 계정에 공식 Playwright 확장을 먼저 설치해 주세요.')
            elif result == 'chrome_extension_token_invalid':
                message.set('Playwright 확장의 Copy 버튼으로 다시 복사해 주세요. API 키를 넣는 곳이 아닙니다.')
            else:
                message.set('연결을 확인하지 못했습니다. 이근 프로필의 확장 메뉴에서 현재 토큰을 다시 복사해 주세요.')
        window.after(100, poll)

    button = ttk.Button(panel, text='연결 확인 후 저장', command=submit)
    button.pack(anchor='e', pady=(15, 0))
    window.protocol('WM_DELETE_WINDOW', lambda: (cancelled.set(), window.destroy()))
    window.after(100, poll)
    window.mainloop()


if __name__ == '__main__':
    main()
