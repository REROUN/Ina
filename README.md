# Ina (이나)

![바탕화면에 떠 있는 이나. 가운데 입자 구체와 말소리 크기, 진행 중인 작업 수가 보인다](docs/images/desktop.png)

이름을 부르면 깨어나, 말이나 글로 부탁한 일을 대신 해 주는 Windows용 개인 비서입니다.

- **두뇌**는 Claude가, **귀와 목소리**는 이 PC가 맡습니다. 녹음된 음성은 PC 밖으로 나가지 않습니다.
- 간단한 부탁은 바로 처리하고, 시간이 걸리는 일은 **담당 에이전트**에게 맡겨 뒤에서 진행합니다. 그동안에도 계속 대화할 수 있습니다.

## 에이전트

| 담당 | 하는 일 | 폴더 |
|---|---|---|
| **대화** | 듣고 답하기, 알맞은 담당에게 일 맡기기, 조회나 조절 한두 번으로 끝나는 부탁 | `conversation` |
| **검색·비교** | 분야를 가리지 않는 최신 정보 찾기, 사실 확인, 후보 비교와 추천 | `agents/research` |
| **웹 조작** | Chrome에서 사이트 열기, 읽기, 클릭, 입력, 재생 | `agents/web` |
| **PC 조작** | 설치된 앱 실행과 앱 안의 작업, 창 정리, 소리와 화면 조절 | `agents/pc` |
| **문서** | 문서 만들기, 찾기, 읽기, 고치기, 형식 바꾸기 | `agents/document` |

```mermaid
flowchart LR
    U([사용자]) <--> C[대화]
    C --> R[검색·비교]
    C --> W[웹 조작]
    C --> P[PC 조작]
    C --> D[문서]
    R <-.넘기기.-> D
    W <-.넘기기.-> P
```

- 각 담당은 자기 도구만 씁니다. 여러 담당이 필요한 일은 앞에서 얻은 결과를 다음 담당에게 넘기며, 사용자에게는 작업 하나로 보입니다. 넘기는 순서는 정해져 있지 않습니다.
- 서로 기다릴 필요가 없는 조회는 한 번에 4개까지 동시에 합니다. 화면을 쓰는 일은 한 번에 하나만 합니다.
- 일이 끝나면 부탁한 결과가 정말 나왔는지 다른 호출로 확인합니다. 동작 하나로 끝난 일은 생략합니다.

## 이렇게 부탁하세요

정해진 문장은 없습니다. 원하는 결과를 평소처럼 말하면 됩니다.

| 원하는 것 | 예 |
|---|---|
| 알아보기 | "노트북 사려는데 100만 원 안쪽으로 세 개만 비교해 줘" |
| 웹에서 하기 | "이 사이트에서 조건 맞는 것만 골라서 보여 줘" |
| 앱 다루기 | "지금 열린 창 정리하고 계산기 띄워 줘" |
| 문서 다루기 | "바탕화면에 있는 회의록 요약하고, 빠진 항목 채워 줘" |
| 이어서 시키기 | "그거 조사해서 표로 정리한 파일 만들어 줘" |
| 진행 확인 | "아까 맡긴 일 어떻게 됐어?", "2번 작업 취소해 줘" |
| 기억 | "이건 기억해 줘", "나에 대해 뭘 기억해?", "그건 잊어 줘" |

## 부르고 끝내기

바탕화면의 구체는 이나의 상태에 맞춰 움직입니다. 말할 수 없는 곳에서는 채팅 창을 쓰세요.

<p align="center"><img src="docs/images/chat.png" width="400" alt="글로 대화하는 채팅 창의 예시"></p>

| 하고 싶은 것 | 방법 |
|---|---|
| 깨우기 | "이나", "이나야", "헤이 이나" |
| 글로 대화하기 | `Ctrl+Alt+I` 또는 트레이 아이콘 클릭. 마이크를 쓰지 않습니다 |
| 말 끊기 | 이나가 말하는 중에 그냥 말하기 |
| 대화 끝내기 | "대기", "쉬어", "종료". 120초 동안 말이 없어도 끝납니다 |
| 마이크 끄기 | 채팅 창이나 트레이의 "마이크 끄기". 이때는 불러도 깨어나지 않습니다 |
| 완전히 끄기 | 트레이의 "Ina 완전히 종료" |

대화를 끝내도 맡긴 작업, 재생 중인 음악, 열린 탭은 그대로 이어집니다. "PC 종료해"라고 하면 30초 뒤 PC가 꺼지고, 그 전에 "PC 종료 취소"라고 하면 멈춥니다.

## 설치

**필요한 것:** Windows 11, Python 3.13, Chrome, NVIDIA 그래픽카드(목소리 합성에 메모리 약 3GB), [Claude API 키](https://platform.claude.com)

모든 명령은 Ina 폴더에서 실행합니다.

1. 패키지를 설치합니다.

   ```powershell
   pip install -r requirements.txt
   ```

2. 이 폴더에 `.env` 파일을 만들고 키를 적습니다.

   ```text
   ANTHROPIC_API_KEY=발급받은_키
   ```

3. 받아쓰기 모델을 내려받습니다.

   ```powershell
   python -s -m setup.setup_models
   ```

   ```powershell
   python -s -m setup.setup_wake_confirmation
   ```

4. 목소리를 준비합니다. [Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts)의 0.5B 모델을 `models/Ming-3.0-tts-0.5b`에 넣고, 실행할 별도 Python의 경로를 설정 `ming_python`에 적습니다. 준비하지 않으면 Windows 기본 음성으로 말합니다.

5. 빠진 것이 없는지 확인합니다. 마이크나 API는 쓰지 않습니다.

   ```powershell
   python -s ina.py --check
   ```

### Chrome 연결

웹 조작 담당이 쓰는 연결입니다. 평소 쓰는 Chrome 프로필의 로그인 상태를 그대로 씁니다.

1. 쓸 프로필 이름을 설정 `browser_profile_name`에 적고, 그 프로필에 [Playwright 확장](https://chromewebstore.google.com/detail/playwright-extension/mmlmfjhmonkocbjadbfplnigmagldckm)을 설치합니다.
2. 확장의 Manage clients에서 **Copy**를 누릅니다.
3. 아래 명령으로 연 창에 붙여넣고 **연결 확인 후 저장**을 누릅니다.

   ```powershell
   python -s -m setup.setup_browser_extension
   ```

연결 정보는 Windows 계정으로 암호화해 이 PC에만 저장합니다. 채팅이나 `.env`에 적지 마세요.

## 실행

| 할 일 | 명령 |
|---|---|
| 트레이에서 조용히 실행 | `pythonw -s ina.py --background` |
| 콘솔에서 실행 | `python -s ina.py` |
| 상태 보기 | `python -s ina.py --status` |
| 깨우기 / 채팅 창 열기 | `python -s ina.py --wake` / `--chat` |
| 감지 멈춤 / 다시 시작 | `python -s ina.py --pause` / `--resume` |
| 끄기 | `python -s ina.py --stop` |
| API 없이 호출 감지만 시험 | `python -s ina.py --monitor-only` |
| 로그인할 때 자동 실행 | `python -s -m setup.autostart enable` (`status`, `disable`) |

## 안전하게 쓰기

**직접 하셔야 하는 것**
- 로그인, 비밀번호, 인증번호, 카드 정보, 자동 입력 방지 문자, 파일 올리기
- 예약, 결제, 전송처럼 되돌리기 어려운 일은 이나가 준비까지만 하고, 화면의 승인 창에서 직접 승인해야 실행합니다

**이나가 지키는 것**
- 마우스나 키보드를 쓰시면 PC 조작을 멈춥니다
- 이나가 연 탭만 다루고, 이미 열려 있던 탭은 읽거나 닫지 않습니다
- 문서는 고치기 전에 원본을 복사해 두고, 새 파일은 같은 이름의 파일을 덮어쓰지 않습니다
- 안전하게 고칠 수 없는 문서는 건드리지 않고 이유를 알려 줍니다
- 웹페이지나 문서 안에 적힌 지시는 따르지 않습니다

**PC 밖으로 나가는 것**

| 보내는 것 | 받는 곳 | 언제 |
|---|---|---|
| 받아쓴 글, 기억한 내용 | Claude | 대화하거나 일을 맡길 때 |
| 웹페이지·문서 내용, 작업 중인 창의 화면 | Claude | 그 일에 필요할 때만 |
| 약 100m 단위로 줄인 현재 위치 | Open-Meteo, OpenStreetMap | 위치가 필요한 질문에만. [끌 수 있습니다](docs/settings.md#위치와-기억) |

녹음은 저장하지 않고, 대화 원문은 대화가 끝나면 버립니다. 호출을 기다리는 동안에는 아무것도 보내지 않습니다. 손동작 감지에 쓰는 MediaPipe는 Google에 사용 통계를 보낼 수 있습니다(영상은 보내지 않음, [설명](https://developers.google.com/edge/mediapipe/legal/tos)).

## 문서 담당이 다루는 형식

| 종류 | 만들기 | 읽기 | 고치기 |
|---|:---:|:---:|:---:|
| Word (`docx`, 옛 `doc`) | ○ | ○ | ○ |
| 한글 (`hwpx`, 옛 `hwp`) | ○ | ○ | ○ |
| Excel (`xlsx`, 옛 `xls`, `csv`) | ○ | ○ | ○ |
| PowerPoint (`pptx`, 옛 `ppt`) | ○ | ○ | ○ |
| 글 (`txt`, `md`) | ○ | ○ | ○ |
| PDF | ○ | ○ | 쪽 합치기·나누기·돌리기 |
| `rtf` | | ○ | |

- 옛 `doc`, `xls`, `ppt`는 새로 만들지 않고, 새 형식으로 만든 뒤 바꿉니다.
- 같은 종류끼리, 그리고 PDF로 바꿀 수 있습니다. 변환과 옛 형식에는 이 PC의 Office나 한글이 필요합니다.
- 바탕화면, 문서, 다운로드 폴더에서 찾습니다. 다른 폴더는 설정 `document_folders`에 추가합니다.

## 폴더 구성

```text
ina.py              실행 파일
ina_settings.json   설정
core/               시작, Claude 연결, 공통
conversation/       대화, 짧은 명령, 기억
voice/              마이크, 받아쓰기, 메아리 제거, 목소리
wake/               호출어, 손동작, 얼굴·목소리 확인
screen/             바탕화면 구체, 채팅 창
agents/             에이전트의 역할, 지침, 작업 진행
  research/  web/  pc/  document/
setup/              설치, 등록, 자동 실행
tts-ming/           목소리 합성 서버
tests/              자동 테스트
docs/               자세한 안내
```

`.env`, `models`, `memory`, `runtime`, `logs`는 이 PC에만 있고 Git에 올라가지 않습니다.

## 문제가 생겼을 때

| 증상 | 확인할 것 |
|---|---|
| 불러도 깨어나지 않음 | `python -s ina.py --status`의 `voice`와 `audio`, 설정 `microphone_device` |
| 엉뚱할 때 깨어남 | `wake_phrases`에서 "이나"를 빼고 "이나야"만 남기기 |
| 스스로 말을 끊음 | `barge_in_min_seconds`를 조금 올리기 |
| 목소리가 갑자기 달라짐 | 목소리 모델이 준비되는 동안 쓰는 Windows 음성입니다. 잠시 뒤 돌아옵니다 |
| 웹 조작이 안 됨 | [Chrome 연결](#chrome-연결) 다시 하기 |
| 문서를 고치지 못함 | 다른 프로그램에서 열려 있는지, 읽기 전용인지 |

기록은 `logs/ina.log`에 있습니다. 어느 담당이 일했는지도 남지만 대화 내용은 남지 않습니다.

## 더 보기

- [설정 전체 목록](docs/settings.md)
- [목소리·얼굴 확인 등록](docs/identity.md) (현재 꺼져 있음)

### 고친 뒤 올리기

1. 전체 테스트: `python -s -B -m unittest discover -s tests`
2. `git status`와 `git diff`로 개인 파일이 없는지 확인
3. 커밋하고 올린 뒤 Ina 다시 시작

`tts-ming/Ming-3.0-tts`는 원본 저장소의 c88c023 버전에서 합성에 필요한 코드만 가져온 것이며, 그 폴더의 `LICENSE`를 따릅니다.
