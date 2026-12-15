# 설정

`ina_settings.json`을 고치고 저장한 뒤 Ina를 다시 시작하면 적용됩니다. 표의 값은 지금 설정된 값이고, "(없음)"은 파일에 적지 않아 기본값으로 동작하는 항목입니다.

## Claude

| 이름 | 값 | 뜻 |
|---|---|---|
| `claude_model` | `claude-opus-5-5` | 대화에 쓰는 모델. 더 빠르게 하려면 `claude-sonnet-5-5`나 `claude-haiku-5-5` |
| `claude_effort` | `low` | 얼마나 깊이 생각할지. `low`, `medium`, `high`, `xhigh`, `max`. 낮을수록 빨리 답합니다 |
| `claude_fallbacks` | `true` | 모델이 답을 거절하면 다른 모델로 이어서 시도 |
| `search_effort` | `medium` | 검색할 때의 노력 수준 |
| `background_task_model`, `search_model`, `browser_model`, `desktop_control_model`, `desktop_vision_model` | (없음) | 일마다 다른 모델을 쓰고 싶을 때. 없으면 `claude_model` |

## 작업

| 이름 | 값 | 뜻 |
|---|---|---|
| `background_tasks_enabled` | `true` | 시간이 걸리는 일을 에이전트에게 맡기기 |
| `background_task_timeout` | `900` | 작업 하나의 제한 시간(초) |
| `background_task_workers` | (없음) 4 | 함께 진행할 작업 수. 최대 8 |
| `browser_step_limit` | `12` | 웹 조작을 한 번 부를 때의 최대 동작 수 |
| `browser_task_timeout` | `60` | 웹 조작 한 번의 제한 시간(초). 승인 창을 읽는 시간은 빼고 셉니다 |
| `desktop_step_limit` | (없음) 20 | PC 조작을 한 번 부를 때의 최대 동작 수 |
| `desktop_task_timeout` | (없음) 120 | PC 조작 한 번의 제한 시간(초) |
| `document_folders` | (없음) | 문서를 찾을 폴더 추가. 예: `["D:\\업무"]` |
| `pc_shutdown_delay_seconds` | (없음) 30 | "PC 종료해"라고 한 뒤 꺼지기까지의 시간(초) |

## Chrome

| 이름 | 값 | 뜻 |
|---|---|---|
| `browser_mode` | `chrome_extension` | 연결 방식. 연결 설정 창이 확인을 마치면 자동으로 바뀝니다 |
| `browser_profile_name`, `browser_profile_directory` | | 쓸 Chrome 프로필의 이름과 폴더. 둘이 맞지 않으면 다른 프로필로 대신하지 않고 멈춥니다 |
| `browser_user_data_dir` | | Chrome 사용자 데이터 폴더 |

## 호출

| 이름 | 값 | 뜻 |
|---|---|---|
| `wake_voice`, `wake_motion`, `wake_clap` | `true`, `false`, `false` | 이름, 손 들기, 박수로 부르기 |
| `wake_phrases` | 이나, 이나야, 헤이 이나, ina, hey ina | 호출로 인정할 말 |
| `wake_hotwords` | 이나, 이나야 | 받아쓰기 모델에 주는 힌트 |
| `wake_name_confirmation` | `true` | 힌트 없이 한 번 더 들어 보고 깨어나기. `false`면 빨라지지만 잘못 깨어날 수 있습니다 |
| `wake_confirmation_model` | `small` | 한 번 더 들을 때 쓰는 모델. `base` 또는 `small` |
| `wake_name_tolerance` | `0` | 비슷하게 들린 말도 이름으로 볼지. 0은 정확히 같을 때만, 1.0까지 올릴 수 있습니다 |
| `wake_cooldown_seconds` | `2` | 대화가 끝난 뒤 다시 부를 수 있을 때까지의 시간(초) |
| `wake_cpu_threads` | `4` | 호출어 분석에 쓰는 CPU 스레드 수 |
| `clap_rms` | `0.04` | 박수 감도. 낮을수록 작은 소리에 반응 |
| `motion_hold_seconds`, `motion_fps` | `1.0`, `8` | 손을 들고 있을 시간(초), 카메라 확인 빈도 |
| `motion_visibility`, `motion_raise_margin`, `motion_retry_seconds` | `0.65`, `0.08`, `5` | 손 들기 판정 기준, 카메라 오류 뒤 다시 시도할 시간(초) |

목소리·얼굴 확인 설정은 [등록 안내](identity.md)에 있습니다.

## 듣기

| 이름 | 값 | 뜻 |
|---|---|---|
| `microphone_device`, `speaker_device` | `1`, `3` | 쓸 장치 번호. `python -m sounddevice`로 볼 수 있습니다 |
| `voice_detector` | `silero` | 말소리를 가려내는 방식. 팬이나 에어컨 소음에 강합니다. `webrtc`는 조용한 곳용 |
| `speech_gate`, `speech_gate_min_seconds` | (없음) `true`, 0.2 | 기침이나 키보드처럼 말이 아닌 소리 무시하기, 말로 인정할 최소 길이(초) |
| `speech_silence_seconds` | `0.6` | 이만큼 조용하면 말이 끝난 것으로 봅니다(초) |
| `voice_idle_seconds` | `120` | 말이 없을 때 대화를 끝내기까지의 시간(초) |
| `barge_in_min_seconds` | `0.35` | 말을 끊었다고 볼 최소 길이(초). 자기 목소리에 멈추면 올리고, 끼어들기 어려우면 내립니다 |
| `echo_backend` | `webrtc` | 스피커에서 나온 이나 목소리를 지우는 방식. `reference`는 예전 방식 |
| `echo_double_check` | `true` | 지운 뒤에도 이나 목소리와 닮은 소리를 한 번 더 거르기 |
| `active_transcription_enabled` | `true` | 대화를 더 정확한 모델로 받아쓰기 |
| `active_transcription_model` | `small` | 대화 받아쓰기 모델. `base`는 빠르지만 덜 정확합니다 |
| `speech_language` | `ko` | 받아쓸 언어. `auto`는 언어를 알아맞히지만 두 배쯤 걸립니다 |
| `local_first_pass` | `false` | 빠른 받아쓰기를 먼저 한 번 더 하기 |

## 말하기

| 이름 | 값 | 뜻 |
|---|---|---|
| `voice_engine` | `ming` | `ming`은 이 PC의 그래픽카드로 만든 목소리, `sapi`는 Windows 기본 음성 |
| `voice_persona` | | 이나의 말투와 성격을 적은 글 |
| `ming_steps` | `10` | 소리를 다듬는 횟수. 5, 7, 8, 10, 12, 16 중 하나. 클수록 느립니다 |
| `ming_python` | (없음) | 목소리 서버를 실행할 Python 경로 |
| `voice_tight_endings` | `true` | 문장 앞뒤의 긴 무음 자르기. 말소리는 그대로 둡니다 |
| `voice_ending_speed` | `1.0` | 문장 끝을 빠르게 말하기. 1.0은 끔. 켜면 기계음이 섞일 수 있습니다 |
| `voice_name`, `voice_rate` | `Heami`, `2` | Windows 음성의 이름과 빠르기(-10~10) |

**목소리를 바꾸려면** `tts-ming/voice`의 `voice.wav`(기준 목소리)와 `voice.txt`(그 녹음이 말한 문장)를 바꿉니다. 부르면 나오는 대답 소리는 `ready.wav`입니다. 이 파일을 지우면 새 목소리로 다시 만듭니다.

```powershell
python -s -m setup.prepare_voice
```

## 화면과 채팅

| 이름 | 값 | 뜻 |
|---|---|---|
| `visual_enabled` | `true` | 바탕화면 구체 보이기 |
| `visual_fps`, `visual_idle_fps` | `30`, `20` | 대화할 때와 기다릴 때의 초당 화면 수 |
| `chat_hotkey` | `ctrl+alt+i` | 채팅 창 단축키. 빈 값이면 쓰지 않습니다 |
| `chat_speak` | `false` | 글로 물어도 소리로 답하기 |
| `chat_on_top` | `true` | 채팅 창을 항상 위에 두기 |
| `text_only` | `false` | 마이크를 끄고 글로만 대화하기 |

`chat_speak`와 `text_only`는 창에서 바꾼 값이 먼저 적용됩니다.

## 위치와 기억

| 이름 | 값 | 뜻 |
|---|---|---|
| `search_use_location` | `true` | 지역을 말하지 않은 질문에 현재 위치 쓰기 |
| `location_weather_consent` | `true` | 예보를 볼 때 위치를 Open-Meteo에 보내도 되는지 |
| `location_place_consent` | `true` | 지명을 알아낼 때 위치를 OpenStreetMap에 보내도 되는지 |
| `search_country`, `search_timezone` | `KR`, `Asia/Seoul` | 검색 결과의 기준 지역 |
| `memory_enabled` | `true` | 대화에서 알게 된 것을 짧게 기억하기 |
| `memory_max_chars`, `memory_max_items` | `6000`, `80` | 이보다 많아지면 비슷한 것끼리 합칩니다 |

위치는 Windows가 알려 주는 값을 약 100m 단위로 줄여 쓰고, 최대 5분 동안만 메모리에 둡니다. 위치를 알 수 없으면 짐작하지 않고 물어봅니다.

기억은 `memory/ina_memory.json`에 저장합니다. 실제로 하신 말에 근거가 있는 것만 적습니다. 비밀번호, 인증번호, 신분증, 카드, 계좌, 전화번호, 현재 위치는 적지 않고, 건강이나 종교처럼 민감한 내용은 직접 부탁하실 때만 적습니다.

## 연결

| 이름 | 값 | 뜻 |
|---|---|---|
| `realtime_connect_on_wake` | `true` | 부르자마자 Claude 연결을 준비해 첫 대답을 빠르게 하기 |
| `realtime_idle_timeout` | `30` | 답이 오지 않을 때 기다리는 시간(초) |
| `realtime_total_timeout` | `180` | 답 하나의 제한 시간(초) |
| `standby_stops_media` | (없음) `false` | 대화를 끝낼 때 이나가 연 탭의 소리도 멈추기 |
