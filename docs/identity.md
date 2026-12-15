# 목소리·얼굴 확인

등록한 사람이 부를 때만 깨어나게 하는 기능입니다. **지금은 둘 다 꺼져 있습니다.**

녹음과 사진은 저장하지 않고, 특징을 나타내는 숫자만 `runtime` 폴더에 보관합니다. 이 PC 밖으로 보내지 않습니다. 녹음이나 사진으로 통과할 수 있으므로 **보안 인증으로 쓰지 마세요.**

## 목소리

1. 모델을 준비합니다.

   ```powershell
   python -s -m setup.setup_speaker
   ```

2. 평소 부르는 자리에서 등록합니다. Enter를 눌러야 녹음이 시작됩니다.

   ```powershell
   python -s -B -m setup.enroll_voice enroll-styles
   ```

   평소 목소리, 낮고 굵은 목소리, 어두운 목소리를 10번씩 모두 30번 등록합니다. 10번 중 앞 5번은 문장을 읽고, 뒤 5번은 "이나"만 부릅니다.

3. `speaker_verification`을 `true`로 바꾸고 다시 시작합니다.

| 명령 (`python -s -B -m setup.enroll_voice ...`) | 하는 일 |
|---|---|
| `enroll-styles` | 세 가지 목소리 등록(30번) |
| `enroll` | 한 가지 목소리만 등록(10번) |
| `enroll-wake` | `enroll`로 등록한 뒤 "이나" 부르기만 다시 등록(5번) |
| `status` | 등록 상태 보기 |

중간에 그만두거나 검사를 통과하지 못하면 예전 등록이 그대로 남습니다.

| 설정 | 값 | 뜻 |
|---|---|---|
| `speaker_verification` | `false` | 부를 때 목소리 확인 |
| `speaker_verify_conversation` | `false` | 대화하는 동안에도 확인 |
| `speaker_threshold` | `0.6` | 높을수록 엄격합니다. 본인이 자주 거절되면 낮춥니다 |

## 얼굴

부르는 소리가 들렸을 때만 카메라를 잠깐 켜서 확인하고 바로 끕니다.

1. 모델을 준비합니다(약 37MB).

   ```powershell
   python -s -m setup.setup_face
   ```

2. 얼굴을 등록합니다(약 20초).

   ```powershell
   python -s -m setup.enroll_face enroll
   ```

3. `face_verification`을 `true`로 바꾸고 다시 시작합니다.

`enroll_face`에는 `test`(알아보는지 확인), `status`(상태 보기), `remove`(등록 지우기)도 있습니다.

| 설정 | 값 | 뜻 |
|---|---|---|
| `face_verification` | `false` | 부를 때 얼굴 확인 |
| `face_mode` | `fallback` | `required`는 항상 얼굴이 보여야 하고, `fallback`은 목소리 확인에 실패했을 때만 얼굴을 봅니다 |
| `face_check_seconds` | `3.0` | 카메라를 켜 두는 최대 시간(초) |
| `face_threshold` | (없음) 0.42 | 높을수록 엄격합니다 |
| `camera_index` | `0` | 카메라 번호 |

- 목소리 확인이 꺼져 있으면 `fallback`도 항상 얼굴을 요구합니다.
- 어둡거나 멀거나 마스크를 쓰면 본인도 거절될 수 있습니다.
- 손 들기 호출(`wake_motion`)과 함께 쓸 수 없습니다.

## 쓰는 모델

- 목소리: [CAM++ (sherpa-onnx)](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)
- 얼굴: [YuNet, SFace (OpenCV Zoo)](https://github.com/opencv/opencv_zoo)
