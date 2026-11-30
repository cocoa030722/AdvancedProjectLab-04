구버전 readme(보존용)

# MeetAlign (합의착시탐지기)

회의 녹음을 올리면 회의록을 정리하고, 팀원들이 서로 다르게 이해한 부분을 짚어주는 서비스입니다.

- 녹음 업로드(파일 업로드 + 마이크 직접 녹음. 회의 화면의 파일 칸 하나로 녹음과 회의 메모 텍스트 파일(.txt, .md)을 함께 올리고, 녹음인지 텍스트인지는 서버가 확장자로 가름) → 네이버 CLOVA Speech로 전사 (매월 무료 20분을 다 쓰거나 호출이 실패하면 Groq Whisper API로, 그마저 없거나 실패하면 로컬 Whisper로 자동 전환, Windows/Mac 모두 지원) → 상용 LLM(Gemini API)으로 회의록 요약 (실패 시 로컬 LLM(Ollama)으로 자동 전환)
- 회의 원문에서 결정을 뽑아 그대로 공개될 확정 문장으로 옮기고, 다르게 이해될 수 있는 결정에는 AI가 가장 추천하는 문장 하나를 붙여 진행자에게 보여줌. 결정 추출·모호 판정과 추천 문장 작성은 LLM을 따로 불러 수행함(추천 호출은 확인이 필요한 항목만 모아, 이미 확정된 결정·회의 앞부분의 제약과 부딪히지 않게 씀). 추천 문장의 빈칸(담당·기한·범위)은 회의 날짜·참석자·마감일·지난 회의 안건을 근거로 AI가 채우고, 무엇을 근거로 채웠는지 서버가 검증해서 **짐작으로 채운 값만 진행자 화면에 강조 표시**(원문·회의 정보에서 온 값은 표시하지 않음). 근거를 그대로 옮겨 쓴 문장, 새로 채운 것이 없는 문장, 다른 결정과 겹치는 문장은 한 번 다시 쓰게 하고 그래도 걸리면 추천을 버려 '직접 쓰기'로 보냄. 진행자는 추천 문장을 고르거나 직접 쓰거나 다음 회의로 넘기거나 뺄 수 있고, 모든 항목을 고르지 않아도 공개할 수 있음 — 그대로 공개 항목은 '직접 쓰기' 칸의 문장으로 공개되고, 고르지 않은 확인 필요 항목은 빠짐
- 실시간 회의 세션: 진행자가 회의 화면에서 "실시간 녹음 시작"을 누르면 녹음을 말이 끊기는 지점(최대 15초)에서 잘라 바로 전사해 '회의 기록' 칸에 회의록처럼(왼쪽에 시각, 같은 분의 말은 한 문단) 쌓고(높이가 제한된 스크롤 칸, 화면을 떠났다 돌아와도 처음부터 보임), 판단 딜레이 시간마다(기본 15초, 진행자가 '애매한 점' 아래 슬라이더로 5~60초 조정. 일시정지할 때도) AI가 지금까지의 녹취 전체로 맥락을 잡고 새로 들어온 말이 건드린 안건에서 생긴 애매한 점을 회의 뒤 결정 확인과 같은 점검표로 찾아(방금 한 말 두어 개는 바로 뒤에 답이 이어질 수 있어 다음 확인 때 판단하고, 같은 문제는 표현이 달라도 한 번만 올림. 앞에서 안 된다고 한 요일·시간과 겹치는 일정 제안, "이따 단톡에서 정해요" 같은 미룸은 AI 모델이 놓쳐도 규칙으로 짚음) 가운데 대화창에 "안건 · 애매한 표현 · 설명"으로 짧게 올림(실시간은 가벼운 모델(이름에 lite가 든 Gemini 모델, LIVE_GEMINI_MODEL로 지정 가능)로 하는 빠른 일차 판단이고, 놓친 것과 세세한 애매함은 회의 뒤 결정 확인이 큰 모델로 다시 봄). 팀원은 같은 세션에 들어와 녹취와 애매한 점을 함께 보고, 진행자가 체크한 애매함은 "(처리됨)"으로 표시되며 회의 뒤 결정 추출에서 다시 묻지 않음. 잘못 짚은 애매함은 진행자가 오른쪽 위 ×로 지울 수 있고, 지운 것은 다음 분석에서 다시 올리지 않음. 일시정지·이어서 녹음이 되고, 녹음을 종료하지 않은 채 회의를 종료해도 세션을 함께 끝내 녹음을 처리함. 녹음을 종료하면 조각 녹음을 하나로 합쳐 회의 화면의 '회의 파일'에 "실시간 녹음 · 등록됨"으로 올림(직접 올린 녹음·텍스트 파일과 같은 목록이고 줄마다 종류가 붙음) — "제출하고 회의록 만들기"를 누르면 다른 업로드와 함께 화자 분리를 포함한 통합 전사본과 회의록을 만듦(이후 흐름은 녹음을 올렸을 때와 같음)
- 공개하거나 공개 뒤에 확정 문장을 고치면 회의 참석자(회의를 만들 때 고르고, 진행자가 회의 화면에서 바꿀 수 있음)에게 알림이 감. 상단 알림 아이콘·회의 목록의 "새 결정"/"수정됨" 배지·회의 화면 안내로 보이고, 결정 화면을 열면 읽은 알림은 자동으로 지워짐. 여러 번 고쳐도 안 읽은 알림은 회의당 하나만 남음
- 결정 화면(진행자·팀원)은 한 항목씩 넘겨 보며, 녹취 원문 창에서 그 결정의 근거 문장을 하이라이트해 보여줌. 같은 문장이 원문에 여러 번 나오면 결정 내용과 가장 가까운 자리를 진하게, 나머지는 점선으로 표시
- 익명 질문(질문한 본인만 답변을 볼 수 있음), 팀 초대 코드 등 지원

## 데이터 프라이버시

회의 녹음 전사(STT)는 네이버 CLOVA Speech를 설정하면 **녹음 파일이 네이버 클라우드 서버로 전송**되고, Groq를 설정하면(CLOVA 다음 순위) **녹음 파일이 Groq 서버로 전송**됩니다. 이번 달 CLOVA 무료 사용량을 다 썼거나 호출이 실패한 녹음, Groq도 없거나 실패한 녹음, 그리고 둘 다 설정하지 않은 경우에는 로컬 Whisper(faster-whisper 또는 mlx-whisper)로 처리되어 녹음 파일이 외부로 나가지 않습니다. 민감한 회의는 CLOVA·Groq 설정 없이 로컬 Whisper만으로 실행하는 것을 권장합니다.

회의록 요약, 결정 사항 추출, 대화창 답변은 상용 LLM 서비스(Gemini API)로 처리되며, 실패 시 로컬 모델(Ollama)을 통해 처리됩니다(`OLLAMA_MODEL`을 설정한 경우).
Gemini를 사용하면 **전사본과 회의록 내용이 Google 서버로 전송**됩니다. 무료 API 키는 입력 데이터가 Google 서비스 개선에 사용될 수 있으므로, 민감한 회의는 Gemini 설정 없이 Ollama만으로 실행하는 것을 권장합니다.

## 실행 방법

```bash
git clone https://github.com/cocoa030722/AdvancedProjectLab-04.git
cd AdvancedProjectLab-04
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd APL_04
python manage.py migrate
python manage.py runserver
```

브라우저에서 http://127.0.0.1:8000 접속 후 회원가입하면 바로 써볼 수 있습니다.

위 과정만으로는 녹음 업로드 시 전사·요약이 **가짜(고정) 응답**으로 나옵니다(화면과 흐름은 전부 동일하게 작동). 실제 LLM/STT로 동작시키려면 프로젝트 루트에 `.env` 파일을 만들고 필요한 환경변수를 적습니다(`.env`는 `.gitignore`에 포함되어 커밋되지 않습니다):

```bash
# .env
GEMINI_API_KEY=발급받은_API_키        # https://aistudio.google.com 에서 무료 발급
GEMINI_MODEL=사용할_모델_ID
OLLAMA_MODEL=qwen2.5:7b               # (선택) Gemini 실패 시 사용할 로컬 모델
CLOVA_SPEECH_INVOKE_URL=콘솔의_Invoke_URL   # 네이버 클라우드 CLOVA Speech (아래 STT 설정 참고)
CLOVA_SPEECH_SECRET_KEY=콘솔의_Secret_Key
GROQ_API_KEY=발급받은_API_키                # (선택) CLOVA 다음 순위. https://console.groq.com 에서 무료 발급
FASTER_WHISPER_MODEL=large-v3-turbo        # CLOVA·Groq 모두 없거나 실패 시 쓸 로컬 Whisper (Windows 포함 모든 OS)
```

서버는 시작할 때 `APL_04/.env`와 저장소 루트의 `.env`를 자동으로 읽습니다(APL_04가 우선). 모든 항목의 설명은 `APL_04/.env.example`에 있으니 복사해서 채우세요: `copy APL_04\.env.example APL_04\.env`. 터미널에서 먼저 지정한 환경변수(`$env:KEY="값"`)는 `.env`보다 우선하므로 일시적으로 바꿔 쓸 수 있습니다.

| 환경변수 | 설명 |
|---|---|
| `GEMINI_API_KEY`, `GEMINI_MODEL` | 둘 다 있으면 Gemini API 사용 (모델 ID는 필수, 기본값 없음). 쉼표로 여러 모델을 적으면 앞에서부터 시도하고 모두 실패하면 Groq(`GROQ_LLM_MODEL` 설정 시) → Ollama로 넘어감 — 무료 한도는 모델마다 따로라서 예: `gemini-3.8-flash,gemini-3.5-flash`. 키 하나로 여러 모델을 쓸 수 있음 |
| `GEMINI_TIMEOUT` | (선택) Gemini 응답 최대 대기 시간(초), 기본 60. 응답이 없으면 다음 Gemini 모델로(마지막 모델은 한 번 더 기다림), 모두 안 되면 Groq → Ollama로 넘어감 |
| `GROQ_LLM_MODEL` | (선택) `GROQ_API_KEY`와 함께 있으면 Gemini 다음, Ollama 앞 단계로 Groq의 LLM을 씀(전사와 같은 키). 모델 ID는 Groq 콘솔의 무료 모델 목록에서 확인 |
| `GEMINI_COOLDOWN` | (선택) 실패한 Gemini 모델을 건너뛰는 시간(초), 기본 600. 모든 모델을 건너뛰는 중이면 바로 다음 단계(Groq → Ollama)를 씀(둘 다 없으면 다시 시도). `0`이면 매번 모든 모델을 시도 |
| `OLLAMA_MODEL` | Gemini 설정이 없으면 Ollama만 사용, 있으면 Gemini 실패 시 예비로 사용. [Ollama](https://ollama.com) 설치 후 `ollama pull gemma3:4b` (GPU 메모리 4GB 노트북에서 결정 사항 추출 비교 시 가장 나았음) |
| `OLLAMA_TIMEOUT` | (선택) Ollama 응답 대기 시간(초), 기본 300. 큰 모델로 긴 회의를 추출하면 늘림 |
| `CLOVA_SPEECH_INVOKE_URL`, `CLOVA_SPEECH_SECRET_KEY` | 둘 다 있으면 네이버 CLOVA Speech로 전사. 이번 달 무료 사용량이 남아 있을 때만 호출 |
| `CLOVA_SPEECH_FREE_MINUTES` | (선택) 한 달에 CLOVA로 보낼 최대 분량(분), 기본 20(Free 플랜 무료 제공량). 유료(Basic) 플랜이면 크게 올려서 사용 |
| `CLOVA_SPEECH_DIARIZATION` | (선택) `1`이면 화자 구분을 켜서 전사본을 "화자 A: …" 줄로 나눔. Basic 플랜에서는 화자인식이 따로 과금됨 |
| `GROQ_API_KEY` | (선택) 있으면 CLOVA 무료 사용량 소진·실패 시 Groq의 Whisper API로 전사. 화자 구분은 지원하지 않음 |
| `GROQ_MODEL` | (선택) 기본 `whisper-large-v3-turbo`. 더 정확하지만 느린 `whisper-large-v3`로 바꿀 수 있음 |
| `FASTER_WHISPER_MODEL` | 로컬 Whisper(모든 OS). `pip install faster-whisper`, 예: `large-v3-turbo` (첫 전사 때 약 1.6GB 자동 다운로드). ffmpeg 불필요 |
| `FASTER_WHISPER_DEVICE`, `FASTER_WHISPER_COMPUTE_TYPE` | (선택) 기본 `auto`(NVIDIA GPU가 되면 GPU, 아니면 CPU) / `default`. CPU만 쓸 때는 `int8`이 빠름 |
| `MLX_WHISPER_MODEL` | (Apple Silicon Mac 전용, 설정 시 faster-whisper보다 우선) `pip install mlx-whisper` + ffmpeg, 예: `mlx-community/whisper-large-v3-turbo` |

LLM/STT 환경변수를 하나도 설정하지 않으면 자동으로 가짜 응답 모드로 동작하므로, 화면만 보여줄 목적이라면 생략해도 됩니다.

> Gemini 무료 등급은 응답에 수십 초~몇 분이 걸리거나, 요청이 몰릴 때 일시적 오류(429/503)가 날 수 있습니다. 일시적 오류는 한 번만 다시 시도하고, 응답 지연(기본 60초)이나 하루 한도 초과·키 오류는 바로 다음 Gemini 모델로 넘어갑니다. Gemini 모델이 모두 실패하면 Groq(`GROQ_LLM_MODEL` 설정 시) → Ollama(설정 시) 순으로 넘어가고, 실패한 Gemini 모델은 10분 동안 건너뜁니다. 모두 없으면 가짜 응답으로 대체됩니다. 어느 모델이 응답했는지와 걸린 시간은 서버 터미널에 `LLM 응답: Gemini(...) 12.3초`, `LLM 응답: Groq(...) 3.2초`, `LLM 응답: 로컬 Ollama(...) 8.1초`처럼 표시됩니다.

### STT(전사) 설정

전사 엔진은 다음 순서로 고릅니다. 회의 상세 화면의 녹음 업로드 폼에 지금 어떤 엔진이 쓰이는지와 이번 달 CLOVA 무료 사용량이 표시됩니다.

1. **CLOVA Speech** — `CLOVA_SPEECH_INVOKE_URL`과 `CLOVA_SPEECH_SECRET_KEY`가 있고, 이번 달 사용량 + 이 녹음 길이가 `CLOVA_SPEECH_FREE_MINUTES`(기본 20분) 안에 들어올 때
2. **Groq Whisper API** — `GROQ_API_KEY`가 있고, CLOVA 무료 사용량을 다 썼거나 CLOVA 호출이 실패했거나 CLOVA를 설정하지 않았을 때
3. **로컬 Whisper** — 위 둘 다 없거나 둘 다 실패했을 때. `MLX_WHISPER_MODEL`(Mac) 또는 `FASTER_WHISPER_MODEL`(모든 OS)
4. 셋 다 없으면 가짜 응답 모드

**CLOVA Speech 준비** ([네이버 클라우드 플랫폼](https://www.ncloud.com) 콘솔)

1. Services > AI Services > CLOVA Speech에서 이용 신청 후 **도메인 생성**. 서비스 플랜은 **Free**(계정당 1개, 매월 20분 무료, 삭제 불가)를 고르면 됩니다. 결과 저장용 Object Storage 버킷이 하나 필요합니다.
2. 만든 도메인의 **빌더 > 설정 > 연동 정보**에서 `Secret Key`와 `Invoke URL`을 복사해 `.env`에 넣습니다.
3. 무료 제공량은 네이버 클라우드가 15초 단위로 올림해 계산하므로, 이 프로젝트도 같은 단위로 사용량을 기록합니다(`SttUsage` 테이블, 매월 1일 초기화). 길이를 미리 알 수 없는 파일(브라우저 마이크 녹음 등)은 호출 뒤 응답으로 사용량을 기록하므로 마지막 한 건은 한도를 조금 넘길 수 있습니다. 무료 플랜의 정확한 제공량과 초과 시 동작은 콘솔의 요금 안내에서 확인하세요.
4. 실측(Free 도메인): 24초 음성을 2.5초에 전사했습니다. 다만 합성음 테스트에서 사람 이름 하나가 통째로 빠진 적이 있으니(같은 음성을 Whisper는 정확히 전사), 실제 회의 녹음으로 품질을 한 번 확인해 보세요. 장부(`SttUsage`)는 이 앱이 보낸 호출만 세므로, 콘솔이나 다른 도구로 직접 호출한 분량은 포함되지 않습니다.

**Groq Whisper API 준비** ([console.groq.com](https://console.groq.com))

1. 가입 후 API Keys에서 키를 발급받아 `.env`의 `GROQ_API_KEY`에 넣습니다. 신용카드 등록 없이 바로 쓸 수 있는 무료 등급이 있습니다.
2. Groq가 호스팅하는 모델도 로컬에서 쓰는 것과 같은 Whisper(large-v3-turbo)라서 전사 품질은 로컬과 동일하고, 다만 계산을 Groq 서버에서 빠르게 처리해 줍니다. 공식 모델 페이지 기준 시간당 과금은 \$0.04이고, 무료 등급 한도는 계정마다 다를 수 있으니 가입 후 콘솔의 Limits 페이지에서 확인하세요.
3. Groq 자체는 화자 구분(diarization)을 지원하지 않습니다 — 화자를 구분하려면 아래 **로컬 화자 분리**(`LOCAL_DIARIZATION=1`)를 켜거나 CLOVA(`CLOVA_SPEECH_DIARIZATION=1`)를 쓰세요.
4. 스트리밍(실시간 자막)은 지원하지 않고 파일을 통째로 보낸 뒤 한 번에 결과를 받는 방식이라, 녹음을 다 올린 뒤 전사하는 이 프로젝트의 구조와는 잘 맞습니다.

**로컬 Whisper 준비 (Windows / Linux / Intel Mac)**

```bash
pip install faster-whisper "av<19"  # 모델은 첫 전사 때 자동 다운로드 (large-v3-turbo 약 1.6GB)
# NVIDIA GPU로 돌리려면 (선택) — 설치만 하면 DLL 경로는 자동으로 잡힙니다
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

> `"av<19"`: PyPI의 faster-whisper 1.2.1은 PyAV 19에서 제거된 인자를 아직 쓰고 있어서, 그냥 `pip install faster-whisper`만 하면 전사할 때 `open() got an unexpected keyword argument 'metadata_errors'`로 실패합니다(2026-10 기준). 수정이 들어간 faster-whisper 다음 버전이 나오면 고정을 풀어도 됩니다.

`.env`에 `FASTER_WHISPER_MODEL=large-v3-turbo`를 넣으면 됩니다. GPU가 없거나 CUDA 설정이 안 되면 `FASTER_WHISPER_DEVICE=cpu FASTER_WHISPER_COMPUTE_TYPE=int8`로 CPU에서 돌릴 수 있습니다. 모델이 클수록 정확하지만 느리므로, CPU만 있는 PC에서 긴 회의를 자주 전사한다면 `small`이나 `medium`도 고려해 보세요. 실측(Windows 노트북, RTX 4060 Laptop): `large-v3-turbo`는 GPU에서 24초 음성을 모델 로딩 포함 7초에, `base`는 CPU int8로 4초에 전사했습니다. 첫 실행은 모델 다운로드(1.6GB) 때문에 몇 분 더 걸립니다. Apple Silicon Mac은 기존처럼 `MLX_WHISPER_MODEL`을 쓰는 편이 빠릅니다.

**로컬 화자 분리 (Groq·로컬 Whisper 공통, 모든 OS)**

```bash
pip install sherpa-onnx "av<19"  # 모델(약 47MB)은 첫 화자 분리 때 자동 다운로드. Hugging Face 토큰 불필요, CPU로 동작
```

`.env`에 `LOCAL_DIARIZATION=1`을 넣으면 Groq나 로컬 Whisper로 전사한 결과가 "화자 A: …" 줄로 나뉩니다(CLOVA 화자 분리와 같은 형식). Whisper가 준 문장 구간마다 그 시간에 가장 오래 말한 화자를 붙이는 방식이라, 한 구간 안에서 화자가 바뀌면 더 오래 말한 쪽으로 붙습니다. 화자 분리가 실패해도 전사는 화자 표시 없이 그대로 저장됩니다. 실측(합성 음성 4명, 5분 회의): 화자 수를 알려 주지 않아도 4명을 찾았고 문장 구간 86%에 맞는 화자를 붙였습니다(틀린 것은 대부분 같은 합성 목소리를 높낮이만 바꾼 두 사람). CPU에서 5분 녹음에 약 35초가 걸립니다.

| 환경변수 | 설명 |
|---|---|
| `LOCAL_DIARIZATION` | `1`이면 로컬 화자 분리를 켬. CLOVA로 전사된 녹음에는 적용하지 않음(CLOVA는 `CLOVA_SPEECH_DIARIZATION`) |
| `DIARIZATION_NUM_SPEAKERS` | (선택) 참석 인원을 알면 지정. 비우면 자동 판단 |
| `DIARIZATION_THRESHOLD` | (선택) 자동 판단 기준, 기본 `0.8`. 화자가 실제보다 많이 나뉘면 올리고, 다른 사람이 한 명으로 합쳐지면 내림 |
| `DIARIZATION_MODEL_DIR` | (선택) 모델 저장 위치, 기본 `~/.cache/meetalign/diarization` |

> 새 마이그레이션(0024 결정 근거·알림, 0025 회의 참석자, 0026 읽은 알림 정리)이 추가되었으니 `git pull` 후 서버를 켜기 전에 `python manage.py migrate`를 먼저 실행하세요. 참석자를 고르기 전에 만든 회의는 팀 멤버 전원을 참석자로 봅니다.

## 다른 기기(다른 OS 포함)에서 접속하기

마이크로 직접 녹음하는 기능(`getUserMedia`)은 브라우저 보안 정책상 `https://` 또는 `localhost`에서만 동작합니다. 같은 와이파이의 다른 기기(윈도우 포함)에서 `http://<내부 IP>:8000`처럼 일반 http로 접속하면 화면은 다 보이지만 마이크 녹음 버튼만 안 됩니다(파일 업로드는 정상 작동).

마이크 녹음까지 되게 하려면 [Cloudflare Tunnel](https://github.com/cloudflare/cloudflared)(무료, 계정 불필요)로 https 주소를 만들면 됩니다:

```bash
brew install cloudflared   # 또는 다른 OS용 설치 방법 참고
cloudflared tunnel --url http://localhost:8000
```

터미널에 뜨는 `https://*.trycloudflare.com` 주소로 접속하면 됩니다. 이때 서버를 아래 환경변수와 함께 실행해야 합니다(안 그러면 접속이 막히거나 로그인 시 CSRF 오류가 납니다):

```bash
DJANGO_ALLOWED_HOSTS="localhost,127.0.0.1,.trycloudflare.com" \
DJANGO_CSRF_TRUSTED_ORIGINS="https://*.trycloudflare.com" \
python manage.py runserver 0.0.0.0:8000
```

## 테스트

```bash
cd APL_04
python manage.py test
```

테스트는 실제 LLM/STT를 호출하지 않으므로, 위 환경변수가 설정돼 있어도 그대로 실행하면 됩니다.
