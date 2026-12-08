# Araya (아라야) — Discord AI 음성 대화 봇 (Render 무료 티어 대응판)

**아라야(Araya)**는 Discord 음성 채널에서 사용자의 목소리를 실시간으로 수신해 **`아라야`** 호출어로 반응하고, **Google Gemini API**와 **Gemini TTS**로 귀엽고 자연스러운 한국어 음성 대화를 나누는 Discord AI 음성 비서 봇입니다.

이 버전은 **Render 무료 티어(Free Web Service, 512MB RAM)**에서 그대로 빌드·배포·헬스체크를 통과할 수 있도록 최적화되어 있습니다.

---

## Render 무료 티어 최적화 포인트

1. **초경량 내장 HTTP 헬스체크 서버 (`utils/health_server.py`)**
   - Render 무료 티어는 **Background Worker가 아닌 Web Service만 무료**로 제공하며, `0.0.0.0:$PORT` 바인딩과 HTTP 200 응답이 필수입니다.
   - 추가 프레임워크(FastAPI/Flask 등) 없이 Python 표준 `asyncio`만으로 `GET /health` (`200 OK`) 및 `GET /` (봇 상태 JSON) 엔드포인트를 같은 이벤트 루프에서 실행해 RAM 소모를 최소화했습니다.
2. **512MB RAM 메모리 최적화**
   - `Dockerfile`에 `MALLOC_ARENA_MAX=2` 설정으로 glibc 메모리 단편화를 억제합니다.
   - 기본 `STT_ENGINE=google` 경량 엔진을 사용하여 로컬 Whisper 모델 로딩으로 인한 메모리 초과(OOM)를 원천 차단합니다.
   - 임시 TTS 오디오 파일은 재생 직후 즉시 삭제됩니다.
3. **Render 무료 티어 제약사항 안내 (필독)**
   - **15분 유휴 슬립(Spin-down)**: Render Free Web Service는 외부 HTTP 요청이 15분 동안 없으면 인스턴스를 절전 모드로 전환합니다. 절전 시 Discord 연결이 끊어지며, `https://<내-render-주소>.onrender.com/health`에 접속하면 약 30~60초 내에 다시 기동됩니다. (월 750 무료 인스턴스 시간 한도 제공)
   - **임시 파일시스템(Ephemeral Disk)**: Render 무료 티어는 Persistent Disk를 지원하지 않으므로, 재배포 또는 절전 후 재기동 시 `data/conversations.db`의 대화 기록은 초기화됩니다. 24시간 무중단 운영과 영구 대화 기록 저장이 필요해지면 `render.yaml`의 `type: worker`, `plan: starter`로 전환하고 Persistent Disk를 연결하면 됩니다.
   - **공유 CPU (0.1 CPU)**: 동시 발화가 매우 많은 대형 서버보다는 소규모 친목/개인 서버 음성 대화에 가장 쾌적합니다.

---

## 프로젝트 구조

```text
araya/
├── main.py                  # Render 헬스체크 서버 + Discord 봇 동시 실행 및 안전 종료
├── config.py                # 환경변수 로드 (Render PORT 자동 감지 포함)
├── requirements.txt         # 512MB RAM 최적화 Python 의존성
├── Dockerfile               # FFmpeg / libopus / libsodium / MALLOC_ARENA_MAX 포함
├── render.yaml              # Render Free Web Service Blueprint (plan: free)
├── .env.example             # 환경변수 템플릿
├── .gitignore               # .env / DB / 임시 오디오 제외
├── README.md                # Render 무료 티어 배포 및 사용 가이드
├── bot/
│   ├── discord_client.py    # ArayaBot, Opus 로더, 슬래시 명령어 동기화
│   ├── commands.py          # /입장, /퇴장 슬래시 명령어 전용
│   └── voice_manager.py     # 음성 세션, 호출어/후속 발화/중복/에코 파이프라인
├── audio/
│   ├── receiver.py          # discord-ext-voice-recv 사용자별 실시간 PCM 수신
│   ├── vad.py               # WebRTC VAD + RMS 에너지 폴백
│   ├── wake_word.py         # 한글 자모 유사도 '아라야' 호출어 감지기
│   ├── stt.py               # 경량 한국어 STT 엔진
│   ├── tts.py               # Gemini TTS + 선택적 Edge TTS 대체 엔진
│   └── player.py            # 문장 분할 파이프라인 FFmpeg 재생기 & 에코 억제
├── ai/
│   ├── gemini_client.py     # 아라야 페르소나 & 멀티 모델 자동 전환
│   ├── model_manager.py     # 텍스트 모델 우선순위·쿨다운·무료 티어 보호
│   ├── tts_manager.py       # TTS 전용 별도 할당량·통계 관리
│   └── conversation.py      # SQLite 기반 (guild_id, user_id) 대화 기록 분리
├── utils/
│   ├── health_server.py     # Render Free Web Service용 초경량 HTTP /health 서버
│   ├── logger.py            # 토큰/API 키 자동 마스킹 로거
│   └── audio_utils.py       # 48k→16k 리샘플링, WAV 변환, 문장 분할, 임시파일 정리
└── tests/
    └── test_araya_core.py   # 핵심 모듈 자동 단위 테스트
```

---

## 빠른 배포 가이드 (GitHub + Render 무료 티어)

### 1. Discord 봇 및 Gemini API 키 준비
1. [Discord Developer Portal](https://discord.com/developers/applications) → **New Application** (`Araya`) → **Bot** 탭에서 토큰 발급 (`DISCORD_TOKEN`)
2. **OAuth2 → URL Generator** → Scopes: `bot`, `applications.commands` / Permissions: `Connect`, `Speak`, `Use Voice Activity`, `View Channels`, `Send Messages` 선택 후 서버에 초대
3. [Google AI Studio](https://aistudio.google.com/) → **Create API key**로 무료 티어 키 발급 (`GEMINI_API_KEY`)

### 2. GitHub 업로드
```bash
cd araya
git init
git add .
git commit -m "Initial commit: Araya Discord AI voice bot (Render Free Tier)"
git branch -M main
git remote add origin https://github.com/<내-아이디>/araya.git
git push -u origin main
```

### 3. Render 무료 티어 배포 (신용카드 없이 가능)
1. [Render Dashboard](https://dashboard.render.com/) 접속 → **New + → Blueprint** 선택
2. 방금 올린 `araya` GitHub 저장소 연결 (`render.yaml`의 `type: web`, `plan: free`, `healthCheckPath: /health` 자동 인식)
3. 환경변수 입력:
   - `DISCORD_TOKEN`: Discord 봇 토큰
   - `GEMINI_API_KEY`: Gemini API 키
4. **Apply** 클릭 → Docker 빌드 완료 후 `https://<서비스명>.onrender.com/health`에서 `OK`가 뜨면 봇이 온라인 상태가 됩니다.

### 4. 로컬 실행 및 테스트
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# .env에 DISCORD_TOKEN, GEMINI_API_KEY 입력

# 단위 테스트 실행
python -m unittest discover -s tests -v

# 봇 실행
python main.py
```

---

## 사용 방법
1. Discord 음성 채널에 접속합니다.
2. 채팅창에 `/입장`을 입력합니다.
3. **"아라야, 오늘 저녁 뭐 먹을까?"** 또는 **"아라야"** (잠시 후) **"재미있는 이야기 해줘"** 라고 말합니다.
4. 대화를 마치면 `/퇴장`을 입력합니다.
