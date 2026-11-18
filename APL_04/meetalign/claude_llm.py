"""유료 Claude API 호출. .env의 USE_PAID_MODEL=true일 때 services._generate가 이 모듈을 가장 먼저 부른다.

services.py의 다른 LLM 호출(Gemini·Groq·Ollama)은 urllib로 직접 요청을 보내지만, Claude는 공식 SDK(anthropic)를
쓴다 — 재시도·타임아웃·스트리밍을 SDK가 맡는다. 그래서 이 파일에 따로 둔다.

호출하는 쪽(services._generate)은 실패를 OSError로만 구분한다(실패하면 다음 LLM으로 넘어가고, 화면은
OSError를 잡아 가짜 응답이나 안내 문구를 띄운다). 그래서 SDK 예외·답변 거절·빈 응답을 모두 OSError로 바꿔 올린다.

환경변수:
- USE_PAID_MODEL: true/1/yes면 켜진다.
- ANTHROPIC_API_KEY: SDK가 직접 읽는다(https://platform.claude.com 에서 발급).
- CLAUDE_MODEL: 기본 claude-sonnet-5-5.
- CLAUDE_EFFORT: low|medium|high|xhigh|max. 비우면 모델 기본값(Sonnet 5.5는 high). 생각에 쓴 토큰도 출력 요금으로
  청구되므로 비용을 줄이려면 낮춘다.
- CLAUDE_TIMEOUT: 응답 대기 초. 기본 300. SDK가 일시 오류를 두 번까지 다시 보내므로 최악의 대기는 이 값의 세 배다.
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_TIMEOUT_SECONDS = 300
# 긴 회의 전사본에서 결정 항목을 JSON으로 뽑으면 출력이 길다. 큰 max_tokens는 스트리밍으로 받아야
# HTTP 타임아웃에 걸리지 않는다(get_final_message로 한 번에 받는다).
MAX_TOKENS = 64000
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
# 안전 분류기가 답변을 거절하면 서버가 같은 요청을 권장 대체 모델로 다시 돌린다.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client = None


def enabled():
    return os.environ.get("USE_PAID_MODEL", "").strip().lower() in ("1", "true", "yes")


def model_name():
    return os.environ.get("CLAUDE_MODEL", "").strip() or DEFAULT_MODEL


def _get_client():
    # 클라이언트는 연결 풀을 들고 있으므로 한 번만 만든다. import를 여기서 하는 이유: 패키지가 없는
    # 환경(USE_PAID_MODEL을 쓰지 않는 개발자)에서도 서버가 뜨게 하기 위함이다.
    global _client
    if _client is None:
        import anthropic

        timeout = float(os.environ.get("CLAUDE_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))
        _client = anthropic.Anthropic(timeout=timeout)
    return _client


def generate(prompt):
    """프롬프트 하나를 보내고 답변 텍스트를 돌려준다. 실패는 모두 OSError.

    temperature는 받지 않는다 — Sonnet 5.5는 기본값이 아닌 temperature를 보내면 400을 돌려준다.
    """
    try:
        import anthropic
    except ImportError as error:
        raise OSError("anthropic 패키지가 없습니다: pip install anthropic") from error

    params = {
        "model": model_name(),
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }
    effort = os.environ.get("CLAUDE_EFFORT", "").strip().lower()
    if effort in EFFORT_LEVELS:
        params["output_config"] = {"effort": effort}
    elif effort:
        logger.warning("CLAUDE_EFFORT=%s는 쓸 수 없는 값이라 모델 기본값을 씁니다", effort)

    try:
        with _get_client().beta.messages.stream(**params) as stream:
            message = stream.get_final_message()
    except anthropic.APIStatusError as error:
        raise OSError("Claude HTTP %d: %s" % (error.status_code, error.message)) from error
    except anthropic.APIConnectionError as error:
        # APITimeoutError도 여기에 속한다.
        raise OSError("Claude 연결 실패: %s" % error) from error
    except anthropic.APIError as error:
        raise OSError("Claude 오류: %s" % error) from error

    if message.stop_reason == "refusal":
        category = getattr(message.stop_details, "category", None) if message.stop_details else None
        raise OSError("Claude가 답변을 거절했습니다(%s)" % (category or "사유 없음"))
    if message.stop_reason == "max_tokens":
        # 잘린 JSON은 읽을 수 없다. 실패로 올려 다음 LLM에 맡긴다.
        raise OSError("Claude 응답이 최대 길이(%d 토큰)에서 잘렸습니다" % MAX_TOKENS)
    text = "".join(block.text for block in message.content if block.type == "text").strip()
    if not text:
        raise OSError("Claude 응답에 텍스트가 없습니다")
    usage = message.usage
    # 거절 뒤 대체 모델이 답했으면 message.model이 요청한 모델과 다르다.
    logger.info(
        "Claude 토큰(%s): 입력 %s / 출력 %s / 캐시 읽기 %s",
        message.model, usage.input_tokens, usage.output_tokens, getattr(usage, "cache_read_input_tokens", 0) or 0,
    )
    return text
