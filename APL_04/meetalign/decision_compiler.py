"""결정 사항 추출 기능(실험 기능) — 확정 문장 후보를 만들고 진행자가 고르게 한다.

AI를 두 번 부른다(추천 문장 검증에 걸리면 한 번 더).
  1. 추출(_compile_prompt): 녹취 원문을 보내고 결정마다
     [안건 한 줄 · 모호 여부 · 왜 갈리나 · 행동 영향 · 원문 근거 · (명확한 항목만) 확정 문장]
     을 한 응답으로 받는다(parse_items).
  2. 추천(decision_recommend): 확인이 필요한 항목만 모아 항목마다 AI가 가장 추천하는 확정 문장 하나와
     채운 값(fills)을 받는다. 추출과 나눈 이유는 그 모듈 머리말에 있다.
  3. 검증(decision_refine): 추천 문장을 규칙으로 되짚고, 걸린 것만 한 번 다시 쓰게 한다.

- 모호한 결정: AI가 "왜 다르게 이해할 수 있나" 한 줄과 그대로 공개될 확정 문장을 가장 추천하는
  것 하나만 만든다(MAX_INTERPRETATIONS = 1). 생성한 문장에는 원문 근거를 따로 붙이지 않는다 —
  원문 근거는 결정 하나에 하나(Decision.evidence)이고 녹취 원문 창의 하이라이트에만 쓴다.
  추천 문장을 미리 선택해 두지는 않는다 — 진행자가 읽고 직접 골라야 모호함이 실제로 정리되기
  때문이다. 진행자가 아무것도 고르지 않고 공개하면 그 결정은 빠진다(views._save_decision_edits).
- 명확한 결정: AI가 확정 문장 하나를 쓰고, 진행자 탭 없이 공개 목록에 들어간다.
- 규칙 안전망(safety_warnings): AI가 '명확'이라 한 항목만 되짚는다. 확정 문장이나 원문 근거에
  모호어·날짜·숫자 충돌이 있거나 확정 문장에 "그쪽/그분" 같은 지시어가 남아 있으면 확인
  필요로 올리고, AI가 쓴 문장을 후보 하나로 보여준다.
  빈칸만으로는 묻지 않는다 — 빈칸 경고가 거의 모든 결정에 붙어 표시가 의미를 잃었기 때문이다.

공개되는 것은 어떤 상태에서나 Decision.final_text 문장 하나다. '다음 회의로 넘김'을 고른
항목도 undecided_sentence()로 문장을 받는다.

※ 블라인드 투표 모드(보류): 팀원 전원이 후보를 블라인드로 동시 선택하고 집계로 판정하는
   방식을 먼저 만들었다가(DecisionVote + tallies_for/judge/finalize) 진행자 확정 모드로
   방향을 바꿨다. 되살릴 때 참고할 구현은 커밋 7eb074a(블라인드 선택 화면)과
   ac6fb89(전원일치/갈림/미결정 판정)에 있다.

※ services.py의 내부(_로 시작하는) 함수에 의존한다. 아래 셋의 이름이나 동작이 바뀌면 이
   모듈도 같이 고쳐야 한다.
   - services._enabled()
       Gemini(GEMINI_API_KEY+GEMINI_MODEL) · Groq(GROQ_API_KEY+GROQ_LLM_MODEL) · Ollama(OLLAMA_MODEL)
       중 하나라도 설정돼 있는지. False면 LLM을 아예 부르지 않고 가짜 응답(FAKE_DECISIONS)으로
       전체 흐름을 시연한다.
   - services._generate_clean(prompt, retries=1, temperature=None)
       프롬프트를 Gemini → Groq → Ollama 순으로 보내고 응답 문자열을 돌려준다. 한국어/영어 외
       언어가 섞이면 재시도 후 None을 주고, 연결 자체가 실패하면 OSError를 올린다.
   - services._normalize_for_match(text)
       공백을 모두 지운 비교용 문자열. 근거 문장이 녹취 원문에 있는지 볼 때 쓴다.
"""

import json
import logging
import re

from django.db import IntegrityError, transaction
from django.utils import timezone

from . import decision_checks, services
from .models import Decision, Interpretation

logger = logging.getLogger(__name__)

# 결정 하나에 보여줄 AI 확정 문장 수. 가장 추천하는 하나만 보여준다 — 후보 여러 개를 읽고 비교하는
# 것이 진행자에게 가장 큰 부담이었고, 고르지 않는 것은 '직접 쓰기'로 언제든 대신할 수 있다.
MAX_INTERPRETATIONS = 1
# 파싱 실패 시 같은 프롬프트로 한 번 더 보내고, 그래도 안 되면 실패 처리한다.
PARSE_RETRIES = 1
# 확인이 필요한 결정 수에는 상한을 두지 않는다. 모호 판정이 AI로 넘어간 뒤에 서버가 앞쪽
# 몇 개만 남기면, 모호하다고 판정된 항목이 진행자 동의 없이 조용히 공개되거나 자동으로
# 이월된다. 상한은 프롬프트로만 유도한다(_compile_prompt).

# 확정 문장에 섞이면 사람마다 다르게 읽는 표현. 팀에서 합의한 목록이라 자동 추출이 아니라 고정 목록이다.
AMBIGUOUS_PHRASES = ("쯤", "시간 되면", "각자", "나중에", "아까 정한 대로", "적당히", "대충")

# 지시어·대명사. 두 곳에서 쓰지만 대상이 다르다.
# - _review_hints: 전사본 원문(자연스러운 대화체)을 훑어 "이 문장은 결정으로 다룰지 검토
#   하라"고 LLM에 짚어주기만 한다 — 대화체엔 이 표현이 워낙 흔해서, 바로 확인 필요로 만들면
#   '명확' 판정을 과도하게 뒤집어 버린다.
# - safety_warnings: AI가 직접 쓴 확정 문장(원문이 아니다)에서만 검사한다. 그대로 공개될
#   문장에 지시어가 남아 있으면 실제로 담당자·대상을 못 정한 것이라 과탐 위험이 훨씬 낮다.
REFERENT_PHRASES = ("그쪽", "그분", "그 사람", "그거", "저쪽")

# 원문에 보류 신호가 있으면 AI가 명확하다고 본 결정도 진행자가 확인한다.
DEFERRAL_PHRASES = ("내일 다시", "다음에 얘기", "나중에 정하", "일단 둘 다", "보류")


# 날짜 표현 하나를 통째로 잡는다. "12월 5일"을 "12월"과 "5일" 두 개로 쪼개면 날짜가 하나뿐인
# 문장에도 충돌 사유가 붙으므로, 긴 형태를 먼저 매칭하도록 순서를 고정했다.
# "30일로"(기간)와 "5일까지"(기한)를 가려내려고 조사를 본다. 둘을 한 묶음에 넣으면
# "12월 5일까지 … 30일로 바꾼다" 같은 가장 흔한 확정 문장이 전부 날짜 충돌로 잡힌다.
_DATE_EXPR = re.compile(
    r"\d{1,2}\s*월\s*\d{1,2}\s*일"
    r"|\d{1,2}\s*월(?=\s*(?:까지|에|부터|,|$))"
    r"|\d{1,2}\s*일(?=\s*(?:까지|에|부터|,|$))"
    r"|[월화수목금토일]요일"
    r"|\d+\s*주\s*(?:뒤|후|내)?"
)
# 시각은 날짜와 따로 센다. "금요일 18시까지"는 기한 하나이므로, 둘을 한 묶음으로 세면
# 확정 문장을 스캔할 때 가장 자연스러운 기한 표현이 전부 충돌로 잡힌다.
_TIME_EXPR = re.compile(r"\d{1,2}\s*시(?:\s*\d{1,2}\s*분)?")
# '차'(1차·2차는 회차)는 세지 않고, "3개월"의 "3개"도 수량이 아니다.
_QUANTITY_EXPR = re.compile(r"\d+\s*(?:개(?!월)|명|건|퍼센트|%)")

# LLM 키가 없을 때 쓰는 고정 응답. 새 스키마 그대로여서 가짜 모드에서도 진행자 화면이
# 실제와 같은 모습으로 돈다(모호 2건 + 명확 1건). 근거 문장도 담아 화면에 "근거: …"가
# 보이게 한다 — 가짜 모드는 녹취 원문 없이 파싱하므로(compile_specs) 근거 검증은 건너뛴다.
FAKE_DECISIONS = [
    {
        "topic": "로그 보관 기간",
        "impact": "운영 담당자가 서로 다른 시점에 로그를 지우는 설정을 적용할 수 있다",
        "ambiguous": True,
        "why": "\"한 달 정도면 충분\"이 30일인지 90일인지 갈립니다",
        "evidence": "로그는 일단 한 달 정도면 충분할 것 같은데요",
        "candidate": "민수가 12월 5일까지 로그 보관 기간을 30일로 바꾸고, 스테이징 로그가 30일 뒤 지워지는 것을 확인한다",
    },
    {
        "topic": "QA 범위",
        "impact": "각 담당자가 본인 화면만 확인하면 공통 화면의 QA가 빠질 수 있다",
        "ambiguous": True,
        "why": "\"담당 화면\"이 각자 만든 화면인지 배포에 포함된 화면 전체인지 갈립니다",
        "evidence": "담당 화면은 각자 보는 게 빠를 것 같아요",
        "candidate": "각 담당자가 12월 8일까지 본인이 만든 화면만 QA하고, 결과를 팀 채널에 한 줄로 남긴다",
    },
    {
        "topic": "배포 스크립트 정리",
        "ambiguous": False,
        "final": "민수가 금요일 18시까지 배포 스크립트를 정리하고, 스테이징에서 한 번 돌려 성공하는 것을 확인한다",
        # 명확 항목의 근거는 규칙 안전망이 스캔한다 — 모호어도, 서로 다른 날짜도 없어야 한다.
        "evidence": "배포 스크립트는 제가 금요일까지 정리하겠습니다",
    },
]


# 추출이 지나가는 단계. compile_meeting의 on_step이 단계를 시작할 때마다 이 이름으로 불린다(화면 진행률 — tasks).
STEP_EXTRACT = "extract"
STEP_RECOMMEND = "recommend"
STEP_CHECK = "check"
STEP_REWRITE = "rewrite"
STEP_SAVE = "save"


def _no_step(step):
    """진행 상황을 볼 곳이 없을 때의 on_step."""


class DecisionCompileError(Exception):
    """LLM 응답을 재시도까지 하고도 결정으로 못 읽었을 때, 또는 저장 중에 같은 회의를 두 번
    추출한 것이 드러났을 때. 진행자 화면에 사유를 그대로 띄운다."""


# ---------------------------------------------------------------------------
# 규칙 안전망 — AI가 '명확'이라고 한 항목만 되짚는다. 같은 입력이면 항상 같은 사유가 나와야
# 하므로(재현성) LLM이 아니라 이쪽에서 규칙으로 센다.
# ---------------------------------------------------------------------------


def _date_tokens(text):
    return {re.sub(r"\s+", "", m.group(0)) for m in _DATE_EXPR.finditer(text)}


def _time_tokens(text):
    return {re.sub(r"\s+", "", m.group(0)) for m in _TIME_EXPR.finditer(text)}


def _quantity_tokens(text):
    return {re.sub(r"\s+", "", m.group(0)) for m in _QUANTITY_EXPR.finditer(text)}


def _text_warnings(text, where, phrases=AMBIGUOUS_PHRASES):
    """한 텍스트에서 모호어와 날짜·시각·숫자 충돌을 찾아 사유 문자열로 만든다.

    where는 사유 앞에 붙는 말("확정 문장" 또는 "원문")이다. 조사 변화를 피하려고 표현을
    문장 끝에 콜론으로 붙인다 — '나중에'·'쯤'처럼 끝 음절이 다른 표현을 같은 틀에 담기 위함.
    phrases는 검사할 고정 표현 목록으로, 기본은 AMBIGUOUS_PHRASES다(아래 safety_warnings
    참고 — 확정 문장에는 REFERENT_PHRASES도 더해 검사한다).

    날짜·시각·숫자는 각각 따로 센다. 같은 묶음 안에 서로 다른 값이 둘 이상일 때만 충돌이다
    — "금요일 18시까지"는 기한 하나이지 충돌이 아니다.
    """
    found = ["%s에 모호한 표현이 있어요: '%s'" % (where, phrase)
             for phrase in phrases if phrase in text]
    # 라벨마다 조사가 달라서(날짜'가' / 시각'이' / 숫자'가') 문구를 따로 적어 둔다.
    for label, tokens in (("다른 날짜가", _date_tokens(text)), ("다른 시각이", _time_tokens(text)),
                          ("다른 숫자가", _quantity_tokens(text))):
        if len(tokens) >= 2:
            found.append("%s에 %s 섞여 있어요: %s"
                         % (where, label, ", ".join(sorted(tokens))))
    return found


# 원문이 미확정이라고 명시하면 그 말을 인용한 문장을 공개 전에 확인한다.
_UNSETTLED_EVIDENCE = re.compile(
    r"(?:정해지지|확정되지|정하지|확정하지|합의하지)\s*(?:않|못)"
    r"|(?:담당자?|기한|일정|범위|기준)\s*(?:(?:은|는|이|가)\s*)?미정"
)


def safety_warnings(final_text, evidence):
    """AI가 '명확'이라고 한 항목을 되짚는 규칙 안전망. 사유 목록을 돌려준다.

    두 가지를 본다.
    - 확정 문장: AI가 쓴 문장 자체에 모호함이 남아 있다. "그쪽/그분/그거" 같은 지시어
      (REFERENT_PHRASES)도 여기서만 같이 본다 — AI가 직접 쓴, 그대로 공개될 문장에 누구·
      무엇인지 안 정해진 표현이 남아 있으면 실제로 못 고친 것이다("담당자는 … 해당 분에게
      넘긴다" 처럼).
    - 원문 근거: 원문은 모호한데 AI가 그것을 혼자 해소해 버렸다. 그 해소가 맞을 수도 있지만
      회의에서 정해지지 않은 것을 AI가 정한 셈이므로 진행자가 확인해야 한다. 원문은
      REFERENT_PHRASES를 보지 않는다 — 자연스러운 대화체엔 지시어가 흔히 섞여서, 거기까지
      걸면 멀쩡한 '명확' 판정을 과도하게 뒤집는다.

    모호 항목은 이미 진행자에게 묻고 있으므로 이 함수를 부르지 않는다. 같은 사유가 양쪽에서
    나오면 확정 문장 쪽만 남긴다 — 진행자가 고쳐야 할 대상이 그 문장이기 때문이다.
    """
    found = (
        _text_warnings(final_text, "확정 문장", AMBIGUOUS_PHRASES + REFERENT_PHRASES)
        + _text_warnings(evidence, "원문")
    )
    if _UNSETTLED_EVIDENCE.search(evidence):
        found.append("원문에서 아직 정해지지 않았다고 했어요. 확정 문장을 확인해 주세요.")
    seen = []
    phrases_taken = set()
    for warning in found:
        phrase = warning.rsplit(": ", 1)[-1]
        if phrase in phrases_taken:
            continue
        phrases_taken.add(phrase)
        seen.append(warning)
    return seen


# ---------------------------------------------------------------------------
# ① 추출
# ---------------------------------------------------------------------------


def _json_array(raw):
    """LLM 응답에서 JSON 배열만 떼어낸다. 코드블록 표시나 설명이 섞여 나와도 견딘다."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, list) else None


# 애매함 점검표. 회의 뒤 결정 추출(_compile_prompt)과 회의 중 실시간 분석(live.analyze_prompt)이 같이 쓴다 — 회의 중에
# 짚는 기준과 회의 뒤에 묻는 기준이 같아야, 회의 중에 처리한 애매함을 결정 확인에서 다른 이유로 다시 묻지 않는다.
# 고칠 때는 두 프롬프트를 함께 확인한다.
AMBIGUITY_CHECKLIST = (
        "1. 기한이 없거나 막연하다: \"최대한 빨리\", \"되는 대로\", \"그때\", \"나중에\", \"쯤\", \"다음 주쯤\" 등\n"
        "2. 정하지 않고 미뤘다: \"단톡에서 정해요\", \"이따 정해요\", \"봐서 정해요\" — 정할 때까지 팀원마다 "
        "다르게 준비한다\n"
        "3. 담당자나 범위가 불분명하다: \"각자\", \"편한 대로\", \"누가 하나\", 어디까지 하는지 안 정함\n"
        "4. 선택지가 둘 이상 남았다: \"A 아니면 B\"\n"
        "5. 회의 앞부분에 나온 제약과 충돌한다: 누군가 말한 불가능한 시간·사정이 나중에 정한 일정과 겹치는데 "
        "아무도 짚지 않았다. 원문 전체에서 각자 말한 가능/불가능 시간을 먼저 모아 두고 대조하라.\n"
        "6. 대답이 확답이 아니다: \"일단 알겠어요\", \"아마도\", \"해 볼게요\"\n"
        "7. 그 밖에 위에 없더라도, 팀원이 회의를 마치고 각자 다르게 이해하거나 다르게 행동할 수 있는 점: 같은 말을 "
        "다르게 받아들일 수 있다(예: \"한 장 정도\"가 슬라이드인지 문서인지), 가리키는 대상이 불분명하다(\"아까 그거\"), "
        "완료 기준이 없다, 사람마다 말한 내용이 엇갈렸는데 정리하지 않았다, 조건이 풀려야 확정되는 결정이다(\"면접 "
        "없으면 금요일\"). 7번은 실제로 행동이 갈릴 때만 붙이고, 말투만 다른 정도로는 붙이지 마라.\n"
)


def review_hint_lines(lines, extra_phrases=()):
    """모호 표현이 든 말만 추린다 — LLM에 '반드시 검토하라'고 짚어 주기만 하고 판정은 맡긴다(_review_hints 참고)."""
    phrases = AMBIGUOUS_PHRASES + REFERENT_PHRASES + tuple(extra_phrases)
    return [line for line in lines if any(phrase in line for phrase in phrases)]


def _review_hints(source):
    """전사본에서 모호 표현이 있는 문장만 추려 LLM이 놓치지 않게 짚어준다.

    강제로 모호 판정을 내리는 게 아니라 '검토 대상'으로만 넘긴다 — 결정으로 다룰지, 다룬다면
    ambiguous로 볼지는 LLM이 그대로 판단한다. 그래서 REFERENT_PHRASES처럼 일상 대화에 흔한
    표현을 섞어도 과도하게 틀어막는(false positive) 비용이 없다 — LLM이 '결정이 아니다'로
    걸러내면 그만이다.
    """
    return review_hint_lines(re.split(r"(?<=[.!?])\s+", source.strip()))


# candidate의 빈칸을 어떻게 채울지. 예전에는 "원문에 없는 날짜·이름을 지어내지 마라"로 막았는데,
# 그러면 기한이 안 정해진 안건의 추천 문장이 "기한을 정한다"처럼 빈칸을 그대로 남겨서 진행자가 고를
# 것이 없었다. 팀 합의로 채우기를 허용하고, 대신 무엇을 근거로 채웠는지(fills) 받아서 표시한다.
# 추천 문장 호출(decision_recommend)과 재생성 호출(decision_refine)이 함께 쓴다.
#
# 채울 근거가 없을 때 "누가 언제까지 정한다"로 물러설 길을 열어 두면, 근거가 부족한 안건마다 "~은
# 단톡방에서 정한다" 같은 같은 문장이 반복되고 추천 문장이 원문을 말만 바꿔 되풀이했다. 그래서 그 길을
# 닫고, 근거가 없어도 가장 그럴듯한 값을 추측해 채우게 한다 — 추측한 값은 fills의 "AI추정"으로 남아
# 진행자 화면에서 경고색으로 보인다(views.decision_review, base.html의 .ai-fill).
FILL_GAPS = "기한|담당|범위|선택지|수량|장소|완료기준"
FILL_RULES = (
    "  원문을 다시 말하는 데서 그치지 마라. 빠진 기한·범위·선택지·수량·장소·완료 기준은 위에 주어진 회의 "
    "정보와 원문 맥락, 상식으로 가장 그럴듯한 값을 추측해서 채워 실행 문장을 완성하라. 팀원이 이 문장만 보고 바로 "
    "움직일 수 있어야 한다. 빈칸이나 \"정한다\"로 남기지 마라.\n"
    "  담당자는 녹취 원문 안에서 최대한 추론해서 채워라. 다음 순서로 찾는다: "
    "① 그 일을 맡은 사람의 이름이 녹취에 나오면 그 이름(\"지은 씨가 맡아 주세요\"). "
    "② 대화에서 화자가 누구인지 드러나면 그 이름 — 이름을 불렀는데 다음 화자가 대답했거나(\"민수 씨는요?\" → 화자 B가 답함), "
    "자기 이름을 말했다면 그 화자는 그 사람이다. "
    "③ 이름은 알 수 없지만 누가 맡았는지는 보이면 그 화자 기호 — 하겠다고 나선 사람(\"제가 할게요\"), 맡으라는 말을 "
    "받은 사람, 그 안건을 꺼내 끝까지 이끈 사람(\"화자 D\"). "
    "참석자 명단에서 녹취에 근거 없이 아무 이름이나 고르지 마라 — 엉뚱한 사람이 담당자로 공개된다. "
    "채운 담당자는 fills에 gap \"담당\"으로 남기고, ①처럼 녹취에 그 이름이 그대로 나온 경우만 source \"원문\"(quote에 "
    "그 구절), 나머지는 \"AI추정\"이다.\n"
    "  단톡방이나 다음 회의에서 결정하겠다는 식으로 정하는 방법만 정하는 문장으로 피하지 마라 — 채울 근거가 "
    "없어도 추측해서 값을 정한 문장을 쓴다. 항목마다 그 안건에 맞는 문장을 쓰고, 다른 항목과 같은 문장 틀을 "
    "되풀이하지 마라.\n"
    "  채운 자리마다 fills에 한 줄씩 남겨라. gap은 " + FILL_GAPS + " 중 하나, value는 채운 값, "
    "source는 원문|회의정보|AI추정 중 하나다. source가 \"원문\"이면 quote에 그 근거가 된 전사본 구절을 "
    "토씨 하나 틀리지 않고 그대로 복사해라 — 서버가 전사본과 대조해서 찾지 못하면 \"AI추정\"으로 바꾼다. "
    "회의 정보(참석자·날짜·마감일·지난 회의 안건)에서 가져온 값은 \"회의정보\", 맥락으로 미뤄 짚은 값은 "
    "\"AI추정\"이다.\n"
)

def collect_meeting_info(meeting):
    """프롬프트에 함께 보낼 회의 정보 — 전사본에 없지만 빈칸을 채울 때 근거가 되는 것들.

    "다음 주 금요일까지"를 날짜로 옮기려면 회의가 언제 열렸는지 알아야 하고, "자료는 제가
    맡을게요"의 담당자를 적으려면 참석자가 누구인지 알아야 한다. 전사본만으로는 둘 다 알 수 없다.

    여기서 돌려준 값은 두 군데서 쓴다 — 프롬프트의 [회의 정보] 블록(_meeting_info_block)과,
    AI가 "회의정보에서 가져왔다"고 주장한 값의 대조(_info_text).
    """
    at = timezone.localtime(meeting.created_at)
    from . import live  # live가 이 모듈을 쓰므로 위에서 부르면 순환 import다
    return {
        "date": "%d년 %d월 %d일 (%s)" % (at.year, at.month, at.day, "월화수목금토일"[at.weekday()]),
        "participants": _participant_names(meeting),
        "deadline": str(meeting.deadline) if meeting.deadline else "",
        "carryover": [
            "%s — %s" % (decision.what, decision.undecided_reason)
            for decision in carryover_decisions(meeting)
        ],
        # 실시간 세션에서 진행자가 '처리됨'으로 체크한 애매한 점. 같은 애매함으로 다시 묻지 않게 한다.
        "resolved": live.resolved_flag_texts(meeting),
        # 요약을 못 만든 회의는 record가 녹취 원문 그대로다 — 같은 글을 두 번 보내지 않는다.
        "record": meeting.record if meeting.record.strip() != meeting.transcript.strip() else "",
        "record_edited": meeting.record_edited_at is not None,
        # 앞선 추출에서 공개까지 한 결정(공개를 취소하고 다시 추출하는 회의).
        "decided": [entry for entry in meeting.decided_prior if entry.get("decided")],
    }


def _meeting_info_block(meeting_info):
    """프롬프트에 끼울 [회의 정보] 조각. collect_meeting_info()의 dict를 받는다.

    모델이 아니라 dict를 받는 이유: 재생성 프롬프트(decision_refine)가 같은 블록을 다시 쓰는데,
    거기서 회의를 또 조회하면 이월 안건 쿼리가 회의마다 두 번 돈다.
    """
    if not meeting_info:
        return ""
    lines = ["[회의 정보]", "- 회의가 열린 날: %s" % meeting_info["date"]]
    if meeting_info["participants"]:
        lines.append("- 참석자: %s" % ", ".join(meeting_info["participants"]))
        # 화자 분리가 이름을 못 받아내면 전사본에 "화자 A"로 적힌다. 그 사람이 참석자 중 한 명이라는
        # 것은 알려 주되, 누구인지 단정하지는 말게 한다.
        lines.append(
            "- 전사본에 \"화자 A\", \"화자 B\"처럼 적힌 발화자는 위 참석자 중 한 명이지만 누구인지는 알 수 없다. "
            "참석자 명단은 녹취에 나온 이름을 알아보는 데만 쓰고, 명단에서 골라 담당자를 정하지 마라."
        )
    if meeting_info["deadline"]:
        lines.append("- 이 회의의 마감일: %s" % meeting_info["deadline"])
    if meeting_info["carryover"]:
        lines.append("- 지난 회의 미결정 안건(이번에 다시 다뤄질 수 있다):")
        lines.extend("  · %s" % row for row in meeting_info["carryover"])
    if meeting_info.get("resolved"):
        lines.append("- 회의 중 진행자가 이미 확인하고 처리한 애매한 점(안건과 원문 구절이 모두 일치할 때만 다시 묻지 마라. "
                     "같은 안건의 다른 애매함이나 같은 표현을 쓴 다른 안건은 따로 판단하라):")
        lines.extend("  · %s" % row for row in meeting_info["resolved"])
    if meeting_info.get("record"):
        lines.append(
            "\n[요약된 회의록] %s 근거(evidence)와 인용은 회의록이 아니라 반드시 전사본에서 옮겨라." % (
                "진행자가 직접 고친 회의록이다. 전사본과 다른 값은 진행자가 바로잡은 것으로 보고 회의록을 따르라."
                if meeting_info.get("record_edited") else
                "AI가 전사본을 요약한 것이라 틀릴 수 있다. 안건을 빠뜨리지 않았는지 대조하는 데 쓰고, 전사본과 다르면 "
                "전사본을 따르라."))
        lines.append(meeting_info["record"])
    if meeting_info.get("decided"):
        lines.append("\n[앞서 결정한 것] 진행자가 이미 확정해 공개했던 결정이다. 다시 묻지 마라. 다른 문장도 이것과 모순되면 안 된다:")
        lines.extend("  %d) 안건: %s / %s" % (number, entry.get("topic", ""), decided_line(entry))
                     for number, entry in enumerate(meeting_info["decided"], start=1))
    return "\n" + "\n".join(lines) + "\n"


def _compile_prompt(source, meeting_info=None):
    """'결정'만 찾게 하면 "최대한 빨리 할게요" 같은 약속이나 "이따 단톡에서 정해요"로 미룬 안건이 검사 대상에서
    빠지고, '다르게 이해될 수 있나'만 물으면 미룬 것을 '미루기로 확정'으로 읽는다. 그래서 실행 항목을 빠짐없이 뽑게
    한 뒤 점검표로 하나씩 대조하게 한다. 애매한 결정 4개·5개를 심은 합성 회의 두 개에서 기존 프롬프트는 4개 중
    1개를 찾았고, 이 프롬프트는 9개를 모두 찾았다(gemini-3.5-flash, 호출 횟수는 같음). 7번은 점검표에 없는 애매함
    (말뜻 차이, 지시 대상, 완료 기준, 엇갈린 발언, 조건부 결정)을 놓치지 않게 하는 마지막 그물이다.

    여기에 규칙으로 찾은 모호 표현 문장 목록(_review_hints)을 붙여 반드시 검토하게 하고, why에는 원인이 된 원문
    표현을 인용하게 한다(PR #44).

    이 호출은 추출과 판정만 한다. 확인이 필요한 항목의 추천 문장은 따로 호출해서 쓴다(decision_recommend) —
    한 응답에 다 받으면 추천 문장이 원문을 말만 바꿔 되풀이하거나 안건마다 같은 틀을 반복했다.
    """
    hints = _review_hints(source)
    hint_block = (
        "\n전사본에서 아래 문장들은 모호한 표현이 있을 가능성이 높다 — 실행 항목으로 다룰 내용인지, "
        "다룬다면 ambiguous로 볼지 하나씩 반드시 검토하라(검토 결과 실행 항목이 아니면 넣지 않아도 "
        "된다):\n" + "\n".join("- %s" % s for s in hints) + "\n"
    ) if hints else ""
    return (
        "다음은 회의 녹음의 녹취 원문이다. 회의가 끝난 뒤 팀원들이 각자 움직이려면 무엇을 알아야 하는지 기준으로 "
        "이 회의의 '실행 항목'을 빠짐없이 뽑고, 항목마다 팀원들이 다르게 이해하거나 다르게 행동할 수 있는지 "
        "판단하라.\n"
        + _meeting_info_block(meeting_info) + hint_block +
        "\n실행 항목에 넣을 것(하나도 빠뜨리지 마라):\n"
        "- 확정된 결정 (예: 주제, 역할 분담)\n"
        "- 누군가 하겠다고 한 일 (예: \"자료는 제가 찾아볼게요\", \"단톡방은 제가 만들게요\")\n"
        "- 정하려다 뒤로 미룬 것 (예: \"그건 이따 단톡에서 정해요\", \"나중에 다시 얘기해요\")\n"
        "- 다음 회의의 날짜·시간·장소\n"
        "인사, 자기소개, 진행 멘트는 넣지 마라.\n\n"
        "항목마다 해당 안건의 첫 발언부터 마지막 합의까지 확인한 뒤, 회의가 끝난 시점에 남아 있는 "
        "실행상의 모호함만 아래 점검표로 검토한다. 앞의 제안·질문이 뒤의 정정이나 합의로 해소됐다면 "
        "뒤에서 정해진 내용을 우선한다. 확정된 항목의 evidence는 앞의 제안보다 최종 합의를 인용한다.\n"
        "조사·준비·예약·실행처럼 서로 다른 행동은 구분한다. 일부 팀원이 담당하고 나머지는 기다리기로 "
        "했다면, 나머지가 행동하지 않는 것은 합의된 역할이다. 기다리라는 지시가 있어도 실제로 해야 할 "
        "일의 담당자가 끝까지 정해지지 않았다면 그 일의 담당 누락만 점검한다. "
        "담당자는 조사하고 나머지는 결과가 나올 때까지 기다리는 상황에서, 조사 기한이 느슨하거나 "
        "대기 시간이 길어질 수 있다는 이유만으로는 ambiguous: true로 분류하지 않는다. "
        "기한 차이로 팀원이 서로 다른 시점에 실제 후속 작업을 시작하거나, 다른 약속과 충돌한다는 "
        "원문 근거가 있을 때만 기한을 문제로 삼는다.\n"
        + AMBIGUITY_CHECKLIST +
        "1~7에 해당하더라도 그 해석 차이가 담당·실행 시점·범위·완료 기준 등 팀원의 행동을 어떻게 바꿀지 "
        "구체적으로 설명할 수 있을 때만 ambiguous: true다. 표현이 느슨해도 실제로 할 일이 같다면 "
        "ambiguous: false다. 결론을 명시적으로 미룬 안건은 행동 차이가 아직 없어도 확인 대상으로 둔다.\n\n"
        "ambiguous: true 항목:\n"
        "  why에 원문에서 무엇이 빠졌거나 부딪혀서 어떻게 다르게 이해할 수 있는지를 한 줄로 구체적으로 쓰되, 원인이 된 "
        "전사본 표현을 따옴표로 그대로 인용해라(예: \"'한 달 정도면 충분'이 30일인지 90일인지 갈립니다\"). 점검표 "
        "번호(\"1번에 해당\" 등)는 쓰지 마라 — 진행자 화면에 그대로 보인다. 누가 틀렸다는 식으로 쓰지 마라.\n"
        "  impact에 누가 무엇을 다르게 하거나 어떤 일이 중복·누락될 수 있는지 한 줄로 쓴다. "
        "예: 장표 범위를 다르게 이해해 두 담당자가 같은 장표를 만들거나 일부 장표를 아무도 맡지 않을 수 있다. "
        "뒤의 합의로 해결된 문제나, 회의에서 하지 말거나 기다리기로 정한 일을 하지 않는 것을 위험으로 "
        "적지 마라. 원문에 없는 이름이나 결과를 지어내지 마라. 명시적으로 미룬 안건에서 구체적 영향이 "
        "없으면 빈 문자열로 둔다.\n"
        "  확정 문장은 쓰지 않는다 — 진행자에게 추천할 문장은 다음 단계에서 따로 쓴다.\n"
        "ambiguous: false 항목:\n"
        "  final에 '그대로 공개될 확정 문장' 하나를 쓴다. final에는 원문에 나온 값만 "
        "쓴다 — 추측해야 채울 수 있는 값이 있으면 그 항목은 ambiguous: true다.\n\n"
        "확정 문장(final) 규칙: 그 문장이 팀원에게 그대로 공개된다. 누가·무엇을·언제까지가 "
        "문장 안에 들어간 실행 문장으로 쓴다. \"~라는 뜻\", \"A일 수도 B일 수도\" 같은 해설체로 쓰지 마라. 어느 "
        "쪽이 맞는지 해설하지 마라 — 확정하는 것은 회의 진행자다.\n"
        "결론을 다음으로 미루기로 한 안건(\"내일 다시 얘기\", \"일단 보류\" 등)은 ambiguous: true로 둔다.\n"
        "[앞서 결정한 것]이 있으면 그 안건도 빠뜨리지 말고 항목으로 넣되, decided에 그 번호를 적고 ambiguous: false로 둔 뒤 final에 "
        "결정된 문장을 그대로 쓴다. 전사본에 그 결정을 뒤집거나 바꾸는 다른 말이 있을 때만 ambiguous: true로 두고, "
        "evidence에는 그 다른 말을 쓴다. [앞서 결정한 것]에 없는 항목에는 decided를 넣지 마라.\n"
        "evidence 규칙: 항목마다 그 결정이 나온 전사본 원문 구절을 토씨 하나 틀리지 않고 그대로 복사해서 써라(짧게 "
        "한 구절). 확정 문장의 근거가 아니라 회의 원문에서 이 안건이 나온 자리다.\n\n"
        "반드시 아래 JSON 배열 형식으로만 답하라. 설명이나 코드블록 표시 없이 JSON만 출력하라:\n"
        '[{"topic": "안건 한 줄", "ambiguous": true, "why": "왜 갈릴 수 있나", "impact": "팀원의 행동이 어떻게 갈릴 수 있나", '
        '"evidence": "이 안건이 나온 원문 문장"}, '
        '{"topic": "안건 한 줄", "ambiguous": false, "final": "확정 문장", "evidence": "근거가 된 원문 문장"}]\n'
        "\n전사본:\n" + source
    )


def _generate_parsed(prompt, parser, what_failed):
    """프롬프트를 보내고 파싱까지 성공할 때까지 최대 (1 + PARSE_RETRIES)번 시도한다.

    - 연결 실패(OSError)와 응답 언어 오류는 원인을 알리고 추출을 중단한다.
    - 연결은 됐는데 형식이 재시도 후에도 안 맞으면 DecisionCompileError를 올린다 — 읽을 수
      있는 결정이 하나도 없으면 화면에 보여줄 게 없으므로 회의 단위로 실패시키고 진행자에게
      사유를 띄운다. 항목 하나의 형식이 틀린 경우는 parse_items가 그 항목만 비워서 넘긴다.
    """
    for _ in range(PARSE_RETRIES + 1):
        try:
            raw = services._generate_clean(prompt)
        except OSError as error:
            raise DecisionCompileError("AI에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.") from error
        if raw is None:
            raise DecisionCompileError("AI 응답의 언어를 확인해 주세요. 잠시 뒤 다시 시도해 주세요.")
        parsed = parser(raw)
        if parsed:
            return parsed
    raise DecisionCompileError(
        "AI 응답을 %s로 읽지 못했습니다. 잠시 뒤 다시 시도해 주세요." % what_failed
    )


def compile_specs(source, meeting=None, on_step=_no_step):
    """녹취 원문 → [응답 항목, ...]. LLM을 설정하지 않은 시연 환경에서는 가짜 응답을 돌려준다.

    meeting을 주면 회의 정보(날짜·참석자·마감일·이월 안건)를 프롬프트에 함께 보내고, AI가 채운
    값의 출처를 그 정보와 대조한다.
    """
    meeting_info = collect_meeting_info(meeting) if meeting is not None else None
    if not services._enabled():
        return parse_items(json.dumps(FAKE_DECISIONS))
    if not source.strip():
        raise DecisionCompileError("결정을 추출할 녹취 원문이 없습니다.")
    on_step(STEP_EXTRACT)
    items = _generate_parsed(
        _compile_prompt(source, meeting_info),
        lambda raw: parse_items(raw, source_text=source, meeting_info=meeting_info), "결정",
    )
    items = apply_decided(items, (meeting_info or {}).get("decided"))
    # 확인이 필요한 항목의 추천 문장은 별도 호출로 쓰고(decision_recommend), 진행자에게 내보내기 전에
    # 되짚는다(검증 → 1회 재생성 → 폐기). 가짜 응답 경로에는 붙이지 않는다 — LLM이 없어 쓸 수 없고,
    # 가짜 모드는 화면 시연용이라 FAKE_DECISIONS에 추천 문장이 이미 들어 있다.
    # import를 함수 안에서 하는 이유: 두 모듈이 이 모듈을 쓰므로 위에서 부르면 순환 import다.
    from . import decision_recommend, decision_refine
    on_step(STEP_RECOMMEND)
    items = decision_recommend.recommend_candidates(items, source, meeting_info)
    on_step(STEP_CHECK)
    return decision_refine.refine_candidates(items, source, meeting_info, on_step)


# ---------------------------------------------------------------------------
# 응답 파서
# ---------------------------------------------------------------------------


# 안건 이름이 길면 진행자 화면의 카드 제목이 레이아웃을 깨므로 여기서 자른다.
MAX_TOPIC_LENGTH = 120


def _draft_hint_text(text):
    """모호어·지시어가 남은 문장에서 그 부분만 빈칸 표시로 바꾼다.

    담당자·기한처럼 AI가 이미 정한 부분은 그대로 살리고, 끝내 못 정한 부분만 빈칸으로
    남겨서 '직접 쓰기' 칸의 출발점으로 쓴다 — 진행자가 그 자리만 채우면 되게 한다.
    """
    for phrase in AMBIGUOUS_PHRASES + REFERENT_PHRASES:
        text = text.replace(phrase, "(구체적으로 적기)")
    return text


def _parse_candidates(raw_candidates):
    """AI 추천 문장 → ([{"text","evidence","recommended"}] 최대 MAX_INTERPRETATIONS개, draft_hint).

    새 형식은 문자열 하나("candidate")지만, 예전 형식처럼 후보 배열("candidates")이 와도 읽는다 —
    모델이 지시를 어기고 여러 개를 보내는 일이 흔하다. 그때는 recommended가 붙은 것을 먼저,
    나머지는 온 순서대로 보고 쓸 수 있는 첫 문장 하나만 남긴다.

    - 객체도 문자열도 아닌 항목은 조용히 버린다. 한 항목의 형식이 틀렸다고 회의 전체를
      실패시키지 않는다.
    - 확정 문장에 모호어·지시어(AMBIGUOUS_PHRASES, REFERENT_PHRASES)가 그대로 남은 문장은
      고를 의미가 없으므로 버린다 — safety_warnings가 '명확' 항목의 확정 문장에 적용하는 것과
      같은 기준이다. 버리기 전에 그 문장을 draft_hint로 하나만 남겨 '직접 쓰기'의 출발점으로 쓴다.
    - 생성한 문장에는 원문 근거를 붙이지 않는다(evidence는 늘 빈 문자열). 근거 검증으로 문장을
      버리지도 않는다 — 근거는 결정 하나에 하나(item["evidence"])다.
    """
    if isinstance(raw_candidates, str):
        raw_candidates = [raw_candidates]
    entries = []
    for item in raw_candidates if isinstance(raw_candidates, list) else []:
        if isinstance(item, str):
            entries.append((item.strip(), False))
        elif isinstance(item, dict):
            entries.append((str(item.get("text", "")).strip(), bool(item.get("recommended"))))
    # 정렬이 안정적이라 추천끼리·비추천끼리는 온 순서가 유지된다.
    entries.sort(key=lambda entry: not entry[1])
    results = []
    draft_hint = ""
    for text, _ in entries:
        if not text:
            continue
        if any(phrase in text for phrase in AMBIGUOUS_PHRASES + REFERENT_PHRASES):
            if not draft_hint:
                draft_hint = _draft_hint_text(text)
            continue
        results.append({"text": text, "evidence": "", "recommended": True})
        if len(results) >= MAX_INTERPRETATIONS:
            break
    return results, draft_hint


def _evidence_found(evidence, squashed_source):
    """근거가 녹취 원문에 있는가 — 화자 표시·띄어쓰기 차이는 무시하고, " / "로 묶인 근거는 조각마다 본다
    (decision_checks.quote_in_source). squashed_source가 None이면 대조할 원문이 없는 경우(가짜 응답)다."""
    return squashed_source is None or decision_checks.quote_in_source(evidence, squashed_source)


def _legacy_candidate_evidence(raw_candidates, normalized_source):
    """예전 형식(후보마다 evidence)으로 답했을 때 결정의 근거로 쓸 첫 후보 근거.

    결정 단위 evidence가 비어 있을 때만 쓴다. 원문을 들고 있으면 원문에서 찾은 것만 쓴다 —
    근거는 녹취 원문 창 하이라이트와 '보류' 여부 확인(_looks_deferred)에 쓰이기 때문이다.
    """
    for item in raw_candidates if isinstance(raw_candidates, list) else []:
        if not isinstance(item, dict):
            continue
        evidence = str(item.get("evidence", "")).strip()
        if evidence and _evidence_found(evidence, normalized_source):
            return evidence
    return ""


def _info_text(meeting_info):
    """회의 정보를 한 덩어리 문자열로 — fills의 "회의정보" 출처를 대조할 때 쓴다.

    collect_meeting_info()가 만든 dict를 받는다. 비어 있으면 빈 문자열이고, 그러면 "회의정보"라고
    주장한 값은 전부 추정으로 내려간다(대조할 것이 없으니 증명되지 않았다).
    """
    if not meeting_info:
        return ""
    parts = []
    # 처리한 애매한 점은 값의 출처가 아니다 — 그 안의 표현을 '회의정보에서 가져왔다'로 인정하지 않는다.
    for key, value in meeting_info.items():
        if key in ("resolved", "record", "record_edited", "decided"):
            continue
        parts.extend(value if isinstance(value, (list, tuple)) else [value])
    return " / ".join(str(part) for part in parts if part)


def parse_fills(row, source=None, meeting_info=None):
    """응답 한 줄에서 AI가 채운 값(fills)을 읽어 출처까지 검증한다.

    검증 규칙은 decision_checks.verify_fill_sources에 있다 — 모델도 네트워크도 모르는 순수 함수라
    같은 입력이면 늘 같은 결과가 나온다. 여기서는 회의 정보를 문자열로 펴 주기만 한다.
    """
    return decision_checks.verify_fill_sources(row.get("fills"), source, _info_text(meeting_info))


def parse_items(raw, source_text=None, meeting_info=None):
    """LLM 응답 → 안건별 모호 여부, 사유, 행동 영향, 문장과 원문 근거.

    추출 호출의 응답을 전부 여기서 읽는다. 추천 문장은 다음 호출(decision_recommend)이 채운다 — 다만
    응답에 candidate가 들어 있으면(가짜 응답, 예전 형식) 그것도 읽는다. 항목 하나의 형식이 틀렸다고 나머지를
    버리지 않는다 — 읽을 수 없는 조각만 비워서 넘기고, 그 항목은 진행자가 직접 쓰거나 다음
    회의로 넘기게 된다.

    - topic이 비면 그 항목은 결정이 될 수 없으므로 버린다.
    - 모호 항목(ambiguous=True)은 AI 추천 문장(candidates, 최대 1개)만 쓰고 final을 버린다.
      반대로 명확 항목은 final만 쓰고 추천 문장을 버린다 — 공개 기준이 둘이 되지 않게.
      evidence(그 결정이 나온 원문 구절)는 둘 다 받는다.
    - source_text가 주어지면 근거를 원문과 대조한다(화자 표시·띄어쓰기는 무시, " / "로 묶인 근거는 조각마다).
      명확 항목의 근거가 원문에 없으면 final을 비우고 그 문장을 unverified_final로 넘긴다(호출자가 '확인
      필요'로 올리고 그 문장을 선택지로 보여준다). 모호 항목은 근거만 비운다(하이라이트할 자리가 없을 뿐 추천
      문장은 그대로 쓸 수 있다).
    - 근거 문장이 겹치는 항목은 중복으로 보고 먼저 나온 것만 남긴다(_dedupe_items) — 같은
      전사 문장을 topic만 바꿔 두 번 만들어내는 LLM 응답을 걸러낸다.
    """
    data = _json_array(raw)
    if data is None:
        return []
    normalized_source = decision_checks.squash_transcript(source_text) if source_text is not None else None
    items = []
    for row in data:
        if not isinstance(row, dict):
            continue
        topic = str(row.get("topic", "")).strip()[:MAX_TOPIC_LENGTH]
        if not topic:
            continue
        ambiguous = bool(row.get("ambiguous"))
        final = "" if ambiguous else str(row.get("final", "")).strip()
        evidence = str(row.get("evidence", "")).strip() or (
            _legacy_candidate_evidence(row.get("candidates"), normalized_source) if ambiguous else ""
        )
        evidence_found = bool(evidence) and _evidence_found(evidence, normalized_source) if normalized_source is not None else True
        # 원문을 들고 검증하는 중이라면, 근거가 없는 확정 문장은 "원문에 있다"고 볼 수 없다. 바로 공개하지 않고
        # 진행자 확인으로 올리되, AI가 쓴 문장은 버리지 않고 'unverified_final'로 넘겨 선택지로 보여준다(_resolve_item).
        unverified_final = ""
        if final and not evidence_found:
            final, unverified_final = "", final
        if ambiguous and not evidence_found:
            evidence = ""
        raw_candidates = row.get("candidate") if row.get("candidate") is not None else row.get("candidates")
        candidates, draft_hint = _parse_candidates(raw_candidates) if ambiguous else ([], "")
        impact = row.get("impact")
        items.append({
            "topic": topic,
            "ambiguous": ambiguous,
            "impact": " ".join(impact.split()) if ambiguous and isinstance(impact, str) else "",
            "why": str(row.get("why", "")).strip() if ambiguous else "",
            # 바로 공개되는 명확 항목은 원문 기준을 그대로 쓴다 — 채운 값이라는 개념이 없다.
            "fills": parse_fills(row, source_text, meeting_info) if ambiguous else [],
            "final": final,
            "unverified_final": unverified_final,
            "evidence": evidence,
            "candidates": candidates,
            "draft_hint": draft_hint,
            "decided": row.get("decided"),
        })
    return _dedupe_items(items)


def apply_decided(items, decided):
    """앞선 추출에서 이미 결정한 것(Meeting.decided_prior)을 응답 항목에 맞춰 넣는다. items를 고쳐서 돌려준다.

    AI가 번호(decided)로 가리켰거나 안건 이름이 같은 항목을 그 결정으로 본다. 그 항목은 AI가 쓴 문장 대신 진행자가 확정한
    문장을 토씨 그대로 쓰고 다시 묻지 않는다(settled). 다만 AI가 모호하다고 했고 근거도 그때와 다르면, 결정을 뒤집는 다른
    말이 나온 것이라 다시 묻는다. AI가 빠뜨린 결정은 항목으로 채워 넣는다.
    """
    added = []
    for number, entry in enumerate(decided or (), start=1):
        free = [item for item in items if not item.get("settled")]
        item = (next((i for i in free if str(i.get("decided")) == str(number)), None)
                or next((i for i in free if not i.get("decided")
                         and decision_checks.squash(i["topic"]) == decision_checks.squash(entry.get("topic", ""))), None))
        if item is None:
            item = {"topic": entry.get("topic", "")[:MAX_TOPIC_LENGTH], "evidence": entry.get("evidence", "")}
            added.append(item)
        elif item["ambiguous"]:
            before = decision_checks.squash_transcript(entry.get("evidence", ""))
            now = decision_checks.squash_transcript(item["evidence"])
            if now and not (before and (now in before or before in now)):
                continue
        item.update(ambiguous=False, impact="", why="", fills=[], final=entry["decided"], unverified_final="",
                    candidates=[], draft_hint="", settled=entry.get("element", "") or entry.get("topic", ""))
        item["evidence"] = item["evidence"] or entry.get("evidence", "")
    return items + added


# ---------------------------------------------------------------------------
# 회의록 아래의 [결정 확인 사항] — 애매했던 것을 무엇으로 결정했나
#
# 회의록 글(Meeting.record)에 끼워 넣지 않고 공개된 결정에서 그때그때 만든다. 회의록을 다시 만들거나 고쳐도 사라지지 않고,
# 공개를 취소하거나 확정 문장을 고치면 바로 맞춰진다.
# ---------------------------------------------------------------------------

DECIDED_HEADING = "[결정 확인 사항]"


def decided_element(decision):
    """무엇이 애매했나 — "안건('원문 표현')". 애매하지 않았고 진행자가 고치지도 않은 결정이면 빈 문자열."""
    if decision.element_text or decision.settled_from:
        return decision.element_text or decision.settled_from
    if decision.divergence_reason or decision.warnings:
        for reason in [decision.divergence_reason, *decision.warnings]:
            match = re.search(r"['‘\"“]([^'’\"”]{1,60})['’\"”]", reason or "")
            if match:
                return "%s('%s')" % (decision.what, match.group(1))
        # 따온 표현이 없으면 이유를 그대로 붙인다 — 안건 이름만으로는 무엇이 애매했는지 알 수 없다.
        return "%s(%s)" % (decision.what, (decision.divergence_reason or decision.warnings[0]).rstrip(". "))
    if decision.original_text and decision.original_text != decision.final_text:
        return "%s('%s')" % (decision.what, decision.original_text.rstrip(". "))
    return ""


def decided_entries(meeting):
    """공개된 결정 가운데 애매했던 것과 진행자가 고친 것. '다음 회의로 넘김'은 결정한 것이 아니라서 넣지 않는다."""
    entries = []
    for decision in meeting.decisions.filter(status=Decision.STATUS_PUBLISHED):
        element = decided_element(decision)
        if element and decision.final_text:
            entries.append({"id": decision.pk, "topic": decision.what, "element": element, "decided": decision.final_text,
                            "evidence": decision.evidence})
    return entries


def decided_line(entry):
    """"(애매한 요소) → '(결정된 내용)'으로 결정됨" 한 줄."""
    decided = " ".join(entry["decided"].split()).rstrip(". ")
    last = decided[-1:] or " "
    code = ord(last) - 0xAC00
    # 받침이 있으면 '으로', 없거나 ㄹ이면 '로'.
    particle = "으로" if 0 <= code < 11172 and code % 28 not in (0, 8) else "로"
    return "%s → '%s'%s 결정됨" % (entry["element"], decided, particle)


def record_with_decided(meeting):
    """회의록 + [결정 확인 사항]. 내려받기와 LLM과의 대화가 쓴다. 결정이 없으면 회의록 그대로다."""
    lines = ["- " + decided_line(entry) for entry in decided_entries(meeting)]
    if not (meeting.record and lines):
        return meeting.record
    return "%s\n\n%s\n%s" % (meeting.record.rstrip(), DECIDED_HEADING, "\n".join(lines))


def _dedupe_items(items):
    """topic과 근거 문장이 둘 다 같은 항목은 중복 추출로 보고 먼저 나온 것만 남긴다.

    근거만 보고 합치면 위험하다 — 한 문장에서 서로 다른 결정 두 개가 나올 수 있다(예: "민수가
    로그는 30일로 줄이고 QA는 다음 주까지 진행합니다"는 '로그 보관 기간'과 'QA 일정' 둘 다의
    근거일 수 있다). topic만 보고 합쳐도 위험하다 — 우연히 같은 이름을 쓴 서로 다른 안건을
    잃을 수 있다. 그래서 둘 다 같을 때만(같은 안건을 문구만 살짝 바꿔 두 번 만들어낸 경우)
    중복으로 본다. 더 좁게 잡는 대신, 서로 다른 안건을 잘못 합치는 사고를 내지 않는다.
    """
    seen_evidence_by_topic = {}
    deduped = []
    for item in items:
        evidences = {services._normalize_for_match(item["evidence"])} if item["evidence"] else set()
        prior = seen_evidence_by_topic.get(item["topic"])
        if evidences and prior and evidences & prior:
            continue
        seen_evidence_by_topic[item["topic"]] = (prior or set()) | evidences
        deduped.append(item)
    return deduped


# ---------------------------------------------------------------------------
# ①+② 한 번에 — 진행자가 "결정 사항 추출"을 눌렀을 때 들어오는 입구
# ---------------------------------------------------------------------------


def compile_meeting(meeting, on_step=_no_step):
    """회의 녹취 원문을 추출해 Decision/Interpretation을 저장하고 요약을 돌려준다.

    {"decisions": n, "ambiguous": n, "few_candidates": n,
     "checked": n, "regenerated": n, "discarded": n, "regenerate_failed": n}
    - ambiguous: 진행자가 확인해야 하는 항목 수(AI가 갈린다고 봤거나 규칙이 걸린 것)
    - few_candidates: 확인이 필요한데 AI 추천 문장이 없는 항목 수. AI가 문장을 못 만들었거나
      모호어가 남아 버려진 경우다 — 진행자는 직접 쓰기나 '다음 회의로 넘김'으로만 처리할 수 있다.
    - 뒤의 네 칸은 추천 문장 검증 결과다(decision_refine). 나중에 재생성 성공률을 보고 이 단계를
      유지할지 정하려고 남긴다. checked는 검사한 추천 문장 수, regenerate_failed는 재생성 호출이
      실패해서 원본을 그대로 남긴 수다(폐기와 구분한다). 가짜 응답 모드에서는 모두 0이다.

    on_step(단계 이름)은 단계를 시작할 때마다 불린다(STEP_*). 없는 단계는 불리지 않는다 — 걸린 문장이 없으면
    다시 쓰기를, LLM이 없는 시연 환경에서는 저장 앞의 단계를 건너뛴다.

    이미 Decision이 있는 회의는 건드리지 않는다(공개 뒤에 결정이 바뀌면 팀원이 확인한 내용과
    달라진다). 다시 추출하려면 호출 전에 draft 상태인 Decision을 지워야 한다.
    """
    if meeting.decisions.exists():
        raise DecisionCompileError("이미 결정 사항을 추출한 회의입니다. 다시 하려면 기존 결정을 먼저 지워 주세요.")
    source = meeting.transcript
    items = compile_specs(source, meeting, on_step)
    if not items:
        raise DecisionCompileError("녹취 원문에서 공개할 결정을 찾지 못했습니다.")
    on_step(STEP_SAVE)

    ambiguous_count = 0
    few_candidates = 0
    try:
        from . import live
        ambiguous_count, few_candidates = _save_items(meeting, items, live.resolved_warning_quotes(meeting))
    except IntegrityError:
        # 진행자가 추출 버튼을 두 번 눌렀을 때. 위의 exists() 검사는 LLM 호출(수 초) 앞에
        # 있으므로 두 요청이 모두 빈 상태를 보고 통과해 같은 order를 쓰려 한다. 먼저 저장한
        # 쪽의 결과를 그대로 두고, 늦게 온 쪽에는 사유를 보여준다(500 대신).
        raise DecisionCompileError("이미 결정 사항을 추출한 회의입니다. 화면을 새로 고쳐 주세요.")
    checks = [item["check"] for item in items if "check" in item]
    summary = {
        "decisions": len(items),
        "ambiguous": ambiguous_count,
        "few_candidates": few_candidates,
        "checked": len(checks),
        "regenerated": sum(1 for check in checks if check["regenerated"]),
        "discarded": sum(1 for check in checks if check["discarded"]),
        "regenerate_failed": sum(1 for check in checks if check["kept"]),
    }
    # 추출마다 한 줄. decision_refine은 검증에 걸린 항목만 남기므로, 그것만으로는 '하나도 걸리지
    # 않은 추출'과 '추출이 돌지 않은 것'을 로그에서 구분할 수 없다 — 성공률을 보려면 분모가 필요하다.
    # 호출한 쪽(views)은 이 dict를 쓰지 않으므로 여기서 남긴다.
    logger.info(
        "결정 추출: 결정 %d건 / 검증 %d건 / 재생성 %d건 / 폐기 %d건 / 재생성 실패 %d건",
        summary["decisions"], summary["checked"], summary["regenerated"],
        summary["discarded"], summary["regenerate_failed"],
    )
    return summary


def _looks_deferred(item):
    """결론을 다음으로 미루기로 한 근거 문장인가(DEFERRAL_PHRASES).

    그 결정이 나온 원문 구절을 본다 — 녹취 원문에서 가져온 텍스트라 AI가 쓴 topic/why보다 믿을 수
    있다.
    """
    return any(phrase in item["evidence"] for phrase in DEFERRAL_PHRASES)


def _save_items(meeting, items, resolved_quotes=()):
    """응답 항목들을 Decision/Interpretation으로 저장하고 (확인 필요 수, 후보 없는 수)를 돌려준다.

    resolved_quotes는 진행자가 '처리됨'을 누른 안건과 그 인용 구절이다.
    """
    ambiguous_count = 0
    few_candidates = 0
    with transaction.atomic():
        for order, item in enumerate(items):
            warnings, divergence_reason, final_text, candidates, draft_hint = _resolve_item(item, resolved_quotes)
            decision = Decision.objects.create(
                meeting=meeting, order=order, what=item["topic"],
                warnings=warnings, divergence_reason=divergence_reason, impact=item["impact"],
                final_text=final_text, draft_hint=draft_hint,
                original_text=final_text, settled_from=item.get("settled", ""),
                # 그 결정이 나온 원문 구절 — 녹취 원문 창에서 하이라이트한다. AI 추천 문장에는
                # 근거를 따로 붙이지 않으므로 결정마다 이 하나뿐이다.
                evidence=item["evidence"],
            )
            for candidate_order, candidate in enumerate(candidates):
                Interpretation.objects.create(
                    decision=decision, order=candidate_order,
                    text=candidate["text"], evidence=candidate["evidence"],
                    recommended=candidate["recommended"],
                    # 채운 값은 추천 문장 하나에 딸린 것이다(MAX_INTERPRETATIONS = 1).
                    fills=item["fills"] if candidate_order == 0 else [],
                )
            if decision.has_warning:
                ambiguous_count += 1
                if not candidates:
                    few_candidates += 1
    return ambiguous_count, few_candidates


def _drop_resolved(warnings, item, resolved_quotes):
    """같은 안건의 같은 원문에서 진행자가 처리한 문구만 경고에서 뺀다."""
    if not warnings or not resolved_quotes:
        return warnings
    topic = decision_checks.squash(item["topic"])
    evidence = decision_checks.squash_transcript(item["evidence"])
    squashed = [
        decision_checks.squash_transcript(quote)
        for resolved_topic, quote in resolved_quotes
        if decision_checks.squash(resolved_topic) == topic
        and decision_checks.quote_in_source(quote, evidence)
    ]
    kept = []
    for warning in warnings:
        match = _QUOTED_PHRASE.search(warning)
        quoted = decision_checks.squash(match.group(1)) if match else ""
        if quoted and any(quoted in phrase for phrase in squashed):
            continue
        kept.append(warning)
    return kept


def _resolve_item(item, resolved_quotes=()):
    """응답 항목 하나 → (warnings, divergence_reason, final_text, candidates, draft_hint).

    네 갈래다.
    1. AI가 모호하다고 본 항목: AI의 이유와 후보를 그대로 쓴다. 규칙은 부르지 않는다 —
       이미 진행자에게 묻고 있으므로 중복 검사할 이유가 없다. draft_hint는 _parse_candidates가
       버린 후보에서 이미 만들어 둔 것을 그대로 쓴다.
    2. AI가 명확하다고 했지만 근거에 보류 표현이 있으면 확인 필요로 올리고 후보는 두지 않는다.
    3. AI가 명확하다고 했지만 근거를 원문에서 확인하지 못한 항목(parse_items가 final을
       비운 경우): 확인 필요로 올리고, AI가 쓴 문장(unverified_final)을 "이 문장 그대로 공개" 후보로
       보여준다 — 화자 분리가 말을 끊어 놓아 근거 인용이 어긋났을 뿐 문장은 맞는 경우가 많았다. 그 문장에
       모호어·지시어가 남아 있으면 후보 대신 '직접 쓰기' 참고 문구로만 남긴다.
    4. AI가 명확하다고 하고 근거도 확인된 항목: 규칙 안전망을 돌린다. 걸리면 확인 필요로
       올리고 AI가 쓴 문장을 "이 문장 그대로 공개" 후보 하나로 보여준다. 걸리지 않으면 그
       문장이 곧 확정 내용이고 진행자는 탭하지 않는다. 경고가 모호어·지시어 때문이면 그
       문장에서 바로 draft_hint를 만든다 — "이 문장 그대로 공개" 후보를 고르지 않을 호스트를
       위한 출발점이다.
    """
    if item.get("settled"):
        # 진행자가 이미 확정한 문장이다(apply_decided). 원문은 여전히 모호하므로 규칙을 돌리면 같은 것을 또 묻게 된다.
        return [], "", item["final"], [], ""
    if item["ambiguous"]:
        # AI가 이유를 비워 보낼 수 있다. 사유가 비면 has_warning이 False가 되어 모호한 결정이
        # 확인 없이 공개되므로, 기본 문구로라도 채워 확인 대상으로 남긴다.
        return [], item["why"] or "AI가 다르게 이해할 수 있다고 봤어요", "", item["candidates"], item["draft_hint"]
    if _looks_deferred(item):
        return [], "녹취에 결론을 미루자는 표현이 있어요", "", [], ""
    if not item["final"]:
        unverified = item.get("unverified_final") or ""
        if unverified and any(phrase in unverified for phrase in AMBIGUOUS_PHRASES + REFERENT_PHRASES):
            return [], "근거를 원문에서 확인하지 못했어요", "", [], _draft_hint_text(unverified)
        candidates = [{"text": unverified, "evidence": "", "recommended": False}] if unverified else []
        return [], "근거를 원문에서 확인하지 못했어요", "", candidates, ""
    warnings = _drop_resolved(safety_warnings(item["final"], item["evidence"]), item, resolved_quotes)
    if not warnings:
        return [], "", item["final"], [], ""
    draft_hint = (
        _draft_hint_text(item["final"])
        if any(phrase in item["final"] for phrase in AMBIGUOUS_PHRASES + REFERENT_PHRASES) else ""
    )
    return (
        warnings, "", "",
        [{"text": item["final"], "evidence": "", "recommended": False}],
        draft_hint,
    )


# ---------------------------------------------------------------------------
# ③ 진행자 확정 + ④ 확정 문장 공개
#
# 진행자는 확인이 필요한 항목마다(Decision.needs_host) [AI 추천 문장 | 직접 쓰기 | 다음 회의로
# 넘김 | 이 결정 빼기] 중 하나를 고른다. 확인이 필요 없는 항목은 '직접 쓰기' 칸에 AI가 쓴 문장이
# 미리 들어 있고, 그 칸에 적힌 문장이 그대로 공개된다.
# 모든 항목을 고르지 않아도 공개할 수 있다 — 공개할 때 고르지 않은 확인 필요 항목은 '이 결정
# 빼기'로 처리된다(views._save_decision_edits). 공개할 문장이 없는 항목(Decision.blocks_publish)이
# 공개되는 일은 그래서 생기지 않고, publish_blockers는 마지막 그물로만 남는다.
# ---------------------------------------------------------------------------

# 진행자 확정 라디오 버튼 value. "candidate:12" 형태.
CHOICE_CANDIDATE_PREFIX = "candidate:"
CHOICE_CUSTOM = "custom"
CHOICE_UNDECIDED = "undecided"
# AI가 회의에 없던 결정을 만들어 냈을 때 그 항목을 지운다. '다음 회의로 넘김'과 달라야 하는
# 이유: 없던 안건을 이월하면 다음 회의마다 계속 보이게 된다.
CHOICE_DROP = "drop"


def context_around(source, evidence, window=1):
    """근거 문장이 전사본에서 실제로 있던 자리를 찾아 앞뒤로 window개씩 문장을 더해 돌려준다.

    근거 한 문장만으로는 판단하기 어려울 때(예: 확정 문장이 원문 여러 문장을 합쳐 썼는데
    근거는 그중 한 문장만 인용한 경우) 앞뒤 맥락을 보여주면 진행자가 판단하기 쉬워진다.
    근거를 원문에서 못 찾거나 앞뒤에 더할 문장이 없으면 빈 문자열을 돌려준다 — 화면에서
    근거와 똑같은 내용을 두 번 보여주지 않기 위해서다.

    경고에 찍힌 표현(예: '그쪽')이 왜 모호한지는 이 함수로 못 본다 — 그 표현은 근거 문장이
    아니라 확정 문장에서 나온 것이라 원문에서의 위치가 근거와 다를 수 있다. 그건 아래
    warning_context가 표현 자체를 원문에서 찾아 보여준다.
    """
    if not evidence or not source:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", source.strip())
    normalized_evidence = services._normalize_for_match(evidence)
    for i, sentence in enumerate(sentences):
        if services._normalize_for_match(sentence) == normalized_evidence:
            start, end = max(0, i - window), min(len(sentences), i + window + 1)
            if end - start <= 1:
                return ""
            return " ".join(sentences[start:end])
    return ""


_QUOTED_PHRASE = re.compile(r"'([^']+)'$")


def warning_context(source, warning, window=1):
    """경고 문구에 인용된 표현(예: "확정 문장에 모호한 표현이 있어요: '그쪽'")이 전사
    원문 어디서 나왔는지 앞뒤 맥락과 함께 보여준다.

    이 표현은 확정 문장(AI가 쓴 문장)에서 찾은 것이지, 근거 문장에서 찾은 게 아니다 — 그래서
    context_around와 달리 근거 위치가 아니라 '표현 자체'를 원문에서 직접 검색한다. 날짜·
    시각·숫자 충돌 경고("...섞여 있어요: 30개, 50개")처럼 인용 부호가 없는 경고는 그 자체로
    이미 어떤 값이 충돌하는지 다 보여주므로 빈 문자열을 돌려준다.
    """
    match = _QUOTED_PHRASE.search(warning)
    if not match or not source:
        return ""
    phrase = match.group(1)
    sentences = re.split(r"(?<=[.!?])\s+", source.strip())
    for i, sentence in enumerate(sentences):
        if phrase in sentence:
            start, end = max(0, i - window), min(len(sentences), i + window + 1)
            return " ".join(sentences[start:end])
    return ""


def undecided_sentence(topic):
    """'다음 회의로 넘김'을 고른 항목의 확정 문장.

    미결정 항목도 문장을 가져야 한다 — 공개되는 것은 어떤 상태에서나 final_text 하나이고,
    팀원 화면과 다음 회의의 이월 목록이 이 문장을 그대로 쓴다. 진행자는 탭 한 번만 하고
    문장은 서버가 만든다.
    """
    return "%s — 이번 회의에서 결론이 나지 않았음 (다음 회의로)" % topic


def publish_blockers(decisions):
    """공개할 문장이 없는 항목 — 확인이 필요한데 진행자가 아직 고르지 않은 것, 그리고 문장이 빈 것.

    화면은 이 수를 "고르지 않으면 빠지는 항목"으로 보여주고, 공개할 때 views가 이 항목들을
    '이 결정 빼기'로 처리한다. 그 뒤에도 남아 있으면 서버가 공개를 거부한다(마지막 그물).

    문장 유무를 함께 보는 이유: 팀원 화면은 final_text 하나만 보여주므로 문장이 없으면 번호만
    있는 빈 줄이 공개된다. AI가 모호 판정을 하면서 이유를 비워 보내거나, 이번 재설계 전에
    만들어진 무경고 draft가 그대로 넘어오는 경로가 있어 마지막 그물을 여기 둔다.
    """
    return [decision for decision in decisions if decision.blocks_publish]


def publish_decisions(meeting):
    """draft 항목을 공개로 넘긴다. 호출 전에 publish_blockers()가 비어 있어야 한다.

    '아직 미정'으로 넘긴 항목은 undecided가 되어 다음 회의로 이월되고(Phase D), 나머지는
    경고 유무와 무관하게 published가 되어 팀원 확인 대상이 된다.
    (공개된 수, 미결정으로 넘어간 수) 를 돌려준다.
    """
    drafts = list(meeting.decisions.filter(status=Decision.STATUS_DRAFT))
    undecided_ids = [decision.pk for decision in drafts if decision.marked_undecided]
    published_ids = [decision.pk for decision in drafts if not decision.marked_undecided]
    with transaction.atomic():
        if undecided_ids:
            Decision.objects.filter(pk__in=undecided_ids).update(status=Decision.STATUS_UNDECIDED)
        if published_ids:
            Decision.objects.filter(pk__in=published_ids).update(status=Decision.STATUS_PUBLISHED)
    return len(published_ids), len(undecided_ids)


def revise_final_text(decision, text):
    """공개된 항목의 확정 문장을 고치고 revised를 세운다 — 팀원 화면에서 "수정됨"으로 표시한다.

    팀원 알림은 호출한 쪽(views)이 보낸다. 예전 '확인했어요' 기록(DecisionAgreement)이 남아
    있으면 바뀐 문장과 맞지 않으므로 함께 지운다. 지워진 기록 수를 돌려준다.
    """
    with transaction.atomic():
        Decision.objects.filter(pk=decision.pk).update(final_text=text, revised=True)
        removed = decision.agreements.all().delete()[0]
    decision.final_text = text
    decision.revised = True
    return removed


def published_decisions(meeting):
    """팀원에게 보여줄 항목 — 공개된 것과 미결정으로 넘어간 것.

    draft는 절대 포함되지 않는다. 공개 전에는 팀원 화면에 확정된 결정이 아예 담기지 않아야
    하므로, 팀원 쪽 조회는 반드시 이 함수를 거친다.
    """
    return list(
        meeting.decisions
        .filter(status__in=[Decision.STATUS_PUBLISHED, Decision.STATUS_UNDECIDED])
        .prefetch_related("interpretations")
    )


# ---------------------------------------------------------------------------
# 녹취 원문 창 — 근거 문장의 위치
# ---------------------------------------------------------------------------


def _match_index(text):
    """대조용 문자열과 원래 위치 목록. 공백·문장부호를 지우고 남은 글자마다 원문 위치를 기억한다.

    근거 문장은 원문과 공백·부호가 조금씩 달라도 같은 문장으로 본다(_normalize_for_match와 같은
    기준을 부호까지 넓혔다) — STT 전사본은 쉼표·말줄임표가 들쭉날쭉해서다.
    """
    kept, positions = [], []
    for index, char in enumerate(text):
        if char.isalnum():
            kept.append(char)
            positions.append(index)
    return "".join(kept), positions


# 같은 근거 문장이 원문에 여러 번 나올 때, 각 자리 앞뒤로 이만큼(공백·부호를 뺀 글자 수)을 보고
# 결정 내용과 얼마나 겹치는지 잰다.
CONTEXT_WINDOW = 80


def _bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _occurrences(haystack, needle):
    """대조용 문자열에서 needle이 나오는 시작 위치 전부(겹쳐 나오는 것도 센다)."""
    found, at = [], haystack.find(needle)
    while at >= 0:
        found.append(at)
        at = haystack.find(needle, at + 1)
    return found


def _ranked_spans(source, evidence, context=""):
    """근거 문장이 원문에서 나오는 모든 (시작, 끝) 위치. 첫 번째가 대표 위치다.

    한 번만 나오면 그 자리다. 여러 번 나오면 각 자리 앞뒤 CONTEXT_WINDOW 글자가 context(그 결정의
    안건·확정 문장)와 두 글자 단위로 얼마나 겹치는지 보고 가장 많이 겹치는 자리를 대표로 앞에
    둔다 — "좋아요", "그렇게 하죠"처럼 짧은 맞장구는 회의 내내 되풀이되므로 처음 나온 자리를
    고르면 엉뚱한 대목을 가리키기 쉽다. 점수가 같으면 먼저 나온 자리를 대표로 둔다.
    """
    if not source or not evidence:
        return []
    haystack, positions = _match_index(source)
    needle, _ = _match_index(evidence)
    if not needle:
        return []
    starts = _occurrences(haystack, needle)
    if len(starts) > 1:
        wanted = _bigrams(_match_index(context)[0])
        def score(at):
            window = haystack[max(0, at - CONTEXT_WINDOW):at] + haystack[at + len(needle):at + len(needle) + CONTEXT_WINDOW]
            return len(_bigrams(window) & wanted)
        starts.sort(key=lambda at: -score(at))  # 정렬이 안정적이라 동점이면 먼저 나온 자리가 앞에 남는다.
    return [(positions[at], positions[at + len(needle) - 1] + 1) for at in starts]


def evidence_span(source, evidence, context=""):
    """근거 문장의 대표 위치 (시작, 끝). 못 찾으면 None.

    끝 위치는 마지막 글자 바로 뒤라서 source[start:end]가 그 구간이다. 여러 번 나오면
    context(그 결정의 안건·확정 문장)와 가장 가까운 자리를 고른다(_ranked_spans).
    """
    spans = _ranked_spans(source, evidence, context)
    return spans[0] if spans else None


def evidence_spans(source, evidences, context=""):
    """[{"start", "end", "label", "primary"}, ...] — 화면에서 하이라이트할 구간. 원문에서 찾은 것만, 겹치지 않게.

    evidences는 [(label, 근거 문장), ...]이다. label은 화면에서 어느 후보의 근거인지 표시하는 데
    쓴다(예: "후보 A"). 같은 구간이 여러 후보의 근거면 한 번만 담고 꼬리표를 합친다.

    근거 문장이 원문에 여러 번 나오면 모든 자리를 담되, context와 가장 가까운 대표 자리만
    primary=True다. 화면은 대표 자리로 스크롤하고 나머지는 옅게 칠한다 — 고른 자리가 틀렸어도
    사람이 다른 후보 자리를 볼 수 있게 하려는 것이다.
    """
    spans = {}
    for label, evidence in evidences:
        for rank, span in enumerate(_ranked_spans(source, evidence, context)):
            entry = spans.setdefault(span, {"labels": [], "primary": False})
            if label and label not in entry["labels"]:
                entry["labels"].append(label)
            entry["primary"] = entry["primary"] or rank == 0
    merged = []
    # 같은 자리에서 시작하면 긴 구간(문장 전체)을 먼저 둔다.
    for (start, end), entry in sorted(spans.items(), key=lambda item: (item[0][0], -item[0][1])):
        span = {"start": start, "end": end, "label": " · ".join(entry["labels"]), "primary": entry["primary"]}
        # 서로 걸쳐 있는 구간은 하나만 남긴다 — 하이라이트가 겹치면 화면에서 경계가 사라진다.
        # 대표 자리가 아닌 쪽이 대표 자리를 가리지 않도록, 앞의 것이 대표가 아니고 뒤의 것이 대표면 바꾼다.
        if merged and start < merged[-1]["end"]:
            if span["primary"] and not merged[-1]["primary"]:
                merged[-1] = span
            continue
        merged.append(span)
    return merged


# ---------------------------------------------------------------------------
# ④ 미결정 이월
# ---------------------------------------------------------------------------


# 미결정 사유를 하나도 찾지 못했을 때 보여줄 문구.
CARRYOVER_DEFAULT_REASON = "이번 회의에서 결론이 나지 않았어요"


def carryover_reason(decision):
    """이월 안건의 미결정 사유 한 줄 — AI가 본 '왜 갈리나', 없으면 첫 경고, 둘 다 없으면 기본 문구."""
    if decision.divergence_reason:
        return decision.divergence_reason
    if decision.warnings:
        return decision.warnings[0]
    return CARRYOVER_DEFAULT_REASON


def _participant_names(meeting):
    """그 회의의 참석자 이름 — 진행자를 맨 앞에, 나머지는 이름순.

    참석자를 고르지 않은 회의(기능 도입 전에 만든 회의 포함)는 알림 범위와 같은 규칙으로 팀 멤버
    전원을 참석자로 본다(notifications._recipients). prefetch된 목록만 써서 회의마다 쿼리가 늘지 않게 한다.
    """
    people = list(meeting.participants.all()) or list(meeting.team.members.all())
    people.sort(key=lambda user: (user.pk != meeting.host_id, user.username))
    return [user.username for user in people]


def carryover_decisions(meeting):
    """이 회의보다 먼저 만들어진 같은 팀 회의의 미결정 안건 중 아직 '처리됨'이 안 된 것.

    진행자가 '처리됨'을 누를 때까지(carryover_resolved_at이 채워질 때까지) 이후 회의마다
    계속 보인다 — 한 번 보고 사라지면 묻히기 때문이다.

    화면에 쓰는 임시 속성을 붙여 돌려준다(저장되지 않는다).
    - participant_names: 그 안건이 나온 회의의 참석자 이름 목록(상단 "회의명 (참석자)")
    - undecided_reason: 미결정 사유 한 줄(하단 "안건 – 미결정 사유")
    """
    decisions = list(
        Decision.objects
        .filter(
            meeting__team_id=meeting.team_id,
            meeting__created_at__lt=meeting.created_at,
            status=Decision.STATUS_UNDECIDED,
            carryover_resolved_at__isnull=True,
        )
        .select_related("meeting", "meeting__team")
        .prefetch_related("meeting__participants", "meeting__team__members")
        .order_by("meeting__created_at", "order", "id")
    )
    for decision in decisions:
        decision.participant_names = _participant_names(decision.meeting)
        decision.undecided_reason = carryover_reason(decision)
    return decisions
