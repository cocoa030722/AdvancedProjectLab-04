import os
import secrets
import string
from datetime import timedelta

from django.conf import settings
from django.db import models
from django.utils import timezone

# 혼동하기 쉬운 문자(0/O, 1/I)는 빼고 초대 코드를 만든다.
INVITE_CODE_ALPHABET = "".join(c for c in string.ascii_uppercase + string.digits if c not in "0O1I")


def _generate_invite_code():
    return "".join(secrets.choice(INVITE_CODE_ALPHABET) for _ in range(6))


class Team(models.Model):
    name = models.CharField(max_length=100, unique=True)
    invite_code = models.CharField(max_length=8, unique=True, editable=False, default=_generate_invite_code)
    members = models.ManyToManyField(settings.AUTH_USER_MODEL, related_name="teams")
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="created_teams")

    def __str__(self):
        return self.name


class Meeting(models.Model):
    STATUS_PROCESSING = "processing"
    STATUS_DONE = "done"
    STATUS_FAILED = "failed"

    team = models.ForeignKey(Team, on_delete=models.CASCADE, related_name="meetings")
    title = models.CharField(max_length=200)
    created_at = models.DateTimeField(auto_now_add=True)
    ended = models.BooleanField(default=False)
    deadline = models.DateField(null=True, blank=True)
    host = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="hosted_meetings")
    # 회의록(전사+요약). 지금은 저장 자리만 있고, 채우는 건 STT/LLM 작업에서 한다.
    record = models.TextField(blank=True)
    # 진행자가 고친 뒤 회의록이 마지막으로 바뀐 때(views.summary). 비어 있으면 AI가 만든 그대로다. 고친 뒤에 파일이 늘거나
    # 줄면 새로 만들어 덮지 않고, 고친 회의록에 바뀐 내용을 합친다(tasks._update_record).
    record_edited_at = models.DateTimeField(null=True, blank=True)
    # 공개를 취소한 때의 결정 내용 — [{"topic", "element", "decided", "evidence"}]. 결정을 지우고 다시 추출할 때 이미 정한
    # 것을 다시 묻지 않게 넘긴다(decision_compiler.compile_specs). 공개 중인 결정은 여기가 아니라 Decision이 기준이다.
    decided_prior = models.JSONField(default=list, blank=True, db_default=[])
    transcript = models.TextField(blank=True)
    processing_status = models.CharField(max_length=20, blank=True, default="")
    # 이 회의에 참석한 팀원. 결정 공개·수정 알림을 받는 범위다(meetalign.notifications).
    # 비어 있으면(기능 도입 전에 만든 회의) 팀 멤버 전원을 참석자로 본다. 회의를 볼 수 있는
    # 권한은 여전히 팀 멤버십이 정한다 — 참석하지 않은 팀원도 회의록과 결정은 볼 수 있다.
    participants = models.ManyToManyField(settings.AUTH_USER_MODEL, blank=True, related_name="attended_meetings")

    def __str__(self):
        return self.title

    @property
    def is_due_tomorrow(self):
        return self.deadline is not None and self.deadline - timezone.localdate() == timedelta(days=1)


# 녹음 대신 올릴 수 있는 회의 원문 텍스트 파일. 음성 인식을 건너뛰고 파일 내용을 그대로 녹취 원문으로 쓴다.
TEXT_TRANSCRIPT_EXTENSIONS = {".txt", ".md"}


class Recording(models.Model):
    STATUS_PROCESSING = "processing"
    STATUS_DONE = "done"
    STATUS_FAILED = "failed"
    # 실시간 세션을 끝내면 합친 녹음이 이 상태로 등록된다 — 아직 전사하지 않았다. 회의 화면에서 '제출하고 회의록
    # 만들기'를 누르면 다른 업로드와 함께 처리된다(views.meeting_detail).
    STATUS_READY = "ready"

    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE, related_name="recordings")
    file = models.FileField(upload_to="recordings/")
    transcript = models.TextField(blank=True)
    status = models.CharField(max_length=20, default=STATUS_PROCESSING)
    error_message = models.CharField(max_length=300, blank=True, default="")
    # 올릴 때 이 녹음 줄에 적은 말한 사람 수. 화자 분리가 그 수로 목소리를 묶는다(services.transcribe). 비어 있으면
    # 화자 분리가 목소리 차이로 스스로 추정한다(DIARIZATION_THRESHOLD). 다시 시도할 때도 같은 값을 쓰려고 저장한다.
    speaker_count = models.PositiveSmallIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    @property
    def filename(self):
        return os.path.basename(self.file.name)

    @property
    def is_text(self):
        """녹음이 아니라 회의 원문 텍스트 파일인가(TEXT_TRANSCRIPT_EXTENSIONS)."""
        return os.path.splitext(self.file.name)[1].lower() in TEXT_TRANSCRIPT_EXTENSIONS

    def __str__(self):
        return self.filename


class SttUsage(models.Model):
    """외부 STT(CLOVA Speech)로 전사한 음성 길이(초) 기록. 이번 달 무료 사용량이 남았는지 판단하는 데 쓴다.
    녹음을 지워도 그 달에 쓴 양은 그대로 남아야 하므로 recording이 사라지면 비워 둔다(SET_NULL)."""
    recording = models.ForeignKey(Recording, on_delete=models.SET_NULL, null=True, blank=True, related_name="stt_usages")
    audio_seconds = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return "%d초 (%s)" % (self.audio_seconds, self.created_at)


class ChatMessage(models.Model):
    """회의 내용에 대해 질문하는 대화창의 기록. 사용자별로 따로 저장되어
    다음 질문을 할 때 이전 대화를 참고할 수 있게 한다. 익명 대화창(Question)과는 별개다."""
    ROLE_USER = "user"
    ROLE_ASSISTANT = "assistant"

    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE, related_name="chat_messages")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="chat_messages")
    role = models.CharField(max_length=10, choices=[(ROLE_USER, "user"), (ROLE_ASSISTANT, "assistant")])
    text = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self):
        return "%s(%s): %s" % (self.user, self.role, self.text[:30])


class Question(models.Model):
    """회의별 익명 질문. 질문과 답변은 팀원 모두에게 공개하고, 작성자는 누구에게도
    보여주지 않는다. user는 본인 질문에 '내 질문' 표시를 붙이는 데만 쓴다."""
    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE, related_name="questions")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="questions")
    # 결정 확인 카드에서 보낸 질문이면 어떤 결정에 대한 질문인지. 대화창에서 보낸 질문은 비어 있다.
    # 익명 대화창에서 질문 옆에 그 결정 문장을 보여주는 데 쓴다(작성자는 여전히 비공개).
    # 결정이 지워져도 질문 자체는 주최자가 답할 몫이라 남겨 둔다(SET_NULL).
    decision = models.ForeignKey("Decision", on_delete=models.SET_NULL, null=True, blank=True, related_name="questions")
    text = models.TextField()
    answer = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.text[:30]


# ---------------------------------------------------------------------------
# 결정 사항 추출 기능.
#
# 흐름: 회의 원문에서 '결정 사항'를 뽑고(①), 모호한 항목마다 해석 후보를 만들어(②)
# 진행자에게만 참고로 보여준다. 진행자가 항목마다 확정하거나 '아직 미정'으로 넘기고(③),
# "확정된 결정 공개"를 누르면 팀원 전원에게 보인다(④). 팀원은 항목마다 확인했는지 또는
# 자기 이해와 달랐는지를 남긴다(⑤).
#
# ※ 블라인드 투표 모드(보류): 팀원 전원이 해석을 블라인드로 동시 선택하고 집계로 판정하는
#    방식을 먼저 만들었다가(DecisionVote 모델 + 전원일치/갈림/미결정 판정) 진행자 확정
#    모드로 방향을 바꿨다. 되살릴 때 참고할 구현은 커밋 7eb074a(블라인드 선택 화면)과
#    ac6fb89(분기 판정)에 남아 있다. 다시 실험한다면 DecisionVote(decision, user,
#    kind=interpretation|custom|not_decided, interpretation, custom_text,
#    unique(decision,user))를 새 마이그레이션으로 추가하면 된다 — 아래 모델들은 그대로 둔
#    채 옆에 붙일 수 있는 구조다.
# ---------------------------------------------------------------------------


class Decision(models.Model):
    """회의 원문에서 뽑은 결정 하나와, 그대로 공개될 확정 문장.

    what은 안건 한 줄, final_text는 팀원에게 그대로 공개되는 문장이다. who·due_text·
    done_criteria·confirm_state는 이번 재설계 전 레코드를 보존하려고 남겨 둔 칸이고 신규
    추출에서는 채우지 않는다 — 공개 기준이 둘이 되지 않게 하려는 것이다.

    AI가 다르게 이해될 수 있다고 본 항목은 divergence_reason이 차고, 규칙 안전망이 걸린
    항목은 warnings가 찬다. 둘 중 하나라도 있으면(has_warning) 진행자가 확인해야 공개된다.

    status는 draft(진행자 검토 중) → published(확정 문장 공개) 로 가고, 진행자가 '다음 회의로
    넘김'을 고른 항목만 undecided가 되어 다음 회의로 이월된다.
    """

    CONFIRM_CONFIRMED = "confirmed"
    CONFIRM_DISCUSSING = "discussing"
    CONFIRM_UNSET = "unset"
    CONFIRM_CHOICES = [
        (CONFIRM_CONFIRMED, "확정"),
        (CONFIRM_DISCUSSING, "논의중"),
        (CONFIRM_UNSET, "미정"),
    ]

    STATUS_DRAFT = "draft"
    STATUS_PUBLISHED = "published"
    STATUS_UNDECIDED = "undecided"
    STATUS_CHOICES = [
        (STATUS_DRAFT, "진행자 검토 중"),
        (STATUS_PUBLISHED, "공개됨"),
        (STATUS_UNDECIDED, "미결정"),
    ]

    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE, related_name="decisions")
    order = models.PositiveSmallIntegerField(default=0)
    who = models.CharField(max_length=200, blank=True, default="")
    what = models.TextField(blank=True, default="")
    due_text = models.CharField(max_length=200, blank=True, default="")
    done_criteria = models.TextField(blank=True, default="")
    confirm_state = models.CharField(max_length=12, choices=CONFIRM_CHOICES, default=CONFIRM_UNSET)
    # 규칙 안전망이 붙인 사유 문자열 목록.
    # 예: ["확정 문장에 모호한 표현이 있어요: '나중에'", "원문에 다른 날짜가 섞여 있어요: 금요일, 월요일"].
    warnings = models.JSONField(default=list, blank=True)
    # AI가 쓴 "왜 다르게 이해할 수 있나" 한 줄. 비어 있으면 AI가 명확하다고 본 결정이다.
    # 규칙 사유(warnings)와 나란히 두는 이유: 화면에서 AI 이유를 앞에 굵게, 규칙 사유를
    # 그 아래 작게 보여주기 때문이다. 둘 중 하나라도 있으면 진행자 확인 대상이다(has_warning).
    divergence_reason = models.TextField(blank=True, default="")
    impact = models.TextField(blank=True, default="")
    status = models.CharField(max_length=12, choices=STATUS_CHOICES, default=STATUS_DRAFT)
    # 그대로 공개되는 확정 문장. 공개 경로는 이 칸 하나뿐이다(published_text).
    # 확인이 필요 없던 항목은 AI가 쓴 문장, 확인이 필요했던 항목은 진행자가 고르거나 직접 쓴
    # 문장, '다음 회의로 넘김'은 undecided_sentence()가 만든 문장이 들어온다. 문장이 비어 있는
    # 항목은 공개할 수 없다(publish_blockers가 막는다).
    final_text = models.TextField(blank=True, default="")
    # 명확하다고 본 항목에 AI가 처음 쓴 문장. 진행자가 고쳤는지 알아본다(decision_compiler.decided_element).
    original_text = models.TextField(blank=True, default="", db_default="")
    # 진행자가 [결정 확인 사항]에서 고쳐 적은 애매한 요소. 비어 있으면 자동으로 만든다(decision_compiler.decided_element).
    element_text = models.TextField(blank=True, default="", db_default="")
    # 앞선 추출에서 이미 결정한 애매한 점이면 그 애매한 점. 다시 묻지 않고 그때 결정한 문장으로 시작한다.
    settled_from = models.TextField(blank=True, default="", db_default="")
    # AI가 쓴 후보 중 모호어·지시어가 남아 선택지에서는 빠졌지만("_parse_candidates"),
    # 그 부분만 빈칸 표시로 바꾸면 '직접 쓰기'의 출발점으로 쓸 만한 문장. 담당자·기한처럼
    # AI가 이미 정한 부분은 살리고 못 정한 부분만 채우면 되게 한다. 없으면 빈 문자열.
    draft_hint = models.TextField(blank=True, default="")
    # AI가 '명확'이라고 본 결정의 근거가 된 전사 원문 문장. 확인이 필요한 결정은 후보마다
    # 근거(Interpretation.evidence)가 따로 있어 여기를 비워 둔다. 결정 확인 화면의 전사 원본
    # 창에서 이 문장을 찾아 하이라이트한다.
    evidence = models.TextField(blank=True, default="")
    # 진행자가 '아직 미정'으로 넘긴 항목. 공개 시점에 status=undecided가 된다.
    marked_undecided = models.BooleanField(default=False)
    # 공개 뒤에 확정 문장이 수정된 항목. 팀원 화면에 "수정됨" 표시를 붙이는 데 쓴다.
    # 수정하면 팀원에게 알림(Notification)이 간다.
    revised = models.BooleanField(default=False)
    # 미결정으로 이월된 안건을 진행자가 "처리됨"으로 닫은 시각. null이면 이후 회의 화면에 계속 보인다.
    carryover_resolved_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["order", "id"]
        constraints = [models.UniqueConstraint(fields=["meeting", "order"], name="unique_decision_order")]

    def __str__(self):
        return "%s / %s" % (self.who or "?", (self.what or "")[:30])

    @property
    def has_warning(self):
        """진행자가 확인해야 하는 항목인가 — AI가 갈린다고 봤거나 규칙이 걸렸거나."""
        return bool(self.warnings or self.divergence_reason)

    @property
    def needs_host(self):
        """진행자가 손대야 하는 항목 — 확인이 필요하거나, 공개할 문장이 아직 없거나.

        화면의 묶음 분리와 배지가 이 판정을 쓴다. 문장 유무를 함께 보는 이유: 이번 재설계
        전에 만들어진 무경고 draft는 final_text가 비어 있어, '그대로 공개'로 분류하면 번호만
        있는 빈 줄이 공개된다.
        """
        return self.has_warning or not self.published_text

    @property
    def blocks_publish(self):
        """이 항목 때문에 공개를 막아야 하는가 — 공개할 문장이 없으면 막는다.

        조건은 이 하나다. '다음 회의로 넘김'을 고른 항목도 문장을 받으므로
        (decision_compiler.undecided_sentence) 여기서 갈라지지 않는다. 화면의 버튼 비활성
        판정과 서버의 거부가 이 프로퍼티 하나를 같이 쓴다.
        """
        return not self.published_text

    @property
    def published_text(self):
        """팀원에게 보여줄 확정 내용. 어떤 상태에서나 이 문장 하나다 — 폴백은 없다.

        명확한 결정은 AI가 쓴 문장, 확인이 필요했던 결정은 진행자가 고른 문장, '다음 회의로
        넘김'은 undecided_sentence()가 만든 문장이 여기 들어온다.
        """
        return self.final_text


class Interpretation(models.Model):
    """확인이 필요한 Decision 하나에 대해 AI가 만든, 그대로 공개될 확정 문장 후보.

    해석이 아니라 완성된 문장이다 — 진행자가 고르면 그 문장이 복사되어 final_text가 되고
    팀원에게 그대로 공개된다. 그래서 누가·무엇을·언제까지·완료 기준이 문장 안에 들어 있어야 한다.

    evidence는 녹취 원문에 그대로 등장하는 문장이어야 하며, 지어낸 근거가 붙은 후보는 저장
    단계에서 버린다(공백을 무시한 뒤 원문에 그 문장이 실제로 있는지 비교한다).
    정답은 없다 — recommended는 근거가 가장 강한 하나를 가리키는 배지일 뿐이고, 미리 선택해
    두지 않는다. 후보 목록 자체는 진행자에게만 보여주고 팀원에게는 보여주지 않는다.
    """

    decision = models.ForeignKey(Decision, on_delete=models.CASCADE, related_name="interpretations")
    order = models.PositiveSmallIntegerField(default=0)
    text = models.TextField()
    evidence = models.TextField(blank=True, default="")
    # 근거가 가장 강한 후보 하나에만 True. 화면의 'AI 추천' 배지로만 쓰고, 미리 선택해 두지는
    # 않는다 — 진행자가 읽고 직접 골라야 하기 때문이다.
    recommended = models.BooleanField(default=False)
    # AI가 이 문장에서 빈칸을 채운 자리와 그 출처.
    # [{"gap": "기한|담당|범위|선택지", "value": "채운 값", "source": "원문|회의정보|AI추정",
    #   "quote": "source가 '원문'일 때 전사본에서 인용한 구절"}]
    # source는 서버가 검증해서 넣는다(decision_checks.verify_fill_sources) — AI가 "원문"이라고
    # 주장해도 그 인용이 전사본에 없으면 "AI추정"으로 내린다. 진행자 화면은 "AI추정" 자리만
    # 색으로 강조한다. 추출과 화면은 서로 다른 요청이라 화면에서 다시 계산할 수 없어 저장한다.
    fills = models.JSONField(default=list, blank=True)

    class Meta:
        ordering = ["order", "id"]
        constraints = [models.UniqueConstraint(fields=["decision", "order"], name="unique_interpretation_order")]

    @property
    def label(self):
        """화면에 쓰는 '후보 A/B/C' 꼬리표."""
        return chr(ord("A") + self.order) if self.order < 26 else str(self.order + 1)

    def __str__(self):
        return "후보 %s: %s" % (self.label, self.text[:30])


class DecisionAgreement(models.Model):
    """공개된 결정에 대한 팀원별 확인 기록.

    kind=ack는 "확인했어요", kind=differ는 "제 이해와 달랐어요"다. comment는 differ에
    덧붙이는 한 줄 의견(선택)이다.

    (항목, 사용자) 쌍으로 유일하고 나중에 수정할 수 있다 — 진행자 집계는 항상
    현재 선택 기준이다. user를 저장하는 목적은 중복 방지와 본인 화면의 '내 선택' 표시뿐이고,
    누가 differ를 골랐는지는 어떤 화면에도 내보내지 않는다.
    한 줄 의견도 작성자를 비공개로 묶어서 보여준다.
    """

    KIND_ACK = "ack"
    KIND_DIFFER = "differ"
    KIND_CHOICES = [
        (KIND_ACK, "확인했어요"),
        (KIND_DIFFER, "제 이해와 달랐어요"),
    ]

    decision = models.ForeignKey(Decision, on_delete=models.CASCADE, related_name="agreements")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="decision_agreements")
    kind = models.CharField(max_length=10, choices=KIND_CHOICES, default=KIND_ACK)
    comment = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("decision", "user")

    @property
    def differs(self):
        return self.kind == self.KIND_DIFFER

    def __str__(self):
        return "%s - %s" % (self.decision_id, self.kind)


class Checkpoint(models.Model):
    """착수 체크포인트(Phase E). 공개된 결정에서 본인이 담당자인 항목에 "완료 모습 한 줄"을
    쓰면, AI가 확정된 결정과 대조해 '맞음 / 차이 있음(이유 한 줄)'을 돌려준다."""

    VERDICT_MATCH = "match"
    VERDICT_DIFF = "diff"
    VERDICT_UNKNOWN = "unknown"
    VERDICT_CHOICES = [
        (VERDICT_MATCH, "맞음"),
        (VERDICT_DIFF, "차이 있음"),
        (VERDICT_UNKNOWN, "판정 실패"),
    ]

    decision = models.ForeignKey(Decision, on_delete=models.CASCADE, related_name="checkpoints")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="decision_checkpoints")
    expected_text = models.TextField()
    verdict = models.CharField(max_length=10, choices=VERDICT_CHOICES, default=VERDICT_UNKNOWN)
    reason = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ("decision", "user")

    def __str__(self):
        return "%s - %s" % (self.decision_id, self.verdict)


class Notification(models.Model):
    """참석자에게 보내는 결정 확인 알림. 진행자가 확정 문장을 공개하거나, 공개 뒤에 고치면 진행자를
    뺀 참석자마다 생긴다(한 사람에게 회의당 하나 — meetalign.notifications).

    상단 메뉴의 알림 아이콘·알림 목록, 회의 목록 배지, 회의 화면 안내가 모두 '읽지 않은 알림'
    (read_at이 비어 있는 행)을 본다. 팀원이 그 회의의 결정 확인 화면을 열면 그 회의의 알림은
    읽은 것으로 보고 지운다. read_at은 그 전에 읽음 처리만 해 두던 행을 가려내려고 남겨 둔 칸이다.
    """

    KIND_PUBLISHED = "published"
    KIND_REVISED = "revised"
    KIND_CHOICES = [
        (KIND_PUBLISHED, "새 결정 공개"),
        (KIND_REVISED, "결정 수정"),
    ]

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="notifications")
    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE, related_name="notifications")
    kind = models.CharField(max_length=12, choices=KIND_CHOICES)
    message = models.CharField(max_length=300)
    created_at = models.DateTimeField(auto_now_add=True)
    read_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [models.Index(fields=["user", "read_at"])]

    @property
    def is_unread(self):
        return self.read_at is None

    def __str__(self):
        return "%s → %s: %s" % (self.meeting_id, self.user_id, self.kind)


# ---------------------------------------------------------------------------
# 실시간 회의 세션.
#
# 진행자가 회의 화면에서 '실시간 녹음'을 누르면 세션이 열린다. 브라우저가 녹음을 짧은 조각(LiveChunk)으로
# 잘라 올리고, 서버가 조각마다 바로 전사해 이어 붙인다. 몇 조각마다 AI가 새 녹취를 읽고 애매한 점(LiveFlag)을
# 올리며, 팀원은 같은 화면에 들어와 함께 본다. 종료하면 조각 녹음을 하나로 합쳐 일반 녹음(Recording)으로 넘기고,
# 그 뒤는 녹음을 올렸을 때와 같다(화자 분리를 포함한 통합 전사 → 회의록 → 결정 추출). meetalign.live 참고.
# ---------------------------------------------------------------------------


class LiveSession(models.Model):
    STATUS_RECORDING = "recording"
    STATUS_PAUSED = "paused"
    STATUS_ENDED = "ended"
    STATUS_CHOICES = [(STATUS_RECORDING, "녹음 중"), (STATUS_PAUSED, "일시정지"), (STATUS_ENDED, "종료")]

    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE, related_name="live_sessions")
    started_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    status = models.CharField(max_length=12, choices=STATUS_CHOICES, default=STATUS_RECORDING)
    started_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(null=True, blank=True)
    # 예전에 AI가 고쳐 쓰던 '지금까지 회의 상태' 요약. 지금은 분석마다 녹취 전체를 보내서 쓰지 않는다(meetalign.live).
    state_summary = models.TextField(blank=True, default="")
    # 이 순번까지의 조각은 애매함 분석을 마쳤다. 다음 분석은 그 뒤 조각부터 읽는다.
    analyzed_seq = models.IntegerField(default=-1)
    # 진행자가 화면에서 정한 판단 딜레이 시간(분석 간격, 초). 비어 있으면 LIVE_ANALYZE_INTERVAL_SECONDS(live.analyze_interval).
    analyze_interval = models.PositiveSmallIntegerField(null=True, blank=True)
    # 종료할 때 진행자가 적은 말한 사람 수. 합친 녹음(Recording.speaker_count)으로 넘긴다.
    speaker_count = models.PositiveSmallIntegerField(null=True, blank=True)
    # 종료 뒤 조각을 합쳐 만든 녹음. 합치기가 실패하면 비어 있고 사유가 error에 남는다.
    recording = models.ForeignKey("Recording", on_delete=models.SET_NULL, null=True, blank=True, related_name="+")
    error = models.CharField(max_length=300, blank=True, default="")

    class Meta:
        ordering = ["-started_at", "-id"]

    @property
    def is_active(self):
        return self.status != self.STATUS_ENDED

    def __str__(self):
        return "%s 실시간 세션 #%s" % (self.meeting, self.pk)


class LiveChunk(models.Model):
    STATUS_PENDING = "pending"
    STATUS_DONE = "done"
    STATUS_FAILED = "failed"

    session = models.ForeignKey(LiveSession, on_delete=models.CASCADE, related_name="chunks")
    # 브라우저가 매긴 순번(0부터). 조각은 동시에 올라와 순서가 뒤섞일 수 있어서 이 번호로 이어 붙인다.
    seq = models.PositiveIntegerField()
    file = models.FileField(upload_to="live_chunks/")
    transcript = models.TextField(blank=True, default="")
    status = models.CharField(max_length=10, default=STATUS_PENDING)
    # 브라우저가 잰 이 조각의 녹음 길이(밀리초). 다 더하면 지금까지 녹음된 시간이라, 화면을 떠났다 돌아와도 녹음 시간이
    # 00:00부터가 아니라 이어서 보인다.
    duration_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["seq"]
        constraints = [models.UniqueConstraint(fields=["session", "seq"], name="unique_live_chunk_seq")]


class LiveFlag(models.Model):
    """실시간 세션에서 AI가 올린 애매한 점 하나. 진행자가 체크하면 '처리됨'이 되고, 회의 뒤 결정 추출은 처리된
    애매함을 다시 문제 삼지 않는다(decision_compiler — 회의 정보의 '회의 중 처리한 애매한 점')."""

    session = models.ForeignKey(LiveSession, on_delete=models.CASCADE, related_name="flags")
    # 어느 안건의 무슨 문제인지 짧게("자료조사 기한"). 같은 안건의 같은 문제를 다른 표현으로 다시 올리지 않게 묶는다.
    # 예전 것과 규칙이 못 정한 것은 비어 있다.
    topic = models.CharField(max_length=60, blank=True, default="")
    # 녹취에 나온 애매한 표현(그대로 인용)과 어떤 애매함인지 한 줄.
    phrase = models.CharField(max_length=300)
    reason = models.TextField()
    resolved = models.BooleanField(default=False)
    resolved_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="+")
    resolved_at = models.DateTimeField(null=True, blank=True)
    # 회의에서 뒤에 정해져 AI가 자동으로 '확인함'으로 바꾼 것인가(진행자가 직접 체크했으면 False). 자동 확인은 가벼운 모델의
    # 판단이라, 회의 뒤 결정 추출의 '처리한 애매한 점'으로 넘기지 않는다 — 결정 확인이 큰 모델로 다시 본다.
    resolved_auto = models.BooleanField(default=False)
    # 자동 확인의 근거가 된 말(녹취 그대로). 진행자가 자동 확인을 되돌려도 남겨 두어, 같은 것을 다시 자동 확인하지 않는다.
    settled_quote = models.CharField(max_length=300, blank=True, default="")
    # 진행자가 잘못 짚었다고 지운 것(화면의 ×). 지우지 않고 남겨 두는 이유: 다음 분석에 "잘못 짚은 것"으로 알려 같은
    # 애매함을 다시 올리지 않게 한다. 화면에도, 회의 뒤 결정 추출의 '처리한 애매한 점'에도 넣지 않는다.
    dismissed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self):
        return self.phrase[:30]
