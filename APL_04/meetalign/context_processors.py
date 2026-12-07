from datetime import timedelta

from django.utils import timezone

from . import notifications
from .models import Meeting


def due_soon(request):
    """내일 마감인 회의를 모든 화면 상단 배너에서 보여주기 위한 전역 컨텍스트."""
    if not request.user.is_authenticated:
        return {}
    meetings = Meeting.objects.filter(
        team__members=request.user, deadline=timezone.localdate() + timedelta(days=1)
    ).select_related("team")
    return {"due_soon": meetings}


def notification_count(request):
    """상단 메뉴 알림 아이콘에 붙는 '읽지 않은 결정 알림' 개수."""
    if not request.user.is_authenticated:
        return {}
    return {"unread_notifications": notifications.unread_count(request.user)}


# 화면 모양 — 기본은 목록(원래 모양)이고, '서가로 보기'를 고르면 쿠키에 남겨(서가 화면의 버튼 — _bookshelf.html)
# 모든 화면을 도서관 모양으로 보낸다.
VIEW_COOKIE = "meetalign_view"


def library_view(request):
    """plain_view: 도서관 모양(서가·펼친 책·배경 그림) 없이 원래 모양으로 보낼까. 서버가 처음부터 맞는 모양으로 보내야 한다 —
    도서관 모양으로 보낸 뒤 스크립트가 바꾸면, 모든 요소의 색 전환 효과(base.html의 *)가 돌아 화면을 옮길 때마다 깜빡였다.
    기본값은 목록 모양이다 — 쿠키에 '서가로 보기'(shelf)가 남아 있을 때만 도서관 모양으로 보낸다."""
    return {"plain_view": request.COOKIES.get(VIEW_COOKIE) != "shelf"}
