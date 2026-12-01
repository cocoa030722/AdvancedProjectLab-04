from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("signup/", views.signup, name="signup"),
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),
    path("teams/join/", views.team_join, name="team_join"),
    path("notifications/", views.notification_list, name="notification_list"),
    path("teams/<int:team_id>/meetings/", views.meeting_list, name="meeting_list"),
    path("teams/<int:team_id>/meetings/new/", views.meeting_create, name="meeting_create"),
    path("meetings/<int:meeting_id>/", views.meeting_detail, name="meeting_detail"),
    path("meetings/<int:meeting_id>/result/", views.meeting_result, name="meeting_result"),
    path("meetings/<int:meeting_id>/recordings/<int:recording_id>/", views.recording_file, name="recording_file"),
    path("meetings/<int:meeting_id>/recordings/<int:recording_id>/retry/", views.recording_retry, name="recording_retry"),
    path("meetings/<int:meeting_id>/recordings/<int:recording_id>/delete/", views.recording_delete, name="recording_delete"),
    path("meetings/<int:meeting_id>/recordings/<int:recording_id>/speakers/", views.recording_speakers,
         name="recording_speakers"),
    path("meetings/<int:meeting_id>/live/start/", views.live_start, name="live_start"),
    path("meetings/<int:meeting_id>/live/<int:session_id>/", views.live_session, name="live_session"),
    path("meetings/<int:meeting_id>/live/<int:session_id>/state/", views.live_state, name="live_state"),
    path("meetings/<int:meeting_id>/live/<int:session_id>/chunk/", views.live_chunk, name="live_chunk"),
    path("meetings/<int:meeting_id>/live/<int:session_id>/control/", views.live_control, name="live_control"),
    path(
        "meetings/<int:meeting_id>/live/<int:session_id>/flags/<int:flag_id>/",
        views.live_flag, name="live_flag",
    ),
    path("meetings/<int:meeting_id>/chat/", views.chat, name="chat"),
    path("meetings/<int:meeting_id>/inbox/", views.inbox, name="inbox"),
    path("meetings/<int:meeting_id>/summary/", views.summary, name="summary"),
    path("meetings/<int:meeting_id>/answers/", views.answers, name="answers"),
    path("meetings/<int:meeting_id>/record.txt", views.record_file, name="record_file"),
    # 결정 사항 추출 기능 (실험 기능)
    path("meetings/<int:meeting_id>/decisions/", views.decision_ack, name="decision_ack"),
    path("meetings/<int:meeting_id>/decisions/review/", views.decision_review, name="decision_review"),
    path(
        "meetings/<int:meeting_id>/decisions/review/progress/",
        views.decision_compile_progress, name="decision_compile_progress",
    ),
    path(
        "meetings/<int:meeting_id>/decisions/<int:decision_id>/agree/",
        views.decision_agree, name="decision_agree",
    ),
    path(
        "meetings/<int:meeting_id>/decisions/<int:decision_id>/ask/",
        views.decision_ask, name="decision_ask",
    ),
    path(
        "meetings/<int:meeting_id>/decisions/<int:decision_id>/carryover/resolve/",
        views.decision_carryover_resolve, name="decision_carryover_resolve",
    ),
]
