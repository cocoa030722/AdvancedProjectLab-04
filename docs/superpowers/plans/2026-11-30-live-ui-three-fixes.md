# 실시간 회의 화면 UI 3건 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 실시간 회의 화면에서 인원 입력을 다른 화면과 통일하고, 판정 딜레이를 이름 붙은 선택지 3개로 바꾸고, 애매한 점이 뜰 때 화면 가장자리 빨간 글로우로 주변시에 알린다.

**Architecture:** 전부 템플릿·CSS·인라인 JS 변경이다. 서버 코드는 건드리지 않는다 — `live.clamp_interval()`이 5·15·60을 그대로 통과시키고 `action=interval` 엔드포인트도 그대로 쓴다. 공용 `.speakers-edit` 스타일만 `meeting_detail.html`에서 `base.html`로 옮긴다. 알림 오버레이는 1초마다 다시 그려지는 `#live-flags` **밖**에 둔다.

**Tech Stack:** Django 6.1.2 템플릿, 바닐라 JS(인라인), CSS. 테스트는 Django `TestCase` + 렌더 문자열 검사(이 저장소의 기존 방식).

**Spec:** `docs/superpowers/specs/2026-11-30-live-ui-three-fixes-design.md`

## Global Constraints

- **서버 코드 변경 금지.** `views.py`, `live.py`, `models.py`를 수정하지 않는다. `interval_min`/`interval_max`/`interval_step` 컨텍스트도 더 쓰지 않더라도 지우지 않는다.
- **다른 화면의 모양 변경 금지.** `meeting_detail.html`은 `.speakers-edit` 규칙이 `base.html`로 옮겨 간 뒤에도 렌더 결과가 같아야 한다.
- **줄바꿈은 CRLF.** `live.html`, `base.html`, `meeting_detail.html`, `tests.py` 모두 CRLF다. 편집 후 LF 줄이 섞이지 않게 한다.
- **테스트는 WSL에서 돌린다.** Windows의 Smart App Control이 PyAV DLL을 막아 8건이 실패한다. 명령: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign'`
- **문구는 아래 값 그대로** (사양서에서 확정):
  - 라벨: `AI가 애매한 점을 찾는 간격`
  - `빠르게` / `5초마다` / `바로 짚어 주지만 한도가 빨리 줄어요`
  - `보통` / `15초마다` / `대부분 이걸로 충분해요`
  - `아껴 쓰기` / `60초마다` / `한도를 아끼지만 늦게 알려 줘요`
  - 인원: `말한 사람` … `명`, placeholder `자동`
  - 알림 글자: `⚠ 애매한 점`
- **깜빡임은 초당 3회 미만** (WCAG 2.3.1). 가장자리 글로우는 1.5초 주기 3회 = 초당 0.67회.
- **빨강만으로 알리지 않는다.** 글로우에는 항상 글자가 따라붙는다(적색약).

## Review Focus

사양이 함축하지만 어느 작업의 주 테스트도 다루지 않는 입력·상황 다섯 가지다. 각 줄의 테스트는 해당 코드를 가진 작업에 넣어 두었다.

1. **세션 간격이 5·15·60이 아닐 때**(이 변경 전 슬라이더로 45초를 정한 기존 세션) — 아무 라디오도 체크되지 않고 `지금 45초마다`가 보여야 한다. 체크된 라디오가 실제 동작과 다른 말을 하면 안 된다. → Task 2
2. **팀원이 간격을 바꾸려 할 때** — 라디오가 `disabled`이고, 그래도 요청을 보내면 서버가 403으로 거절해야 한다(기존 동작 유지). → Task 2
3. **세션이 끝난 뒤**(`status === "ended"`) — 간격 줄이 숨고, 글로우가 울리지 않아야 한다. 끝난 세션을 새로 고쳤을 때 빨간 화면이 번쩍이면 안 된다. → Task 3
4. **애매한 점이 이미 있는 화면에 처음 들어갈 때** — 글로우가 울리지 않아야 한다. 입장할 때마다 번쩍이면 알림의 뜻이 없어진다(`seenFlags`가 `null`인 첫 렌더). → Task 3
5. **인원을 20보다 크게 적어 제출할 때** — 서버가 거절하는 기존 동작이 유지되어야 한다. 입력의 `max`만 바뀌고 검증이 느슨해지면 안 된다. → Task 1

---

### Task 1: 인원 입력 통일

**Files:**
- Modify: `APL_04/meetalign/templates/meetalign/base.html` (`.field` 규칙 근처, 167행 부근 — `.speakers-edit` 규칙 4줄을 새로 넣는다)
- Modify: `APL_04/meetalign/templates/meetalign/meeting_detail.html:202-205` (옮겨 간 `.speakers-edit` 규칙 4줄을 지운다)
- Modify: `APL_04/meetalign/templates/meetalign/live.html` (`#live-speakers` 입력, 36-37행 부근 / `.live-bar #live-speakers` 규칙)
- Test: `APL_04/meetalign/tests.py` (`LiveSessionTests`)

**Interfaces:**
- Consumes: 없음
- Produces: `base.html`의 공용 `.speakers-edit` 클래스. Task 2·3은 쓰지 않는다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`LiveSessionTests`에 넣는다.

```python
def test_the_live_bar_asks_for_the_speaker_count_like_the_meeting_screen(self):
    """인원 입력이 회의 화면(.speakers-edit)과 같은 모양·같은 문구여야 한다 — 같은 값을 묻는 칸이다."""
    session = self._start()
    page = self.client.get(self._url("live_session", session)).content.decode()
    self.assertIn('class="speakers-edit"', page)
    self.assertIn("말한 사람", page)
    self.assertIn('placeholder="자동"', page)
    self.assertNotIn('placeholder="인원"', page)
    self.assertIn('max="20"', page)  # max_speakers 컨텍스트를 그대로 쓴다
    # 회의 화면의 모양은 바뀌지 않는다 — 공용 스타일이 base.html로 옮겨 간 뒤에도 같다.
    detail = self.client.get(reverse("meeting_detail", args=[self.meeting.id])).content.decode()
    self.assertIn("말한 사람", detail)
    # Review Focus 5: 인원 검증은 느슨해지지 않는다. 거절하면 302가 아니라 200으로 에러 화면을 렌더한다.
    recording = Recording.objects.create(meeting=self.meeting, file=SimpleUploadedFile("r.wav", b"x"),
                                         status=Recording.STATUS_READY)
    over = self.client.post(reverse("recording_speakers", args=[self.meeting.id, recording.id]),
                            {"speaker_count": "21"})
    self.assertContains(over, "말한 사람 수는 1~20 사이 숫자로 적어 주세요(모르면 비워 두세요).")
    self.assertIsNone(Recording.objects.get(pk=recording.pk).speaker_count)
```

확인해 둔 사실: `Recording`은 `file`(FileField)·`status`가 필수이고 `STATUS_READY = "ready"`다. `MAX_SPEAKER_COUNT = 20`이며 `_speaker_counts_from()`이 범위를 벗어난 값에 위 문구를 돌려주고, `recording_speakers`는 그 경우 `meeting_detail.html`을 **200으로** 렌더한다(`views.py:449-455`).

- [ ] **Step 2: 실패를 확인한다**

Run: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign.tests.LiveSessionTests.test_the_live_bar_asks_for_the_speaker_count_like_the_meeting_screen -v 2'`
Expected: FAIL — `'class="speakers-edit"' not found`

- [ ] **Step 3: `.speakers-edit` 규칙을 `base.html`로 옮긴다**

`meeting_detail.html:202-205`의 네 규칙(`.speakers-edit`, `.speakers-edit label`, `.speakers-edit input`, `.speakers-edit .muted`)을 **문자 그대로** `base.html`의 `.field` 규칙 뒤로 옮기고 `meeting_detail.html`에서는 지운다. 값을 고치지 않는다 — 회의 화면 모양이 바뀌면 안 된다.

- [ ] **Step 4: 실시간 바의 입력을 공용 모양으로 바꾼다**

`live.html`의 `#live-speakers`를 `<label class="speakers-edit">말한 사람 <input id="live-speakers" …>명</label>`로 감싼다. `placeholder`를 `자동`으로, `max`는 `{{ max_speakers }}` 유지, `aria-label`·`title`은 그대로 둔다. `.live-bar #live-speakers { width:72px }` 규칙은 지워 공용 `.speakers-edit input`(64px)을 따르게 한다.

- [ ] **Step 5: 테스트 통과를 확인한다**

Run: Step 2와 같은 명령
Expected: PASS

- [ ] **Step 6: 전체 테스트로 회귀를 확인한다**

Run: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign'`
Expected: OK (실패 0)

- [ ] **Step 7: 커밋**

```bash
git add APL_04/meetalign/templates/meetalign/base.html \
        APL_04/meetalign/templates/meetalign/meeting_detail.html \
        APL_04/meetalign/templates/meetalign/live.html \
        APL_04/meetalign/tests.py
git commit -m "실시간 바의 인원 입력을 회의 화면과 같은 모양으로"
```

---

### Task 2: 판정 딜레이를 선택지 3개로

**Files:**
- Modify: `APL_04/meetalign/templates/meetalign/live.html` — `#live-delay-row` 마크업(79-84행 부근), `.live-delay` CSS(118-124행 부근), `paintDelay`/`delayInput` JS(220-245행 부근)
- Test: `APL_04/meetalign/tests.py:7287` — 기존 `test_the_host_sets_the_judging_delay_with_a_slider`를 **고쳐 쓴다**(이름도 바꾼다)

**Interfaces:**
- Consumes: 없음
- Produces: `paintDelay(seconds)` — 서버 값에 맞는 라디오를 체크하고, 값이 5·15·60이 아니면 아무것도 체크하지 않고 `#live-delay-actual`에 `지금 N초마다`를 쓴다. Task 3은 쓰지 않는다.

- [ ] **Step 1: 기존 테스트를 새 UI에 맞게 고쳐 쓴다**

`test_the_host_sets_the_judging_delay_with_a_slider`가 `<label for="live-delay">판단 딜레이 시간</label>`, `type="range"`, `live-delay-note` 문구를 그대로 검사하므로 지금 그대로면 깨진다. 아래로 **대체**한다. 서버 검증 부분(403/5초 단위/범위/400)은 **그대로 남긴다** — 서버는 바꾸지 않으므로 계속 통과해야 한다.

```python
def test_the_host_picks_the_judging_interval_from_three_choices(self):
    """'판단 딜레이 시간' + 초 슬라이더는 뭘 정하는지도, 바꾸면 뭐가 달라지는지도 읽히지 않았다."""
    session = self._start()
    url = self._url("live_control", session)
    # 서버는 그대로다 — 5초 단위로 맞추고, 팀원은 거절한다.
    self.assertEqual(self.member_client.post(url, {"action": "interval", "seconds": "30"}).status_code, 403)
    self.assertEqual(self.client.post(url, {"action": "interval", "seconds": "32"}).json()["interval"], 30)
    self.assertEqual(self.client.post(url, {"action": "interval", "seconds": "999"}).json()["interval"], 60)
    self.assertEqual(self.client.post(url, {"action": "interval", "seconds": "abc"}).status_code, 400)
    self.client.post(url, {"action": "interval", "seconds": "5"})
    host_page = self.client.get(self._url("live_session", session)).content.decode()
    self.assertIn("AI가 애매한 점을 찾는 간격", host_page)
    self.assertNotIn("판단 딜레이 시간", host_page)
    self.assertNotIn('type="range"', host_page)
    self.assertNotIn("LLM 한도가 빨리 소모될 수 있습니다", host_page)
    for name, secs, why in (("빠르게", "5", "바로 짚어 주지만 한도가 빨리 줄어요"),
                            ("보통", "15", "대부분 이걸로 충분해요"),
                            ("아껴 쓰기", "60", "한도를 아끼지만 늦게 알려 줘요")):
        self.assertIn(name, host_page)
        self.assertIn(why, host_page)
        self.assertIn('value="%s"' % secs, host_page)
    self.assertIn('value="5" checked', host_page)  # 지금 5초이므로 '빠르게'가 체크된다
    self.assertLess(host_page.index('id="live-delay-row"'), host_page.index('id="live-flags"'))

def test_an_interval_that_is_not_one_of_the_three_choices_is_shown_as_is(self):
    """Review Focus 1 — 이 변경 전에 슬라이더로 45초를 정한 세션. 체크된 칸이 실제 동작과 달라선 안 된다."""
    session = self._start()
    self.client.post(self._url("live_control", session), {"action": "interval", "seconds": "45"})
    page = self.client.get(self._url("live_session", session)).content.decode()
    self.assertIn("지금 45초마다", page)
    self.assertNotIn("checked", page[page.index('id="live-delay-row"'):page.index('id="live-flags"')])

def test_a_member_cannot_change_the_judging_interval(self):
    """Review Focus 2 — 팀원 화면은 진행자를 따라 보여 주기만 한다."""
    session = self._start()
    self.client.post(self._url("live_control", session), {"action": "interval", "seconds": "60"})
    page = self.member_client.get(self._url("live_session", session)).content.decode()
    row = page[page.index('id="live-delay-row"'):page.index('id="live-flags"')]
    self.assertEqual(row.count("disabled"), 3)
    self.assertIn("진행자가 정해요", row)
    self.assertIn('value="60" checked', row)
```

- [ ] **Step 2: 실패를 확인한다**

Run: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign.tests.LiveSessionTests.test_the_host_picks_the_judging_interval_from_three_choices meetalign.tests.LiveSessionTests.test_an_interval_that_is_not_one_of_the_three_choices_is_shown_as_is meetalign.tests.LiveSessionTests.test_a_member_cannot_change_the_judging_interval -v 2'`
Expected: 3건 FAIL — `"AI가 애매한 점을 찾는 간격" not found`

- [ ] **Step 3: 마크업을 라디오 3개로 바꾼다**

`#live-delay-row` 안을 `<fieldset>`(또는 `role="radiogroup"`) + `<legend>AI가 애매한 점을 찾는 간격</legend>` + `<input type="radio" name="live-delay" value="5|15|60">` 3개로 바꾼다. 각 줄은 `이름 · N초마다 · 설명` 순서로, 문구는 Global Constraints의 값 그대로. `보통`에는 `기본` 배지를 붙인다. `{{ interval }}`과 같은 `value`에 `checked`를 건다 — 세 값에 없으면 아무것도 체크하지 않는다. 팀원(`{% if not is_host %}`)에게는 3개 모두 `disabled title="진행자가 정해요"`. 세 값에 없을 때만 보이는 `<small id="live-delay-actual">지금 {{ interval }}초마다</small>`를 둔다. `live-delay-note` 줄은 지운다. `#live-delay-row`의 `hidden` 조건은 그대로 유지한다(끝난 세션에서 숨김).

- [ ] **Step 4: JS를 라디오에 맞춘다**

`delayInput`/`delayValue`/`delayDragging`을 대체한다. `paintDelay(seconds)`는 `seconds`에 맞는 라디오를 `checked`로 하고 없으면 모두 해제한 뒤 `#live-delay-actual`을 갱신한다. 진행자 쪽은 각 라디오의 `change`에서 `post(root.dataset.controlUrl, {action:"interval", seconds:<value>})`를 보내고, 응답의 `interval`로 다시 그린다. 드래그가 없으므로 `delayDragging` 대신 **요청이 도는 동안만** 폴링이 덮어쓰지 않게 막는 플래그를 쓴다(`paintDelay` 앞부분의 가드를 이 플래그로 교체).

- [ ] **Step 5: 테스트 통과를 확인한다**

Run: Step 2와 같은 명령
Expected: 3건 PASS

- [ ] **Step 6: 전체 테스트로 회귀를 확인한다**

Run: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign'`
Expected: OK. `test_analysis_waits_for_the_interval_between_runs`와 `..._shows_what_it_is_doing`(PROGRESS 문자열 검사)이 함께 통과해야 한다 — 깨지면 서버 동작을 건드린 것이다.

- [ ] **Step 7: 커밋**

```bash
git add APL_04/meetalign/templates/meetalign/live.html APL_04/meetalign/tests.py
git commit -m "판정 딜레이를 이름 붙은 선택지 3개로"
```

---

### Task 3: 애매한 점 알림 — 화면 가장자리 글로우

**Files:**
- Modify: `APL_04/meetalign/templates/meetalign/live.html` — `#live-root` 안 `#live-flags` 바깥에 오버레이 추가, CSS 추가, `render()`의 `fresh` 처리(305-306·360행 부근)에 발동 추가
- Test: `APL_04/meetalign/tests.py` (`LiveSessionTests`)

**Interfaces:**
- Consumes: Task 2의 변경과 겹치지 않는다(다른 요소·다른 JS 구역).
- Produces: 없음(마지막 작업)

- [ ] **Step 1: 실패하는 테스트를 쓴다**

이 저장소는 JS 동작을 렌더된 소스 문자열로 검사한다(`test_..._shows_what_it_is_doing`의 `assertIn('var PROGRESS = …')` 선례). 그 방식을 따른다.

```python
def test_a_new_ambiguity_flashes_the_screen_edges_for_everyone(self):
    """회의를 진행하며 화면을 안 보고 있으면 주황 테두리 한 줄로는 놓친다 — 주변시에 걸리게 가장자리를 쓴다."""
    session = self._start()
    for client in (self.client, self.member_client):
        page = client.get(self._url("live_session", session)).content.decode()
        self.assertIn('id="live-alert"', page)
        self.assertIn("⚠ 애매한 점", page)  # 빨강만으로 알리지 않는다(적색약)
        # 1초 폴링마다 다시 그려지는 목록 '밖'에 있어야 애니메이션이 살아남는다.
        self.assertLess(page.index('id="live-alert"'), page.index('id="live-flags"'))
        self.assertIn("prefers-reduced-motion", page)
        self.assertIn("1.5s", page)  # 초당 0.67회 — WCAG 2.3.1(초당 3회) 아래
        # Review Focus 3·4: 끝난 세션과 첫 렌더에서는 울리지 않는다.
        self.assertIn('if (fresh.length && status !== "ended") flashAlert();', page)

def test_the_first_render_does_not_flash_for_ambiguities_that_were_already_there(self):
    """Review Focus 4 — 입장할 때마다 번쩍이면 알림의 뜻이 없어진다. seenFlags가 null인 첫 렌더는 fresh가 비어 있다."""
    session = self._start()
    page = self.client.get(self._url("live_session", session)).content.decode()
    self.assertIn("if (seenFlags) flags.forEach", page)
```

- [ ] **Step 2: 실패를 확인한다**

Run: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign.tests.LiveSessionTests.test_a_new_ambiguity_flashes_the_screen_edges_for_everyone meetalign.tests.LiveSessionTests.test_the_first_render_does_not_flash_for_ambiguities_that_were_already_there -v 2'`
Expected: 2건 FAIL — `'id="live-alert"' not found`

- [ ] **Step 3: 오버레이 요소를 넣는다**

`#live-root` 안, `#live-flags`를 품은 `<section>` **앞**에 `<div id="live-alert" aria-hidden="true"><span>⚠ 애매한 점</span></div>`를 둔다. `{% if %}`로 가르지 않는다 — 진행자와 팀원 모두 쓴다.

- [ ] **Step 4: CSS를 넣는다**

`#live-alert`는 `position:fixed; inset:0; pointer-events:none; opacity:0; z-index:` (sticky인 `.live-bar`의 `z-index:5`보다 위). 글자는 위쪽 가운데에 둔다. `.go` 클래스가 붙으면 `inset 0 0 0 3px rgba(192,57,43,.85), inset 0 0 60px 10px rgba(192,57,43,.45)`를 **1.5초 주기로 3회** 페이드. `@media (prefers-reduced-motion: reduce)`에서는 애니메이션 없이 한 번 나타나 유지되다 사라진다.

- [ ] **Step 5: 발동 JS를 넣는다**

`render()`가 이미 만드는 `fresh` 배열을 쓴다. 기존 스크롤 줄(360행 부근) 옆에 `if (fresh.length && status !== "ended") flashAlert();`를 둔다. `flashAlert()`는 `.go`를 **제거 → 리플로우(`void el.offsetWidth`) → 추가**로 재시작한다. `fresh`는 다음 폴링에서 비므로 한 번만 울린다.

- [ ] **Step 6: 테스트 통과를 확인한다**

Run: Step 2와 같은 명령
Expected: 2건 PASS

- [ ] **Step 7: 전체 테스트로 회귀를 확인한다**

Run: `wsl -d Ubuntu -- bash -c 'cd /mnt/c/dev/AdvancedProjectLab-04/APL_04 && ~/.venvs/meetalign/bin/python manage.py test meetalign'`
Expected: OK (실패 0)

- [ ] **Step 8: 실제 화면에서 눈으로 확인한다**

WSL 서버(`bash run-wsl.sh`)를 띄우고 실시간 세션을 연다. 애매한 점이 새로 뜰 때 가장자리가 3번 번쩍이는지, **화면 가운데가 아닌 곳을 보면서** 곁눈으로 걸리는지 본다. 팀원 창에서도 울리는지 확인한다. 번짐 폭·투명도는 여기서 조정해도 된다(깜빡임 주기와 "목록 밖" 두 가지만 지킨다).

- [ ] **Step 9: 커밋**

```bash
git add APL_04/meetalign/templates/meetalign/live.html APL_04/meetalign/tests.py
git commit -m "애매한 점이 뜨면 화면 가장자리를 붉게 번쩍여 알린다"
```
