"""현대 도서관 배경 SVG를 만든다 — 3개 층으로 트인 열람실 끝의 통유리 벽(해 질 녘 하늘·도시)을 바라보는 1점 투시.

결과는 정적 파일 static/meetalign/library-scene.svg로 쓴다(base.html이 <img>로 깐다 — 브라우저가 캐시해서 화면마다 다시
받지 않는다). 움직이는 것은 넣지 않는다 — <img>로 넣은 SVG는 안에서 하나만 움직여도 브라우저가 그림 전체(흐림 필터 포함)를
매 프레임 다시 그려, 화면만 켜 두어도 렉이 걸렸다. 움직임이 없으면 한 번 그린 그림을 그대로 쓴다. 배경을 고치려면 이
스크립트를 고쳐 다시 돌린다:
    python meetalign/design/gen_library_scene.py meetalign/static/meetalign/library-scene.svg
난수 씨앗이 고정이라 같은 결과가 나온다.
"""
import random
import sys

random.seed(11)
W, H = 1600, 1000
VX, VY = 800, 470          # 소실점
WALL_L, WALL_R = 60, 1540  # 가까운 쪽 벽(책장 앞면) 위치
FLOOR = 1000
CEIL = -380                # 가까운 쪽 천장 높이
END_S = 0.3                # 열람실 끝(유리 벽)의 크기 비율
BAYS = 6
LEVELS = [(FLOOR, 560), (520, 150), (110, CEIL + 40)]  # 층마다 (바닥, 천장) — 가까운 면 기준 y


def at(x, y, s):
    """가까운 면의 점 (x, y)를 크기 비율 s 깊이로 옮긴다."""
    return VX + (x - VX) * s, VY + (y - VY) * s


def pts(points):
    return " ".join("%.1f,%.1f" % p for p in points)


def bay_scale(k):
    return END_S ** (k / BAYS)


out = []
add = out.append

# 현대적인 책 색 — 흰색·검정·무채색에 차분한 색 몇 가지
SPINES = ["#f1ede6", "#e4ded3", "#2b2d31", "#3c3f45", "#9aa3ad", "#c9b9a3", "#7f8f86", "#b5806a",
          "#d9c7a6", "#5c6f86", "#a8b8a3", "#e8d4b8", "#4a4e57", "#c48f6a"]

add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" preserveAspectRatio="xMidYMid slice">' % (W, H))
add("<!-- 현대 도서관 배경 — 손으로 고치지 말고 meetalign/design/gen_library_scene.py로 다시 만든다(투시 계산이 얽혀 있다). -->")
# 움직임은 넣지 않는다(위 설명).
add("<defs>")
add('<linearGradient id="ls-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1c2b4d"/>'
    '<stop offset=".45" stop-color="#3f5586"/><stop offset=".72" stop-color="#c98a74"/><stop offset=".86" stop-color="#f0b27a"/>'
    '<stop offset="1" stop-color="#f6d3a0"/></linearGradient>')
add('<linearGradient id="ls-ceil" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#cfcac2"/>'
    '<stop offset="1" stop-color="#e9e5de"/></linearGradient>')
add('<linearGradient id="ls-floor" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#a39b90"/>'
    '<stop offset=".35" stop-color="#857d73"/><stop offset="1" stop-color="#4e4943"/></linearGradient>')
add('<linearGradient id="ls-reflect" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f6c98f" stop-opacity=".55"/>'
    '<stop offset="1" stop-color="#f6c98f" stop-opacity="0"/></linearGradient>')
add('<radialGradient id="ls-glow" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#fff3d6" stop-opacity=".9"/>'
    '<stop offset=".35" stop-color="#ffd9a0" stop-opacity=".3"/><stop offset="1" stop-color="#ffd9a0" stop-opacity="0"/></radialGradient>')
add('<linearGradient id="ls-glass" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#dff0ff" stop-opacity=".18"/>'
    '<stop offset="1" stop-color="#dff0ff" stop-opacity=".06"/></linearGradient>')
add('<filter id="ls-soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="12"/></filter>')
add('<filter id="ls-blur"><feGaussianBlur stdDeviation="3"/></filter>')
# 책등 — 깊이마다 크기를 줄인 무늬(멀수록 촘촘). 세로 줄만 있어 투시에서도 어색하지 않다.
spine_rects = []
x = 0
while x < 140:
    w = random.choice([5, 6, 7, 8, 9, 11])
    spine_rects.append('<rect x="%d" y="0" width="%d" height="1000" fill="%s"/>' % (x, w - 1, random.choice(SPINES)))
    x += w
    if random.random() < 0.12:  # 군데군데 빈 칸
        spine_rects.append('<rect x="%d" y="0" width="10" height="1000" fill="#5a4632"/>' % x)
        x += 10
add('<g id="ls-spines">%s</g>' % "".join(spine_rects))
for k in range(BAYS + 1):
    s = bay_scale(k)
    add('<pattern id="ls-books-%d" patternUnits="userSpaceOnUse" width="%d" height="1000" patternTransform="scale(%.3f 1)">'
        '<use href="#ls-spines"/></pattern>' % (k, x, max(0.28, s)))
add("</defs>")

add('<rect width="%d" height="%d" fill="#8d857b"/>' % (W, H))

# ---- 열람실 끝의 통유리 벽: 해 질 녘 하늘, 구름, 도시 ----
el_x, top_y = at(WALL_L, CEIL, END_S)
er_x, _ = at(WALL_R, CEIL, END_S)
_, bot_y = at(0, FLOOR, END_S)
gw, gh = er_x - el_x, bot_y - top_y
add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="url(#ls-sky)"/>' % (el_x, top_y, gw, gh))
add('<g opacity=".45">')
for i in range(6):
    cx = el_x + random.uniform(0.05, 0.95) * gw
    cy = top_y + random.uniform(0.12, 0.45) * gh
    add('<ellipse cx="%.1f" cy="%.1f" rx="%.1f" ry="%.1f" fill="#f3d8c2" filter="url(#ls-blur)"/>' % (
        cx, cy, random.uniform(30, 70), random.uniform(5, 10)))
add("</g>")
# 도시 윤곽과 불 켜진 창
sky_base = top_y + gh * 0.86
xx = el_x
while xx < er_x:
    bw = random.uniform(10, 34)
    bh = random.uniform(gh * 0.05, gh * 0.3)
    add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#26304a"/>' % (xx, sky_base - bh, bw, bh + gh * 0.14))
    for _ in range(int(bh // 9)):
        if random.random() < 0.45:
            add('<rect x="%.1f" y="%.1f" width="2" height="2" fill="#ffd89a" opacity="%.2f"/>' % (
                xx + random.uniform(2, bw - 3), sky_base - random.uniform(4, bh), random.uniform(0.45, 1)))
    xx += bw + random.uniform(1, 6)
# 유리 벽 창틀
for i in range(1, 8):
    x0 = el_x + gw * i / 8
    add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#2c2f35" stroke-width="2.4"/>' % (x0, top_y, x0, bot_y))
for j in (0.33, 0.66):
    y0 = top_y + gh * j
    add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#2c2f35" stroke-width="2"/>' % (el_x, y0, er_x, y0))
add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="none" stroke="#2c2f35" stroke-width="4"/>' % (el_x, top_y, gw, gh))
add('<ellipse cx="%.1f" cy="%.1f" rx="%.1f" ry="%.1f" fill="url(#ls-glow)" filter="url(#ls-soft)" opacity=".55"/>' % (
    VX, bot_y - gh * 0.12, gw * 0.8, gh * 0.35))

# ---- 천장: 흰 판과 소실점으로 모이는 선형 조명 ----
ceil = [(-200, CEIL - 400), (W + 200, CEIL - 400), at(WALL_R, CEIL, END_S), at(WALL_L, CEIL, END_S)]
add('<polygon points="%s" fill="url(#ls-ceil)"/>' % pts(ceil))
for i in range(-5, 6):
    x0 = VX + i * 150
    xe, ye = at(x0, CEIL, END_S)
    add('<line x1="%.1f" y1="%d" x2="%.1f" y2="%.1f" stroke="#fffaf0" stroke-width="5" stroke-linecap="round"/>' % (
        x0, CEIL - 400, xe, ye))

# ---- 바닥: 윤이 나는 콘크리트 — 창빛이 길게 비친다 ----
fl = [(-200, FLOOR), (W + 200, FLOOR), at(WALL_R, FLOOR, END_S), at(WALL_L, FLOOR, END_S)]
add('<polygon points="%s" fill="url(#ls-floor)"/>' % pts(fl))
add('<polygon points="%s" fill="url(#ls-reflect)" opacity=".7"/>' % pts(
    [at(WALL_L + 260, FLOOR, END_S), at(WALL_R - 260, FLOOR, END_S), (VX + 380, FLOOR), (VX - 380, FLOOR)]))
for j in range(1, 10):
    s = END_S ** (j / 10)
    xl, y = at(-200, FLOOR, s)
    xr, _ = at(W + 200, FLOOR, s)
    add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#6f685f" stroke-width="1" opacity=".5"/>' % (xl, y, xr, y))

# ---- 양쪽 벽: 바닥부터 천장까지 오크 책장 3개 층, 층마다 흰 슬래브·유리 난간·LED ----
for side, wx in (("l", WALL_L), ("r", WALL_R)):
    for k in range(BAYS):
        s0, s1 = bay_scale(k), bay_scale(k + 1)
        haze = k / BAYS  # 멀수록 공기 원근으로 밝게 흐려진다
        for floor_y, ceil_y in LEVELS:
            quad = [at(wx, ceil_y, s0), at(wx, ceil_y, s1), at(wx, floor_y, s1), at(wx, floor_y, s0)]
            add('<polygon points="%s" fill="#b08a62"/>' % pts(quad))
            add('<polygon points="%s" fill="url(#ls-books-%d)" opacity=".92"/>' % (pts(quad), k))
            rows = 6
            for r in range(rows + 1):
                y = ceil_y + (floor_y - ceil_y) * r / rows
                (x0, y0), (x1, y1) = at(wx, y, s0), at(wx, y, s1)
                add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#d8b48a" stroke-width="%.1f"/>' % (
                    x0, y0, x1, y1, max(1.0, 6 * s0)))
            for b in range(3):  # 세로 칸막이
                t = b / 3
                bs = s0 + (s1 - s0) * t
                (bx, by0), (_, by1) = at(wx, ceil_y, bs), at(wx, floor_y, bs)
                add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#d1ab80" stroke-width="%.1f"/>' % (
                    bx, by0, bx, by1, max(1.0, 7 * bs)))
            add('<polygon points="%s" fill="#e8e2d8" opacity="%.2f"/>' % (pts(quad), 0.08 + haze * 0.4))
        # 층 사이 슬래브(흰 띠)와 그 아래 LED, 위의 유리 난간
        for slab_y in (540, 130):
            band = [at(wx, slab_y - 14, s0), at(wx, slab_y - 14, s1), at(wx, slab_y + 14, s1), at(wx, slab_y + 14, s0)]
            add('<polygon points="%s" fill="#f4f1ec"/>' % pts(band))
            (x0, y0), (x1, y1) = at(wx, slab_y + 16, s0), at(wx, slab_y + 16, s1)
            add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#ffe7bf" stroke-width="%.1f" opacity=".9"/>' % (
                x0, y0, x1, y1, max(1.0, 4 * s0)))
            inset = 110 if side == "l" else -110
            rail = [at(wx + inset, slab_y - 110, s0), at(wx + inset, slab_y - 110, s1), at(wx + inset, slab_y - 14, s1),
                    at(wx + inset, slab_y - 14, s0)]
            add('<polygon points="%s" fill="url(#ls-glass)" stroke="#f6f3ee" stroke-opacity=".5" stroke-width="%.1f"/>' % (
                pts(rail), max(0.6, 2 * s0)))
            floor_edge = [at(wx, slab_y - 14, s0), at(wx + inset, slab_y - 14, s0), at(wx + inset, slab_y - 14, s1),
                          at(wx, slab_y - 14, s1)]
            add('<polygon points="%s" fill="#ece8e1"/>' % pts(floor_edge))

# ---- 원통 펜던트 조명 ----
for k in range(BAYS):
    s = (bay_scale(k) + bay_scale(k + 1)) / 2
    for off in (-260, 260):
        hx, hy = at(VX + off, 60, s)
        _, top = at(VX + off, CEIL - 200, s)
        add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#3a3d42" stroke-width="%.1f"/>' % (hx, top, hx, hy, max(0.4, 1.6 * s)))
        add('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="url(#ls-glow)" filter="url(#ls-soft)"/>' % (
            hx, hy + 20 * s, 120 * s))
        add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="%.1f" fill="#2e3136"/>' % (
            hx - 16 * s, hy - 26 * s, 32 * s, 30 * s, 4 * s))
        add('<ellipse cx="%.1f" cy="%.1f" rx="%.1f" ry="%.1f" fill="#fff4dc"/>' % (hx, hy + 4 * s, 15 * s, 4 * s))

# ---- 열람 테이블과 스탠드 ----
for s in (0.62, 0.45):
    for off in (-300, 300):
        top = [at(VX + off - 170, 760, s), at(VX + off + 170, 760, s), at(VX + off + 170, 760, s * 0.9),
               at(VX + off - 170, 760, s * 0.9)]
        add('<polygon points="%s" fill="#d9b88f"/>' % pts(top))
        (lx, ly), (_, fy) = at(VX + off - 150, 760, s), at(VX + off - 150, FLOOR, s)
        rx, _ = at(VX + off + 150, 760, s)
        for legx in (lx, rx):
            add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#3a3d42" stroke-width="%.1f"/>' % (
                legx, ly, legx, fy, max(1, 4 * s)))
        for lamp in (-80, 80):
            px, py = at(VX + off + lamp, 700, s * 0.95)
            add('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="url(#ls-glow)" filter="url(#ls-soft)" opacity=".8"/>' % (
                px, py, 70 * s))
            add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#f4efe6"/>' % (px - 10 * s, py - 6 * s, 20 * s, 12 * s))

# ---- 화분 ----
for x0, s in ((300, 0.86), (1300, 0.86), (420, 0.6), (1180, 0.6)):
    px, py = at(x0, FLOOR, s)
    add('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="%.1f" fill="#ece7df"/>' % (px - 34 * s, py - 70 * s, 68 * s, 70 * s, 6 * s))
    for _ in range(9):
        add('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" opacity=".95"/>' % (
            px + random.uniform(-50, 50) * s, py - 70 * s - random.uniform(10, 120) * s, random.uniform(18, 34) * s,
            random.choice(["#4f6b4a", "#5f7d55", "#3f5a3d", "#6c8a5c"])))

add("</svg>")
svg = "\n".join(out) + "\n"
open(sys.argv[1], "w", encoding="utf-8").write(svg)
print(len(svg.encode("utf-8")), "bytes")
