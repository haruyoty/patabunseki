"""検証用：真上から撮ったパッティングの合成動画を作る（正解値つき）。
使い方: python make_test_video.py [fps] [出力ファイル] [oblique]
  oblique を付けると、床にA4用紙を置いて斜め上から撮った見え方に変換する。
"""
import math, subprocess, sys
import numpy as np, cv2

FPS = int(sys.argv[1]) if len(sys.argv) > 1 else 240
OUT = sys.argv[2] if len(sys.argv) > 2 else f"test_putt_{FPS}fps.mp4"
OBL = len(sys.argv) > 3 and sys.argv[3] == "oblique"
W, H = 1280, 720
PX = 1.2 if OBL else 1.6     # 1mm = PX px（真上の見え方）
DUR = 2.0
BALL = (700.0, 430.0) if OBL else (760.0, 330.0)
PAPER = (-40.0, -160.0, 297.0, 210.0)   # 用紙の中心x,y(mm)と長辺・短辺（斜め撮影のみ）
       # ボール中心(px)。目標は画面右(+x)、体側(ヒール側)は画面下(+y)
R_BALL = 42.67 / 2 * PX
HEAD_LEN, HEAD_DEP = 110.0, 25.0
HIT_OFF = 5.0                # 正解：芯から5mmトウ側でヒット
GAP = 2.0                    # アドレス時のフェースとボールの隙間(mm)

T0, TTOP, TF = 0.30, 0.90, 0.70   # 始動, トップ, 前方ストローク時間
BACK, THRU = 100.0, 120.0

def xpos(t):
    if t < T0: return 0.0
    if t < TTOP: return -BACK * (1 - math.cos(math.pi * (t - T0) / (TTOP - T0))) / 2
    tau = min(t - TTOP, TF)
    return -BACK + (BACK + THRU) * (1 - math.cos(math.pi * tau / TF)) / 2

def ypos_in(x):   # 体側(+)へのずれ mm
    return 0.0008 * x * x - 0.035 * x

def face_open(x): # 開き(+) deg
    return 1.5 - 0.03 * x

# 芯のアドレス位置（mm、ボール中心基準）
sx0 = -(42.67 / 2 + HEAD_DEP / 2 + GAP)
sy0 = HIT_OFF  # 芯はボールより5mmヒール側(=+y) → ボールはトウ寄りに当たる

# インパクト時刻（フェース前面がボールに触れる x = GAP）
lo, hi = TTOP, TTOP + TF
for _ in range(60):
    m = (lo + hi) / 2
    if xpos(m) < GAP: lo = m
    else: hi = m
T_IMP = (lo + hi) / 2
dt = 1e-5
v_head = math.hypot(xpos(T_IMP + dt) - xpos(T_IMP - dt), ypos_in(xpos(T_IMP + dt)) - ypos_in(xpos(T_IMP - dt))) / (2 * dt)
V_BALL = 1.7 * v_head
slope = 0.0016 * GAP - 0.035
print(f"正解: 始動 {T0:.3f}s トップ {TTOP:.3f}s インパクト {T_IMP:.4f}s")
print(f"  バック {1000*(TTOP-T0):.0f}ms ダウン {1000*(T_IMP-TTOP):.1f}ms リズム {(TTOP-T0)/(T_IMP-TTOP):.2f}:1")
print(f"  振り幅 バック {BACK:.0f}mm フォロー {THRU:.0f}mm 比 {THRU/BACK:.2f}")
a_imp = math.radians(face_open(GAP))
hit_true = (sy0 + ypos_in(GAP)) * math.cos(a_imp) - (42.67/2 + HEAD_DEP/2) * math.sin(a_imp)  # 法線方向に投影した接触点
print(f"  インパクト速度 {v_head/1000:.3f}m/s  フェース {face_open(GAP):+.2f}° 軌道 {math.degrees(math.atan(-slope)):+.2f}°(インサイドアウト)  打点 {hit_true:+.2f}mm(トウ+)")

rng = np.random.default_rng(1)
base = np.zeros((H, W, 3), np.uint8); base[:] = (60, 120, 50)
noise = rng.normal(0, 9, (H // 4, W // 4)).astype(np.float32)
noise = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
base = np.clip(base.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)

SH = 4; K = 1 << SH
def Pf(xmm, ymm):
    return (BALL[0] + xmm * PX, BALL[1] + ymm * PX)
def P(xmm, ymm):  # mm(ボール基準, +y=体側) -> px（固定小数）
    a, b = Pf(xmm, ymm); return (int(round(a * K)), int(round(b * K)))

if OBL:
    pcx, pcy, pw, ph = PAPER
    corners = [(pcx - pw/2, pcy - ph/2), (pcx + pw/2, pcy - ph/2), (pcx + pw/2, pcy + ph/2), (pcx - pw/2, pcy + ph/2)]
    cv2.fillPoly(base, [np.array([P(*c) for c in corners], np.int32)], (250, 250, 250), cv2.LINE_AA, SH)
    # 体側(画面下)のやや後方から見下ろしたカメラ：奥(外側)ほど小さく見える
    HM = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]),
                                     np.float32([[330, 60], [1010, 90], [1240, 700], [20, 680]]))
    def warp_pt(xy):
        v = HM @ np.array([xy[0], xy[1], 1.0]); return (v[0] / v[2], v[1] / v[2])
    def show(name, xmm, ymm):
        a, b = warp_pt(Pf(xmm, ymm)); print(f"  {name}: ({a:.2f}, {b:.2f})")
    print("動画上の座標（クリック位置）:")
    for i, c in enumerate(corners): show(f"用紙{i+1}", *c)
    R = 42.67 / 2
    show("ボール左端", -R, 0); show("ボール右端", R, 0); show("目標", 300, 0)
    a0 = math.radians(face_open(0)); nx0, ny0 = math.cos(a0), -math.sin(a0); fx0, fy0 = ny0, -nx0
    show("ヒール", sx0 + fx0 * (-HEAD_LEN/2 + 9), sy0 + fy0 * (-HEAD_LEN/2 + 9))
    show("トウ", sx0 + fx0 * (HEAD_LEN/2 - 9), sy0 + fy0 * (HEAD_LEN/2 - 9))

ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", OUT], stdin=subprocess.PIPE)
n = int(DUR * FPS)
for k in range(n):
    t = k / FPS
    img = base.copy()
    # ボール
    if t < T_IMP: bx = 0.0
    else:
        tt = t - T_IMP; bx = V_BALL * tt - 0.5 * 300 * tt * tt
    cv2.circle(img, P(bx, 0), int(R_BALL * K), (245, 245, 245), -1, cv2.LINE_AA, SH)
    cv2.circle(img, P(bx, 0), int(R_BALL * K), (200, 200, 200), 1, cv2.LINE_AA, SH)
    # ヘッド
    x = xpos(t); y = ypos_in(x); a = math.radians(face_open(x))
    cx, cy = sx0 + x, sy0 + y
    # 開き(+)：フェース法線が外側(-y)へ向く
    nx, ny = math.cos(a), -math.sin(a)        # 法線
    fx, fy = ny, -nx                          # トウ方向（体と反対側 = -y）
    def corner(da, db):
        return P(cx + fx * da + nx * db, cy + fy * da + ny * db)
    poly = np.array([corner(-HEAD_LEN / 2, -HEAD_DEP / 2), corner(HEAD_LEN / 2, -HEAD_DEP / 2),
                     corner(HEAD_LEN / 2, HEAD_DEP / 2), corner(-HEAD_LEN / 2, HEAD_DEP / 2)], np.int32)
    cv2.fillPoly(img, [poly], (55, 55, 60), cv2.LINE_AA, SH)
    cv2.line(img, corner(0, -HEAD_DEP / 2 + 3), corner(0, HEAD_DEP / 2 - 3), (240, 240, 240), int(2 * K / K) + 1, cv2.LINE_AA, SH)
    cv2.circle(img, corner(-HEAD_LEN / 2 + 9, 0), int(4 * PX * K), (0, 220, 255), -1, cv2.LINE_AA, SH)   # ヒール：黄
    cv2.circle(img, corner(HEAD_LEN / 2 - 9, 0), int(4 * PX * K), (60, 60, 230), -1, cv2.LINE_AA, SH)    # トウ：赤
    if OBL:
        img = cv2.warpPerspective(img, HM, (W, H), flags=cv2.INTER_LINEAR, borderValue=(40, 40, 40))
    img = np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)  # センサーノイズ
    ff.stdin.write(img.tobytes())
ff.stdin.close(); ff.wait()
print("書き出し:", OUT, n, "frames")
