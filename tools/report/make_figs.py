# -*- coding: utf-8 -*-
"""周报配图：多跳流程图（折返两行）+ 双口径柱状图。字号按 15cm 插入宽度倒推。"""
import math
from PIL import Image, ImageDraw, ImageFont

FB = r"C:\Windows\Fonts\msyhbd.ttc"
FR = r"C:\Windows\Fonts\msyh.ttc"
INK, GREY, LINE = (33, 37, 41), (110, 118, 128), (140, 148, 158)
BLUE, BLUE_L, GREY_L = (31, 111, 235), (232, 240, 254), (244, 245, 246)


def f(sz, bold=False):
    return ImageFont.truetype(FB if bold else FR, sz)


def ctext(d, box, text, ft, fill=INK, sp=6):
    lines = text.split("\n")
    hs = [d.textbbox((0, 0), ln, font=ft)[3] for ln in lines]
    total = sum(hs) + sp * (len(lines) - 1)
    y = box[1] + (box[3] - box[1] - total) / 2
    for ln, h in zip(lines, hs):
        w = d.textbbox((0, 0), ln, font=ft)[2]
        d.text((box[0] + (box[2] - box[0] - w) / 2, y), ln, font=ft, fill=fill)
        y += h + sp


def arrow(d, x1, y1, x2, y2, color=LINE, width=3, dash=False):
    if dash:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1
        n = max(int(dist // 12), 2)
        for i in range(0, n, 2):
            a, b = i / n, min((i + 1) / n, 1)
            d.line([(x1 + dx * a, y1 + dy * a), (x1 + dx * b, y1 + dy * b)], fill=color, width=width)
    else:
        d.line([(x1, y1), (x2, y2)], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    L, W = 16, 9
    d.polygon([(x2, y2),
               (x2 - L * math.cos(ang) + W * math.sin(ang), y2 - L * math.sin(ang) - W * math.cos(ang)),
               (x2 - L * math.cos(ang) - W * math.sin(ang), y2 - L * math.sin(ang) + W * math.cos(ang))],
              fill=color)


# ================= 图 2：流程图（两行折返） =================
W, H = 1240, 560
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)

bw, bh = 300, 116
row1_y, row2_y = 80, 340
xs1 = [20, 400, 780]
xs2 = [780, 400, 20]

boxes = [
    (xs1[0], row1_y, "用户问题", "改写后的 query", False),
    (xs1[1], row1_y, "问题分解", "1 次 LLM\n拆 2~4 个依赖子问题", True),
    (xs1[2], row1_y, "首跳检索", "retrieve(原问题)\n分层召回 + 融合", False),
    (xs2[0], row2_y, "循环判定", "逐个检查子问题覆盖\n未覆盖者作下一跳", True),
    (xs2[1], row2_y, "证据合并", "按正文去重\n累加证据与来源", False),
    (xs2[2], row2_y, "作答", "summary 生成\n带引用的答案", False),
]
for (x, y, title, sub, hi) in boxes:
    d.rounded_rectangle([x, y, x + bw, y + bh], radius=12,
                        fill=BLUE_L if hi else GREY_L, outline=LINE, width=2)
    ctext(d, (x, y + 8, x + bw, y + 52), title, f(30, True))
    ctext(d, (x, y + 52, x + bw, y + bh - 8), sub, f(19), GREY)

# 第一行左→右
for i in range(2):
    arrow(d, xs1[i] + bw + 4, row1_y + bh / 2, xs1[i + 1] - 4, row1_y + bh / 2)
# 首跳检索 → 循环判定（右侧向下）
arrow(d, xs1[2] + bw / 2, row1_y + bh + 2, xs1[2] + bw / 2, row2_y - 4)
# 第二行右→左
for i in range(2):
    arrow(d, xs2[i] - 4, row2_y + bh / 2, xs2[i + 1] + bw + 4, row2_y + bh / 2)
# 回跳：循环判定 → 首跳检索（右侧绕行，避开框内文字）
xr = xs1[2] + bw + 96
y_route = row2_y + bh + 26
d.line([(xs2[0] + bw / 2, row2_y + bh + 2), (xs2[0] + bw / 2, y_route)], fill=BLUE, width=3)
d.line([(xs2[0] + bw / 2, y_route), (xr, y_route)], fill=BLUE, width=3)
d.line([(xr, y_route), (xr, row1_y + bh / 2)], fill=BLUE, width=3)
arrow(d, xr, row1_y + bh / 2, xs1[2] + bw + 4, row1_y + bh / 2, color=BLUE)
_tmp = Image.new("RGBA", (200, 30), (255, 255, 255, 0))
ImageDraw.Draw(_tmp).text((0, 0), "未覆盖 → 下一跳", font=f(19), fill=BLUE)
_tmp = _tmp.rotate(90, expand=True)
img.paste(_tmp, (xr + 8, 190), _tmp)

d.text((20, 500), "预算：跳数 ≤ 3（含首跳）、整轮 ≤ 120 秒、LLM 调用受限；任一超限立即停止并返回已有证据",
       font=f(19), fill=GREY)

img.save(r"E:\USTC-Engineering-practice\_build\fig_flow.png")
print("flow", img.size)

# ================= 图 3：柱状图 =================
W2, H2 = 950, 620
img2 = Image.new("RGB", (W2, H2), "white")
d2 = ImageDraw.Draw(img2)
left, right, top2, bottom = 95, 910, 95, 470
ymax = 40.0


def y_of(v):
    return bottom - v / ymax * (bottom - top2)


for gv in range(0, 41, 10):
    yy = y_of(gv)
    d2.line([(left, yy), (right, yy)], fill=(228, 231, 235), width=1)
    tw = d2.textbbox((0, 0), f"{gv}%", font=f(19))[2]
    d2.text((left - 14 - tw, yy - 10), f"{gv}%", font=f(19), fill=GREY)
d2.line([(left, top2), (left, bottom)], fill=LINE, width=2)
d2.line([(left, bottom), (right, bottom)], fill=LINE, width=2)

groups = [("legacy 宽松判分", [(28.0, "baseline", (155, 161, 170)), (29.7, "multihop", (78, 132, 240))]),
          ("FINAL_ANSWER 严格判分", [(19.0, "baseline", (155, 161, 170)), (20.7, "multihop", (78, 132, 240))])]
gw = (right - left) / 2
bw2 = 120
for gi, (gname, bars) in enumerate(groups):
    gx = left + gi * gw + gw / 2
    for bi, (v, nm, color) in enumerate(bars):
        x0 = gx - bw2 - 14 + bi * (bw2 + 28)
        d2.rectangle([x0, y_of(v), x0 + bw2, bottom], fill=color)
        lab = f"{v:.1f}%"
        tw = d2.textbbox((0, 0), lab, font=f(24, True))[2]
        d2.text((x0 + (bw2 - tw) / 2, y_of(v) - 36), lab, font=f(24, True), fill=INK)
        tw2 = d2.textbbox((0, 0), nm, font=f(18))[2]
        d2.text((x0 + (bw2 - tw2) / 2, bottom + 10), nm, font=f(18), fill=GREY)
    tw3 = d2.textbbox((0, 0), gname, font=f(22, True))[2]
    d2.text((gx - tw3 / 2, bottom + 42), gname, font=f(22, True), fill=INK)

d2.text((left, 36), "232 题准确率（配对测评，0 超时）", font=f(28, True), fill=INK)
d2.text((left, 540), "两口径均 +1.7pp；McNemar 精确检验 p = 0.50，差异不显著", font=f(20), fill=(190, 60, 60))
d2.text((left, 572), "成本：P90 耗时 +125%，最差耗时 +130%", font=f(20), fill=(190, 60, 60))

img2.save(r"E:\USTC-Engineering-practice\_build\fig_bars.png")
print("bars", img2.size)
