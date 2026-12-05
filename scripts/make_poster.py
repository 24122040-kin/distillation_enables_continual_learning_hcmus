"""Build the A2 portrait poster (one-slide pptx) for the critique milestone + Lab 2.

Usage::

    python scripts/make_poster.py --out presentation/poster

Writes the figures, formula images and QR codes to ``<out>/assets`` and the poster to
``<out>/Nhom4_SDFT_poster_A2.pptx`` (420 x 594 mm, one slide).  Lab 1 numbers are taken from
``results/summary_21-11.md``; Lab 2 cells stay marked "chờ chạy" until ``results/lab2/`` exists.
Needs python-pptx, matplotlib, numpy and qrcode (outside the standard stack: poster tooling only).
"""

import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import qrcode  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Mm, Pt  # noqa: E402

from lab2_results import collect, h1_note, h2_note, paired, poster_tables  # noqa: E402  (same folder)

GITHUB = "https://github.com/24122040-kin/distillation_enables_continual_learning_hcmus"
WANDB = "https://wandb.ai/baokin91ltri-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/sdft-continual-learning"
HF = "huggingface.co/datasets/Baokin/sdft-official-data"

# Palette shared with scripts/make_figures.py.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8d85"
NAVY = "#102a43"
TINT = {"blue": "#eaf1fb", "orange": "#fdf0e9", "green": "#e7f6ef", "gray": "#f1f0ec"}
FONT = "Be Vietnam Pro"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 15,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "mathtext.fontset": "stix",
})


# --------------------------------------------------------------------------- figures
def toy_kl(out):
    """Forward vs reverse KL minimisers for a bimodal teacher and a one-mode student.

    The teacher is a two-mode distribution over 80 tokens; the student family is a discretised
    Gaussian (two parameters), standing in for a student that cannot represent the teacher exactly.
    Both objectives are minimised exactly by grid search.

    Returns:
        dict with the two minimisers and the student mass each puts where the teacher has < 1 % of its peak.
    """
    v = np.arange(80)

    def gauss(mu, s):
        p = np.exp(-0.5 * ((v - mu) / s) ** 2)
        return p / p.sum()

    teacher = 0.55 * gauss(22, 4.5) + 0.45 * gauss(58, 4.5)
    best = {"forward": (np.inf, None), "reverse": (np.inf, None)}
    for mu in np.linspace(5, 75, 281):
        for s in np.linspace(1.5, 30, 115):
            q = gauss(mu, s) + 1e-12
            fwd = np.sum(teacher * np.log(teacher / q))
            rev = np.sum(q * np.log(q / teacher))
            if fwd < best["forward"][0]:
                best["forward"] = (fwd, (mu, s))
            if rev < best["reverse"][0]:
                best["reverse"] = (rev, (mu, s))
    valley = teacher < 0.01 * teacher.max()
    res = {}
    for k, (_, (mu, s)) in best.items():
        q = gauss(mu, s)
        res[k] = {"mu": mu, "s": s, "q": q, "valley": 100 * q[valley].sum(),
                  "rev_kl": float(np.sum(q * np.log((q + 1e-12) / teacher)))}

    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.fill_between(v, teacher, color=GREEN, alpha=0.18, linewidth=0)
    ax.plot(v, teacher, color=GREEN, lw=2.6, label="Teacher π(·|x, c)")
    ax.plot(v, res["forward"]["q"], color=ORANGE, lw=2.6, label="min forward KL (paper dùng)")
    ax.plot(v, res["reverse"]["q"], color=BLUE, lw=2.6, ls="--", label="min reverse KL (lý thuyết §3.1)")
    ax.set_xlabel("token / câu trả lời (minh hoạ 1 chiều)")
    ax.set_ylabel("xác suất")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.legend(frameon=False, fontsize=13, loc="upper right", ncol=1, bbox_to_anchor=(1.0, 1.03))
    ax.set_ylim(0, max(teacher.max(), res["reverse"]["q"].max()) * 1.08)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "h1_toy_kl.png"), dpi=300)
    plt.close(fig)
    return res


def teacher_gap(out, lab2_dir="results/lab2"):
    """SDFT - SFT gap against teacher-with-demonstration accuracy, Lab 1 runs (+ the paper's Tool Use point),
    plus the Lab 2 runs with swapped demonstrations (3B Science, p = 0.5 and 1) once their results exist.

    Numbers: results/summary_21-11.md and results/lab2/ (paired bootstrap 95 % CI on the same test questions).
    """
    pts = [  # label, teacher acc (val), gap, ci_lo, ci_hi, colour
        ("3B · Science", 89.6, 2.6, -2.4, 7.5, BLUE),
        ("7B · Science", 92.5, 4.7, 0.2, 9.1, BLUE),
        ("7B · Tool Use", 55.9, -1.0, -10.3, 9.3, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 2.55))
    ax.axhline(0, color=GRAY, lw=1.2, zorder=1)
    for lab, x, y, lo, hi, c in pts:
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", ms=11, color=c, ecolor=c, elinewidth=2.2,
                    capsize=6, zorder=3)
    # Labels are offset in points from their marker, so they stay put when Lab 2 widens the x axis.
    off = dict(textcoords="offset points", fontsize=13)
    ax.annotate("7B · Tool Use\n−1.0 pp (p = 1.00)", (55.9, -1.0), xytext=(10, -44), color=ORANGE, **off)
    ax.annotate("7B · Science\n+4.7 pp (p = 0.047)", (92.5, 4.7), xytext=(-150, 18), color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=1), **off)
    ax.annotate("3B · Science\n+2.6 pp (n.s.)", (89.6, 2.6), xytext=(-12, -56), color=BLUE, ha="right",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=1), **off)
    ax.plot(100, 7.4, "D", ms=10, mfc="white", mec=INK2, mew=2, zorder=3)
    ax.annotate("Paper · Tool\n(teacher 100 %)", (100, 7.4), xytext=(-8, 16), fontsize=12, color=INK2, ha="center",
                textcoords="offset points")
    # Lab 2: the same 3B Science configuration with a fraction p of the demonstrations swapped.
    r = collect(lab2_dir)
    curve = [(89.6, 2.6)]  # Lab 1 3B point, p = 0
    lows, highs = [-12.5], [15.0]
    for p in ("0.5", "1"):
        t, sd, sf = r[f"teacher3B_{p}"], r[f"sdft_forward_{p}"], r[f"sft_{p}"]
        g = paired(sf, sd)
        if not (t and g):
            continue
        x, (d, lo, hi, pv, _) = t["acc"], g
        curve.append((x, d))
        lows.append(lo - 2.0)
        highs.append(hi + 4.5)
        ax.errorbar(x, d, yerr=[[d - lo], [hi - d]], fmt="s", ms=11, color=GREEN, ecolor=GREEN, elinewidth=2.2,
                    capsize=6, zorder=3)
        ax.annotate(f"3B, demo tráo p = {p}\n{d:+.1f} pp (p = {pv:.2f})", (x, hi), xytext=(6, 4), fontsize=12,
                    color=GREEN, textcoords="offset points")
    if len(curve) > 1:
        cx, cy = zip(*sorted(curve))
        ax.plot(cx, cy, "--", color=GREEN, lw=1.5, zorder=2)
    xmin = min([50] + [x - 6 for x, _ in curve])
    ax.set_xlim(xmin, 104)
    ax.set_ylim(min(lows), max(highs))
    ax.set_xlabel("Độ chính xác của teacher có demo (%, tập val)")
    ax.set_ylabel("SDFT − SFT (pp, test)")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "h2_teacher_gap.png"), dpi=300)
    plt.close(fig)


FORMULAS = {
    "f_reward": r"$r(y,x)=\beta\,[\log\pi^{*}_{k+1}(y|x)-\log\pi_k(y|x)]+C$",
    "f_icl": r"$\pi^{*}_{k+1}(\cdot|x)\approx\pi(\cdot|x,c)\ \Rightarrow\ r(y,x,c)=\log\dfrac{\pi(y|x,c)}{\pi_k(y|x)}$",
    "f_pg": r"$\nabla_\theta J=\mathbb{E}_{y\sim\pi_\theta}\left[r\,\nabla_\theta\log\pi_\theta(y|x)\right]"
            r"=-\nabla_\theta\,\mathrm{KL}\left(\pi_\theta(\cdot|x)\,\|\,\pi(\cdot|x,c)\right)$",
    "f_fwd": r"$\hat g_{\mathrm{fwd}}=-\sum_{t}\sum_{v\in V}\pi(v|y_{<t},x,c)\,\nabla_\theta\log\pi_\theta(v|y_{<t},x)$",
    "f_opt": r"$\mathbb{E}_{y\sim\pi(\cdot|x,c)}[r(y,x)]\ \approx\ \mathbb{E}_{y\sim\pi^{*}_{k+1}}[r(y,x)]$",
    "f_fix": r"$\mathrm{KL}(\pi_\theta\|\pi(\cdot|x,c))=0\ \Leftrightarrow\ \pi_\theta(\cdot|x)=\pi(\cdot|x,c)$",
}


def formulas(out, size=21):
    """Render every formula of FORMULAS as a tight PNG at its true point size (300 dpi)."""
    for name, tex in FORMULAS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=size, color=INK)
        fig.savefig(os.path.join(out, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.03,
                    transparent=True)
        plt.close(fig)


def qr(out):
    for name, url in (("qr_github", GITHUB), ("qr_wandb", WANDB)):
        img = qrcode.make(url, border=1, box_size=12)
        img.save(os.path.join(out, name + ".png"))


# --------------------------------------------------------------------------- pptx helpers
def rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def box(slide, x, y, w, h, fill=None, line=None, lw=1.0, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Mm(x), Mm(y), Mm(w), Mm(h))
    if radius is not None:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


_TOKEN = re.compile(r"(\*\*.+?\*\*|\[\[.+?\]\])")


def text(slide, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.08, space_after=4, font=FONT, accent=None):
    """Text box. ``paras`` is a string or a list of strings; ``**x**`` is bold, ``[[x]]`` is bold in ``accent``.

    A paragraph given as a tuple ``(text, dict)`` overrides size/color/bold/bullet for that paragraph.
    """
    tb = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Mm(0)
    tf.margin_top = tf.margin_bottom = Mm(0)
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        opts = {}
        if isinstance(para, tuple):
            para, opts = para
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", align)
        p.line_spacing = opts.get("spacing", spacing)
        p.space_after = Pt(opts.get("space_after", space_after))
        bullet = opts.get("bullet")
        if bullet:
            r = p.add_run()
            r.text = bullet + " "
            _style(r, opts.get("size", size), opts.get("bullet_color", accent or color), True, font)
        for tok in _TOKEN.split(para):
            if not tok:
                continue
            r = p.add_run()
            if tok.startswith("**"):
                r.text = tok[2:-2]
                _style(r, opts.get("size", size), opts.get("color", color), True, font)
            elif tok.startswith("[["):
                r.text = tok[2:-2]
                _style(r, opts.get("size", size), accent or opts.get("color", color), True, font)
            else:
                r.text = tok
                _style(r, opts.get("size", size), opts.get("color", color), opts.get("bold", bold), font,
                       opts.get("italic", False))
    return tb


def _style(run, size, color, bold, font, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font
    f.color.rgb = rgb(color)


def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w is not None:
        kw["width"] = Mm(w)
    if h is not None:
        kw["height"] = Mm(h)
    return slide.shapes.add_picture(path, Mm(x), Mm(y), **kw)


def formula(slide, path, x, y, scale=1.0):
    """Place a formula PNG at its natural size (300 dpi), optionally scaled."""
    from PIL import Image
    wpx, hpx = Image.open(path).size
    w_mm = wpx / 300 * 25.4 * scale
    picture(slide, path, x, y, w=w_mm)
    return w_mm, hpx / 300 * 25.4 * scale


def table(slide, x, y, w, rows, col_w, row_h=8.2, size=14, accent=BLUE, pending_word="chờ chạy"):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Mm(x), Mm(y), Mm(w), Mm(row_h * nr)).table
    for j, cw in enumerate(col_w):
        gt.columns[j].width = Mm(cw)
    for i in range(nr):
        gt.rows[i].height = Mm(row_h)
        for j in range(nc):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Mm(1.6)
            cell.margin_top = cell.margin_bottom = Mm(0.6)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            val = rows[i][j]
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            pending = val == pending_word
            _style(r, size, "#ffffff" if i == 0 else (GRAY if pending else INK), i == 0 or (j == 0), FONT,
                   italic=pending)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(accent if i == 0 else ("#ffffff" if i % 2 else "#f6f5f2"))
    return gt


# --------------------------------------------------------------------------- poster
def build(out, lab2_dir="results/lab2"):
    assets = os.path.join(out, "assets")
    os.makedirs(assets, exist_ok=True)
    toy = toy_kl(assets)
    teacher_gap(assets, lab2_dir)
    formulas(assets)
    qr(assets)
    A = lambda n: os.path.join(assets, n + ".png")  # noqa: E731
    LAB2_H1, LAB2_H2 = poster_tables(lab2_dir)  # Lab 2 cells: results/lab2/, else "chờ chạy"

    prs = Presentation()
    prs.slide_width, prs.slide_height = Mm(420), Mm(594)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(SURFACE)

    # ---------------- header
    box(s, 0, 0, 420, 76, fill=NAVY)
    box(s, 0, 76, 420, 1.6, fill=ORANGE)
    text(s, 14, 6.6, 330, 7, "NHẬP MÔN HỌC MÁY · HCMUS · POSTER PHẢN BIỆN & KIỂM CHỨNG",
         size=15, color="#9fb3c8", bold=True)
    text(s, 14, 14.4, 335, 30, ["Self-Distillation Fine-Tuning: lý thuyết nói một đằng,",
                                "thuật toán làm một nẻo, và học trò chỉ giỏi bằng thầy"],
         size=37, color="#ffffff", bold=True, spacing=1.0, space_after=0)
    text(s, 14, 44.3, 335, 9, "Phản biện Shenfeld, Damani, Hübotter & Agrawal (2026), "
         "“Self-Distillation Enables Continual Learning”",
         size=17, color="#d9e2ec")
    text(s, 14, 56.6, 335, 15, ["Nhóm 4 · Trần Trung Hiếu (24122033) · Cái Hoàng Bảo Kin (24122040)",
                              "Giảng viên hướng dẫn: Huỳnh Lâm Hải Đăng"],
         size=17, color="#ffffff", bold=True, spacing=1.0, space_after=0)
    for i, (name, lab) in enumerate((("qr_github", "GitHub"), ("qr_wandb", "W&B runs"))):
        qx = 352 + i * 34
        box(s, qx - 1, 13, 32, 32, fill="#ffffff")
        picture(s, A(name), qx, 14, w=30)
        text(s, qx - 1, 47, 32, 6, lab, size=13, color="#d9e2ec", bold=True, align=PP_ALIGN.CENTER)

    # ---------------- row A: method + strengths
    ya = 83
    text(s, 14, ya, 200, 8, "SDFT trong một hình", size=24, color=NAVY, bold=True)
    picture(s, "presentation/assets/pipeline_sdft.png", 34, ya + 9, w=160)
    text(s, 14, ya + 92.5, 200, 16, "Cùng một mô hình: thấy lời giải mẫu c thì làm thầy, không thấy c thì làm trò; "
         "không cần reward model. Lưu ý: số tuyệt đối của nhóm thấp hơn paper (LoRA, 352 mẫu, 1 seed), nên mọi so "
         "sánh dùng chênh lệch cặp.", size=13, color=INK2)

    xs = 222
    text(s, xs, ya, 184, 8, "Ba điểm mạnh, có bằng chứng", size=24, color=NAVY, bold=True)
    strengths = [
        ("1", "Học on-policy chỉ từ demonstration",
         "Không cần hàm thưởng: chính mô hình có ngữ cảnh c chấm điểm câu trả lời của mình. "
         "[[Nhóm:]] 7B Science, cùng 352 mẫu: SDFT **41.2 %** vs SFT **36.5 %** (+4.7 pp, McNemar p = 0.047, n = 507)."),
        ("2", "Ít quên năng lực cũ",
         "[[Paper:]] trung bình 6 benchmark sau khi học Science: SDFT 64.5 vs SFT 53.4 (Base 65.5). "
         "[[Nhóm (LoRA):]] SDFT 69.0 / 70.0 ≥ Base 67.3, không thấy quên."),
        ("3", "Tái hiện được trên phần cứng phổ thông",
         "Một mô hình, một prompt mẫu, logits đã có sẵn khi forward. Nhóm tự cài lại trên T4 16 GB (QLoRA) và "
         "ra đúng chiều kết quả: SDFT − SFT ở 7B Science **+4.7 pp** so với **+4.0 pp** của paper."),
    ]
    cy = ya + 10
    for num, head, body in strengths:
        box(s, xs, cy, 184, 31, fill="#ffffff", line=GRID, lw=1)
        box(s, xs, cy, 2.2, 31, fill=BLUE)
        text(s, xs + 6, cy + 2.4, 174, 7, f"S{num}. {head}", size=18, color=BLUE, bold=True)
        text(s, xs + 6, cy + 9.5, 175, 21, body, size=14, color=INK, accent=BLUE, spacing=1.03)
        cy += 33

    # ---------------- limitation blocks
    def limitation(y, idx, accent, tint, claim, theory_fn, exp_fn, h=150):
        box(s, 10, y, 400, h, fill=tint)
        pill = box(s, 14, y + 4, 42, 11, fill=accent, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
        text(s, 14, y + 4, 42, 11, f"HẠN CHẾ {idx}", size=18, color="#ffffff", bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
        text(s, 61, y + 3.4, 345, 13, claim, size=21, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)
        top = y + 19
        # column cards
        box(s, 14, top, 190, h - 23, fill="#ffffff")
        box(s, 216, top, 190, h - 23, fill="#ffffff")
        arrow = box(s, 204.6, top + (h - 23) / 2 - 6, 11, 12, fill=accent, shape=MSO_SHAPE.RIGHT_ARROW)
        arrow.shadow.inherit = False
        text(s, 19, top + 3, 180, 7, "LÝ THUYẾT: VÌ SAO ĐÂY LÀ LỖ HỔNG", size=15, color=accent, bold=True)
        text(s, 221, top + 3, 180, 7, "THỰC NGHIỆM: ĐO LỖ HỔNG ĐÓ", size=15, color=accent, bold=True)
        theory_fn(19, top + 11)
        exp_fn(221, top + 11)

    def h1_theory(x, y):
        text(s, x, y, 180, 6, "Paper chứng minh SDFT là Inverse RL (§3.1):", size=15, color=INK2, bold=True)
        _, hh = formula(s, A("f_reward"), x + 2, y + 7, 0.78)
        _, hh2 = formula(s, A("f_icl"), x + 2, y + 7 + hh + 1.5, 0.78)
        yy = y + 7 + hh + hh2 + 3
        _, hh3 = formula(s, A("f_pg"), x + 2, yy, 0.70)
        yy += hh3 + 2
        text(s, x, yy, 180, 6, "Nhưng mọi kết quả công bố dùng forward KL từng token (§3):",
             size=15, color=INK2, bold=True)
        _, hh4 = formula(s, A("f_fwd"), x + 2, yy + 7, 0.74)
        yy += 7 + hh4 + 2.5
        text(s, x, yy, 180, 60, [
            ("Đẳng thức trên chỉ đúng cho **reverse KL cấp chuỗi**. Gradient forward KL là cross-entropy với "
             "nhãn mềm của teacher trên tiền tố do student sinh (kiểu DAgger), [[không phải]] policy gradient của "
             "phần thưởng r.", {"bullet": "▸"}),
            ("Khi student không biểu diễn đúng được teacher (không thấy c, LoRA), hai mục tiêu có "
             "[[nghiệm khác nhau]]: reverse bám một mode, forward phủ mọi mode.", {"bullet": "▸"}),
            ("Ngay cả bản reverse cũng dùng ước lượng giải tích từng token, [[có độ chệch]] vì bỏ qua ảnh hưởng của "
             "y_t lên y_>t (App. A.1).", {"bullet": "▸"}),
        ], size=14.5, accent=ORANGE, spacing=1.04, space_after=3)

    def h1_exp(x, y):
        picture(s, A("h1_toy_kl"), x + 28, y - 1, w=124)
        f, r = toy["forward"], toy["reverse"]
        text(s, x, y + 50.5, 180, 12,
             f"Minh hoạ số (CPU, không phải LLM): teacher 2 mode, student 1 mode. Nghiệm forward đặt "
             f"[[{f['valley']:.0f} %]] xác suất vào vùng teacher gần như loại bỏ; nghiệm reverse: "
             f"[[{r['valley']:.1f} %]].", size=13.5, accent=ORANGE, spacing=1.03)
        text(s, x, y + 63, 180, 6, "Lab 2 (lab2_pair): Qwen2.5-3B, Science, chỉ đổi --kl_mode",
             size=14.5, color=INK, bold=True)
        table(s, x, y + 70, 180, LAB2_H1, col_w=[66, 36, 38, 40], row_h=7.6, size=13, accent=ORANGE)
        text(s, x, y + 115.5, 180, 10, h1_note(lab2_dir), size=12, color=INK2)

    def h2_theory(x, y):
        text(s, x, y, 180, 6, "Giả định In-Context (Eq. 4) cần điều kiện Optimality (§3.2):",
             size=15, color=INK2, bold=True)
        _, hh = formula(s, A("f_opt"), x + 2, y + 7, 0.80)
        yy = y + 7 + hh + 2
        text(s, x, yy, 180, 6, "và mục tiêu SDFT đạt cực tiểu đúng khi student sao chép teacher:",
             size=15, color=INK2, bold=True)
        _, hh2 = formula(s, A("f_fix"), x + 2, yy + 7, 0.80)
        yy += 7 + hh2 + 3
        text(s, x, yy, 180, 70, [
            ("Phần thưởng r = log π(y|x,c) − log π_k(y|x) [[không chứa đáp án đúng]]: khi teacher sai, SDFT "
             "thưởng cho chính câu trả lời sai đó. Trần của SDFT là chất lượng teacher, không phải chất lượng demo.",
             {"bullet": "▸"}),
            ("SFT dùng thẳng demo c làm nhãn nên không phụ thuộc khả năng in-context. Vì vậy lợi thế "
             "SDFT − SFT phải [[co lại khi teacher yếu]].", {"bullet": "▸"}),
            ("Paper chỉ kiểm điều kiện này ở **một** mô hình (7B) trên **một** tập (ToolAlpaca, teacher 100 %, "
             "đọc tay 50 mẫu). Demo nhiễu, sai, lệch định dạng thì [[chưa được xét]].", {"bullet": "▸"}),
        ], size=14.5, accent=GREEN, spacing=1.04, space_after=3)
        text(s, x, y + 112, 180, 18, "Dự đoán kiểm chứng được: khi độ chính xác teacher giảm, SDFT − SFT giảm "
             "theo, tới 0 hoặc âm. Lab 2 xác nhận nửa đầu (SDFT giảm theo teacher) và bác nửa sau.",
             size=14.5, color=GREEN, bold=True, spacing=1.03)

    def h2_exp(x, y):
        text(s, x, y, 180, 6, "Lab 1 (quan sát, 3 cấu hình):", size=14.5, color=INK, bold=True)
        picture(s, A("h2_teacher_gap"), x + 15, y + 6, w=150)
        text(s, x, y + 58.5, 180, 10,
             "Teacher Tool Use của nhóm chỉ đạt [[55.9 %]] (paper: 100 %) và lợi thế của SDFT biến mất. "
             "Thanh lỗi: bootstrap cặp 95 %. W&B: 4px6nl5i, 5ovyo04j, zeqs4yqw, sv8cpi0m.",
             size=13, accent=GREEN, spacing=1.03)
        text(s, x, y + 70, 180, 6, "Lab 2 (có kiểm soát): tráo tỉ lệ p demo sang câu khác, 3B Science",
             size=14.5, color=INK, bold=True)
        table(s, x, y + 77, 180, LAB2_H2, col_w=[40, 35, 35, 35, 35], row_h=7.5, size=12, accent=GREEN)
        text(s, x, y + 110.3, 180, 14, h2_note(lab2_dir), size=12, color=INK2, accent=GREEN, spacing=1.0)

    limitation(193, 1, ORANGE, TINT["orange"],
               "Chứng minh “SDFT ≡ Inverse RL” dành cho reverse KL, còn mọi kết quả của paper chạy bằng "
               "forward KL: lý thuyết không mô tả thuật toán đã tạo ra kết quả.",
               h1_theory, h1_exp, h=163)
    limitation(361, 2, GREEN, TINT["green"],
               "SDFT chỉ giỏi bằng teacher của nó: giả định In-Context không được bảo đảm, "
               "và paper chỉ kiểm nó ở một mô hình, một tập dữ liệu.",
               h2_theory, h2_exp, h=158)

    # ---------------- future directions
    yf = 524
    text(s, 14, yf, 392, 8, "Hai hướng phát triển, mỗi hướng trả lời một hạn chế", size=22, color=NAVY, bold=True)
    fut = [
        (ORANGE, "Hướng 1 ← Hạn chế 1: cho lý thuyết và thuật toán gặp nhau",
         "Hoặc chạy đúng reverse KL với ước lượng Rao-Blackwell không chệch (App. A.1) để kiểm lại cách hiểu IRL; "
         "hoặc dựng lý thuyết cho thứ đang chạy: forward KL on-policy là DAgger với nhãn mềm, có cận sai số "
         "O(Tε) thay vì O(T²ε) của SFT [3]."),
        (GREEN, "Hướng 2 ← Hạn chế 2: teacher có kiểm soát chất lượng",
         "Đo độ chính xác teacher-có-demo trước khi train như bước chẩn đoán; chỉ chưng cất trên mẫu teacher "
         "trả lời đúng, hoặc trộn loss SFT theo độ tin cậy của teacher. Kiểm lại Hạn chế 2 sạch hơn: làm yếu "
         "teacher nhưng giữ demo đúng."),
    ]
    for i, (c, head, body) in enumerate(fut):
        fx = 14 + i * 199
        box(s, fx, yf + 10, 193, 41, fill="#ffffff", line=c, lw=1.6)
        text(s, fx + 4, yf + 12.5, 185, 7, head, size=16, color=c, bold=True)
        text(s, fx + 4, yf + 20.5, 185, 30, body, size=14, color=INK, spacing=1.04)

    # ---------------- footer
    box(s, 0, 579, 420, 15, fill=NAVY)
    text(s, 14, 581, 392, 12, [
        ("[1] Shenfeld et al., arXiv:2601.19897v2, 2026 · [2] Tang & Munos, KL estimators for RL, 2025 · "
         "[3] Ross, Gordon & Bagnell, DAgger, AISTATS 2011 · [4] Agarwal et al., On-policy distillation (GKD), "
         "ICLR 2024", {"size": 11.5, "color": "#d9e2ec"}),
        (f"Code: {GITHUB.replace('https://', '')} · Data: {HF}.",
         {"size": 11.5, "color": "#9fb3c8"}),
    ], spacing=1.0, space_after=1)

    path = os.path.join(out, "Nhom4_SDFT_poster_A2.pptx")
    prs.save(path)
    print("wrote", path, "| toy:", {k: (round(v["mu"], 1), round(v["s"], 1), round(v["valley"], 1))
                                    for k, v in toy.items()})
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="presentation/poster")
    ap.add_argument("--lab2_dir", default="results/lab2", help="Lab 2 result JSONs (see scripts/lab2_results.py)")
    a = ap.parse_args()
    build(a.out, a.lab2_dir)
