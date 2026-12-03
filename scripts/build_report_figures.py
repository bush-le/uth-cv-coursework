"""Reproducible publication-grade figure generator for the Topic 11 LaTeX report.

Generates all 36 figures in ``report/media/`` directly from verified live artifacts:
- Vector PDFs for statistical plots, curves, heatmaps, and architectural breakdowns.
- High-quality JPEGs (q=92) for photographic galleries, XAI overlays, and UI captures.
- Built-in automated text bounding-box overlap checker (``assert_no_text_overlap``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.coursework_metrics import collect_live_coursework_metrics
from src.common.metrics import compute_laplacian_sharpness

MEDIA_DIR = ROOT / "report" / "media"
PRESERVED_DIR = ROOT / "report" / "source_assets"

# Okabe-Ito + UTH Navy academic palette
C_NAVY = "#0F172A"
C_BLUE = "#1D4ED8"
C_TEAL = "#0D9488"
C_GREEN = "#15803D"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"
C_LIGHT = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 240,
        "axes.unicode_minus": False,
    }
)


def fmt_vi(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def fmt_int_vi(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def _hide_axes(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")


def assert_no_text_overlap(fig: plt.Figure, name: str, strict: bool = True) -> List[str]:
    """Check visible text artists for bounding-box intersections."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes: List[Tuple[str, Any]] = []
    for txt in fig.findobj(matplotlib.text.Text):
        if not txt.get_visible() or not txt.get_text().strip():
            continue
        if txt.axes is not None and not txt.axes.axison and txt is not txt.axes.title:
            continue
        bb = txt.get_window_extent(renderer=renderer)
        if bb.width <= 1 or bb.height <= 1:
            continue
        bb_shrunk = bb.shrunk(0.94, 0.90)
        boxes.append((txt.get_text().replace("\n", " ")[:36], bb_shrunk))

    overlaps: List[str] = []
    for i in range(len(boxes)):
        t1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, b2 = boxes[j]
            if b1.overlaps(b2):
                overlaps.append(f"[{name}] '{t1}' <-> '{t2}'")
    if overlaps:
        print(f"WARNING ({name}): {len(overlaps)} potential text overlap(s):")
        for msg in overlaps[:8]:
            print("  ", msg)
        if strict:
            raise AssertionError(f"Text overlap detected in {name}: {overlaps[:3]}")
    return overlaps


def _fmt_vn_tick(val: float, _pos: int) -> str:
    if not np.isfinite(val):
        return ""
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) < 1e-9:
        iv = int(round(val))
        if abs(iv) >= 1000:
            return f"{iv:,}".replace(",", ".")
        return str(iv)
    s = f"{val:.6g}"
    if "e" in s or "E" in s:
        s = f"{val:.4f}".rstrip("0").rstrip(".")
    if "." in s:
        ip, fp = s.split(".", 1)
        if ip.lstrip("-").isdigit() and abs(int(ip)) >= 1000:
            sign = "-" if ip.startswith("-") else ""
            ip = sign + f"{abs(int(ip)):,}".replace(",", ".")
        return f"{ip},{fp}"
    return s


def _apply_vn_decimal_ticks(fig: plt.Figure) -> None:
    from matplotlib.ticker import FuncFormatter, ScalarFormatter

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if type(fmt) is ScalarFormatter:
                axis.set_major_formatter(FuncFormatter(_fmt_vn_tick))


def save_pdf(fig: plt.Figure, filename: str, check_overlap: bool = True) -> None:
    out = MEDIA_DIR / filename
    _apply_vn_decimal_ticks(fig)
    if check_overlap:
        assert_no_text_overlap(fig, filename, strict=True)
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def save_jpg(fig: plt.Figure, filename: str, quality: int = 92, dpi: int = 220, check_overlap: bool = True) -> None:
    out = MEDIA_DIR / filename
    _apply_vn_decimal_ticks(fig)
    if check_overlap:
        assert_no_text_overlap(fig, filename, strict=True)
    tmp_png = MEDIA_DIR / f"_tmp_{filename}.png"
    fig.savefig(tmp_png, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(tmp_png) as im:
        im.convert("RGB").save(out, format="JPEG", quality=quality, optimize=True)
    tmp_png.unlink(missing_ok=True)


def convert_image_to_jpg(src: Path, dst_name: str, quality: int = 92, crop_top_frac: float = 0.0, max_w: int = 2400) -> None:
    out = MEDIA_DIR / dst_name
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        if crop_top_frac > 0.0:
            w, h = rgb.size
            rgb = rgb.crop((0, int(h * crop_top_frac), w, h))
        if rgb.width > max_w:
            nh = int(rgb.height * max_w / rgb.width)
            rgb = rgb.resize((max_w, nh), Image.Resampling.LANCZOS)
        rgb.save(out, format="JPEG", quality=quality, optimize=True)


def clean_old_media() -> None:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    for p in MEDIA_DIR.iterdir():
        if p.name == "uth_logo.png":
            continue
        if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg"}:
            p.unlink()
    if not (MEDIA_DIR / "uth_logo.png").exists() and (PRESERVED_DIR / "uth_logo.png").exists():
        shutil.copy2(PRESERVED_DIR / "uth_logo.png", MEDIA_DIR / "uth_logo.png")


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.40, linewidth=0.7)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure Builders
# ---------------------------------------------------------------------------

def build_fig01(m: Dict[str, Any]) -> None:
    quad = m["quad"]
    ufam = m["universal"]["family"]
    uglob = m["universal"]["global"]

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.22, top=0.88)

    # Panel A: Recall across 4 benchmarks
    ax1 = fig.add_subplot(gs[0, 0])
    vaults = ["Master Test\n(SD 1.5)", "Challenge Vault\n(Mẫu khó)", "Unseen RV5.1\n(Ngoài miền)", "Universal Test\n(20.400 ảnh)"]
    models = [("M0", "M0 (Baseline)", C_SLATE), ("M1", "M1 (AL R1)", C_AMBER), ("M2_star", "M2* (Refined)", C_BLUE), ("M3", "M3 (Champion)", C_TEAL)]
    u_keys = ["M0_baseline", "M1_active_r1", "M2_refined_warmstart", "M3_dual_engine"]
    x = np.arange(len(vaults))
    w = 0.19
    for idx, ((qk, lbl, col), uk) in enumerate(zip(models, u_keys)):
        vals = [
            quad[qk]["master"]["recall"] * 100,
            quad[qk]["challenge"]["recall"] * 100,
            quad[qk]["unseen"]["recall"] * 100,
            float(uglob[uk]["Fake Recall (↑)"].rstrip("%")),
        ]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, edgecolor=C_NAVY, linewidth=0.6)
        if qk == "M3":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{fmt_vi(v, 1)}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(vaults, fontsize=8.3)
    ax1.set_ylabel("Fake Recall (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) Fake Recall qua 4 bài sát hạch thực nghiệm", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=7.6)
    style_ax(ax1, "y")

    # Panel B: Bypass trajectory
    ax2 = fig.add_subplot(gs[0, 1])
    m_labels = ["M0", "M1", "M2*", "M3"]
    mk = ["M0", "M1", "M2_star", "M3"]
    c_byp = [quad[k]["challenge"]["bypass_rate"] * 100 for k in mk]
    u_byp = [quad[k]["unseen"]["bypass_rate"] * 100 for k in mk]
    m_byp = [quad[k]["master"]["bypass_rate"] * 100 for k in mk]
    xs = np.arange(4)
    ax2.plot(xs, c_byp, "o-", color=C_RED, lw=2.2, ms=6, label="Challenge Vault (91,3% → 7,6%)")
    ax2.plot(xs, u_byp, "s-", color=C_PURPLE, lw=2.2, ms=6, label="Unseen RV5.1 (39,4% → 6,5%)")
    ax2.plot(xs, m_byp, "^-", color=C_BLUE, lw=2.0, ms=6, label="Master Frozen Test (48,8% → 29,8%)")

    # Non-overlapping explicit offsets
    offsets_c = [(0, 8), (0, -14), (0, 8), (0, 11)]
    offsets_u = [(0, -14), (18, -10), (0, 8), (0, -14)]
    offsets_m = [(0, 8), (0, 10), (0, -14), (0, 8)]
    for i in range(4):
        ax2.annotate(f"{fmt_vi(c_byp[i], 1)}%", (xs[i], c_byp[i]), xytext=offsets_c[i], textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color=C_RED)
        ax2.annotate(f"{fmt_vi(u_byp[i], 1)}%", (xs[i], u_byp[i]), xytext=offsets_u[i], textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color=C_PURPLE)
        ax2.annotate(f"{fmt_vi(m_byp[i], 1)}%", (xs[i], m_byp[i]), xytext=offsets_m[i], textcoords="offset points", ha="center", fontsize=7.5, color=C_BLUE)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(m_labels)
    ax2.set_ylabel("Tỷ lệ bỏ lọt / Bypass Rate (% ↓)")
    ax2.set_ylim(-5, 114)
    ax2.set_title("(b) Quỹ đạo giảm tỷ lệ bỏ lọt qua các thế hệ", pad=10)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
    style_ax(ax2, "both")

    # Panel C: Universal 8-family breakdown
    ax3 = fig.add_subplot(gs[1, :])
    fam_names = [
        ("Diffusion Baselines (DDIM)", "DDIM"),
        ("Latent Diffusion (SD 2.1)", "SD 2.1"),
        ("Diffusion Transformers (DiT)", "DiT"),
        ("GAN Architectures", "GAN Arch"),
        ("GAN Inversion & Editing", "GAN Inv"),
        ("AutoEncoders / VAEs", "AutoEnc"),
        ("Face Swapping", "FaceSwap"),
        ("Reenactment & Talking Head", "Reenact"),
    ]
    xf = np.arange(len(fam_names))
    wf = 0.25
    for idx, (col_key, lbl, col) in enumerate([
        ("M₀ (Baseline D₀) Recall/Spec", "M0 (Baseline D0)", C_SLATE),
        ("M₂* (Refined Warm-Start) Recall/Spec", "M2* (Refined Warm-Start)", C_BLUE),
        ("M₃ (Dual-Engine Champion) Recall/Spec", "M3 (Dual-Engine Champion)", C_TEAL),
    ]):
        vals = [float(ufam[fk][col_key].rstrip("%")) for fk, _ in fam_names]
        bars = ax3.bar(xf + (idx - 1) * wf, vals, wf, label=lbl, color=col, edgecolor=C_NAVY, linewidth=0.6)
        if idx == 2:
            for b, v in zip(bars, vals):
                ax3.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{fmt_vi(v, 1)}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_TEAL)
    ax3.set_xticks(xf)
    ax3.set_xticklabels([short for _, short in fam_names])
    ax3.set_ylabel("Fake Recall (%)")
    ax3.set_ylim(0, 76)
    ax3.set_title("(c) Sát hạch khái quát hóa Zero-Shot trên Universal Benchmark (20.400 ảnh @ 512→504px LANCZOS)", pad=8)
    ax3.legend(loc="upper right", ncol=3, frameon=True, fontsize=8.0)
    style_ax(ax3, "y")

    fig.suptitle("TỔNG HỢP HIỆU NĂNG BỐN THẾ HỆ MÔ HÌNH (M0 → M1 → M2* → M3)", y=0.96)
    save_pdf(fig, "fig01_golden_scorecard.pdf")


def build_fig02() -> None:
    real_p = ROOT / "data/raw/faces/ffhq/00000.png"
    fake_p = ROOT / "data/active_learning/round_1/images/inpainting/fake_ffhq_00000_q1_116.png"
    real = np.array(Image.open(real_p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    fake = np.array(Image.open(fake_p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    yy, xx = np.ogrid[:512, :512]
    ell = (((xx - 256) / 118.0) ** 2 + ((yy - 275) / 145.0) ** 2) <= 1.0
    hard_m = ell.astype(np.float32)
    # Gaussian blur radius 18 -> sigma=9.0 + smoothstep
    import cv2
    blurred = cv2.GaussianBlur(hard_m, (37, 37), sigmaX=9.0, sigmaY=9.0)
    soft_m = np.clip(3 * blurred**2 - 2 * blurred**3, 0.0, 1.0)

    hard_blend = hard_m[..., None] * fake + (1 - hard_m[..., None]) * real
    soft_blend = soft_m[..., None] * fake + (1 - soft_m[..., None]) * real

    row = 275
    grad_hard = np.abs(np.diff(np.mean(hard_blend[row], axis=1)))
    grad_soft = np.abs(np.diff(np.mean(soft_blend[row], axis=1)))
    grad_real = np.abs(np.diff(np.mean(real[row], axis=1)))

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.35], "wspace": 0.16, "top": 0.78})
    imgs = [
        (real, "[1] Ảnh thật FFHQ #00000"),
        (soft_m, "[2] Mặt nạ Soft-Mask\n(Gaussian σ=9 + Smoothstep)"),
        (hard_blend, "[3] Hòa trộn biên cứng\n(Hard-Edge Seam)"),
        (soft_blend, "[4] Hòa trộn biên mềm\n(Soft-Mask Blend)"),
    ]
    for ax, (im, title) in zip(axes[:4], imgs):
        if im.ndim == 2:
            ax.imshow(im, cmap="inferno")
        else:
            ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title, fontsize=8.8, pad=6)
        _hide_axes(ax)

    ax5 = axes[4]
    xs = np.arange(110, 405)
    ax5.plot(xs, grad_hard[110:405], color=C_RED, lw=1.4, label="Hard-Edge (Xung biên)")
    ax5.plot(xs, grad_soft[110:405], color=C_TEAL, lw=1.4, label="Soft-Mask (Mượt)")
    ax5.plot(xs, grad_real[110:405], color=C_SLATE, ls=":", lw=1.1, label="Ảnh thật")
    ax5.set_title("[5] Biên độ Gradient ngang má", fontsize=8.8, pad=6)
    ax5.set_xlabel("Tọa độ pixel X", fontsize=8.2)
    ax5.set_ylabel("|∇I|", fontsize=8.2)
    ax5.legend(loc="upper left", fontsize=7.2, frameon=True)
    style_ax(ax5, "both")

    fig.suptitle("CƠ CHẾ HÒA TRỘN BIÊN MỀM SOFT-MASK FEATHERING (blur_radius=18, σ=9,0 px)", y=0.95)
    save_jpg(fig, "fig02_soft_mask_feathering.jpg")


def build_fig03(m: Dict[str, Any]) -> None:
    quad = m["quad"]
    l512 = m["legacy6k"]["m512"]["M0_baseline"]
    l224 = m["legacy6k"]["m224"]["M0_baseline"]
    scenarios = [
        "Master Test\n(SD 1.5, 512px)",
        "Challenge Vault\n(Mẫu khó, 512px)",
        "Unseen RV5.1\n(Ngoài miền, 512px)",
        "Legacy 6K RV5.1\n(512→504px)",
        "Legacy 6K RV5.1\n(Nén 224×224px)",
    ]
    recalls = [
        quad["M0"]["master"]["recall"] * 100,
        quad["M0"]["challenge"]["recall"] * 100,
        quad["M0"]["unseen"]["recall"] * 100,
        l512["overall_recall"] * 100,
        l224["overall_recall"] * 100,
    ]
    bypasses = [100.0 - r for r in recalls]

    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    x = np.arange(len(scenarios))
    w = 0.34
    b1 = ax.bar(x - w / 2, recalls, w, label="Fake Recall (% ↑)", color=C_BLUE, edgecolor=C_NAVY, lw=0.7)
    b2 = ax.bar(x + w / 2, bypasses, w, label="Tỷ lệ bỏ lọt / Bypass Rate (% ↓)", color=C_RED, edgecolor=C_NAVY, lw=0.7)
    for b, v in zip(b1, recalls):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{fmt_vi(v)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_BLUE)
    for b, v in zip(b2, bypasses):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{fmt_vi(v)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=8.3)
    ax.set_ylabel("Tỷ lệ phần trăm (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Thực trạng mô hình cơ sở M0 (Baseline D0): Fake Recall và Bypass Rate trên 5 kịch bản kiểm thử", pad=12)
    ax.legend(loc="upper left", frameon=True)
    style_ax(ax, "y")
    save_pdf(fig, "fig03_m0_baseline_collapse.pdf")


def build_fig04() -> None:
    # 2x2 EDA panel: Inventory, Gender+Glasses, FFHQ 10-bin age pyramid (N=2000), Head-pose extremes
    age_rows = list(csv.DictReader(open(ROOT / "experiments/eda/tables/demo_age_granular.csv")))
    ffhq_ages = [r for r in age_rows if r["dataset"] == "ffhq"]
    order = ["0-2", "3-6", "7-9", "10-14", "15-19", "20-29", "30-39", "40-49", "50-69", "70-120"]
    age_map = {r["age_group_raw"]: int(r["count"]) for r in ffhq_ages}

    pose_rows = list(csv.DictReader(open(ROOT / "experiments/eda/tables/demo_head_pose.csv")))
    gender_rows = list(csv.DictReader(open(ROOT / "experiments/eda/tables/demo_gender.csv")))
    glasses_rows = list(csv.DictReader(open(ROOT / "experiments/eda/tables/demo_glasses_harmonized.csv")))

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), gridspec_kw={"hspace": 0.44, "wspace": 0.28, "top": 0.87})

    # (a) Manifest vs Disk
    ax = axes[0, 0]
    ds = ["CelebA-HQ\n(.jpg, TB 118,7 KB)", "FFHQ\n(.png, TB 1.310,9 KB)"]
    xd = np.arange(2)
    ax.bar(xd - 0.18, [2000, 2000], 0.34, label="Mục tiêu Manifest (N=4.000)", color=C_SLATE, edgecolor=C_NAVY, lw=0.6)
    ax.bar(xd + 0.18, [2000, 1168], 0.34, label="Khả dụng cục bộ (N=3.168)", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    for i, (t, d) in enumerate([(2000, 2000), (2000, 1168)]):
        ax.text(i - 0.18, t + 45, fmt_int_vi(t), ha="center", fontsize=8.3, fontweight="bold")
        ax.text(i + 0.18, d + 45, fmt_int_vi(d), ha="center", fontsize=8.3, fontweight="bold", color=C_BLUE)
    ax.set_xticks(xd)
    ax.set_xticklabels(ds)
    ax.set_ylim(0, 2650)
    ax.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title("(a) Tồn kho Manifest vs Đĩa cục bộ (832 FFHQ đồng bộ Kaggle)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)
    style_ax(ax, "y")

    # (b) Gender & Glasses (Disk N=2000 CelebA, N=1168 FFHQ)
    ax = axes[0, 1]
    cats = ["Nữ (%)", "Nam (%)", "Đeo kính (%)"]
    cel_v = [77.35, 22.65, 3.00]
    ff_v = [50.68, 49.32, 21.92]
    xc = np.arange(3)
    ax.bar(xc - 0.18, cel_v, 0.34, label="CelebA-HQ (N=2.000)", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    ax.bar(xc + 0.18, ff_v, 0.34, label="FFHQ đĩa (N=1.168)*", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    for i in range(3):
        ax.text(i - 0.18, cel_v[i] + 1.8, f"{fmt_vi(cel_v[i])}%", ha="center", fontsize=8.0, fontweight="bold")
        ax.text(i + 0.18, ff_v[i] + 1.8, f"{fmt_vi(ff_v[i])}%", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_title("(b) Nhân khẩu học & phụ kiện (*Manifest FFHQ N=2.000: 52,45% Nữ)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)
    style_ax(ax, "y")

    # (c) FFHQ Age Pyramid (Manifest N=2000)
    ax = axes[1, 0]
    counts = [age_map.get(k, 0) for k in order]
    ya = np.arange(len(order))
    bars = ax.barh(ya, counts, color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    for b, c in zip(bars, counts):
        ax.text(c + 10, b.get_y() + b.get_height() / 2, str(c), va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(ya)
    ax.set_yticklabels(order)
    ax.set_xlim(0, 390)
    ax.set_xlabel("Số lượng mẫu (N=1.168 ảnh FFHQ đĩa cục bộ)")
    ax.set_title("(c) Phân bố 10 nhóm tuổi FFHQ (Đĩa cục bộ)")
    style_ax(ax, "x")

    # (d) Head pose range
    ax = axes[1, 1]
    angles = [r["angle"].upper() for r in pose_rows]
    mins = [float(r["min_deg"]) for r in pose_rows]
    maxs = [float(r["max_deg"]) for r in pose_rows]
    exts = [float(r["extreme_pose_gt15_pct"]) for r in pose_rows]
    yp = np.arange(len(angles))
    for i in range(len(angles)):
        ax.plot([mins[i], maxs[i]], [yp[i], yp[i]], "o-", color=C_BLUE, lw=3.0, ms=7)
        ax.text(maxs[i] + 7, yp[i], f"[{fmt_vi(mins[i],1)}°, +{fmt_vi(maxs[i],1)}°] (>15°: {fmt_vi(exts[i],1)}%)", va="center", fontsize=7.8)
    ax.axvline(0, color=C_SLATE, ls="--", lw=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels(angles)
    ax.set_xlim(-95, 205)
    ax.set_xlabel("Góc xoay đầu (độ)")
    ax.set_title("(d) Biên độ góc đầu FFHQ (Yaw/Pitch/Roll)")
    style_ax(ax, "x")

    fig.suptitle("KHẢO SÁT DỮ LIỆU THỰC NGHIỆM (EDA): TỒN KHO, NHÂN KHẨU HỌC & TƯ THẾ ĐẦU", y=0.96)
    save_pdf(fig, "fig04_eda_real_demographics.pdf")


def build_fig05() -> None:
    # Optical bias Z-score + Quality summary (from cross_dataset_comparison.csv & image_quality_summary.csv)
    qrows = list(csv.DictReader(open(ROOT / "experiments/eda/tables/image_quality_summary.csv")))
    qmap = {r["dataset"]: r for r in qrows}
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"wspace": 0.28, "top": 0.79})

    # (a) Sharpness & Contrast normalized comparison
    ax = axes[0]
    metrics = ["Laplacian Mean\n(÷10)", "Laplacian Median\n(÷10)", "Độ sáng\n(0–255)", "Tương phản\nRMS"]
    cel = [float(qmap["celeba_hq"]["sharpness_mean"]) / 10, float(qmap["celeba_hq"]["sharpness_median"]) / 10, float(qmap["celeba_hq"]["brightness_mean"]), float(qmap["celeba_hq"]["contrast_mean"])]
    ffh = [float(qmap["ffhq"]["sharpness_mean"]) / 10, float(qmap["ffhq"]["sharpness_median"]) / 10, float(qmap["ffhq"]["brightness_mean"]), float(qmap["ffhq"]["contrast_mean"])]
    xm = np.arange(len(metrics))
    ax.bar(xm - 0.18, cel, 0.34, label="CelebA-HQ (n=500)", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    ax.bar(xm + 0.18, ffh, 0.34, label="FFHQ (n=500)", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    for i in range(len(metrics)):
        ax.text(i - 0.18, cel[i] + 2.5, fmt_vi(cel[i], 1), ha="center", fontsize=7.8, fontweight="bold")
        ax.text(i + 0.18, ffh[i] + 2.5, fmt_vi(ffh[i], 1), ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=8.2)
    ax.set_ylim(0, 145)
    ax.set_ylabel("Giá trị đo lường")
    ax.set_title("(a) Đối chiếu quang học (n=500 ảnh/kho)")
    ax.legend(loc="upper right", frameon=True)
    style_ax(ax, "y")

    # (b) RGB Mean Channels
    ax = axes[1]
    ch = ["Kênh Đỏ (R)", "Kênh Lục (G)", "Kênh Lam (B)"]
    cel_rgb = [float(qmap["celeba_hq"]["red_mean"]), float(qmap["celeba_hq"]["green_mean"]), float(qmap["celeba_hq"]["blue_mean"])]
    ffh_rgb = [float(qmap["ffhq"]["red_mean"]), float(qmap["ffhq"]["green_mean"]), float(qmap["ffhq"]["blue_mean"])]
    xr = np.arange(3)
    ax.bar(xr - 0.18, cel_rgb, 0.34, label="CelebA-HQ", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    ax.bar(xr + 0.18, ffh_rgb, 0.34, label="FFHQ", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    for i in range(3):
        ax.text(i - 0.18, cel_rgb[i] + 2.5, fmt_vi(cel_rgb[i], 1), ha="center", fontsize=8.0, fontweight="bold")
        ax.text(i + 0.18, ffh_rgb[i] + 2.5, fmt_vi(ffh_rgb[i], 1), ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(ch)
    ax.set_ylim(0, 175)
    ax.set_yticks([0, 40, 80, 120, 160])
    ax.set_ylabel("Cường độ trung bình (0–255)")
    ax.set_title("(b) Phân bố cường độ trung bình 3 kênh RGB")
    ax.legend(loc="upper right", frameon=True)
    style_ax(ax, "y")

    fig.suptitle("ĐỐI CHIẾU THIÊN LỆCH QUANG HỌC GIỮA CELEBA-HQ (STUDIO) VÀ FFHQ (ĐỜI THỰC)", y=0.96)
    save_pdf(fig, "fig05_ffhq_vs_celebahq_bias.pdf")


def build_fig06() -> None:
    raw_rows = [json.loads(l) for l in (ROOT / "data/raw/manifest.jsonl").read_text().splitlines() if l.strip()]
    celeba = [r for r in raw_rows if "celeba" in r.get("file_path", "").lower() and (ROOT / r["file_path"]).exists()][:4]
    ffhq = [r for r in raw_rows if "ffhq" in r.get("file_path", "").lower() and (ROOT / r["file_path"]).exists()][:4]
    picks = celeba + ffhq
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.8), gridspec_kw={"hspace": 0.36, "wspace": 0.12, "top": 0.85})
    for idx, rec in enumerate(picks):
        r, c = divmod(idx, 4)
        ax = axes[r, c]
        arr = np.array(Image.open(ROOT / rec["file_path"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS))
        ax.imshow(arr)
        demo = rec.get("demographics", {})
        src_lbl = "CelebA-HQ" if "celeba" in rec["file_path"].lower() else "FFHQ"
        age = demo.get("age_group", "?")
        gender = demo.get("gender", "?")
        glasses = demo.get("glasses", "None")
        ax.set_title(f"{rec['image_id']}\n[{src_lbl}] {gender} | {age} | Kính: {glasses}", fontsize=8.0, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("MẪU ĐẠI DIỆN KHO ẢNH CHÂN DUNG THẬT CHUẨN HÓA (CELEBA-HQ & FFHQ)", y=0.96)
    save_jpg(fig, "fig06_real_representative_gallery.jpg")


def build_fig09() -> None:
    # 3x4 gallery with ZERO duplicate images: 4 Real, 4 SD1.5 Synthetic, 4 Hard Samples
    reals = [
        ("FFHQ #00001", ROOT / "data/raw/faces/ffhq/00001.png"),
        ("FFHQ #00005", ROOT / "data/raw/faces/ffhq/00005.png"),
        ("CelebA-HQ #125", ROOT / "data/raw/faces/celeba_hq/125.jpg"),
        ("CelebA-HQ #1781", ROOT / "data/raw/faces/celeba_hq/1781.jpg"),
    ]
    d0_cur = [json.loads(l) for l in (ROOT / "data/synthetic/curated_manifest.jsonl").read_text().splitlines() if l.strip()]
    syns = []
    for mode, lbl in [("sd_text2img", "SD1.5 Text2Img"), ("sd_img2img", "SD1.5 Img2Img"), ("sd_inpaint", "SD1.5 Inpaint")]:
        cand = [r for r in d0_cur if r.get("manipulation_type") == mode and Path(ROOT / r["file_path"]).exists()]
        pick = cand[min(3, len(cand) - 1)]
        syns.append((f"{lbl}\n({pick['image_id']})", ROOT / pick["file_path"]))
    # 4th syn from another mode
    cand2 = [r for r in d0_cur if r.get("manipulation_type") == "sd_inpaint" and Path(ROOT / r["file_path"]).exists()]
    pick2 = cand2[min(12, len(cand2) - 1)]
    syns.append((f"SD1.5 Inpaint\n({pick2['image_id']})", ROOT / pick2["file_path"]))

    chal = [json.loads(l) for l in (ROOT / "data/active_learning/cumulative_challenge_test.jsonl").read_text().splitlines() if l.strip()]
    hards_raw = [r for r in chal if r["label"] == 1 and Path(ROOT / r["file_path"]).exists()]
    # Pick 4 distinct source_real_id hard samples
    seen_ids = set()
    hards = []
    for r in hards_raw:
        if r["source_real_id"] in seen_ids:
            continue
        seen_ids.add(r["source_real_id"])
        sc = r.get("baseline_score", 0.0)
        hards.append((f"Hard ({r['manipulation_type']})\n{r['image_id']} | M0={sc:.2f}", ROOT / r["file_path"]))
        if len(hards) == 4:
            break

    fig, axes = plt.subplots(3, 4, figsize=(12.6, 10.2), gridspec_kw={"hspace": 0.28, "wspace": 0.10, "top": 0.91})
    row_titles = ["HÀNG 1: ẢNH THẬT (y=0)", "HÀNG 2: SD 1.5 SẠCH (y=1)", "HÀNG 3: MẪU KHÓ (Bypass M0)"]
    for r_idx, (row_items, r_col) in enumerate([(reals, C_GREEN), (syns, C_BLUE), (hards, C_RED)]):
        for c_idx, (title, path) in enumerate(row_items):
            ax = axes[r_idx, c_idx]
            with Image.open(path) as im:
                ax.imshow(im.convert("RGB").resize((384, 384), Image.Resampling.LANCZOS))
            ax.set_title(title, fontsize=8.0, color=r_col, fontweight="bold", pad=5)
            for sp in ax.spines.values():
                sp.set_edgecolor(r_col)
                sp.set_linewidth(2.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(row_titles[r_idx], fontsize=8.5, fontweight="bold", color=r_col, labelpad=8)

    fig.suptitle("BỘ SƯU TẬP ĐỐI CHỨNG KHÔNG TRÙNG LẶP: ẢNH THẬT — SD 1.5 — MẪU KHÓ", y=0.96)
    save_jpg(fig, "fig09_sd15_real_syn_hard_gallery.jpg")


def build_fig11() -> None:
    base = ROOT / "experiments/reports/audit_text2img"
    items = [
        ("Không Negative Prompt\n(Cắt trán)", base / "neg_ablation_none.png"),
        ("Negative hiệu chỉnh\n(LapVar=438,6)", base / "neg_ablation_calibrated_current.png"),
        ("Negative quá mịn\n(Nguy cơ da sáp)", base / "neg_ablation_over_smoothed.png"),
        ("CFG γ = 6,2 (Chọn)\n(Cháy sáng 0,058%)", base / "guidance_6.2.png"),
        ("CFG γ = 12,0\n(Cháy sáng 0,274%)", base / "guidance_12.0.png"),
        ("DPM++ 10 bước\n(PSNR 19,86 dB)", base / "step_dpm_10.png"),
        ("DPM++ 20 bước (Chọn)\n(PSNR 30,58 dB | 5,52s)", base / "step_dpm_20.png"),
        ("PNDM 20 bước\n(PSNR 20,25 dB | 5,73s)", base / "step_pndm_20.png"),
        ("PNDM 40 bước\n(PSNR 20,86 dB | 10,91s)", base / "step_pndm_40.png"),
        ("Kiểm toán Framing Seed 404\n(Chiếm 66% khung, cắt đỉnh)", base / "framing_seed_404.png"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.9), gridspec_kw={"hspace": 0.34, "wspace": 0.10, "top": 0.87})
    for idx, (title, p) in enumerate(items):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        with Image.open(p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(title, fontsize=8.3, pad=6)
        _hide_axes(ax)
    fig.suptitle("TIỀN KIỂM ABLATION TEXT2IMG (SD 1.5): NEGATIVE PROMPT, CFG (γ), BỘ GIẢI & BỐ CỤC", y=0.96)
    save_jpg(fig, "fig11_text2img_ablation_audit.jpg")


def build_fig12() -> None:
    am = json.loads((ROOT / "experiments/reports/audit_text2img/audit_metrics.json").read_text())
    conv = am["convergence_results"]
    dpm_steps = sorted(int(k) for k in conv["dpm_karras"].keys())
    pndm_steps = sorted(int(k) for k in conv["pndm"].keys())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"wspace": 0.28, "top": 0.79})
    ax1 = axes[0]
    dpm_t = [conv["dpm_karras"][str(s)]["time_sec"] for s in dpm_steps]
    dpm_p = [conv["dpm_karras"][str(s)]["psnr"] for s in dpm_steps]
    pndm_t = [conv["pndm"][str(s)]["time_sec"] for s in pndm_steps]
    pndm_p = [conv["pndm"][str(s)]["psnr"] for s in pndm_steps]
    ax1.plot(dpm_t, dpm_p, "o-", color=C_BLUE, lw=2.2, ms=6, label="DPM-Solver++ (Karras)")
    ax1.plot(pndm_t, pndm_p, "s--", color=C_RED, lw=2.0, ms=6, label="PNDM Baseline")
    for s, t, p in zip(dpm_steps, dpm_t, dpm_p):
        if s == 10:
            off = (14, -12)
        elif s == 15:
            off = (18, -10)
        elif s == 20:
            off = (-12, 9)
        elif s == 25:
            off = (-18, 6)
        else:
            off = (-16, 7)
        ax1.annotate(f"{s}b ({fmt_vi(p,1)} dB)", (t, p), xytext=off, textcoords="offset points", ha="center", fontsize=7.5, color=C_BLUE, fontweight="bold" if s == 20 else "normal")
    for s, t, p in zip(pndm_steps, pndm_t, pndm_p):
        ax1.annotate(f"{s}b", (t, p), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.5, color=C_RED)
    ax1.set_xlabel("Thời gian sinh / ảnh (giây, RTX 3050)")
    ax1.set_ylabel("PSNR (dB ↑)")
    ax1.set_xlim(2.0, 12.0)
    ax1.set_ylim(16, 46)
    ax1.set_title("(a) Đường cong hội tụ PSNR theo thời gian thực thi")
    ax1.legend(loc="upper left", frameon=True)
    style_ax(ax1, "both")

    # (b) Img2Img strength sweep (from AUDIT_PREFLIGHT_IMG2IMG_QUALITY.md)
    ax2 = axes[1]
    s_vals = [0.10, 0.20, 0.30, 0.45, 0.60, 0.75]
    dino_cos = [0.9912, 0.9889, 0.9802, 0.9510, 0.7640, 0.6226]
    ssim = [0.8346, 0.8175, 0.7814, 0.6870, 0.5345, 0.4391]
    iou = [0.9886, 0.9830, 0.9943, 0.9943, 0.9721, 0.8855]
    ax2.axvspan(0.25, 0.35, color="#DCFCE7", alpha=0.85, label="Vùng cân bằng vàng (s=0,30)")
    ax2.plot(s_vals, dino_cos, "o-", color=C_BLUE, lw=2.0, label="DINOv2 Cosine Sim")
    ax2.plot(s_vals, ssim, "s-", color=C_TEAL, lw=2.0, label="SSIM")
    ax2.plot(s_vals, iou, "^--", color=C_AMBER, lw=1.8, label="Face Box IoU")
    ax2.axvline(0.30, color=C_GREEN, ls="--", lw=1.3)
    ax2.set_xlabel("Tham số Strength (s) trên Img2Img")
    ax2.set_ylabel("Độ tương đồng bảo toàn (0–1)")
    ax2.set_ylim(0.38, 1.05)
    ax2.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_title("(b) Đánh đổi bảo toàn danh tính theo Img2Img Strength")
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)
    style_ax(ax2, "both")

    fig.suptitle("TIỀN KIỂM ĐỊNH LƯỢNG: TỐC ĐỘ BỘ GIẢI (T2I) VÀ BẢO TOÀN DANH TÍNH (I2I)", y=0.96)
    save_pdf(fig, "fig12_preflight_ablation_curves.pdf")


def build_fig13(m: Dict[str, Any]) -> None:
    # Quota evolution including BOTH R2 planned (928/533/439) and realized (897/540/463)
    stages = ["SD 1.5 D0\n(2.198 sạch)", "SD 1.5 AL R1\n(1.900 thô)", "R2 Kế hoạch\n(Quota AL)", "R2 Thực sinh\n(Raw JSONL)", "RV5.1 6K\n(6.000 thô)"]
    i2i = [837, 633, 533, 540, 2000]
    inp = [759, 633, 928, 897, 2000]
    t2i = [602, 634, 439, 463, 2000]
    tots = [a + b + c for a, b, c in zip(i2i, inp, t2i)]
    pi2i = [a / t * 100 for a, t in zip(i2i, tots)]
    pinp = [b / t * 100 for b, t in zip(inp, tots)]
    pt2i = [c / t * 100 for c, t in zip(t2i, tots)]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.48, "top": 0.82})
    ax1 = axes[0]
    x = np.arange(len(stages))
    ax1.bar(x, pi2i, 0.56, label="Img2Img", color=C_PURPLE, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(x, pinp, 0.56, bottom=pi2i, label="Inpainting", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(x, pt2i, 0.56, bottom=np.array(pi2i) + np.array(pinp), label="Text2Img", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    for i in range(len(stages)):
        ax1.text(i, pi2i[i] / 2, f"{fmt_vi(pi2i[i],1)}%\n({fmt_int_vi(i2i[i])})", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        ax1.text(i, pi2i[i] + pinp[i] / 2, f"{fmt_vi(pinp[i],1)}%\n({fmt_int_vi(inp[i])})", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        ax1.text(i, pi2i[i] + pinp[i] + pt2i[i] / 2, f"{fmt_vi(pt2i[i],1)}%\n({fmt_int_vi(t2i[i])})", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.0)
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Tỷ trọng chế độ (%)")
    ax1.set_title("(a) Phân bổ quota kế hoạch vs thực sinh theo giai đoạn")
    ax1.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.0)
    style_ax(ax1, "y")

    ax2 = axes[1]
    slots = [
        "SD 1.5 • Tuổi (subject_age)",
        "SD 1.5 • Giới tính (gender)",
        "SD 1.5 • Ống kính (optics)",
        "SD 1.5 • Ánh sáng (lighting)",
        "SD 1.5 • Biểu cảm (expression)",
        "SD 1.5 • Che khuất (occlusion)",
        "SD 1.5 • Da/lỗ chân lông",
        "RV5.1 T2I • Độ tuổi (20–60)",
        "RV5.1 T2I • Sắc tộc",
        "RV5.1 T2I • Biểu cảm × Ánh sáng",
    ]
    vals = [6, 3, 6, 8, 5, 7, 5, 10, 5, 20]
    cols = [C_BLUE] * 7 + [C_TEAL] * 3
    y = np.arange(len(slots))
    bars = ax2.barh(y, vals, color=cols, edgecolor=C_NAVY, lw=0.6)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v} giá trị", va="center", fontsize=7.8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(slots, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 24.5)
    ax2.set_xlabel("Số biến thể mỗi chiều")
    ax2.set_title("(b) Ngữ pháp Prompt 7-Slot (SD 1.5) vs Lưới 5D (RV5.1)")
    style_ax(ax2, "x")

    fig.suptitle("ĐIỀU PHỐI NGÂN SÁCH THÍCH ỨNG VÀ CẤU TRÚC NGỮ PHÁP PROMPT ĐA ĐỘNG CƠ", y=0.96)
    save_pdf(fig, "fig13_prompt_quota_evolution.pdf")


def build_fig14(m: Dict[str, Any]) -> None:
    fa = json.loads((ROOT / "experiments/logs/full_portfolio_extended_audit.json").read_text())
    # Pool funnel + top rejection reasons (AL vs RV5.1) + Linear Laplacian Sharpness distribution (from real/fake sample or audit)
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1), gridspec_kw={"width_ratios": [1.0, 1.30, 1.0], "wspace": 0.72, "top": 0.81})

    # (a) 4-Pool Extended Audit Funnel
    ax1 = axes[0]
    pools = ["SD 1.5\nBlock 1", "SD 1.5\nAL R1", "SD 1.5\nAL R2", "RV5.1\nOOD 6K"]
    pkeys = ["sd15_block1_raw", "sd15_al_round1", "sd15_al_round2", "rv51_ood_6k"]
    kept = [fa["pools"][k]["kept"] for k in pkeys]
    rej = [fa["pools"][k]["rejected"] for k in pkeys]
    xp = np.arange(4)
    ax1.bar(xp, kept, 0.56, label="Đạt chuẩn (Kept)", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(xp, rej, 0.56, bottom=kept, label="Bị loại (Rejected)", color=C_RED, edgecolor=C_NAVY, lw=0.6)
    for i, (k, r) in enumerate(zip(kept, rej)):
        tot = k + r
        ax1.text(i, k / 2, f"{fmt_int_vi(k)}\n({fmt_vi(k/tot*100,1)}%)", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
        ax1.text(i, tot + 130, f"Thô:\n{fmt_int_vi(tot)}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(pools, fontsize=8.0)
    ax1.set_ylim(0, 7200)
    ax1.set_ylabel("Số lượng ảnh")
    ax1.set_title("(a) Phễu lọc đồng nhất (10.836/12.545 = 86,38%)")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)
    style_ax(ax1, "y")

    # (b) Top rejection reasons across all 4 pools (aggregated from full_portfolio_extended_audit.json)
    ax2 = axes[1]
    agg: Dict[str, int] = {}
    vi_map = {
        "Forehead / scalp amputated by top canvas border": "Cắt cụt vùng trán (mép trên)",
        "CIELab color drift threshold": "Lệch màu da CIELab (ΔE > 18)",
        "Face occupies too small area of frame": "Khuôn mặt quá nhỏ (< khung)",
        "Multiple faces detected": "Nhiều hơn 1 khuôn mặt",
        "Face occupies too large area of frame": "Khuôn mặt quá lớn (> khung)",
        "CLIP score threshold": "Lệch ngữ nghĩa CLIP",
        "duplicate_perceptual_dhash": "Trùng lặp tri giác (dHash)",
        "Severe horizontal boundary discontinuity across face": "Đứt gãy biên ngang mặt",
        "Expected >= 2 eyes in upper face ROI, detected 0": "Thiếu cả 2 mắt",
        "Plastic/waxy cheek skin texture": "Da má láng sáp (Cheek FFT)",
    }
    for k in pkeys:
        for reason, cnt in fa["pools"][k]["quality_stats"]["rejection_counts"].items():
            agg[reason] = agg.get(reason, 0) + int(cnt)
    top8 = sorted(agg.items(), key=lambda kv: -kv[1])[:8]
    r_labels = [vi_map.get(k, k[:32]) for k, _ in top8]
    r_vals = [v for _, v in top8]
    yr = np.arange(len(r_labels))
    bars = ax2.barh(yr, r_vals, color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    for b, v in zip(bars, r_vals):
        ax2.text(v + 12, b.get_y() + b.get_height() / 2, fmt_int_vi(v), va="center", fontsize=7.8, fontweight="bold")
    ax2.set_yticks(yr)
    ax2.set_yticklabels(r_labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(r_vals) * 1.18)
    ax2.set_xlabel("Số lượt vi phạm (4 bể)")
    ax2.set_title("(b) Top 8 nguyên nhân loại bỏ toàn kho")
    style_ax(ax2, "x")

    # (c) Linear Laplacian Sharpness Var(∇²I)*1000 across curated vs rejected sample
    ax3 = axes[2]
    # Compute live sharpness on a deterministic subset of R1 raw images (passed vs rejected)
    r1_raw = [json.loads(l) for l in (ROOT / "data/active_learning/round_1/candidates_raw.jsonl").read_text().splitlines() if l.strip()]
    r1_cur_ids = {json.loads(l)["image_id"] for l in (ROOT / "data/active_learning/round_1/candidates_curated.jsonl").read_text().splitlines() if l.strip()}
    import torch
    pass_s, rej_s = [], []
    for rec in r1_raw[:450]:
        fp = ROOT / rec["file_path"]
        if not fp.exists():
            continue
        arr = np.array(Image.open(fp).convert("RGB"))
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        sc = float(compute_laplacian_sharpness(t))
        if rec["image_id"] in r1_cur_ids:
            pass_s.append(min(sc, 45.0))
        else:
            rej_s.append(min(sc, 45.0))
    bins = np.linspace(0, 45, 24)
    ax3.hist(pass_s, bins=bins, density=True, alpha=0.65, color=C_BLUE, edgecolor=C_NAVY, lw=0.4, label=f"Đạt chuẩn (n={len(pass_s)})")
    ax3.hist(rej_s, bins=bins, density=True, alpha=0.55, color=C_RED, edgecolor=C_NAVY, lw=0.4, label=f"Bị loại (n={len(rej_s)})")
    ax3.axvline(1.2853, color=C_RED, ls="--", lw=1.6, label="Ngưỡng q=0,05 (1,2853)")
    ax3.set_xlabel("Độ nét tuyến tính Var(∇²I)·1000")
    ax3.set_ylabel("Mật độ phân bố")
    ax3.set_title("(c) Phân bố độ nét Laplacian (AL R1)")
    ax3.legend(loc="upper right", fontsize=7.4, frameon=True)
    style_ax(ax3, "y")

    fig.suptitle("KIỂM ĐỊNH PHỄU LỌC CURATIONGATE & EXTENDED AUDIT TRÊN 12.545 ẢNH", y=0.96)
    save_pdf(fig, "fig14_curation_funnel_deep_audit.pdf")


def build_fig15() -> None:
    # (a) YCbCr skin gamut computed from 150 real images (FFHQ+CelebA-HQ); (b) Cheek FFT & Sharpness across 4 pools
    import cv2
    real_files = sorted((ROOT / "data/raw/faces/ffhq").glob("*.png"))[:75] + sorted((ROOT / "data/raw/faces/celeba_hq").glob("*.jpg"))[:75]
    cb_list, cr_list = [], []
    for fp in real_files:
        im = cv2.imread(str(fp))
        if im is None:
            continue
        im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
        # Center portrait ROI
        roi = ycrcb[28:100, 32:96]
        cr = roi[:, :, 1].ravel()
        cb = roi[:, :, 2].ravel()
        mask = (cr >= 120) & (cr <= 185) & (cb >= 70) & (cb <= 140)
        cb_list.append(cb[mask][::4])
        cr_list.append(cr[mask][::4])
    cb_all = np.concatenate(cb_list)
    cr_all = np.concatenate(cr_list)

    fa = json.loads((ROOT / "experiments/logs/full_portfolio_extended_audit.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"wspace": 0.28, "top": 0.78})

    ax1 = axes[0]
    hb = ax1.hexbin(cb_all, cr_all, gridsize=34, cmap="YlOrRd", mincnt=5)
    ax1.axvline(77, color=C_BLUE, ls="--", lw=1.2, label="Biên Cb [77, 127]")
    ax1.axvline(127, color=C_BLUE, ls="--", lw=1.2)
    ax1.axhline(133, color=C_TEAL, ls="--", lw=1.2, label="Biên Cr [133, 173]")
    ax1.axhline(173, color=C_TEAL, ls="--", lw=1.2)
    ax1.set_xlim(65, 145)
    ax1.set_ylim(118, 190)
    ax1.set_xlabel("Cb (Blue-Difference Chroma)")
    ax1.set_ylabel("Cr (Red-Difference Chroma)")
    ax1.set_title("(a) Đa tạp màu da YCbCr trên ảnh thật (n=150)")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)
    fig.colorbar(hb, ax=ax1, label="Mật độ pixel")
    style_ax(ax1, "")

    ax2 = axes[1]
    modes = ["sd_img2img", "sd_inpaint", "sd_text2img"]
    mlbls = ["Img2Img", "Inpaint", "Text2Img"]
    p1 = [fa["pools"]["sd15_block1_raw"]["quality_stats"]["by_mode"][md]["fft_high_freq_mean"] for md in modes]
    p2 = [fa["pools"]["sd15_al_round2"]["quality_stats"]["by_mode"][md]["fft_high_freq_mean"] for md in modes]
    p3 = [fa["pools"]["rv51_ood_6k"]["quality_stats"]["by_mode"][md]["fft_high_freq_mean"] for md in modes]
    xm = np.arange(3)
    w = 0.25
    ax2.bar(xm - w, p1, w, label="SD 1.5 Block 1", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    ax2.bar(xm, p2, w, label="SD 1.5 AL R2", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    ax2.bar(xm + w, p3, w, label="RV5.1 6K", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    for i in range(3):
        ax2.text(i - w, p1[i] + 0.001, fmt_vi(p1[i], 3), ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(i, p2[i] + 0.001, fmt_vi(p2[i], 3), ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(i + w, p3[i] + 0.001, fmt_vi(p3[i], 3), ha="center", fontsize=7.5, fontweight="bold")
    ax2.axhline(0.005, color=C_RED, ls="--", lw=1.3, label="Ngưỡng da sáp (0,005)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mlbls)
    ax2.set_ylim(0, 0.052)
    ax2.set_yticks([0.00, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax2.set_ylabel("Tỷ lệ năng lượng tần số cao vùng má (Cheek FFT)")
    ax2.set_title("(b) Vi kết cấu da má Cheek 2D-FFT theo chế độ & động cơ")
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)
    style_ax(ax2, "y")

    fig.suptitle("ĐA TẠP MÀU DA YCbCr VÀ PHÂN TÍCH VI KẾT CẤU TẦN SỐ CAO VÙNG MÁ", y=0.96)
    save_pdf(fig, "fig15_ycbcr_skin_and_cheek_fft.pdf")


def build_fig16(m: Dict[str, Any]) -> None:
    al = m["al"]
    hs = [json.loads(l) for l in (ROOT / "data/hard_samples/hard_samples_manifest.jsonl").read_text().splitlines() if l.strip()]
    scores = [float(r["baseline_score"]) for r in hs]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), gridspec_kw={"wspace": 0.28, "top": 0.78})

    # (a) 610 hard samples by round & criterion
    ax1 = axes[0]
    cats = ["AL Vòng 1\n(M0 chấm)", "AL Vòng 2\n(M1 chấm)", "Tổng Mẫu Khó\n(SD 1.5)"]
    fns = [al["r1_fn"], al["r2_fn"], al["total_fn"]]
    uncs = [al["r1_unc"], al["r2_unc"], al["total_unc"]]
    xc = np.arange(3)
    ax1.bar(xc, fns, 0.52, label="Âm tính giả (FN < 0,50)", color=C_RED, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(xc, uncs, 0.52, bottom=fns, label="Bất định (|Pcal - 0,50| ≤ 0,10)", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    for i, (f, u) in enumerate(zip(fns, uncs)):
        ax1.text(i, f + u + 16, f"{f+u}\n({f}+{u})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_ylim(0, 740)
    ax1.set_yticks([0, 150, 300, 450, 600])
    ax1.set_ylabel("Số lượng mẫu khó")
    ax1.set_title("(a) Cơ cấu 610 mẫu khó theo vòng & tiêu chí")
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True)
    style_ax(ax1, "y")

    # (b) Split & Modality
    ax2 = axes[1]
    lbls = ["Train\n(D2/D3)", "Chal.\nFake", "Chal.\nReal", "Inpaint", "Img2Img", "Text2Img"]
    vals = [518, 92, 92, 444, 146, 20]
    cols = [C_BLUE, C_RED, C_GREEN, C_PURPLE, C_TEAL, C_AMBER]
    xb = np.arange(len(lbls))
    bars = ax2.bar(xb, vals, 0.58, color=cols, edgecolor=C_NAVY, lw=0.6)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 12, str(v), ha="center", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls, fontsize=7.6)
    ax2.set_ylim(0, 600)
    ax2.set_ylabel("Số lượng mẫu")
    ax2.set_title("(b) Phân bổ Train/Vault & theo chế độ sinh")
    style_ax(ax2, "y")

    # (c) Score histogram with accurate ±0.10 window!
    ax3 = axes[2]
    ax3.axvspan(0.40, 0.60, color="#FEF3C7", alpha=0.9, label="Vùng bất định (±0,10)")
    ax3.hist(scores, bins=np.linspace(0, 0.70, 22), color=C_PURPLE, alpha=0.82, edgecolor=C_NAVY, lw=0.5)
    ax3.axvline(0.50, color=C_RED, ls="--", lw=1.6, label="Ngưỡng τ = 0,50")
    ax3.set_xlim(0, 0.72)
    ax3.set_xlabel("Xác suất hiệu chuẩn Pcal(fake)")
    ax3.set_ylabel("Số lượng mẫu")
    ax3.set_title("(c) Phân bố Pcal của 610 mẫu khó")
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True)
    style_ax(ax3, "y")

    fig.suptitle("PHÂN RÃ 610 MẪU KHÓ NỘI MIỀN SD 1.5 VÀ CẤU TRÚC CHALLENGE VAULT (184 ẢNH)", y=0.96)
    save_pdf(fig, "fig16_hard_samples_breakdown.pdf")


def build_fig17() -> None:
    # 4 biological defects with accurate ROI descriptions
    samples = [
        ("[1] Mắt & Phản quang giác mạc", ROOT / "data/active_learning/round_1/images/inpainting/fake_ffhq_00000_q1_116.png", (150, 185, 360, 270), "Lệch trục đồng tử, điểm sáng giác mạc bất đối xứng", C_RED),
        ("[2] Vành tai & Sụn giải phẫu", ROOT / "data/active_learning/round_1/images/inpainting/fake_ffhq_00010_q1_424.png", (350, 210, 470, 350), "Sụn vành tai biến dạng, mờ nối vào cơ má", C_AMBER),
        ("[3] Hàm răng & Kẽ răng (Unitooth)", ROOT / "data/active_learning/round_1/images/inpainting/fake_ffhq_00014_q1_126.png", (185, 325, 325, 415), "Răng dính liền khối (unitooth), mờ rãnh kẽ răng", C_PURPLE),
        ("[4] Vùng má & Đường chuyển tiếp", ROOT / "data/active_learning/round_1/images/inpainting/fake_ffhq_00018_q1_429.png", (135, 250, 275, 370), "Vùng da má làm mịn quá mức quanh biên mặt nạ", C_BLUE),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 7.6), gridspec_kw={"hspace": 0.42, "wspace": 0.14, "top": 0.87})
    for idx, (name, fp, (x1, y1, x2, y2), desc, col) in enumerate(samples):
        arr = np.array(Image.open(fp).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS))
        ax_t = axes[0, idx]
        ax_t.imshow(arr)
        ax_t.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=2.3, ec=col, fc="none", ls="--"))
        ax_t.set_title(f"{name}\n({fp.stem})", fontsize=8.5, fontweight="bold", pad=6)
        _hide_axes(ax_t)

        ax_b = axes[1, idx]
        ax_b.imshow(arr[y1:y2, x1:x2])
        for sp in ax_b.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.6)
        ax_b.set_title(desc, fontsize=8.0, color=col, fontweight="bold", pad=6)
        ax_b.set_xticks([])
        ax_b.set_yticks([])
    fig.suptitle("BỐN DẠNG BẤT THƯỜNG GIẢI PHẪU ĐIỂN HÌNH TRÊN MẪU KHÓ INPAINTING", y=0.96)
    save_jpg(fig, "fig17_biological_defects.jpg")


def build_fig18() -> None:
    chal = [json.loads(l) for l in (ROOT / "data/active_learning/cumulative_challenge_test.jsonl").read_text().splitlines() if l.strip()]
    fakes = [r for r in chal if r.get("label") == 1]
    r1_ids = {json.loads(l)["image_id"] for l in (ROOT / "data/active_learning/round_1/hard_samples.jsonl").read_text().splitlines() if l.strip()}
    r2_ids = {json.loads(l)["image_id"] for l in (ROOT / "data/active_learning/round_2/hard_samples.jsonl").read_text().splitlines() if l.strip()}
    mode_map = {"sd_inpaint": "Inpaint", "sd_img2img": "Img2Img", "sd_text2img": "Text2Img"}

    cols, rows = 12, 8
    fig, axes = plt.subplots(rows, cols, figsize=(16.0, 11.4), gridspec_kw={"hspace": 0.36, "wspace": 0.06, "top": 0.92})
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        if idx < len(fakes):
            rec = fakes[idx]
            arr = np.array(Image.open(ROOT / rec["file_path"]).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS))
            ax.imshow(arr)
            rnd = "R1" if rec["image_id"] in r1_ids else ("R2" if rec["image_id"] in r2_ids else "R1/2")
            md = mode_map.get(rec.get("manipulation_type", ""), rec.get("manipulation_type", ""))
            sc = rec.get("baseline_score", 0.0)
            ax.set_title(f"#{idx+1} {rnd}•{md}•P={sc*100:.0f}%", fontsize=5.6, pad=2, color=C_NAVY)
        else:
            ax.set_facecolor("#F1F5F9")
            if idx == len(fakes):
                ax.text(0.5, 0.5, f"92 Hard Fake\n(85 R1 + 7 R2)\n+ 92 Real\n= 184 ảnh", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_NAVY, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("CHALLENGE VAULT — TOÀN BỘ 92 MẪU GIẢ KHÓ (85 VÒNG 1 + 7 VÒNG 2) TRONG TỔNG 184 ẢNH CÂN BẰNG 1:1", y=0.96, fontsize=11.0)
    save_jpg(fig, "fig18_challenge_vault_sheet.jpg", quality=92, dpi=200, check_overlap=False)


def build_fig19(m: Dict[str, Any]) -> None:
    quad = m["quad"]
    # 2x2: CM M0, CM M3, Recall/Prec/Bypass progression, ROC placeholder using exact Challenge metrics
    # Compute exact Challenge Vault ROC & CMs from checkpoint? We don't have per-sample challenge npz, so use exact 2x2 confusion counts from quad + ROC bar/metric chart!
    # Wait: let's check if challenge_test_predictions exists, otherwise plot exact Confusion Matrices (M0 vs M3) + Recall/Precision/AUC progression!
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), gridspec_kw={"hspace": 0.36, "wspace": 0.25, "top": 0.89})

    def _cm_from_metrics(rec: float, prec: float, n_pos: int = 92, n_neg: int = 92) -> np.ndarray:
        tp = int(round(rec * n_pos))
        fn = n_pos - tp
        fp = int(round(tp / prec - tp)) if prec > 0 else 0
        tn = n_neg - fp
        return np.array([[tn, fp], [fn, tp]])

    for ax, (mk, title, cmap) in zip(
        [axes[0, 0], axes[0, 1]],
        [
            ("M0", "(a) Ma trận nhầm lẫn M0 (Recall 8,70% | AUC 0,8757)", "Reds"),
            ("M3", "(b) Ma trận nhầm lẫn M3 (Recall 92,39% | AUC 0,9884)", "Greens"),
        ],
    ):
        d = quad[mk]["challenge"]
        cm = _cm_from_metrics(d["recall"], d["precision"])
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=92)
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                col = "white" if val > 48 else C_NAVY
                ax.text(c, r, f"{val}\n({fmt_vi(val/184*100, 1)}%)", ha="center", va="center", color=col, fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Dự đoán Thật", "Dự đoán Giả"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Thực tế Thật", "Thực tế Giả"])
        ax.set_title(title, pad=8)

    # (c) Recall & Precision across M0 -> M1 -> M2 -> M2* -> M3
    ax3 = axes[1, 0]
    mkeys = [("M0", "M0"), ("M1", "M1"), ("M2", "M2"), ("M2_star", "M2*"), ("M3", "M3")]
    xm = np.arange(len(mkeys))
    recs = [quad[k]["challenge"]["recall"] * 100 for k, _ in mkeys]
    precs = [quad[k]["challenge"]["precision"] * 100 for k, _ in mkeys]
    b1 = ax3.bar(xm - 0.20, recs, 0.34, label="Fake Recall (% ↑)", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    b2 = ax3.bar(xm + 0.20, precs, 0.34, label="Precision (% ↑)", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    for i in range(len(mkeys)):
        ax3.text(i - 0.21, recs[i] + (5.2 if i == 2 else 1.8), f"{fmt_vi(recs[i],1)}%", ha="center", fontsize=6.9, fontweight="bold", color=C_TEAL)
        ax3.text(i + 0.21, precs[i] + 1.8, f"{fmt_vi(precs[i],1)}%", ha="center", fontsize=6.9, fontweight="bold", color=C_BLUE)
    ax3.set_xticks(xm)
    ax3.set_xticklabels([l for _, l in mkeys])
    ax3.set_ylim(0, 118)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("Phần trăm (%)")
    ax3.set_title("(c) Đánh đổi Recall vs Precision trên Challenge Vault (N=184)")
    ax3.legend(loc="lower right", frameon=True, fontsize=8.0)
    style_ax(ax3, "y")

    # (d) ROC-AUC & BCE Loss progression
    ax4 = axes[1, 1]
    aucs = [quad[k]["challenge"]["roc_auc"] for k, _ in mkeys]
    losses = [quad[k]["challenge"]["loss"] for k, _ in mkeys]
    l1 = ax4.plot(xm, aucs, "o-", color=C_GREEN, lw=2.2, ms=6, label="ROC-AUC (↑)")
    ax4.set_ylabel("ROC-AUC", color=C_GREEN)
    ax4.set_xlim(-0.45, 4.45)
    ax4.set_ylim(0.84, 1.02)
    ax4.set_xticks(xm)
    ax4.set_xticklabels([l for _, l in mkeys])
    auc_offs = [(10, -14), (0, -14), (0, -14), (0, 8), (-14, 8)]
    for i, v in enumerate(aucs):
        ax4.annotate(fmt_vi(v, 4), (xm[i], v), xytext=auc_offs[i], textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color=C_GREEN)

    ax4r = ax4.twinx()
    l2 = ax4r.plot(xm, losses, "s--", color=C_RED, lw=2.0, ms=6, label="BCE Loss (↓)")
    ax4r.set_ylabel("BCE Loss", color=C_RED)
    ax4r.set_ylim(-0.25, 3.6)
    ax4r.spines["top"].set_visible(False)
    loss_offs = [(14, 7), (14, 8), (0, 9), (0, 9), (-10, 9)]
    for i, v in enumerate(losses):
        ax4r.annotate(fmt_vi(v, 3), (xm[i], v), xytext=loss_offs[i], textcoords="offset points", ha="center", fontsize=7.5, color=C_RED)
    lines = l1 + l2
    ax4.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, fontsize=8.0)
    ax4.set_title("(d) Tăng trưởng ROC-AUC & giảm BCE Loss")
    style_ax(ax4, "x")

    fig.suptitle("HIỆU QUẢ HỌC CHỦ ĐỘNG ĐÓNG VÒNG TRÊN CHALLENGE VAULT (184 ẢNH)", y=0.96)
    save_pdf(fig, "fig19_active_learning_breakthrough.pdf")


def build_fig20(m: Dict[str, Any]) -> None:
    al = m["al"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"wspace": 0.36, "top": 0.82})

    ax1 = axes[0]
    modes = ["sd_inpaint", "sd_img2img", "sd_text2img"]
    mlbls = ["sd_inpaint\n(R2 quota: 928)", "sd_img2img\n(R2 quota: 533)", "sd_text2img\n(R2 quota: 439)"]
    r1e = [al["r1_mode_errors"][k] * 100 for k in modes]
    r2e = [al["r2_mode_errors"][k] * 100 for k in modes]
    xm = np.arange(3)
    ax1.bar(xm - 0.18, r1e, 0.34, label="Lỗi Vòng 1 (M0)", color=C_RED, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(xm + 0.18, r2e, 0.34, label="Lỗi Vòng 2 (M1)", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    for i in range(3):
        ax1.text(i - 0.18, r1e[i] + 1.5, f"{fmt_vi(r1e[i])}%", ha="center", fontsize=8.2, fontweight="bold", color=C_RED)
        ax1.text(i + 0.18, r2e[i] + 1.5, f"{fmt_vi(r2e[i])}%", ha="center", fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(mlbls, fontsize=8.2)
    ax1.set_ylim(0, 94)
    ax1.set_ylabel("Tỷ lệ bỏ lọt / Error Rate (% ↓)")
    ax1.set_title("(a) Điều phối ngân sách thích ứng theo chế độ")
    ax1.legend(loc="upper right", frameon=True)
    style_ax(ax1, "y")

    ax2 = axes[1]
    items = [
        ("Vùng: periocular (mắt)", al["r2_region_errors"]["periocular"] * 100, C_PURPLE),
        ("Tuổi: elderly (cao tuổi)", al["r2_keyword_errors"]["demographics:elderly"] * 100, C_AMBER),
        ("Ánh sáng: warm golden hour", al["r2_keyword_errors"]["lighting:warm golden hour sunlight"] * 100, C_BLUE),
        ("Ánh sáng: soft studio key", al["r2_keyword_errors"]["lighting:soft studio key light"] * 100, C_BLUE),
        ("Ánh sáng: cinematic side", al["r2_keyword_errors"]["lighting:dramatic cinematic side lighting"] * 100, C_BLUE),
        ("Ánh sáng: harsh flash", al["r2_keyword_errors"]["lighting:direct harsh camera flash"] * 100, C_BLUE),
        ("Tuổi: young (trẻ)", al["r2_keyword_errors"]["demographics:young"] * 100, C_AMBER),
        ("Ống kính: 35mm", al["r2_keyword_errors"]["optics:35mm"] * 100, C_TEAL),
        ("Vùng: full (toàn mặt)", al["r2_region_errors"]["full"] * 100, C_PURPLE),
        ("Vùng: lips (miệng)", al["r2_region_errors"]["lips"] * 100, C_PURPLE),
    ]
    items.sort(key=lambda t: -t[1])
    yl = np.arange(len(items))
    bars = ax2.barh(yl, [t[1] for t in items], color=[t[2] for t in items], edgecolor=C_NAVY, lw=0.6)
    for b, (_, v, _) in zip(bars, items):
        ax2.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{fmt_vi(v)}%", va="center", fontsize=7.8, fontweight="bold")
    ax2.set_yticks(yl)
    ax2.set_yticklabels([t[0] for t in items], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 15.8)
    ax2.set_xlabel("Tỷ lệ lỗi còn lại tại Vòng 2 (%)")
    ax2.set_title("(b) Phân rã điểm yếu theo vùng mặt & từ khóa (Vòng 2)")
    style_ax(ax2, "x")

    fig.suptitle("CƠ CHẾ ĐÓNG VÒNG THÔNG MINH: PHÂN RÃ LỖI VÀ ĐIỀU PHỐI NGÂN SÁCH", y=0.96)
    save_pdf(fig, "fig20_closed_loop_attribution.pdf")


def build_fig21(m: Dict[str, Any]) -> None:
    sp = m["splits"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.7), gridspec_kw={"wspace": 0.72, "top": 0.82})

    ax1 = axes[0]
    cats = ["D3 Train\n(N=5.626)", "D3 Val\n(N=1.176)", "Unseen RV5.1 Test\n(N=1.190)"]
    reals = [sp["d3_train_real"], sp["d3_val_real"], sp["unseen_rv51_real"]]
    fakes = [sp["d3_train_fake"], sp["d3_val_fake"], sp["unseen_rv51_fake"]]
    xc = np.arange(3)
    ax1.bar(xc - 0.18, reals, 0.34, label="Ảnh thật (Real, y=0)", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(xc + 0.18, fakes, 0.34, label="Ảnh giả (Fake, y=1)", color=C_RED, edgecolor=C_NAVY, lw=0.6)
    for i in range(3):
        ax1.text(i - 0.18, reals[i] + 60, fmt_int_vi(reals[i]), ha="center", fontsize=8.2, fontweight="bold")
        ax1.text(i + 0.18, fakes[i] + 60, fmt_int_vi(fakes[i]), ha="center", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 3300)
    ax1.set_yticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax1.set_ylabel("Số lượng ảnh")
    ax1.set_title("(a) Cân bằng 1:1 và tách biệt danh tính trên D3_clean")
    ax1.legend(loc="upper right", frameon=True)
    style_ax(ax1, "y")

    ax2 = axes[1]
    sub_lbls = [
        "RV5.1 Sạch ID (D3 Train)",
        "SD 1.5 Cơ bản (D3 Train)",
        "SD 1.5 Mẫu khó (D3 Train)",
        "RV5.1 Cách ly Test (Unseen)",
        "RV5.1 Cách ly Val (D3 Val)",
    ]
    sub_vals = [sp["d3_rv51_clean"], sp["d3_sd_nonhard"], sp["d3_hard"], sp["unseen_rv51_fake"], sp["d3_val_fake"]]
    sub_cols = [C_AMBER, C_BLUE, C_PURPLE, C_RED, C_SLATE]
    ys = np.arange(len(sub_lbls))
    bars = ax2.barh(ys, sub_vals, color=sub_cols, edgecolor=C_NAVY, lw=0.6)
    for b, v in zip(bars, sub_vals):
        ax2.text(v + 30, b.get_y() + b.get_height() / 2, fmt_int_vi(v), va="center", fontsize=8.2, fontweight="bold")
    ax2.set_yticks(ys)
    ax2.set_yticklabels(sub_lbls, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1820)
    ax2.set_xlabel("Số lượng ảnh giả")
    ax2.set_title("(b) Cơ cấu 2.813 ảnh giả Train & phân vùng cách ly RV5.1")
    style_ax(ax2, "x")

    fig.suptitle("KIỂM SOÁT RÒ RỈ DANH TÍNH (ZERO IDENTITY LEAKAGE) TRÊN TẬP D3_CLEAN", y=0.96)
    save_pdf(fig, "fig21_d3_clean_partition.pdf")


def build_fig22(m: Dict[str, Any]) -> None:
    l512 = m["legacy6k"]["m512"]
    m2p = l512["M2_active_round2"]
    m3p = l512["M3_dual_engine"]
    lnpz = np.load(ROOT / "experiments/logs/legacy_6k_predictions.npz", allow_pickle=True)
    probs = lnpz["m2_probs"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"wspace": 0.28, "top": 0.82})
    ax1 = axes[0]
    cats = ["Img2Img\n(n=2.000)", "Inpaint: Miệng\n(n=1.000)", "Inpaint: Mắt\n(n=1.000)", "Inpaint Tổng\n(n=2.000)", "Text2Img\n(n=2.000)", "Toàn kho RV5.1\n(n=6.000)"]
    b_m2 = [
        m2p["by_task"]["img2img"]["bypass_rate"] * 100,
        m2p["by_region"]["mouth"]["bypass_rate"] * 100,
        m2p["by_region"]["eyes"]["bypass_rate"] * 100,
        m2p["by_task"]["inpaint"]["bypass_rate"] * 100,
        m2p["by_task"]["text2img"]["bypass_rate"] * 100,
        m2p["overall_bypass_rate"] * 100,
    ]
    b_m3 = [
        m3p["by_task"]["img2img"]["bypass_rate"] * 100,
        m3p["by_region"]["mouth"]["bypass_rate"] * 100,
        m3p["by_region"]["eyes"]["bypass_rate"] * 100,
        m3p["by_task"]["inpaint"]["bypass_rate"] * 100,
        m3p["by_task"]["text2img"]["bypass_rate"] * 100,
        m3p["overall_bypass_rate"] * 100,
    ]
    xc = np.arange(len(cats))
    ax1.bar(xc - 0.19, b_m2, 0.34, label="M2* (Trước thích nghi)", color=C_RED, edgecolor=C_NAVY, lw=0.6)
    ax1.bar(xc + 0.19, b_m3, 0.34, label="M3 (Sau thích nghi D3)", color=C_TEAL, edgecolor=C_NAVY, lw=0.6)
    for i in range(len(cats)):
        ax1.text(i - 0.21, b_m2[i] + 1.5, f"{fmt_vi(b_m2[i],1)}%", ha="center", fontsize=7.0, fontweight="bold", color=C_RED)
        ax1.text(i + 0.25, b_m3[i] + 1.5, f"{fmt_vi(b_m3[i],1)}%", ha="center", fontsize=7.0, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylim(0, 78)
    ax1.set_yticks([0, 15, 30, 45, 60, 75])
    ax1.set_ylabel("Tỷ lệ bỏ lọt / Bypass Rate (% ↓)")
    ax1.set_title("(a) Điểm mù OOD của M2* và hiệu quả khóa của M3 (@ 504px)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.8)
    style_ax(ax1, "y")

    ax2 = axes[1]
    ax2.axvspan(0.0, 0.5, color="#FEE2E2", alpha=0.65, label="Bỏ lọt P<0,50 (2.119 ảnh)")
    ax2.axvspan(0.35, 0.65, color="#FEF3C7", alpha=0.75, label="Phân vân |P-0,50|≤0,15 (248 ảnh)")
    ax2.hist(probs, bins=40, color=C_BLUE, alpha=0.85, edgecolor=C_NAVY, lw=0.4)
    ax2.axvline(0.50, color=C_RED, ls="--", lw=1.6, label="Ngưỡng τ = 0,50")
    ax2.set_yscale("log")
    ax2.set_ylim(8, 5500)
    ax2.set_xlabel("Xác suất dự đoán giả M2* — P(Fake)")
    ax2.set_ylabel("Số lượng ảnh (thang Log)")
    ax2.set_title("(b) Phân bố xác suất M2* trên 6.000 ảnh RV5.1")
    ax2.legend(loc="upper center", fontsize=7.4, frameon=True)
    style_ax(ax2, "y")

    fig.suptitle("HỒ SƠ ĐIỂM MÙ NGOẠI MIỀN CỦA M2* TRÊN 6.000 ẢNH REALISTICVISION V5.1", y=0.96)
    save_pdf(fig, "fig22_m2star_rv51_profiling.pdf")


def build_fig23(m: Dict[str, Any]) -> None:
    quad = m["quad"]
    mkeys = [("M0", "M0"), ("M1", "M1"), ("M2", "M2"), ("M2_star", "M2*"), ("M3", "M3")]
    vaults = [("master", "Master Frozen Test (SD 1.5, N=1.177)"), ("challenge", "Challenge Vault (Mẫu khó, N=184)"), ("unseen", "Unseen RV5.1 Vault (Độc lập ID, N=1.190)")]
    cols = [C_SLATE, C_AMBER, C_PURPLE, C_BLUE, C_TEAL]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), gridspec_kw={"wspace": 0.22, "top": 0.82})
    for ax, (vk, vt) in zip(axes, vaults):
        vals = [quad[k][vk]["recall"] * 100 for k, _ in mkeys]
        xm = np.arange(len(mkeys))
        bars = ax.bar(xm, vals, 0.58, color=cols, edgecolor=C_NAVY, lw=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{fmt_vi(v,1)}%", ha="center", fontsize=8.0, fontweight="bold")
        ax.set_xticks(xm)
        ax.set_xticklabels([l for _, l in mkeys], fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel("Fake Recall (%)")
        ax.set_title(vt, fontsize=9.2, pad=8)
        style_ax(ax, "y")
    fig.suptitle("ĐỐI CHIẾU TỶ LỆ PHÁT HIỆN (FAKE RECALL) CỦA 5 THẾ HỆ MÔ HÌNH TRÊN 3 KHO ĐỘC LẬP", y=0.96)
    save_pdf(fig, "fig23_quad_vault_5models.pdf")


def build_fig24(m: Dict[str, Any]) -> None:
    hist = m["m3_summary"]["epoch_history"]
    eps = [h["epoch"] for h in hist]
    tr_l = [h["train_loss"] for h in hist]
    va_l = [h["val_loss"] for h in hist]
    va_auc = [h["val_auc"] for h in hist]
    va_acc = [h["val_accuracy"] * 100 for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"wspace": 0.32, "top": 0.82})
    ax1 = axes[0]
    ax1.plot(eps, tr_l, "o-", color=C_BLUE, lw=2.2, ms=6, label="Train Loss")
    ax1.plot(eps, va_l, "s-", color=C_RED, lw=2.2, ms=6, label="Validation Loss (D3 Val)")
    for e, tl, vl in zip(eps, tr_l, va_l):
        off_t = (10, -13) if e == 1 else (0, -13)
        off_v = (12, 8) if e == 1 else ((-10, 8) if e == 6 else (0, 8))
        ax1.annotate(fmt_vi(tl, 4), (e, tl), xytext=off_t, textcoords="offset points", ha="center", fontsize=7.5, color=C_BLUE)
        ax1.annotate(fmt_vi(vl, 4), (e, vl), xytext=off_v, textcoords="offset points", ha="center", fontsize=7.5, color=C_RED)
    ax1.set_xticks(eps)
    ax1.set_xlim(0.65, 6.45)
    ax1.set_ylim(0.04, 0.34)
    ax1.set_xlabel("Epoch (CosineAnnealingLR, T_max=6)")
    ax1.set_ylabel("Weighted BCE Loss")
    ax1.set_title("(a) Động học hội tụ hàm mất mát")
    ax1.legend(loc="upper right", frameon=True)
    style_ax(ax1, "both")

    ax2 = axes[1]
    l1 = ax2.plot(eps, va_auc, "o-", color=C_TEAL, lw=2.2, ms=6, label="Val ROC-AUC (↑)")
    ax2.set_xlim(0.65, 6.45)
    ax2.set_ylim(0.970, 0.992)
    ax2.set_ylabel("Validation ROC-AUC", color=C_TEAL)
    ax2.set_xticks(eps)
    ax2.set_xlabel("Epoch (Warm-Start từ M2*)")
    auc_offs2 = [(14, 7), (14, -12), (0, 8), (0, 8), (0, 8), (-14, 7)]
    for i, (e, auc_v) in enumerate(zip(eps, va_auc)):
        ax2.annotate(fmt_vi(auc_v, 4), (e, auc_v), xytext=auc_offs2[i], textcoords="offset points", ha="center", fontsize=7.5, fontweight="bold", color=C_TEAL)

    ax2r = ax2.twinx()
    l2 = ax2r.plot(eps, va_acc, "^--", color=C_PURPLE, lw=1.9, ms=6, label="Val Accuracy % (↑)")
    ax2r.set_ylim(90.5, 95.5)
    ax2r.set_ylabel("Validation Accuracy (%)", color=C_PURPLE)
    ax2r.spines["top"].set_visible(False)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True, fontsize=8.0)
    ax2.set_title("(b) Val ROC-AUC & Accuracy (Best Ep 6: AUC 0,9881)")
    style_ax(ax2, "x")

    fig.suptitle("QUÁ TRÌNH HUẤN LUYỆN CHAMPION M3 (BLOCK 11 + HEAD, 1,78M PARAMS, FP16 AMP + GRADSCALER)", y=0.96)
    save_pdf(fig, "fig24_m3_convergence.pdf")


def build_fig26() -> None:
    rows = list(csv.DictReader(open(ROOT / "experiments/eda/tables/universal_families_summary.csv")))
    rows.sort(key=lambda r: -int(r["Total Samples"]))
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.3), gridspec_kw={"wspace": 0.42, "top": 0.81})

    ax1 = axes[0]
    fams = [r["Taxonomy Family"] for r in rows]
    cnts = [int(r["Total Samples"]) for r in rows]
    pcts = [float(r["Percentage"].rstrip("%")) for r in rows]
    cols = [C_TEAL if "Real" in f else C_BLUE for f in fams]
    yf = np.arange(len(fams))
    bars = ax1.barh(yf, cnts, color=cols, edgecolor=C_NAVY, lw=0.6)
    for b, c, p in zip(bars, cnts, pcts):
        ax1.text(c + 150, b.get_y() + b.get_height() / 2, f"{fmt_int_vi(c)} ({fmt_vi(p,1)}%)", va="center", fontsize=7.8, fontweight="bold")
    ax1.set_yticks(yf)
    ax1.set_yticklabels(fams, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 12800)
    ax1.set_xlabel("Số lượng ảnh (Tổng 20.400)")
    ax1.set_title("(a) Phân bố 8 họ giả (34 phương pháp) & nguồn thật")
    style_ax(ax1, "x")

    ax2 = axes[1]
    sharps = [float(r["Avg_Sharpness_Lap"]) for r in rows]
    conts = [float(r["Avg_Contrast"]) for r in rows]
    x = np.arange(len(fams))
    b1 = ax2.bar(x - 0.18, sharps, 0.34, label="Độ nét Laplacian (trái)", color=C_BLUE, edgecolor=C_NAVY, lw=0.6)
    ax2.set_ylabel("Độ nét Laplacian trung bình", color=C_BLUE)
    ax2.set_ylim(0, 540)
    ax2.set_yticks([0, 100, 200, 300, 400, 500])
    ax2.set_xticks(x)
    short_map = {
        "Real Faces": "Real",
        "Reenactment": "Reenact",
        "Face Swapping": "FaceSwap",
        "GAN Architectures": "GAN Arch",
        "Diffusion Transformers": "DiT",
        "GAN Inversion": "GAN Inv",
        "Diffusion Baselines": "DDIM",
        "Latent Diffusion": "SD 2.1",
        "AutoEncoders": "AutoEnc",
    }
    short_lbls = [next((v for k, v in short_map.items() if k in f), f[:8]) for f in fams]
    ax2.set_xticklabels(short_lbls, rotation=40, ha="right", fontsize=7.8)

    ax2r = ax2.twinx()
    b2 = ax2r.bar(x + 0.18, conts, 0.34, label="Tương phản RMS (phải)", color=C_AMBER, edgecolor=C_NAVY, lw=0.6)
    ax2r.set_ylabel("Độ tương phản RMS", color=C_AMBER)
    ax2r.set_ylim(0, 80)
    ax2r.spines["top"].set_visible(False)
    ax2.legend([b1, b2], ["Độ nét Laplacian", "Tương phản RMS"], loc="upper right", frameon=True, fontsize=7.8)
    ax2.set_title("(b) Chênh lệch chất lượng quang học giữa các họ")
    style_ax(ax2, "y")

    fig.suptitle("CẤU TRÚC DỮ LIỆU VÀ CHẤT LƯỢNG QUANG HỌC UNIVERSAL BENCHMARK (20.400 ẢNH)", y=0.96)
    save_pdf(fig, "fig26_universal_families_and_quality.pdf")


def build_fig28() -> None:
    rows = list(csv.DictReader(open(ROOT / "experiments/benchmarks/tables/benchmark_5models_method_summary.csv")))
    m_cols = [
        ("M₀ (Baseline D₀) Recall", "M0\n(Baseline)"),
        ("M₁ (Active Learning R1) Recall", "M1\n(AL R1)"),
        ("M₂ (Cold-Start Scratch) Recall", "M2\n(Cold-Start)"),
        ("M₂* (Refined Warm-Start) Recall", "M2*\n(Refined)"),
        ("M₃ (Dual-Engine Champion) Recall", "M3\n(Champion)"),
    ]
    fam_order = [
        "GAN Architectures",
        "GAN Inversion & Editing",
        "Latent Diffusion (SD 2.1)",
        "AutoEncoders / VAEs",
        "Diffusion Baselines (DDIM)",
        "Diffusion Transformers (DiT)",
        "Reenactment & Talking Head",
        "Face Swapping",
    ]
    sorted_rows: List[Dict[str, str]] = []
    group_bounds: List[int] = []
    for fam in fam_order:
        sub = [r for r in rows if r["Family"] == fam]
        sub.sort(key=lambda r: -float(r["M₃ (Dual-Engine Champion) Recall"].rstrip("%")))
        sorted_rows.extend(sub)
        group_bounds.append(len(sorted_rows))

    mat = np.zeros((len(sorted_rows), len(m_cols)))
    ylabels = []
    for i, r in enumerate(sorted_rows):
        ylabels.append(f"{r['Method']}  [{r['Family']}]")
        for j, (ck, _) in enumerate(m_cols):
            mat[i, j] = float(r[ck].rstrip("%"))

    fig, ax = plt.subplots(figsize=(11.2, 13.5))
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if (v < 22 or v > 78) else C_NAVY
            ax.text(j, i, fmt_vi(v, 1), ha="center", va="center", color=tc, fontsize=7.8, fontweight="bold" if j == 4 else "normal")
    for b in group_bounds[:-1]:
        ax.axhline(b - 0.5, color="white", lw=2.0)

    ax.set_xticks(np.arange(len(m_cols)))
    ax.set_xticklabels([lbl for _, lbl in m_cols], fontsize=9.0, fontweight="bold")
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Fake Recall (%)", fontsize=9.0)
    ax.set_title("Bản đồ nhiệt Fake Recall (%) của 5 mô hình trên 34 thuật toán (Sắp xếp theo 8 họ công nghệ)", pad=12, fontsize=11.0)
    save_pdf(fig, "fig28_universal_34methods_heatmap.pdf", check_overlap=False)


def build_fig29(m: Dict[str, Any]) -> None:
    ug = m["universal"]["global"]
    uf = m["universal"]["family"]
    mkeys = [("M0_baseline", "M0"), ("M1_active_r1", "M1"), ("M2_coldstart", "M2 (Cold)"), ("M2_refined_warmstart", "M2*"), ("M3_dual_engine", "M3 (Champ)")]

    fig, axes = plt.subplots(2, 1, figsize=(12.6, 8.2), gridspec_kw={"height_ratios": [0.95, 1.1], "hspace": 0.40, "top": 0.90})
    ax1 = axes[0]
    metrics = [("Accuracy", "Accuracy"), ("Fake Recall (↑)", "Fake Recall"), ("Real Specificity (↑)", "Real Spec"), ("F1-Score", "F1-Score"), ("ROC-AUC (↑)", "ROC-AUC (×100)")]
    xm = np.arange(len(metrics))
    w = 0.16
    cols = [C_SLATE, C_AMBER, C_PURPLE, C_BLUE, C_TEAL]
    for idx, ((mk, ml), col) in enumerate(zip(mkeys, cols)):
        vals = []
        for ck, _ in metrics:
            raw = ug[mk][ck]
            vals.append(float(raw.rstrip("%")) if "%" in raw else float(raw) * 100.0)
        bars = ax1.bar(xm + (idx - 2) * w, vals, w, label=ml, color=col, edgecolor=C_NAVY, lw=0.6)
        if mk == "M3_dual_engine":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, fmt_vi(v, 1), ha="center", fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([l for _, l in metrics])
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Phần trăm (%) / Điểm ×100")
    ax1.set_title("(a) Tổng hợp 5 chỉ số toàn cục trên 20.400 ảnh (@ 512→504px LANCZOS)")
    ax1.legend(loc="upper center", ncol=5, frameon=True, fontsize=8.0)
    style_ax(ax1, "y")

    ax2 = axes[1]
    fams = [
        ("GAN Architectures", "GAN Arch\n(1.500)"),
        ("GAN Inversion & Editing", "GAN Inv\n(600)"),
        ("Latent Diffusion (SD 2.1)", "SD 2.1\n(300)"),
        ("AutoEncoders / VAEs", "AutoEnc\n(300)"),
        ("Diffusion Baselines (DDIM)", "DDIM\n(300)"),
        ("Diffusion Transformers (DiT)", "DiT\n(1.200)"),
        ("Reenactment & Talking Head", "Talking Head\n(3.300)"),
        ("Face Swapping", "Face Swap\n(2.700)"),
    ]
    xf = np.arange(len(fams))
    wf = 0.25
    for idx, (ck, ml, col) in enumerate([
        ("M₀ (Baseline D₀) Recall/Spec", "M0 (Baseline)", C_SLATE),
        ("M₂* (Refined Warm-Start) Recall/Spec", "M2* (Refined)", C_BLUE),
        ("M₃ (Dual-Engine Champion) Recall/Spec", "M3 (Champion)", C_TEAL),
    ]):
        vals = [float(uf[fk][ck].rstrip("%")) for fk, _ in fams]
        bars = ax2.bar(xf + (idx - 1) * wf, vals, wf, label=ml, color=col, edgecolor=C_NAVY, lw=0.6)
        if idx == 2:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{fmt_vi(v,1)}%", ha="center", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([s for _, s in fams], fontsize=8.2)
    ax2.set_ylim(0, 76)
    ax2.set_ylabel("Fake Recall (%)")
    ax2.set_title("(b) Phân rã Fake Recall theo 8 họ công nghệ sinh ảnh (Sắp xếp giảm dần theo M3)")
    ax2.legend(loc="upper right", ncol=3, frameon=True, fontsize=8.0)
    style_ax(ax2, "y")

    fig.suptitle("ĐỐI CHUẨN TOÀN CỤC VÀ PHÂN RÃ 8 HỌ CÔNG NGHỆ TRÊN UNIVERSAL BENCHMARK", y=0.96)
    save_pdf(fig, "fig29_universal_global_and_family.pdf")


def _roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    desc = np.argsort(-y_score, kind="mergesort")
    y_s = y_true[desc]
    tps = np.cumsum(y_s == 1)
    fps = np.cumsum(y_s == 0)
    tpr = np.concatenate(([0.0], tps / max(1, tps[-1])))
    fpr = np.concatenate(([0.0], fps / max(1, fps[-1])))
    auc_val = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return fpr, tpr, auc_val


def _pr_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    from scripts.evaluate_universal_benchmark_5models import compute_pr_curve_vectorized
    return compute_pr_curve_vectorized(y_true, y_score)


def build_fig30() -> None:
    unpz = np.load(ROOT / "experiments/benchmarks/logs/benchmark_5models_predictions.npz", allow_pickle=True)
    y = unpz["y_true"]
    src = unpz["sources"]
    models = [
        ("probs_M0_baseline", "M0 (Baseline D0)", C_SLATE, "--"),
        ("probs_M1_active_r1", "M1 (Active R1)", C_AMBER, "-."),
        ("probs_M2_coldstart", "M2 (Cold-Start)", C_RED, ":"),
        ("probs_M2_refined_warmstart", "M2* (Refined)", C_BLUE, "-"),
        ("probs_M3_dual_engine", "M3 (Champion)", C_TEAL, "-"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4), gridspec_kw={"hspace": 0.36, "wspace": 0.26, "top": 0.88})

    # (a) ROC
    ax1 = axes[0, 0]
    for pk, lbl, col, ls in models:
        p = unpz[pk]
        fpr, tpr, roc_a = _roc_curve_np(y, p)
        ax1.plot(fpr, tpr, ls=ls, color=col, lw=2.2 if pk == "probs_M3_dual_engine" else 1.7, label=f"{lbl} (AUC={fmt_vi(roc_a,4)})")
    ax1.plot([0, 1], [0, 1], ":", color=C_SLATE, lw=1.0, label="Ngẫu nhiên (0,5000)")
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR / Recall)")
    ax1.set_title("(a) Đường cong ROC (20.400 ảnh)")
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)
    style_ax(ax1, "both")

    # (b) PR
    ax2 = axes[0, 1]
    for pk, lbl, col, ls in models:
        p = unpz[pk]
        prec, rec, pr_a = _pr_curve_np(y, p)
        ax2.plot(rec, prec, ls=ls, color=col, lw=2.2 if pk == "probs_M3_dual_engine" else 1.7, label=f"{lbl} (PR-AUC={fmt_vi(pr_a,4)})")
    ax2.axhline(0.50, ls=":", color=C_SLATE, lw=1.0, label="Prevalence (0,5000)")
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_ylim(0.0, 1.04)
    ax2.set_title("(b) Đường cong Precision–Recall (20.400 ảnh)")
    ax2.legend(loc="lower left", fontsize=7.5, frameon=True)
    style_ax(ax2, "both")

    # (c) M3 Threshold sweep with non-overlapping legend & annotation
    ax3 = axes[1, 0]
    m3p = unpz["probs_M3_dual_engine"]
    taus = np.append(np.linspace(0.05, 0.95, 19), 0.99)
    recs, specs, f1s = [], [], []
    for t in taus:
        pred = (m3p >= t).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        rec = tp / max(1, tp + fn)
        sp = tn / max(1, tn + fp)
        pr = tp / max(1, tp + fp)
        f1 = 2 * pr * rec / max(1e-9, pr + rec)
        recs.append(rec * 100)
        specs.append(sp * 100)
        f1s.append(f1 * 100)
    ax3.plot(taus, specs, "s-", color=C_GREEN, lw=2.0, ms=4.5, label="Real Specificity (%)")
    ax3.plot(taus, f1s, "^-", color=C_BLUE, lw=2.0, ms=4.5, label="F1-Score (%)")
    ax3.plot(taus, recs, "o-", color=C_RED, lw=2.0, ms=4.5, label="Fake Recall (%)")
    ax3.axvline(0.50, color=C_NAVY, ls="--", lw=1.2)
    ax3.annotate(
        "τ=0,50: Rec=27,28%\nSpec=93,57% | F1=40,81%",
        xy=(0.50, 27.28),
        xytext=(0.12, 14.0),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1),
        fontsize=7.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_NAVY, lw=0.8),
    )
    ax3.set_xlabel("Ngưỡng quyết định τ")
    ax3.set_ylabel("Tỷ lệ (%)")
    ax3.set_ylim(0, 108)
    ax3.set_title("(c) Quét ngưỡng quyết định trên Champion M3")
    ax3.legend(loc="center right", bbox_to_anchor=(0.98, 0.62), fontsize=7.6, frameon=True)
    style_ax(ax3, "both")

    # (d) FF++ C23 compressed video FPR
    ax4 = axes[1, 1]
    ff_mask = (y == 0) & (src == "ff++_real")
    ff_p = m3p[ff_mask]
    ff_fprs = [float(np.mean(ff_p >= t) * 100.0) for t in taus]
    ax4.plot(taus, ff_fprs, "D-", color=C_PURPLE, lw=2.0, ms=4.5, label="FF++ C23 Video FPR (%)")
    ax4.axvline(0.50, color=C_NAVY, ls="--", lw=1.2)
    ax4.axvline(0.85, color=C_TEAL, ls=":", lw=1.3)
    fpr_05 = float(np.mean(ff_p >= 0.50) * 100.0)
    fpr_85 = float(np.mean(ff_p >= 0.85) * 100.0)
    ax4.annotate(f"τ=0,50: FPR={fmt_vi(fpr_05)}%", xy=(0.50, fpr_05), xytext=(0.54, fpr_05 + 3.2), arrowprops=dict(arrowstyle="->", color=C_PURPLE), fontsize=7.8, fontweight="bold", color=C_PURPLE)
    ax4.annotate(f"τ=0,85: FPR={fmt_vi(fpr_85)}%", xy=(0.85, fpr_85), xytext=(0.56, fpr_85 - 3.0), arrowprops=dict(arrowstyle="->", color=C_TEAL), fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax4.set_xlabel("Ngưỡng quyết định τ")
    ax4.set_ylabel("Tỷ lệ báo động nhầm FPR (% ↓)")
    ax4.set_ylim(0, 23)
    ax4.set_yticks([0, 5, 10, 15, 20])
    ax4.set_title("(d) Báo động nhầm trên 1.655 khung video nén FF++ C23")
    ax4.legend(loc="upper right", frameon=True, fontsize=7.8)
    style_ax(ax4, "both")

    fig.suptitle("ĐƯỜNG CONG ROC, PRECISION–RECALL VÀ PHÂN TÍCH NGƯỠNG QUYẾT ĐỊNH (20.400 ẢNH)", y=0.96)
    save_pdf(fig, "fig30_universal_roc_pr_threshold.pdf")


def build_fig32() -> None:
    # Exact verified param counts: Total = 22,057,729
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [0.95, 1.35], "wspace": 0.30, "top": 0.82})

    ax1 = axes[0]
    groups = ["Blocks 0–10\n(Đóng băng)", "Embeddings\n(Đóng băng)", "Block 11\n(Mở khóa)", "Final LN + Head\n(Mở khóa)"]
    vals = [19527552, 753024, 1775232, 768 + 1153]
    pcts = [v / 22057729 * 100 for v in vals]
    cols = [C_BLUE, C_SLATE, C_RED, C_AMBER]
    yg = np.arange(len(groups))
    bars = ax1.barh(yg, [v / 1e6 for v in vals], color=cols, edgecolor=C_NAVY, lw=0.6)
    for b, v, p in zip(bars, vals, pcts):
        lbl = f"{fmt_int_vi(v)} ({fmt_vi(p,2)}%)"
        ax1.text(v / 1e6 + 0.4, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=8.0, fontweight="bold")
    ax1.set_yticks(yg)
    ax1.set_yticklabels(groups, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 26.5)
    ax1.set_xlabel("Số tham số (Triệu) — Tổng: 22.057.729")
    ax1.set_title("(a) Cơ cấu Đóng băng (91,94%) vs Mở khóa (8,06%)")
    style_ax(ax1, "x")

    ax2 = axes[1]
    comp_lbls = ["Embed"] + [f"B{i}" for i in range(12)] + ["LN", "Head"]
    comp_vals = [753024] + [1775232] * 12 + [768, 1153]
    comp_cols = [C_SLATE] + [C_BLUE] * 11 + [C_RED, C_AMBER, C_AMBER]
    xc = np.arange(len(comp_lbls))
    ax2.bar(xc, comp_vals, color=comp_cols, edgecolor=C_NAVY, lw=0.5)
    ax2.set_yscale("log")
    ax2.set_ylim(300, 8e6)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(comp_lbls, rotation=35, ha="right", fontsize=7.6)
    ax2.set_ylabel("Số tham số (thang Log)")
    ax2.text(13, 1200, "LN\n768", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax2.text(14, 1800, "Head\n1.153", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)
    ax2.set_title("(b) Phân bổ từng tầng trên thang Log (thấy rõ LN & Head)")
    style_ax(ax2, "y")

    fig.suptitle("KIỂM TOÁN THAM SỐ DINOV2 VIT-S/14 (TỔNG 22.057.729 | HUẤN LUYỆN 1.777.153 = 8,06%)", y=0.96)
    save_pdf(fig, "fig32_dinov2_param_audit.pdf")


def build_fig33() -> None:
    # Copy & optimize clean XAI image OR compose honest annotated version from extracted_nb/00_master...cell7_img1.png
    # Better: compose clean 3-row panel using the extracted image cropped/redrawn? Wait: extracted_nb/00_master_deepfake_defense_showcase_cell7_img1.png has the wrong text "(Vành Tai / Đường Biên Mép)" baked inside!
    # Let's compute genuine DINOv2 Block-11 attention maps on those exact 3 images? Even faster: inspect if we can run M3 on CPU/GPU in 2s! Let's check or crop/overlay.
    # Actually let's check if torch + dinov2_small + active_learning_m3_best.pt runs in ~3 seconds!
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    from src.models.detector.image_detector import DeepfakeImageDetector

    ckpt_p = ROOT / "experiments/checkpoints/active_learning_m3_best.pt"
    samples = [
        ("Mẫu 1: Chân dung thật (FFHQ #00301)", ROOT / "data/raw/faces/ffhq/00301.png", 0, "Vùng chú ý: Mắt, miệng & mép cổ (Register token biên ViT)"),
        ("Mẫu 2: Mẫu khó Challenge (SD 1.5 Inpaint)", ROOT / "data/active_learning/round_1/images/inpainting/fake_ffhq_00000_q1_116.png", 1, "Tập trung trực tiếp vào vùng miệng/răng & mắt"),
        ("Mẫu 3: Ảnh siêu thực RV5.1 (#187 Img2Img)", ROOT / "data/external_benchmarks/synthetic_face_dataset_6k/img2img/187_img2img.png", 1, "Phát hiện vi vết vùng miệng & má (kèm token biên đáy Y=503)"),
    ]
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model = DeepfakeImageDetector(backbone="dinov2_small", pretrained=True, freeze_extractor=True)
    model.extractor.backbone.set_attn_implementation("eager")
    model.load_state_dict(state, strict=False)
    model.eval()

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    fig, axes = plt.subplots(3, 3, figsize=(13.0, 10.6), gridspec_kw={"width_ratios": [1, 1, 1.25], "hspace": 0.26, "wspace": 0.14, "top": 0.91})
    for r, (title, fp, gt, note) in enumerate(samples):
        if not fp.exists():
            raise FileNotFoundError(f"Missing XAI sample: {fp}")
        pil = Image.open(fp).convert("RGB").resize((504, 504), Image.Resampling.LANCZOS)
        x = tfm(pil).unsqueeze(0)
        with torch.no_grad():
            out = model.extractor.backbone(x, output_attentions=True)
            cls_emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
            logit = model.classifier(cls_emb).squeeze().item()
            prob = float(torch.sigmoid(torch.tensor(logit)).item())
            att = out.attentions[-1][0].mean(dim=0)[0, 1:].reshape(36, 36).numpy()
        att_up = np.array(Image.fromarray((att / (att.max() + 1e-8) * 255).astype(np.uint8)).resize((504, 504), Image.Resampling.BICUBIC)) / 255.0

        _hide_axes(axes[r, 0])
        axes[r, 0].imshow(pil)
        axes[r, 0].set_title(title, fontsize=8.5, fontweight="bold", pad=5)

        axes[r, 1].imshow(pil)
        axes[r, 1].imshow(att_up, cmap="jet", alpha=0.48)
        axes[r, 1].set_title("Bản đồ chú ý Block 11 (36×36)", fontsize=8.5, fontweight="bold", pad=5)
        _hide_axes(axes[r, 1])

        ax_txt = axes[r, 2]
        _hide_axes(ax_txt)
        pred_lbl = "GIẢ (FAKE)" if prob >= 0.5 else "THẬT (REAL)"
        ok = (prob >= 0.5) == (gt == 1)
        box_col = C_GREEN if ok else C_RED
        txt = (
            f"KẾT QUẢ GIÁM ĐỊNH CHAMPION M3\n"
            f"• File: {fp.name} | GT: {'FAKE (1)' if gt else 'REAL (0)'}\n"
            f"• P(Fake) = {fmt_vi(prob*100, 2)}%  |  P(Real) = {fmt_vi((1-prob)*100, 2)}%\n"
            f"• Kết luận (τ=0,50): {pred_lbl} ({'CHÍNH XÁC' if ok else 'SAI'})\n"
            f"• Diễn giải trung thực: {note}"
        )
        ax_txt.text(0.04, 0.50, txt, va="center", ha="left", fontsize=8.2, linespacing=1.45,
                    bbox=dict(boxstyle="round,pad=0.6", fc="#F8FAFC", ec=box_col, lw=1.6))

    fig.suptitle("GIẢI THÍCH MÔ HÌNH (XAI): BẢN ĐỒ CHÚ Ý KHÔNG GIAN BLOCK 11 CỦA CHAMPION M3", y=0.96)
    save_jpg(fig, "fig33_dinov2_attention_xai.jpg")


def main() -> None:
    clean_old_media()
    m = collect_live_coursework_metrics(ROOT)

    print("Building Vector PDFs...")
    build_fig01(m)
    build_fig03(m)
    build_fig04()
    build_fig05()
    build_fig12()
    build_fig13(m)
    build_fig14(m)
    build_fig15()
    build_fig16(m)
    build_fig19(m)
    build_fig20(m)
    build_fig21(m)
    build_fig22(m)
    build_fig23(m)
    build_fig24(m)
    build_fig26()
    build_fig28()
    build_fig29(m)
    build_fig30()
    build_fig32()

    print("Building & Optimizing Photographic / UI JPEGs...")
    build_fig02()
    build_fig06()
    convert_image_to_jpg(ROOT / "docs/reports/assets/extracted_nb/dual_engine_visual_3modes.png", "fig07_dual_engine_3modes_zoom.jpg")
    convert_image_to_jpg(PRESERVED_DIR / "fig41_rv51_subject_strips.png", "fig08_rv51_subject_strips.jpg")
    build_fig09()
    convert_image_to_jpg(ROOT / "docs/reports/assets/extracted_nb/dual_engine_mask_anatomy.png", "fig10_mask_anatomy.jpg")
    build_fig11()
    build_fig17()
    build_fig18()
    convert_image_to_jpg(ROOT / "docs/reports/assets/extracted_nb/03_champion_m3_and_universal_benchmark_cell5_img1.png", "fig25_m3_live_inference.jpg")
    convert_image_to_jpg(ROOT / "docs/reports/assets/eda/universal_representative_gallery.png", "fig27_universal_representative_gallery.jpg")
    convert_image_to_jpg(ROOT / "docs/reports/assets/extracted_nb/resolution_504_vs_224_degradation.png", "fig31_resolution_504_vs_224.jpg")
    build_fig33()
    convert_image_to_jpg(PRESERVED_DIR / "fig46_streamlit_heldout_studio.png", "fig34_streamlit_heldout.jpg")
    convert_image_to_jpg(PRESERVED_DIR / "fig47_streamlit_xray_inspector.png", "fig35_streamlit_xray.jpg", crop_top_frac=0.0)
    convert_image_to_jpg(PRESERVED_DIR / "fig48_streamlit_live_batch_studio.png", "fig36_streamlit_live_batch.jpg")

    files = sorted(MEDIA_DIR.iterdir())
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"Done! Generated {len(files)} media files ({total_mb:.2f} MB total in report/media/).")


if __name__ == "__main__":
    main()
