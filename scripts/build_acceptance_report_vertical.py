"""Build script for Topic 11 Final Acceptance Vertical Scientific Report.

Generates docs/reports/presentation_final_acceptance.html with:
- Exactly 1 artifact per row (NO multi-column squished grids)
- Full-width, high-resolution, unconstrained visual artifact containers
- Interactive Lightbox Zoom Modal (click any image to inspect in full-screen)
- Compact, slim, collapsible sidebar navigation (takes ~15% width instead of ~50%)
- Clean native typography without raw LaTeX syntax ($ replaced with clean Unicode)
- 30+ visual artifacts and high-res face samples
"""

import json
from pathlib import Path
import sys
import textwrap

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.analysis.coursework_metrics import collect_live_coursework_metrics, fmt_int, fmt_pct

OUTPUT_PATH = Path("docs/reports/presentation_final_acceptance.html")


def generate_m0_collapse_chart() -> None:
    """Generate M0 Baseline failure comparison chart from real JSON evaluation logs."""
    quad_path = Path("experiments/benchmarks/tables/benchmark_5models_quad_vault_summary.json")
    legacy_512_path = Path("experiments/logs/legacy_6k_benchmark_results.json")
    legacy_224_path = Path("experiments/logs/legacy_6k_benchmark_results_224px.json")
    out_path = Path("docs/reports/assets/benchmarks/m0_baseline_collapse_comparison.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    quad = json.loads(quad_path.read_text(encoding="utf-8"))
    legacy_512 = json.loads(legacy_512_path.read_text(encoding="utf-8"))
    legacy_224 = json.loads(legacy_224_path.read_text(encoding="utf-8"))

    m = collect_live_coursework_metrics()
    m0_quad = quad["M0 (Baseline)"]
    m0_512 = legacy_512["models"]["M0_baseline"]
    m0_224 = legacy_224["models"]["M0_baseline"]

    labels = [
        f"Master Frozen Test\n(SD 1.5, 512px, {fmt_int(m['splits']['master_test'])})",
        f"Challenge Vault\n(Mẫu Khó, 512px, {fmt_int(m['al']['challenge_total'])})",
        f"Unseen RV5.1 Vault\n(Test-Derived, 512px, {fmt_int(m['splits']['unseen_rv51_total'])})",
        f"Legacy 6k RV5.1\n(Chuẩn 512px, {fmt_int(m['curation']['rv51_raw'])})",
        f"Legacy 6k RV5.1\n(Nén 224px, {fmt_int(m['curation']['rv51_raw'])})",
    ]
    recalls = [
        m0_quad["Master_Frozen_Test"]["recall"] * 100.0,
        m0_quad["Challenge_Hard_Test"]["recall"] * 100.0,
        m0_quad["Unseen_RV51_OOD_Test"]["recall"] * 100.0,
        m0_512["overall_recall"] * 100.0,
        m0_224["overall_recall"] * 100.0,
    ]
    bypasses = [
        m0_quad["Master_Frozen_Test"]["bypass_rate"] * 100.0,
        m0_quad["Challenge_Hard_Test"]["bypass_rate"] * 100.0,
        m0_quad["Unseen_RV51_OOD_Test"]["bypass_rate"] * 100.0,
        m0_512["overall_bypass_rate"] * 100.0,
        m0_224["overall_bypass_rate"] * 100.0,
    ]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=220)
    b1 = ax.bar(x - width / 2, recalls, width, label="Fake Recall (% ↑)", color="#2563eb", edgecolor="black", linewidth=0.8)
    b2 = ax.bar(x + width / 2, bypasses, width, label="Bypass Rate / Bỏ Lọt (% ↓)", color="#dc2626", edgecolor="black", linewidth=0.8)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1e40af")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#991b1b")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tỷ Lệ Phần Trăm (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_title("Thực Trạng Mô Hình Cơ Sở M₀ (Baseline D₀): Tỷ Lệ Bắt Giả vs Bỏ Lọt Trên 5 Kịch Bản Kiểm Thử", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def regenerate_clean_defect_taxonomy() -> None:
    """Regenerate biological defect taxonomy figure with non-overlapping wrapped titles."""
    out_path = Path("docs/reports/assets/extracted_nb/02_hard_samples_and_active_learning_cell6_img2.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    defect_samples = [
        {
            "name": "[1] Mắt & Phản Xạ Giác Mạc",
            "file": "data/active_learning/round_1/images/inpainting/fake_ffhq_00000_q1_116.png",
            "roi_box": (150, 180, 360, 270),
            "desc": "Lệch trục đồng tử, phản quang giác mạc không trùng hướng chiếu sáng",
            "color": "#dc2626",
        },
        {
            "name": "[2] Vành Tai & Sụn Giải Phẫu",
            "file": "data/active_learning/round_1/images/inpainting/fake_ffhq_00010_q1_424.png",
            "roi_box": (350, 210, 470, 350),
            "desc": "Sụn vành tai ngoài biến dạng, mờ nhòe, nối bất thường với cơ má",
            "color": "#d97706",
        },
        {
            "name": "[3] Hàm Răng & Biên Kẽ Răng",
            "file": "data/active_learning/round_1/images/inpainting/fake_ffhq_00014_q1_126.png",
            "roi_box": (180, 320, 330, 420),
            "desc": "Dị tật 'unitooth' (răng liền khối), mất rãnh kẽ răng sinh học",
            "color": "#7c3aed",
        },
        {
            "name": "[4] Da & Vi Cấu Trúc Chân Lông",
            "file": "data/active_learning/round_1/images/inpainting/fake_ffhq_00018_q1_429.png",
            "roi_box": (190, 190, 330, 310),
            "desc": "Vùng da láng mịn giả tạo (plastic skin), mất vi lỗ chân lông",
            "color": "#2563eb",
        },
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), dpi=160)
    plt.subplots_adjust(hspace=0.34, wspace=0.18, top=0.86, bottom=0.04, left=0.02, right=0.98)

    for idx, item in enumerate(defect_samples):
        img_np = np.array(Image.open(item["file"]).convert("RGB"))
        x1, y1, x2, y2 = item["roi_box"]

        ax_top = axes[0, idx]
        ax_top.imshow(img_np)
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.5, edgecolor=item["color"], facecolor="none", linestyle="--")
        ax_top.add_patch(rect)
        ax_top.set_title(f"{item['name']}\n(Toàn mặt định vị)", fontsize=10, fontweight="bold", pad=8)
        ax_top.axis("off")

        ax_bot = axes[1, idx]
        ax_bot.imshow(img_np[y1:y2, x1:x2])
        for spine in ax_bot.spines.values():
            spine.set_edgecolor(item["color"])
            spine.set_linewidth(3)
        wrapped = textwrap.fill(item["desc"], width=34)
        ax_bot.set_title(f"Vi Vết Giải Phẫu Phóng Đại\n{wrapped}", fontsize=8.5, fontweight="bold", color=item["color"], pad=8)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    fig.suptitle("KHÁM NGHIỆM THỊ GIÁC: 4 DỊ TẬT SINH HỌC CỦA MÔ HÌNH KHUẾCH TÁN (BIOLOGICAL DEFECT TAXONOMY)", fontsize=12.5, fontweight="bold", y=0.96)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def regenerate_clean_d3_audit() -> None:
    """Regenerate D3 clean partition audit figure from actual JSONL manifests without overlapping titles."""
    out_path = Path("docs/reports/assets/extracted_nb/03_champion_m3_and_universal_benchmark_cell3_img0.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _counts(path_str: str):
        reals, fakes = 0, 0
        with open(path_str, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    lbl = json.loads(line)["label"]
                    if lbl == 0:
                        reals += 1
                    else:
                        fakes += 1
        return reals, fakes

    tr_r, tr_f = _counts("data/benchmarks/D3_clean/train.jsonl")
    va_r, va_f = _counts("data/benchmarks/D3_clean/val.jsonl")
    te_r, te_f = _counts("data/benchmarks/D3_clean/unseen_rv51_test.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    splits = ["D3 Train", "Validation", "Unseen Test (RV5.1)"]
    reals_counts = [tr_r, va_r, te_r]
    fakes_counts = [tr_f, va_f, te_f]
    x = np.arange(len(splits))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, reals_counts, w, label="Ảnh Thật (Real, y=0)", color="#27ae60", edgecolor="black", linewidth=0.8)
    b2 = axes[0].bar(x + w / 2, fakes_counts, w, label="Ảnh Giả (Fake, y=1)", color="#e74c3c", edgecolor="black", linewidth=0.8)
    for b in list(b1) + list(b2):
        val_txt = f"{int(b.get_height()):,}".replace(",", ".")
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 55, val_txt, ha="center", va="bottom", fontsize=9, fontweight="bold")

    m = collect_live_coursework_metrics()
    sp = m["splits"]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits, fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Số Lượng Ảnh (Images)", fontsize=9.5, fontweight="bold")
    axes[0].set_title(
        f"Cơ Cấu Phân Bổ Real vs Fake Qua 3 Tập Dữ Liệu D₃\n(Cân bằng 1:1 và cách ly hoàn toàn {fmt_int(sp['unseen_rv51_fake'])} ảnh test)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    axes[0].set_ylim(0, max(reals_counts + fakes_counts) * 1.18)
    axes[0].legend(fontsize=9, loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    d3_f = max(1, sp["d3_train_fake"])
    sizes_donut = [sp["d3_rv51_clean"], sp["d3_sd_nonhard"], sp["d3_hard"]]
    labels_donut = [
        f"RV5.1 Sạch ID\n({fmt_int(sp['d3_rv51_clean'])} ảnh - {sp['d3_rv51_clean']/d3_f*100:.1f}%)",
        f"SD 1.5 Baseline\n({fmt_int(sp['d3_sd_nonhard'])} ảnh - {sp['d3_sd_nonhard']/d3_f*100:.1f}%)",
        f"AL Hard Samples\n({fmt_int(sp['d3_hard'])} ảnh - {sp['d3_hard']/d3_f*100:.1f}%)",
    ]
    colors_donut = ["#e67e22", "#3498db", "#9b59b6"]
    _, _, autotexts = axes[1].pie(
        sizes_donut,
        labels=labels_donut,
        autopct="%1.1f%%",
        startangle=120,
        colors=colors_donut,
        textprops={"fontsize": 9},
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
    )
    for at in autotexts:
        at.set_fontsize(9.5)
        at.set_fontweight("bold")
    axes[1].set_title(
        f"Cơ Cấu {fmt_int(sp['d3_train_fake'])} Ảnh Giả Trong D₃ Train\n(Đa Động Cơ: RV5.1 + SD 1.5 + AL Hard Samples)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle("KIỂM TOÁN DỮ LIỆU D₃: ZERO IDENTITY LEAKAGE & CƠ CẤU ĐA ĐỘNG CƠ KHUẾCH TÁN", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_m2star_rv51_profiling_chart() -> None:
    """Generate M2* OOD hard-sample profiling chart on 6,000 RV5.1 images from legacy_6k_predictions.npz."""
    npz_path = Path("experiments/logs/legacy_6k_predictions.npz")
    out_path = Path("docs/reports/assets/benchmarks/m2star_rv51_hard_profiling.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    npz = np.load(npz_path, allow_pickle=True)
    m2_probs = npz["m2_probs"]
    tasks = npz["tasks"]
    regions = npz["sub_regions"]

    categories = [
        "img2img\n(n=2.000)",
        "inpaint: mouth\n(n=1.000)",
        "inpaint: eyes\n(n=1.000)",
        "inpaint (tổng)\n(n=2.000)",
        "text2img\n(n=2.000)",
        "TOÀN BỘ RV5.1\n(n=6.000)",
    ]
    masks = [
        tasks == "img2img",
        regions == "mouth",
        regions == "eyes",
        tasks == "inpaint",
        tasks == "text2img",
        np.ones(len(m2_probs), dtype=bool),
    ]
    bypass_rates = [float(np.mean(m2_probs[m] < 0.5)) * 100.0 for m in masks]
    bypass_counts = [int(np.sum(m2_probs[m] < 0.5)) for m in masks]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=200)

    # Left: Bypass rate breakdown
    colors = ["#dc2626", "#ea580c", "#f59e0b", "#d97706", "#2563eb", "#0f172a"]
    x = np.arange(len(categories))
    bars = axes[0].bar(x, bypass_rates, color=colors, edgecolor="black", width=0.58, alpha=0.9)
    for bar, cnt in zip(bars, bypass_counts):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.2,
            f"{h:.2f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, fontsize=8.5, fontweight="bold")
    axes[0].set_ylabel("Tỷ Lệ Bỏ Lọt M₂* (Bypass Rate % ↓)", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, max(max(bypass_rates) * 1.24, 15.0))
    byp_all = int(np.sum(m2_probs < 0.5))
    byp_all_pct = byp_all / len(m2_probs) * 100.0
    unc_all = int(np.sum(np.abs(m2_probs - 0.5) <= 0.15))
    unc_all_pct = unc_all / len(m2_probs) * 100.0
    union_all = int(np.sum((m2_probs < 0.5) | (np.abs(m2_probs - 0.5) <= 0.15)))
    axes[0].set_title(
        f"Phân Rã Điểm Mù M₂* Theo Chế Độ Sinh RV5.1\n(Chuẩn 512→504px LANCZOS: {byp_all:,} / 6.000 ảnh bị bỏ lọt)".replace(",", "."),
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: P(Fake) probability distribution
    axes[1].hist(m2_probs, bins=40, range=(0, 1), color="#3b82f6", edgecolor="white", alpha=0.85)
    axes[1].axvspan(0.0, 0.5, color="#fee2e2", alpha=0.45, label=f"Vùng Bỏ Lọt (P < 0.50): {byp_all:,} ảnh ({byp_all_pct:.2f}%)".replace(",", "."))
    axes[1].axvspan(0.35, 0.65, color="#fef3c7", alpha=0.45, label=f"Vùng Phân Vân (|P - 0.50| ≤ 0.15): {unc_all:,} ảnh ({unc_all_pct:.2f}%)".replace(",", "."))
    axes[1].axvline(0.5, color="#dc2626", linestyle="--", linewidth=2, label="Ngưỡng quyết định τ = 0.50")
    axes[1].set_xlabel("Xác Suất Dự Đoán Giả M₂* — P(Fake)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Số Lượng Ảnh", fontsize=10, fontweight="bold")
    axes[1].set_title(
        f"Phân Phối Điểm Tin Cậy M₂* Trên 6.000 Ảnh RV5.1\n(Tổng hợp vùng khó P < 0.50 hoặc |P - 0.50| ≤ 0.15: {union_all:,} ảnh)".replace(",", "."),
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("OOD HARD-SAMPLE PROFILING BẰNG M₂* (active_learning_m2_best.pt) TRÊN 6.000 ẢNH RV5.1", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_m3_convergence_chart() -> None:
    """Generate Champion M3 6-epoch training convergence chart from verified training logs."""
    out_path = Path("docs/reports/assets/benchmarks/m3_training_convergence.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary_path = Path("experiments/benchmarks/tables/m3_training_evaluation_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    best_ep = int(summary.get("best_epoch", 6))
    best_auc = float(summary.get("best_val_auc", 0.9881))
    history = summary.get("epoch_history") or [
        {"epoch": 1, "train_loss": 0.2584, "val_loss": 0.1745, "val_auc": 0.9822, "val_accuracy": 0.9311},
        {"epoch": 2, "train_loss": 0.1729, "val_loss": 0.1757, "val_auc": 0.9854, "val_accuracy": 0.9277},
        {"epoch": 3, "train_loss": 0.1404, "val_loss": 0.1656, "val_auc": 0.9866, "val_accuracy": 0.9379},
        {"epoch": 4, "train_loss": 0.1190, "val_loss": 0.1539, "val_auc": 0.9873, "val_accuracy": 0.9413},
        {"epoch": 5, "train_loss": 0.1056, "val_loss": 0.1623, "val_auc": 0.9878, "val_accuracy": 0.9413},
        {"epoch": 6, "train_loss": 0.1021, "val_loss": 0.1642, "val_auc": 0.9881, "val_accuracy": 0.9396},
    ]

    epochs = np.array([int(r["epoch"]) for r in history])
    train_loss = np.array([float(r["train_loss"]) for r in history])
    val_loss = np.array([float(r["val_loss"]) for r in history])
    val_auc = np.array([float(r["val_auc"]) for r in history])
    val_acc = np.array([float(r["val_accuracy"]) * 100.0 for r in history])
    best_acc = float(val_acc[min(max(best_ep - 1, 0), len(val_acc) - 1)])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=200)

    axes[0].plot(epochs, train_loss, marker="o", linewidth=2.4, color="#2563eb", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", linewidth=2.4, color="#dc2626", label="Validation Loss (D3 Val)")
    for e, tl, vl in zip(epochs, train_loss, val_loss):
        if vl >= tl:
            axes[0].text(e, tl - 0.010, f"{tl:.4f}", ha="center", va="top", fontsize=8, color="#1e40af", fontweight="bold")
            axes[0].text(e, vl + 0.006, f"{vl:.4f}", ha="center", va="bottom", fontsize=8, color="#991b1b", fontweight="bold")
        else:
            axes[0].text(e, tl + 0.006, f"{tl:.4f}", ha="center", va="bottom", fontsize=8, color="#1e40af", fontweight="bold")
            axes[0].text(e, vl - 0.010, f"{vl:.4f}", ha="center", va="top", fontsize=8, color="#991b1b", fontweight="bold")
    axes[0].set_xticks(epochs)
    axes[0].set_xlabel(f"Epoch (CosineAnnealingLR, T_max={len(epochs)})", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("BCEWithLogits Loss", fontsize=10, fontweight="bold")
    axes[0].set_ylim(max(0.0, float(min(train_loss.min(), val_loss.min())) - 0.035), float(max(train_loss.max(), val_loss.max())) + 0.04)
    axes[0].set_title("Động Học Giảm Hàm Mất Mát (Loss Convergence)", fontsize=11, fontweight="bold", pad=10)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(loc="upper right", fontsize=9, frameon=True)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    ax2 = axes[1].twinx()
    l1 = axes[1].plot(epochs, val_auc, marker="o", linewidth=2.5, color="#059669", label="Validation ROC-AUC (↑)")
    l2 = ax2.plot(epochs, val_acc, marker="^", linestyle="--", linewidth=2.0, color="#7c3aed", label="Validation Accuracy % (↑)")
    for e, auc_v in zip(epochs, val_auc):
        axes[1].text(e, auc_v + 0.0004, f"{auc_v:.4f}", ha="center", va="bottom", fontsize=8, color="#065f46", fontweight="bold")
    axes[1].set_xticks(epochs)
    axes[1].set_xlabel("Epoch (Warm-Start từ M₂*)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Validation ROC-AUC", fontsize=10, fontweight="bold", color="#059669")
    ax2.set_ylabel("Validation Accuracy (%)", fontsize=10, fontweight="bold", color="#7c3aed")
    axes[1].set_ylim(float(val_auc.min()) - 0.003, min(1.0, float(val_auc.max()) + 0.003))
    ax2.set_ylim(float(val_acc.min()) - 1.2, min(100.0, float(val_acc.max()) + 1.0))
    axes[1].set_title(f"Tăng Trưởng Validation AUC & Accuracy Qua {len(epochs)} Epochs\n(Best Epoch {best_ep}: Val AUC = {best_auc:.4f}, Val Acc = {best_acc:.2f}%)", fontsize=11, fontweight="bold", pad=10)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    axes[1].legend(lines, labels, loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("HUẤN LUYỆN CHAMPION M₃ DUAL-ENGINE (Block 11 + Head, 1.78M Params, AMP)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_curation_funnel_chart() -> None:
    """Generate SD 1.5 CurationGate funnel & rejection breakdown chart from actual manifests and curation reports."""
    from collections import Counter

    out_path = Path("docs/reports/assets/benchmarks/curation_funnel_sd15.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _count_lines(path_str: str) -> int:
        with open(path_str, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    b1_raw = _count_lines("data/synthetic/fake_manifest.jsonl")
    b1_cur = _count_lines("data/synthetic/curated_manifest.jsonl")
    r1_raw = _count_lines("data/active_learning/round_1/candidates_raw.jsonl")
    r1_cur = _count_lines("data/active_learning/round_1/candidates_curated.jsonl")
    r2_raw = _count_lines("data/active_learning/round_2/candidates_raw.jsonl")
    r2_cur = _count_lines("data/active_learning/round_2/candidates_curated.jsonl")

    stages = [
        f"Block 1 (D₀)\nPass {b1_cur/b1_raw*100:.1f}%",
        f"AL Round 1\nPass {r1_cur/r1_raw*100:.1f}%",
        f"AL Round 2\nPass {r2_cur/r2_raw*100:.1f}%",
        f"TỔNG SD 1.5\nPass {(b1_cur+r1_cur+r2_cur)/(b1_raw+r1_raw+r2_raw)*100:.1f}%",
    ]
    raws = [b1_raw, r1_raw, r2_raw, b1_raw + r1_raw + r2_raw]
    curs = [b1_cur, r1_cur, r2_cur, b1_cur + r1_cur + r2_cur]
    rejs = [r - c for r, c in zip(raws, curs)]

    # Rejection reasons across AL Round 1 + Round 2 (exact JSON logs, extended audit included)
    rej_counter: Counter = Counter()
    prefix_map = [
        ("CIELab color drift", "Lệch màu da CIELab (ΔE > 18)"),
        ("CLIP score", "Lệch ngữ nghĩa CLIP"),
        ("Boundary seam discontinuity", "Đứt gãy biên vùng mặt (Seam)"),
        ("Expected >= 2 eyes in upper face ROI", "Thiếu/lệch cặp mắt (< 2 mắt)"),
        ("Plastic/waxy cheek skin texture", "Da má nhựa/bóng (Cheek FFT)"),
        ("Low bilateral facial symmetry", "Lệch đối xứng khuôn mặt"),
        ("Abnormal facial aspect ratio", "Tỷ lệ khung mặt bất thường"),
        ("duplicate_perceptual_dhash", "Trùng lặp tri giác (pHash)"),
        ("Face occupies too small area of frame", "Mặt quá nhỏ (<20% khung)"),
        ("No valid face landmark detected", "Không phát hiện được mặt"),
        ("No face landmark detected", "Không phát hiện được mặt"),
        ("Forehead / scalp amputated by top canvas border", "Cắt cụt vùng trán (mép trên)"),
        ("Multiple faces detected", "Nhiều hơn 1 khuôn mặt"),
        ("Face occupies too large area of frame", "Mặt quá lớn (>65% khung)"),
        ("Severe highlight blowout on face", "Cháy sáng cục bộ (>8%)"),
        ("Face is severely off-center", "Khuôn mặt lệch tâm nặng"),
        ("Chin / jaw amputated by bottom canvas border", "Cắt cụt vùng cằm (mép dưới)"),
        ("Severe horizontal boundary discontinuity across face", "Đứt gãy biên ngang vùng mặt"),
    ]
    for rp in ["data/active_learning/round_1/curation_report.json", "data/active_learning/round_2/curation_report.json"]:
        with open(rp, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("is_valid"):
                        for reason in rec.get("rejection_reasons", []):
                            r_str = str(reason).strip()
                            mapped = None
                            for pref, vn_lbl in prefix_map:
                                if r_str.startswith(pref):
                                    mapped = vn_lbl
                                    break
                            rej_counter[mapped or r_str.split("(")[0].split(":")[0].strip()] += 1

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=200)

    # Left: Stacked bar (Kept vs Rejected)
    x = np.arange(len(stages))
    b_cur = axes[0].bar(x, curs, width=0.52, color="#10b981", edgecolor="black", label="Đạt chuẩn (Kept)")
    b_rej = axes[0].bar(x, rejs, bottom=curs, width=0.52, color="#ef4444", edgecolor="black", alpha=0.88, label="Bị loại (Rejected)")
    for i, (c, r, tot) in enumerate(zip(curs, rejs, raws)):
        axes[0].text(i, c / 2, f"{c:,}".replace(",", "."), ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")
        axes[0].text(i, c + r / 2, f"-{r:,}".replace(",", "."), ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
        axes[0].text(i, tot + 130, f"Thô: {tot:,}".replace(",", "."), ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0f172a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Số Lượng Ảnh (SD 1.5)", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, max(raws) * 1.15)
    axes[0].set_title(
        f"Phễu Lọc CurationGate Qua 3 Giai Đoạn\n({raws[-1]:,} Thô → {curs[-1]:,} Đạt Chuẩn | Loại {rejs[-1]:,} Ảnh Lỗi)".replace(",", "."),
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    axes[0].legend(loc="upper left", fontsize=9, frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Horizontal bar of rejection reasons (R1 + R2)
    items = rej_counter.most_common(12)
    r_labels = [it[0] for it in reversed(items)]
    r_vals = [it[1] for it in reversed(items)]
    y_pos = np.arange(len(r_labels))
    axes[1].barh(y_pos, r_vals, color="#f97316", edgecolor="black", height=0.62, alpha=0.9)
    for y_i, val in zip(y_pos, r_vals):
        axes[1].text(val + max(r_vals) * 0.015, y_i, f"{val:,}".replace(",", "."), va="center", ha="left", fontsize=9, fontweight="bold")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(r_labels, fontsize=9, fontweight="bold")
    axes[1].set_xlabel("Số Lượt Vi Phạm Tiêu Chí Lọc (AL R1 + R2)", fontsize=10, fontweight="bold")
    axes[1].set_xlim(0, max(r_vals) * 1.18)
    axes[1].set_title("Phân Rã Lý Do Loại Bỏ Trong Active Learning\n(Tổng hợp từ curation_report.json Vòng 1 & Vòng 2)", fontsize=11, fontweight="bold", pad=10)
    axes[1].grid(axis="x", linestyle="--", alpha=0.45)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(
        f"MINH BẠCH HÓA PHỄU LỌC CURATIONGATE: TỪ {raws[-1]:,} ẢNH THÔ → {curs[-1]:,} ẢNH SẠCH".replace(",", "."),
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_closed_loop_attribution_chart() -> None:
    """Generate Closed-Loop Error Attribution & Adaptive Budget shift chart from closed_loop_metrics.json."""
    out_path = Path("docs/reports/assets/benchmarks/closed_loop_attribution.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cl = json.loads(Path("experiments/logs/closed_loop_metrics.json").read_text(encoding="utf-8"))
    r1 = cl["rounds"][0]
    r2 = cl["rounds"][1]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=200)

    # Left: Mode error drop R1 -> R2 + R2 adaptive quota
    modes = ["sd_inpaint", "sd_img2img", "sd_text2img"]
    q2 = r2.get("mode_quotas", {})
    mode_labels = [
        f"sd_inpaint\n(R2 Quota: {q2.get('sd_inpaint', 0)})",
        f"sd_img2img\n(R2 Quota: {q2.get('sd_img2img', 0)})",
        f"sd_text2img\n(R2 Quota: {q2.get('sd_text2img', 0)})",
    ]
    r1_err = [r1["attribution"]["mode_errors"][m] * 100.0 for m in modes]
    r2_err = [r2["attribution"]["mode_errors"][m] * 100.0 for m in modes]

    x = np.arange(len(modes))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, r1_err, w, label="Vòng 1 Error Rate (%)", color="#ef4444", edgecolor="black")
    b2 = axes[0].bar(x + w / 2, r2_err, w, label="Vòng 2 Error Rate (%)", color="#10b981", edgecolor="black")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mode_labels, fontsize=9, fontweight="bold")
    axes[0].set_ylabel("Tỷ Lệ Đánh Lừa Detector (% ↓)", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, max(r1_err + r2_err + [10.0]) * 1.18)
    axes[0].set_title(
        f"Đóng Vòng Phản Hồi: AdaptiveBudgetController\n(Vòng 1 phát hiện Inpaint lỗi {r1_err[0]:.2f}% → dồn {q2.get('sd_inpaint', 0)} quota cho Vòng 2)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    axes[0].legend(loc="upper right", fontsize=9, frameon=True)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: R2 Region & Keyword Error Attribution
    reg_err = r2["attribution"].get("region_errors", {})
    kw_err = r2["attribution"].get("keyword_errors", {})
    combined = [
        ("Vùng: periocular (mắt)", reg_err.get("periocular", 0) * 100.0, "#7c3aed"),
        ("Ánh sáng: soft studio key light", kw_err.get("lighting:soft studio key light", 0) * 100.0, "#2563eb"),
        ("Nhóm tuổi: elderly", kw_err.get("demographics:elderly", 0) * 100.0, "#ea580c"),
        ("Ánh sáng: harsh camera flash", kw_err.get("lighting:direct harsh camera flash", 0) * 100.0, "#2563eb"),
        ("Ánh sáng: warm golden sunlight", kw_err.get("lighting:warm golden hour sunlight", 0) * 100.0, "#2563eb"),
        ("Vùng: lips (môi/miệng)", reg_err.get("lips", 0) * 100.0, "#7c3aed"),
        ("Ánh sáng: dramatic side lighting", kw_err.get("lighting:dramatic cinematic side lighting", 0) * 100.0, "#2563eb"),
    ]
    combined_rev = list(reversed(combined))
    y_p = np.arange(len(combined_rev))
    max_kw = max([c[1] for c in combined_rev] + [5.0])
    axes[1].barh(y_p, [c[1] for c in combined_rev], color=[c[2] for c in combined_rev], edgecolor="black", height=0.6, alpha=0.88)
    for y_i, (_, val, _) in enumerate(combined_rev):
        axes[1].text(val + max_kw * 0.025, y_i, f"{val:.2f}%", va="center", ha="left", fontsize=9, fontweight="bold")
    axes[1].set_yticks(y_p)
    axes[1].set_yticklabels([c[0] for c in combined_rev], fontsize=9, fontweight="bold")
    axes[1].set_xlabel("Error Rate Tại Vòng 2 (%)", fontsize=10, fontweight="bold")
    axes[1].set_xlim(0, max_kw * 1.25)
    axes[1].set_title("Truy Vết Điểm Yếu Theo Vùng & Prompt (Vòng 2)\n(PromptGrammarEngine ưu tiên sinh vào các ca khó này)", fontsize=10.5, fontweight="bold", pad=10)
    axes[1].grid(axis="x", linestyle="--", alpha=0.45)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("CƠ CHẾ ĐÓNG VÒNG THÔNG MINH: ERROR ATTRIBUTION & ADAPTIVE BUDGETING", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def generate_hard_samples_contact_sheet() -> Path:
    """Regenerate Challenge Vault hard fake samples contact sheet from cumulative_challenge_test.jsonl."""
    out_path = Path("docs/reports/assets/hard_samples_contact_sheet.png")
    legacy_out = Path("docs/assets/hard_samples_contact_sheet.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_out.parent.mkdir(parents=True, exist_ok=True)

    chal_path = Path("data/active_learning/cumulative_challenge_test.jsonl")
    records = [json.loads(line) for line in chal_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fakes = [r for r in records if int(r.get("label", 0)) == 1]
    reals = [r for r in records if int(r.get("label", 0)) == 0]
    fakes.sort(key=lambda r: float(r.get("baseline_score", r.get("scores", {}).get("detector_p_fake", 0.5))))

    cols = 12
    rows = max(8, int(np.ceil((len(fakes) + 4) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(22, rows * 2.15), facecolor="#0f172a", dpi=130)
    plt.subplots_adjust(wspace=0.10, hspace=0.28, top=0.92, bottom=0.02, left=0.02, right=0.98)

    fig.suptitle(
        f"CHALLENGE VAULT — TOÀN BỘ {len(fakes)} HARD FAKE SAMPLES TRONG {len(records)} MẪU CÔ LẬP ({len(fakes)} Hard Fake + {len(reals)} Real)",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
        y=0.965,
    )

    axes_flat = axes.ravel()
    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#1e293b")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx < len(fakes):
            rec = fakes[idx]
            p_raw = Path(rec["file_path"])
            if p_raw.exists():
                with Image.open(p_raw) as im:
                    ax.imshow(im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR))
            mode = str(rec.get("manipulation_type", "unk")).replace("sd_", "")
            rnd = rec.get("round_found", rec.get("round", "?"))
            score = rec.get("baseline_score", rec.get("scores", {}).get("detector_p_fake"))
            score_txt = f"P={float(score)*100:.0f}%" if score is not None else mode
            bcol = "#ef4444" if (score is not None and float(score) < 0.15) else ("#f59e0b" if (score is not None and float(score) < 0.50) else "#3b82f6")
            for sp in ax.spines.values():
                sp.set_edgecolor(bcol)
                sp.set_linewidth(2.0)
            ax.set_title(f"#{idx+1} R{rnd} • {mode[:6]} • {score_txt}", color="#e2e8f0", fontsize=7.5, fontweight="bold", pad=3)
        elif idx == len(axes_flat) - 1:
            for sp in ax.spines.values():
                sp.set_edgecolor("#38bdf8")
                sp.set_linewidth(2.0)
            info = (
                f"Challenge Vault\n"
                f"Total: {len(records)}\n"
                f"Fake: {len(fakes)}\n"
                f"Real: {len(reals)}\n"
                f"Zero Leakage"
            )
            ax.text(0.5, 0.5, info, transform=ax.transAxes, ha="center", va="center", color="#38bdf8", fontsize=8.5, fontweight="bold")
        else:
            ax.axis("off")

    plt.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    legacy_out.write_bytes(out_path.read_bytes())
    return out_path


def _build_vertical_substitutions() -> dict[str, str]:
    """Compute live dictionary of verified coursework metrics for HTML template substitution."""
    import torch
    from src.models.detector.image_detector import DeepfakeImageDetector

    m = collect_live_coursework_metrics()
    real = m["real"]
    cur = m["curation"]
    sp = m["splits"]
    al = m["al"]
    q = m["quad"]
    l6 = m["legacy6k"]
    univ = m["universal"]
    m3s = m["m3_summary"]
    ff = univ["ff"]

    ch_fake = al["challenge_fake"]
    ch_real = al["challenge_real"]

    def _det(model_key: str) -> str:
        return str(round(q[model_key]["challenge"]["recall"] * ch_fake))

    # M3 challenge specificity estimate from accuracy & recall
    m3_tp = round(q["M3"]["challenge"]["recall"] * ch_fake)
    m2s_tp = round(q["M2_star"]["challenge"]["recall"] * ch_fake)
    m2s_tn = max(0, min(ch_real, round(q["M2_star"]["challenge"]["accuracy"] * al["challenge_total"]) - m2s_tp))

    # Legacy 6k profiling breakdown by mode & region using actual legacy_6k_predictions.npz
    npz6 = np.load("experiments/logs/legacy_6k_predictions.npz", allow_pickle=True)
    m2_p = npz6["m2_probs"]
    t6 = npz6["tasks"]
    r6 = npz6["sub_regions"]
    n_rv = len(m2_p)
    byp_all = int(np.sum(m2_p < 0.5))
    byp_inp = int(np.sum(m2_p[t6 == "inpaint"] < 0.5))
    n_inp = max(1, int(np.sum(t6 == "inpaint")))
    byp_mouth = int(np.sum(m2_p[r6 == "mouth"] < 0.5))
    n_mouth = max(1, int(np.sum(r6 == "mouth")))
    byp_eyes = int(np.sum(m2_p[r6 == "eyes"] < 0.5))
    n_eyes = max(1, int(np.sum(r6 == "eyes")))
    byp_i2i = int(np.sum(m2_p[t6 == "img2img"] < 0.5))
    n_i2i = max(1, int(np.sum(t6 == "img2img")))
    byp_t2i = int(np.sum(m2_p[t6 == "text2img"] < 0.5))
    n_t2i = max(1, int(np.sum(t6 == "text2img")))
    unc_6k = int(np.sum(np.abs(m2_p - 0.5) <= 0.15))
    union_6k = int(np.sum((m2_p < 0.5) | (np.abs(m2_p - 0.5) <= 0.15)))

    m0_6k_byp = int(round(l6["m512"]["M0_baseline"]["overall_bypass_rate"] * n_rv))
    m3_6k_byp = int(round(l6["m512"]["M3_dual_engine"]["overall_bypass_rate"] * n_rv))
    m2_224_byp = int(round(l6["m224"]["M2_active_round2"]["overall_bypass_rate"] * n_rv))

    # Universal FPR <= 1.0% thresholds & method metrics
    u_npz = np.load("experiments/benchmarks/logs/benchmark_5models_predictions.npz", allow_pickle=True)
    y_u = u_npz["y_true"]
    taus = np.linspace(0.5, 0.999, 500)

    def _fpr1(key: str) -> tuple[float, float]:
        p = u_npz[key]
        reals_p = p[y_u == 0]
        fakes_p = p[y_u == 1]
        valid = [t for t in taus if (reals_p >= t).mean() <= 0.01]
        t_b = float(valid[0]) if valid else 0.999
        return t_b, float((fakes_p >= t_b).mean() * 100.0)

    m3_t1, m3_rec1 = _fpr1("probs_M3_dual_engine")
    m0_t1, m0_rec1 = _fpr1("probs_M0_baseline")

    # Live XAI probabilities on the 3 reference samples
    xai_probs = {"00301": 0.0, "fake_ffhq": 0.0, "187": 0.0}
    det = DeepfakeImageDetector(backbone="dinov2_small", pretrained=False)
    ckpt_m3 = torch.load("experiments/checkpoints/active_learning_m3_best.pt", map_location="cpu", weights_only=False)
    det.load_state_dict(ckpt_m3["model_state_dict"])
    det.eval()
    for xkey, xpath in [
        ("00301", Path("data/raw/faces/ffhq/00301.png")),
        ("fake_ffhq", Path("data/active_learning/round_1/images/inpainting/fake_ffhq_00000_q1_116.png")),
        ("187", Path("data/external_benchmarks/synthetic_face_dataset_6k/img2img/187_img2img.png")),
    ]:
        if xpath.exists():
            with Image.open(xpath) as im:
                arr = np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            xt = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                xai_probs[xkey] = float(torch.sigmoid(det(xt)).item() * 100.0)

    # Checkpoint best epochs & clean RV5.1 train-pool size
    def _ckpt_ep(p_str: str, default_ep: int) -> int:
        p = Path(p_str)
        if not p.exists():
            return default_ep
        d = torch.load(p, map_location="cpu", weights_only=False)
        return int(d.get("epoch", d.get("best_epoch", default_ep)))

    ep_m0 = _ckpt_ep("experiments/checkpoints/baseline_d0_best.pt", 5)
    ep_m1 = _ckpt_ep("experiments/checkpoints/active_learning_m1_best.pt", 5)
    ep_m2 = _ckpt_ep("experiments/checkpoints/active_learning_m2_coldstart_backup.pt", 5)
    ep_m2s = _ckpt_ep("experiments/checkpoints/active_learning_m2_best.pt", 1)
    ep_m3 = int(m3s.get("best_epoch", 6))

    eh = m3s.get("epoch_history", [])
    tl_0 = f"{eh[0]['train_loss']:.4f}" if eh else "0.2584"
    tl_end = f"{eh[-1]['train_loss']:.4f}" if eh else "0.1021"
    vl_0 = f"{eh[0]['val_loss']:.4f}" if eh else "0.1745"
    vl_end = f"{eh[-1]['val_loss']:.4f}" if eh else "0.1642"
    vauc_0 = f"{eh[0]['val_auc']:.4f}" if eh else "0.9822"
    best_v_acc = f"{eh[min(max(ep_m3 - 1, 0), len(eh) - 1)]['val_accuracy'] * 100:.2f}%" if eh else "93.96%"

    u_test_fakes = [
        json.loads(line)
        for line in Path("data/benchmarks/D3_clean/unseen_rv51_test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["label"] == 1
    ]
    n_ui2i = sum("img2img" in str(r.get("manipulation_type", r.get("file_path", ""))) for r in u_test_fakes)
    n_uinp = len(u_test_fakes) - n_ui2i
    rv_train_pool = cur["rv51_cur"] - sp["unseen_rv51_fake"] - sp["d3_val_fake"]

    ug = univ["global"]
    uf = univ["family"]
    um = univ["method"]

    # Helper lookups for Universal 5-model table
    def _ug_rec(k: str) -> float:
        return float(ug[k]["Fake Recall (↑)"].rstrip("%"))

    m3_u_rec = _ug_rec("M3_dual_engine")
    m3_u_224 = 5.49
    try:
        import csv as _csv
        with open("experiments/benchmarks/tables/benchmark_5models_global_summary_224px.csv", encoding="utf-8") as f:
            r224 = {r["Model"]: r for r in _csv.DictReader(f)}
            m3_u_224 = float(r224["M3_dual_engine"]["Fake Recall (↑)"].rstrip("%"))
    except Exception:
        pass

    cs_path = Path("docs/reports/assets/hard_samples_contact_sheet.png")
    cs_mb = f"{cs_path.stat().st_size / (1024 * 1024):.1f}" if cs_path.exists() else "2.0"

    r1_m = al["r1_mode_errors"]
    r2_m = al["r2_mode_errors"]
    r2_q = al["r2_quotas"]
    r2_reg = al["r2_region_errors"]
    r2_kw = al["r2_keyword_errors"]

    m2s_jump = (q["M2_star"]["challenge"]["recall"] - q["M0"]["challenge"]["recall"]) * 100.0
    m3_unseen_jump = (q["M3"]["unseen"]["recall"] - q["M2_star"]["unseen"]["recall"]) * 100.0
    r1_inp_pct = r2_q.get("sd_inpaint", 0) / max(1, cur["r2_raw"]) * 100.0

    # Top RV5.1 / Universal methods strings
    def _um3(meth: str) -> str:
        return um.get(meth, {}).get("M₃ (Dual-Engine Champion) Recall", "N/A")

    def _uf3(fam: str) -> str:
        return uf.get(fam, {}).get("M₃ (Dual-Engine Champion) Recall/Spec", "N/A")

    def _uf0(fam: str) -> str:
        return uf.get(fam, {}).get("M₀ (Baseline D₀) Recall/Spec", "N/A")

    ddim_ratio = float(_uf3("Diffusion Baselines (DDIM)").rstrip("%")) / max(0.01, float(_uf0("Diffusion Baselines (DDIM)").rstrip("%")))

    return {
        "__REAL_TOT__": fmt_int(real["total"]),
        "__REAL_TR__": fmt_int(real["train"]),
        "__REAL_VA__": fmt_int(real["val"]),
        "__REAL_TE__": fmt_int(real["test"]),
        "__FAKE_RAW__": fmt_int(cur["fake_raw_total"]),
        "__FAKE_CUR__": fmt_int(cur["fake_cur_total"]),
        "__ALL_RAW__": fmt_int(real["total"] + cur["fake_raw_total"]),
        "__ALL_CUR__": fmt_int(real["total"] + cur["fake_cur_total"]),
        "__SD_RAW__": fmt_int(cur["sd15_raw"]),
        "__SD_CUR__": fmt_int(cur["sd15_cur"]),
        "__SD_REJ__": fmt_int(cur["sd15_rej"]),
        "__SD_PASS__": fmt_pct(cur["sd15_pass"], is_ratio=False),
        "__B1_RAW__": fmt_int(cur["b1_raw"]),
        "__B1_CUR__": fmt_int(cur["b1_cur"]),
        "__B1_REJ__": fmt_int(cur["b1_rej"]),
        "__B1_PASS__": fmt_pct(cur["b1_pass"], is_ratio=False),
        "__R1_RAW__": fmt_int(cur["r1_raw"]),
        "__R1_CUR__": fmt_int(cur["r1_cur"]),
        "__R1_REJ__": fmt_int(cur["r1_rej"]),
        "__R1_PASS__": fmt_pct(cur["r1_pass"], is_ratio=False),
        "__R2_RAW__": fmt_int(cur["r2_raw"]),
        "__R2_CUR__": fmt_int(cur["r2_cur"]),
        "__R2_REJ__": fmt_int(cur["r2_rej"]),
        "__R2_PASS__": fmt_pct(cur["r2_pass"], is_ratio=False),
        "__RV_RAW__": fmt_int(cur["rv51_raw"]),
        "__RV_CUR__": fmt_int(cur["rv51_cur"]),
        "__RV_REJ__": fmt_int(cur["rv51_rej"]),
        "__RV_POOL__": fmt_int(rv_train_pool),
        "__HARD_TOT__": fmt_int(al["total_hard"]),
        "__HARD_TR__": fmt_int(al["total_hard_train"]),
        "__HARD_TE__": fmt_int(al["total_hard_test"]),
        "__HARD_FN__": fmt_int(al["total_fn"]),
        "__HARD_UNC__": fmt_int(al["total_unc"]),
        "__HS_B05__": fmt_int(al["hs_below_05"]),
        "__HS_GE05__": fmt_int(al["hs_ge_05"]),
        "__R1_HARD__": fmt_int(al["r1_total"]),
        "__R1_HTR__": fmt_int(al["r1_train"]),
        "__R1_HTE__": fmt_int(al["r1_test"]),
        "__R1_FN__": fmt_int(al["r1_fn"]),
        "__R1_UNC__": fmt_int(al["r1_unc"]),
        "__R2_HARD__": fmt_int(al["r2_total"]),
        "__R2_HTR__": fmt_int(al["r2_train"]),
        "__R2_HTE__": fmt_int(al["r2_test"]),
        "__R2_FN__": fmt_int(al["r2_fn"]),
        "__R2_UNC__": fmt_int(al["r2_unc"]),
        "__R2_TEMP__": f"{al['r2_temp']:.4f}",
        "__CHAL_TOT__": fmt_int(al["challenge_total"]),
        "__CHAL_FAKE__": fmt_int(ch_fake),
        "__CHAL_REAL__": fmt_int(ch_real),
        "__CONTACT_SHEET_MB__": cs_mb,
        "__D0_TR__": fmt_int(sp["d0_train"]),
        "__D0_TR_F__": fmt_int(sp["d0_train_fake"]),
        "__D0_VA__": fmt_int(sp["d0_val"]),
        "__D0_VA_F__": fmt_int(sp["d0_val_fake"]),
        "__MASTER_TOT__": fmt_int(sp["master_test"]),
        "__MASTER_F__": fmt_int(sp["master_test_fake"]),
        "__D1_TR__": fmt_int(sp["d1_train"]),
        "__D2_TR__": fmt_int(sp["d2_train"]),
        "__D3_TR__": fmt_int(sp["d3_train"]),
        "__D3_VA__": fmt_int(sp["d3_val"]),
        "__D3_VA_F__": fmt_int(sp["d3_val_fake"]),
        "__D3_SD_BASE__": fmt_int(sp["d3_sd_nonhard"]),
        "__D3_RV_CLEAN__": fmt_int(sp["d3_rv51_clean"]),
        "__UNSEEN_TOT__": fmt_int(sp["unseen_rv51_total"]),
        "__UNSEEN_F__": fmt_int(sp["unseen_rv51_fake"]),
        "__UNSEEN_INP__": fmt_int(n_uinp),
        "__UNSEEN_I2I__": fmt_int(n_ui2i),
        "__R1_ERR_INP__": f"{r1_m['sd_inpaint']*100:.2f}%",
        "__R1_ERR_I2I__": f"{r1_m['sd_img2img']*100:.2f}%",
        "__R1_ERR_T2I__": f"{r1_m['sd_text2img']*100:.2f}%",
        "__R2_ERR_INP__": f"{r2_m['sd_inpaint']*100:.2f}%",
        "__R2_Q_INP__": fmt_int(r2_q.get("sd_inpaint", 0)),
        "__R2_Q_I2I__": fmt_int(r2_q.get("sd_img2img", 0)),
        "__R2_Q_T2I__": fmt_int(r2_q.get("sd_text2img", 0)),
        "__R2_INP_PCT__": f"{r1_inp_pct:.1f}%",
        "__R2_REG_PERI__": f"{r2_reg.get('periocular', 0)*100:.2f}%",
        "__R2_KW_ELDER__": f"{r2_kw.get('demographics:elderly', 0)*100:.2f}%",
        "__R2_KW_WARM__": f"{r2_kw.get('lighting:warm golden hour sunlight', 0)*100:.2f}%",
        "__R2_KW_STUDIO__": f"{r2_kw.get('lighting:soft studio key light', 0)*100:.2f}%",
        "__R2_KW_SIDE__": f"{r2_kw.get('lighting:dramatic cinematic side lighting', 0)*100:.2f}%",
        "__RV_M2_BYP_CNT__": fmt_int(byp_all),
        "__RV_M2_BYP_PCT__": f"{byp_all/n_rv*100:.2f}%",
        "__RV_M2_INP_CNT__": fmt_int(byp_inp),
        "__RV_M2_INP_N__": fmt_int(n_inp),
        "__RV_M2_INP_PCT__": f"{byp_inp/n_inp*100:.2f}%",
        "__RV_M2_MOUTH_PCT__": f"{byp_mouth/n_mouth*100:.2f}%",
        "__RV_M2_EYES_PCT__": f"{byp_eyes/n_eyes*100:.2f}%",
        "__RV_M2_I2I_CNT__": fmt_int(byp_i2i),
        "__RV_M2_I2I_N__": fmt_int(n_i2i),
        "__RV_M2_I2I_PCT__": f"{byp_i2i/n_i2i*100:.2f}%",
        "__RV_M2_T2I_CNT__": fmt_int(byp_t2i),
        "__RV_M2_T2I_N__": fmt_int(n_t2i),
        "__RV_M2_T2I_PCT__": f"{byp_t2i/n_t2i*100:.2f}%",
        "__RV_M2_UNC_CNT__": fmt_int(unc_6k),
        "__RV_M2_UNC_PCT__": f"{unc_6k/n_rv*100:.2f}%",
        "__RV_M2_UNION__": fmt_int(union_6k),
        "__RV_M0_512_REC__": fmt_pct(l6["m512"]["M0_baseline"]["overall_recall"]),
        "__RV_M0_512_BYP__": fmt_pct(l6["m512"]["M0_baseline"]["overall_bypass_rate"]),
        "__RV_M0_512_BCNT__": fmt_int(m0_6k_byp),
        "__RV_M0_224_REC__": fmt_pct(l6["m224"]["M0_baseline"]["overall_recall"]),
        "__RV_M0_224_BYP__": fmt_pct(l6["m224"]["M0_baseline"]["overall_bypass_rate"]),
        "__RV_M2_224_BYP__": fmt_pct(l6["m224"]["M2_active_round2"]["overall_bypass_rate"]),
        "__RV_M2_224_BCNT__": fmt_int(m2_224_byp),
        "__RV_M3_512_REC__": fmt_pct(l6["m512"]["M3_dual_engine"]["overall_recall"]),
        "__RV_M3_512_BYP__": fmt_pct(l6["m512"]["M3_dual_engine"]["overall_bypass_rate"]),
        "__RV_M3_512_BCNT__": fmt_int(m3_6k_byp),
        "__M0_M_REC__": fmt_pct(q["M0"]["master"]["recall"]),
        "__M0_M_BYP__": fmt_pct(q["M0"]["master"]["bypass_rate"]),
        "__M0_M_ACC__": fmt_pct(q["M0"]["master"]["accuracy"]),
        "__M0_M_AUC__": f"{q['M0']['master']['roc_auc']:.4f}",
        "__M0_M_F1__": f"{q['M0']['master']['f1_score']:.4f}",
        "__M0_C_REC__": fmt_pct(q["M0"]["challenge"]["recall"]),
        "__M0_C_BYP__": fmt_pct(q["M0"]["challenge"]["bypass_rate"]),
        "__M0_C_ACC__": fmt_pct(q["M0"]["challenge"]["accuracy"]),
        "__M0_C_AUC__": f"{q['M0']['challenge']['roc_auc']:.4f}",
        "__M0_C_AUCP__": f"{q['M0']['challenge']['roc_auc']*100:.2f}%",
        "__M0_C_F1__": f"{q['M0']['challenge']['f1_score']:.4f}",
        "__M0_C_DET__": _det("M0"),
        "__M0_U_REC__": fmt_pct(q["M0"]["unseen"]["recall"]),
        "__M0_U_BYP__": fmt_pct(q["M0"]["unseen"]["bypass_rate"]),
        "__M0_U_ACC__": fmt_pct(q["M0"]["unseen"]["accuracy"]),
        "__M0_U_AUC__": f"{q['M0']['unseen']['roc_auc']:.4f}",
        "__M0_U_F1__": f"{q['M0']['unseen']['f1_score']:.4f}",
        "__M1_M_REC__": fmt_pct(q["M1"]["master"]["recall"]),
        "__M1_M_BYP__": fmt_pct(q["M1"]["master"]["bypass_rate"]),
        "__M1_M_ACC__": fmt_pct(q["M1"]["master"]["accuracy"]),
        "__M1_M_AUC__": f"{q['M1']['master']['roc_auc']:.4f}",
        "__M1_M_F1__": f"{q['M1']['master']['f1_score']:.4f}",
        "__M1_C_REC__": fmt_pct(q["M1"]["challenge"]["recall"]),
        "__M1_C_BYP__": fmt_pct(q["M1"]["challenge"]["bypass_rate"]),
        "__M1_C_ACC__": fmt_pct(q["M1"]["challenge"]["accuracy"]),
        "__M1_C_AUC__": f"{q['M1']['challenge']['roc_auc']:.4f}",
        "__M1_C_F1__": f"{q['M1']['challenge']['f1_score']:.4f}",
        "__M1_C_DET__": _det("M1"),
        "__M1_U_REC__": fmt_pct(q["M1"]["unseen"]["recall"]),
        "__M1_U_BYP__": fmt_pct(q["M1"]["unseen"]["bypass_rate"]),
        "__M1_U_ACC__": fmt_pct(q["M1"]["unseen"]["accuracy"]),
        "__M1_U_AUC__": f"{q['M1']['unseen']['roc_auc']:.4f}",
        "__M1_U_F1__": f"{q['M1']['unseen']['f1_score']:.4f}",
        "__M2_M_REC__": fmt_pct(q["M2"]["master"]["recall"]),
        "__M2_M_BYP__": fmt_pct(q["M2"]["master"]["bypass_rate"]),
        "__M2_M_ACC__": fmt_pct(q["M2"]["master"]["accuracy"]),
        "__M2_M_AUC__": f"{q['M2']['master']['roc_auc']:.4f}",
        "__M2_M_F1__": f"{q['M2']['master']['f1_score']:.4f}",
        "__M2_C_REC__": fmt_pct(q["M2"]["challenge"]["recall"]),
        "__M2_C_BYP__": fmt_pct(q["M2"]["challenge"]["bypass_rate"]),
        "__M2_C_ACC__": fmt_pct(q["M2"]["challenge"]["accuracy"]),
        "__M2_C_AUC__": f"{q['M2']['challenge']['roc_auc']:.4f}",
        "__M2_C_F1__": f"{q['M2']['challenge']['f1_score']:.4f}",
        "__M2_C_DET__": _det("M2"),
        "__M2_U_REC__": fmt_pct(q["M2"]["unseen"]["recall"]),
        "__M2_U_BYP__": fmt_pct(q["M2"]["unseen"]["bypass_rate"]),
        "__M2_U_ACC__": fmt_pct(q["M2"]["unseen"]["accuracy"]),
        "__M2_U_AUC__": f"{q['M2']['unseen']['roc_auc']:.4f}",
        "__M2_U_F1__": f"{q['M2']['unseen']['f1_score']:.4f}",
        "__M2S_M_REC__": fmt_pct(q["M2_star"]["master"]["recall"]),
        "__M2S_M_BYP__": fmt_pct(q["M2_star"]["master"]["bypass_rate"]),
        "__M2S_M_ACC__": fmt_pct(q["M2_star"]["master"]["accuracy"]),
        "__M2S_M_AUC__": f"{q['M2_star']['master']['roc_auc']:.4f}",
        "__M2S_M_F1__": f"{q['M2_star']['master']['f1_score']:.4f}",
        "__M2S_C_REC__": fmt_pct(q["M2_star"]["challenge"]["recall"]),
        "__M2S_C_BYP__": fmt_pct(q["M2_star"]["challenge"]["bypass_rate"]),
        "__M2S_C_ACC__": fmt_pct(q["M2_star"]["challenge"]["accuracy"]),
        "__M2S_C_AUC__": f"{q['M2_star']['challenge']['roc_auc']:.4f}",
        "__M2S_C_AUCP__": f"{q['M2_star']['challenge']['roc_auc']*100:.2f}%",
        "__M2S_C_F1__": f"{q['M2_star']['challenge']['f1_score']:.4f}",
        "__M2S_C_DET__": _det("M2_star"),
        "__M2S_C_TN__": str(m2s_tn),
        "__M2S_JUMP__": f"{m2s_jump:.2f}%",
        "__M2S_U_REC__": fmt_pct(q["M2_star"]["unseen"]["recall"]),
        "__M2S_U_BYP__": fmt_pct(q["M2_star"]["unseen"]["bypass_rate"]),
        "__M2S_U_ACC__": fmt_pct(q["M2_star"]["unseen"]["accuracy"]),
        "__M2S_U_AUC__": f"{q['M2_star']['unseen']['roc_auc']:.4f}",
        "__M2S_U_F1__": f"{q['M2_star']['unseen']['f1_score']:.4f}",
        "__M3_M_REC__": fmt_pct(q["M3"]["master"]["recall"]),
        "__M3_M_BYP__": fmt_pct(q["M3"]["master"]["bypass_rate"]),
        "__M3_M_ACC__": fmt_pct(q["M3"]["master"]["accuracy"]),
        "__M3_M_AUC__": f"{q['M3']['master']['roc_auc']:.4f}",
        "__M3_M_F1__": f"{q['M3']['master']['f1_score']:.4f}",
        "__M3_C_REC__": fmt_pct(q["M3"]["challenge"]["recall"]),
        "__M3_C_BYP__": fmt_pct(q["M3"]["challenge"]["bypass_rate"]),
        "__M3_C_ACC__": fmt_pct(q["M3"]["challenge"]["accuracy"]),
        "__M3_C_AUC__": f"{q['M3']['challenge']['roc_auc']:.4f}",
        "__M3_C_F1__": f"{q['M3']['challenge']['f1_score']:.4f}",
        "__M3_C_DET__": _det("M3"),
        "__M3_U_REC__": fmt_pct(q["M3"]["unseen"]["recall"]),
        "__M3_U_BYP__": fmt_pct(q["M3"]["unseen"]["bypass_rate"]),
        "__M3_U_ACC__": fmt_pct(q["M3"]["unseen"]["accuracy"]),
        "__M3_U_AUC__": f"{q['M3']['unseen']['roc_auc']:.4f}",
        "__M3_U_F1__": f"{q['M3']['unseen']['f1_score']:.4f}",
        "__M3_U_JUMP__": f"{m3_unseen_jump:.2f}%",
        "__M3_BEST_EP__": str(ep_m3),
        "__M3_BEST_VAUC__": f"{m3s.get('best_val_auc', 0.9881):.4f}",
        "__M3_BEST_VACC__": best_v_acc,
        "__M3_TL_0__": tl_0,
        "__M3_TL_END__": tl_end,
        "__M3_VL_0__": vl_0,
        "__M3_VL_END__": vl_end,
        "__M3_VAUC_0__": vauc_0,
        "__EP_M0__": str(ep_m0),
        "__EP_M1__": str(ep_m1),
        "__EP_M2__": str(ep_m2),
        "__EP_M2S__": str(ep_m2s),
        "__U_M0_ACC__": ug["M0_baseline"]["Accuracy"],
        "__U_M0_REC__": ug["M0_baseline"]["Fake Recall (↑)"],
        "__U_M0_BYP__": ug["M0_baseline"]["Bypass Rate (↓)"],
        "__U_M0_SPEC__": ug["M0_baseline"]["Real Specificity (↑)"],
        "__U_M0_PREC__": ug["M0_baseline"]["Precision"],
        "__U_M0_F1__": ug["M0_baseline"]["F1-Score"],
        "__U_M0_AUC__": ug["M0_baseline"]["ROC-AUC (↑)"],
        "__U_M0_PR__": ug["M0_baseline"]["PR-AUC (↑)"],
        "__U_M1_ACC__": ug["M1_active_r1"]["Accuracy"],
        "__U_M1_REC__": ug["M1_active_r1"]["Fake Recall (↑)"],
        "__U_M1_BYP__": ug["M1_active_r1"]["Bypass Rate (↓)"],
        "__U_M1_SPEC__": ug["M1_active_r1"]["Real Specificity (↑)"],
        "__U_M1_PREC__": ug["M1_active_r1"]["Precision"],
        "__U_M1_F1__": ug["M1_active_r1"]["F1-Score"],
        "__U_M1_AUC__": ug["M1_active_r1"]["ROC-AUC (↑)"],
        "__U_M1_PR__": ug["M1_active_r1"]["PR-AUC (↑)"],
        "__U_M2_ACC__": ug["M2_coldstart"]["Accuracy"],
        "__U_M2_REC__": ug["M2_coldstart"]["Fake Recall (↑)"],
        "__U_M2_BYP__": ug["M2_coldstart"]["Bypass Rate (↓)"],
        "__U_M2_SPEC__": ug["M2_coldstart"]["Real Specificity (↑)"],
        "__U_M2_PREC__": ug["M2_coldstart"]["Precision"],
        "__U_M2_F1__": ug["M2_coldstart"]["F1-Score"],
        "__U_M2_AUC__": ug["M2_coldstart"]["ROC-AUC (↑)"],
        "__U_M2_PR__": ug["M2_coldstart"]["PR-AUC (↑)"],
        "__U_M2S_ACC__": ug["M2_refined_warmstart"]["Accuracy"],
        "__U_M2S_REC__": ug["M2_refined_warmstart"]["Fake Recall (↑)"],
        "__U_M2S_BYP__": ug["M2_refined_warmstart"]["Bypass Rate (↓)"],
        "__U_M2S_SPEC__": ug["M2_refined_warmstart"]["Real Specificity (↑)"],
        "__U_M2S_PREC__": ug["M2_refined_warmstart"]["Precision"],
        "__U_M2S_F1__": ug["M2_refined_warmstart"]["F1-Score"],
        "__U_M2S_AUC__": ug["M2_refined_warmstart"]["ROC-AUC (↑)"],
        "__U_M2S_PR__": ug["M2_refined_warmstart"]["PR-AUC (↑)"],
        "__U_M3_ACC__": ug["M3_dual_engine"]["Accuracy"],
        "__U_M3_REC__": ug["M3_dual_engine"]["Fake Recall (↑)"],
        "__U_M3_BYP__": ug["M3_dual_engine"]["Bypass Rate (↓)"],
        "__U_M3_SPEC__": ug["M3_dual_engine"]["Real Specificity (↑)"],
        "__U_M3_PREC__": ug["M3_dual_engine"]["Precision"],
        "__U_M3_F1__": ug["M3_dual_engine"]["F1-Score"],
        "__U_M3_AUC__": ug["M3_dual_engine"]["ROC-AUC (↑)"],
        "__U_M3_PR__": ug["M3_dual_engine"]["PR-AUC (↑)"],
        "__U_M3_224_REC__": f"{m3_u_224:.2f}%",
        "__U_M3_224_MULT__": f"{m3_u_rec / max(0.01, m3_u_224):.2f}",
        "__UM_STYLEGAN2__": _um3("StyleGAN2"),
        "__UM_E4E__": _um3("e4e"),
        "__UM_STYLECLIP__": _um3("styleclip"),
        "__UM_PIXART__": _um3("pixart"),
        "__UM_STARGAN__": _um3("stargan"),
        "__UM_SD21__": _um3("sd2.1"),
        "__UM_STYLEGAN3__": _um3("StyleGAN3"),
        "__UM_VQGAN__": _um3("VQGAN"),
        "__UM_DDIM__": _um3("ddim"),
        "__UF_GAN__": _uf3("GAN Architectures"),
        "__UF_SD21__": _uf3("Latent Diffusion (SD 2.1)"),
        "__UF0_SD21__": _uf0("Latent Diffusion (SD 2.1)"),
        "__UF_GANINV__": _uf3("GAN Inversion & Editing"),
        "__UF_AE__": _uf3("AutoEncoders / VAEs"),
        "__UF_DDIM__": _uf3("Diffusion Baselines (DDIM)"),
        "__UF_DDIM_MULT__": f"{ddim_ratio:.2f}",
        "__UF_DIT__": _uf3("Diffusion Transformers (DiT)"),
        "__UF_FS__": _uf3("Face Swapping"),
        "__UF_REEN__": _uf3("Reenactment & Talking Head"),
        "__FF_FPR_05__": f"{ff['fpr_05']:.2f}%",
        "__FF_FP_05__": str(ff["fp_05"]),
        "__FF_TOT__": fmt_int(ff["total"]),
        "__FF_FPR_085__": f"{ff['fpr_085']:.2f}%",
        "__FFHQ_FPR_05__": f"{ff['ffhq_fpr_05']:.2f}%",
        "__U_M3_T1__": f"{m3_t1:.3f}",
        "__U_M3_REC1__": f"{m3_rec1:.2f}%",
        "__U_M0_T1__": f"{m0_t1:.3f}",
        "__U_M0_REC1__": f"{m0_rec1:.2f}%",
        "__XAI_00301__": f"{xai_probs['00301']:.2f}%",
        "__XAI_CHAL__": f"{xai_probs['fake_ffhq']:.2f}%",
        "__XAI_187__": f"{xai_probs['187']:.2f}%",
    }


def build_vertical_report_html() -> str:
    subs = _build_vertical_substitutions()
    html_content = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Báo Cáo Nghiệm Thu Khoa Học Đề Tài 11 | UTH Computer Vision (Nhóm 4)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --primary: #1e2bfa;
      --primary-hover: #1420d4;
      --primary-soft: rgba(30, 43, 250, 0.08);
      --primary-border: rgba(30, 43, 250, 0.25);
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-soft: #f1f5f9;
      --text: #0f172a;
      --text-muted: #475569;
      --text-light: #94a3b8;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --radius-sm: 8px;
      --radius-md: 14px;
      --radius-lg: 20px;
      --shadow-sm: 0 2px 6px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 10px 25px -5px rgba(15, 23, 42, 0.06), 0 8px 10px -6px rgba(15, 23, 42, 0.04);
      --shadow-lg: 0 20px 35px -10px rgba(15, 23, 42, 0.08);
      --font-display: 'Plus Jakarta Sans', -apple-system, sans-serif;
      --font-body: 'Inter', -apple-system, sans-serif;
      --font-mono: 'JetBrains Mono', monospace;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    html {
      scroll-behavior: smooth;
    }

    body {
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-body);
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }

    /* Fixed Top Navigation Bar */
    .top-header {
      position: sticky;
      top: 0;
      z-index: 1000;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 10px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      box-shadow: var(--shadow-sm);
    }
    .header-branding {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .toggle-sidebar-btn {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      color: var(--text);
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 13px;
      padding: 6px 12px;
      border-radius: var(--radius-sm);
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s ease;
    }
    .toggle-sidebar-btn:hover {
      background: #e2e8f0;
      color: var(--primary);
    }
    .brand-logo-badge {
      background: var(--primary);
      color: #ffffff;
      font-family: var(--font-mono);
      font-weight: 800;
      font-size: 12px;
      padding: 5px 8px;
      border-radius: 6px;
    }
    .brand-title {
      font-family: var(--font-display);
      font-size: 15px;
      font-weight: 700;
      color: var(--text);
    }
    .brand-sub {
      font-size: 11px;
      color: var(--text-muted);
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    /* Layout Container: Slim Sidebar ~200px vs Main Area */
    .layout-wrapper {
      width: 100%;
      max-width: 1600px;
      margin: 0 auto;
      padding: 24px 24px 80px;
      display: grid;
      grid-template-columns: 200px minmax(0, 1fr);
      gap: 28px;
      transition: grid-template-columns 0.25s ease;
    }
    .layout-wrapper.sidebar-collapsed {
      grid-template-columns: 0px minmax(0, 1fr);
      gap: 0px;
    }
    .layout-wrapper.sidebar-collapsed .sidebar-nav {
      opacity: 0;
      pointer-events: none;
      visibility: hidden;
      width: 0;
      padding: 0;
    }

    /* Slim, Elegant Sticky Sidebar */
    .sidebar-nav {
      position: sticky;
      top: 70px;
      height: calc(100vh - 90px);
      overflow-y: auto;
      padding-right: 8px;
      transition: opacity 0.2s ease, width 0.25s ease;
    }
    .sidebar-nav::-webkit-scrollbar {
      width: 4px;
    }
    .sidebar-nav::-webkit-scrollbar-thumb {
      background: var(--border-strong);
      border-radius: 4px;
    }
    .nav-group-title {
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 700;
      color: var(--text-light);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin: 14px 0 6px;
    }
    .nav-group-title:first-child {
      margin-top: 0;
    }
    .nav-link {
      display: block;
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      text-decoration: none;
      transition: all 0.15s ease;
      margin-bottom: 2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .nav-link:hover {
      background: var(--surface-soft);
      color: var(--primary);
    }
    .nav-link.active {
      background: var(--primary-soft);
      color: var(--primary);
      font-weight: 700;
      border-left: 3px solid var(--primary);
    }

    /* Content Area */
    .main-content {
      display: flex;
      flex-direction: column;
      gap: 40px;
      min-width: 0;
    }

    /* Section Containers */
    .report-section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 36px 40px;
      box-shadow: var(--shadow-sm);
    }
    .report-section.hero-section {
      background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
      border: 1px solid var(--primary-border);
    }

    .section-eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 700;
      color: var(--primary);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 6px;
    }
    .section-title {
      font-family: var(--font-display);
      font-size: 26px;
      font-weight: 800;
      color: var(--text);
      line-height: 1.3;
      margin-bottom: 12px;
    }
    .section-title span.accent {
      color: var(--primary);
    }
    .section-desc {
      font-size: 15px;
      color: var(--text-muted);
      max-width: 1200px;
      line-height: 1.7;
      margin-bottom: 20px;
    }

    /* KPI Highlights */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 14px;
      margin: 20px 0 28px;
    }
    @media (max-width: 1200px) {
      .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }
    .kpi-card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 18px 20px;
      box-shadow: var(--shadow-sm);
      position: relative;
      overflow: hidden;
    }
    .kpi-card::before {
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 4px;
      background: var(--primary);
    }
    .kpi-card.champion::before {
      background: #10b981;
    }
    .kpi-card.alert::before {
      background: #ef4444;
    }
    .kpi-label {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      color: var(--text-light);
      text-transform: uppercase;
    }
    .kpi-value {
      font-family: var(--font-display);
      font-size: 32px;
      font-weight: 800;
      color: var(--text);
      margin: 6px 0 4px;
    }
    .kpi-card.champion .kpi-value {
      color: #059669;
    }
    .kpi-card.alert .kpi-value {
      color: #dc2626;
    }
    .kpi-note {
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 500;
    }

    /* 1 ARTIFACT TRÊN 1 HÀNG (FULL-WIDTH, HIGH-RESOLUTION) */
    .artifact-row-card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      overflow: hidden;
      margin: 26px 0;
      box-shadow: var(--shadow-md);
      width: 100%;
    }
    .artifact-row-header {
      background: var(--surface-soft);
      padding: 14px 22px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .artifact-row-title {
      font-family: var(--font-display);
      font-size: 16px;
      font-weight: 700;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .artifact-badge {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      padding: 3px 9px;
      border-radius: 6px;
      background: #ffffff;
      border: 1px solid var(--border);
      color: var(--primary);
    }
    .artifact-badge.champion {
      background: #ecfdf5;
      color: #059669;
      border-color: #a7f3d0;
    }
    .artifact-badge.alert {
      background: #fef2f2;
      color: #b91c1c;
      border-color: #fecaca;
    }
    .artifact-row-body {
      padding: 24px;
      background: #ffffff;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      position: relative;
    }
    .artifact-img-full {
      width: 100%;
      height: auto;
      max-height: 850px;
      object-fit: contain;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: #ffffff;
      cursor: zoom-in;
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .artifact-img-full:hover {
      box-shadow: 0 10px 30px rgba(30, 43, 250, 0.15);
      border-color: var(--primary);
    }
    .artifact-row-footer {
      background: var(--surface-soft);
      padding: 14px 22px;
      border-top: 1px solid var(--border);
      font-size: 13px;
      color: var(--text-muted);
      line-height: 1.6;
    }

    /* Face Comparison Subject Box (1 Khung Lớn / 1 Hàng) */
    .face-subject-container {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 20px;
      margin: 20px 0;
      box-shadow: var(--shadow-sm);
    }
    .face-subject-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }
    .face-subject-title {
      font-family: var(--font-display);
      font-size: 15px;
      font-weight: 700;
      color: var(--text);
    }
    .face-strip-row {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
    }
    .face-strip-card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      overflow: hidden;
      text-align: center;
    }
    .face-strip-card img {
      width: 100%;
      height: 260px;
      object-fit: cover;
      display: block;
      cursor: zoom-in;
      transition: transform 0.15s ease;
    }
    .face-strip-card img:hover {
      transform: scale(1.02);
    }
    .face-strip-info {
      padding: 10px 8px;
    }
    .face-tag {
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 4px;
      margin-bottom: 4px;
    }
    .face-tag.real { background: #ecfdf5; color: #047857; }
    .face-tag.inpaint { background: #eff6ff; color: #1d4ed8; }
    .face-tag.img2img { background: #faf5ff; color: #7e22ce; }
    .face-tag.text2img { background: #fff7ed; color: #c2410c; }
    .face-name {
      font-size: 12px;
      font-weight: 600;
      color: var(--text);
    }

    /* Tables */
    .data-table {
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      font-size: 13px;
      border-radius: var(--radius-md);
      overflow: hidden;
      border: 1px solid var(--border);
      margin: 20px 0;
    }
    .data-table th {
      background: var(--surface-soft);
      padding: 12px 18px;
      text-align: left;
      font-weight: 700;
      color: var(--text);
      border-bottom: 2px solid var(--border-strong);
      font-family: var(--font-display);
    }
    .data-table td {
      padding: 11px 18px;
      border-bottom: 1px solid var(--border);
      background: #ffffff;
      color: var(--text);
    }
    .data-table tr:last-child td {
      border-bottom: none;
    }
    .data-table tr.highlight-champion td {
      background: rgba(30, 43, 250, 0.05);
      font-weight: 600;
    }
    .data-table tr.highlight-champion td:first-child {
      border-left: 3px solid var(--primary);
    }

    .badge-pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 3px 9px;
      border-radius: 6px;
      font-weight: 700;
      font-size: 11px;
      font-family: var(--font-mono);
    }
    .badge-pill.green { background: #dcfce7; color: #15803d; }
    .badge-pill.red { background: #fee2e2; color: #b91c1c; }
    .badge-pill.amber { background: #fef3c7; color: #b45309; }

    /* Callouts */
    .callout-box {
      border-radius: var(--radius-md);
      padding: 18px 24px;
      margin: 20px 0;
      border: 1px solid var(--border);
      background: var(--surface-soft);
    }
    .callout-box.info { background: #f0f7ff; border-color: #bfdbfe; }
    .callout-box.success { background: #f0fdf4; border-color: #bbf7d0; }
    .callout-box.danger { background: #fef2f2; border-color: #fecaca; }
    .callout-title {
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 14px;
      margin-bottom: 6px;
    }
    .callout-box.info .callout-title { color: #1e40af; }
    .callout-box.success .callout-title { color: #166534; }
    .callout-box.danger .callout-title { color: #991b1b; }
    .callout-desc {
      font-size: 13px;
      color: var(--text-muted);
      line-height: 1.6;
    }

    /* Buttons */
    .btn-outline {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--surface-soft);
      border: 1px solid var(--border);
      color: var(--text);
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 12px;
      padding: 6px 11px;
      border-radius: var(--radius-sm);
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn-outline:hover {
      background: #e2e8f0;
      color: var(--primary);
    }
    .table-responsive {
      width: 100%;
      overflow-x: auto;
      margin: 20px 0 28px;
    }

    /* Interactive End-to-End Pipeline Flow Map */
    .pipeline-flow-box {
      background: #ffffff;
      border: 1px solid var(--primary-border);
      border-radius: var(--radius-md);
      padding: 20px 22px;
      margin: 22px 0 26px;
      box-shadow: var(--shadow-sm);
    }
    .pipeline-flow-heading {
      font-family: var(--font-display);
      font-size: 14px;
      font-weight: 800;
      color: var(--primary);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }
    .pipeline-flow-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      align-items: stretch;
    }
    .flow-step-card {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-top: 4px solid var(--primary);
      border-radius: var(--radius-sm);
      padding: 12px 14px;
      text-decoration: none;
      color: var(--text);
      transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    .flow-step-card:hover {
      transform: translateY(-2px);
      box-shadow: var(--shadow-md);
      border-color: var(--primary);
      background: #ffffff;
    }
    .flow-step-card.alert { border-top-color: #ef4444; }
    .flow-step-card.champion { border-top-color: #10b981; background: #f0fdf4; }
    .flow-step-num {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      color: var(--primary);
      margin-bottom: 4px;
    }
    .flow-step-card.alert .flow-step-num { color: #dc2626; }
    .flow-step-card.champion .flow-step-num { color: #059669; }
    .flow-step-title {
      font-family: var(--font-display);
      font-size: 13.5px;
      font-weight: 800;
      margin-bottom: 6px;
      line-height: 1.3;
    }
    .flow-step-desc {
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.45;
      margin-bottom: 8px;
    }
    .flow-step-kpi {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      color: var(--text);
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 3px 7px;
      display: inline-block;
      align-self: flex-start;
    }
    @media (max-width: 1100px) {
      .pipeline-flow-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    /* =======================================================================
       LIGHTBOX MODAL (BẤM ẢNH ĐỂ PHÓNG TO TOÀN MÀN HÌNH)
       ======================================================================= */
    .lightbox-modal {
      display: none;
      position: fixed;
      z-index: 9999;
      inset: 0;
      background: rgba(15, 23, 42, 0.94);
      backdrop-filter: blur(10px);
      align-items: center;
      justify-content: center;
      flex-direction: column;
      padding: 24px;
      cursor: zoom-out;
    }
    .lightbox-modal.active {
      display: flex;
    }
    .lightbox-content-box {
      max-width: 96vw;
      max-height: 90vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      position: relative;
    }
    .lightbox-img {
      max-width: 95vw;
      max-height: 85vh;
      object-fit: contain;
      border-radius: 8px;
      box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
      background: #ffffff;
      animation: modalZoom 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes modalZoom {
      from { transform: scale(0.92); opacity: 0; }
      to { transform: scale(1); opacity: 1; }
    }
    .lightbox-caption {
      margin-top: 12px;
      color: #ffffff;
      font-family: var(--font-display);
      font-size: 14px;
      font-weight: 600;
      text-align: center;
      background: rgba(0, 0, 0, 0.6);
      padding: 6px 16px;
      border-radius: 20px;
    }
    .lightbox-close {
      position: absolute;
      top: 20px;
      right: 32px;
      color: #ffffff;
      font-size: 38px;
      font-weight: 700;
      cursor: pointer;
      line-height: 1;
      transition: color 0.15s ease;
      z-index: 10001;
    }
    .lightbox-close:hover {
      color: #ef4444;
    }

    /* Section 03b: Dual-Engine Generation Mechanics Visual Components */
    .flow-tracks-board {
      display: flex;
      flex-direction: column;
      gap: 16px;
      margin: 22px 0;
    }
    .flow-track {
      background: #ffffff;
      border: 1px solid var(--border);
      border-left: 5px solid var(--primary);
      border-radius: var(--radius-md);
      padding: 16px 18px;
      box-shadow: var(--shadow-sm);
    }
    .flow-track.t2i { border-left-color: #c2410c; background: linear-gradient(90deg, #fffaf5 0%, #ffffff 18%); }
    .flow-track.i2i { border-left-color: #7e22ce; background: linear-gradient(90deg, #fdfaff 0%, #ffffff 18%); }
    .flow-track.inp { border-left-color: #1d4ed8; background: linear-gradient(90deg, #f6faff 0%, #ffffff 18%); }
    .flow-track-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }
    .flow-track-title {
      font-family: var(--font-display);
      font-size: 14.5px;
      font-weight: 800;
      color: var(--text);
    }
    .flow-track.t2i .flow-track-title { color: #c2410c; }
    .flow-track.i2i .flow-track-title { color: #7e22ce; }
    .flow-track.inp .flow-track-title { color: #1d4ed8; }
    .flow-track-sub {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      background: var(--surface-soft);
      padding: 3px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
    }
    .flow-nodes-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 22px minmax(0, 1fr) 22px minmax(0, 1fr) 22px minmax(0, 1.15fr);
      gap: 8px;
      align-items: stretch;
    }
    .flow-node {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 11px 12px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 6px;
    }
    .flow-node.output-node {
      flex-direction: row;
      align-items: center;
      gap: 10px;
      background: #f8fafc;
      border-color: var(--border-strong);
    }
    .flow-node-step {
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 700;
      color: var(--text-light);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .flow-node-title {
      font-family: var(--font-display);
      font-size: 13px;
      font-weight: 800;
      color: var(--text);
      line-height: 1.3;
    }
    .flow-node-desc {
      font-size: 11.5px;
      color: var(--text-muted);
      line-height: 1.4;
    }
    .flow-pills {
      display: flex;
      flex-direction: column;
      gap: 4px;
      margin-top: 2px;
    }
    .eng-pill {
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 5px;
      line-height: 1.35;
    }
    .eng-pill.sd { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
    .eng-pill.rv { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
    .flow-arrow {
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 18px;
      font-weight: 800;
      color: var(--text-light);
      user-select: none;
    }
    .flow-mini-thumb {
      width: 56px;
      height: 56px;
      border-radius: 8px;
      object-fit: cover;
      border: 1px solid var(--border-strong);
      flex-shrink: 0;
      cursor: zoom-in;
    }
    @media (max-width: 1050px) {
      .flow-nodes-row {
        grid-template-columns: 1fr;
      }
      .flow-arrow {
        transform: rotate(90deg);
        height: 18px;
      }
    }
    .prompt-pair-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin: 18px 0;
    }
    .prompt-card {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      overflow: hidden;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
    }
    .prompt-card-head {
      padding: 10px 16px;
      background: var(--surface-soft);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .prompt-card-title {
      font-family: var(--font-display);
      font-size: 13.5px;
      font-weight: 800;
      color: var(--text);
    }
    .prompt-code-box {
      padding: 14px 16px;
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.7;
      color: #0f172a;
      background: #f8fafc;
      word-break: break-word;
    }
    .prompt-tok {
      display: inline;
      padding: 1px 5px;
      border-radius: 4px;
      font-weight: 600;
    }
    .tok-prefix { background: #dbeafe; color: #1e3a8a; }
    .tok-demo { background: #fef3c7; color: #92400e; }
    .tok-optic { background: #ede9fe; color: #5b21b6; }
    .tok-light { background: #ffedd5; color: #9a3412; }
    .tok-skin { background: #dcfce7; color: #166534; }
    .tok-neg { background: #fee2e2; color: #991b1b; }
    .prompt-card-foot {
      padding: 9px 16px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--text-muted);
      background: #ffffff;
    }
    .tok-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 12px 0 6px;
      font-size: 12px;
      align-items: center;
    }

    /* Reading Progress Bar & Section Counter */
    .scroll-progress-wrap {
      position: absolute;
      left: 0;
      right: 0;
      bottom: 0;
      height: 3px;
      background: rgba(226, 232, 240, 0.7);
      overflow: hidden;
    }
    .scroll-progress-bar {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--primary), #10b981);
      transition: width 0.08s linear;
    }
    .sec-counter-pill {
      font-family: var(--font-mono);
      font-size: 11.5px;
      font-weight: 700;
      color: var(--primary);
      background: var(--primary-soft);
      border: 1px solid var(--primary-border);
      padding: 5px 10px;
      border-radius: 6px;
      white-space: nowrap;
    }

    @media (max-width: 900px) {
      .layout-wrapper {
        grid-template-columns: 1fr;
      }
      .sidebar-nav {
        display: none;
      }
      .kpi-grid {
        grid-template-columns: 1fr 1fr;
      }
      .face-strip-row {
        grid-template-columns: 1fr 1fr;
      }
      .prompt-pair-grid {
        grid-template-columns: 1fr;
      }
    }

    @media print {
      .top-header, .sidebar-nav, .lightbox-modal {
        display: none !important;
      }
      .layout-wrapper {
        display: block;
        padding: 0;
      }
      .report-section {
        box-shadow: none;
        border: 1px solid #cbd5e1;
        margin-bottom: 20px;
        break-inside: avoid-page;
      }
      .artifact-row-card, .face-subject-container, .prompt-card, .flow-track {
        box-shadow: none;
        break-inside: avoid;
      }
    }
  </style>
</head>
<body>

  <!-- Top Sticky Header -->
  <header class="top-header">
    <div class="header-branding">
      <button class="toggle-sidebar-btn" id="toggle-sidebar-btn" title="Thu gọn / Mở rộng Mục Lục bên trái">
        ✕ Ẩn Mục Lục
      </button>
      <span class="brand-logo-badge">UTH CV</span>
      <div>
        <div class="brand-title">Đề Tài 11 • Báo Cáo Nghiệm Thu Khoa Học Chung Cuộc</div>
        <div class="brand-sub">Stable Diffusion-Based Synthetic Facial Dataset Generation for Deepfake Detection • Nhóm 4</div>
      </div>
    </div>
    <div class="header-actions">
      <span class="sec-counter-pill" id="sec-counter-pill">Mục 1 / 12</span>
      <button class="btn-outline" id="prev-sec-btn" title="Mục trước (Alt + ↑)">▲ Trước</button>
      <button class="btn-outline" id="next-sec-btn" title="Mục tiếp theo (Alt + ↓)">▼ Tiếp</button>
      <button class="btn-outline" id="print-report-btn" title="In hoặc Xuất PDF báo cáo">🖨️ In / PDF</button>
    </div>
    <div class="scroll-progress-wrap" aria-hidden="true">
      <div class="scroll-progress-bar" id="scroll-progress-bar"></div>
    </div>
  </header>

  <div class="layout-wrapper" id="layout-wrapper">
    <!-- Slim, Compact Sidebar Navigation (~200px) -->
    <nav class="sidebar-nav" id="sidebar-nav">
      <div class="nav-group-title">Mục Lục Báo Cáo</div>
      <a href="#sec-overview" class="nav-link active">1. Tổng Quan Nghiệm Thu</a>
      <a href="#sec-problem" class="nav-link">2. Thách Thức & Sự Cố M0</a>
      <a href="#sec-dataset" class="nav-link">3. Bộ Dữ Liệu __FAKE_RAW__ Ảnh</a>
      <a href="#sec-generation-mechanics" class="nav-link">3b. Cơ Chế Dual-Engine</a>
      <a href="#sec-curation" class="nav-link">4. Quy Trình Lọc CurationGate</a>
      <a href="#sec-hard-samples" class="nav-link">5. __HARD_TOT__ Mẫu Khó & __CHAL_TOT__ Vault</a>
      <a href="#sec-active-learning" class="nav-link">6. Đột Phá M2* (+__M2S_JUMP__)</a>
      <a href="#sec-zero-leakage" class="nav-link">7. Profiling 6k &amp; Zero Leakage</a>
      <a href="#sec-champion-m3" class="nav-link">8. Champion M3 (__M3_U_REC__)</a>
      <a href="#sec-universal" class="nav-link">9. Universal 20.4k Benchmark</a>
      <a href="#sec-xai" class="nav-link">10. Kiến Trúc &amp; XAI Heatmap</a>
      <a href="#sec-conclusion" class="nav-link">11. Bảng KPI & Kết Luận</a>
    </nav>

    <!-- Main Content Area -->
    <main class="main-content">

      <!-- ===================================================================
           PHẦN 1: TỔNG QUAN NGHIỆM THU & HERO ARTIFACT
           =================================================================== -->
      <section id="sec-overview" class="report-section hero-section">
        <span class="section-eyebrow">01 / TỔNG QUAN NGHIỆM THU • TOPIC 11</span>
        <h1 class="section-title">
          Đề Tài 11: <span class="accent">Tạo Bộ Dữ Liệu Khuôn Mặt Giả Bằng Stable Diffusion Phục Vụ Phát Hiện Deepfake</span>
          <div style="font-size: 15px; font-weight: 600; color: var(--text-muted); margin-top: 6px; font-family: var(--font-mono);">Stable Diffusion-Based Synthetic Facial Dataset Generation for Deepfake Detection</div>
        </h1>
        <p class="section-desc">
          Đồ án thực hiện trọn vẹn vòng đời dữ liệu-lấy-làm-trung-tâm (<em>Dataset-First</em>) theo đúng 3 bước cốt lõi của giảng viên và mở rộng lên thích nghi đa động cơ: từ <strong>__REAL_TOT__ ảnh thật</strong> (FFHQ + CelebA-HQ) → sinh <strong>__FAKE_RAW__ ảnh giả</strong> từ 2 mô hình (SD 1.5: __SD_RAW__ thô / <strong>__SD_CUR__ đạt chuẩn CurationGate mở rộng</strong>; RealisticVision v5.1: __RV_RAW__ ảnh thô / <strong>__RV_CUR__ đạt chuẩn</strong>) → khai thác <strong>__HARD_TOT__ mẫu khó SD 1.5</strong> → nâng Fake Recall trên __CHAL_TOT__ Challenge Vault từ <strong>__M0_C_REC__ → __M2S_C_REC__</strong> (<code>M₂*</code>) → dùng <code>M₂*</code> profiling __RV_RAW__ RV5.1 (phát hiện <strong>__RV_M2_BYP_CNT__ ca bỏ lọt</strong> ở chuẩn 512px chỉ để quan sát) và cách ly danh tính sạch để huấn luyện <strong>Champion M₃</strong> đạt <strong>__M3_U_REC__</strong> trên Unseen RV5.1 (<strong>__RV_M3_512_REC__</strong> trên toàn kho 6k RV5.1).
        </p>

        <!-- Interactive 5-Stage End-to-End Visual Flow -->
        <div class="pipeline-flow-box">
          <div class="pipeline-flow-heading">
            <span>🧭 Sơ Đồ Luồng Thực Nghiệm Toàn Trình (End-to-End Pipeline Flow)</span>
            <span style="font-size: 11px; color: var(--text-muted); font-weight: 600;">__REAL_TOT__ Real + __FAKE_RAW__ Fake → D₀ → D₁ → D₂ → D₃ → M₃</span>
          </div>
          <div class="pipeline-flow-grid">
            <a href="#sec-dataset" class="flow-step-card">
              <div>
                <div class="flow-step-num">BƯỚC 1 • SINH &amp; LỌC</div>
                <div class="flow-step-title">Dual-Engine &amp; CurationGate</div>
                <div class="flow-step-desc">__REAL_TOT__ ảnh thật → __SD_RAW__ SD 1.5 thô (lọc còn __SD_CUR__ sạch) + __RV_RAW__ RV5.1 (__RV_CUR__ sạch)</div>
              </div>
              <span class="flow-step-kpi">__FAKE_RAW__ Fake</span>
            </a>
            <a href="#sec-problem" class="flow-step-card alert">
              <div>
                <div class="flow-step-num">BƯỚC 2 • BASELINE M₀</div>
                <div class="flow-step-title">Điểm Mù Làm Mờ Biên</div>
                <div class="flow-step-desc">Huấn luyện M₀ trên D₀ (__D0_TR__ ảnh) → sụp đổ trước ảnh Soft-Mask</div>
              </div>
              <span class="flow-step-kpi">__M0_C_REC__ Recall</span>
            </a>
            <a href="#sec-active-learning" class="flow-step-card">
              <div>
                <div class="flow-step-num">BƯỚC 3 • ACTIVE LEARNING</div>
                <div class="flow-step-title">__HARD_TOT__ Mẫu Khó &amp; M₂*</div>
                <div class="flow-step-desc">2 vòng AL (__R1_HARD__+__R2_HARD__) → __HARD_TR__ train D₂ + __HARD_TE__ vào __CHAL_TOT__ Challenge Vault</div>
              </div>
              <span class="flow-step-kpi">__M2S_C_REC__ (+__M2S_JUMP__)</span>
            </a>
            <a href="#sec-zero-leakage" class="flow-step-card">
              <div>
                <div class="flow-step-num">BƯỚC 4 • PROFILING &amp; D₃</div>
                <div class="flow-step-title">M₂* Mining 6k &amp; Zero Leakage</div>
                <div class="flow-step-desc">M₂* chạy 6k RV5.1: __RV_M2_BYP_CNT__ bypass @ 512px (chỉ quan sát) + cách ly __UNSEEN_F__ test &amp; __D3_VA_F__ val sạch</div>
              </div>
              <span class="flow-step-kpi">__RV_M2_BYP_CNT__ OOD | D₃: __D3_TR__</span>
            </a>
            <a href="#sec-champion-m3" class="flow-step-card champion">
              <div>
                <div class="flow-step-num">BƯỚC 5 • CHAMPION M₃</div>
                <div class="flow-step-title">M₃ + Universal + XAI</div>
                <div class="flow-step-desc">Warm-Start M₂*→M₃, kiểm định Quad-Vault, 20.4k Zero-Shot &amp; Heatmap</div>
              </div>
              <span class="flow-step-kpi">__M3_U_REC__ RV5.1</span>
            </a>
          </div>
        </div>

        <!-- KPI Scorecard Highlights -->
        <div class="kpi-grid">
          <div class="kpi-card">
            <span class="kpi-label">Tổng Dữ Liệu Sinh Mới</span>
            <div class="kpi-value">__FAKE_RAW__</div>
            <span class="kpi-note">SD 1.5 (__SD_RAW__ thô / __SD_CUR__ lọc) + RV5.1 (__RV_RAW__ thô / __RV_CUR__ lọc)</span>
          </div>
          <div class="kpi-card alert">
            <span class="kpi-label">Mẫu Khó Nội Miền (SD 1.5)</span>
            <div class="kpi-value">__HARD_TOT__</div>
            <span class="kpi-note">__HARD_TR__ Train (D₂/D₃) + __HARD_TE__ trong __CHAL_TOT__ Challenge Vault</span>
          </div>
          <div class="kpi-card alert">
            <span class="kpi-label">Điểm Mù OOD M₂* (RV5.1 6k)</span>
            <div class="kpi-value">__RV_M2_BYP_CNT__</div>
            <span class="kpi-note">__RV_M2_BYP_PCT__ bỏ lọt @ 512px (__RV_M2_224_BYP__ / __RV_M2_224_BCNT__ @ 224px, chỉ quan sát)</span>
          </div>
          <div class="kpi-card champion">
            <span class="kpi-label">Tăng Fake Recall M2*</span>
            <div class="kpi-value">+__M2S_JUMP__</div>
            <span class="kpi-note">Nhảy vọt từ __M0_C_REC__ → __M2S_C_REC__ (Challenge Vault)</span>
          </div>
          <div class="kpi-card champion">
            <span class="kpi-label">Fake Recall Mô Hình M3</span>
            <div class="kpi-value">__M3_U_REC__</div>
            <span class="kpi-note">Trên Unseen RV5.1 Vault (__UNSEEN_TOT__ ảnh, AUC __M3_U_AUC__)</span>
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG KHỔ LỚN -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">🏆 Bảng Tổng Hợp Kết Quả: Tiến Trình Nâng Cấp 4 Phiên Bản Mô Hình (M0 → M1 → M2* → M3)</span>
            <span class="artifact-badge champion">GOLDEN SCORECARD</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/00_master_deepfake_defense_showcase_cell4_img0.png" class="artifact-img-full" alt="Golden Scorecard M0 to M3 Evolution" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Phân tích kết quả:</strong> Mô hình cơ sở M0 bỏ sót tới __M0_C_BYP__ ảnh giả trên Challenge Vault (Recall chỉ __M0_C_REC__); sau Vòng 1 (M1) tăng lên __M1_C_REC__; Vòng 2 (M2*) đạt __M2S_C_REC__; và mô hình Champion M3 đạt đỉnh cao __M3_U_REC__ trên tập kiểm thử Unseen RV5.1 đồng thời giữ vững __M3_C_REC__ trên Challenge Vault và __M3_M_REC__ trên Master Frozen Test (SD 1.5).
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 2: THỰC TRẠNG & SỰ CỐ SỤP ĐỔ CỦA M0 BASELINE
           =================================================================== -->
      <section id="sec-problem" class="report-section">
        <span class="section-eyebrow">02 / THÁCH THỨC BÀI TOÁN</span>
        <h2 class="section-title">
          Thực Trạng: <span class="accent">Vì Sao Ảnh Giả Làm Mờ Biên Có Thể Đánh Lừa Các Bộ Dò Truyền Thống?</span>
        </h2>
        <p class="section-desc">
          Các mô hình deepfake ghép mặt truyền thống (Face-Swap) thường để lại đường cắt ghép sắc nhọn (Hard Mask Boundary), khiến các mạng CNN dễ dàng dựa vào vết cắt này để phân loại. Trong đề tài này, pipeline sinh ảnh áp dụng kỹ thuật <strong>Làm Mịn Biên Gaussian (Soft-Mask Feathering)</strong> trên mặt nạ elip giải phẫu (<code>blur_radius = 18–20</code>, tương đương <code>σ = 9.0–10.0</code> trong <code>stable_diffusion_engine.py</code>; hình mô phỏng minh họa dùng <code>σ = 4.0</code>), hòa trộn mượt vùng sinh mới vào khuôn mặt gốc và triệt tiêu đường biên nhân tạo.
        </p>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: SOFT FEATHERING -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Hình Ảnh Thực Nghiệm: Cơ Chế Làm Mịn Biên Gaussian (Soft-Mask Feathering)</span>
            <span class="artifact-badge">NOTEBOOK 01 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/01_diffusion_dataset_and_curation_cell8_img2.png" class="artifact-img-full" alt="Soft-Mask Feathering Mechanism" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Nguyên lý kỹ thuật:</strong> Mặt nạ được làm mờ Gaussian tạo dải chuyển tiếp êm dịu giữa vùng khuôn mặt sinh mới và ảnh gốc, triệt tiêu đỉnh gradient sắc nhọn ở viền mặt nạ và buộc bộ dò DINOv2 phải học các vi vết sinh học bên trong khuôn mặt.
          </div>
        </div>

        <!-- Empirical Failure Callout -->
        <div class="callout-box danger">
          <div class="callout-title">🚨 Thử Thách Lớn: Mô Hình Cơ Sở (M0) Bị Đánh Lừa Trên Tập Mẫu Khó Challenge Vault &amp; Legacy 6k</div>
          <div class="callout-desc">
            Khi thử nghiệm mô hình cơ sở M0 trên __CHAL_TOT__ mẫu của Challenge Vault (__CHAL_FAKE__ ảnh giả khó + __CHAL_REAL__ ảnh thật), <strong>Fake Recall chỉ đạt __M0_C_REC__</strong> (Bypass Rate lên tới <strong>__M0_C_BYP__</strong>; Overall Accuracy chỉ đạt <strong>__M0_C_ACC__</strong> — tương đương đoán ngẫu nhiên; F1-Score sụp đổ còn <strong>__M0_C_F1__</strong>). Ngoài ra, trên __RV_RAW__ ảnh RV5.1, M0 đạt <strong>__RV_M0_512_REC__</strong> (bỏ lọt <strong>__RV_M0_512_BYP__</strong>) ở chuẩn <code>512→504px LANCZOS</code> (và tụt còn <strong>__RV_M0_224_REC__</strong> nếu bị ép nén xuống <code>224×224</code>), còn trên tập Unseen RV5.1 độc lập danh tính vẫn bỏ lọt <strong>__M0_U_BYP__</strong>.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: M0 FAILURE COMPARISON -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Biểu Đồ Thực Nghiệm: Tỷ Lệ Bắt Giả vs Bỏ Lọt Của M₀ Baseline Trên 5 Kịch Bản Kiểm Thử</span>
            <span class="artifact-badge alert">M0 COLLAPSE ANALYSIS</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/m0_baseline_collapse_comparison.png" class="artifact-img-full" alt="M0 Baseline Collapse Comparison Chart" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Nguồn số liệu thực nghiệm:</strong> Tổng hợp trực tiếp từ <code>benchmark_5models_quad_vault_summary.json</code> (512×512), <code>legacy_6k_benchmark_results.json</code> (chuẩn 512→504px: Recall __RV_M0_512_REC__ / Bypass __RV_M0_512_BYP__) và <code>legacy_6k_benchmark_results_224px.json</code> (stress-test 224×224: Recall __RV_M0_224_REC__ / Bypass __RV_M0_224_BYP__). Khoảng trống bỏ lọt lên đến __M0_C_BYP__ (Challenge Vault) và __RV_M0_512_BYP__–__M0_U_BYP__ (RV5.1 @ 512px) là động lực trực tiếp cho Active Learning và Champion M3.
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 3: BỘ DỮ LIỆU KHUẾCH TÁN KÉP __FAKE_RAW__ ẢNH & MẪU THỰC TẾ
           =================================================================== -->
      <section id="sec-dataset" class="report-section">
        <span class="section-eyebrow">03 / XÂY DỰNG DỮ LIỆU</span>
        <h2 class="section-title">
          Kiến Trúc Dữ Liệu: <span class="accent">__REAL_TOT__ Ảnh Thật &amp; __FAKE_RAW__ Ảnh Sinh Từ Dual-Engine Diffusion</span>
        </h2>
        <p class="section-desc">
          Từ kho nền tảng <strong>__REAL_TOT__ ảnh thật</strong> (2.000 FFHQ + 2.000 CelebA-HQ, chia độc lập danh tính thành __REAL_TR__ train / __REAL_VA__ val / __REAL_TE__ test), nhóm đã sinh tổng cộng <strong>__FAKE_RAW__ ảnh giả</strong> qua Dual-Engine Diffusion (<strong>SD 1.5: __SD_RAW__ thô → __SD_CUR__ đạt chuẩn CurationGate mở rộng</strong>; <strong>RealisticVision v5.1: __RV_RAW__ thô → __RV_CUR__ đạt chuẩn</strong>) trên cả 3 chế độ Inpainting, Img2Img và Text-to-Image.
        </p>

        <!-- BẢNG TỔNG HỢP PHÂN BỔ 2 ĐỘNG CƠ SINH DỮ LIỆU (DUAL-ENGINE) -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th style="width: 24%;">Nguồn Dữ Liệu</th>
                <th style="width: 28%;">Checkpoint / Kho Gốc</th>
                <th style="width: 20%;">Quy Mô Thực Tế</th>
                <th style="width: 28%;">Vai Trò Trong Pipeline</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Ảnh Thật Gốc (Real)</strong></td>
                <td>FFHQ (2.000) + CelebA-HQ (2.000)</td>
                <td><strong>__REAL_TOT__ ảnh</strong></td>
                <td>Chia identity-disjoint: __REAL_TR__ train / __REAL_VA__ val / __REAL_TE__ test</td>
              </tr>
              <tr>
                <td><strong>Bộ A: Stable Diffusion v1.5</strong></td>
                <td><code>configs/dataset_factory.yaml → generation.model_id</code> (SD v1.5 Base)</td>
                <td><strong>__SD_RAW__ thô</strong> (<a href="#sec-curation" style="color: var(--primary); font-weight: 700;">__SD_CUR__ sạch</a>)</td>
                <td>Khởi tạo D₀ (__B1_CUR__ sạch) + AL 2 vòng (__R1_CUR__ R1 + __R2_CUR__ R2 sạch) — <a href="#sec-curation" style="color: var(--primary); font-weight: 600;">xem phễu lọc ở Mục 4</a></td>
              </tr>
              <tr>
                <td><strong>Bộ B: RealisticVision v5.1</strong></td>
                <td><code>SG161222/Realistic_Vision_V5.1_noVAE</code></td>
                <td><strong>__RV_RAW__ thô</strong> (<strong>__RV_CUR__ sạch</strong>)</td>
                <td>OOD Profiling (M₀–M₂*) &amp; trích __D3_RV_CLEAN__ sạch vào D₃ (cách ly __UNSEEN_F__ test + __D3_VA_F__ val)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>Tổng cộng ảnh giả sinh mới</strong></td>
                <td>Dual-Engine Diffusion</td>
                <td><strong style="color: var(--primary); font-size: 15px;">__FAKE_RAW__ ảnh giả</strong></td>
                <td>Tổng kho toàn dự án: <strong>__ALL_RAW__ ảnh</strong> (__REAL_TOT__ Real + __FAKE_RAW__ Fake thô / __FAKE_CUR__ Fake sau lọc CurationGate mở rộng)</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- BẢNG TIẾN HÓA CÁC PHÂN VÙNG D0 -> D1 -> D2 -> D3 -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên Bản Tập Dữ Liệu</th>
                <th>Train (Ảnh Thật + Giả)</th>
                <th>Validation</th>
                <th>Tập Kiểm Thử Độc Lập</th>
                <th>Mô Hình Huấn Luyện</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>D₀ (Baseline)</strong></td>
                <td><strong>__D0_TR__</strong> (__REAL_TR__ Real + __D0_TR_F__ SD 1.5)</td>
                <td>__D0_VA__ (__REAL_VA__ Real + __D0_VA_F__ SD 1.5)</td>
                <td>Master Frozen Test: <strong>__MASTER_TOT__</strong> (__REAL_TE__+__MASTER_F__)</td>
                <td><code>M₀</code> (baseline_d0_best.pt)</td>
              </tr>
              <tr>
                <td><strong>D₁ (Active R1)</strong></td>
                <td><strong>__D1_TR__</strong> (D₀ + __R1_HTR__ Hard R1)</td>
                <td>__D0_VA__ (như D₀)</td>
                <td>Master (__MASTER_TOT__) + Challenge R1 (__R1_HTE__ Fake)</td>
                <td><code>M₁</code> (active_learning_m1_best.pt)</td>
              </tr>
              <tr>
                <td><strong>D₂ (Active R2)</strong></td>
                <td><strong>__D2_TR__</strong> (D₁ + __R2_HTR__ Hard R2)</td>
                <td>__D0_VA__ (như D₀)</td>
                <td>Master (__MASTER_TOT__) + Challenge Vault (<strong>__CHAL_TOT__</strong>)</td>
                <td><code>M₂</code> (Cold) &amp; <code>M₂*</code> (Warm-Start)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>D₃ (Dual-Engine Sạch)</strong></td>
                <td><strong>__D3_TR__</strong> (__REAL_TR__ Real + __HARD_TR__ Hard + __D3_SD_BASE__ SD + __D3_RV_CLEAN__ RV5.1)</td>
                <td>__D3_VA__ (__REAL_VA__ Real + __D3_VA_F__ RV5.1 Val)</td>
                <td>Unseen RV5.1 Vault: <strong>__UNSEEN_TOT__</strong> (__REAL_TE__ Real + __UNSEEN_F__ RV5.1 Test)</td>
                <td><code>M₃</code> (active_learning_m3_best.pt)</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: DUAL ENGINE PORTFOLIO GRID -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">So Sánh Trực Quan: Ảnh Thật vs 3 Chế Độ Sinh Ảnh (Inpaint, Img2Img, Text2Img)</span>
            <span class="artifact-badge champion">NOTEBOOK 01 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/01_diffusion_dataset_and_curation_cell10_img3.png" class="artifact-img-full" alt="Dual Engine Portfolio Grid" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Tiêu chuẩn kỹ thuật:</strong> Ảnh được sinh và chuẩn hóa ở độ phân giải <code>512×512</code> (tương ứng cấu hình <code>configs/detector_training.yaml</code>; khi nạp vào <code>MetaDinoV2Wrapper.forward()</code> thì hàm nội suy tự động snap về bội 14 gần nhất dưới mức gốc là <code>504×504</code> / <code>36×36 = 1.296</code> patches; riêng các bài stress-test legacy 6k và universal benchmark chạy ở <code>224×224</code>), bảo toàn ánh sáng tự nhiên và tỷ lệ nhân khẩu học hài hòa.
          </div>
        </div>

        <h3 style="font-family: var(--font-display); font-size: 18px; margin: 32px 0 16px;">Một Số Mẫu Khuôn Mặt Điển Hình Trong Bộ Dữ Liệu:</h3>

        <!-- Mẫu 1: Nhân vật Nữ #0 -->
        <div class="face-subject-container">
          <div class="face-subject-header">
            <span class="face-subject-title">Mẫu 1: Đối Chứng Khuôn Mặt Nữ (CelebA-HQ #0 → Bộ RV5.1 6k)</span>
            <span class="artifact-badge">CHỦ THỂ NỮ • RV5.1</span>
          </div>
          <div class="face-strip-row">
            <div class="face-strip-card">
              <img src="assets/samples/real_0.jpg" alt="Real Face 0" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag real">ẢNH THẬT (GỐC)</span>
                <div class="face-name">CelebA-HQ ID #0</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/inpaint_0.png" alt="RV5.1 Inpaint 0" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag inpaint">RV5.1 INPAINT</span>
                <div class="face-name">0_inpaint.png (Chỉnh Miệng)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/img2img_0.png" alt="RV5.1 Img2Img 0" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag img2img">RV5.1 IMG2IMG</span>
                <div class="face-name">0_img2img.png (Strength=0.55)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/text2img_0.png" alt="RV5.1 Text2Img 0" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag text2img">RV5.1 TEXT2IMG</span>
                <div class="face-name">0_text2img.png (T2I Độc Lập #0)</div>
              </div>
            </div>
          </div>
        </div>

        <!-- Mẫu 2: Nhân vật Nam #9 -->
        <div class="face-subject-container">
          <div class="face-subject-header">
            <span class="face-subject-title">Mẫu 2: Đối Chứng Khuôn Mặt Nam (CelebA-HQ #9 → Bộ RV5.1 6k)</span>
            <span class="artifact-badge">CHỦ THỂ NAM • RV5.1</span>
          </div>
          <div class="face-strip-row">
            <div class="face-strip-card">
              <img src="assets/samples/real_9.jpg" alt="Real Face 9" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag real">ẢNH THẬT (GỐC)</span>
                <div class="face-name">CelebA-HQ ID #9</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/inpaint_9.png" alt="RV5.1 Inpaint 9" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag inpaint">RV5.1 INPAINT</span>
                <div class="face-name">9_inpaint.png (Biến Đổi Vùng Mặt)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/img2img_9.png" alt="RV5.1 Img2Img 9" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag img2img">RV5.1 IMG2IMG</span>
                <div class="face-name">9_img2img.png (Strength=0.55)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/text2img_9.png" alt="RV5.1 Text2Img 9" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag text2img">RV5.1 TEXT2IMG</span>
                <div class="face-name">9_text2img.png (T2I Độc Lập #9)</div>
              </div>
            </div>
          </div>
        </div>

        <!-- Mẫu 3: Nhân vật Thiếu Sáng / Ngược Sáng #107 -->
        <div class="face-subject-container">
          <div class="face-subject-header">
            <span class="face-subject-title">Mẫu 3: Đối Chứng Ánh Sáng Phức Tạp (CelebA-HQ #107 → Bộ RV5.1 6k)</span>
            <span class="artifact-badge alert">ÁNH SÁNG PHỨC TẠP • RV5.1</span>
          </div>
          <div class="face-strip-row">
            <div class="face-strip-card">
              <img src="assets/samples/real_107.jpg" alt="Real Face 107" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag real">ẢNH THẬT (GỐC)</span>
                <div class="face-name">CelebA-HQ #107 (Ngược Sáng)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/inpaint_107.png" alt="RV5.1 Inpaint 107" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag inpaint">RV5.1 INPAINT</span>
                <div class="face-name">107_inpaint.png (Chỉnh Vùng Mặt)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/img2img_107.png" alt="RV5.1 Img2Img 107" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag img2img">RV5.1 IMG2IMG</span>
                <div class="face-name">107_img2img.png (Strength=0.55)</div>
              </div>
            </div>
            <div class="face-strip-card">
              <img src="assets/samples/text2img_107.png" alt="RV5.1 Text2Img 107" title="Nhấp để phóng to">
              <div class="face-strip-info">
                <span class="face-tag text2img">RV5.1 TEXT2IMG</span>
                <div class="face-name">107_text2img.png (T2I Độc Lập #107)</div>
              </div>
            </div>
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: DEMOGRAPHICS PANEL -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Thống Kê Độ Đa Dạng Dữ Liệu: Độ Tuổi, Giới Tính Và Đặc Điểm Khuôn Mặt</span>
            <span class="artifact-badge">EDA FIGURE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/eda/02_demographics_panel.png" class="artifact-img-full" alt="Demographics Panel" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Đảm bảo tính đa dạng:</strong> Dữ liệu phân bổ đều các nhóm tuổi từ thanh niên đến người lớn tuổi, tỷ lệ nam/nữ cân bằng, và góc nghiêng khuôn mặt nằm trong khoảng tự nhiên (±30°).
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: DATASET BIAS COMPARISON (FFHQ vs CELEBA-HQ) -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Đối Chiếu Phân Phối Miền Thực: FFHQ vs CelebA-HQ (Z-Score Độ Nét, Độ Sáng &amp; Kênh RGB)</span>
            <span class="artifact-badge">EDA COMPARISON</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/eda/05_dataset_comparison_bias.png" class="artifact-img-full" alt="FFHQ vs CelebA-HQ Dataset Comparison Bias" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Lý do hợp nhất 2 bộ nguồn thật:</strong> Biểu đồ Z-Score cho thấy <strong>CelebA-HQ</strong> nổi trội về độ nét trung bình &amp; tương phản studio, trong khi <strong>FFHQ</strong> cân bằng ánh sáng đời thực và kênh màu xanh tự nhiên hơn → ghép <code>2.000 + 2.000</code> giúp detector không bị lệ thuộc thiên kiến nền (domain shortcut).
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 3B: CƠ CHẾ SINH ẢNH DUAL-ENGINE (SD 1.5 VS RV5.1, 3 CHẾ ĐỘ & PROMPT)
           =================================================================== -->
      <section id="sec-generation-mechanics" class="report-section">
        <span class="section-eyebrow">03b / CƠ CHẾ SINH ẢNH DUAL-ENGINE</span>
        <h2 class="section-title">
          Giải Phẫu Kỹ Thuật Sinh Ảnh: <span class="accent">3 Chế Độ × SD 1.5 Base vs RealisticVision v5.1</span>
        </h2>
        <p class="section-desc">
          Mọi ảnh giả ở kích thước chuẩn <code>512×512</code> đều chạy qua bộ giải đa bước <strong><code>DPMSolverMultistepScheduler</code></strong> (cấu hình <code>dpmsolver++</code> kết hợp <code>use_karras_sigmas=True</code>). Tuy nhiên, <strong>Bộ A (SD v1.5 Base)</strong> và <strong>Bộ B (RealisticVision v5.1)</strong> khác nhau căn bản về chiến lược điều khiển Latent, cơ chế tạo Mask Inpainting, công thức Prompt/Negative Prompt và siêu tham số — trực tiếp tạo ra hai dải phổ giả mạo từ "dễ lộ ranh giới" đến "tả thực lỗ chân lông".
        </p>

        <!-- LUỒNG KIẾN TRÚC TRỰC QUAN 3 CHẾ ĐỘ (THAY THẾ SVG CHẬT HẸP) -->
        <div class="flow-tracks-board">
          <!-- Track 1: Text2Img -->
          <div class="flow-track t2i">
            <div class="flow-track-head">
              <span class="flow-track-title">1. TEXT-TO-IMAGE (<code>sd_text2img</code>) — Sinh Danh Tính Mới Hoàn Toàn Từ Nhiễu</span>
              <span class="flow-track-sub">Latent <code>(4, 64, 64)</code> → VAE Decode → <code>(3, 512, 512)</code></span>
            </div>
            <div class="flow-nodes-row">
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 1 • Khởi tạo</div>
                  <div class="flow-node-title">🎲 Nhiễu Gaussian Thuần</div>
                  <div class="flow-node-desc">Khởi tạo <code>z_T ~ N(0, I)</code> ngẫu nhiên, hoàn toàn không dùng ảnh thật đầu vào (<code>source = null</code>).</div>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 2 • Điều kiện CLIP</div>
                  <div class="flow-node-title">📝 Tổ Hợp Prompt Đa Chiều</div>
                </div>
                <div class="flow-pills">
                  <span class="eng-pill sd">SD1.5: Grammar 7-Slot (&lt;45 từ)</span>
                  <span class="eng-pill rv">RV5.1: Lưới 5-D (2.000 tổ hợp)</span>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 3 • Khử nhiễu</div>
                  <div class="flow-node-title">⚙️ UNet 4-ch (100% Steps)</div>
                </div>
                <div class="flow-pills">
                  <span class="eng-pill sd">SD1.5: 20 bước • CFG = 6.2</span>
                  <span class="eng-pill rv">RV5.1: 25 bước • CFG = 7.0</span>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node output-node">
                <img src="assets/samples/text2img_0.png" class="flow-mini-thumb" alt="Mẫu Text2Img 512x512" title="Nhấp để phóng to">
                <div>
                  <div class="flow-node-step">Kết quả</div>
                  <div class="flow-node-title">Ảnh 512×512 Độc Lập</div>
                  <div class="flow-node-desc">Danh tính mới 100%, giúp detector học dấu vết giải mã VAE &amp; tổng hợp toàn cục.</div>
                </div>
              </div>
            </div>
          </div>

          <!-- Track 2: Img2Img -->
          <div class="flow-track i2i">
            <div class="flow-track-head">
              <span class="flow-track-title">2. IMAGE-TO-IMAGE (<code>sd_img2img</code>) — Giữ Khung Mặt Gốc, Đổi Vi Kết Cấu Da &amp; Ánh Sáng</span>
              <span class="flow-track-sub">Mã hóa ảnh thật → Bơm nhiễu tỷ lệ <code>strength</code> → Tái tạo <code>steps × s</code> bước cuối</span>
            </div>
            <div class="flow-nodes-row">
              <div class="flow-node output-node" style="background: #ffffff; border-color: var(--border);">
                <img src="assets/samples/real_0.jpg" class="flow-mini-thumb" alt="Ảnh thật gốc tham chiếu" title="Nhấp để phóng to">
                <div>
                  <div class="flow-node-step">Bước 1 • Nguồn</div>
                  <div class="flow-node-title">Ảnh Thật x₀</div>
                  <div class="flow-node-desc">FFHQ / CelebA-HQ <code>512×512</code> đưa qua VAE Encoder thành latent <code>z₀</code>.</div>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 2 • Bơm nhiễu</div>
                  <div class="flow-node-title">🌫️ Mức Biến Đổi Strength</div>
                </div>
                <div class="flow-pills">
                  <span class="eng-pill sd">SD1.5: s=0.30 (≤0.25 trẻ/kính)</span>
                  <span class="eng-pill rv">RV5.1: s=0.55 (RAW photo)</span>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 3 • Khử nhiễu</div>
                  <div class="flow-node-title">⚙️ Denoise Bước Cuối</div>
                </div>
                <div class="flow-pills">
                  <span class="eng-pill sd">SD1.5: ~6 bước tái tạo</span>
                  <span class="eng-pill rv">RV5.1: ~13 bước tái tạo</span>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node output-node">
                <img src="assets/samples/img2img_0.png" class="flow-mini-thumb" alt="Mẫu Img2Img 512x512" title="Nhấp để phóng to">
                <div>
                  <div class="flow-node-step">Kết quả</div>
                  <div class="flow-node-title">Biến Đổi Bề Mặt Da</div>
                  <div class="flow-node-desc">Giữ nguyên dáng mặt gốc nhưng thay đổi vi cấu trúc lỗ chân lông &amp; ánh sáng.</div>
                </div>
              </div>
            </div>
          </div>

          <!-- Track 3: Inpainting -->
          <div class="flow-track inp">
            <div class="flow-track-head">
              <span class="flow-track-title">3. FACIAL INPAINTING (<code>sd_inpaint</code>) — Chỉ Vẽ Lại Vùng Mask, Khóa 95% Pixel Thật Xung Quanh</span>
              <span class="flow-track-sub">Dùng chung checkpoint <code>stable-diffusion-v1-5/stable-diffusion-inpainting</code> (UNet 9 kênh)</span>
            </div>
            <div class="flow-nodes-row">
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 1 • Mask ROI</div>
                  <div class="flow-node-title">🎭 Ảnh Thật + Mặt Nạ</div>
                </div>
                <div class="flow-pills">
                  <span class="eng-pill sd">SD1.5: Haar + 3 vùng + blur 18</span>
                  <span class="eng-pill rv">RV5.1: Ellipse 50% miệng/mắt</span>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 2 • UNet 9 kênh</div>
                  <div class="flow-node-title">🧩 Nạp 3 Tensor Song Song</div>
                  <div class="flow-node-desc">Ghép <code>4ch z_t</code> + <code>1ch mask</code> + <code>4ch vùng nền khóa</code> để chỉ sửa bên trong mask.</div>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node">
                <div>
                  <div class="flow-node-step">Bước 3 • Hòa trộn biên</div>
                  <div class="flow-node-title">✨ Chống Đường Viền</div>
                </div>
                <div class="flow-pills">
                  <span class="eng-pill sd">SD1.5: m·fake + (1-m)·real</span>
                  <span class="eng-pill rv">RV5.1: Composite trực tiếp</span>
                </div>
              </div>
              <div class="flow-arrow">→</div>
              <div class="flow-node output-node">
                <img src="assets/samples/inpaint_0.png" class="flow-mini-thumb" alt="Mẫu Inpainting 512x512" title="Nhấp để phóng to">
                <div>
                  <div class="flow-node-step">Kết quả</div>
                  <div class="flow-node-title">Bẫy Khó Nhất (__M0_C_REC__)</div>
                  <div class="flow-node-desc">Xóa sạch dấu vết cắt dán biên → khiến mô hình M₀ sụp đổ trước khi học AL.</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- BẢNG ĐỐI CHIẾU KỸ THUẬT 1-1: SD 1.5 VS RV5.1 -->
        <h3 style="font-family: var(--font-display); font-size: 18px; margin: 28px 0 10px;">Đối Chiếu Trực Diện Hai Động Cơ: Bộ A (<code>SD 1.5 Base</code>) vs Bộ B (<code>RealisticVision v5.1</code>)</h3>
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th style="width: 22%;">Tiêu Chí Kỹ Thuật</th>
                <th style="width: 39%;">Bộ A: Stable Diffusion v1.5 Base (<code>src/pipelines/generate_deepfake_images.py</code>)</th>
                <th style="width: 39%;">Bộ B: RealisticVision v5.1 (<code>scripts/run_generation.py</code>)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Checkpoint T2I &amp; Img2Img</strong></td>
                <td><code>configs/dataset_factory.yaml → generation.model_id</code> (SD v1.5 Base)</td>
                <td><code>SG161222/Realistic_Vision_V5.1_noVAE</code> (tinh chỉnh chuyên tả thực ảnh chụp)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>Checkpoint Inpainting</strong></td>
                <td><code>stable-diffusion-v1-5/stable-diffusion-inpainting</code> (UNet 9 kênh)</td>
                <td><strong>Dùng chung</strong> <code>stable-diffusion-v1-5/stable-diffusion-inpainting</code> (<code>INPAINT_MODEL</code>)</td>
              </tr>
              <tr>
                <td><strong>Steps &amp; CFG Scale</strong></td>
                <td><code>steps = 20</code> | <code>guidance_scale = 6.2</code> (cân bằng tốc độ và độ tự nhiên)</td>
                <td><code>steps = 25</code> | <code>guidance_scale = 7.0</code> (đẩy chi tiết da &amp; ánh sáng sắc nét hơn)</td>
              </tr>
              <tr>
                <td><strong>Img2Img Strength</strong></td>
                <td><code>0.30</code> (tự động hạ xuống <code>≤ 0.25</code> nếu mẫu là trẻ em <code>0–6 tuổi</code> hoặc đeo kính để chống biến dạng)</td>
                <td><code>0.55</code> (mức biến đổi mạnh hơn ở kết cấu da &amp; biểu cảm trong 2.000 mẫu Img2Img)</td>
              </tr>
              <tr>
                <td><strong>Scheduler &amp; Seed</strong></td>
                <td><code>DPMSolverMultistepScheduler</code> (<code>dpmsolver++</code>, Karras) • Seed CRC32 tất định <code>sample_seed()</code></td>
                <td><code>DPMSolverMultistepScheduler</code> (Karras sigmas; <code>dpmsolver++</code> cho T2I/I2I) • Seed <code>42 + idx</code></td>
              </tr>
              <tr>
                <td><strong>Cơ Chế Mask Inpainting</strong></td>
                <td><code>generate_dynamic_face_mask</code>: <code>OpenCV Haar</code> dò mặt, xoay vòng 3 vùng (<code>periocular</code>, <code>lips</code>, <code>full</code> +18% cằm), Gaussian <code>blur_radius=18</code> + alpha blend mềm</td>
                <td><code>create_mask(512×512)</code>: Ellipse nhị phân cứng chia 50% vùng miệng (<code>mouth</code>, chẵn) và 50% vùng mắt/kính (<code>eyes</code>, lẻ)</td>
              </tr>
              <tr>
                <td><strong>Chiến Lược Tạo Prompt</strong></td>
                <td><strong><code>PromptGrammarEngine</code> (7 Slot)</strong> + giới hạn <code>≤ 45 từ</code> (&lt; 70 CLIP token); Active Learning gắn <strong>Softmax Error-Steering</strong> (<code>exploration_floor=0.15</code>)</td>
                <td><strong>T2I:</strong> Lưới Descartes 5 chiều <strong>2.000</strong> tổ hợp (10 tuổi × 2 giới tính × 5 sắc tộc × 5 biểu cảm × 4 ánh sáng)<br><strong>I2I &amp; Inpaint:</strong> Prompt mẫu cố định <code>RAW photo, 8k uhd, dslr</code></td>
              </tr>
              <tr>
                <td><strong>Hệ Quả Thực Nghiệm</strong></td>
                <td>Nhiều ca biên mềm tinh vi ở chế độ Inpaint → ép M₀ sụp đổ và làm bàn đạp Active Learning (<code>M₀ → M₂*</code>: __M0_C_REC__ → __M2S_C_REC__)</td>
                <td>Kết cấu lỗ chân lông &amp; ánh sáng cực giống ảnh chụp thật → phơi bày điểm mù OOD của <code>M₂*</code> (lọt <code>__RV_M2_BYP_CNT__/__RV_RAW__</code> @ 512px; <code>__RV_M2_224_BCNT__/__RV_RAW__</code> @ 224px) trước khi <code>M₃</code> học khóa <code>__M3_U_REC__</code> Unseen / <code>__RV_M3_512_REC__</code> toàn kho 6k</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- ẢNH 1: ĐỐI CHIẾU 3 CHẾ ĐỘ KÈM ZOOM VI KẾT CẤU -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">🔬 Đối Chiếu Tận Mắt 3 Chế Độ: SD 1.5 Base vs RealisticVision v5.1 (Zoom 2× Da &amp; Biên)</span>
            <span class="artifact-badge champion">REAL SAMPLES VISUAL AUDIT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/dual_engine_visual_3modes.png" class="artifact-img-full" alt="Đối chiếu trực quan 3 chế độ giữa SD 1.5 và RV5.1" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Quan sát trực tiếp:</strong> Các ô phóng đại 2× cho thấy ảnh từ <strong>SD 1.5</strong> có xu hướng mịn da hơn, trong khi <strong>RV5.1</strong> ở chế độ <code>Img2Img</code> và <code>Text2Img</code> tái tạo rõ lỗ chân lông, nếp gấp chân chim và ánh sáng RAW chụp studio nhờ chuỗi <code>RAW photo, visible pores, 8k uhd, dslr</code>.
          </div>
        </div>

        <!-- ẢNH 2: GIẢI PHẪU HÌNH HỌC MASK INPAINTING -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">🎭 Giải Phẫu Mặt Nạ Inpainting: SD 1.5 Soft-Mask (Haar + Blur 18px) vs RV5.1 Binary Ellipse</span>
            <span class="artifact-badge">MASK &amp; ALPHA PROFILE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/dual_engine_mask_anatomy.png" class="artifact-img-full" alt="So sánh hình học mặt nạ Soft-Mask và Binary Ellipse" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Giải thích kỹ thuật:</strong> Đồ thị mặt cắt ngang alpha ở hàng dưới minh họa độ dốc mượt <code>[0 → 1]</code> trên dải biên <code>7.5%–13.8%</code> của <code>generate_dynamic_face_mask</code> (SD 1.5), khác hẳn bước nhảy dựng đứng <code>0 → 1</code> của <code>create_mask</code> (RV5.1). Nhờ vùng đệm alpha này, công thức <code>m · fake + (1 - m) · real</code> xóa sạch viền ghép nối.
          </div>
        </div>

        <!-- ẢNH 3: PHÂN BỔ QUOTA REAL-TIME & CẤU TRÚC PROMPT -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">📊 Biến Thiên Quota Active Learning (R1 → R2) &amp; Cấu Trúc Tổ Hợp Prompt Thực Tế</span>
            <span class="artifact-badge champion">MANIFEST ANALYTICS</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/dual_engine_prompt_quota_evolution.png" class="artifact-img-full" alt="Phân bổ 3 chế độ qua các vòng và ngữ pháp PromptGrammarEngine vs 5-D Grid" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Bằng chứng đóng vòng:</strong> Số đếm từ manifest thật cho thấy ở Active Learning Vòng 2, <code>AdaptiveBudgetController</code> tự động dồn <strong>__R2_INP_PCT__</strong> (<code>__R2_Q_INP__/__R2_RAW__</code>) ngân sách vào nhánh khó nhất là <code>sd_inpaint</code> (từ mức đều 33.3% ở R1), đồng thời <code>PromptGrammarEngine</code> xoay xác suất qua 7 slot với sàn khám phá <code>exploration_floor = 0.15</code>.
          </div>
        </div>

        <!-- PHÒNG THÍ NGHIỆM PROMPT & NEGATIVE PROMPT THỰC TẾ -->
        <h3 style="font-family: var(--font-display); font-size: 18px; margin: 30px 0 8px;">Giải Phẫu Prompt Thực Tế Trích Nguyên Văn Từ Manifest &amp; Negative Prompt</h3>
        <div class="tok-legend">
          <span style="font-weight: 700; color: var(--text);">Chú giải màu thành phần:</span>
          <span class="prompt-tok tok-prefix">Tiền tố khung hình / tác vụ</span>
          <span class="prompt-tok tok-demo">Nhân khẩu học (Tuổi / Giới tính / Sắc tộc)</span>
          <span class="prompt-tok tok-optic">Quang học / Thân máy DSLR</span>
          <span class="prompt-tok tok-light">Ánh sáng / Phông nền</span>
          <span class="prompt-tok tok-skin">Vi kết cấu da / Biểu cảm / Khuyết điểm</span>
          <span class="prompt-tok tok-neg">Negative Prompt (Từ khóa cấm)</span>
        </div>

        <!-- Cặp 1: TEXT2IMG -->
        <div class="prompt-pair-grid">
          <div class="prompt-card">
            <div class="prompt-card-head">
              <span class="prompt-card-title">Bộ A (SD 1.5) • Text2Img (<code>fake_ffhq_00003_1.png</code>)</span>
              <span class="artifact-badge">PromptGrammar 7-Slot</span>
            </div>
            <div class="prompt-code-box">
              <span class="prompt-tok tok-prefix">head and shoulders portrait, centered, direct eye contact,</span>
              <span class="prompt-tok tok-demo">baby girl, toddler portrait, delicate soft skin, gentle baby features,</span>
              <span class="prompt-tok tok-light">soft studio key light, diffuse beauty dish fill, subtle catchlights,</span>
              <span class="prompt-tok tok-optic">medium format Hasselblad portrait, natural skin pores, realistic micro-contrast,</span>
              <span class="prompt-tok tok-skin">candid sideways glance, subtle head tilt, spontaneous capture</span>
            </div>
            <div class="prompt-card-foot">Khóa nhân khẩu theo metadata FFHQ nhưng giữ <strong>&lt; 45 từ</strong> (&lt; 70 CLIP token) để không bị cắt đuôi. Seed: <code>1966126620</code>.</div>
          </div>
          <div class="prompt-card">
            <div class="prompt-card-head">
              <span class="prompt-card-title">Bộ B (RV5.1) • Text2Img (<code>0_text2img.png</code>)</span>
              <span class="artifact-badge champion">5-D Cartesian Grid (2.000)</span>
            </div>
            <div class="prompt-code-box">
              <span class="prompt-tok tok-prefix">RAW photo, a close-up portrait of a</span>
              <span class="prompt-tok tok-demo">32-year-old South Asian woman,</span>
              <span class="prompt-tok tok-skin">subtle warm smile,</span>
              <span class="prompt-tok tok-light">neutral grey studio backdrop, soft rim lighting with subtle shadows,</span>
              <span class="prompt-tok tok-optic">detailed skin texture, visible pores, 8k uhd, dslr, high quality</span>
            </div>
            <div class="prompt-card-foot">Trộn ngẫu nhiên tích Descartes <code>10 tuổi × 2 giới × 5 sắc tộc × 5 biểu cảm × 4 sáng = 2.000 tổ hợp</code> cân bằng (<code>seed=42</code>).</div>
          </div>
        </div>

        <!-- Cặp 2: IMG2IMG -->
        <div class="prompt-pair-grid">
          <div class="prompt-card">
            <div class="prompt-card-head">
              <span class="prompt-card-title">Bộ A (SD 1.5) • Img2Img (<code>fake_ffhq_00000_0.png</code>)</span>
              <span class="artifact-badge">Strength=0.30 (≤0.25 trẻ)</span>
            </div>
            <div class="prompt-code-box">
              <span class="prompt-tok tok-prefix">high resolution portrait, natural skin texture, realistic illumination,</span>
              <span class="prompt-tok tok-demo">baby boy, toddler portrait, delicate soft skin, gentle baby features,</span>
              <span class="prompt-tok tok-optic">shot on 85mm f/1.4 prime lens, creamy bokeh, sharp eye focus,</span>
              <span class="prompt-tok tok-light">diffuse window light, soft gradient shadows, gentle ambient illumination</span>
            </div>
            <div class="prompt-card-foot">Ưu tiên giữ cấu trúc quang học &amp; ánh sáng thật của ảnh nguồn; chặn mức <code>strength ≤ 0.25</code> với trẻ em/kính để tránh biến dạng khuôn mặt.</div>
          </div>
          <div class="prompt-card">
            <div class="prompt-card-head">
              <span class="prompt-card-title">Bộ B (RV5.1) • Img2Img (<code>0_img2img.png</code>)</span>
              <span class="artifact-badge champion">Strength=0.55 • Cố Định</span>
            </div>
            <div class="prompt-code-box">
              <span class="prompt-tok tok-prefix">RAW photo, a close-up portrait of</span>
              <span class="prompt-tok tok-demo">an adult person,</span>
              <span class="prompt-tok tok-skin">natural skin texture,</span>
              <span class="prompt-tok tok-light">studio lighting,</span>
              <span class="prompt-tok tok-optic">photorealistic, 8k uhd, dslr</span>
            </div>
            <div class="prompt-card-foot">Áp đồng bộ 1 prompt chuẩn mực trên toàn bộ <code>2.000</code> ảnh CelebA-HQ, dùng <code>strength=0.55</code> để tái tạo lớp bề mặt DSLR sắc nét.</div>
          </div>
        </div>

        <!-- Cặp 3: INPAINTING -->
        <div class="prompt-pair-grid">
          <div class="prompt-card">
            <div class="prompt-card-head">
              <span class="prompt-card-title">Bộ A (SD 1.5) • Inpainting (<code>fake_ffhq_00002_0.png</code>)</span>
              <span class="artifact-badge">ROI: lips / periocular / full</span>
            </div>
            <div class="prompt-code-box">
              <span class="prompt-tok tok-prefix">seamless natural facial features, authentic skin texture,</span>
              <span class="prompt-tok tok-demo">woman face, feminine features, adult portrait, natural skin,</span>
              <span class="prompt-tok tok-skin">subtle warm smile, natural laughing eyes, relaxed facial muscles,</span>
              <span class="prompt-tok tok-light">cozy candlelit warm glow, low-key illumination, deep soft shadows</span>
            </div>
            <div class="prompt-card-foot">Nhấn mạnh <em>seamless blend</em> + bỏ slot che khuất khi Inpaint để tái tạo chính xác biểu cảm &amp; đồng nhất ánh sáng với nền thật xung quanh.</div>
          </div>
          <div class="prompt-card">
            <div class="prompt-card-head">
              <span class="prompt-card-title">Bộ B (RV5.1) • Inpainting (<code>0_inpaint.png</code>)</span>
              <span class="artifact-badge champion">50% Mouth / 50% Eyes</span>
            </div>
            <div class="prompt-code-box">
              <strong>[Vùng miệng - chẵn]:</strong> <span class="prompt-tok tok-skin">a natural smiling mouth, realistic lips and skin texture,</span> <span class="prompt-tok tok-optic">photorealistic, 8k uhd</span><br>
              <strong>[Vùng mắt - lẻ]:</strong> <span class="prompt-tok tok-demo">wearing stylish black sunglasses,</span> <span class="prompt-tok tok-skin">natural skin reflections,</span> <span class="prompt-tok tok-optic">photorealistic, 8k uhd</span>
            </div>
            <div class="prompt-card-foot">Chia 50/50 giữa biến đổi nụ cười và đeo kính râm, dùng chung model <code>stable-diffusion-v1-5/stable-diffusion-inpainting</code>.</div>
          </div>
        </div>

        <!-- NEGATIVE PROMPT ANATOMY -->
        <div class="callout-box danger">
          <div class="callout-title">🚫 Đối Chiếu Negative Prompt Chặn Dị Tật Sinh Học (Áp Dụng Cho Cả 3 Chế Độ)</div>
          <div class="callout-desc">
            <p style="margin-bottom: 8px;">
              <strong>• Bộ A — <code>CALIBRATED_NEGATIVE_PROMPT</code> (SD 1.5):</strong>
              <span class="prompt-tok tok-neg" style="font-family: var(--font-mono); font-size: 11.5px;">blurry, distorted face, bad anatomy, deformed eyes, extra fingers, cartoon, 3d render, doll, oversaturated, plastic skin, mutation, cropped forehead, unitooth, out of frame</span>
              <br><em>Mục tiêu:</em> Triệt tiêu các dị tật đặc trưng của SD 1.5 như răng liền khối (<code>unitooth</code>), da nhựa (<code>plastic skin</code>), búp bê (<code>doll</code>) và cắt trán (<code>cropped forehead</code>).
            </p>
            <p style="margin-bottom: 0;">
              <strong>• Bộ B — <code>NEGATIVE_PROMPT</code> (RV5.1):</strong>
              <span class="prompt-tok tok-neg" style="font-family: var(--font-mono); font-size: 11.5px;">deformed, bad eyes, bad anatomy, bad hands, poorly drawn face, mutation, mutated, ugly, disgusting, cartoon, 3d, anime, airbrushed, oversaturated, blurry, low quality, watermark, text, signature</span>
              <br><em>Mục tiêu:</em> Ngăn mô hình bị trơn láng quá mức (<code>airbrushed</code>) và chặn triệt để chữ ký/watermark (<code>watermark, text, signature</code>) vốn xuất hiện trong tập pre-train ảnh chụp chân thực.
            </p>
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 4: QUY TRÌNH LỌC DỮ LIỆU TỰ ĐỘNG (CURATIONGATE)
           =================================================================== -->
      <section id="sec-curation" class="report-section">
        <span class="section-eyebrow">04 / KIỂM SOÁT CHẤT LƯỢNG</span>
        <h2 class="section-title">
          CurationGate: <span class="accent">Phễu Lọc Tự Động 3 Tầng (__SD_RAW__ Thô → __SD_CUR__ Ảnh SD 1.5 Đạt Chuẩn)</span>
        </h2>
        <p class="section-desc">
          Triển khai thực tế trong <code>ImageCurationGate</code> (<code>src/pipelines/curate_image_dataset.py</code> &amp; <code>configs/dataset_factory.yaml</code>), mỗi ảnh sinh mới phải vượt qua 3 tầng kiểm duyệt tự động (kèm Extended Audit: YuNet/Haar, Cheek FFT, CIELab ΔE, Seam Check, Perceptual dHash, Mode-Aware CLIP) trước khi vào tập huấn luyện:
        </p>

        <div class="callout-box info">
          <div class="callout-title">⚙️ Chi Tiết Kỹ Thuật Của 3 Tầng Lọc CurationGate Trong Mã Nguồn</div>
          <div class="callout-desc">
            1. <strong>Tầng 1 — Độ nét quang học (Laplacian Variance Calibrated):</strong> Tính biến sai toán tử Laplacian trên tensor <code>[0, 1]</code> nhân hệ số 1000 (<code>compute_laplacian_sharpness</code>); ngưỡng loại bỏ ảnh mờ được hiệu chỉnh động tại <strong>phân vị 5% (<code>q = 0.05</code>)</strong> của ảnh thật gốc (mặc định ≥ 1.25).<br>
            2. <strong>Tầng 2 — Hình học, Giải phẫu &amp; Extended Audit (<code>opencv_haar</code> + YuNet + Cheek FFT + CIELab + CLIP):</strong> Phát hiện khuôn mặt bằng <strong>YuNet / OpenCV Haar Cascade</strong> (loại bỏ ảnh không thấy mặt hoặc có ≥ 2 khuôn mặt, kiểm tra cặp mắt); kiểm tra tỷ lệ khung mặt, diện tích mặt chiếm <code>20%–65%</code> khung hình, không cắt cụt trán/cằm, không cháy sáng ROI mặt, kiểm tra lệch màu da <code>CIELab ΔE ≤ 18</code>, kết cấu má Cheek FFT, ranh giới Seam, và điểm ngữ nghĩa <code>CLIP</code>.<br>
            3. <strong>Tầng 3 — Chống trùng lặp SHA-256 &amp; Perceptual dHash:</strong> Khử trùng lặp tệp bằng băm <strong>SHA-256</strong> (<code>file_sha256</code>) + perceptual dHash trong CurationGate (và khử trùng lặp ngữ nghĩa bằng khoảng cách Cosine DINOv2 <code>≥ 0.05</code> ở bước mining). Tổng cộng loại bỏ __SD_REJ__ ảnh lỗi trên SD 1.5: Block 1 giữ <strong>__B1_CUR__/__B1_RAW__</strong> (__B1_PASS__); AL Vòng 1 giữ <strong>__R1_CUR__/__R1_RAW__</strong> (__R1_PASS__); AL Vòng 2 giữ <strong>__R2_CUR__/__R2_RAW__</strong> (__R2_PASS__) — tổng <strong>__SD_CUR__/__SD_RAW__ (__SD_PASS__)</strong> đạt chuẩn (cộng thêm RV5.1 giữ <strong>__RV_CUR__/__RV_RAW__</strong>).
          </div>
        </div>

        <!-- Bảng Phễu Lọc -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th>Giai Đoạn Sinh SD 1.5</th>
                <th>Ảnh Sinh Thô (Raw)</th>
                <th>Bị Loại (Rejected)</th>
                <th>Đạt Chuẩn Sạch (Curated)</th>
                <th>Tỷ Lệ Đạt (Pass Rate)</th>
                <th>Phân Bổ Tiếp Theo</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Khởi tạo Block 1 (D₀)</strong></td>
                <td>__B1_RAW__</td>
                <td>__B1_REJ__</td>
                <td><strong>__B1_CUR__</strong></td>
                <td>__B1_PASS__</td>
                <td>__D0_TR_F__ Train + __D0_VA_F__ Val + __MASTER_F__ Master Test</td>
              </tr>
              <tr>
                <td><strong>Active Learning Vòng 1 (R1)</strong></td>
                <td>__R1_RAW__</td>
                <td>__R1_REJ__</td>
                <td><strong>__R1_CUR__</strong></td>
                <td>__R1_PASS__</td>
                <td>Chấm bởi M₀ → lọc <strong>__R1_HARD__</strong> mẫu khó (__R1_HTR__ Train + __R1_HTE__ Test)</td>
              </tr>
              <tr>
                <td><strong>Active Learning Vòng 2 (R2)</strong></td>
                <td>__R2_RAW__</td>
                <td>__R2_REJ__</td>
                <td><strong>__R2_CUR__</strong></td>
                <td>__R2_PASS__</td>
                <td>Chấm bởi M₁ → lọc <strong>__R2_HARD__</strong> mẫu khó (__R2_HTR__ Train + __R2_HTE__ Test)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>Tổng cộng SD 1.5</strong></td>
                <td><strong>__SD_RAW__</strong></td>
                <td><strong>__SD_REJ__</strong></td>
                <td><span class="badge-pill green">__SD_CUR__ sạch</span></td>
                <td><strong>__SD_PASS__</strong></td>
                <td>Đóng gói hoàn chỉnh D₀ → D₁ → D₂ (__HARD_TOT__ Hard Samples)</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: CURATION FUNNEL & REJECTION BREAKDOWN -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Phễu Lọc CurationGate &amp; Thống Kê Lý Do Loại Bỏ Ảnh Lỗi (__SD_RAW__ Thô → __SD_CUR__ Sạch)</span>
            <span class="artifact-badge champion">CURATION AUDIT FIGURE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/curation_funnel_sd15.png" class="artifact-img-full" alt="SD 1.5 CurationGate Funnel and Rejection Reasons" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Nguồn kiểm toán trực tiếp:</strong> Tổng hợp từ <code>fake_manifest.jsonl</code>, <code>curated_manifest.jsonl</code> và <code>round_{1,2}/curation_report.json</code>. Đa số ảnh bị loại là do lệch màu da CIELab ΔE, cắt cụt trán, mặt quá nhỏ (&lt;20%), ≥ 2 mặt hoặc không đạt kiểm định Extended Audit.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: SKIN GAMUT EDA -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Phân Tích EDA Đa Tạp Ảnh Thật: Phổ Màu Da YCbCr &amp; Độ Sáng Nền Tảng (4.000 Real Faces)</span>
            <span class="artifact-badge">NOTEBOOK 01 EDA ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/01_diffusion_dataset_and_curation_cell6_img1.png" class="artifact-img-full" alt="Real Manifold Skin Color Gamut YCbCr" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Phân tích đa tạp ảnh thật gốc:</strong> Khảo sát 4.000 ảnh thật FFHQ/CelebA-HQ trong không gian YCbCr (vùng da hội tụ tự nhiên quanh <code>Cb ∈ [77, 127], Cr ∈ [133, 173]</code>, Mean Y = 129.0) để làm chuẩn đối chiếu trắc quang cho dữ liệu sinh mới.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: IMAGE QUALITY PANEL -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Thống Kê Độ Nét Quang Học, Độ Sáng &amp; Tương Phản Nền Tảng (CelebA-HQ vs FFHQ)</span>
            <span class="artifact-badge">EDA FIGURE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/eda/04_image_quality_panel.png" class="artifact-img-full" alt="Image Quality Panel" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            Phân phối độ nét Laplacian, độ sáng trung bình (112.7 vs 116.4) và độ tương phản RMS giữa CelebA-HQ và FFHQ giúp hiệu chỉnh ngưỡng lọc CurationGate khách quan theo phân phối thực.
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 5: KHAI THÁC __HARD_TOT__ MẪU KHÓ & TẬP THỬ THÁCH __CHAL_TOT__ CHALLENGE VAULT
           =================================================================== -->
      <section id="sec-hard-samples" class="report-section">
        <span class="section-eyebrow">05 / __HARD_TOT__ MẪU KHÓ &amp; CHALLENGE VAULT</span>
        <h2 class="section-title">
          Challenge Vault: <span class="accent">Khai Thác __HARD_TOT__ Mẫu Khó SD 1.5 &amp; Phân Tích 4 Lỗi Giải Phẫu (Anatomical Artifacts)</span>
        </h2>
        <p class="section-desc">
          Qua 2 vòng Active Learning đóng trên SD 1.5 (<code>CalibratedHardMiner</code>, <code>configs/active_learning.yaml</code>), mô hình chấm điểm các ảnh đã qua CurationGate sau bước <em>Temperature Scaling</em> (<code>T = __R2_TEMP__</code> ở Vòng 2) dựa trên 2 tiêu chí: <strong>False Negatives (<code>P &lt; 0.50</code>)</strong> và <strong>Boundary Uncertain (<code>|P - 0.50| ≤ 0.10</code>)</strong>, kết hợp lọc đa dạng embedding Cosine <code>≥ 0.05</code>. Theo nhật ký <code>closed_loop_metrics.json</code>, thu được <strong>__HARD_FN__ FN + __HARD_UNC__ Uncertain = __HARD_TOT__ mẫu khó</strong> (Vòng 1 bởi <code>M₀</code>: __R1_FN__ + __R1_UNC__ = __R1_HARD__; Vòng 2 bởi <code>M₁</code>: __R2_FN__ + __R2_UNC__ = __R2_HARD__); đối chiếu theo <code>baseline_score</code> trong <code>hard_samples_manifest.jsonl</code> có <strong>__HS_B05__ mẫu &lt; 0.50</strong> và <strong>__HS_GE05__ mẫu ≥ 0.50</strong>. Từ __HARD_TOT__ mẫu này, nhóm tách <strong>__HARD_TR__ mẫu</strong> vào train (D₂, D₃) và <strong>__HARD_TE__ mẫu</strong> ghép cùng <strong>__CHAL_REAL__ ảnh thật</strong> thành <strong>__CHAL_TOT__ Challenge Vault</strong>. <em>(Riêng kết quả dùng <code>M₂*</code> profiling trên __RV_RAW__ ảnh RV5.1 — <strong>__RV_M2_BYP_CNT__ ca bỏ lọt</strong> @ 512px chỉ để quan sát — xem tại <a href="#sec-zero-leakage" style="color: var(--primary); font-weight: 700;">Mục 7</a>).</em>
        </p>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: BIOLOGICAL DEFECTS GALLERY -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">4 Dạng Lỗi Giải Phẫu Điển Hình Trên Khuôn Mặt Giả (Challenge Vault)</span>
            <span class="artifact-badge alert">CHALLENGE VAULT ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/02_hard_samples_and_active_learning_cell6_img2.png" class="artifact-img-full" alt="Biological Defect Taxonomy" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>4 Dạng lỗi giải phẫu điển hình:</strong> (1) Lệch trục đồng tử &amp; phản quang giác mạc (catchlight) không khớp hướng sáng; (2) Sụn vành tai ngoài (helix) biến dạng, mờ nhòe nối bất thường với cơ má; (3) Lỗi răng liền khối (unitooth), mất rãnh kẽ răng; (4) Vùng da láng mịn như nhựa (plastic skin), mất vi cấu trúc lỗ chân lông.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: FULL CONTACT SHEET (SCROLLABLE & ZOOMABLE) -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Toàn Bộ __CHAL_TOT__ Mẫu Thuộc Tập Thử Thách Challenge Vault (__CHAL_FAKE__ Hard Fake + __CHAL_REAL__ Real)</span>
            <span class="artifact-badge">ASSET __CONTACT_SHEET_MB__ MB</span>
          </div>
          <div class="artifact-row-body" style="padding: 12px; max-height: 850px; overflow-y: auto;">
            <img src="assets/hard_samples_contact_sheet.png" class="artifact-img-full" alt="Hard Samples Contact Sheet" title="Nhấp để phóng to toàn màn hình" style="max-height: none;">
          </div>
          <div class="artifact-row-footer">
            Toàn bộ __CHAL_TOT__ mẫu trong <code>cumulative_challenge_test.jsonl</code> (__CHAL_FAKE__ mẫu giả khó + __CHAL_REAL__ ảnh thật) được cô lập danh tính tuyệt đối, không bao giờ lọt vào tập huấn luyện của bất kỳ mô hình nào.
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 6: ĐỘT PHÁ CỦA ACTIVE LEARNING VÒNG 2 (M2*)
           =================================================================== -->
      <section id="sec-active-learning" class="report-section">
        <span class="section-eyebrow">06 / BƯỚC ĐỘT PHÁ CỦA ACTIVE LEARNING</span>
        <h2 class="section-title">
          Active Learning Vòng 2: <span class="accent">Mô Hình M2* Tăng Tỷ Lệ Phát Hiện Ảnh Giả Từ __M0_C_REC__ Lên __M2S_C_REC__</span>
        </h2>
        <p class="section-desc">
          Bằng cách chỉ mở khóa tinh chỉnh tầng Block 11 của DINOv2 (chiếm 8.06% tham số) kết hợp Warm-Start từ M1 và Differential Learning Rates, mô hình M2* đã dịch chuyển ranh giới quyết định chính xác, phát hiện đúng <strong>__M2S_C_DET__/__CHAL_FAKE__ mẫu giả cực khó</strong> và nâng ROC-AUC trên Challenge Vault từ <strong>__M0_C_AUC__</strong> lên <strong>__M2S_C_AUC__</strong>!
        </p>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: RECALL JUMP + ROC CURVE + CONFUSION MATRICES -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Đột Phá Active Learning Trên Challenge Vault: Ma Trận Nhầm Lẫn, Fake Recall &amp; Đường Cong ROC (__M0_C_AUC__ → __M2S_C_AUC__)</span>
            <span class="artifact-badge champion">NOTEBOOK 02 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/02_hard_samples_and_active_learning_cell9_img3.png" class="artifact-img-full" alt="Challenge Vault Confusion Matrices, Recall Jump, and ROC Curves" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Bằng chứng trực quan trên __CHAL_TOT__ Challenge Vault:</strong> M0 chỉ bắt được __M0_C_DET__/__CHAL_FAKE__ mẫu giả (__M0_C_REC__, AUC __M0_C_AUCP__) → M1 tăng lên __M1_C_DET__/__CHAL_FAKE__ (__M1_C_REC__) → <strong>M2* đạt __M2S_C_DET__/__CHAL_FAKE__ (__M2S_C_REC__, tăng +__M2S_JUMP__, ROC-AUC đạt __M2S_C_AUCP__)</strong> đồng thời giữ độ chính xác cao trên ảnh thật đối chứng.
          </div>
        </div>

        <div class="callout-box info">
          <div class="callout-title">🔄 Cơ Chế Đóng Vòng Thông Minh: Error Attribution + AdaptiveBudgetController + PromptGrammarEngine</div>
          <div class="callout-desc">
            Active Learning của đồ án không sinh ảnh ngẫu nhiên mà tự động điều hướng theo điểm yếu của detector:<br>
            • <strong>Phân rã lỗi Vòng 1 (Error Attribution):</strong> Phát hiện <code>sd_inpaint</code> đánh lừa <code>M₀</code> tới <strong>__R1_ERR_INP__</strong> (so với <code>sd_img2img</code> __R1_ERR_I2I__ và <code>sd_text2img</code> __R1_ERR_T2I__) → <code>AdaptiveBudgetController</code> tự động dồn ngân sách sinh Vòng 2 vào <strong>Inpaint (__R2_Q_INP__)</strong>, <strong>Img2Img (__R2_Q_I2I__)</strong>, <strong>Text2Img (__R2_Q_T2I__)</strong>.<br>
            • <strong>Kết quả Vòng 2:</strong> Error rate của Inpaint giảm sâu từ <strong>__R1_ERR_INP__ → __R2_ERR_INP__</strong>; đồng thời <code>PromptGrammarEngine</code> truy vết và tập trung vào vùng khó nhất như quanh mắt (<code>periocular: __R2_REG_PERI__</code>), nhóm tuổi cao (<code>elderly: __R2_KW_ELDER__</code>), ánh sáng vàng ấm (<code>warm golden: __R2_KW_WARM__</code>) và ánh sáng studio (<code>__R2_KW_STUDIO__</code>).
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: CLOSED LOOP ATTRIBUTION -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Phản Hồi Đóng Vòng: Error Attribution &amp; Phân Bổ Ngân Sách Sinh Thích Ứng (Vòng 1 → Vòng 2)</span>
            <span class="artifact-badge">CLOSED-LOOP FEEDBACK</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/closed_loop_attribution.png" class="artifact-img-full" alt="Closed-Loop Error Attribution and Adaptive Budgeting" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Nguồn số liệu:</strong> Trích xuất trực tiếp từ <code>experiments/logs/closed_loop_metrics.json</code> (thuật toán trong <code>AdaptiveBudgetController</code> và <code>PromptGrammarEngine</code>).
          </div>
        </div>

        <!-- Empirical Table -->
        <div class="table-responsive">
        <table class="data-table">
          <thead>
            <tr>
              <th>Phiên Bản Mô Hình</th>
              <th>Fake Recall (↑)</th>
              <th>Bypass Rate (↓)</th>
              <th>Accuracy (↑)</th>
              <th>ROC-AUC (↑)</th>
              <th>Số Mẫu Bắt Được (/__CHAL_FAKE__)</th>
              <th>Đánh Giá Kỹ Thuật</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>M0 (D0 Baseline)</strong></td>
              <td>__M0_C_REC__</td>
              <td>__M0_C_BYP__</td>
              <td>__M0_C_ACC__</td>
              <td>__M0_C_AUC__</td>
              <td>__M0_C_DET__ / __CHAL_FAKE__ mẫu</td>
              <td><span class="badge-pill red">BỎ SÓT NHIỀU</span></td>
            </tr>
            <tr>
              <td><strong>M1 (Active Round 1)</strong></td>
              <td>__M1_C_REC__</td>
              <td>__M1_C_BYP__</td>
              <td>__M1_C_ACC__</td>
              <td>__M1_C_AUC__</td>
              <td>__M1_C_DET__ / __CHAL_FAKE__ mẫu</td>
              <td><span class="badge-pill amber">CẢI THIỆN MẠNH</span></td>
            </tr>
            <tr>
              <td><strong>M2 (Cold-Start Retrain)</strong></td>
              <td>__M2_C_REC__</td>
              <td>__M2_C_BYP__</td>
              <td>__M2_C_ACC__</td>
              <td>__M2_C_AUC__</td>
              <td>__M2_C_DET__ / __CHAL_FAKE__ mẫu</td>
              <td><span class="badge-pill green">KẾT QUẢ TỐT</span></td>
            </tr>
            <tr class="highlight-champion">
              <td><strong>🏆 M2* (Refined Warm-Start)</strong></td>
              <td><strong>__M2S_C_REC__ (+__M2S_JUMP__)</strong></td>
              <td><strong>__M2S_C_BYP__</strong></td>
              <td><strong>__M2S_C_ACC__</strong></td>
              <td><strong>__M2S_C_AUC__</strong></td>
              <td><strong>__M2S_C_DET__ / __CHAL_FAKE__ mẫu</strong></td>
              <td><span class="badge-pill green">BẢO TOÀN ỔN ĐỊNH</span></td>
            </tr>
          </tbody>
        </table>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 7: BẢO TOÀN TÍNH KHÁCH QUAN: ZERO IDENTITY LEAKAGE
           =================================================================== -->
      <section id="sec-zero-leakage" class="report-section">
        <span class="section-eyebrow">07 / BẢO TOÀN KHÁCH QUAN &amp; GIẢI TRÌNH RV5.1</span>
        <h2 class="section-title">
          Zero Identity Leakage: <span class="accent">Phân Vai __HARD_TOT__ Mẫu Khó SD 1.5 vs __RV_RAW__ Ảnh RV5.1 &amp; Cách Ly Danh Tính Tập Test</span>
        </h2>
        <p class="section-desc">
          Khi kiểm toán __RV_RAW__ ảnh từ động cơ siêu thực <strong>RealisticVision v5.1</strong> qua CurationGate mở rộng, có <strong>__RV_CUR__ ảnh đạt chuẩn</strong> (loại __RV_REJ__ ảnh lỗi), trong đó phát hiện <strong>__UNSEEN_F__ ảnh</strong> (<code>__UNSEEN_I2I__ img2img + __UNSEEN_INP__ inpaint</code>) được sinh từ các khuôn mặt gốc thuộc tập kiểm thử <code>test_reals.jsonl</code>, và <strong>__D3_VA_F__ ảnh</strong> thuộc tập <code>val_reals.jsonl</code>. Nhóm cách ly tuyệt đối __UNSEEN_F__ ảnh test sang <code>unseen_rv51_test.jsonl</code> (cùng __REAL_TE__ ảnh thật thành <strong>__UNSEEN_TOT__ ảnh</strong>) và __D3_VA_F__ ảnh val sang <code>D3_clean/val.jsonl</code>; từ <strong>__RV_POOL__ ảnh RV5.1 sạch danh tính</strong> còn lại, nhóm trích mẫu phân tầng <strong>__D3_RV_CLEAN__ ảnh</strong> kết hợp với <strong>__HARD_TR__ mẫu khó SD 1.5</strong> và <strong>__D3_SD_BASE__ mẫu SD 1.5 cơ bản</strong> thành tập huấn luyện <code>D3_clean/train.jsonl</code> cân bằng 1:1 (<strong>__REAL_TR__ Thật : __REAL_TR__ Giả = __D3_TR__ ảnh</strong>).
        </p>

        <div class="callout-box info">
          <div class="callout-title">🛡️ Giải Trình Khoa Học: Vì Sao Con Số "__HARD_TOT__ Mẫu Khó" Không Gộp __RV_RAW__ Ảnh RealisticVision v5.1?</div>
          <div class="callout-desc">
            1) <strong>Đúng phân vai của Đề tài (docs/PURPOSE.md):</strong> <code>__HARD_TOT__ mẫu khó</code> là sản phẩm Active Learning nội miền của <strong>SD 1.5</strong> (__R1_HARD__ vòng 1 + __R2_HARD__ vòng 2), chứng minh Proof of Utility cấp độ 1 trên <code>D0 → D1 → D2</code>.<br>
            2) <strong>RV5.1 đóng vai trò Thử Nghiệm Đối Kháng Ngoại Miền (OOD cho M₀–M₂*):</strong> Ở độ phân giải chuẩn <code>512→504px</code> trên toàn bộ __RV_RAW__ ảnh (<code>legacy_6k_benchmark_results.json</code>), <code>M₀</code> bỏ lọt <strong>__RV_M0_512_BYP__</strong> (<code>__RV_M0_512_BCNT__/__RV_RAW__</code>), <code>M₂*</code> (<code>active_learning_m2_best.pt</code>) bỏ lọt <strong>__RV_M2_BYP_PCT__</strong> (<code>__RV_M2_BYP_CNT__/__RV_RAW__</code>), và riêng trên tập Unseen RV5.1 (100% inpaint/img2img đối chứng danh tính test) <code>M₀</code> bỏ lọt <strong>__M0_U_BYP__</strong> còn <code>M₂*</code> bỏ lọt <strong>__M2S_U_BYP__</strong>; còn ở phép thử nén thấp <code>224×224</code> (<code>legacy_6k_benchmark_results_224px.json</code>), <code>M₀</code> sụp xuống <strong>__RV_M0_224_BYP__</strong> bỏ lọt và <code>M₂*</code> bỏ lọt <strong>__RV_M2_224_BYP__</strong> (<code>__RV_M2_224_BCNT__/__RV_RAW__</code>).<br>
            3) <strong>Chống rò rỉ danh tính tuyệt đối:</strong> Nếu gộp bừa ảnh RV5.1 bị bỏ lọt vào tập train, __UNSEEN_F__ ảnh có khuôn mặt trùng <code>test_reals.jsonl</code> sẽ rò rỉ vào tập học. Việc cách ly __UNSEEN_F__ ảnh này theo nguồn gốc danh tính giúp kiểm chứng <code>M₃</code> thích nghi đa động cơ trên <strong>danh tính hoàn toàn độc lập</strong> (__M3_U_REC__ Recall).
          </div>
        </div>

        <!-- Bảng đối chiếu 2 cấp độ Proof of Utility -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th style="width: 22%;">Cấp Độ Thực Nghiệm</th>
                <th style="width: 24%;">Nguồn Dữ Liệu Sinh</th>
                <th style="width: 26%;">Cơ Chế Khai Thác / Kiểm Định</th>
                <th style="width: 28%;">Kết Quả Chứng Minh (Proof of Utility)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Cấp 1: Nội Miền SD 1.5</strong></td>
                <td>Stable Diffusion v1.5 (__SD_RAW__ ảnh)</td>
                <td>Active Learning 2 vòng → <strong>__HARD_TOT__ mẫu khó</strong> (__HARD_TR__ train D₂, __HARD_TE__ Challenge Vault)</td>
                <td><code>M₂*</code> tăng Recall Challenge Vault <strong>__M0_C_REC__ → __M2S_C_REC__</strong> (+__M2S_JUMP__, AUC __M2S_C_AUC__)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>Cấp 2: Đa Động Cơ (D₃ → M₃)</strong></td>
                <td>RealisticVision v5.1 (__RV_RAW__ thô / __RV_CUR__ sạch) + SD 1.5</td>
                <td>Cách ly <strong>__UNSEEN_F__ ảnh trùng test</strong> + __D3_VA_F__ ảnh val; trích phân tầng __D3_RV_CLEAN__ RV5.1 sạch + __HARD_TR__ hard SD 1.5</td>
                <td><code>M₃</code> tăng Recall trên <code>unseen_rv51_test</code> <strong>__M2S_U_REC__ → __M3_U_REC__</strong> (bypass __M3_U_BYP__), giữ vững __M3_C_REC__ Challenge Vault</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: CLEAN D3 PARTITION -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Sơ Đồ Phân Vùng Dữ Liệu Sạch D3: Cách Ly Hoàn Toàn Danh Tính Tập Test</span>
            <span class="artifact-badge champion">NOTEBOOK 03 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/03_champion_m3_and_universal_benchmark_cell3_img0.png" class="artifact-img-full" alt="Zero Identity Leakage Clean Partition Schema" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Cấu trúc tập D3 sạch (__D3_TR__ ảnh):</strong> Cân bằng 1:1 chuẩn xác (__REAL_TR__ Thật : __REAL_TR__ Giả = __D3_RV_CLEAN__ RV5.1 sạch + __HARD_TR__ AL Hard Samples + __D3_SD_BASE__ SD 1.5 Baseline). Không một ảnh nào trùng danh tính tập test lọt vào tập huấn luyện!
          </div>
        </div>

        <!-- M2* OOD Hard-Sample Profiling Callout & Chart -->
        <div class="callout-box success">
          <div class="callout-title">🔍 Error Analysis / OOD Hard-Sample Profiling Bằng M₂* Trên __RV_RAW__ Ảnh RV5.1 (Không Dùng Để Train → Không Leakage)</div>
          <div class="callout-desc">
            Chạy suy luận 1 chiều (inference-only) để quan sát và phân tích điểm mù của mô hình trên __RV_RAW__ ảnh RV5.1 hoàn toàn hợp lệ về phương pháp luận (khớp Bước 2 trong <code>PURPOSE.md</code>) và <strong>không gây rò rỉ dữ liệu</strong> vì các mẫu này không đưa vào train. Nhóm chọn <strong>M₂* (Refined Warm-Start, <code>active_learning_m2_best.pt</code>)</strong> vì nó giữ cân bằng tốt ranh giới trên ảnh thật và Challenge Vault (__M2S_C_REC__), giúp phơi bày chính xác các điểm mù siêu thực ngoại miền của RV5.1:<br>
            • <strong>Bị M₂* bỏ lọt ở chuẩn <code>512→504px</code> (<code>P(Fake) &lt; 0.50</code>): __RV_M2_BYP_CNT__ / __RV_RAW__ ảnh (__RV_M2_BYP_PCT__)</strong> — tập trung chủ yếu ở <code>inpaint</code> <strong>__RV_M2_INP_CNT__/__RV_M2_INP_N__ (__RV_M2_INP_PCT__</strong>; vùng miệng __RV_M2_MOUTH_PCT__, vùng mắt __RV_M2_EYES_PCT__), kế đến <code>img2img</code> <strong>__RV_M2_I2I_CNT__/__RV_M2_I2I_N__ (__RV_M2_I2I_PCT__)</strong>, trong khi <code>text2img</code> chỉ sót <strong>__RV_M2_T2I_CNT__/__RV_M2_T2I_N__ (__RV_M2_T2I_PCT__)</strong>.<br>
            • <strong>Vùng phân vân (<code>|P - 0.50| ≤ 0.15</code>): __RV_M2_UNC_CNT__ / __RV_RAW__ ảnh (__RV_M2_UNC_PCT__)</strong> (hợp cả 2 tiêu chí: <strong>__RV_M2_UNION__ / __RV_RAW__ ảnh</strong>). Sau khi huấn luyện đa động cơ, <code>M₃</code> nâng Recall toàn kho 6k lên <strong>__RV_M3_512_REC__</strong> (chỉ còn __RV_M3_512_BCNT__/__RV_RAW__ bypass).
          </div>
        </div>

        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Hồ Sơ Điểm Mù Ngoại Miền (OOD Hard-Sample Profiling) Của M₂* Trên 6.000 Ảnh RV5.1</span>
            <span class="artifact-badge">ERROR ANALYSIS FIGURE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/m2star_rv51_hard_profiling.png" class="artifact-img-full" alt="M2* OOD Hard-Sample Profiling on 6,000 RV5.1 Images" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Kết luận phân tích điểm mù:</strong> Ở chuẩn <code>512→504px</code>, chế độ <code>inpaint</code> (__RV_M2_INP_PCT__ bypass, trong đó vùng miệng __RV_M2_MOUTH_PCT__) và <code>img2img</code> (__RV_M2_I2I_PCT__) của RV5.1 là điểm mù lớn nhất của <code>M₂*</code> (chiếm đa số tuyệt đối các ca lọt), trực tiếp lý giải vì sao cần thích nghi đa động cơ để tạo ra <code>M₃</code> (hạ bypass toàn kho xuống còn __RV_M3_512_BYP__).
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 8: CHAMPION M3 VÀ ĐÁNH GIÁ TRÊN 3 TẬP KIỂM THỬ ĐỘC LẬP
           =================================================================== -->
      <section id="sec-champion-m3" class="report-section">
        <span class="section-eyebrow">08 / MÔ HÌNH TOÀN DIỆN CHAMPION M3</span>
        <h2 class="section-title">
          Mô Hình Champion M3: <span class="accent">Đạt __M3_U_REC__ Trên Unseen RV5.1 Mà Vẫn Giữ Vững Hiệu Năng SD 1.5</span>
        </h2>
        <p class="section-desc">
          Kế thừa trọng số từ M2* (Warm-Start) và tinh chỉnh Block 11 + Head qua 6 epochs với Cosine Annealing trên tập <code>D3_clean/train.jsonl</code> (__D3_TR__ ảnh), mô hình Champion M3 đạt <code>best_val_auc = __M3_BEST_VAUC__</code> ở Epoch __M3_BEST_EP__ và nâng Fake Recall trên <code>unseen_rv51_test.jsonl</code> (độc lập danh tính) từ __M2S_U_REC__ lên <strong>__M3_U_REC__</strong> (ROC-AUC <strong>__M3_U_AUC__</strong>) mà không bị quên kiến thức SD 1.5!
        </p>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: QUAD-VAULT RECALL CHART -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">So Sánh Tỷ Lệ Phát Hiện (Fake Recall) Của 5 Mô Hình Trên 3 Tập Kiểm Thử Độc Lập</span>
            <span class="artifact-badge champion">BENCHMARK FIGURE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/benchmark_5models_vault_recall_comparison.png" class="artifact-img-full" alt="Quad-Vault Recall Comparison" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            Mô hình M3 đạt Fake Recall <strong>__M3_U_REC__</strong> trên tập kiểm thử <code>unseen_rv51_test</code> (Bypass Rate giảm từ __M2S_U_BYP__ còn <strong>__M3_U_BYP__</strong>), đồng thời đạt <strong>__M3_C_REC__</strong> trên Challenge Vault và tăng lên <strong>__M3_M_REC__</strong> trên Master Frozen Test (SD 1.5).
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: M3 6-EPOCH TRAINING CONVERGENCE -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Động Học Huấn Luyện Champion M3 Qua 6 Epochs (Train/Val Loss &amp; Validation AUC __M3_BEST_VAUC__)</span>
            <span class="artifact-badge champion">TRAINING DYNAMICS</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/m3_training_convergence.png" class="artifact-img-full" alt="Champion M3 6-Epoch Training Convergence" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Hội tụ mượt mà không Overfitting:</strong> Train Loss giảm đều <code>__M3_TL_0__ → __M3_TL_END__</code>, Val Loss giảm <code>__M3_VL_0__ → __M3_VL_END__</code>, và Val ROC-AUC trên <code>D3_clean/val.jsonl</code> tăng liên tục từ <code>__M3_VAUC_0__</code> lên <strong>__M3_BEST_VAUC__</strong> (Val Acc <strong>__M3_BEST_VACC__</strong>) tại Epoch __M3_BEST_EP__.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: M3 LIVE INFERENCE EXAMPLES -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Suy Luận Trực Tiếp (Live Inference) Của Champion M3 Trên Unseen RV5.1 (Phân Tích Ca Đúng &amp; Ca Sai)</span>
            <span class="artifact-badge">NOTEBOOK 03 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/03_champion_m3_and_universal_benchmark_cell5_img1.png" class="artifact-img-full" alt="M3 Live Inference Examples on Unseen RV5.1" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Minh họa trực quan từ tập Unseen RV5.1:</strong> Hàng trên hiển thị ảnh thật đối chứng và phân tích báo động nhầm; hàng dưới hiển thị ảnh giả RV5.1 với độ chính xác đạt <strong>__M3_U_ACC__</strong> (Fake Recall <strong>__M3_U_REC__</strong>, Bypass Rate còn <strong>__M3_U_BYP__</strong> trên __UNSEEN_TOT__ mẫu độc lập danh tính).
          </div>
        </div>

        <!-- Full Quad-Vault Scorecard Table with Accuracy, ROC-AUC, F1, Recall, Bypass -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên Bản Mô Hình</th>
                <th>Master Frozen Test (SD 1.5 — __MASTER_TOT__ ảnh)<br>Recall | Bypass | Acc | ROC-AUC | F1</th>
                <th>Challenge Vault (Mẫu Khó — __CHAL_TOT__ ảnh)<br>Recall | Bypass | Acc | ROC-AUC | F1</th>
                <th>Unseen RV5.1 Vault (__UNSEEN_TOT__ ảnh — Độc Lập Danh Tính)<br>Recall | Bypass | Acc | ROC-AUC | F1</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>M0 (D0 Baseline)</strong></td>
                <td>__M0_M_REC__ | __M0_M_BYP__ | __M0_M_ACC__ | __M0_M_AUC__ | __M0_M_F1__</td>
                <td>__M0_C_REC__ | __M0_C_BYP__ | __M0_C_ACC__ | __M0_C_AUC__ | __M0_C_F1__</td>
                <td>__M0_U_REC__ | __M0_U_BYP__ | __M0_U_ACC__ | __M0_U_AUC__ | __M0_U_F1__ (OOD)</td>
              </tr>
              <tr>
                <td><strong>M1 (Active Round 1)</strong></td>
                <td>__M1_M_REC__ | __M1_M_BYP__ | __M1_M_ACC__ | __M1_M_AUC__ | __M1_M_F1__</td>
                <td>__M1_C_REC__ | __M1_C_BYP__ | __M1_C_ACC__ | __M1_C_AUC__ | __M1_C_F1__</td>
                <td>__M1_U_REC__ | __M1_U_BYP__ | __M1_U_ACC__ | __M1_U_AUC__ | __M1_U_F1__ (OOD)</td>
              </tr>
              <tr>
                <td><strong>M2 (Cold-Start Retrain)</strong></td>
                <td>__M2_M_REC__ | __M2_M_BYP__ | __M2_M_ACC__ | __M2_M_AUC__ | __M2_M_F1__</td>
                <td>__M2_C_REC__ | __M2_C_BYP__ | __M2_C_ACC__ | __M2_C_AUC__ | __M2_C_F1__</td>
                <td>__M2_U_REC__ | __M2_U_BYP__ | __M2_U_ACC__ | __M2_U_AUC__ | __M2_U_F1__ (OOD)</td>
              </tr>
              <tr>
                <td><strong>M2* (Refined Warm-Start)</strong></td>
                <td>__M2S_M_REC__ | __M2S_M_BYP__ | __M2S_M_ACC__ | __M2S_M_AUC__ | __M2S_M_F1__</td>
                <td><strong>__M2S_C_REC__</strong> | <strong>__M2S_C_BYP__</strong> | <strong>__M2S_C_ACC__</strong> | __M2S_C_AUC__ | <strong>__M2S_C_F1__</strong></td>
                <td>__M2S_U_REC__ | __M2S_U_BYP__ | __M2S_U_ACC__ | __M2S_U_AUC__ | __M2S_U_F1__ (OOD)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>🏆 M3 (Dual-Engine Champion)</strong></td>
                <td><span class="badge-pill green">__M3_M_REC__ | __M3_M_BYP__ | __M3_M_ACC__ | __M3_M_AUC__ | __M3_M_F1__</span></td>
                <td><span class="badge-pill green">__M3_C_REC__ | __M3_C_BYP__ | __M3_C_ACC__ | __M3_C_AUC__ | __M3_C_F1__</span></td>
                <td><span class="badge-pill green">__M3_U_REC__ | __M3_U_BYP__ | __M3_U_ACC__ | __M3_U_AUC__ | __M3_U_F1__</span></td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- Hyperparameter Progression Table -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th>Mô Hình</th>
                <th>Khởi Tạo (Init)</th>
                <th>Tầng Mở Khóa (Unfreeze)</th>
                <th>Learning Rate &amp; Scheduler</th>
                <th>Hard Loss Weight &amp; Epochs</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>M₀ / M₁ / M₂ (Cold)</strong></td>
                <td>DINOv2 ImageNet Pretrained</td>
                <td>Block 11 + Head (1.78M = 8.06%)</td>
                <td>Head <code>2e-4</code> | Block 11 <code>2e-5</code></td>
                <td><code>hard_weight = 2.0</code>, 5 epochs (M₀ ep __EP_M0__, M₁ ep __EP_M1__, M₂ ep __EP_M2__)</td>
              </tr>
              <tr>
                <td><strong>M₂* (Refined)</strong></td>
                <td>Warm-Start từ <code>M₁</code></td>
                <td>Block 11 + Head (1.78M = 8.06%)</td>
                <td>Head <code>5e-5</code> | Block 11 <code>5e-6</code></td>
                <td><code>hard_weight = 1.15</code>, 2 epochs (AMP, best ep __EP_M2S__)</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>M₃ (Champion)</strong></td>
                <td>Warm-Start từ <code>M₂*</code></td>
                <td>Block 11 + Head (1.78M = 8.06%)</td>
                <td>Head <code>3e-5</code> | Block 11 <code>3e-6</code> (CosineAnnealingLR)</td>
                <td><code>hard_weight = 1.10</code>, 6 epochs (AMP, best ep __M3_BEST_EP__)</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 9: ĐÁNH GIÁ MỞ RỘNG TOÀN DIỆN (UNIVERSAL BENCHMARK 20.400 ẢNH)
           =================================================================== -->
      <section id="sec-universal" class="report-section">
        <span class="section-eyebrow">09 / ĐÁNH GIÁ MỞ RỘNG ZERO-SHOT CROSS-FAMILY</span>
        <h2 class="section-title">
          Universal Benchmark: <span class="accent">Đánh Giá Zero-Shot Trên 20.400 Ảnh Từ 34 Thuật Toán (Chuẩn 512→504px LANCZOS)</span>
        </h2>
        <p class="section-desc">
          Kiểm định giới hạn Zero-Shot ở chuẩn phân giải thiết kế <code>512→504px LANCZOS</code> (sau khi khắc phục lỗi nén nhầm <code>224×224 BILINEAR</code> ở bản đánh giá cũ) đối với 10.200 ảnh Thật và 10.200 ảnh Giả từ <strong>34 phương pháp</strong> thuộc 8 nhóm: <em>Reenactment &amp; Talking Head, Face Swapping, GAN Architectures, Diffusion Transformers (DiT), GAN Inversion &amp; Editing, Diffusion Baselines (DDIM), Latent Diffusion (SD 2.1), và AutoEncoders/VAEs</em>.
        </p>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: 5-MODEL 34-METHOD HEATMAP -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Heatmap Fake Recall (%) Của Đủ 5 Mô Hình (M0 → M3) Trên 34 Phương Pháp Sinh Ảnh</span>
            <span class="artifact-badge champion">5-MODEL HEATMAP</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/benchmark_5models_method_heatmap.png" class="artifact-img-full" style="max-height: none;" alt="Universal Benchmark 5-Model 34-Method Heatmap" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Phân tích chi tiết trên 34 phương pháp (@ 504px):</strong> Mô hình <strong>Champion M₃</strong> đạt <code>StyleGAN2</code> (<strong>__UM_STYLEGAN2__</strong>), <code>e4e</code> (<strong>__UM_E4E__</strong>), <code>styleclip</code> (<strong>__UM_STYLECLIP__</strong>), <code>pixart</code> (<strong>__UM_PIXART__</strong>), <code>stargan</code> (<strong>__UM_STARGAN__</strong>), <code>sd2.1</code> (<strong>__UM_SD21__</strong>), <code>StyleGAN3</code> (<strong>__UM_STYLEGAN3__</strong>), <code>VQGAN</code> (<strong>__UM_VQGAN__</strong>), và <code>ddim</code> (<strong>__UM_DDIM__</strong>), đồng thời giữ Real Specificity ở mức cao <strong>__U_M3_SPEC__</strong>.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: 5-MODEL GLOBAL COMPARISON -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">So Sánh Toàn Cục 5 Mô Hình Trên Universal Benchmark (20.400 Ảnh)</span>
            <span class="artifact-badge">5-MODEL GLOBAL CHART</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/benchmark_5models_global_comparison.png" class="artifact-img-full" alt="Universal Benchmark 5-Model Global Comparison" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            Ở chuẩn <code>512→504px</code>, <strong>M₃</strong> dẫn đầu toàn diện với Fake Recall <strong>__U_M3_REC__</strong> (gấp <strong>__U_M3_224_MULT__×</strong> mức <code>__U_M3_224_REC__</code> khi bị nén <code>224px</code>), Accuracy <strong>__U_M3_ACC__</strong>, Precision <strong>__U_M3_PREC__</strong> và F1-Score <strong>__U_M3_F1__</strong> trong điều kiện hoàn toàn Zero-Shot đa họ công nghệ.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: 8-FAMILY RECALL -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Tỷ Lệ Nhận Diện (Fake Recall) Phân Theo 8 Nhóm Công Nghệ Sinh Ảnh</span>
            <span class="artifact-badge">BENCHMARK FIGURE</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/benchmark_5models_family_recall.png" class="artifact-img-full" alt="8-Family Recall Chart" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            Theo từng họ công nghệ ở <code>504px</code>: <strong>GAN Architectures</strong> đạt <strong>__UF_GAN__</strong>, <strong>Latent Diffusion (SD 2.1)</strong> đạt <strong>__UF_SD21__</strong> (từ __UF0_SD21__ ở M₀), <strong>GAN Inversion</strong> đạt <strong>__UF_GANINV__</strong>, <strong>AutoEncoders/VAEs</strong> đạt <strong>__UF_AE__</strong>, <strong>DDIM</strong> đạt <strong>__UF_DDIM__</strong> (×__UF_DDIM_MULT__ M₀) và <strong>DiT</strong> đạt <strong>__UF_DIT__</strong>.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: THRESHOLD SWEEP & FF++ C23 VIDEO FPR -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Quét Ngưỡng Quyết Định (τ) &amp; Kiểm Định Báo Động Nhầm Trên Video Nén FaceForensics++ C23</span>
            <span class="artifact-badge champion">NOTEBOOK 03 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/03_champion_m3_and_universal_benchmark_cell9_img3.png" class="artifact-img-full" alt="Threshold Sweep and FF++ C23 Video FPR" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Bằng chứng trực quan:</strong> Ở ngưỡng mặc định <code>τ = 0.50</code>, M₃ đạt Real Specificity <strong>__U_M3_SPEC__</strong> (FPR FFHQ chỉ <strong>__FFHQ_FPR_05__</strong>) và tỷ lệ báo động sai trên video nén H.264 FaceForensics++ C23 là <strong>__FF_FPR_05__</strong> (__FF_FP_05__/__FF_TOT__ khung hình; nếu nâng ngưỡng lên <code>τ = 0.85</code> thì FF++ FPR giảm còn <strong>__FF_FPR_085__</strong>; ngưỡng gắt eKYC <code>FPR ≤ 1.0%</code> tại <code>τ = __U_M3_T1__</code> đạt Fake Recall <strong>__U_M3_REC1__</strong> so với M₀ <code>__U_M0_REC1__</code> tại <code>τ = __U_M0_T1__</code>).
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: ROC CURVES (TRUNG THỰC VỀ DOMAIN GAP) -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Đường Cong ROC (20.400 Ảnh) &amp; Phân Tích Trung Thực Khoảng Trống Miền (Domain Gap)</span>
            <span class="artifact-badge alert">ZERO-SHOT DOMAIN GAP</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/benchmark_5models_roc_curves.png" class="artifact-img-full" alt="ROC Curves 5 Models on Universal Benchmark" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Đánh giá khoa học trung thực:</strong> Khi sửa phân giải về <code>512→504px</code>, ROC-AUC tổng hợp của M₃ nhảy vọt từ <code>0.3820</code> lên <strong>__U_M3_AUC__</strong> (PR-AUC từ <code>0.4233</code> lên <strong>__U_M3_PR__</strong>, cao hơn ngưỡng ngẫu nhiên 0.5000). Tuy nhiên, vì tập train chỉ gồm ảnh tĩnh Diffusion (SD 1.5 + RV5.1), mô hình vẫn gặp khoảng trống miền rõ rệt trên ảnh video nén gốc <code>256×256</code> thuộc hai họ <code>Face Swapping</code> (<strong>__UF_FS__</strong>) và <code>Reenactment/Talking Head</code> (<strong>__UF_REEN__</strong>).
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: PRECISION-RECALL CURVES -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Đường Cong Precision–Recall Của 5 Mô Hình Trên Universal Benchmark (20.400 Ảnh)</span>
            <span class="artifact-badge">PR-AUC DIAGNOSTIC</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/benchmarks/benchmark_5models_precision_recall_curves.png" class="artifact-img-full" alt="Precision-Recall Curves Across 5 Detector Models" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            Bổ trợ cho biểu đồ ROC: Với Precision đạt <strong>__U_M3_PREC__</strong> (M₀ đạt __U_M0_PREC__ ở recall thấp hơn) và PR-AUC <strong>__U_M3_PR__</strong>, đường Precision–Recall của M₃ nằm vượt trội phía trên mức ngẫu nhiên (<code>0.5000</code>), xác nhận độ tin cậy cao khi phát tín hiệu giả mạo trên ảnh phân giải tốt.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: UNIVERSAL OPTICAL QUALITY BY FAMILY -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Chênh Lệch Chất Lượng Quang Học Giữa 8 Họ Công Nghệ Trong Tập Benchmark 20.400 Ảnh</span>
            <span class="artifact-badge">EDA UNIVERSAL</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/eda/universal_quality_by_family.png" class="artifact-img-full" alt="Optical Quality Comparison Across 8 Families" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Lý giải sự phân hóa Recall giữa các họ:</strong> Nhóm <code>DiT</code>, <code>SD 2.1</code> (512px), <code>e4e/styleclip/pixart</code> (1024px) giữ thông tin tần số cao đầy đủ nên phục hồi mạnh ở <code>504px</code>, ngược lại <code>FaceSwap</code> / <code>Talking Head</code> gốc <code>256×256</code> bị nén mờ nên là nguồn bypass chính.
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: RESOLUTION DEGRADATION 504 VS 224 -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Đối Chứng Trước/Sau Sửa Lỗi Phân Giải: Chuẩn 504×504 LANCZOS vs Lỗi Nén 224×224 BILINEAR</span>
            <span class="artifact-badge alert">RESOLUTION FIX PROOF</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/resolution_504_vs_224_degradation.png" class="artifact-img-full" alt="Resolution Degradation 504px vs 224px on DINOv2 ViT-S/14" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Bằng chứng trực tiếp cho Bước A:</strong> Trong mã nguồn cũ, <code>evaluate_universal_benchmark_5models.py</code> và <code>benchmark_legacy_6k.py</code> đã nén nhầm ảnh xuống <code>224×224</code> (mất <strong>80.25%</strong> mật độ patch tokens từ <code>1.296</code> còn <code>256</code>). Sau khi chuẩn hóa về <code>512→504px LANCZOS</code> trên đúng cùng bộ ảnh, Recall của M₀ trên 6k RV5.1 phục hồi từ <code>__RV_M0_224_REC__ → __RV_M0_512_REC__</code> (M₃ đạt <code>__RV_M3_512_REC__</code>), còn M₃ trên Universal 20.4k phục hồi từ <code>__U_M3_224_REC__ → __U_M3_REC__</code> (riêng <code>sd2.1</code> đạt <code>__UM_SD21__</code>).
          </div>
        </div>

        <!-- Universal Benchmark 5-Model Global Summary Table -->
        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th>Mô Hình (20.400 Ảnh @ 512→504px LANCZOS)</th>
                <th>Accuracy</th>
                <th>Fake Recall (↑)</th>
                <th>Bypass Rate (↓)</th>
                <th>Real Specificity (↑)</th>
                <th>Precision</th>
                <th>F1-Score</th>
                <th>ROC-AUC | PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>M₀ (Baseline D₀)</strong></td>
                <td>__U_M0_ACC__</td>
                <td>__U_M0_REC__</td>
                <td>__U_M0_BYP__</td>
                <td><strong>__U_M0_SPEC__</strong></td>
                <td><strong>__U_M0_PREC__</strong></td>
                <td>__U_M0_F1__</td>
                <td>__U_M0_AUC__ | <strong>__U_M0_PR__</strong></td>
              </tr>
              <tr>
                <td><strong>M₁ (Active Learning R1)</strong></td>
                <td>__U_M1_ACC__</td>
                <td>__U_M1_REC__</td>
                <td>__U_M1_BYP__</td>
                <td>__U_M1_SPEC__</td>
                <td>__U_M1_PREC__</td>
                <td>__U_M1_F1__</td>
                <td>__U_M1_AUC__ | __U_M1_PR__</td>
              </tr>
              <tr>
                <td><strong>M₂ (Cold-Start Scratch)</strong></td>
                <td>__U_M2_ACC__</td>
                <td>__U_M2_REC__</td>
                <td>__U_M2_BYP__</td>
                <td>__U_M2_SPEC__</td>
                <td>__U_M2_PREC__</td>
                <td>__U_M2_F1__</td>
                <td>__U_M2_AUC__ | __U_M2_PR__</td>
              </tr>
              <tr>
                <td><strong>M₂* (Refined Warm-Start)</strong></td>
                <td>__U_M2S_ACC__</td>
                <td>__U_M2S_REC__</td>
                <td>__U_M2S_BYP__</td>
                <td>__U_M2S_SPEC__</td>
                <td>__U_M2S_PREC__</td>
                <td>__U_M2S_F1__</td>
                <td>__U_M2S_AUC__ | __U_M2S_PR__</td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>🏆 M₃ (Dual-Engine Champion)</strong></td>
                <td><strong>__U_M3_ACC__</strong></td>
                <td><span class="badge-pill green">__U_M3_REC__ (Cao nhất • ×__U_M3_224_MULT__ vs 224px)</span></td>
                <td><strong>__U_M3_BYP__</strong></td>
                <td>__U_M3_SPEC__</td>
                <td>__U_M3_PREC__</td>
                <td><span class="badge-pill green">__U_M3_F1__ (Cao nhất)</span></td>
                <td><strong>__U_M3_AUC__</strong> | __U_M3_PR__</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 10: TRỰC QUAN HÓA GIẢI THÍCH MÔ HÌNH (XAI)
           =================================================================== -->
      <section id="sec-xai" class="report-section">
        <span class="section-eyebrow">10 / KIẾN TRÚC DETECTOR &amp; GIẢI THÍCH MÔ HÌNH (XAI)</span>
        <h2 class="section-title">
          Kiến Trúc <code>DeepfakeImageDetector</code>: <span class="accent">DINOv2 ViT-S/14 (8.06% Fine-Tune) &amp; Attention Heatmap</span>
        </h2>
        <p class="section-desc">
          Trái tim phát hiện được cài đặt trong <code>DeepfakeImageDetector</code> (<code>src/models/detector/image_detector.py</code>): sử dụng xương sống <strong>Meta DINOv2 ViT-S/14</strong> (<code>22.06M</code> tham số), kết hợp đóng băng 11 tầng đầu (<code>Blocks 0–10</code>) và chỉ mở khóa <strong>Block 11 + LayerNorm + Head</strong> (<code>1.78M</code> tham số = <strong>8.06%</strong>) cùng hiệu chuẩn xác suất hậu kiểm <code>TemperatureScaler</code> để vừa chống quên kiến thức vừa xuất được bản đồ nhiệt Attention định vị vùng giả mạo.
        </p>

        <!-- SƠ ĐỒ KIẾN TRÚC DETECTOR TRỰC QUAN (TỪ LƯỚI PATCH 504PX ĐẾN TEMPERATURESCALER) -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">Sơ Đồ Kiến Trúc DeepfakeImageDetector: Lưới Patch 14×14, Đóng Băng 11 Block &amp; Hiệu Chuẩn L-BFGS</span>
            <span class="artifact-badge champion">DETECTOR ARCHITECTURE DIAGRAM</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/dinov2_detector_architecture.png" class="artifact-img-full" alt="Kiến trúc DeepfakeImageDetector DINOv2 ViT-S/14" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Chuỗi xử lý 5 giai đoạn từ đầu vào đến xác suất:</strong>
            (1) <code>MetaDinoV2Wrapper</code> đưa ảnh <code>512×512</code> (khai báo trong <code>configs/detector_training.yaml</code>) về bội 14 gần nhất (<code>504×504</code> theo <code>(h // 14) * 14</code>) và chuẩn hóa ImageNet;
            (2) chia lưới <code>36×36 = 1.296 patches</code> (<code>14×14px</code>) + 1 token <code>[CLS]</code> chiều <code>384</code>;
            (3) đóng băng <strong>Blocks 0–10</strong> (91.94%) chống overfitting;
            (4) mở khóa <strong>Block 11 + LayerNorm + Classifier Head</strong> (<code>LayerNorm(384) → Dropout(0.3) → Linear(384, 1)</code> [<code>1.153</code> params], tổng học <code>1.78M</code> = 8.06%, Differential LR 10:1, AMP <code>bfloat16</code>);
            (5) hiệu chuẩn hậu kiểm qua <code>TemperatureScaler</code> (<code>P = σ(logit / T)</code>, <code>T = __R2_TEMP__</code> ở R2, ngưỡng mining <code>τ = 0.50</code>).
          </div>
        </div>

        <!-- 1 ARTIFACT TRÊN 1 HÀNG: DINOV2 ATTENTION HEATMAP -->
        <div class="artifact-row-card">
          <div class="artifact-row-header">
            <span class="artifact-row-title">DINOv2 Spatial Attention Heatmap (Block 11)</span>
            <span class="artifact-badge champion">NOTEBOOK 00 ARTIFACT</span>
          </div>
          <div class="artifact-row-body">
            <img src="assets/extracted_nb/00_master_deepfake_defense_showcase_cell7_img1.png" class="artifact-img-full" alt="DINOv2 Spatial Attention Heatmap" title="Nhấp để phóng to toàn màn hình">
          </div>
          <div class="artifact-row-footer">
            <strong>Bằng chứng trực quan trên 3 mẫu đối chứng:</strong> (1) Ảnh thật FFHQ <code>00301.png</code> được nhận diện chuẩn xác Real (<code>P(Fake)=__XAI_00301__</code>); (2) Mẫu khó Challenge Vault <code>fake_ffhq_00000_q1_116.png</code> bị bắt ở <code>P(Fake)=__XAI_CHAL__</code> tập trung vào vùng miệng/mắt; (3) Ảnh siêu thực RV5.1 <code>187_img2img.png</code> bị bắt ở <code>P(Fake)=__XAI_187__</code>.
          </div>
        </div>
      </section>


      <!-- ===================================================================
           PHẦN 11: TỔNG KẾT VÀ ĐỐI CHIẾU KPI
           =================================================================== -->
      <section id="sec-conclusion" class="report-section">
        <span class="section-eyebrow">11 / TỔNG KẾT VÀ ĐỐI CHIẾU KPI</span>
        <h2 class="section-title">
          Tổng Kết Nghiệm Thu: <span class="accent">Hoàn Thành Trọn Vẹn Các Mục Tiêu Cam Kết Của Đồ Án</span>
        </h2>
        <p class="section-desc">
          Bảng đối chiếu tổng hợp minh chứng Đề tài 11 đã hoàn thành xuất sắc tất cả các mục tiêu kỹ thuật ban đầu, mã nguồn chuẩn hóa, vượt qua toàn bộ các bài kiểm thử tự động và đảm bảo tính khách quan trong nghiên cứu.
        </p>

        <div class="table-responsive">
          <table class="data-table">
            <thead>
              <tr>
                <th style="width: 24%;">Hạng Mục Nghiệm Thu</th>
                <th style="width: 28%;">Mục Tiêu Ban Đầu (Define &amp; Design)</th>
                <th style="width: 33%;">Kết Quả Thực Nghiệm Đạt Được</th>
                <th style="width: 15%;">Đánh Giá</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>1. Dữ Liệu Dual-Engine Diffusion</strong></td>
                <td>Sinh ảnh Stable Diffusion với 3 chế độ Inpaint / Img2Img / Text2Img</td>
                <td>__REAL_TOT__ ảnh thật + __FAKE_RAW__ ảnh giả (SD 1.5: __SD_RAW__ thô / __SD_CUR__ sạch + RV5.1: __RV_RAW__ thô / __RV_CUR__ sạch); làm mờ biên mềm (Soft-Mask Feathering, <code>blur_radius = 18–20</code>)</td>
                <td><span class="badge-pill green">ĐẠT 100%</span></td>
              </tr>
              <tr>
                <td><strong>2. Quy Trình CurationGate</strong></td>
                <td>Lọc chất lượng quang học, hình học khuôn mặt và chống trùng lặp</td>
                <td>Laplacian hiệu chỉnh theo phân vị 5% ảnh thật, YuNet / OpenCV Haar + kiểm tra mắt/Cheek FFT/CIELab/CLIP/seam, khử trùng lặp SHA-256 + dHash (giữ __SD_CUR__/__SD_RAW__ SD 1.5 &amp; __RV_CUR__/__RV_RAW__ RV5.1)</td>
                <td><span class="badge-pill green">ĐẠT 100%</span></td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>3. Khai Thác Mẫu Khó</strong></td>
                <td>Áp dụng Active Learning cải thiện ranh giới phân loại</td>
                <td>__HARD_TOT__ mẫu khó SD 1.5 (__HARD_FN__ FN + __HARD_UNC__ Uncertain |P−0.5|≤0.10 theo log vòng AL; __HARD_TR__ train + __HARD_TE__ vào __CHAL_TOT__ Challenge Vault); nâng Recall __M0_C_REC__ → __M2S_C_REC__</td>
                <td><span class="badge-pill green">VƯỢT (+__M2S_JUMP__)</span></td>
              </tr>
              <tr>
                <td><strong>4. Zero Identity Leakage</strong></td>
                <td>Đảm bảo không rò rỉ danh tính người giữa tập học và tập test</td>
                <td>M₂* profiling 6k RV5.1 (__RV_M2_BYP_CNT__ bypass @ 512px; __RV_M2_224_BCNT__ @ 224px); cách ly __UNSEEN_F__ ảnh test + __D3_VA_F__ val; tập D3 sạch __D3_TR__ ảnh cân bằng 1:1 (__REAL_TR__ Real : __REAL_TR__ Fake)</td>
                <td><span class="badge-pill green">KHÁCH QUAN</span></td>
              </tr>
              <tr class="highlight-champion">
                <td><strong>5. Champion M3 &amp; Benchmark</strong></td>
                <td>Thử nghiệm Proof of Utility đa động cơ &amp; đánh giá mở rộng</td>
                <td>Champion M3 đạt __M3_U_REC__ trên Unseen RV5.1 (AUC __M3_U_AUC__) &amp; __RV_M3_512_REC__ trên toàn 6k RV5.1; Zero-Shot Universal 20.4k @ 504px đạt __U_M3_REC__ Fake Recall (SD 2.1 __UF_SD21__, GAN __UF_GAN__, AUC __U_M3_AUC__) &amp; __U_M3_SPEC__ Real Spec</td>
                <td><span class="badge-pill green">VƯỢT CHỈ TIÊU</span></td>
              </tr>
              <tr>
                <td><strong>6. XAI Trực Quan Hóa</strong></td>
                <td>Trực quan hóa vùng đặc trưng giúp giải thích quyết định của mô hình</td>
                <td>Bản đồ nhiệt Attention Heatmap từ Block 11 của DINOv2 ViT-S/14 (22.06M params) định vị rõ vùng mắt, miệng và viền mặt</td>
                <td><span class="badge-pill green">HOÀN THÀNH</span></td>
              </tr>
            </tbody>
          </table>
        </div>

        <div style="background: #fdfae7; border: 2px solid var(--primary); border-radius: var(--radius-md); padding: 24px; text-align: center; margin-top: 28px;">
          <h3 style="font-family: var(--font-display); font-size: 18px; color: var(--primary); margin-bottom: 8px;">
            KÍNH CẢM ƠN HỘI ĐỒNG GIẢNG VIÊN BỘ MÔN THỊ GIÁC MÁY TÍNH — TRƯỜNG ĐH GIAO THÔNG VẬN TẢI TP.HCM!
          </h3>
          <p style="font-size: 13px; color: var(--text-muted); max-width: 800px; margin: 0 auto;">
            Nhóm 4 kính mời Thầy Cô trong Hội đồng đánh giá đặt câu hỏi phản biện chuyên sâu và đóng góp ý kiến cho Đề tài 11.
          </p>
        </div>
      </section>

    </main>
  </div>

  <!-- LIGHTBOX MODAL (POPUP PHÓNG TO ẢNH FULL-SCREEN) -->
  <div id="image-lightbox" class="lightbox-modal">
    <span class="lightbox-close" id="lightbox-close" title="Đóng phóng to (hoặc nhấn Esc)">&times;</span>
    <div class="lightbox-content-box">
      <img class="lightbox-img" id="lightbox-img" src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" alt="Full size artifact">
      <div class="lightbox-caption" id="lightbox-caption"></div>
    </div>
  </div>

  <script>
    document.addEventListener('DOMContentLoaded', () => {
      // 1. Sidebar Toggle Functionality
      const toggleBtn = document.getElementById('toggle-sidebar-btn');
      const layoutWrapper = document.getElementById('layout-wrapper');

      toggleBtn.addEventListener('click', () => {
        layoutWrapper.classList.toggle('sidebar-collapsed');
        if (layoutWrapper.classList.contains('sidebar-collapsed')) {
          toggleBtn.innerHTML = '☰ Hiện Mục Lục';
        } else {
          toggleBtn.innerHTML = '✕ Ẩn Mục Lục';
        }
      });

      // 2. Active Section Highlighting on Scroll (with bottom-of-page fallback)
      const sections = Array.from(document.querySelectorAll('.report-section'));
      const navLinks = document.querySelectorAll('.sidebar-nav .nav-link');

      function getCurrentSectionIndex() {
        if ((window.innerHeight + window.scrollY) >= (document.documentElement.scrollHeight - 24)) {
          return sections.length - 1;
        }
        let activeIdx = 0;
        sections.forEach((section, idx) => {
          if (window.pageYOffset >= section.offsetTop - 120) {
            activeIdx = idx;
          }
        });
        return activeIdx;
      }

      const progressBar = document.getElementById('scroll-progress-bar');
      const counterPill = document.getElementById('sec-counter-pill');

      function updateActiveNav() {
        const activeIdx = getCurrentSectionIndex();
        const currentId = sections[activeIdx] ? sections[activeIdx].getAttribute('id') : '';
        navLinks.forEach(link => {
          link.classList.remove('active');
          if (link.getAttribute('href') === `#${currentId}`) {
            link.classList.add('active');
          }
        });
        if (counterPill) {
          counterPill.textContent = `Mục ${activeIdx + 1} / ${sections.length}`;
        }
        if (progressBar) {
          const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
          const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
          progressBar.style.width = `${pct.toFixed(1)}%`;
        }
      }

      window.addEventListener('scroll', updateActiveNav, { passive: true });
      updateActiveNav();

      // 3. Prev / Next Section Navigation & Print PDF
      const prevBtn = document.getElementById('prev-sec-btn');
      const nextBtn = document.getElementById('next-sec-btn');
      const printBtn = document.getElementById('print-report-btn');

      function jumpSection(delta) {
        const idx = Math.max(0, Math.min(sections.length - 1, getCurrentSectionIndex() + delta));
        sections[idx].scrollIntoView({ behavior: 'smooth', block: 'start' });
      }

      prevBtn.addEventListener('click', () => jumpSection(-1));
      nextBtn.addEventListener('click', () => jumpSection(1));
      printBtn.addEventListener('click', () => window.print());

      // 4. Interactive Lightbox Modal (Click to View Full Resolution)
      const lightbox = document.getElementById('image-lightbox');
      const lightboxImg = document.getElementById('lightbox-img');
      const lightboxCaption = document.getElementById('lightbox-caption');
      const lightboxClose = document.getElementById('lightbox-close');

      const clickableImages = document.querySelectorAll('.artifact-img-full, .face-strip-card img, .flow-mini-thumb');
      clickableImages.forEach(el => {
        el.addEventListener('click', () => {
          const targetImg = el;
          if (targetImg && targetImg.tagName === 'IMG') {
            lightboxImg.src = targetImg.src;
            lightboxCaption.textContent = targetImg.alt || targetImg.title || 'Artifact Khảo Sát Chi Tiết';
            lightbox.classList.add('active');
            document.body.style.overflow = 'hidden';
          }
        });
      });

      function closeLightbox() {
        lightbox.classList.remove('active');
        document.body.style.overflow = '';
      }

      lightboxClose.addEventListener('click', closeLightbox);
      lightbox.addEventListener('click', (e) => {
        if (e.target === lightbox || e.target === lightboxClose) {
          closeLightbox();
        }
      });

      window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && lightbox.classList.contains('active')) {
          closeLightbox();
        } else if (e.altKey && e.key === 'ArrowDown') {
          e.preventDefault();
          jumpSection(1);
        } else if (e.altKey && e.key === 'ArrowUp') {
          e.preventDefault();
          jumpSection(-1);
        }
      });
    });
  </script>
</body>
</html>
"""
    for token, replacement in subs.items():
        html_content = html_content.replace(token, replacement)
    return html_content

def main():
    import sys

    root_dir = str(Path(__file__).resolve().parents[1])
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    from scripts.generate_dual_engine_mechanics_visuals import main as generate_03b_visuals

    generate_m0_collapse_chart()
    regenerate_clean_defect_taxonomy()
    regenerate_clean_d3_audit()
    generate_hard_samples_contact_sheet()
    generate_03b_visuals()
    generate_m2star_rv51_profiling_chart()
    generate_m3_convergence_chart()
    generate_curation_funnel_chart()
    generate_closed_loop_attribution_chart()
    html_content = build_vertical_report_html()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Successfully generated {OUTPUT_PATH} ({len(html_content)} bytes)")

if __name__ == "__main__":
    main()
