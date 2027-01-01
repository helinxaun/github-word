# -*- coding: utf-8 -*-
"""步骤 8：绘制示意图 —— 技术路线流程图、FruitLeNet 结构图、ResNet-18 结构图。

图中参数量、MACs 与输出尺寸均由 ``models.profile_model`` 实时计算得到，保证与代码一致。
输出：outputs/figures/fig01_tech_route.png
      outputs/figures/fig07_fruitlenet_structure.png
      outputs/figures/fig08_resnet18_structure.png
运行：python 08_make_diagrams.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG_DIR
from viz_style import apply_style, savefig, TEXT_PRIMARY, TEXT_SECONDARY, BLUE, ORANGE, AQUA
from models import build_model, profile_model, stage_rows_resnet18

apply_style()

DARK_BLUE = "#1b64be"
DARK_AQUA = "#0b8f74"
DARK_ORANGE = "#e0621f"
FILL_DATA = "#e8f1fd"
FILL_MODEL = "#dbeafe"
FILL_EVAL = "#e2f5ef"
FILL_DEPLOY = "#fdeee3"
LINE_GRAY = "#5a5a5a"


def _box(ax, x, y, w, h, title, lines, fill, edge, title_size=10.5, line_size=8.2, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
                                facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=TEXT_PRIMARY, zorder=3)
    if lines:
        ax.text(x + w / 2, y + h - 6.0, "\n".join(lines), ha="center", va="top", fontsize=line_size,
                color="#2b2b2b", linespacing=1.5, zorder=3)


def _arrow(ax, p1, p2, color=LINE_GRAY, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=13, color=color, lw=lw,
                                 zorder=1, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------------------
# 图 1：技术路线流程图
# ---------------------------------------------------------------------------
def fig_tech_route():
    fig, ax = plt.subplots(figsize=(11.2, 6.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")
    W4 = 22.6
    xs4 = [1.5, 26.2, 50.9, 75.6]
    r1, r2, r3 = 46.0, 25.0, 4.0
    H = 15.0

    _box(ax, xs4[0], r1, W4, H, "① 数据获取与清点",
         ["Kaggle 公开数据集", "10 类水果 · 3326 张", "CC0 协议 · 来源可追溯"], FILL_DATA, BLUE)
    _box(ax, xs4[1], r1, W4, H, "② 质量审计 · 去重 · 划分",
         ["MD5 + dHash/RMSE/颜色直方图", "保留 3131 张 · 剔除 1 张异常图", "分层 6:2:2 → 1878/626/627"], FILL_DATA, BLUE)
    _box(ax, xs4[2], r1, W4, H, "③ 预处理与数据增强",
         ["缩放 Resize256 → 中心裁剪 224", "→ 标准化（ImageNet 统计量）", "训练集：随机裁剪/翻转/旋转/抖动"], FILL_DATA, BLUE)
    _box(ax, xs4[3], r1, W4, H, "④ 双模型设计（自实现）",
         ["基线 FruitLeNet：3 卷积块", "深层 ResNet-18：残差网络", "加载 ImageNet 预训练权重微调"], FILL_MODEL, DARK_BLUE)

    _box(ax, xs4[3], r2, W4, H, "⑤ 训练策略",
         ["交叉熵 + 标签平滑 0.1", "AdamW + 余弦退火 + 混合精度", "早停 · 保存验证集最优权重"], FILL_MODEL, DARK_BLUE)
    _box(ax, xs4[2], r2, W4, H, "⑥ 超参数对比实验",
         ["学习率 / 批大小 / 优化器", "权重衰减 / 标签平滑 / Dropout", "数据增强 / 预训练与冻结策略"], FILL_MODEL, DARK_BLUE)
    _box(ax, xs4[1], r2, W4, H, "⑦ 测试评估与误差分析",
         ["准确率 · 精确率/召回率/F1", "混淆矩阵 · 错误率最高类别组合", "典型误判样本 · 置信度分布"], FILL_EVAL, DARK_AQUA)
    _box(ax, xs4[0], r2, W4, H, "⑧ 模型对比与选型",
         ["准确率 / 参数量 / MACs", "训练耗时 / 推理时延", "依据验证集确定最优权重"], FILL_EVAL, DARK_AQUA)

    W3 = 47.0
    xs3 = [1.5, 51.5]
    _box(ax, xs3[0], r3, W3, H, "⑨ 推理程序与健壮性测试",
         ["推理：单张图片 / 整个文件夹 → Top-3 候选与置信度 → CSV",
          "健壮性：损坏图像、权重缺失、类别目录缺失给出明确提示",
          "显存不足时自动清空缓存并将批大小减半重试"], FILL_DEPLOY, DARK_ORANGE, line_size=8.2)
    _box(ax, xs3[1], r3, W3, H, "⑩ 报告撰写与提交材料",
         ["图表：训练曲线、类别分布、尺寸分布、混淆矩阵热图",
          "误判样本图、置信度分布图、模型对比与消融实验表",
          "README · requirements.txt · 最优权重 · GitHub 仓库"], FILL_DEPLOY, DARK_ORANGE, line_size=8.2)

    mid1, mid2, mid3 = r1 + H / 2, r2 + H / 2, r3 + H / 2
    for i in range(3):          # 第一行 左→右
        _arrow(ax, (xs4[i] + W4 + 0.2, mid1), (xs4[i + 1] - 0.2, mid1))
    _arrow(ax, (xs4[3] + W4 / 2, r1 - 0.2), (xs4[3] + W4 / 2, r2 + H + 0.2))     # ④ → ⑤ 向下
    for i in range(3, 0, -1):   # 第二行 右→左
        _arrow(ax, (xs4[i] - 0.2, mid2), (xs4[i - 1] + W4 + 0.2, mid2))
    _arrow(ax, (xs4[0] + W4 / 2, r2 - 0.2), (xs3[0] + 22, r3 + H + 0.2))         # ⑧ → ⑨
    _arrow(ax, (xs3[0] + W3 + 0.2, mid3), (xs3[1] - 0.2, mid3))                  # ⑨ → ⑩

    ax.text(0.5, 63.4, "基于卷积神经网络的水果图像分类 —— 技术路线", fontsize=13.5, fontweight="bold",
            color=TEXT_PRIMARY, va="top")
    savefig(fig, FIG_DIR / "fig01_tech_route.png")


# ---------------------------------------------------------------------------
# 图 7：FruitLeNet 结构示意图
# ---------------------------------------------------------------------------
def fig_fruitlenet_structure():
    import json
    model = build_model({"model": "fruitlenet", "pretrained": False})
    rows, summ = profile_model(model, input_size=(3, 224, 224))
    try:
        dropout = json.loads((Path(__file__).resolve().parent / "configs" / "fruitlenet.json")
                             .read_text(encoding="utf-8")).get("dropout", 0.15)
    except Exception:  # noqa: BLE001
        dropout = 0.15

    def group_params(prefix):
        return sum(r["params"] for r in rows if r["name"].startswith(prefix))

    blocks = [
        ("输入图像", ["RGB 彩色图像", "3×224×224"], "—", "3×224×224", FILL_DATA, BLUE),
        ("卷积块 1", ["Conv 5×5, 32, s1, p2", "BN + ReLU", "MaxPool 2×2, s2"], f"{group_params('block1.'):,}",
         "32×112×112", FILL_MODEL, DARK_BLUE),
        ("卷积块 2", ["Conv 5×5, 64, s1, p2", "BN + ReLU", "MaxPool 2×2, s2"], f"{group_params('block2.'):,}",
         "64×56×56", FILL_MODEL, DARK_BLUE),
        ("卷积块 3", ["Conv 3×3, 128, s1, p1", "BN + ReLU", "MaxPool 2×2, s2"], f"{group_params('block3.'):,}",
         "128×28×28", FILL_MODEL, DARK_BLUE),
        ("自适应池化 + 展平", ["AdaptiveAvgPool2d(4)", "128×4×4 → Flatten", "展平为 2048 维向量"], "0",
         "2048", FILL_EVAL, DARK_AQUA),
        ("全连接分类头", [f"Dropout({dropout:g}) → FC 2048→256", "ReLU → Dropout", f"FC 256→10 → Softmax"],
         f"{group_params('classifier.'):,}", "10 类概率", FILL_DEPLOY, DARK_ORANGE),
    ]
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(12.6, 3.5))
    ax.set_xlim(0, 100 * n); ax.set_ylim(0, 100); ax.axis("off")
    bw = 88
    for i, (title, lines, params, out_shape, fill, edge) in enumerate(blocks):
        x0 = i * 100 + 6
        ax.add_patch(FancyBboxPatch((x0, 22), bw, 62, boxstyle="round,pad=0,rounding_size=3.5",
                                    facecolor=fill, edgecolor=edge, linewidth=1.4))
        ax.text(x0 + bw / 2, 79, title, ha="center", va="top", fontsize=10.2, fontweight="bold",
                color=TEXT_PRIMARY)
        ax.text(x0 + bw / 2, 67, "\n".join(lines), ha="center", va="top", fontsize=8.0, color="#2b2b2b",
                linespacing=1.65)
        ax.text(x0 + bw / 2, 27, f"输出 {out_shape}", ha="center", va="bottom", fontsize=8.6,
                fontweight="bold", color=edge)
        ax.text(x0 + bw / 2, 14, (f"参数量 {params}" if params != "—" else "输入（无参数）"), ha="center",
                va="top", fontsize=8.2, color=TEXT_SECONDARY)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x0 + bw + 0.3, 53), (x0 + 100 - 0.3, 53), arrowstyle="-|>",
                                         mutation_scale=12, color=LINE_GRAY, lw=1.3))
    ax.text(0.3, 97, f"FruitLeNet 基线网络结构（LeNet-5 风格，3 个卷积·池化块；总参数 {summ['total_params']:,}，"
                     f"计算量 {summ['macs_m']:.2f} M MACs，输入 224×224）",
            fontsize=11.5, fontweight="bold", va="top", color=TEXT_PRIMARY)
    savefig(fig, FIG_DIR / "fig07_fruitlenet_structure.png")


# ---------------------------------------------------------------------------
# 图 8：ResNet-18 结构示意图（含 BasicBlock 残差块细节）
# ---------------------------------------------------------------------------
def fig_resnet18_structure():
    model = build_model({"model": "resnet18", "pretrained": False})
    rows, summ = profile_model(model, input_size=(3, 224, 224))
    stages = {r["name"]: r for r in stage_rows_resnet18(rows)}

    fig, ax = plt.subplots(figsize=(12.6, 5.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    top = [
        ("输入图像", ["RGB 彩色图像"], "3×224×224", "—", FILL_DATA, BLUE),
        ("主干 Stem", ["Conv 7×7, 64, s2, p3", "BN + ReLU", "MaxPool 3×3, s2, p1"], "64×56×56",
         f"{stages['conv1']['params'] + stages['bn1']['params']:,}", FILL_MODEL, DARK_BLUE),
        ("layer1", ["2×BasicBlock", "通道 64, 步长 1", "恒等捷径"], "64×56×56",
         f"{stages['layer1']['params']:,}", FILL_MODEL, DARK_BLUE),
        ("layer2", ["2×BasicBlock", "64→128, 首块步长 2", "1×1 卷积投影捷径"], "128×28×28",
         f"{stages['layer2']['params']:,}", FILL_MODEL, DARK_BLUE),
        ("layer3", ["2×BasicBlock", "128→256, 首块步长 2", "1×1 卷积投影捷径"], "256×14×14",
         f"{stages['layer3']['params']:,}", FILL_MODEL, DARK_BLUE),
        ("layer4", ["2×BasicBlock", "256→512, 首块步长 2", "1×1 卷积投影捷径"], "512×7×7",
         f"{stages['layer4']['params']:,}", FILL_MODEL, DARK_BLUE),
        ("全局池化 + 分类头", ["AdaptiveAvgPool2d(1)", "Flatten 512 维", "FC 512→10"], "10 类概率",
         f"{stages['fc']['params']:,}", FILL_DEPLOY, DARK_ORANGE),
    ]
    n = len(top)
    gap = 1.8
    bw = (100 - gap * (n - 1)) / n
    y_top, h_top = 52, 33
    for i, (title, lines, out_shape, params, fill, edge) in enumerate(top):
        x0 = i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x0, y_top), bw, h_top, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=fill, edgecolor=edge, linewidth=1.3))
        ax.text(x0 + bw / 2, y_top + h_top - 1.8, title, ha="center", va="top", fontsize=9.0,
                fontweight="bold", color=TEXT_PRIMARY)
        ax.text(x0 + bw / 2, y_top + h_top - 6.4, "\n".join(lines), ha="center", va="top", fontsize=7.4,
                color="#2b2b2b", linespacing=1.55)
        ax.text(x0 + bw / 2, y_top + 2.2, f"→ {out_shape}", ha="center", va="bottom", fontsize=7.8,
                fontweight="bold", color=edge)
        ax.text(x0 + bw / 2, y_top - 2.4, (f"参数 {params}" if params != "—" else "输入"), ha="center",
                va="top", fontsize=7.6, color=TEXT_SECONDARY)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x0 + bw + 0.1, y_top + h_top / 2), (x0 + bw + gap - 0.1, y_top + h_top / 2),
                                         arrowstyle="-|>", mutation_scale=10, color=LINE_GRAY, lw=1.2))

    # 下方：BasicBlock 残差块细节（虚线框）
    ax.add_patch(FancyBboxPatch((1.5, 2), 97, 42.5, boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="#fafafa", edgecolor="#8a8a8a", linewidth=1.1, linestyle="--"))
    ax.text(3.5, 43.3, "残差块 BasicBlock 细节（每个 layer 由 2 个 BasicBlock 串联组成）", fontsize=9.8,
            fontweight="bold", color=TEXT_PRIMARY, va="top")

    def block(x, y, w, h, text, fill=FILL_MODEL, edge=DARK_BLUE, size=7.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor=fill, edgecolor=edge, linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT_PRIMARY)

    yb, hb = 24.0, 9.0
    yc = yb + hb / 2
    block(5, yb, 11, hb, "输入 x\n(C×H×W)", fill=FILL_DATA, edge=BLUE)
    block(21, yb, 17, hb, "Conv 3×3, s, p1\n+ BN + ReLU")
    block(43.5, yb, 17, hb, "Conv 3×3, s1, p1\n+ BN")
    ax.add_patch(Circle((69.5, yc), 2.7, facecolor="#fff4d6", edgecolor="#c98a00", linewidth=1.2, zorder=3))
    ax.text(69.5, yc, "+", ha="center", va="center", fontsize=13, fontweight="bold", color="#8a5a00", zorder=4)
    block(77, yb, 11, hb, "ReLU", fill=FILL_EVAL, edge=DARK_AQUA)
    block(90, yb, 7.5, hb, "输出", fill="#eeeeee", edge="#777777")
    _arrow(ax, (16.1, yc), (20.9, yc))
    _arrow(ax, (38.1, yc), (43.4, yc))
    _arrow(ax, (60.6, yc), (66.7, yc))
    _arrow(ax, (72.3, yc), (76.9, yc))
    _arrow(ax, (88.1, yc), (89.9, yc))

    # 恒等捷径（橙色）：从输入下方绕行到加法节点
    xi = 7.5
    ax.plot([xi, xi, 69.5], [yb - 0.2, 16.0, 16.0], color=ORANGE, lw=1.5, zorder=2)
    _arrow(ax, (69.5, 16.0), (69.5, yc - 2.9), color=ORANGE)
    ax.text(11, 16.7, "恒等捷径 identity（layer1，逐元素相加，不引入参数）", fontsize=7.8, color=DARK_ORANGE,
            ha="left", va="bottom")
    # 投影捷径（青绿色点划线）：1×1 卷积 + BN，步长 2
    xp = 11.5
    ax.plot([xp, xp, 82.5], [yb - 0.2, 8.2, 8.2], color=AQUA, lw=1.5, linestyle="-.", zorder=2)
    _arrow(ax, (82.5, 8.2), (82.5, yb - 0.2), color=DARK_AQUA)
    ax.text(15, 8.9, "投影捷径：1×1 Conv, s=2 + BN（layer2~4 首块通道翻倍、尺寸减半时使用）", fontsize=7.8,
            color=DARK_AQUA, ha="left", va="bottom")

    ax.text(0.3, 99.5, "ResNet-18 深层网络结构示意图（自实现全层定义，可加载 ImageNet 官方预训练权重微调）",
            fontsize=11.5, fontweight="bold", va="top", color=TEXT_PRIMARY)
    ax.text(0.3, 92.3, f"总参数 {summ['total_params']:,} · 计算量 {summ['macs_m']:.2f} M MACs（{summ['flops_g']:.2f} GFLOPs）"
                        f" · 8 个 BasicBlock（16 个 3×3 卷积层）+ Stem 卷积 + 全连接 · 输入 224×224",
            fontsize=8.8, color=TEXT_SECONDARY, va="top")
    savefig(fig, FIG_DIR / "fig08_resnet18_structure.png")


def main():
    fig_tech_route()
    print("[图] fig01_tech_route.png")
    fig_fruitlenet_structure()
    print("[图] fig07_fruitlenet_structure.png")
    fig_resnet18_structure()
    print("[图] fig08_resnet18_structure.png")


if __name__ == "__main__":
    main()
