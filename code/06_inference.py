# -*- coding: utf-8 -*-
"""步骤 6：推理程序 —— 支持单张图片或整个文件夹，输出预测类别、置信度与前三个候选类别，可保存 CSV。

特点
----
* 与训练共用 ``engine.load_checkpoint_model``（模型定义 / 权重恢复）和
  ``data_utils.build_eval_transform``（Resize→CenterCrop→Normalize），
  检查点内保存了类别顺序、输入尺寸与归一化参数，避免训练与推理预处理不一致。
* 健壮性：源路径不存在、权重缺失/损坏/结构不匹配、文件夹内混入非图片或损坏图片、
  空文件夹等情况均给出明确中文提示并继续处理其余文件，不会使程序崩溃。

用法示例
--------
python 06_inference.py --source dataset/demo_images --output outputs/results/inference_demo.csv \
                       --demo-fig outputs/figures/fig18_inference_demo.png
python 06_inference.py --source ../dataset/processed/test/apple/apple_001.jpg
python 06_inference.py --source 某文件夹 --weights outputs/models/fruitlenet_best.pth --topk 3
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from config import MODEL_DIR, RES_DIR, FIG_DIR, DISPLAY_NAMES, CLASS_NAMES  # noqa: F401
from data_utils import build_eval_transform
from engine import load_checkpoint_model, resolve_device

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_WEIGHTS = MODEL_DIR / "resnet18_finetune_best.pth"


def collect_images(source: Path, recursive=False):
    """收集待推理图片列表；source 可以是单张图片或文件夹。"""
    if not source.exists():
        raise FileNotFoundError(f"输入路径不存在：{source}")
    if source.is_file():
        if source.suffix.lower() not in IMG_EXTS:
            raise ValueError(f"不支持的图片格式：{source.suffix}（支持 {sorted(IMG_EXTS)}）")
        return [source]
    pattern = "**/*" if recursive else "*"
    files = sorted(p for p in source.glob(pattern)
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)
    return files


def load_batch(paths, transform):
    """读取并预处理一批图片；返回 (tensor 批次, 有效索引列表, 错误信息字典)。"""
    tensors, valid_idx, errors = [], [], {}
    for i, p in enumerate(paths):
        try:
            with Image.open(p) as im:
                im.load()
                if im.mode != "RGB":
                    im = im.convert("RGB")
                tensors.append(transform(im))
            valid_idx.append(i)
        except Exception as e:  # noqa: BLE001
            errors[i] = f"{type(e).__name__}: {str(e)[:80]}"
    if not tensors:
        return None, [], errors
    return torch.stack(tensors, dim=0), valid_idx, errors


@torch.no_grad()
def predict_paths(model, paths, transform, device, class_names, display_names, topk=3, batch_size=16):
    """对一组图片做批量推理，返回每个文件的记录字典列表（失败文件 status=error）。"""
    records = [None] * len(paths)
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        x, valid_idx, errors = load_batch(chunk, transform)
        for i, msg in errors.items():
            records[start + i] = {"file": chunk[i].name, "path": str(chunk[i]), "status": f"读取失败({msg})"}
        if x is None:
            continue
        x = x.to(device)
        probs = torch.softmax(model(x).float(), dim=1).cpu().numpy()
        for row, i in enumerate(valid_idx):
            order = np.argsort(-probs[row])[:topk]
            rec = {"file": chunk[i].name, "path": str(chunk[i]), "status": "ok"}
            for k, idx in enumerate(order, start=1):
                rec[f"top{k}_class"] = class_names[idx]
                rec[f"top{k}_zh"] = display_names[idx]
                rec[f"top{k}_conf"] = round(float(probs[row, idx]), 6)
            records[start + i] = rec
    return records


def make_demo_figure(records, paths, out_png, n_show=8, ncols=4):
    """把前 n_show 张演示图片的 Top-3 预测绘制成示例图（PIL 精确排版，避免文本与图片重叠）。"""
    from PIL import ImageDraw, ImageFont
    ok_recs = [(r, p) for r, p in zip(records, paths) if r["status"] == "ok"][:n_show]
    n = len(ok_recs)
    nrows = int(np.ceil(n / ncols))

    def load_font(bold, size):
        for fp in ([r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"] if bold
                   else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:  # noqa: BLE001
                continue
        return ImageFont.load_default()

    f_title = load_font(True, 32)
    f_head = load_font(True, 21)
    f_body = load_font(False, 19)
    cell_w, img_h, head_h, line_h = 470, 310, 36, 30
    cell_h = head_h + img_h + 8 + 3 * line_h
    pad, gap_x, gap_y, top_h = 18, 16, 14, 72
    W = pad * 2 + ncols * cell_w + (ncols - 1) * gap_x
    H = top_h + nrows * cell_h + (nrows - 1) * gap_y + pad
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    title = "推理程序预测示例（Top-3 候选类别与置信度）"
    tw = dr.textlength(title, font=f_title)
    dr.text(((W - tw) / 2, 20), title, font=f_title, fill="#191919")

    for k, (rec, p) in enumerate(ok_recs):
        r, c = divmod(k, ncols)
        x0 = pad + c * (cell_w + gap_x)
        y0 = top_h + r * (cell_h + gap_y)
        # 单元格浅色底框
        dr.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], outline="#d9d9d9", width=1)
        # 标题行：文件名 → Top-1 类别（置信度）
        head = f"{p.name}  →  {rec['top1_zh']}（{rec['top1_conf']:.3f}）"
        dr.text((x0 + 10, y0 + 6), head, font=f_head, fill="#1b64be")
        # 图像区域：等比缩放后居中粘贴
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell_w - 16, img_h - 6), Image.LANCZOS)
            canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + head_h + (img_h - im.height) // 2))
        except Exception:  # noqa: BLE001
            pass
        # Top-3 列表
        yy = y0 + head_h + img_h + 6
        for j in (1, 2, 3):
            if f"top{j}_class" not in rec:
                continue
            txt = f"{j}. {rec[f'top{j}_zh']}  {rec[f'top{j}_class']}   置信度 {rec[f'top{j}_conf']:.4f}"
            color = "#191919" if j == 1 else "#555555"
            dr.text((x0 + 12, yy + (j - 1) * line_h), txt, font=f_body, fill=color)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png), dpi=(200, 200))
    print(f"演示图已保存：{out_png}（{n} 张，{W}×{H} px）")


def main():
    ap = argparse.ArgumentParser(description="水果图像分类推理程序（单张图片 / 文件夹，Top-3 + CSV）")
    ap.add_argument("--source", required=True, help="单张图片路径或图片文件夹")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="模型权重 .pth 路径（默认主模型 resnet18_finetune）")
    ap.add_argument("--topk", type=int, default=3, help="输出前 k 个候选类别（默认 3）")
    ap.add_argument("--output", default=None, help="结果 CSV 保存路径（默认 outputs/results/inference_<名称>.csv）")
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--recursive", action="store_true", help="递归处理子文件夹")
    ap.add_argument("--batch-size", type=int, default=16, help="批量推理的批大小")
    ap.add_argument("--demo-fig", default=None, help="把前 8 张预测结果画成示例图保存到该路径")
    ap.add_argument("--repeat", type=int, default=1, help="单张图片时重复推理次数（用于测量平均时延）")
    args = ap.parse_args()

    # ---- 1. 权重与设备 ----
    try:
        device = resolve_device(args.device)
        model, meta = load_checkpoint_model(args.weights, device)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"[权重错误] {e}")
        sys.exit(2)
    class_names, display_names = meta["class_names"], meta["display_names_zh"]
    image_size, resize_size = int(meta["image_size"]), int(meta["resize_size"])
    transform = build_eval_transform(image_size, resize_size)

    # ---- 2. 收集输入 ----
    try:
        paths = collect_images(Path(args.source), recursive=args.recursive)
    except (FileNotFoundError, ValueError) as e:
        print(f"[输入错误] {e}")
        sys.exit(2)
    if not paths:
        print(f"[提示] 文件夹 {args.source} 中没有可处理的图片（支持格式：{sorted(IMG_EXTS)}）")
        sys.exit(0)

    # ---- 3. 推理 ----
    t0 = time.perf_counter()
    records = predict_paths(model, paths, transform, device, class_names, display_names,
                            topk=args.topk, batch_size=args.batch_size)
    elapsed = time.perf_counter() - t0
    n_ok = sum(1 for r in records if r["status"] == "ok")
    n_fail = len(records) - n_ok

    # 单张图片：重复推理测稳定时延（含读图 + 预处理 + 前向 + Softmax）
    single_ms = None
    if len(paths) == 1 and n_ok == 1:
        reps = max(1, args.repeat)
        ts = []
        for _ in range(reps):
            t1 = time.perf_counter()
            r = predict_paths(model, paths, transform, device, class_names, display_names, topk=args.topk, batch_size=1)
            ts.append((time.perf_counter() - t1) * 1000)
        single_ms = float(np.median(ts))
        records = r

    # ---- 4. 控制台输出 ----
    print(f"权重：{Path(args.weights).name}（模型 {meta['model_name']}，输入 {image_size}×{image_size}）  设备：{device}")
    print(f"共 {len(paths)} 张图片：成功 {n_ok} 张，失败 {n_fail} 张；总耗时 {elapsed * 1000:.1f} ms"
          + (f"，单张端到端中位时延 {single_ms:.1f} ms" if single_ms is not None else
             f"，平均 {elapsed / max(len(paths), 1) * 1000:.1f} ms/张"))
    show = records if len(records) <= 20 else records[:20]
    for rec in show:
        if rec["status"] != "ok":
            print(f"  [跳过] {rec['file']}：{rec['status']}")
            continue
        top = "  ".join(f"Top{k}: {rec[f'top{k}_class']}({rec[f'top{k}_zh']}) {rec[f'top{k}_conf']:.4f}"
                        for k in range(1, args.topk + 1) if f"top{k}_class" in rec)
        print(f"  {rec['file']:<24s} {top}")
    if len(records) > 20:
        print(f"  ……其余 {len(records) - 20} 条见 CSV")

    # ---- 5. 保存 CSV ----
    out_csv = Path(args.output) if args.output else RES_DIR / f"inference_{Path(args.source).stem}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file", "path", "status"]
    for k in range(1, args.topk + 1):
        fields += [f"top{k}_class", f"top{k}_zh", f"top{k}_conf"]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for rec in records:
            w.writerow(rec)
    print(f"结果已保存：{out_csv}")

    # ---- 6. 示例图 ----
    if args.demo_fig:
        make_demo_figure(records, paths, Path(args.demo_fig))
        print(f"示例图已保存：{args.demo_fig}")

    # 若全部失败，返回非零退出码以便批处理脚本感知
    sys.exit(0 if n_ok > 0 else 1)


if __name__ == "__main__":
    main()
