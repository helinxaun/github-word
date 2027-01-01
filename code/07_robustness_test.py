# -*- coding: utf-8 -*-
"""步骤 7：健壮性（异常情况处理）测试。

通过真实调用命令行脚本，逐项验证任务书要求的异常处理能力：
  1. 图像损坏 / 空文件 / 非图片文件混入文件夹   → 跳过并提示，其余继续处理
  2. 尺寸不一致（1×1、600×20 细长条）、灰度图、RGBA 图 → 正常预处理并预测
  3. 类别目录缺失 / 类别目录为空               → 明确中文错误提示
  4. 显存不足（batch_size=8192 触发 CUDA OOM）  → 清空缓存、批大小减半自动重试并成功
  5. 权重文件路径错误 / 权重文件损坏            → 明确提示并退出
  6. 配置文件不存在 / 未知配置项                → 明确提示并退出
  7. 输入路径不存在 / 文件夹内没有图片          → 明确提示

运行：python 07_robustness_test.py [--skip-oom]
输出：outputs/logs/robustness_test.txt（逐项命令、退出码、输出摘录与判定）
      outputs/results/robustness_results.json
      dataset/robustness_cases/（测试用样例文件）
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CODE_DIR, DATASET_DIR, DEMO_DIR, PROCESSED_DIR, ROBUST_DIR, LOG_DIR, RES_DIR, MODEL_DIR)

MAIN_WEIGHTS = MODEL_DIR / "resnet18_finetune_best.pth"


# ---------------------------------------------------------------------------
# 准备测试样例
# ---------------------------------------------------------------------------
def prepare_cases():
    if ROBUST_DIR.exists():
        shutil.rmtree(ROBUST_DIR)
    mixed = ROBUST_DIR / "mixed_folder"
    empty = ROBUST_DIR / "empty_folder"
    mixed.mkdir(parents=True)
    empty.mkdir(parents=True)

    # 1) 正常图片（直接取一张处理后的测试集图像）
    src = sorted((PROCESSED_DIR / "test" / "apple").glob("*.jpg"))[0]
    raw = src.read_bytes()
    shutil.copy2(src, mixed / "valid_apple.jpg")
    # 2) 截断损坏的 JPEG
    (mixed / "corrupt_truncated.jpg").write_bytes(raw[:600])
    # 3) 0 字节空文件
    (mixed / "zero_bytes.jpg").write_bytes(b"")
    # 4) 1×1 像素异常小图
    Image.new("RGB", (1, 1), (230, 60, 30)).save(mixed / "tiny_1x1.png")
    # 5) 极端长宽比细长条图 600×20
    arr = np.tile(np.linspace(0, 255, 600, dtype=np.uint8), (20, 1))
    Image.fromarray(np.stack([arr, arr // 2, 255 - arr], axis=-1)).save(mixed / "strip_600x20.png")
    # 6) 灰度图
    Image.open(src).convert("L").save(mixed / "gray_mode.png")
    # 7) 带透明通道的 RGBA 图
    Image.open(src).convert("RGBA").save(mixed / "rgba_alpha.png")
    # 8) 非图片文件
    (mixed / "notes.txt").write_text("this is not an image", encoding="utf-8")
    (empty / "readme.txt").write_text("no images here", encoding="utf-8")

    # 9) 损坏的权重文件
    (ROBUST_DIR / "corrupt_weights.pth").write_bytes(b"not a real checkpoint" * 100)

    # 10) 类别目录缺失 / 类别为空的“坏数据集”
    from config import CLASS_NAMES
    broken_missing = ROBUST_DIR / "broken_dataset_missing" / "train"
    broken_empty = ROBUST_DIR / "broken_dataset_empty" / "train"
    for cls in CLASS_NAMES[:-1]:                 # 故意缺少最后一个类别 watermelon
        d = broken_missing / cls; d.mkdir(parents=True)
        Image.open(src).save(d / "x.jpg")
    for cls in CLASS_NAMES:
        d = broken_empty / cls; d.mkdir(parents=True)
        if cls != "kiwi":                        # kiwi 目录为空
            Image.open(src).save(d / "x.jpg")
    return mixed, empty


def run_cmd(args, timeout=1800):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    p = subprocess.run([sys.executable, *args], cwd=str(CODE_DIR), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=timeout)
    return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-oom", action="store_true", help="跳过显存不足降级测试（该测试会占用 GPU 约 1~2 分钟）")
    args = ap.parse_args()
    demo_files = sorted(f for f in DEMO_DIR.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if DEMO_DIR.exists() else []
    if not demo_files:
        print("[错误] 未找到演示图片，请先运行 01_prepare_data.py")
        sys.exit(2)
    mixed, empty = prepare_cases()
    valid_single = demo_files[0]
    demo_weights = MAIN_WEIGHTS if MAIN_WEIGHTS.exists() else MODEL_DIR / "exp_R0_best.pth"

    cases = []

    def add(name, args, expect_rc, expect_text, timeout=600, note=""):
        rc, out = run_cmd(args, timeout=timeout)
        ok = (rc in (expect_rc if isinstance(expect_rc, (list, tuple)) else [expect_rc])) and any(
            t in out for t in (expect_text if isinstance(expect_text, list) else [expect_text]))
        cases.append({"name": name, "command": "python " + " ".join(str(a) for a in args), "returncode": rc,
                      "expected_rc": expect_rc, "expected_text": expect_text, "pass": bool(ok),
                      "output_excerpt": "\n".join(out.splitlines()[:14]), "note": note})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  (rc={rc})")

    # ---- 推理程序异常处理 ----
    add("单张正常图片推理", ["06_inference.py", "--source", str(valid_single), "--weights", str(demo_weights),
                        "--output", str(RES_DIR / "inference_robust_single.csv"), "--repeat", "20"],
        0, "Top3:", note="输出预测类别、置信度与 Top-3，并保存 CSV")
    add("文件夹混入损坏图/非图片/异常尺寸图", ["06_inference.py", "--source", str(mixed), "--weights", str(demo_weights),
                                   "--output", str(RES_DIR / "inference_mixed_test.csv")],
        [0], "读取失败", note="损坏图跳过并提示，正常图/灰度图/RGBA/1×1/细长条继续处理")
    add("输入路径不存在", ["06_inference.py", "--source", str(DATASET_DIR / "no_such_folder"),
                      "--weights", str(demo_weights)], 2, "输入路径不存在")
    add("权重文件路径错误", ["06_inference.py", "--source", str(valid_single),
                       "--weights", str(MODEL_DIR / "not_exist_weights.pth")], 2, "权重文件不存在")
    add("权重文件损坏", ["06_inference.py", "--source", str(valid_single),
                     "--weights", str(ROBUST_DIR / "corrupt_weights.pth")], 2, "权重文件无法读取")
    add("文件夹内没有图片", ["06_inference.py", "--source", str(empty), "--weights", str(demo_weights)],
        0, "没有可处理的图片")

    # ---- 数据加载异常处理（直接调用 data_utils.validate_split_dir）----
    for name, d, expect_text in [
        ("类别目录缺失", ROBUST_DIR / "broken_dataset_missing" / "train", "缺少类别文件夹"),
        ("类别目录为空", ROBUST_DIR / "broken_dataset_empty" / "train", "没有任何图像"),
    ]:
        snippet = "\n".join([
            "import sys",
            f"sys.path.insert(0, r'{CODE_DIR}')",
            "from pathlib import Path",
            "from data_utils import validate_split_dir, load_class_names",
            "try:",
            f"    validate_split_dir(Path(r'{d}'), load_class_names())",
            "except Exception as e:",
            "    print(type(e).__name__ + ': ' + str(e))",
        ])
        rc, out = run_cmd(["-c", snippet], timeout=120)
        ok = expect_text in out
        cases.append({"name": name, "command": "validate_split_dir(<构造的异常目录>)", "returncode": rc,
                      "expected_rc": 0, "expected_text": expect_text, "pass": bool(ok),
                      "output_excerpt": "\n".join(out.splitlines()[:8]), "note": "数据加载前即给出明确中文错误"})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    # ---- 配置错误 ----
    add("配置文件不存在", ["03_train.py", "--config", "no_such_config.json"], 2, "配置文件不存在")
    add("未知配置项", ["03_train.py", "--set", "no_such_param=1"], 2, "未知配置项")

    # ---- 显存不足自动降级 ----
    oom_hist = RES_DIR / "history_oom_fallback_demo.json"
    if not args.skip_oom:
        if oom_hist.exists():
            oom_hist.unlink()
        add("显存不足自动降级（batch_size=8192 触发 OOM）",
            ["03_train.py", "--run-name", "oom_fallback_demo", "--set", "model=resnet18",
             "--set", "pretrained=true", "--set", "batch_size=8192", "--set", "epochs=1",
             "--set", "early_stopping_patience=0", "--set", "num_workers=2"],
            0, "显存不足", timeout=1800,
            note="连续 OOM 时清空缓存并将批大小减半重试，直至可训练")
        # 清理演示用权重与日志，只保留 history 作为证据
        for f in [MODEL_DIR / "oom_fallback_demo_best.pth"]:
            if f.exists():
                f.unlink()
        if oom_hist.exists():
            h = json.loads(oom_hist.read_text(encoding="utf-8"))
            att = h.get("oom_fallback", [])
            summary = {"attempts": att, "final_batch_size": h["config"]["batch_size"],
                       "epochs_run": h["epochs_run"], "best_val_acc": h["best"].get("val_acc")}
            (RES_DIR / "oom_fallback_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  OOM 降级记录：{len(att)} 次降级，最终 batch_size={summary['final_batch_size']}")

    # ---- 写出日志 ----
    n_pass = sum(c["pass"] for c in cases)
    lines = ["健壮性（异常情况处理）测试记录", "=" * 60,
             f"测试时间：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M:%S}",
             f"结果：{n_pass}/{len(cases)} 项通过", ""]
    for i, c in enumerate(cases, 1):
        lines += [f"[{i}] {c['name']}  →  {'PASS' if c['pass'] else 'FAIL'}",
                  f"    命令: {c['command']}",
                  f"    退出码: {c['returncode']}（期望 {c['expected_rc']}）；期望包含: {c['expected_text']}",
                  "    输出摘录:"]
        lines += ["      " + ln for ln in c["output_excerpt"].splitlines()]
        if c["note"]:
            lines.append(f"    说明: {c['note']}")
        lines.append("")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "robustness_test.txt").write_text("\n".join(lines), encoding="utf-8")
    (RES_DIR / "robustness_results.json").write_text(
        json.dumps({"n_pass": n_pass, "n_total": len(cases), "cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n测试完成：{n_pass}/{len(cases)} 项通过；记录已写入 outputs/logs/robustness_test.txt")
    sys.exit(0 if n_pass == len(cases) else 1)


if __name__ == "__main__":
    main()
