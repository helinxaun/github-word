# -*- coding: utf-8 -*-
"""步骤 4：模型调优模块 —— 超参数 / 正则化 / 数据增强 / 预训练策略对照实验。

统一实验预算：除被研究的变量外，其余配置与参考配置 R0 完全一致
（ResNet-18 预训练全网络微调，AdamW，lr=3e-4，wd=1e-4，batch=32，余弦退火，
 label smoothing=0.1，完整增强 full，最多 15 轮，早停 patience=5，seed=42）。
每组实验只改变一个因素，依据验证集准确率（相等时比较验证损失）选择最优配置；
测试集准确率仅在训练结束后用“验证集最优检查点”评估一次，不参与选型。

实验分组
--------
  base  : 参考配置 R0
  lr    : 学习率 {1e-4, 3e-4(=R0), 1e-3, 3e-3}
  batch : 批大小 {16, 32(=R0), 64}
  opt   : 优化器/正则化 {AdamW(=R0), Adam, SGD+Momentum, wd=1e-2, 无标签平滑, Dropout 0.3}
  aug   : 数据增强 {none, flip, basic, full(=R0), strong}
  pre   : 预训练/冻结策略 {从头训练, 冻结骨干仅训练分类头, 预训练全微调(=R0), 基线 FruitLeNet}

运行示例：python 04_experiments.py                 # 全部（已完成的自动跳过）
          python 04_experiments.py --groups lr aug --force
          python 04_experiments.py --only E1,A3
输出：outputs/results/ablation_results.csv 与 outputs/results/history_exp_*.json 等
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RES_DIR, MODEL_DIR, DEFAULT_TRAIN_CONFIG
from engine import fit, evaluate, load_checkpoint_model, resolve_device, seed_everything
from data_utils import build_dataloaders
from models import count_parameters

# 参考配置 R0：所有对照实验以此为基础，每次只改一个因素
R0 = {
    **DEFAULT_TRAIN_CONFIG,
    "model": "resnet18", "pretrained": True, "freeze_backbone": False,
    "batch_size": 32, "epochs": 15, "optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-4,
    "scheduler": "cosine", "eta_min": 1e-6, "label_smoothing": 0.1, "aug": "full",
    "amp": True, "early_stopping_patience": 5, "seed": 42, "num_workers": 4, "device": "auto",
    "dropout": 0.3, "dropout_resnet": 0.0,
}

# (exp_id, group, 中文标签, 相对 R0 的覆盖项, 展示的取值)
EXPERIMENTS = [
    # ---- 参考配置 ----
    ("R0", "base", "参考配置 R0（AdamW, lr=3e-4, bs=32, full, 预训练微调）", {}, "—"),
    # ---- 学习率 ----
    ("A1", "lr", "学习率 lr=1e-4", {"lr": 1e-4}, "1e-4"),
    ("A3", "lr", "学习率 lr=1e-3", {"lr": 1e-3}, "1e-3"),
    ("A4", "lr", "学习率 lr=3e-3", {"lr": 3e-3}, "3e-3"),
    # ---- 批大小 ----
    ("B1", "batch", "批大小 batch=16", {"batch_size": 16}, "16"),
    ("B3", "batch", "批大小 batch=64", {"batch_size": 64}, "64"),
    # ---- 优化器与正则化 ----
    ("C1", "opt", "SGD+Momentum(0.9), lr=1e-3", {"optimizer": "sgd", "momentum": 0.9, "lr": 1e-3}, "SGD lr=1e-3"),
    ("C2", "opt", "优化器 Adam（lr=3e-4）", {"optimizer": "adam"}, "Adam"),
    ("C3", "opt", "权重衰减 wd=1e-2", {"weight_decay": 1e-2}, "wd=1e-2"),
    ("C4", "opt", "关闭标签平滑 label_smoothing=0", {"label_smoothing": 0.0}, "LS=0"),
    ("C5", "opt", "分类头 Dropout p=0.3", {"dropout_resnet": 0.3}, "Dropout 0.3"),
    # ---- 数据增强 ----
    ("D0", "aug", "无数据增强 aug=none", {"aug": "none"}, "none"),
    ("D1", "aug", "仅随机裁剪+翻转 aug=flip", {"aug": "flip"}, "flip"),
    ("D2", "aug", "裁剪+翻转+旋转 aug=basic", {"aug": "basic"}, "basic"),
    ("D4", "aug", "强增强 aug=strong", {"aug": "strong"}, "strong"),
    # ---- 预训练权重与冻结策略 ----
    ("E1", "pre", "ResNet-18 从头训练（无预训练权重）", {"pretrained": False}, "scratch"),
    ("E2", "pre", "预训练骨干冻结，仅训练分类头", {"pretrained": True, "freeze_backbone": True}, "frozen"),
    ("E3", "pre", "FruitLeNet 小型 CNN 从头训练", {"model": "fruitlenet", "pretrained": False, "epochs": 15,
                                                    "early_stopping_patience": 5}, "FruitLeNet"),
]

RESULT_COLUMNS = ["exp_id", "group", "label", "value", "val_acc", "val_loss", "test_acc", "test_top3_acc",
                  "best_epoch", "epochs_run", "stopped_early", "total_time_sec", "avg_epoch_time_sec",
                  "total_params", "trainable_params", "model", "pretrained", "freeze_backbone",
                  "optimizer", "lr", "batch_size", "weight_decay", "label_smoothing", "aug", "dropout_resnet"]


def _test_eval(run_name):
    """用验证集最优检查点在测试集上评估一次（不参与调参）。"""
    cfg = dict(R0)
    cfg["device"] = "auto"
    device = resolve_device("auto")
    model, meta = load_checkpoint_model(MODEL_DIR / f"{run_name}_best.pth", device)
    loaders, _ = build_dataloaders(cfg, batch_size=64)
    res = evaluate(model, loaders["test"], criterion=None, device=device, num_classes=cfg["num_classes"])
    return res


def main():
    ap = argparse.ArgumentParser(description="超参数 / 消融对比实验")
    ap.add_argument("--groups", default="", help="只运行这些分组，逗号分隔：base,lr,batch,opt,aug,pre")
    ap.add_argument("--only", default="", help="只运行这些 exp_id，逗号分隔，如 R0,A1")
    ap.add_argument("--force", action="store_true", help="忽略已有结果强制重跑")
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    only = [e.strip() for e in args.only.split(",") if e.strip()]

    res_path = RES_DIR / "ablation_results.csv"
    if res_path.exists() and not args.force:
        df = pd.read_csv(res_path)
    else:
        df = pd.DataFrame(columns=RESULT_COLUMNS)
    done = set(df["exp_id"].tolist()) if len(df) else set()

    for exp_id, group, label, override, value in EXPERIMENTS:
        if groups and group not in groups:
            continue
        if only and exp_id not in only:
            continue
        if exp_id in done and not args.force:
            print(f"[跳过] {exp_id} {label} 已有结果")
            continue
        run_name = f"exp_{exp_id}"
        cfg = {**R0, **override, "run_name": run_name}
        t0 = time.time()
        hist = fit(cfg, verbose=True)
        test_res = _test_eval(run_name)
        row = {
            "exp_id": exp_id, "group": group, "label": label, "value": value,
            "val_acc": round(hist["best"]["val_acc"], 6), "val_loss": round(hist["best"]["val_loss"], 6),
            "test_acc": round(float(test_res["acc"]), 6), "test_top3_acc": round(float(test_res["top3_acc"]), 6),
            "best_epoch": hist["best"]["epoch"], "epochs_run": hist["epochs_run"],
            "stopped_early": hist["stopped_early"], "total_time_sec": hist["total_time_sec"],
            "avg_epoch_time_sec": hist["avg_epoch_time_sec"],
            "total_params": hist["total_params"], "trainable_params": hist["trainable_params"],
            "model": cfg["model"], "pretrained": cfg["pretrained"], "freeze_backbone": cfg["freeze_backbone"],
            "optimizer": cfg["optimizer"], "lr": cfg["lr"], "batch_size": cfg["batch_size"],
            "weight_decay": cfg["weight_decay"], "label_smoothing": cfg["label_smoothing"],
            "aug": cfg["aug"], "dropout_resnet": cfg.get("dropout_resnet", 0.0),
        }
        df = df[df["exp_id"] != exp_id] if len(df) else df
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(res_path, index=False, encoding="utf-8-sig")
        print(f"[完成] {exp_id} {label}: val_acc={row['val_acc']:.4f} val_loss={row['val_loss']:.4f} "
              f"test_acc={row['test_acc']:.4f} 用时 {time.time() - t0:.1f}s\n", flush=True)

    if len(df):
        order = [e[0] for e in EXPERIMENTS]
        df["_o"] = df["exp_id"].map({k: i for i, k in enumerate(order)}).fillna(99)
        df = df.sort_values("_o").drop(columns="_o")
        df.to_csv(res_path, index=False, encoding="utf-8-sig")
        print(df[["exp_id", "group", "value", "val_acc", "val_loss", "test_acc", "best_epoch",
                  "epochs_run", "stopped_early", "total_time_sec"]].to_string(index=False))


if __name__ == "__main__":
    main()
