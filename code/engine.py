# -*- coding: utf-8 -*-
"""训练引擎模块：随机种子、优化器/调度器构建、单轮训练与评估、早停训练循环、检查点读写。"""
import copy
import csv
import gc
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import (DISPLAY_NAMES, LOG_DIR, MODEL_DIR, RES_DIR, NORM_MEAN, NORM_STD)
from data_utils import build_dataloaders
from models import build_model, count_parameters


# ---------------------------------------------------------------------------
# 可复现性与设备
# ---------------------------------------------------------------------------
def seed_everything(seed=42):
    """固定 Python / NumPy / PyTorch / cuDNN 的随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name="auto"):
    """解析设备设置：auto 优先 CUDA；指定 cuda 但不可用时给出提示并降级到 CPU。"""
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("[警告] 未检测到可用的 CUDA 设备，已自动降级为 CPU 运行（训练会明显变慢）")
        return torch.device("cpu")
    return torch.device(name)


def cuda_environment():
    """返回环境版本信息字典（写入训练日志/报告用）。"""
    info = {
        "python": os.sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count(),
        "platform": os.sys.platform,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": props.name, "gpu_memory_gb": round(props.total_memory / 1024 ** 3, 2),
                     "gpu_capability": f"{props.major}.{props.minor}"})
    return info


# ---------------------------------------------------------------------------
# 优化器与学习率调度器
# ---------------------------------------------------------------------------
def build_optimizer(model, cfg):
    """按配置构建优化器：adamw / adam / sgd（带动量）。只优化 requires_grad=True 的参数。"""
    name = str(cfg.get("optimizer", "adamw")).lower()
    params = [p for p in model.parameters() if p.requires_grad]
    lr, wd = float(cfg["lr"]), float(cfg.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=float(cfg.get("momentum", 0.9)), weight_decay=wd)
    raise ValueError(f"未知优化器 {name!r}，可选：adamw / adam / sgd")


def build_scheduler(optimizer, cfg):
    """按配置构建学习率调度策略：cosine 余弦退火 / step 阶梯衰减 / plateau / none。"""
    name = str(cfg.get("scheduler", "cosine")).lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(cfg["epochs"]), eta_min=float(cfg.get("eta_min", 0.0)))
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(cfg.get("step_size", 10)), gamma=float(cfg.get("gamma", 0.1)))
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=int(cfg.get("plateau_patience", 3)))
    if name in ("none", ""):
        return None
    raise ValueError(f"未知调度器 {name!r}，可选：cosine / step / plateau / none")


# ---------------------------------------------------------------------------
# 单轮训练与评估
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None,
                    amp=False, grad_clip=0.0, freeze_bn=False):
    """训练一个 epoch，返回 (平均训练损失, 训练准确率)。

    ``freeze_bn=True`` 用于“冻结骨干仅训练分类头”的迁移学习设置：保持 BatchNorm 层
    处于 eval 模式（使用预训练权重的滑动均值/方差，不再更新），只训练分类头参数。
    """
    model.train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        total += bs
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion=None, device="cpu", num_classes=10,
             return_details=False):
    """在验证集/测试集上评估，返回 loss、Top-1 准确率、Top-3 准确率。

    ``return_details=True`` 时额外返回每个样本的类别概率矩阵 ``probs``、真实标签
    ``targets`` 与样本路径 ``paths``（用于混淆矩阵、误差样本与置信度分布分析）。
    """
    model.eval()
    total_loss, correct, top3, total = 0.0, 0, 0, 0
    probs_list, target_list, path_list = [], [], []
    k_top = min(3, num_classes)
    for batch in loader:
        if len(batch) == 3:
            x, y, paths = batch
        else:
            x, y = batch
            paths = None
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x).float()
        if criterion is not None:
            total_loss += criterion(logits, y).item() * y.size(0)
        probs = torch.softmax(logits, dim=1)
        topk = probs.topk(k_top, dim=1).indices
        correct += (logits.argmax(1) == y).sum().item()
        top3 += (topk == y[:, None]).any(dim=1).sum().item()
        total += y.size(0)
        if return_details:
            probs_list.append(probs.cpu())
            target_list.append(y.cpu())
            if paths is not None:
                path_list += list(paths)
    res = {"loss": (total_loss / max(total, 1)) if criterion is not None else None,
           "acc": correct / max(total, 1), "top3_acc": top3 / max(total, 1), "n": total}
    if return_details:
        res["probs"] = (torch.cat(probs_list).numpy() if probs_list
                        else np.zeros((0, num_classes), np.float32))
        res["targets"] = (torch.cat(target_list).numpy() if target_list
                          else np.zeros((0,), np.int64))
        res["paths"] = path_list
    return res


# ---------------------------------------------------------------------------
# 检查点
# ---------------------------------------------------------------------------
def _plain_config(cfg):
    """只保留可 JSON 序列化的原始类型，避免检查点里混入 Path 等对象。"""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = list(v)
        else:
            out[k] = str(v)
    return out


def save_checkpoint(path, model, cfg, class_names, epoch, val_acc, val_loss, run_name):
    """保存最佳模型检查点：权重 + 推理所需的全部元数据（类别、输入尺寸、归一化参数、配置）。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "run_name": run_name,
        "model_name": str(cfg["model"]).lower(),
        "num_classes": int(cfg.get("num_classes", len(class_names))),
        "class_names": list(class_names),
        "display_names_zh": [DISPLAY_NAMES.get(c, "") for c in class_names],
        "image_size": int(cfg["image_size"]),
        "resize_size": int(cfg["resize_size"]),
        "norm_mean": list(NORM_MEAN),
        "norm_std": list(NORM_STD),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "epoch": int(epoch),
        "val_acc": float(val_acc),
        "val_loss": float(val_loss),
        "config": _plain_config(cfg),
        "torch_version": str(torch.__version__),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(ckpt, str(path))


def load_checkpoint_model(ckpt_path, device="auto"):
    """从检查点恢复模型，返回 (model, ckpt_meta)。权重路径错误或文件损坏时给出明确提示。"""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"权重文件不存在：{ckpt_path}\n"
            f"请先运行 03_train.py 训练生成权重，或用 --weights 指定 .pth 文件的正确路径。")
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        # 兼容旧版检查点（元数据中含 torch.TorchVersion 等安全白名单外的对象）：
        # 仅对本项目自己生成的本地权重文件退回到 weights_only=False 重试
        try:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        except Exception:  # noqa: BLE001
            raise RuntimeError(
                f"权重文件无法读取（可能已损坏或不是本项目的检查点）：{ckpt_path}（{type(e).__name__}: {e}）") from e
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "class_names" not in ckpt:
        raise RuntimeError(f"权重文件格式不正确（缺少 state_dict / class_names）：{ckpt_path}")
    dev = resolve_device(device) if isinstance(device, str) else device
    cfg = dict(ckpt["config"])
    cfg["pretrained"] = False          # 权重已完整包含在 state_dict 中，无需重新下载预训练权重
    cfg["freeze_backbone"] = False
    cfg["num_classes"] = int(ckpt["num_classes"])
    model = build_model(cfg)
    try:
        model.load_state_dict(ckpt["state_dict"])
    except RuntimeError as e:
        raise RuntimeError(f"权重与模型结构不匹配：{ckpt_path}（{e}）") from e
    model.to(dev).eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("state_dict", "config")}
    meta["config"] = ckpt["config"]
    return model, meta


# ---------------------------------------------------------------------------
# 完整训练流程（早停 + 保存最优检查点 + 日志）
# ---------------------------------------------------------------------------
def fit(cfg, verbose=True):
    """按配置完成一次完整训练。

    返回 history 字典（含逐轮损失/准确率、最佳轮次、总耗时、环境信息等），并写出：
      outputs/models/{run_name}_best.pth    验证集最优检查点
      outputs/results/history_{run_name}.json   训练历史
      outputs/logs/train_{run_name}.csv        逐轮训练日志
    早停：监控验证集准确率（相等时比较验证损失），连续 patience 轮未提升则停止。
    """
    run_name = cfg["run_name"]
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))
    loaders, class_names = build_dataloaders(cfg)

    model = build_model(cfg, verbose=verbose).to(device)
    total_params, trainable_params = count_parameters(model)

    criterion_train = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    criterion_eval = nn.CrossEntropyLoss()          # 验证损失使用无平滑的原始交叉熵，便于比较
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    sched_name = str(cfg.get("scheduler", "cosine")).lower()
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(cfg.get("grad_clip", 0.0))

    epochs = int(cfg["epochs"])
    patience = int(cfg.get("early_stopping_patience", 0))
    min_delta = float(cfg.get("early_stopping_min_delta", 0.0))
    ckpt_path = MODEL_DIR / f"{run_name}_best.pth"

    history = {
        "run_name": run_name, "config": _plain_config(cfg),
        "class_names": class_names, "total_params": total_params, "trainable_params": trainable_params,
        "device": str(device), "amp": use_amp, "seed": seed, "torch_version": torch.__version__,
        "env": cuda_environment(),
        "epoch": [], "lr": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
        "epoch_time_sec": [],
        "best": {}, "stopped_early": False, "epochs_run": 0, "total_time_sec": 0.0,
    }
    best_acc, best_loss, best_epoch = -1.0, float("inf"), 0
    bad_epochs = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if verbose:
        print(f"\n[{run_name}] 模型={cfg['model']} pretrained={cfg.get('pretrained')} "
              f"freeze={cfg.get('freeze_backbone')} 参数量={total_params:,} 设备={device} AMP={use_amp}")
        print(f"[{run_name}] batch={cfg['batch_size']} epochs={epochs} opt={cfg['optimizer']} lr={cfg['lr']} "
              f"wd={cfg.get('weight_decay')} sched={sched_name} aug={cfg.get('aug')} ls={cfg.get('label_smoothing')} "
              f"patience={patience}")
        print(f"{'ep':>3} {'lr':>10} {'train_loss':>10} {'train_acc':>9} {'val_loss':>9} {'val_acc':>8} {'time':>6}")

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion_train, optimizer, device,
                                          scaler=scaler, amp=use_amp, grad_clip=grad_clip,
                                          freeze_bn=bool(cfg.get("freeze_backbone", False)))
        va = evaluate(model, loaders["val"], criterion_eval, device, num_classes=cfg["num_classes"])
        if sched_name == "plateau":
            scheduler.step(va["acc"])
        elif scheduler is not None:
            scheduler.step()
        ep_time = time.time() - t0

        improved = (va["acc"] > best_acc + min_delta) or (
            abs(va["acc"] - best_acc) <= 1e-12 and va["loss"] < best_loss - 1e-9)
        if improved:
            best_acc, best_loss, best_epoch = float(va["acc"]), float(va["loss"]), epoch
            save_checkpoint(ckpt_path, model, cfg, class_names, epoch, va["acc"], va["loss"], run_name)
            bad_epochs = 0
            mark = " *"
        else:
            bad_epochs += 1
            mark = ""
        history["epoch"].append(epoch)
        history["lr"].append(round(float(lr_now), 8))
        history["train_loss"].append(round(float(tr_loss), 6))
        history["train_acc"].append(round(float(tr_acc), 6))
        history["val_loss"].append(round(float(va["loss"]), 6))
        history["val_acc"].append(round(float(va["acc"]), 6))
        history["epoch_time_sec"].append(round(ep_time, 3))
        if verbose:
            print(f"{epoch:>3} {lr_now:>10.2e} {tr_loss:>10.4f} {tr_acc:>9.4f} {va['loss']:>9.4f} "
                  f"{va['acc']:>8.4f} {ep_time:>5.1f}s{mark}", flush=True)
        if patience > 0 and bad_epochs >= patience:
            history["stopped_early"] = True
            if verbose:
                print(f"[{run_name}] 早停：验证集准确率连续 {patience} 轮未提升，停止于第 {epoch} 轮")
            break

    history["total_time_sec"] = round(time.time() - t_start, 2)
    history["epochs_run"] = len(history["epoch"])
    history["best"] = {"epoch": best_epoch, "val_acc": best_acc, "val_loss": best_loss,
                       "checkpoint": str(ckpt_path)}
    history["avg_epoch_time_sec"] = round(float(np.mean(history["epoch_time_sec"])), 2)
    if device.type == "cuda":
        history["gpu_peak_mem_mb"] = round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)

    # 写出训练日志与历史
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"train_{run_name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_sec"])
        for i in range(len(history["epoch"])):
            w.writerow([history["epoch"][i], history["lr"][i], history["train_loss"][i],
                        history["train_acc"][i], history["val_loss"][i], history["val_acc"][i],
                        history["epoch_time_sec"][i]])
    with open(RES_DIR / f"history_{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[{run_name}] 完成：共 {history['epochs_run']} 轮，总耗时 {history['total_time_sec']:.1f}s，"
              f"最佳第 {best_epoch} 轮 val_acc={best_acc:.4f} val_loss={best_loss:.4f}")
    return history


def _is_oom_error(e):
    """判断异常是否为显存不足（兼容 torch.cuda.OutOfMemoryError 与包装后的 RuntimeError）。"""
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def fit_with_oom_fallback(cfg, max_retries=5, verbose=True):
    """显存不足（CUDA OutOfMemoryError）时的降级处理：清空缓存并把批大小减半后重试。

    返回最终成功的 history；``history["oom_fallback"]`` 记录每次降级的批大小与错误信息。
    若批大小已减到下限（4）仍不足，则重新抛出异常由调用方决定是否改用 CPU。
    """
    cfg = copy.deepcopy(cfg)
    attempts = []
    for _ in range(max_retries + 1):
        try:
            hist = fit(cfg, verbose=verbose)
            hist["oom_fallback"] = attempts
            if attempts:      # 把降级记录回写到磁盘上的训练历史，便于事后核查
                (RES_DIR / f"history_{cfg['run_name']}.json").write_text(
                    json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
            return hist
        except RuntimeError as e:  # noqa: PERF203
            if not _is_oom_error(e):
                raise
            gc.collect()
            torch.cuda.empty_cache()
            old_bs = int(cfg["batch_size"])
            new_bs = max(4, old_bs // 2)
            msg = str(e).splitlines()[0][:120]
            print(f"[显存不足] batch_size={old_bs} 时发生 CUDA OOM：{msg}")
            if new_bs == old_bs:
                print("[显存不足] 批大小已到下限仍无法容纳，请减小 image_size 或改用 CPU 运行")
                raise
            print(f"[显存不足] 已清空显存缓存，降级 batch_size {old_bs} → {new_bs} 后重试")
            attempts.append({"failed_batch_size": old_bs, "new_batch_size": new_bs, "error": msg})
            cfg["batch_size"] = new_bs
    raise RuntimeError("显存不足重试次数已用尽")
