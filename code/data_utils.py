# -*- coding: utf-8 -*-
"""数据加载模块：Dataset、DataLoader、数据增强与确定性预处理。

设计要点
--------
* **预处理一致性**：验证/测试/推理统一使用 ``build_eval_transform``（Resize 短边到
  ``resize_size`` → CenterCrop ``image_size`` → ToTensor → Normalize）；训练集使用
  ``build_train_transform``，在同样的 Resize 之后用随机裁剪替代中心裁剪，并叠加随机
  水平翻转、随机旋转、颜色抖动等增强。训练脚本、评估脚本与推理脚本都调用本模块的
  函数，保证训练、验证、推理的预处理流程完全一致。
* **类别映射**：标签索引来自 ``dataset/class_mapping.json``（固定顺序），与目录遍历
  顺序解耦，避免不同平台字母序差异导致标签错位。
* **健壮性**：数据集构建时检查类别目录缺失/为空并给出明确提示；单张图像解码失败时
  不中断训练，发出警告并用标准化后的全零张量（相当于均值灰度图）替代。
"""
import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from config import (PROCESSED_DIR, DATASET_DIR, CLASS_NAMES, NORM_MEAN, NORM_STD)

# 截断图像不直接抛异常，而是交由 __getitem__ 的异常处理逻辑统一捕获
ImageFile.LOAD_TRUNCATED_IMAGES = False
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 数据增强策略表：参数取值即报告 2.4 节所列取值范围
# 注：色调抖动幅度取得较保守（0.03/0.05），避免水果颜色被改成其他类别的典型颜色；
#     旋转后的空白角用数据均值颜色填充，而不是纯黑。
ROT_FILL = tuple(int(round(m * 255)) for m in NORM_MEAN)
AUG_POLICIES = {
    # 无增强：训练集与验证集使用完全相同的确定性预处理
    "none": {"random_crop": False, "hflip": 0.0, "rotation": 0, "jitter": None, "resized_crop": None, "gray": 0.0},
    # 仅随机裁剪 + 水平翻转
    "flip": {"random_crop": True, "hflip": 0.5, "rotation": 0, "jitter": None, "resized_crop": None, "gray": 0.0},
    # 随机裁剪 + 翻转 + 旋转
    "basic": {"random_crop": True, "hflip": 0.5, "rotation": 10, "jitter": None, "resized_crop": None, "gray": 0.0},
    # 默认完整增强：随机裁剪 + 翻转 + 旋转 + 颜色抖动
    "full": {"random_crop": True, "hflip": 0.5, "rotation": 15, "jitter": (0.3, 0.3, 0.3, 0.03),
             "resized_crop": None, "gray": 0.0},
    # 强增强：随机尺寸裁剪(scale 0.6~1.0) + 翻转 + 旋转 + 更强颜色抖动 + 随机灰度
    "strong": {"random_crop": False, "hflip": 0.5, "rotation": 20, "jitter": (0.4, 0.4, 0.4, 0.05),
               "resized_crop": (0.6, 1.0), "gray": 0.1},
}


# ---------------------------------------------------------------------------
# 预处理与数据增强
# ---------------------------------------------------------------------------
def build_eval_transform(image_size=224, resize_size=256):
    """验证集 / 测试集 / 推理共用的确定性预处理：缩放 → 中心裁剪 → 归一化。"""
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])


def build_train_transform(aug="full", image_size=224, resize_size=256):
    """训练集预处理：与评估相同的缩放/归一化，用随机裁剪替代中心裁剪并叠加数据增强。

    参数
    ----
    aug : 增强策略名，见 ``AUG_POLICIES``（none / flip / basic / full / strong）
    image_size : 网络输入边长（中心裁剪 / 随机裁剪输出尺寸）
    resize_size : 先把图像短边缩放到该尺寸，再裁剪
    """
    if aug not in AUG_POLICIES:
        raise ValueError(f"未知的数据增强策略 aug={aug!r}，可选：{list(AUG_POLICIES)}")
    p = AUG_POLICIES[aug]
    ops = [transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC)]
    if p["resized_crop"] is not None:
        ops.append(transforms.RandomResizedCrop(image_size, scale=p["resized_crop"], ratio=(0.8, 1.25),
                                                interpolation=InterpolationMode.BICUBIC))
    elif p["random_crop"]:
        # Resize 后短边为 256，随机裁剪 224×224：位置随机即平移增强；pad_if_needed 兜底
        ops.append(transforms.RandomCrop(image_size, pad_if_needed=True, padding_mode="reflect"))
    else:
        ops.append(transforms.CenterCrop(image_size))
    if p["hflip"] > 0:
        ops.append(transforms.RandomHorizontalFlip(p=float(p["hflip"])))
    if p["rotation"] > 0:
        ops.append(transforms.RandomRotation(int(p["rotation"]), interpolation=InterpolationMode.BILINEAR,
                                             fill=ROT_FILL))
    if p["jitter"] is not None:
        b, c, s, h = p["jitter"]
        ops.append(transforms.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h))
    if p.get("gray", 0.0) > 0:
        ops.append(transforms.RandomGrayscale(p=float(p["gray"])))
    ops += [transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)]
    return transforms.Compose(ops)


def preprocess_pil(img: Image.Image, image_size=224, resize_size=256) -> torch.Tensor:
    """推理用：把 PIL 图像按验证集同一流程转换为 ``[3, image_size, image_size]`` 张量。"""
    return build_eval_transform(image_size, resize_size)(img.convert("RGB"))


# ---------------------------------------------------------------------------
# 类别映射与目录校验
# ---------------------------------------------------------------------------
def load_class_names(mapping_path=None):
    """读取 class_mapping.json 中的固定类别顺序；文件缺失时回退到 config.CLASS_NAMES。"""
    mapping_path = Path(mapping_path) if mapping_path else DATASET_DIR / "class_mapping.json"
    if mapping_path.exists():
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        names = list(data["classes"])
        if sorted(names) != sorted(CLASS_NAMES):
            raise ValueError(f"class_mapping.json 的类别 {names} 与 config.CLASS_NAMES {CLASS_NAMES} 不一致")
        return names
    return list(CLASS_NAMES)


def validate_split_dir(split_dir: Path, class_names):
    """检查 ``<split_dir>/<类别>/`` 目录结构，返回 {类别: 图像数}。

    类别目录缺失或为空时抛出带中文说明的异常；存在多余目录时给出警告并忽略。
    """
    if not split_dir.exists():
        raise FileNotFoundError(f"数据目录不存在：{split_dir}（请先运行 01_prepare_data.py 生成数据）")
    counts = {}
    missing, empty = [], []
    for cls in class_names:
        d = split_dir / cls
        if not d.is_dir():
            missing.append(cls)
            continue
        n = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
        counts[cls] = n
        if n == 0:
            empty.append(cls)
    if missing:
        raise FileNotFoundError(f"数据目录 {split_dir} 缺少类别文件夹：{missing}")
    if empty:
        raise RuntimeError(f"数据目录 {split_dir} 中以下类别没有任何图像：{empty}")
    extra = [d.name for d in split_dir.iterdir() if d.is_dir() and d.name not in class_names]
    if extra:
        warnings.warn(f"数据目录 {split_dir} 存在未在映射文件中的多余文件夹（已忽略）：{extra}")
    return counts


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
class FruitDataset(Dataset):
    """水果图像分类数据集。

    目录结构：``root/<split>/<类别名>/*.jpg``。标签索引由 ``class_names`` 的顺序决定，
    与 ``class_mapping.json`` 保持一致。``__getitem__`` 返回 ``(tensor, label)``；
    若 ``return_path=True`` 则返回 ``(tensor, label, 相对路径)``，便于误差分析定位原图。
    """

    def __init__(self, root, split="train", transform=None, class_names=None, return_path=False):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.class_names = list(class_names) if class_names is not None else load_class_names()
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.return_path = return_path
        split_dir = self.root / split
        self.class_counts = validate_split_dir(split_dir, self.class_names)
        self.samples = []              # [(Path, label)]
        self.targets = []
        for cls in self.class_names:
            for f in sorted((split_dir / cls).iterdir()):
                if f.is_file() and f.suffix.lower() in IMG_EXTS:
                    self.samples.append((f, self.class_to_idx[cls]))
                    self.targets.append(self.class_to_idx[cls])
        if not self.samples:
            raise RuntimeError(f"数据集 {split_dir} 为空")

    def __len__(self):
        return len(self.samples)

    def path_of(self, idx):
        return self.samples[idx][0]

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
                if self.transform is not None:
                    tensor = self.transform(img)
                else:
                    tensor = transforms.ToTensor()(img)
        except Exception as e:          # noqa: BLE001  损坏图像：告警并用均值图替代，不中断训练
            warnings.warn(f"图像读取失败，已用均值占位图替代：{path.name}"
                          f"（{type(e).__name__}: {e}）")
            h = w = 224
            for t in getattr(self.transform, "transforms", []):
                if isinstance(t, (transforms.CenterCrop, transforms.RandomCrop)):
                    s = t.size[0] if isinstance(t.size, (list, tuple)) else t.size
                    h = w = int(s)
            tensor = torch.zeros(3, h, w)
        if self.return_path:
            return tensor, label, str(path.relative_to(self.root).as_posix())
        return tensor, label


# ---------------------------------------------------------------------------
# DataLoader 构建
# ---------------------------------------------------------------------------
def _seed_worker(worker_id):
    """保证多进程 DataLoader 下每个 worker 的随机种子可复现。"""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_datasets(cfg, data_dir=None):
    """按配置构建 train / val / test 三个 FruitDataset。"""
    data_dir = Path(data_dir or cfg.get("data_dir", PROCESSED_DIR))
    class_names = load_class_names(Path(data_dir) / "class_mapping.json")
    image_size, resize_size = int(cfg["image_size"]), int(cfg["resize_size"])
    train_tf = build_train_transform(cfg.get("aug", "full"), image_size, resize_size)
    eval_tf = build_eval_transform(image_size, resize_size)
    return {
        "train": FruitDataset(data_dir, "train", train_tf, class_names),
        "val": FruitDataset(data_dir, "val", eval_tf, class_names, return_path=True),
        "test": FruitDataset(data_dir, "test", eval_tf, class_names, return_path=True),
        "_class_names": class_names,
        "_data_dir": str(data_dir),
    }


def build_dataloaders(cfg, data_dir=None, batch_size=None):
    """构建三个 DataLoader：训练集打乱，验证/测试集保持固定顺序。"""
    ds = build_datasets(cfg, data_dir)
    bs = int(batch_size or cfg["batch_size"])
    nw = int(cfg.get("num_workers", 4))
    device = cfg.get("device", "auto")
    pin = torch.cuda.is_available() and device != "cpu"
    seed = int(cfg.get("seed", 42))
    g = torch.Generator()
    g.manual_seed(seed)
    common = dict(num_workers=nw, pin_memory=pin, persistent_workers=(nw > 0),
                  worker_init_fn=_seed_worker)
    loaders = {
        "train": DataLoader(ds["train"], batch_size=bs, shuffle=True, generator=g, drop_last=False, **common),
        # 验证/测试集固定 64 张一批，与训练批大小解耦（评估结果与批大小无关，且避免大 batch_size 下评估占满显存）
        "val": DataLoader(ds["val"], batch_size=64, shuffle=False, **common),
        "test": DataLoader(ds["test"], batch_size=64, shuffle=False, **common),
    }
    return loaders, ds["_class_names"]


def denormalize(tensor):
    """把标准化后的张量还原为 [0,1] 的 RGB 图像张量（用于可视化）。"""
    mean = torch.tensor(NORM_MEAN).view(3, 1, 1)
    std = torch.tensor(NORM_STD).view(3, 1, 1)
    return torch.clamp(tensor.cpu() * std + mean, 0, 1)
