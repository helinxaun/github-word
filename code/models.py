# -*- coding: utf-8 -*-
"""模型定义模块：自行搭建的小型卷积网络（FruitLeNet）与深层残差网络（FruitResNet18）。

说明
----
* 两个网络的全部层结构均在本文件内显式定义，未调用 ``torchvision.models``、
  ``timm.create_model()`` 等高层接口实例化完整网络。
* ``FruitResNet18`` 的模块命名与官方 ResNet-18 的 state_dict 键名完全一致，
  因此可以直接加载官方预训练权重（``load_pretrained_resnet18``）实现迁移学习；
  分类头 ``fc`` 被替换为 ``Linear(512, num_classes)``。
* ``profile_model`` 使用 PyTorch forward hook 逐层记录输入/输出尺寸、参数量、
  乘加运算量（MACs）与感受野，用于生成报告 3.1 节的维度变化表。
"""
import math
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn

RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


# ===========================================================================
# 1. 基线模型：LeNet-5 风格的小型卷积网络
# ===========================================================================
class FruitLeNet(nn.Module):
    """LeNet-5 风格的小型卷积网络（3 个“卷积-BN-ReLU-最大池化”块 + 2 层全连接）。

    输入 3×224×224（以 224 为输入时各层输出见 ``profile_model``）：
      block1: Conv 3→32, 5×5, s1, p2 → BN → ReLU → MaxPool 2×2  (224→112)
      block2: Conv 32→64, 5×5, s1, p2 → BN → ReLU → MaxPool 2×2 (112→56)
      block3: Conv 64→128, 3×3, s1, p1 → BN → ReLU → MaxPool 2×2 (56→28)
      gap4  : AdaptiveAvgPool2d(4)                              (28→4)
      head  : Flatten → Dropout → Linear(2048→256) → ReLU → Dropout → Linear(256→num_classes)
    参考 LeNet-5“两个 5×5 卷积 + 池化降采样 + 全连接分类”的思想，针对 224×224 彩色
    输入做了三点适配：增加第 3 个卷积块、卷积后加批归一化、池化后接 4×4 自适应池化
    再展平，使全连接层参数量控制在合理范围。
    """

    def __init__(self, num_classes=10, dropout=0.3, in_channels=3):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2))
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2, stride=2))
        self.gap = nn.AdaptiveAvgPool2d(4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        return self.classifier(x)


# ===========================================================================
# 2. 深层网络：ResNet-18（基础残差块，结构自行实现）
# ===========================================================================
class BasicBlock(nn.Module):
    """ResNet-18 使用的基础残差块：两层 3×3 卷积 + 恒等/投影捷径。"""

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample      # 通道数或分辨率变化时用 1×1 卷积投影捷径
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity              # 残差连接：学习残差 F(x)，总映射为 F(x)+x
        return self.relu(out)


class FruitResNet18(nn.Module):
    """自实现的 ResNet-18：7×7 卷积主干 + 4 个阶段（每阶段 2 个 BasicBlock）+ 全局平均池化 + 全连接。

    输入 3×224×224 时的输出尺寸：
      conv1 7×7/2 → 64×112×112 → maxpool 3×3/2 → 64×56×56
      layer1 (64,  stride 1) → 64×56×56      layer2 (128, stride 2) → 128×28×28
      layer3 (256, stride 2) → 256×14×14     layer4 (512, stride 2) → 512×7×7
      avgpool → 512 → fc(512→num_classes)
    """

    def __init__(self, num_classes=10, dropout=0.0):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512, num_classes)
        self._initialize_weights()

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, stride=1, downsample=None))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


def load_pretrained_resnet18(model: FruitResNet18, url: str = RESNET18_URL,
                             progress: bool = True):
    """把 torchvision 官方 ResNet-18 预训练权重加载进自实现的 ``FruitResNet18``。

    仅读取官方权重文件中的张量字典（``torch.hub.load_state_dict_from_url``），
    按同名键拷贝除分类头 ``fc`` 外的全部参数；分类头保持随机初始化并由调用方替换。
    返回加载报告字典。
    """
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu",
                                               progress=progress)
    own = model.state_dict()
    new_state, skipped = {}, []
    for k, v in state.items():
        if k.startswith("fc."):
            skipped.append(k)
            continue
        if k in own and own[k].shape == v.shape:
            new_state[k] = v
        else:
            skipped.append(k)
    # 官方旧版权重文件不含 BatchNorm 的 num_batches_tracked 统计缓冲（其值为 0，不影响推理与微调）
    missing_backbone = [k for k in own if k not in new_state and not k.startswith("fc.")
                        and not k.endswith("num_batches_tracked")]
    if missing_backbone:
        raise RuntimeError(f"预训练权重与自实现 ResNet-18 结构不匹配，缺少键：{missing_backbone[:5]}")
    model.load_state_dict({**own, **new_state})
    return {"loaded_keys": len(new_state), "skipped_keys": skipped,
            "fc_initialized_randomly": True, "source_url": url}


# ===========================================================================
# 3. 模型工厂
# ===========================================================================
MODEL_CHOICES = ("fruitlenet", "resnet18")


def build_model(cfg, verbose=False):
    """按配置字典构建模型，并处理预训练权重与骨干冻结。

    cfg 需包含 model / num_classes，可选 pretrained / freeze_backbone / dropout。
    """
    name = str(cfg.get("model", "fruitlenet")).lower()
    num_classes = int(cfg.get("num_classes", 10))
    if name == "fruitlenet":
        model = FruitLeNet(num_classes=num_classes, dropout=float(cfg.get("dropout", 0.3)))
        if cfg.get("pretrained"):
            raise ValueError("FruitLeNet 为从头训练的小型网络，不支持 pretrained=True（请设置 pretrained=false）")
        if cfg.get("freeze_backbone"):
            raise ValueError("FruitLeNet 无预训练骨干，不能设置 freeze_backbone=True")
    elif name == "resnet18":
        model = FruitResNet18(num_classes=num_classes, dropout=float(cfg.get("dropout_resnet", 0.0)))
        if cfg.get("pretrained"):
            report = load_pretrained_resnet18(model, progress=verbose)
            if verbose:
                print(f"[预训练] 已加载官方 ResNet-18 权重：{report['loaded_keys']} 个张量，跳过 {len(report['skipped_keys'])} 个")
        if cfg.get("freeze_backbone"):
            if not cfg.get("pretrained"):
                raise ValueError("freeze_backbone=True 必须同时设置 pretrained=True（冻结的是 ImageNet 预训练骨干）")
            for pname, p in model.named_parameters():
                p.requires_grad = pname.startswith("fc.")
    else:
        raise ValueError(f"未知模型 {name!r}，可选：{MODEL_CHOICES}")
    return model


def count_parameters(model):
    """返回 (总参数量, 可训练参数量)。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


# ===========================================================================
# 4. 结构剖析：逐层输出尺寸、参数量、MACs 与感受野
# ===========================================================================
def _fmt_shape(shape):
    return "×".join(str(int(s)) for s in shape)


def _module_desc(mod):
    """生成模块的配置参数字符串（卷积核、通道、步长、填充等）。"""
    t = type(mod).__name__
    if isinstance(mod, nn.Conv2d):
        k = mod.kernel_size
        s = mod.stride
        p = mod.padding
        d = (f"Conv2d {mod.in_channels}→{mod.out_channels}, "
             f"k={k[0]}×{k[1]}, s={s[0]}, p={p[0] if isinstance(p, tuple) else p}")
        if mod.groups != 1:
            d += f", groups={mod.groups}"
        if mod.bias is None:
            d += ", bias=False"
        return d
    if isinstance(mod, nn.BatchNorm2d):
        return f"BatchNorm2d({mod.num_features})"
    if isinstance(mod, nn.ReLU):
        return "ReLU"
    if isinstance(mod, nn.MaxPool2d):
        k, s = mod.kernel_size, mod.stride
        p = mod.padding
        return f"MaxPool2d k={k}×{k}, s={s}, p={p}"
    if isinstance(mod, nn.AdaptiveAvgPool2d):
        o = mod.output_size
        return f"AdaptiveAvgPool2d({o})"
    if isinstance(mod, nn.Linear):
        return f"Linear {mod.in_features}→{mod.out_features}"
    if isinstance(mod, nn.Dropout):
        return f"Dropout(p={mod.p})"
    if isinstance(mod, nn.Flatten):
        return "Flatten"
    return t


def _layer_macs(mod, out_shape, in_shape):
    """计算单个叶模块的乘加次数 MACs（仅卷积层与全连接层计）。"""
    if isinstance(mod, nn.Conv2d):
        c_out, h_out, w_out = out_shape
        k_h, k_w = mod.kernel_size
        return int(c_out * h_out * w_out * (mod.in_channels // mod.groups) * k_h * k_w)
    if isinstance(mod, nn.Linear):
        return int(mod.in_features * mod.out_features * math.prod(out_shape[:-1]) if out_shape else 0)
    return 0


def profile_model(model, input_size=(3, 224, 224), device="cpu"):
    """用 forward hook 逐层记录：配置、输入/输出尺寸、参数量、MACs、感受野。

    感受野按标准递推公式计算：r_out = r_in + (k-1)·j_in，j_out = j_in · s
    （r 为感受野边长，j 为特征图上一个像素对应的输入步长，初始 r=1, j=1；
    自适应池化按等效核 k≈⌈H_in/H_out⌉、步长 s≈⌊H_in/H_out⌋ 近似）。
    返回 (逐层记录列表, 汇总字典)。
    """
    model = model.to(device).eval()
    records, hooks = [], []
    leaves = [(n, m) for n, m in model.named_modules() if len(list(m.children())) == 0]

    def make_hook(name):
        def hook(mod, inp, out):
            in_t = inp[0]
            in_shape = tuple(in_t.shape[1:])
            out_shape = tuple(out.shape[1:]) if isinstance(out, torch.Tensor) else ()
            records.append({"name": name, "type": type(mod).__name__, "module": mod,
                            "in": in_shape, "out": out_shape})
        return hook

    for n, m in leaves:
        hooks.append(m.register_forward_hook(make_hook(n)))
    with torch.no_grad():
        model(torch.zeros(1, *input_size, device=device))
    for h in hooks:
        h.remove()
    model.to("cpu")

    rf, jump = 1, 1
    rows, total_macs = [], 0
    for rec in records:
        mod, in_shape, out_shape = rec["module"], rec["in"], rec["out"]
        params = sum(p.numel() for p in mod.parameters(recurse=False))
        macs = _layer_macs(mod, out_shape, in_shape)
        total_macs += macs
        rf_before = rf
        if isinstance(mod, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            k = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size,) * 2
            s = mod.stride if mod.stride is not None else (1, 1)
            s = s if isinstance(s, tuple) else (s,) * 2
            # 两个方向取较小值作为有效感受野边长估计
            rf = rf + (max(k[0], k[1]) - 1) * jump
            jump = jump * max(s[0], s[1])
        elif isinstance(mod, nn.AdaptiveAvgPool2d):
            h_in, h_out = in_shape[1], out_shape[1]
            if h_out == 1:                      # 全局池化：感受野覆盖整个特征图
                rf = rf + (h_in - 1) * jump
                jump = jump * h_in
            else:
                k = math.ceil(h_in / h_out)
                s = max(h_in // h_out, 1)
                rf = rf + (k - 1) * jump
                jump = jump * s
        rows.append({
            "idx": len(rows) + 1, "name": rec["name"], "type": rec["type"],
            "config": _module_desc(mod), "in": _fmt_shape(in_shape), "out": _fmt_shape(out_shape),
            "params": int(params), "macs": int(macs), "rf": int(rf), "rf_before": int(rf_before),
            "out_channels": int(out_shape[0]) if len(out_shape) == 3 else None,
        })
    total_params = int(sum(p.numel() for p in model.parameters()))
    summary = {
        "total_params": total_params,
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "total_macs": int(total_macs),
        "total_flops": int(total_macs * 2),      # 一次乘加 = 2 次浮点运算
        "macs_m": round(total_macs / 1e6, 3),
        "flops_g": round(total_macs * 2 / 1e9, 3),
        "input_size": list(input_size),
        "final_rf": int(rows[-1]["rf"]) if rows else 0,
    }
    return rows, summary


# 行过滤与阶段聚合（用于生成报告中的简洁表格）
_TABLE_SKIP_TYPES = {"Dropout", "Flatten"}


def compact_rows(rows):
    """去掉 Dropout / Flatten 等无参数行，保留卷积、BN、激活、池化与全连接层。"""
    out = []
    for r in rows:
        if r["type"] in _TABLE_SKIP_TYPES:
            continue
        out.append(r)
    return out


_RESNET_STAGE_DESC = {
    "conv1": "7×7 卷积, 64 通道, s=2, p=3",
    "bn1": "BatchNorm2d(64)",
    "relu": "ReLU",
    "maxpool": "MaxPool 3×3, s=2, p=1",
    "layer1": "2×BasicBlock: [3×3 Conv 64, BN, ReLU, 3×3 Conv 64, BN] ×2, s=1",
    "layer2": "2×BasicBlock: 首块 1×1 Conv 投影捷径 s=2, 通道 64→128, 其余同上",
    "layer3": "2×BasicBlock: 首块 1×1 Conv 投影捷径 s=2, 通道 128→256",
    "layer4": "2×BasicBlock: 首块 1×1 Conv 投影捷径 s=2, 通道 256→512",
    "avgpool": "AdaptiveAvgPool2d(1) 全局平均池化",
    "fc": "Linear 512→10（替换原 1000 类分类头）",
}


def stage_rows_resnet18(rows):
    """把 ResNet-18 的逐层记录按阶段汇总为 10 行（conv1/bn1/relu/maxpool/layer1~4/avgpool/fc）。"""
    groups = OrderedDict((k, []) for k in _RESNET_STAGE_DESC)
    for r in rows:
        key = r["name"].split(".")[0]
        if key in groups:
            groups[key].append(r)
    out, idx = [], 0
    for key, recs in groups.items():
        if not recs:
            continue
        idx += 1
        kind = {"conv1": "Conv2d", "bn1": "BatchNorm2d", "relu": "ReLU", "maxpool": "MaxPool2d",
                "layer1": "BasicBlock×2", "layer2": "BasicBlock×2", "layer3": "BasicBlock×2",
                "layer4": "BasicBlock×2", "avgpool": "AdaptiveAvgPool2d", "fc": "Linear"}[key]
        out.append({
            "idx": idx, "name": key, "type": kind, "config": _RESNET_STAGE_DESC[key],
            "in": recs[0]["in"], "out": recs[-1]["out"],
            "params": int(sum(r["params"] for r in recs)), "macs": int(sum(r["macs"] for r in recs)),
            "rf": int(recs[-1]["rf"]),
        })
    return out


def format_rows_for_table(rows, keys=("idx", "name", "type", "config", "in", "out", "params", "macs", "rf")):
    """把剖析结果转换为易于保存/排版的行字典列表。"""
    return [{k: r[k] for k in keys} for r in rows]


if __name__ == "__main__":
    # 自检：打印两种模型在 224×224 输入下的维度变化、参数量与计算量
    for name, cfg in [("FruitLeNet", {"model": "fruitlenet", "pretrained": False}),
                      ("FruitResNet18(从头训练)", {"model": "resnet18", "pretrained": False})]:
        m = build_model(cfg)
        rows, summ = profile_model(m)
        print(f"\n===== {name} =====")
        for r in rows:
            if r["type"] in ("Dropout", "Flatten"):
                continue
            print(f"{r['idx']:>3} {r['name']:<28} {r['type']:<20} {r['in']:<12} -> {r['out']:<12} "
                  f"params={r['params']:>9,d} macs={r['macs']:>12,d} rf={r['rf']}")
        print(f"总参数 {summ['total_params']:,}  可训练 {summ['trainable_params']:,}  "
              f"MACs {summ['total_macs']/1e6:.2f} M  FLOPs {summ['flops_g']:.2f} G")
