# -*- coding: utf-8 -*-
"""全局路径、类别映射与默认超参数。

所有脚本共用本文件中的路径常量；训练相关的超参数以字典 `DEFAULT_TRAIN_CONFIG`
给出默认值，实际运行时由 ``configs/*.json`` 配置文件与命令行 ``--set k=v`` 覆盖，
不在训练脚本中硬编码。
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 目录结构
# ---------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent          # .../实验资料/code
BASE_DIR = CODE_DIR.parent                          # .../实验资料
DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw" / "extracted" / "MY_data"   # 原始数据（Kaggle 压缩包解压）
RAW_ZIP = DATASET_DIR / "raw" / "fruit10.zip"
PROCESSED_DIR = DATASET_DIR / "processed"           # 划分后的 train/val/test
DEMO_DIR = DATASET_DIR / "demo_images"              # 推理演示图片（原数据集 predict 目录）
ROBUST_DIR = DATASET_DIR / "robustness_cases"       # 异常情况测试样例

OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"
RES_DIR = OUT_DIR / "results"
MODEL_DIR = OUT_DIR / "models"
CONFIG_DIR = CODE_DIR / "configs"

for _d in (DATASET_DIR, PROCESSED_DIR, OUT_DIR, FIG_DIR, LOG_DIR, RES_DIR, MODEL_DIR, CONFIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 类别映射：原始文件夹名（大小写/拼写不规范） -> 规范类别名
# 原始数据中 "pinenapple" 拼写有误、"stawberries" 拼写有误且 train/test 大小写不一致，
# 统一规范化为标准英文名，中文名称仅用于图表与报告展示。
# ---------------------------------------------------------------------------
RAW_CLASS_ALIASES = {
    "apple": "apple",
    "avocado": "avocado",
    "banana": "banana",
    "cherry": "cherry",
    "kiwi": "kiwi",
    "mango": "mango",
    "orange": "orange",
    "pinenapple": "pineapple",
    "pineapple": "pineapple",
    "stawberries": "strawberry",
    "strawberries": "strawberry",
    "watermelon": "watermelon",
}

# 规范类别顺序（按英文字母序固定，类别索引以 class_mapping.json 为准）
CLASS_NAMES = [
    "apple", "avocado", "banana", "cherry", "kiwi",
    "mango", "orange", "pineapple", "strawberry", "watermelon",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

DISPLAY_NAMES = {
    "apple": "苹果", "avocado": "牛油果", "banana": "香蕉", "cherry": "樱桃",
    "kiwi": "猕猴桃", "mango": "芒果", "orange": "橙子", "pineapple": "菠萝",
    "strawberry": "草莓", "watermelon": "西瓜",
}
CLASS_NAMES_ZH = [DISPLAY_NAMES[c] for c in CLASS_NAMES]

# 类别英文名 -> 中文名（用于图表 "apple 苹果" 形式的标签）
def zh_label(cls: str) -> str:
    """返回 'apple 苹果' 形式的双语类别标签。"""
    return f"{cls} {DISPLAY_NAMES.get(cls, '')}".strip()


# ---------------------------------------------------------------------------
# 数据划分与预处理常量
# ---------------------------------------------------------------------------
SPLIT_RATIO = (0.6, 0.2, 0.2)     # 训练 : 验证 : 测试 = 6 : 2 : 2
SPLIT_SEED = 42                   # 划分随机种子
MIN_SIDE = 32                     # 任一边小于 32 像素视为尺寸异常样本
MAX_ASPECT = 4.0                  # 长宽比超过该值视为极端长宽比（保留但记录）

# 近重复判定（多线索联合）：仅用 dHash 会把“白底商品图”误判为重复，
# 因此再结合 16×16 彩色缩略图 RMSE 与 HSV 颜色直方图交集：
#   (1) dHash<=4 且 RMSE<25 且 直方图交集>=0.75  -> 同源图像（重新保存 / 缩放 / 轻微裁剪）
#   (2) dHash<=4 且 RMSE<40 且 直方图交集>=0.85  -> 同源但裁剪位移较大的强一致对
#   (3) RMSE<6 且 直方图交集>=0.90               -> 视觉几乎一致的强一致对（不依赖 dHash）
# 精确重复始终以文件 MD5 判定。
DHASH_MAX_DIST = 4
NEAR_DUP_RULES = {
    "rmse_loose": 25.0, "hist_loose": 0.75,
    "rmse_strict": 40.0, "hist_strict": 0.85,
    "rmse_global": 6.0, "hist_global": 0.90,
}

# ImageNet 统计量：预训练权重基于该统计量训练，从头训练的模型也统一使用，
# 以保证训练、验证、测试与推理的预处理完全一致
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# 训练默认配置（可被 JSON 配置文件 / 命令行覆盖）
# ---------------------------------------------------------------------------
DEFAULT_TRAIN_CONFIG = {
    "run_name": "resnet18_finetune",
    "model": "resnet18",            # fruitlenet | resnet18
    "pretrained": True,             # 是否加载 torchvision 官方 ResNet-18 预训练权重
    "freeze_backbone": False,       # 是否冻结除分类头以外的全部参数
    "num_classes": len(CLASS_NAMES),
    "image_size": 224,              # 网络输入尺寸（中心裁剪 / 随机裁剪输出）
    "resize_size": 256,             # 先把短边缩放到该尺寸
    "batch_size": 32,
    "epochs": 30,
    "optimizer": "adamw",           # adamw | adam | sgd
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "momentum": 0.9,                # 仅 SGD 使用
    "scheduler": "cosine",          # cosine | step | plateau | none
    "eta_min": 1e-6,                # 余弦退火的最小学习率
    "label_smoothing": 0.1,         # 标签平滑系数（0 表示关闭）
    "aug": "full",                  # none | flip | basic | full | strong
    "dropout": 0.3,                 # FruitLeNet 分类头 Dropout 概率
    "dropout_resnet": 0.0,          # ResNet-18 分类头 Dropout（正则化对比实验用）
    "amp": True,                    # 混合精度训练
    "early_stopping_patience": 8,   # 验证集准确率连续多少轮不提升则早停
    "early_stopping_min_delta": 0.0,
    "seed": 42,
    "num_workers": 4,               # Windows 下 DataLoader 多进程数
    "device": "auto",               # auto | cuda | cpu
    "data_dir": str(PROCESSED_DIR),
}
