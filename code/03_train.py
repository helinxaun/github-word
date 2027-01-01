# -*- coding: utf-8 -*-
"""步骤 3：配置驱动的模型训练入口。

用法示例
--------
python 03_train.py --config configs/resnet18_finetune.json
python 03_train.py --config configs/resnet18_finetune.json --set lr=1e-4 --set epochs=20
python 03_train.py --config configs/fruitlenet.json --device cuda --run-name fruitlenet_pilot

配置来源优先级：DEFAULT_TRAIN_CONFIG（config.py） < JSON/YAML 配置文件 < 命令行 --set 覆盖。
训练完成后在 outputs/models/ 保存验证集最优权重，在 outputs/results/ 与 outputs/logs/ 保存历史。
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BASE_DIR, CONFIG_DIR, LOG_DIR, DEFAULT_TRAIN_CONFIG
from engine import fit_with_oom_fallback

_BOOL_TRUE = {"1", "true", "yes", "y", "on"}
_BOOL_FALSE = {"0", "false", "no", "n", "off"}


def _cast_like(default, raw):
    """把命令行字符串按默认值的类型转换；默认值不存在时按 YAML 规则解析。"""
    if default is None:
        return yaml.safe_load(raw) if isinstance(raw, str) else raw
    if isinstance(raw, (bool, int, float, list)) and not isinstance(raw, str):
        return raw
    if isinstance(default, bool):
        s = str(raw).strip().lower()
        if s in _BOOL_TRUE:
            return True
        if s in _BOOL_FALSE:
            return False
        raise ValueError(f"无法把 {raw!r} 解析为布尔值（可用 true/false）")
    if isinstance(default, int):
        return int(float(raw))
    if isinstance(default, float):
        return float(raw)
    return str(raw)


def parse_overrides(items):
    """解析形如 ['lr=1e-4', 'batch_size=64'] 的覆盖项为字典。"""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set 参数格式应为 key=value，收到：{it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def load_config(config_path=None, overrides=None):
    """合并默认配置、配置文件与命令行覆盖项，返回完整配置字典。"""
    cfg = dict(DEFAULT_TRAIN_CONFIG)
    if config_path:
        p = Path(config_path)
        if not p.is_absolute():
            p = CONFIG_DIR / p
        if not p.exists():
            raise FileNotFoundError(f"配置文件不存在：{p}")
        with open(p, "r", encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
        unknown = [k for k in file_cfg if k not in DEFAULT_TRAIN_CONFIG]
        if unknown:
            raise ValueError(f"配置文件 {p.name} 含未知配置项：{unknown}")
        cfg.update(file_cfg)
    for k, v in (overrides or {}).items():
        if k not in DEFAULT_TRAIN_CONFIG:
            raise ValueError(f"未知配置项 --set {k}=...（可选：{sorted(DEFAULT_TRAIN_CONFIG)}）")
        cfg[k] = _cast_like(DEFAULT_TRAIN_CONFIG[k], v)
    # data_dir 若为相对路径，相对 实验资料/ 根目录解析
    dd = Path(cfg["data_dir"])
    if not dd.is_absolute():
        dd = (BASE_DIR / dd).resolve()
    cfg["data_dir"] = str(dd)
    return cfg


def main():
    ap = argparse.ArgumentParser(description="水果图像分类：配置驱动的模型训练")
    ap.add_argument("--config", default=None, help="配置文件路径（相对 code/configs/ 或绝对路径）")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="覆盖配置项，可多次使用，例如 --set lr=1e-4 --set epochs=20")
    ap.add_argument("--run-name", default=None, help="覆盖配置中的 run_name")
    ap.add_argument("--no-oom-fallback", action="store_true", help="关闭显存不足自动降级批大小的机制")
    args = ap.parse_args()

    try:
        cfg = load_config(args.config, parse_overrides(args.overrides))
    except Exception as e:  # noqa: BLE001  配置错误给出明确提示而不是堆栈崩溃
        print(f"[配置错误] {e}")
        sys.exit(2)
    if args.run_name:
        cfg["run_name"] = args.run_name

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"config_{cfg['run_name']}.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        if args.no_oom_fallback:
            from engine import fit
            history = fit(cfg)
        else:
            history = fit_with_oom_fallback(cfg)
    except FileNotFoundError as e:
        print(f"[数据错误] {e}")
        sys.exit(2)
    except RuntimeError as e:
        print(f"[运行错误] {e}")
        sys.exit(1)

    b = history["best"]
    print(f"\n完成 {history['run_name']}：最佳轮次 {b['epoch']}，val_acc={b['val_acc']:.4f}，"
          f"val_loss={b['val_loss']:.4f}，总耗时 {history['total_time_sec']:.1f}s")
    print(f"权重：{b['checkpoint']}\n历史：outputs/results/history_{history['run_name']}.json")


if __name__ == "__main__":
    main()
