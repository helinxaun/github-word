# -*- coding: utf-8 -*-
"""步骤 1：数据清点、质量审计、去重、6:2:2 分层划分与类别映射生成。

流程
----
1. 扫描原始数据 ``dataset/raw/extracted/MY_data/{train,test}/<类别>/``；
2. 逐张完整解码，记录格式、色彩模式、宽高；标记无法解码、尺寸异常（任一边 < 32 px）、
   调色板模式、极端长宽比等样本；
3. 重复检测：
   - 精确重复：文件 MD5 相同；
   - 近重复：64 位差值感知哈希 dHash + 16×16 彩色缩略图 RMSE + HSV 颜色直方图交集
     三项联合判定（规则见 config.NEAR_DUP_RULES），避免白底商品图造成的哈希碰撞误判；
   用并查集把重复图像合并为若干“重复组”；
4. 每个重复组只保留 1 张（优先高分辨率），其余删除；若同一重复组出现不同类别标签，
   视为“跨类重复 / 疑似错误标注”，保留多数类标签的那一张；
5. 对保留下来的图像按类别分层随机划分 6:2:2（训练/验证/测试），固定种子 42；
6. 统一转为 RGB JPEG 写入 ``dataset/processed/{train,val,test}/<类别>/``，并输出
   class_mapping.json、split_manifest.csv、audit_records.csv、audit_summary.json。

运行：python 01_prepare_data.py
"""
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (RAW_DIR, PROCESSED_DIR, DATASET_DIR, DEMO_DIR, RAW_CLASS_ALIASES,
                    CLASS_NAMES, CLASS_TO_IDX, DISPLAY_NAMES, SPLIT_RATIO, SPLIT_SEED,
                    DHASH_MAX_DIST, NEAR_DUP_RULES, MIN_SIDE, MAX_ASPECT)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
THUMB_SIZE = 16
H_BINS, S_BINS, V_BINS = 12, 4, 4


# ---------------------------------------------------------------------------
# 图像审计与特征提取工具函数
# ---------------------------------------------------------------------------
class UnionFind:
    """并查集：用于把重复图像合并成“重复组”。"""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        g = defaultdict(list)
        for i in range(len(self.parent)):
            g[self.find(i)].append(i)
        return list(g.values())


def dhash64(img: Image.Image) -> int:
    """计算 64 位差值感知哈希（dHash）。

    将图像转为灰度并缩放到 9×8，比较每行相邻像素的明暗关系得到 8×8=64 个比特。
    对缩放、JPEG 重压缩、轻微亮度变化鲁棒；但它只看亮度结构，对“白底商品图”容易碰撞，
    因此需要与颜色线索联合使用。
    """
    g = img.convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def rgb_thumb(img: Image.Image) -> np.ndarray:
    """16×16 彩色缩略图（float32，0~255），用于计算两张图在结构与颜色上的整体差异。"""
    return np.asarray(img.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE), Image.BILINEAR),
                      dtype=np.float32)


def hsv_hist(img: Image.Image) -> np.ndarray:
    """HSV 三维颜色直方图（12×4×4=192 维，L1 归一化），用于衡量颜色分布一致性。"""
    arr = np.asarray(img.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx, mn = arr.max(-1), arr.min(-1)
    diff = mx - mn
    # 向量化计算 HSV（H∈[0,1), S∈[0,1], V∈[0,1]）
    h = np.zeros_like(mx)
    mask = diff > 1e-6
    rmax = mask & (mx == r)
    gmax = mask & (mx == g) & ~rmax
    bmax = mask & ~rmax & ~gmax
    h[rmax] = ((g[rmax] - b[rmax]) / diff[rmax]) % 6
    h[gmax] = (b[gmax] - r[gmax]) / diff[gmax] + 2
    h[bmax] = (r[bmax] - g[bmax]) / diff[bmax] + 4
    h = h / 6.0
    s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    v = mx
    hi = np.minimum((h * H_BINS).astype(int), H_BINS - 1)
    si = np.minimum((s * S_BINS).astype(int), S_BINS - 1)
    vi = np.minimum((v * V_BINS).astype(int), V_BINS - 1)
    idx = ((hi * S_BINS + si) * V_BINS + vi).ravel()
    hist = np.bincount(idx, minlength=H_BINS * S_BINS * V_BINS)
    hist = hist.astype(np.float32)
    return hist / max(hist.sum(), 1.0)


def audit_one(path: Path):
    """解码单张图像并提取元数据与感知特征；失败时返回 ok=False 与错误原因。"""
    info = {"ok": False, "error": "", "width": 0, "height": 0, "mode": "", "format": ""}
    try:
        with Image.open(path) as im:
            im.load()                       # 强制完整解码，截断文件会在此报错
            info.update(ok=True, width=im.width, height=im.height,
                        mode=im.mode, format=(im.format or path.suffix.lstrip(".")).upper())
            info["dhash"] = dhash64(im)
            info["thumb"] = rgb_thumb(im)
            info["hist"] = hsv_hist(im)
    except Exception as e:                  # noqa: BLE001  损坏图像可能有多种异常
        info["error"] = f"{type(e).__name__}: {str(e)[:80]}"
    return info


def pairwise_metrics(valid_df: pd.DataFrame):
    """计算有效样本两两之间的 (dHash 汉明距离, 缩略图 RMSE, 直方图交集)。"""
    n = len(valid_df)
    codes = valid_df["dhash"].to_numpy(dtype=np.uint64)
    dmat = np.bitwise_count(codes[:, None] ^ codes[None, :]).astype(np.uint8)
    thumbs = np.stack(valid_df["thumb"].tolist())            # (N,16,16,3)
    hists = np.stack(valid_df["hist"].tolist())              # (N,192)
    rmse = np.zeros((n, n), dtype=np.float32)
    inter = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        diff = thumbs - thumbs[i]
        rmse[i] = np.sqrt((diff ** 2).mean(axis=(1, 2, 3)))
        inter[i] = np.minimum(hists, hists[i]).sum(axis=1)
    return dmat, rmse, inter


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    # 清理旧的 processed 目录，保证结果可重复
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    for sp in ("train", "val", "test"):
        (PROCESSED_DIR / sp).mkdir(parents=True, exist_ok=True)

    # ---------------- 1. 扫描原始数据 ----------------
    records = []
    for orig_split in ("train", "test"):
        split_dir = RAW_DIR / orig_split
        if not split_dir.exists():
            raise FileNotFoundError(f"原始数据目录不存在：{split_dir}")
        for sub in sorted(split_dir.iterdir()):
            if not sub.is_dir():
                continue
            key = sub.name.strip().lower()
            if key not in RAW_CLASS_ALIASES:
                raise ValueError(f"未识别的类别文件夹：{sub.name}（请检查 RAW_CLASS_ALIASES 映射）")
            cls = RAW_CLASS_ALIASES[key]
            for f in sorted(sub.iterdir()):
                if f.is_file() and f.suffix.lower() in IMG_EXTS:
                    records.append({"orig_split": orig_split, "raw_class": sub.name,
                                    "class": cls, "path": f,
                                    "relpath": f.relative_to(RAW_DIR.parent.parent).as_posix(),
                                    "filename": f.name, "filesize": f.stat().st_size})
    df = pd.DataFrame(records)
    print(f"[扫描] 原始图像共 {len(df)} 张，类别 {df['class'].nunique()} 个")

    # ---------------- 2. 逐张审计与特征提取 ----------------
    metas = [audit_one(p) for p in df["path"]]
    meta_df = pd.DataFrame(metas).drop(columns=["thumb", "hist"], errors="ignore")
    thumbs = [m.get("thumb") for m in metas]
    hists = [m.get("hist") for m in metas]
    df = pd.concat([df.drop(columns=["path"]), meta_df], axis=1)
    df["md5"] = [hashlib.md5(r["path"].read_bytes()).hexdigest() for r in records]

    df["flag_corrupt"] = ~df["ok"]
    df["flag_tiny"] = df["ok"] & ((df["width"] < MIN_SIDE) | (df["height"] < MIN_SIDE))
    df["flag_palette"] = df["ok"] & (df["mode"] == "P")
    aspect = df["width"] / df["height"].replace(0, np.nan)
    df["flag_extreme_aspect"] = df["ok"] & ((aspect > MAX_ASPECT) | (aspect < 1 / MAX_ASPECT))
    df["dhash_hex"] = df["dhash"].apply(lambda v: f"{int(v):016x}" if pd.notna(v) else "")

    # ---------------- 3. 重复检测（仅在有效且非过小的样本间进行） ----------------
    valid_idx = df.index[df["ok"] & ~df["flag_tiny"]].tolist()
    valid = pd.DataFrame({
        "dhash": df.loc[valid_idx, "dhash"].to_numpy(dtype=np.uint64),
        "thumb": [thumbs[i] for i in valid_idx],
        "hist": [hists[i] for i in valid_idx],
        "md5": df.loc[valid_idx, "md5"].to_numpy(),
    })
    dmat, rmat, hmat = pairwise_metrics(valid)
    n_valid = len(valid_idx)
    iu, ju = np.triu_indices(n_valid, k=1)
    D, R, HI = dmat[iu, ju], rmat[iu, ju], hmat[iu, ju]
    S = valid["md5"].to_numpy()[iu] == valid["md5"].to_numpy()[ju]

    RULES = NEAR_DUP_RULES
    dup_edge = (
        S
        | ((D <= DHASH_MAX_DIST) & (R < RULES["rmse_loose"]) & (HI >= RULES["hist_loose"]))
        | ((D <= DHASH_MAX_DIST) & (R < RULES["rmse_strict"]) & (HI >= RULES["hist_strict"]))
        | ((R < RULES["rmse_global"]) & (HI >= RULES["hist_global"]))
    )
    exact_pairs = int(S.sum())
    near_pairs = int((dup_edge & ~S).sum())
    dist_hist = {int(d): int((D == d).sum()) for d in range(0, 13)}

    uf = UnionFind(n_valid)
    for k in np.flatnonzero(dup_edge):
        uf.union(int(iu[k]), int(ju[k]))

    # 每个样本的“重复组”编号（1 起始；非有效样本记为 0）
    group_id = np.zeros(len(df), dtype=int)
    groups = sorted(uf.groups(), key=lambda g: min(g))
    group_members = {}
    for gid, g in enumerate(groups, start=1):
        for pos in g:
            group_id[valid_idx[pos]] = gid
            group_members[gid] = [valid_idx[p] for p in g]
    df["group_id"] = group_id

    # ---------------- 4. 去重决策 ----------------
    decision = pd.Series("keep", index=df.index)
    reason = pd.Series("", index=df.index)
    decision[df["flag_corrupt"]] = "remove"
    reason[df["flag_corrupt"]] = "无法解码/文件损坏"
    decision[df["flag_tiny"]] = "remove"
    reason[df["flag_tiny"]] = "尺寸异常(任一边<32px)"

    cross_class_groups = []
    removed_dup, removed_cross = 0, 0
    for gid, members in group_members.items():
        if len(members) == 1:
            continue
        sub = df.loc[members]
        labels = sub["class"].value_counts()
        if len(labels) > 1:                       # 理论上联合规则下不会出现，保留兜底逻辑
            cross_class_groups.append({
                "group_id": gid, "classes": labels.to_dict(),
                "members": [{"relpath": r["relpath"], "class": r["class"],
                             "size": f"{r['width']}x{r['height']}"} for _, r in sub.iterrows()]})
            majority = labels.idxmax()
            if (labels == labels.max()).sum() > 1:
                majority = sub.sort_values(["width", "height"], ascending=False).iloc[0]["class"]
            sub = sub.assign(_is_major=(sub["class"] == majority))
        else:
            sub = sub.assign(_is_major=True)
        # 组内每个类别各保留 1 张：优先高分辨率，其次原 train 划分，再次文件名
        sub = sub.sort_values(by=["_is_major", "width", "height", "orig_split", "filename"],
                              ascending=[False, False, False, True, True])
        keep_idx = sub.index[0]
        for idx in sub.index[1:]:
            decision[idx] = "remove"
            pos_i, pos_k = valid_idx.index(idx), valid_idx.index(keep_idx)
            if sub.loc[idx, "_is_major"]:
                dd, rr, hh = int(dmat[pos_i, pos_k]), float(rmat[pos_i, pos_k]), float(hmat[pos_i, pos_k])
                if df.loc[idx, "md5"] == df.loc[keep_idx, "md5"]:
                    reason[idx] = f"精确重复(MD5 与 {df.loc[keep_idx, 'relpath']} 相同)"
                else:
                    reason[idx] = (f"近重复(与 {df.loc[keep_idx, 'relpath']} 同源: "
                                   f"dHash={dd}, RMSE={rr:.1f}, 颜色交集={hh:.2f})")
                removed_dup += 1
            else:
                reason[idx] = f"跨类重复/疑似错误标注(重复组 {gid} 多数类为 {sub.loc[keep_idx, 'class']})"
                removed_cross += 1

    df["decision"] = decision
    df["reason"] = reason

    # ---------------- 5. 分层 6:2:2 划分 ----------------
    rng = np.random.default_rng(SPLIT_SEED)
    df["split"] = ""
    kept = df[df["decision"] == "keep"]
    ratio_train, ratio_val, _ = SPLIT_RATIO
    for cls in CLASS_NAMES:
        idx = kept.index[kept["class"] == cls].to_numpy()
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_train = int(round(n * ratio_train))
        n_val = int(round(n * ratio_val))
        df.loc[idx[:n_train], "split"] = "train"
        df.loc[idx[n_train:n_train + n_val], "split"] = "val"
        df.loc[idx[n_train + n_val:], "split"] = "test"

    # ---------------- 6. 导出为规范目录（RGB JPEG） ----------------
    kept = df[df["decision"] == "keep"].copy()
    path_map = {r["relpath"]: r["path"] for r in records}
    df["new_relpath"] = ""
    for sp in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            (PROCESSED_DIR / sp / cls).mkdir(parents=True, exist_ok=True)
    for cls in CLASS_NAMES:
        sub = kept[kept["class"] == cls].sort_values(["split", "relpath"])
        for sp in ("train", "val", "test"):
            part = sub[sub["split"] == sp]
            for seq, (idx, row) in enumerate(part.iterrows(), start=1):
                src = path_map[row["relpath"]]
                dst = PROCESSED_DIR / sp / cls / f"{cls}_{seq:03d}.jpg"
                with Image.open(src) as im:
                    im.convert("RGB").save(dst, "JPEG", quality=95)
                rel = dst.relative_to(DATASET_DIR).as_posix()
                kept.loc[idx, "new_relpath"] = rel
                df.loc[idx, "new_relpath"] = rel

    # ---------------- 7. 校验：划分后跨集合不得存在重复/近重复 ----------------
    post_dhash, post_thumb, post_hist, post_md5, post_split = [], [], [], [], []
    for sp in ("train", "val", "test"):
        for f in sorted((PROCESSED_DIR / sp).rglob("*.jpg")):
            with Image.open(f) as im:
                post_dhash.append(dhash64(im)); post_thumb.append(rgb_thumb(im)); post_hist.append(hsv_hist(im))
            post_md5.append(hashlib.md5(f.read_bytes()).hexdigest()); post_split.append(sp)
    pv = pd.DataFrame({"dhash": np.array(post_dhash, dtype=np.uint64), "thumb": post_thumb,
                       "hist": post_hist, "md5": post_md5})
    pd_m, pr_m, ph_m = pairwise_metrics(pv)
    sp_arr = np.array(post_split)
    cross_mask = sp_arr[:, None] != sp_arr[None, :]
    cross_md5 = int(((pv["md5"].to_numpy()[:, None] == pv["md5"].to_numpy()[None, :]) & cross_mask).sum() // 2)
    near_edge = (((pd_m <= DHASH_MAX_DIST) & (pr_m < RULES["rmse_loose"]) & (ph_m >= RULES["hist_loose"]))
                 | ((pd_m <= DHASH_MAX_DIST) & (pr_m < RULES["rmse_strict"]) & (ph_m >= RULES["hist_strict"]))
                 | ((pr_m < RULES["rmse_global"]) & (ph_m >= RULES["hist_global"])))
    cross_near = int((near_edge & cross_mask).sum() // 2)
    within_near = int((near_edge & ~np.eye(len(pv), dtype=bool)).sum() // 2)

    # ---------------- 8. 写出映射、清单与审计报告 ----------------
    mapping = {
        "classes": CLASS_NAMES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": {str(i): c for c, i in CLASS_TO_IDX.items()},
        "display_names_zh": DISPLAY_NAMES,
        "raw_folder_aliases": RAW_CLASS_ALIASES,
        "num_classes": len(CLASS_NAMES),
    }
    (DATASET_DIR / "class_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_cols = ["split", "class", "new_relpath", "relpath", "orig_split", "raw_class",
                     "filename", "width", "height", "mode", "format", "filesize", "md5",
                     "dhash_hex", "group_id"]
    kept_sorted = kept.sort_values(["split", "class", "new_relpath"])
    kept_sorted[manifest_cols].rename(columns={"relpath": "original_relpath"}).to_csv(
        DATASET_DIR / "split_manifest.csv", index=False, encoding="utf-8-sig")

    audit_cols = ["relpath", "orig_split", "raw_class", "class", "filename", "ok", "error",
                  "width", "height", "mode", "format", "filesize", "md5", "dhash_hex",
                  "flag_corrupt", "flag_tiny", "flag_palette", "flag_extreme_aspect",
                  "group_id", "decision", "reason", "split", "new_relpath"]
    df[audit_cols].to_csv(DATASET_DIR / "audit_records.csv", index=False, encoding="utf-8-sig")

    dist = (kept.groupby(["class", "split"]).size().unstack(fill_value=0)
            .reindex(index=CLASS_NAMES, columns=["train", "val", "test"], fill_value=0))
    dist["total"] = dist.sum(axis=1)
    dist.to_csv(DATASET_DIR / "class_distribution.csv", encoding="utf-8-sig")

    raw_dist = (df.groupby(["class", "orig_split"]).size().unstack(fill_value=0)
                .reindex(index=CLASS_NAMES, fill_value=0))
    raw_dist["total"] = raw_dist.sum(axis=1)
    raw_dist.to_csv(DATASET_DIR / "raw_source_distribution.csv", encoding="utf-8-sig")
    raw_kept_dist = (kept.groupby(["class", "orig_split"]).size().unstack(fill_value=0)
                     .reindex(index=CLASS_NAMES, fill_value=0))
    raw_kept_dist.to_csv(DATASET_DIR / "raw_kept_distribution.csv", encoding="utf-8-sig")

    valid = df[df["ok"]]
    summary = {
        "dataset_name": "Fruit Classification (10 Class)",
        "source_url": "https://www.kaggle.com/datasets/karimabdulnabi/fruit-classification10-class",
        "license": "CC0: Public Domain",
        "archive_sha256": "a926c79095764086eadccd2a27c0c9e06d554a34260eb6b8a23c751373701a45",
        "num_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "total_scanned": int(len(df)),
        "scanned_by_orig_split": df["orig_split"].value_counts().to_dict(),
        "raw_folder_names": sorted(df["raw_class"].unique().tolist()),
        "corrupt_count": int(df["flag_corrupt"].sum()),
        "tiny_count": int(df["flag_tiny"].sum()),
        "tiny_examples": df.loc[df["flag_tiny"], ["relpath", "width", "height", "mode"]].to_dict("records"),
        "palette_mode_count": int(df["flag_palette"].sum()),
        "extreme_aspect_count": int(df["flag_extreme_aspect"].sum()),
        "extreme_aspect_examples": df.loc[df["flag_extreme_aspect"], ["relpath", "width", "height", "decision"]].to_dict("records"),
        "mode_counts": df.loc[df["ok"], "mode"].value_counts().to_dict(),
        "format_counts": df.loc[df["ok"], "format"].value_counts().to_dict(),
        "exact_dup_pairs": exact_pairs,
        "near_dup_pairs_non_md5": near_pairs,
        "duplicate_edges_total": int(dup_edge.sum()),
        "dhash_pair_distance_hist_0_12": dist_hist,
        "near_dup_rules": {"dhash_max_dist": DHASH_MAX_DIST, **RULES,
                           "description": "dHash+缩略图RMSE+HSV直方图交集三线索联合判定"},
        "duplicate_groups_total": int(sum(1 for g in groups if len(g) > 1)),
        "duplicate_group_size_hist": pd.Series([len(g) for g in groups if len(g) > 1]).value_counts().sort_index().to_dict(),
        "removed_duplicate": int(removed_dup),
        "removed_duplicate_exact": int((reason.str.startswith("精确重复")).sum()),
        "removed_duplicate_near": int((reason.str.startswith("近重复")).sum()),
        "removed_cross_class_conflict": int(removed_cross),
        "cross_class_groups": cross_class_groups,
        "removed_corrupt": int((df["reason"] == "无法解码/文件损坏").sum()),
        "removed_tiny": int(df["reason"].str.startswith("尺寸异常").sum()),
        "kept_total": int(len(kept)),
        "split_sizes": kept["split"].value_counts().reindex(["train", "val", "test"]).to_dict(),
        "per_class_stats": {c: {sp: int(dist.loc[c, sp]) for sp in ("train", "val", "test")} for c in CLASS_NAMES},
        "post_split_check": {"cross_split_md5_pairs": cross_md5, "cross_split_near_dup_pairs": cross_near,
                             "within_split_near_dup_pairs": within_near},
        "size_stats_raw": {
            "width_min": int(valid["width"].min()), "width_max": int(valid["width"].max()),
            "width_median": float(valid["width"].median()),
            "height_min": int(valid["height"].min()), "height_max": int(valid["height"].max()),
            "height_median": float(valid["height"].median()),
            "distinct_sizes": int(valid.groupby(["width", "height"]).ngroups),
        },
        "split_seed": SPLIT_SEED,
        "split_ratio": list(SPLIT_RATIO),
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    (DATASET_DIR / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=int), encoding="utf-8")

    # ---------------- 9. 推理演示图片（原数据集 predict 目录，无标签） ----------------
    demo_src = RAW_DIR / "predict"
    if demo_src.exists():
        if DEMO_DIR.exists():
            shutil.rmtree(DEMO_DIR)
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        n_demo, n_demo_bad = 0, 0
        for f in sorted(demo_src.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                if audit_one(f)["ok"]:
                    shutil.copy2(f, DEMO_DIR / f.name)
                    n_demo += 1
                else:
                    n_demo_bad += 1
        summary["demo_images"] = {"count": n_demo, "undecodable": n_demo_bad}
        (DATASET_DIR / "audit_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=int), encoding="utf-8")

    # ---------------- 10. 控制台汇总 ----------------
    print("\n========== 数据审计结果 ==========")
    print(f"扫描总数: {summary['total_scanned']}  可解码: {int(df['ok'].sum())}  损坏: {summary['corrupt_count']}")
    print(f"尺寸异常(<{MIN_SIDE}px): {summary['tiny_count']}  调色板模式P: {summary['palette_mode_count']}  极端长宽比: {summary['extreme_aspect_count']}")
    print(f"精确重复(MD5)对数: {exact_pairs}  近重复对数(非MD5): {near_pairs}  重复组: {summary['duplicate_groups_total']}")
    print(f"删除重复: {summary['removed_duplicate']} (精确 {summary['removed_duplicate_exact']} / 近重复 {summary['removed_duplicate_near']})  跨类冲突: {summary['removed_cross_class_conflict']}  删除过小: {summary['removed_tiny']}")
    print(f"保留样本: {summary['kept_total']}  划分: {summary['split_sizes']}")
    print(f"划分后校验: 跨集合 MD5 重复 {cross_md5} 对, 跨集合近重复 {cross_near} 对; 集合内部残余近重复 {within_near} 对")
    print(dist)
    if cross_class_groups:
        print("\n跨类重复组（疑似错误标注）：")
        for g in cross_class_groups:
            print("  ", g)
    print("\n各类别分布已写入 dataset/class_distribution.csv；映射文件 dataset/class_mapping.json")


if __name__ == "__main__":
    main()
