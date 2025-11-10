from __future__ import annotations
import argparse
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class ImageMeta:
    """单张图像的元信息"""
    exp: float   # 曝光值（整数或浮点）
    gain: float  # 增益值（整数或浮点）
    frame: int   # 帧号（可选，缺省为 0）
    path: str    # 文件完整路径


def parse_filename(name: str, root: str) -> Optional[ImageMeta]:
    """从文件名中解析 exp、gain、frame 信息。

    允许的文件名示例：
    - exp_1000_gain_20_frame_2.png
    - exp_1000_gain_20.png
    - exp_1000_gain_20_frame_2.tif

    只要包含 exp 和 gain 字段即可；frame 缺省为 0。
    不区分字段顺序，大小写不敏感。
    """
    # 仅接受常见图像扩展名
    if not re.search(r"\.(png|tif|tiff|jpg|jpeg)$", name, re.IGNORECASE):
        return None

    # 提取键值对（exp|gain|frame）
    tokens = dict(re.findall(r"(exp|gain|frame)_([0-9]+(?:\.[0-9]+)?)", name, flags=re.IGNORECASE))
    if "exp" not in tokens or "gain" not in tokens:
        return None
    try:
        exp = float(tokens["exp"])  # 必填
        gain = float(tokens["gain"])  # 必填
        frame = int(float(tokens.get("frame", 0)))  # 选填
    except ValueError:
        return None
    return ImageMeta(exp=exp, gain=gain, frame=frame, path=os.path.join(root, name))


def load_images_grouped(folder: str) -> Dict[Tuple[float, float], List[np.ndarray]]:
    """读取指定文件夹下的图像，并按 (exp, gain) 分组。

    返回：字典 {(exp, gain): [img0, img1, ...]}
    读取时：
    - 保持颜色通道，统一为 RGB；若为灰度则扩展为单通道；
    - 保持原始数值范围（如 0-255 或 0-65535），仅转换为 float32；
    - 同组内的多张图像用于估计统计量（均值、方差）。
    """
    groups: Dict[Tuple[float, float], List[np.ndarray]] = {}
    for fname in os.listdir(folder):
        meta = parse_filename(fname, folder)
        if not meta:
            continue
        img = cv2.imread(meta.path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"警告：无法读取文件 {meta.path}")
            continue
        # 统一通道：BGR/BGRA -> RGB；灰度扩展为 [H,W,1]
        if img.ndim == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            # 灰度图，添加单通道维度
            img = img[:, :, None]
        img = img.astype(np.float32)
        key = (meta.exp, meta.gain)
        groups.setdefault(key, []).append(img)
    return groups


def compute_channel_stats(
    stack: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, Tuple[float, float]]:
    """对 RGB 各通道在 ROI 内、跨所有帧与像素的数值做整体统计，得到均值与方差。

    需求：把 N 张图片在 ROI 内的像素值“汇总到一起”（展平为一个大样本集合），然后：
    - 对这些数值求一个总体均值；
    - 对这些数值求一个总体方差（ddof=1；若样本数<=1 则为 0）。

    返回：{ 'R': (mean, var), 'G': (mean, var), 'B': (mean, var) }
         若为单通道图像，则返回 { 'Gray': (mean, var) }
    """
    assert stack.ndim == 4, "stack 必须为 [N,H,W,C]"
    N, H, W, C = stack.shape

    # ROI 裁剪
    if roi is not None:
        x1, y1, x2, y2 = roi
        x1, x2 = sorted((int(x1), int(x2)))
        y1, y2 = sorted((int(y1), int(y2)))
        x1 = max(0, min(x1, W))
        x2 = max(0, min(x2, W))
        y1 = max(0, min(y1, H))
        y2 = max(0, min(y2, H))
        cropped = stack[:, y1:y2, x1:x2, :] if (x2 > x1 and y2 > y1) else stack
    else:
        cropped = stack

    result: Dict[str, Tuple[float, float]] = {}
    # 通道顺序为 RGB
    channel_names = ["R", "G", "B"]
    residuals_list = []  # 用于存储所有图片的残差

    for img in cropped:  # 遍历每张图片
        img_samples = img.reshape(-1, C)  # 展平为 [像素数, C]
        img_residuals = []

        for ci, cname in enumerate(channel_names):
            mean_val = float(img_samples[:, ci].mean())  # 每张图片单独计算平均值
            residuals = img_samples[:, ci] - mean_val  # 每张图片单独计算残差
            residuals = np.abs(residuals)
            img_residuals.append(residuals)

        residuals_list.append(np.stack(img_residuals, axis=1))  # 合并通道残差

    # 合并所有图片的残差
    all_residuals = np.vstack(residuals_list)  # [总样本数, C]
    n_samples = all_residuals.shape[0]

    for ci, cname in enumerate(channel_names):
        noise_mean = float(all_residuals[:, ci].mean())  # 残差的均值
        noise_variance = float(all_residuals[:, ci].var(ddof=1)) if n_samples > 1 else 0.0  # 残差的方差
        result[cname] = (noise_mean, noise_variance)

    return result


def aggregate_metrics(
    groups: Dict[Tuple[float, float], List[np.ndarray]],
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[Tuple[float, float], Dict[str, float]]:
    """对每个 (exp,gain) 分组计算 RGB/Gray 通道的均值与方差（跨帧与像素整体统计）。"""
    out: Dict[Tuple[float, float], Dict[str, float]] = {}
    for key, imgs in groups.items():
        if len(imgs) == 0:
            continue
        # 叠成 [N,H,W,C]
        stack = np.stack(imgs, axis=0)
        stats = compute_channel_stats(stack, roi=roi)
        metrics: Dict[str, float] = {
            "n_frames": float(stack.shape[0]),
            "height": float(stack.shape[1]),
            "width": float(stack.shape[2]),
        }
        for ch, (m, v) in stats.items():
            metrics[f"{ch}_mean"] = m
            metrics[f"{ch}_variance"] = v
        out[key] = metrics
    return out


def prepare_series(metrics_by_key: Dict[Tuple[float, float], Dict[str, float]], vary: str):
    """根据 vary（'exp' 或 'gain'）准备横轴与各通道的均值/方差序列，用于绘图观察。"""
    assert vary in {"exp", "gain"}
    items = list(metrics_by_key.items())

    if vary == "exp":
        items.sort(key=lambda kv: kv[0][0])
        x = np.array([kv[0][0] for kv in items], dtype=np.float64)  # 曝光序列
    else:
        items.sort(key=lambda kv: kv[0][1])
        x = np.array([kv[0][1] for kv in items], dtype=np.float64)  # 增益序列

    channels = ["R", "G", "B"]

    series_by_channel = {ch: {
        "mean": np.array([kv[1].get(f"{ch}_mean", np.nan) for kv in items], dtype=np.float64),
        "variance": np.array([kv[1].get(f"{ch}_variance", np.nan) for kv in items], dtype=np.float64),
    } for ch in channels}

    return x, series_by_channel


def _mask_linear_region(y: np.ndarray, drop_ratio: float = 0.3, min_points: int = 6) -> np.ndarray:
    """
    从序列 y 中自动剔除“过曝导致的尾部骤降”区间，返回线性增长区的布尔掩码。
    规则：找到第一个位置 i 使得 y[i] < (1 - drop_ratio) * 累计最大值，然后仅保留 [0, i-1]。
    若未发生骤降，则保留全部；若有效点少于 min_points，则返回全 False。
    """
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(y)
    if valid.sum() < min_points:
        return np.zeros_like(y, dtype=bool)

    cmax = np.maximum.accumulate(np.where(valid, y, -np.inf))
    drop_idx = None
    for i in range(1, len(y)):
        if not np.isfinite(y[i]):
            continue
        if y[i] < (1.0 - drop_ratio) * cmax[i - 1]:
            drop_idx = i
            break
    end = (drop_idx - 1) if drop_idx is not None else (len(y) - 1)
    end = max(end, 0)
    mask = np.zeros_like(y, dtype=bool)
    mask[: end + 1] = True
    mask &= valid
    if mask.sum() < min_points:
        return np.zeros_like(y, dtype=bool)
    return mask


def _fit_linear(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, float]]:
    """
    用最小二乘拟合 y ≈ a*x + b，返回 (a, b)。
    若有效点不足或拟合失败，返回 None。
    """
    try:
        if np.isfinite(x).sum() < 2 or np.isfinite(y).sum() < 2:
            return None
        a, b = np.polyfit(x, y, 1)
        return float(a), float(b)
    except Exception:
        return None


def fit_series(
    x: np.ndarray,
    series_by_channel: Dict[str, Dict[str, np.ndarray]],
    drop_ratio: float = 0.3,
    min_points: int = 6,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    对每个通道做三类拟合（仅在线性区）：
    - mean vs x:       mean ≈ a_m * x + b_m
    - variance vs x:   var  ≈ a_v * x + b_v
    返回：{ ch: { 'mean_vs_x':(a_m,b_m), 'var_vs_x':(a_v,b_v) } }
    """
    results: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for ch, ser in series_by_channel.items():
        m = ser["mean"].astype(np.float64)
        v = ser["variance"].astype(np.float64)

        # 分别根据 mean/variance 检测饱和尾部并取交集（更保守）
        mask_m = _mask_linear_region(m, drop_ratio=drop_ratio, min_points=min_points)
        mask_v = _mask_linear_region(v, drop_ratio=drop_ratio, min_points=min_points)
        mask = mask_m & mask_v
        if mask.sum() < min_points:
            # 若交集点数过少，退化为分别使用各自的 mask
            mask = mask_m if mask_m.sum() >= mask_v.sum() else mask_v

        res: Dict[str, Tuple[float, float]] = {}
        if mask.sum() >= min_points:
            mvx = _fit_linear(x[mask], m[mask])
            if mvx:
                res["mean_vs_x"] = mvx
            vvx = _fit_linear(x[mask], v[mask])
            if vvx:
                res["var_vs_x"] = vvx

        results[ch] = res
    return results


def plot_observation(
    x: np.ndarray,
    series_by_channel: Dict[str, Dict[str, np.ndarray]],
    vary: str,
    title_prefix: str = "",
    outdir = "result/bonus_gain_analysis",
    fit_results: Optional[Dict[str, Dict[str, Tuple[float, float]]]] = None
) -> None:
    """绘制观察图：每个通道各画两张图（均值、方差），先均值后方差；可选叠加拟合曲线。"""
    x_label = "Exposure (exp)" if vary == "exp" else "Gain (gain)"
    x_name = "exp" if vary == "exp" else "gain"
    color_map = {"R": "r", "G": "g", "B": "b", "Gray": "k"}

    # 均值图
    plt.figure(figsize=(8, 5))
    for ch, ser in series_by_channel.items():
        plt.plot(x, ser["mean"], "o-", label=f"{ch}", color=color_map.get(ch))
        if fit_results and "mean_vs_x" in fit_results.get(ch, {}):
            a, b = fit_results[ch]["mean_vs_x"]
            yhat = a * x + b
            plt.plot(x, yhat, "--", color=color_map.get(ch), alpha=0.8)
    plt.xlabel(x_label)
    plt.ylabel("Channel Mean (|residual|, all samples)")
    plt.title(f"{title_prefix} Channel Mean vs {x_label}")
    plt.grid(True)
    plt.legend()
    _maybe_save(outdir, f"mean_vs_{'exp' if vary=='exp' else 'gain'}_with_fit.png")

    # 方差图
    plt.figure(figsize=(8, 5))
    for ch, ser in series_by_channel.items():
        plt.plot(x, ser["variance"], "o-", label=f"{ch}", color=color_map.get(ch))
        if fit_results:
            # 优先使用 var_vs_x 的直接拟合；其次用 var_vs_mean + mean_vs_x 组合得到预测
            if "var_vs_x" in fit_results.get(ch, {}):
                a, b = fit_results[ch]["var_vs_x"]
                vhat = a * x + b
                plt.plot(x, vhat, "--", color=color_map.get(ch), alpha=0.8)
            elif "var_vs_mean" in fit_results.get(ch, {}) and "mean_vs_x" in fit_results.get(ch, {}):
                alpha, beta = fit_results[ch]["var_vs_mean"]
                a_m, b_m = fit_results[ch]["mean_vs_x"]
                vhat = alpha * (a_m * x + b_m) + beta
                plt.plot(x, vhat, "--", color=color_map.get(ch), alpha=0.8)
    plt.xlabel(x_label)
    plt.ylabel("Channel Variance (|residual|, all samples)")
    plt.title(f"{title_prefix} Channel Variance vs {x_label}")
    plt.grid(True)
    plt.legend()
    _maybe_save(outdir, f"variance_vs_{'exp' if vary=='exp' else 'gain'}_with_fit.png")
    plt.show()


def _maybe_save(outdir: Optional[str], filename: str) -> None:
    """在指定目录保存图片（若 outdir 为 None 则不保存）。"""
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, filename)
        plt.savefig(path, bbox_inches="tight", dpi=150)


# =============================
# 命令行入口
# =============================

def main():
    parser = argparse.ArgumentParser(description="观察曝光/增益对噪声(均值、方差)的影响（不拟合，仅可视化）。")
    parser.add_argument("folder", type=str, help="包含 exp_XXX_gain_YYY[_frame_Z].png 的图像文件夹")
    # 选择需要观察的自变量（横轴）：exp 或 gain
    parser.add_argument("--vary", type=str, choices=["exp", "gain"], required=True, help="指定横轴：'exp' 或 'gain'")
    parser.add_argument("--outputdir", type=str, default=None, help="保存图片的目录（缺省只显示不保存）")
    # ROI 与方差聚合方式
    parser.add_argument("--roi", type=int, nargs=4, metavar=("x1", "y1", "x2", "y2"), help="ROI 矩形区域，像素坐标，示例: --roi 100 100 200 200")    
    args = parser.parse_args()

    groups = load_images_grouped(args.folder)
    keys = list(groups.keys())  # (exp, gain)

    # 自动选择固定参数为出现次数最多的值，并过滤
    from collections import Counter
    if args.vary == "exp":
        fixed_gain, _ = Counter(k[1] for k in keys).most_common(1)[0]
        title_prefix = f"fix gain={fixed_gain}"
    else:  # vary == 'gain'
        fixed_exp, _ = Counter(k[0] for k in keys).most_common(1)[0]
        title_prefix = f"fix exp={fixed_exp}"

    # 若设置输出目录，确保存在
    outdir = args.outputdir
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    # 计算各通道的均值与方差
    metrics_by_key = aggregate_metrics(groups=groups, roi=tuple(args.roi) if args.roi else None)

    # 准备序列并绘图（不做拟合）
    x, series_by_channel = prepare_series(metrics_by_key, args.vary)
    
    fit_results = fit_series(
        x,
        series_by_channel
    )
    # 控制台输出拟合公式
    x_name = "exp" if args.vary == "exp" else "gain"
    for ch, res in (fit_results or {}).items():
        if "mean_vs_x" in res:
            a, b = res["mean_vs_x"]
            print(f"[{ch}] mean(|r|) ≈ {a:.6g} * {x_name} + {b:.6g}")
        if "var_vs_x" in res:
            a, b = res["var_vs_x"]
            print(f"[{ch}] var(|r|)  ≈ {a:.6g} * {x_name} + {b:.6g}")
    # 在标题中附带 ROI 与聚合方式信息
    if args.roi:
        title_prefix += f" | ROI=({args.roi[0]},{args.roi[1]},{args.roi[2]},{args.roi[3]})"
    # 绘图（可叠加拟合）
    plot_observation(
        x,
        series_by_channel,
        vary=args.vary,
        title_prefix=title_prefix,
        outdir=outdir,
        fit_results=fit_results
    )
if __name__ == "__main__":
    main() 