import csv
import os
import sys
import time
from datetime import datetime
from typing import List
import argparse

import numpy as np
import cv2
from pypylon import pylon, genicam

# ----------------------------- helpers ---------------------------------

default_cameraSettings = {
    'r_balance': 1,
    'g_balance': 1,
    'b_balance': 1,
    'PixelFormat': 'RGB8',
    'gamma': 0.5
}



def OpenFirstCamera():
    devices = pylon.TlFactory.GetInstance().EnumerateDevices()
    if(len(devices) == 0):
        return None
    camera = pylon.InstantCamera(
        pylon.TlFactory.GetInstance().CreateDevice(devices[0]))
    camera.Open()
    return camera


def SetCamera(camera, cameraSettings):
    camera.PixelFormat.SetValue(cameraSettings['PixelFormat']) # 设置相机的像素格式: RGB8
    camera.UserSetSelector = "Default" # 将相机恢复到默认用户配置
    camera.UserSetLoad.Execute() # 加载默认配置
    camera.BalanceWhiteAuto.SetValue("Off") # 关闭自动白平衡
    # 分别设置红、绿、蓝通道的白平衡比例
    camera.BalanceRatioSelector.SetValue = "Red"
    camera.BalanceRatio.SetValue(cameraSettings['r_balance'])
    camera.BalanceRatioSelector.SetValue = "Green"
    camera.BalanceRatio.SetValue(cameraSettings['g_balance'])
    camera.BalanceRatioSelector.SetValue = "Blue"
    camera.BalanceRatio.SetValue(cameraSettings['b_balance'])
    camera.ExposureAuto.SetValue("Off") # 关闭自动曝光
    camera.GainAuto.SetValue("Off") # 关闭自动增益


def set_exposure_gain(cam, exposure_us: float, gain_val: float):
    cam.ExposureTime.SetValue(float(exposure_us))
    cam.Gain.Value = float(gain_val)


def set_gamma(cam, gamma_factor: float):
    """Set camera gamma if supported. gamma_factor is multiplicative (e.g., 1.0 means 100%)."""
    try:
        # Some cameras expose SetValue, others .Value
        try:
            cam.Gamma.SetValue(float(gamma_factor))
        except Exception:
            cam.Gamma.Value = float(gamma_factor)
    except Exception:
        # Not all cameras support gamma control
        print("Warning: Camera gamma control not supported; skipping.")


def grab_one_rgb(cam, timeout_ms: int = 3000):
    # Use the SDK converter for reliability
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_RGB8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    with cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException) as res:
        if not res.GrabSucceeded():
            raise RuntimeError(f"Grab failed: {res.ErrorCode} {res.ErrorDescription}")
        img = converter.Convert(res).GetArray()
        return img


def image_stats(img_rgb: np.ndarray):
    # Convert to grayscale for stats
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    flat = gray.astype(np.float32).ravel()
    return {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat, ddof=0)),
        "median": float(np.median(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
    }


# ----------------------------- main ------------------------------------

def main(argv: List[str]):
    parser = argparse.ArgumentParser(description="Sweep one parameter (exp/gain/gamma), capture frames, and log stats.")
    # Control which parameter varies
    parser.add_argument("--vary", choices=["exp", "gain", "gamma"], default="exp", help="Which parameter to sweep")
    # Fixed values for the non-varying parameters
    parser.add_argument("--fixed-exp", type=float, default=10000.0, help="Fixed exposure (us) when not varying exposure")
    parser.add_argument("--fixed-gain", type=float, default=0.0, help="Fixed gain when not varying gain")
    parser.add_argument("--fixed-gamma", type=int, default=100, help="Fixed gamma in percent (100 -> 1.0) when not varying gamma")

    # Optional explicit lists for the varying parameter
    parser.add_argument("--exposures", nargs="*", type=float, default=None, help="Exposure times in microseconds (only used when vary=exp)")
    parser.add_argument("--gains", nargs="*", type=float, default=None, help="Gain values (only used when vary=gain)")
    parser.add_argument("--gammas", nargs="*", type=int, default=None, help="Gamma values in percent (only used when vary=gamma)")

    # Frames and timing
    parser.add_argument("--frames-per-setting", type=int, default=3, help="Number of frames to capture per parameter setting")
    parser.add_argument("--sleep", type=float, default=0.05, help="Seconds to wait after setting parameters before grabbing")

    args = parser.parse_args(argv)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # 获取当前脚本所在的文件夹
    script_dir = os.path.dirname(os.path.abspath(__file__))
    result_dir = os.path.join(script_dir, "result")
    os.makedirs(result_dir, exist_ok=True)

    # 修改输出路径到 result 文件夹
    out_root = os.path.join(result_dir, ts)
    os.makedirs(out_root, exist_ok=True)

    csv_path = os.path.join(out_root, "results.csv")
    print(f"Saving images and logs to: {out_root}")

    # args.exposures = args.exposures if args.exposures is not None else list(range(1000, 31000, 500))
    args.gains = args.gains if args.gains is not None else [float(g) for g in np.arange(0, 24, 0.5)]
    
    exit_code = 0
    cam = None
    try:
        cam = OpenFirstCamera()
        if cam is None:
            print("No camera detected. Connect a Basler camera and retry.")
            return 2

        SetCamera(cam, default_cameraSettings)
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly) # 启动相机的图像抓取模式，并按照最新图像策略抓取

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "exposure_us",
                    "gain",
                    "gamma_percent",
                    "filename",
                    "frame",
                    "mean",
                    "std",
                    "median",
                    "min",
                    "max",
                ],
            )
            writer.writeheader()

            # Build sweep lists based on args.vary
            vary = args.vary
            # Regenerate properly (avoid the typo above)
            if vary == "exp":
                exposures = args.exposures
                gains = [float(args.fixed_gain)]
                gammas = [int(args.fixed_gamma)]
            elif vary == "gain":
                exposures = [float(args.fixed_exp)]
                gains = args.gains
                gammas = [int(args.fixed_gamma)]
            else:  # gamma
                exposures = [float(args.fixed_exp)]
                gains = [float(args.fixed_gain)]
                gammas = args.gammas

            # Sweep and capture
            for exp in exposures:
                for gain in gains:
                    for gamma_percent in gammas:
                        print(f"Setting exposure={exp} us, gain={gain}, gamma={gamma_percent}% ...")
                        try:
                            set_exposure_gain(cam, exp, gain)
                            set_gamma(cam, float(gamma_percent) / 100.0)
                        except Exception as e:
                            print(f"  Skipping setting due to error: {e}")
                            continue
                        time.sleep(args.sleep)

                        # Capture N frames per setting
                        for frame_idx in range(args.frames_per_setting):
                            img = grab_one_rgb(cam)

                            stats = image_stats(img)
                            fname = f"exp_{int(exp)}_gain_{gain:.2f}_gamma_{int(gamma_percent)}_frame_{frame_idx+1}.png"
                            fpath = os.path.join(out_root, fname)

                            # Debugging: Print image shape and dtype
                            print(f"Image shape: {img.shape}, dtype: {img.dtype}")

                            # Save PNG (RGB)
                            cv2.imwrite(fpath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

                            row = {
                                "exposure_us": float(exp),
                                "gain": float(gain),
                                "gamma_percent": int(gamma_percent),
                                "filename": fname,
                                "frame": int(frame_idx + 1),
                                **stats,
                            }
                            writer.writerow(row)
                            print(f"  -> saved {fname}, mean={stats['mean']:.2f}, std={stats['std']:.2f}")

        print(f"Done. CSV: {csv_path}")
    except genicam.GenericException as e:
        print("GenICam exception:", e)
        exit_code = 1
    except Exception as e:
        print("Error:", e)
        exit_code = 1
    finally:
        if cam is not None:
            try:
                if cam.IsGrabbing():
                    cam.StopGrabbing()
            except Exception:
                pass
            try:
                cam.Close()
            except Exception:
                pass

    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
