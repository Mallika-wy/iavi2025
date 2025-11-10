from pypylon import pylon
from pypylon import genicam
import sys
import cv2
import os
import numpy as np
from datetime import datetime

# ================================================================================
# Default camera settings (apply to both cameras)
# ================================================================================
default_stereo_settings = {
    # White Balance
    'use_auto_wb': True,
    'r_balance': 1,
    'g_balance': 1,
    'b_balance': 1,
    # Exposure and Gain
    'use_auto_exposure': True,
    'use_auto_gain': True,
    'gain_db': 0.25,
    'exposure_time': 20000,
    # Display settings
    'display_scale': 0.25,       # Scale factor for display (0.25 = 25% of original size)
    # Image format
    'PixelFormat': 'RGB8',
    'gamma': 1.0
}

# Whether to swap left/right camera assignment. You can also enable by passing --swap on CLI
# or setting environment variable STEREO_SWAP=1.
swap_left_right = ('--swap' in sys.argv)


def OpenTwoCameras():
    """Open two Basler cameras. Returns (camera_left, camera_right) or None if < 2 cameras."""
    devices = pylon.TlFactory.GetInstance().EnumerateDevices()
    if len(devices) < 2:
        print(f"Error: Found {len(devices)} camera(s), need 2 cameras for stereo.")
        return None, None
    
    # Create and open both cameras
    camera_left = pylon.InstantCamera(
        pylon.TlFactory.GetInstance().CreateDevice(devices[0]))
    camera_right = pylon.InstantCamera(
        pylon.TlFactory.GetInstance().CreateDevice(devices[1]))
    
    camera_left.Open()
    camera_right.Open()
    
    print(f"Camera Left: {camera_left.GetDeviceInfo().GetModelName()} (SN: {camera_left.GetDeviceInfo().GetSerialNumber()})")
    print(f"Camera Right: {camera_right.GetDeviceInfo().GetModelName()} (SN: {camera_right.GetDeviceInfo().GetSerialNumber()})")
    
    return camera_left, camera_right


def SetCamera(camera, settings):
    """Configure camera with given settings."""
    camera.PixelFormat.SetValue(settings['PixelFormat'])
    camera.UserSetSelector = "Default"
    camera.UserSetLoad.Execute()
    if not settings['use_auto_wb']:
        camera.BalanceWhiteAuto.SetValue("Continuous")
    else:
        camera.BalanceWhiteAuto.SetValue("Off")
        camera.BalanceRatioSelector.SetValue = "Red"
        camera.BalanceRatio.SetValue(settings['r_balance'])
        camera.BalanceRatioSelector.SetValue = "Green"
        camera.BalanceRatio.SetValue(settings['g_balance'])
        camera.BalanceRatioSelector.SetValue = "Blue"
        camera.BalanceRatio.SetValue(settings['b_balance'])

    
    if settings['use_auto_exposure']:
        camera.ExposureAuto.SetValue("Continuous")
    else:
        camera.ExposureAuto.SetValue("Off")
        camera.ExposureTime.SetValue(settings['exposure_time'])
        
    if settings['use_auto_gain']:
        camera.GainAuto.SetValue("Continuous")
    else:
        camera.GainAuto.SetValue("Off")
        camera.Gain.Value = settings['gain_db']
    
    # Gamma
    try:
        camera.Gamma.SetValue(settings['gamma'])
    except:
        pass  # Some models may not support gamma


def Ycbcr422_to_rgb(ycbcr422):
    """Convert YCbCr422 format to RGB."""
    height, width, _ = ycbcr422.shape
    y_plane = ycbcr422[:, :, 0]
    cbcr_plane = ycbcr422[:, :, 1]

    cb_plane = np.zeros((height, width), dtype=np.uint8)
    cr_plane = np.zeros((height, width), dtype=np.uint8)

    cb_plane[:, ::2] = cbcr_plane[:, ::2]
    cr_plane[:, ::2] = cbcr_plane[:, 1::2]
    cb_plane[:, 1::2] = cbcr_plane[:, ::2]
    cr_plane[:, 1::2] = cbcr_plane[:, 1::2]

    ycbcr_full = np.dstack((y_plane, cb_plane, cr_plane))
    rgb = cv2.cvtColor(ycbcr_full, cv2.COLOR_YCrCb2RGB)
    return rgb


def PrintCameraInfo(camera, label):
    """Print camera configuration."""
    print(f"\n--------------------- {label} INFO ---------------------")
    print("Model:", camera.GetDeviceInfo().GetModelName())
    print("Serial Number:", camera.GetDeviceInfo().GetSerialNumber())
    print("Exposure Time:", camera.ExposureTime.GetValue(), "us")
    print("Gain:", camera.Gain.Value, "dB")
    try:
        print("Gamma:", camera.Gamma.Value)
    except:
        pass
    camera.BalanceRatioSelector.SetValue("Red")
    print("White Balance R:", camera.BalanceRatio.Value)
    camera.BalanceRatioSelector.SetValue("Green")
    print("White Balance G:", camera.BalanceRatio.Value)
    camera.BalanceRatioSelector.SetValue("Blue")
    print("White Balance B:", camera.BalanceRatio.Value)
    print("------------------------------------------------------")


# Global variables for mouse callback
capture_requested = False
quit_requested = False

def mouse_callback(event, x, y, flags, param):
    """Mouse callback function for capturing images."""
    global capture_requested, quit_requested
    if event == cv2.EVENT_LBUTTONDOWN:  # Left click to capture
        capture_requested = True
    elif event == cv2.EVENT_RBUTTONDOWN:  # Right click to quit
        quit_requested = True


if __name__ == '__main__':
    # Create output folder with timestamp
    folder_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_stereo")
    save_root = os.path.join(os.getcwd(), "result", folder_name)
    # Sub-folders for left/right images
    left_dir = os.path.join(save_root, "left")
    right_dir = os.path.join(save_root, "right")
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)
    
    exitCode = 0
    
    try:
        # Open two cameras
        camera_left, camera_right = OpenTwoCameras()
        if camera_left is None or camera_right is None:
            sys.exit(1)
        
        # Optionally swap camera roles if requested
        if swap_left_right:
            print("[INFO] Swapping LEFT and RIGHT camera assignment as requested.")
            camera_left, camera_right = camera_right, camera_left
        
        # Configure both cameras
        SetCamera(camera_left, default_stereo_settings)
        SetCamera(camera_right, default_stereo_settings)
        
        # === 配置软件触发以确保同步拍摄 ===
        print("\n=== Configuring Software Trigger for Synchronization ===")
        try:
            # 配置左相机为软件触发
            camera_left.TriggerSelector.SetValue("FrameStart")
            camera_left.TriggerMode.SetValue("On")
            camera_left.TriggerSource.SetValue("Software")
            print("Left camera: Software trigger enabled")
            
            # 配置右相机为软件触发
            camera_right.TriggerSelector.SetValue("FrameStart")
            camera_right.TriggerMode.SetValue("On")
            camera_right.TriggerSource.SetValue("Software")
            print("Right camera: Software trigger enabled")
        except Exception as e:
            print(f"Warning: Could not configure software trigger: {e}")
            print("Falling back to continuous acquisition mode...")
        
        PrintCameraInfo(camera_left, "LEFT CAMERA")
        PrintCameraInfo(camera_right, "RIGHT CAMERA")
        
        # Start grabbing on both cameras
        camera_left.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        camera_right.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        
        # Create window and set mouse callback
        cv2.namedWindow('Stereo Camera View')
        cv2.setMouseCallback('Stereo Camera View', mouse_callback)
        
        print("\n=== Stereo Capture Started ===")
        print("LEFT CLICK on window to capture synchronized stereo pair")
        print("RIGHT CLICK on window to quit")
        print("Or press 'q' to quit\n")
        
        image_count = 0
        
        while camera_left.IsGrabbing() and camera_right.IsGrabbing():
            # === 同步触发两个相机 ===
            # 先触发两个相机，几乎同时
            try:
                if camera_left.TriggerMode.GetValue() == "On":
                    # 软件触发模式：同时触发两个相机
                    camera_left.TriggerSoftware.Execute()
                    camera_right.TriggerSoftware.Execute()
            except:
                # 如果触发失败，说明是连续采集模式
                pass
            
            # 然后立即采集两个相机的图像
            grabResult_left = camera_left.RetrieveResult(
                5000, pylon.TimeoutHandling_ThrowException)
            grabResult_right = camera_right.RetrieveResult(
                5000, pylon.TimeoutHandling_ThrowException)
            
            if grabResult_left.GrabSucceeded() and grabResult_right.GrabSucceeded():
                # Check timestamp difference (for debugging synchronization)
                timestamp_diff = abs(grabResult_left.TimeStamp - grabResult_right.TimeStamp)
                timestamp_diff_ms = timestamp_diff / 1000000.0
                
                # 在预览时显示时间差（用于调试）
                if timestamp_diff > 1000000:  # More than 1ms difference (in nanoseconds)
                    print(f"Warning: Large timestamp difference: {timestamp_diff_ms:.2f} ms")
                
                # Convert images
                img_left = Ycbcr422_to_rgb(grabResult_left.Array)
                img_right = Ycbcr422_to_rgb(grabResult_right.Array)
                
                # Display both images (resized for screen)
                scale = default_stereo_settings.get('display_scale', 0.25)
                display_left = cv2.resize(img_left, None, None, fx=scale, fy=scale)
                display_right = cv2.resize(img_right, None, None, fx=scale, fy=scale)
                
                # Stack horizontally for better visualization
                combined = np.hstack([display_left, display_right])
                
                # Add labels
                cv2.putText(combined, "LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 0), 2)
                cv2.putText(combined, "RIGHT", (display_left.shape[1] + 10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(combined, f"Captured: {image_count}", (10, combined.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                # 显示同步时间差
                sync_color = (0, 255, 0) if timestamp_diff_ms < 1.0 else (0, 165, 255) if timestamp_diff_ms < 5.0 else (0, 0, 255)
                cv2.putText(combined, f"Sync: {timestamp_diff_ms:.2f}ms", (10, combined.shape[0] - 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, sync_color, 2)
                
                cv2.imshow('Stereo Camera View', combined)
                
                # Check for keyboard input (as backup)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q') or k == ord('Q'):
                    quit_requested = True
                
                # Handle mouse click events
                if capture_requested:
                    capture_requested = False  # Reset flag
                    
                    # Verify timestamp synchronization before saving
                    timestamp_diff_ms = abs(grabResult_left.TimeStamp - grabResult_right.TimeStamp) / 1000000.0
                    
                    if timestamp_diff_ms > 5.0:  # More than 5ms difference
                        print(f"[WARNING] Images not synchronized! Time difference: {timestamp_diff_ms:.2f} ms")
                        print("  Consider using hardware trigger for better synchronization.")
                    
                    # Save synchronized pair to separate left/right folders with 3-digit filenames
                    idx_str = f"{image_count:03d}"
                    filename_left = os.path.join(left_dir, f"{idx_str}.png")
                    filename_right = os.path.join(right_dir, f"{idx_str}.png")
                    
                    # Save using Pylon for consistent quality
                    Img_left = pylon.PylonImage()
                    Img_right = pylon.PylonImage()
                    
                    Img_left.AttachGrabResultBuffer(grabResult_left)
                    Img_right.AttachGrabResultBuffer(grabResult_right)
                    
                    Img_left.Save(pylon.ImageFileFormat_Png, filename_left)
                    Img_right.Save(pylon.ImageFileFormat_Png, filename_right)
                    
                    Img_left.Release()
                    Img_right.Release()
                    
                    image_count += 1
                    print(f"[{image_count}] Saved: left/{idx_str}.png, right/{idx_str}.png (Δt={timestamp_diff_ms:.2f} ms)")
                
                if quit_requested:
                    print(f"\nCapture complete. Saved {image_count} stereo pairs to:")
                    print(f"  {left_dir}")
                    print(f"  {right_dir}")
                    break
            
            else:
                if not grabResult_left.GrabSucceeded():
                    print("Error left:", grabResult_left.ErrorCode, grabResult_left.ErrorDescription)
                if not grabResult_right.GrabSucceeded():
                    print("Error right:", grabResult_right.ErrorCode, grabResult_right.ErrorDescription)
            
            # Release grab results
            grabResult_left.Release()
            grabResult_right.Release()
        
        # Stop grabbing
        camera_left.StopGrabbing()
        camera_right.StopGrabbing()
        
        # Close cameras
        camera_left.Close()
        camera_right.Close()
        
        cv2.destroyAllWindows()
        
    except genicam.GenericException as e:
        print("An exception occurred:")
        print(e)
        exitCode = 1
    
    sys.exit(exitCode)
