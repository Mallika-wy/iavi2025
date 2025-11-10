# import cv2
# import mediapipe as mp
# import traceback
# import time
# import ctypes
# from ctypes import wintypes
# from pypylon import pylon
# from pypylon import genicam
# import numpy as np

# # 定义Windows API常量用于翻页
# KEYEVENTF_KEYUP = 0x0002
# VK_PRIOR = 0x21  # Page Up
# VK_NEXT = 0x22   # Page Down

# def send_key(key_code):
#     """发送键盘按键"""
#     ctypes.windll.user32.keybd_event(key_code, 0, 0, 0)  # 按下
#     ctypes.windll.user32.keybd_event(key_code, 0, KEYEVENTF_KEYUP, 0)  # 释放

# def scroll_up():
#     """向上翻页"""
#     send_key(VK_PRIOR)  # Page Up
#     print("向上翻页 ↑")

# def scroll_down():
#     """向下翻页"""
#     send_key(VK_NEXT)   # Page Down
#     print("向下翻页 ↓")

# # 初始化MediaPipe手部检测
# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(
#     static_image_mode=False,
#     max_num_hands=2,  # 改为检测2只手
#     min_detection_confidence=0.5,  # 降低检测阈值
#     min_tracking_confidence=0.5    # 降低跟踪阈值
# )
# mp_drawing = mp.solutions.drawing_utils

# # Basler相机配置 - 优化参数用于手部检测
# default_cameraSettings = {
#     'r_balance': 1.2,   # 调整白平衡
#     'g_balance': 1.0,
#     'b_balance': 1.8,
#     'gain_db': 15,      # 增加增益
#     'exposure_time': 10000,  # 增加曝光时间
#     'PixelFormat': 'RGB8',
#     'gamma': 1.2        # 增加伽马值提高对比度
# }

# def OpenFirstCamera():
#     """打开第一个可用的Basler相机"""
#     try:
#         devices = pylon.TlFactory.GetInstance().EnumerateDevices()
#         if len(devices) == 0:
#             print("未找到Basler相机")
#             return None
#         camera = pylon.InstantCamera(
#             pylon.TlFactory.GetInstance().CreateDevice(devices[0]))
#         camera.Open()
#         print(f"已连接相机: {camera.GetDeviceInfo().GetModelName()}")
#         return camera
#     except Exception as e:
#         print(f"打开相机失败: {e}")
#         return None

# def SetCamera(camera, cameraSettings):
#     """配置Basler相机参数"""
#     try:
#         # 设置像素格式
#         camera.PixelFormat.SetValue(cameraSettings['PixelFormat'])
#         camera.UserSetSelector = "Default"
#         camera.UserSetLoad.Execute()
        
#         # 设置白平衡
#         camera.BalanceWhiteAuto.SetValue("Off")
#         camera.BalanceRatioSelector.SetValue = "Red"
#         camera.BalanceRatio.SetValue(cameraSettings['r_balance'])
#         camera.BalanceRatioSelector.SetValue = "Green"
#         camera.BalanceRatio.SetValue(cameraSettings['g_balance'])
#         camera.BalanceRatioSelector.SetValue = "Blue"
#         camera.BalanceRatio.SetValue(cameraSettings['b_balance'])
        
#         # 设置曝光和增益
#         camera.ExposureAuto.SetValue("Off")
#         camera.ExposureTime.SetValue(cameraSettings['exposure_time'])
#         camera.GainAuto.SetValue("Off")
#         camera.Gain.Value = cameraSettings['gain_db']
        
#         # 设置伽马值
#         camera.Gamma.SetValue(cameraSettings['gamma'])
        
#         # 优化帧率
#         camera.AcquisitionFrameRateEnable.SetValue(True)
#         camera.AcquisitionFrameRate.SetValue(15.0)  # 降低帧率以提高图像质量
        
#         print("相机参数设置完成")
#     except Exception as e:
#         print(f"设置相机参数失败: {e}")

# def count_fingers_simple(landmarks):
#     """简化版手指计数 - 只计算食指、中指、无名指和小指"""
#     try:
#         finger_count = 0
        
#         # 只计算四个手指（排除拇指）
#         finger_pairs = [
#             (8, 6),   # 食指: 指尖(8) vs PIP关节(6)
#             (12, 10), # 中指: 指尖(12) vs PIP关节(10)  
#             (16, 14), # 无名指: 指尖(16) vs PIP关节(14)
#             (20, 18)  # 小指: 指尖(20) vs PIP关节(18)
#         ]
        
#         for tip, pip in finger_pairs:
#             if landmarks[tip].y < landmarks[pip].y:
#                 finger_count += 1
        
#         return finger_count
#     except Exception as e:
#         print(f"计算手指数量时出错: {e}")
#         return 0

# def execute_gesture(direction):
#     """执行手势对应的操作"""
#     try:
#         if direction == "up":
#             scroll_up()
#         elif direction == "down":
#             scroll_down()
#     except Exception as e:
#         print(f"执行手势失败: {e}")

# class BaslerGestureControl:
#     def __init__(self):
#         self.camera = None
#         self.scroll_start_y = None
#         self.scroll_threshold = 50
#         self.last_gesture_time = 0
#         self.gesture_cooldown = 1.0  # 手势冷却时间
#         self.display_scale = 0.6     # 显示窗口缩放比例
        
#     def initialize_camera(self):
#         """初始化Basler相机"""
#         print("正在初始化Basler相机...")
#         self.camera = OpenFirstCamera()
#         if self.camera is None:
#             return False
            
#         SetCamera(self.camera, default_cameraSettings)
        
#         # 开始连续采集
#         self.camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
#         print("Basler相机初始化完成")
#         return True
    
#     def process_gestures(self):
#         """主处理循环"""
#         print("Basler手势控制程序启动")
#         print("手势说明:")
#         print("- 伸出2+手指上下移动 = 翻页")
#         print("- 按 'q' 退出程序")
        
#         # 创建图像格式转换器
#         converter = pylon.ImageFormatConverter()
#         converter.OutputPixelFormat = pylon.PixelType_BGR8packed  # 改为BGR格式
#         converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
        
#         try:
#             while self.camera.IsGrabbing():
#                 # 获取图像
#                 grabResult = self.camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
                
#                 if grabResult.GrabSucceeded():
#                     # 转换图像格式
#                     image = converter.Convert(grabResult)
#                     img_array = image.GetArray()
                    
#                     # 调整图像大小以提高处理速度
#                     height, width = img_array.shape[:2]
#                     new_width = int(width * 0.5)  # 缩小图像尺寸
#                     new_height = int(height * 0.5)
#                     img_resized = cv2.resize(img_array, (new_width, new_height))
                    
#                     # 水平翻转图像用于镜像显示
#                     img_resized = cv2.flip(img_resized, 1)
                    
#                     # 手势识别处理
#                     gesture_detected, finger_count = self.detect_gestures(img_resized)
                    
#                     # 显示图像和信息
#                     self.display_info(img_resized, gesture_detected, finger_count)
                    
#                     # 检查退出条件
#                     if cv2.waitKey(1) & 0xFF == ord('q'):
#                         break
                
#                 grabResult.Release()
                
#         except Exception as e:
#             print(f"处理过程中出错: {e}")
#             traceback.print_exc()
        
#         finally:
#             self.cleanup()
    
#     def detect_gestures(self, image):
#         """检测手势"""
#         gesture_detected = None
#         finger_count = 0
        
#         try:
#             # 转换为RGB格式供MediaPipe使用
#             rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
#             # 提高图像对比度
#             lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
#             lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:, :, 0])
#             rgb_image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
#             # 手部检测
#             results = hands.process(rgb_image)
            
#             if results.multi_hand_landmarks:
#                 print(f"检测到 {len(results.multi_hand_landmarks)} 只手")
#                 for hand_landmarks in results.multi_hand_landmarks:
#                     # 绘制手部关键点
#                     mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
#                     landmarks = hand_landmarks.landmark
                    
#                     # 计算手指数量
#                     finger_count = count_fingers_simple(landmarks)
                    
#                     # 获取手腕位置
#                     if len(landmarks) > 0:
#                         palm_y = int(landmarks[0].y * image.shape[0])
                        
#                         # 检测滚动手势
#                         if finger_count >= 2:
#                             if self.scroll_start_y is None:
#                                 self.scroll_start_y = palm_y
#                                 gesture_detected = f"开始检测 ({finger_count}指)"
                            
#                             delta_y = palm_y - self.scroll_start_y
                            
#                             if abs(delta_y) > self.scroll_threshold:
#                                 current_time = time.time()
#                                 if current_time - self.last_gesture_time >= self.gesture_cooldown:
#                                     if delta_y > 0:
#                                         execute_gesture("down")
#                                         gesture_detected = "向下翻页 ↓"
#                                     else:
#                                         execute_gesture("up")
#                                         gesture_detected = "向上翻页 ↑"
#                                     self.last_gesture_time = current_time
#                                 self.scroll_start_y = palm_y
#                             else:
#                                 gesture_detected = f"检测中 ({finger_count}指)"
#                         else:
#                             self.scroll_start_y = None
#                             gesture_detected = f"手指数量: {finger_count}"
#             else:
#                 print("未检测到手部")
        
#         except Exception as e:
#             print(f"手势检测出错: {e}")
        
#         return gesture_detected, finger_count
    
#     def display_info(self, image, gesture_detected, finger_count):
#         """显示图像和信息"""
#         # 调整显示大小
#         display_img = cv2.resize(image, (0, 0), fx=self.display_scale, fy=self.display_scale)
        
#         # 显示手指数量
#         cv2.putText(display_img, f"手指数量: {finger_count}", (10, 30), 
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
#         # 显示手势状态
#         if gesture_detected:
#             cv2.putText(display_img, gesture_detected, (10, 70), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
#         # 显示阈值线（可视化）
#         if self.scroll_start_y is not None:
#             scaled_start_y = int(self.scroll_start_y * self.display_scale)
#             scaled_threshold = int(self.scroll_threshold * self.display_scale)
#             img_width = display_img.shape[1]
            
#             cv2.line(display_img, (0, scaled_start_y), (img_width, scaled_start_y), (0, 255, 255), 2)
#             cv2.line(display_img, (0, scaled_start_y - scaled_threshold), 
#                     (img_width, scaled_start_y - scaled_threshold), (0, 0, 255), 1)
#             cv2.line(display_img, (0, scaled_start_y + scaled_threshold), 
#                     (img_width, scaled_start_y + scaled_threshold), (0, 0, 255), 1)
        
#         # 显示图像
#         cv2.imshow('Basler手势控制 - 翻页手势识别', display_img)
    
#     def cleanup(self):
#         """清理资源"""
#         if self.camera:
#             if self.camera.IsGrabbing():
#                 self.camera.StopGrabbing()
#             self.camera.Close()
#         cv2.destroyAllWindows()
#         print("程序已安全退出")

# def main():
#     """主函数"""
#     gesture_control = BaslerGestureControl()
    
#     if gesture_control.initialize_camera():
#         gesture_control.process_gestures()
#     else:
#         print("无法初始化Basler相机，请检查连接")

# if __name__ == "__main__":
#     main()

import cv2
import mediapipe as mp
import traceback
import time
import ctypes
from ctypes import wintypes
from pypylon import pylon
from pypylon import genicam
import numpy as np
import math
from collections import deque

# 定义Windows API常量用于各种操作
KEYEVENTF_KEYUP = 0x0002
VK_PRIOR = 0x21  # Page Up
VK_NEXT = 0x22   # Page Down
VK_LEFT = 0x25   # 左箭头
VK_RIGHT = 0x27  # 右箭头
VK_CONTROL = 0x11 # Ctrl键
VK_W = 0x57      # W键
VK_ADD = 0x6B    # 加号键 (放大)
VK_SUBTRACT = 0x6D  # 减号键 (缩小)

def send_key(key_code, ctrl=False):
    """发送键盘按键"""
    if ctrl:
        ctypes.windll.user32.keybd_event(VK_CONTROL, 0, 0, 0)  # 按下Ctrl
    ctypes.windll.user32.keybd_event(key_code, 0, 0, 0)  # 按下目标键
    ctypes.windll.user32.keybd_event(key_code, 0, KEYEVENTF_KEYUP, 0)  # 释放目标键
    if ctrl:
        ctypes.windll.user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)  # 释放Ctrl

def scroll_up():
    """Page up"""
    send_key(VK_PRIOR)
    print("Page Up ↑")

def scroll_down():
    """Page down"""
    send_key(VK_NEXT)
    print("Page Down ↓")

def scroll_left():
    """Navigate left/back"""
    send_key(VK_LEFT)
    print("Left ←")

def scroll_right():
    """Navigate right/forward"""
    send_key(VK_RIGHT)
    print("Right →")

def zoom_in():
    """Zoom in"""
    send_key(VK_ADD)
    print("Zoom In 🔍")

def zoom_out():
    """Zoom out"""
    send_key(VK_SUBTRACT)
    print("Zoom Out 🔎")

def close_tab():
    """Close current tab"""
    send_key(VK_W, ctrl=True)
    print("Close Tab ❌")

# 初始化MediaPipe手部检测
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# Basler相机配置
default_cameraSettings = {
    'r_balance': 1.2,
    'g_balance': 1.0,
    'b_balance': 1.8,
    'gain_db': 15,
    'exposure_time': 10000,
    'PixelFormat': 'RGB8',
    'gamma': 1.2
}

def OpenFirstCamera():
    """Open the first available Basler camera"""
    try:
        devices = pylon.TlFactory.GetInstance().EnumerateDevices()
        if len(devices) == 0:
            print("No Basler camera found")
            return None
        camera = pylon.InstantCamera(
            pylon.TlFactory.GetInstance().CreateDevice(devices[0]))
        camera.Open()
        print(f"Connected camera: {camera.GetDeviceInfo().GetModelName()}")
        return camera
    except Exception as e:
        print(f"Failed to open camera: {e}")
        return None

def SetCamera(camera, cameraSettings):
    """Configure Basler camera parameters"""
    try:
        camera.PixelFormat.SetValue(cameraSettings['PixelFormat'])
        camera.UserSetSelector = "Default"
        camera.UserSetLoad.Execute()
        
        camera.BalanceWhiteAuto.SetValue("Off")
        camera.BalanceRatioSelector.SetValue = "Red"
        camera.BalanceRatio.SetValue(cameraSettings['r_balance'])
        camera.BalanceRatioSelector.SetValue = "Green"
        camera.BalanceRatio.SetValue(cameraSettings['g_balance'])
        camera.BalanceRatioSelector.SetValue = "Blue"
        camera.BalanceRatio.SetValue(cameraSettings['b_balance'])
        
        camera.ExposureAuto.SetValue("Off")
        camera.ExposureTime.SetValue(cameraSettings['exposure_time'])
        camera.GainAuto.SetValue("Off")
        camera.Gain.Value = cameraSettings['gain_db']
        
        camera.Gamma.SetValue(cameraSettings['gamma'])
        
        camera.AcquisitionFrameRateEnable.SetValue(True)
        camera.AcquisitionFrameRate.SetValue(15.0)
        
        print("Camera parameters configured")
    except Exception as e:
        print(f"Failed to set camera parameters: {e}")

def count_fingers_improved(landmarks):
    """Improved finger counting - more accurate straightness check"""
    try:
        finger_count = 0
        
        # 检查四个主要手指
        finger_tips = [8, 12, 16, 20]  # 食指、中指、无名指、小指的指尖
        finger_pips = [6, 10, 14, 18]  # 对应的PIP关节
        finger_mcps = [5, 9, 13, 17]   # 对应的MCP关节
        
        for tip, pip, mcp in zip(finger_tips, finger_pips, finger_mcps):
            # 更准确的手指伸直判断：指尖应该比PIP关节更靠近手腕
            if landmarks[tip].y < landmarks[pip].y and landmarks[pip].y < landmarks[mcp].y:
                finger_count += 1
        
        # 检查拇指 - 改进的判断逻辑
        thumb_tip = 4
        thumb_ip = 3
        thumb_mcp = 2
        
        # 拇指伸直判断：拇指尖应该在拇指MCP关节的外侧
        # 对于右手：拇指尖x坐标应该小于MCP关节x坐标
        # 对于左手：拇指尖x坐标应该大于MCP关节x坐标
        # 这里我们使用相对位置判断，不依赖于左右手
        thumb_tip_to_mcp = landmarks[thumb_tip].x - landmarks[thumb_mcp].x
        thumb_tip_to_ip = landmarks[thumb_tip].x - landmarks[thumb_ip].x
        
        # 如果拇指尖明显在外侧，则认为拇指伸直
        if abs(thumb_tip_to_mcp) > 0.05 and thumb_tip_to_mcp * thumb_tip_to_ip > 0:
            finger_count += 1
        
        return finger_count
    except Exception as e:
        print(f"Error calculating finger count: {e}")
        return 0

def execute_gesture(direction):
    """Execute the action mapped to the gesture"""
    try:
        if direction == "up":
            scroll_up()
        elif direction == "down":
            scroll_down()
        elif direction == "left":
            scroll_left()
        elif direction == "right":
            scroll_right()
        elif direction == "zoom_in":
            zoom_in()
        elif direction == "zoom_out":
            zoom_out()
        elif direction == "close_tab":
            close_tab()
    except Exception as e:
        print(f"Failed to execute gesture: {e}")

class BaslerGestureControl:
    def __init__(self):
        self.camera = None
        # 翻页手势状态 - 使用向量分析
        self.scroll_start_pos = None  # (x, y)
        self.scroll_threshold = 75
        self.direction_ratio = 1.5  # 方向判定比例：主要方向移动量至少是次要方向的1.5倍
        
        # 放大缩小状态 - 改进版本
        self.previous_finger_count = 0
        self.zoom_cooldown = 0
        self.zoom_detection_frames = 0
        self.zoom_required_frames = 3  # 减少需要的连续帧数
        
        # 单指摆动状态
        self.finger_swing_history = deque(maxlen=10)
        self.swing_threshold = 0.05
        self.swing_cooldown = 0
        
        # 通用状态
        self.last_gesture_time = 0
        self.gesture_cooldown = 1.0
        self.display_scale = 0.6
        
        # 调试信息
        self.debug_info = ""
        
    def initialize_camera(self):
        """Initialize Basler camera"""
        print("Initializing Basler camera...")
        self.camera = OpenFirstCamera()
        if self.camera is None:
            return False
            
        SetCamera(self.camera, default_cameraSettings)
        self.camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        print("Basler camera initialized")
        return True
    
    def process_gestures(self):
        """Main processing loop"""
        print("Basler gesture control started")
        print("Instructions:")
        print("- Move with 2+ fingers: auto-detect up/down/left/right navigation")
        print("- Fist -> Open hand = Zoom In")
        print("- Open hand -> Fist = Zoom Out")
        print("- Single finger swing = Close tab")
        print("- Press 'q' to quit")
        
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
        
        try:
            while self.camera.IsGrabbing():
                grabResult = self.camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
                
                if grabResult.GrabSucceeded():
                    image = converter.Convert(grabResult)
                    img_array = image.GetArray()
                    
                    height, width = img_array.shape[:2]
                    new_width = int(width * 0.5)
                    new_height = int(height * 0.5)
                    img_resized = cv2.resize(img_array, (new_width, new_height))
                    
                    img_resized = cv2.flip(img_resized, 1)
                    
                    gesture_detected, finger_count = self.detect_gestures(img_resized)
                    
                    self.display_info(img_resized, gesture_detected, finger_count)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                grabResult.Release()
                
        except Exception as e:
            print(f"Error during processing: {e}")
            traceback.print_exc()
        
        finally:
            self.cleanup()
    
    def detect_gestures(self, image):
        """检测所有手势 - 改进放大缩小检测"""
        gesture_detected = None
        finger_count = 0
        current_time = time.time()
        
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 图像增强
            lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:, :, 0])
            rgb_image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
            results = hands.process(rgb_image)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    landmarks = hand_landmarks.landmark
                    
                    # 计算手指数量 - 使用改进版
                    finger_count = count_fingers_improved(landmarks)
                    
                    # 获取手掌位置
                    if len(landmarks) >= 0:
                        palm_x = int(landmarks[0].x * image.shape[1])
                        palm_y = int(landmarks[0].y * image.shape[0])
                        # 2. 检测放大缩小手势 - 改进版本
                        if current_time - self.zoom_cooldown >= 1.0:
                            # 检测从握拳到张开手掌（放大）
                            # 握拳: 0-2指, 张开手掌: 4-5指
                            if finger_count >= 4 and self.previous_finger_count <= 2:
                                self.zoom_detection_frames += 1
                                if self.zoom_detection_frames >= self.zoom_required_frames:
                                    execute_gesture("zoom_in")
                                    self.previous_finger_count = finger_count
                                    gesture_detected = "Zoom In 🔍"
                                    self.zoom_cooldown = current_time
                                    self.last_gesture_time = current_time
                                    self.zoom_detection_frames = 0
                                    print(f"放大检测: {self.previous_finger_count} -> {finger_count} 指")
                            # 检测从张开手掌到握拳（缩小）
                            elif finger_count <= 2 and self.previous_finger_count >= 4:
                                self.zoom_detection_frames += 1
                                if self.zoom_detection_frames >= self.zoom_required_frames:
                                    execute_gesture("zoom_out")
                                    self.previous_finger_count = finger_count
                                    gesture_detected = "Zoom Out 🔎"
                                    self.zoom_cooldown = current_time
                                    self.last_gesture_time = current_time
                                    self.zoom_detection_frames = 0
                                    print(f"缩小检测: {self.previous_finger_count} -> {finger_count} 指")
                            else:
                                # 如果不是有效的状态变化，重置计数器
                                self.zoom_detection_frames = 0
                        else:
                            # 在冷却期内，重置计数器
                            self.zoom_detection_frames = 0
                        
                        # 更新前一次的手指数量

                        # 1. 检测翻页手势 - 使用向量分析
                        if finger_count >= 4:
                            if self.scroll_start_pos is None:
                                self.scroll_start_pos = (palm_x, palm_y)
                            
                            # 计算移动向量
                            delta_x = palm_x - self.scroll_start_pos[0]
                            delta_y = palm_y - self.scroll_start_pos[1]
                            
                            # 计算移动距离
                            move_distance = math.sqrt(delta_x**2 + delta_y**2)
                            
                            # 如果移动距离超过阈值
                            if move_distance > self.scroll_threshold:
                                # 根据移动向量的方向判断是水平还是垂直翻页
                                if abs(delta_x) > abs(delta_y) * self.direction_ratio:
                                    # 主要是水平移动
                                    if current_time - self.last_gesture_time >= self.gesture_cooldown:
                                        if delta_x > 0:
                                            execute_gesture("right")
                                            gesture_detected = "Page Right →"
                                        else:
                                            execute_gesture("left")
                                            gesture_detected = "Page Left ←"
                                        self.last_gesture_time = current_time
                                    self.scroll_start_pos = (palm_x, palm_y)
                                elif abs(delta_y) > abs(delta_x) * self.direction_ratio:
                                    # 主要是垂直移动
                                    if current_time - self.last_gesture_time >= self.gesture_cooldown:
                                        if delta_y > 0:
                                            execute_gesture("down")
                                            gesture_detected = "Page Down ↓"
                                        else:
                                            execute_gesture("up")
                                            gesture_detected = "Page Up ↑"
                                        self.last_gesture_time = current_time
                                    self.scroll_start_pos = (palm_x, palm_y)
                                else:
                                    # 斜向移动，不触发翻页
                                    gesture_detected = f"斜向移动 ({finger_count}指)"
                                    self.scroll_start_pos = (palm_x, palm_y)
                            else:
                                # 显示移动向量信息
                                gesture_detected = f"移动: Δx={delta_x}, Δy={delta_y}"
                        else:
                            self.scroll_start_pos = None
                        
                        
                        # 3. 检测单指摆动（关闭页面）
                        if finger_count == 1 and current_time - self.swing_cooldown >= 2.0:
                            # 获取食指位置
                            index_tip_x = landmarks[8].x
                            
                            # 添加到历史记录
                            self.finger_swing_history.append(index_tip_x)
                            
                            # 检查是否有足够的点来分析摆动
                            if len(self.finger_swing_history) >= 8:
                                # 计算摆动的幅度
                                min_x = min(self.finger_swing_history)
                                max_x = max(self.finger_swing_history)
                                swing_range = max_x - min_x
                                
                                # 如果摆动范围超过阈值，触发关闭页面
                                if swing_range > self.swing_threshold:
                                    execute_gesture("close_tab")
                                    gesture_detected = "Close Tab ❌"
                                    self.swing_cooldown = current_time
                                    self.last_gesture_time = current_time
                                    self.finger_swing_history.clear()  # 清空历史记录
                        else:
                            # 如果不是单指状态，清空历史记录
                            if finger_count != 1:
                                self.finger_swing_history.clear()
            
        except Exception as e:
            print(f"Gesture detection error: {e}")
        
        return gesture_detected, finger_count
    
    def display_info(self, image, gesture_detected, finger_count):
        """Display frame and overlay information"""
        display_img = cv2.resize(image, (0, 0), fx=self.display_scale, fy=self.display_scale)

        # Show finger count
        cv2.putText(display_img, f"Fingers: {finger_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Show gesture status
        if gesture_detected:
            cv2.putText(display_img, gesture_detected, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # Show instructions
        instructions = [
            "Instructions:",
            "2+ fingers move = auto-detect navigation",
            "Fist→Open = Zoom In",
            "Open→Fist = Zoom Out",
            "One finger swing = Close tab"
        ]
        for i, text in enumerate(instructions):
            cv2.putText(display_img, text, (10, 100 + i*25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Debug info
        cv2.putText(display_img, self.debug_info, (10, 230),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # Show cooldown info
        current_time = time.time()
        time_since_last_gesture = current_time - self.last_gesture_time
        if time_since_last_gesture < self.gesture_cooldown:
            remaining_time = self.gesture_cooldown - time_since_last_gesture
            cv2.putText(display_img, f"Cooldown: {remaining_time:.1f}s",
                        (display_img.shape[1] - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Show start point and movement vector guide
        if self.scroll_start_pos is not None:
            scaled_start_x = int(self.scroll_start_pos[0] * self.display_scale)
            scaled_start_y = int(self.scroll_start_pos[1] * self.display_scale)

            # Start point
            cv2.circle(display_img, (scaled_start_x, scaled_start_y), 5, (0, 255, 255), -1)

            # Threshold circle
            scaled_threshold = int(self.scroll_threshold * self.display_scale)
            cv2.circle(display_img, (scaled_start_x, scaled_start_y), scaled_threshold, (0, 0, 255), 1)

            # Direction guidance lines
            angle = math.atan2(1, self.direction_ratio)
            dx1 = int(scaled_threshold * math.cos(angle))
            dy1 = int(scaled_threshold * math.sin(angle))
            dx2 = int(scaled_threshold * math.cos(-angle))
            dy2 = int(scaled_threshold * math.sin(-angle))

            cv2.line(display_img,
                     (scaled_start_x - dx1, scaled_start_y - dy1),
                     (scaled_start_x + dx1, scaled_start_y + dy1),
                     (255, 0, 0), 1)
            cv2.line(display_img,
                     (scaled_start_x - dx2, scaled_start_y - dy2),
                     (scaled_start_x + dx2, scaled_start_y + dy2),
                     (255, 0, 0), 1)

        cv2.imshow('Basler Gesture Control - Enhanced', display_img)
    
    def cleanup(self):
        """清理资源"""
        if self.camera:
            if self.camera.IsGrabbing():
                self.camera.StopGrabbing()
            self.camera.Close()
        cv2.destroyAllWindows()
    print("Exited safely")


def main():
    """Main function"""
    print("================ Mode Selection ================")
    print("1) Gestures (navigate / zoom / close tab)")
    print("2) Click Detection (index finger fast downward move)")
    print("================================================")
    try:
        choice = input("Enter 1 or 2 and press Enter: ").strip()
    except Exception:
        choice = "1"

    gesture_control = BaslerGestureControl()
    if gesture_control.initialize_camera():
        gesture_control.process_gestures()
    else:
        print("Failed to initialize Basler camera. Please check connection.")

if __name__ == "__main__":
    main()