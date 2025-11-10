import cv2
import numpy as np
import mediapipe as mp
from pypylon import pylon
import time

class StereoClickDetector:
    def __init__(self):
        """初始化立体点击检测器"""
        # 初始化MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 点击检测参数
        self.disparity_history = []  # 存储历史视差值
        self.history_size = 10       # 历史数据长度
        self.click_threshold = 15    # 视差变化阈值（像素）
        self.min_finger_confidence = 0.5  # 手指检测置信度阈值
        
        # 状态变量
        self.last_disparity = 0
        self.click_detected = False
        self.click_cooldown = 0
        self.cooldown_frames = 4    # 点击冷却帧数
        
        print("立体点击检测器初始化完成")
    
    
    def detect_finger_tip(self, image):
        """检测食指指尖位置和置信度"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # 获取食指指尖坐标（landmark 8）
                finger_tip = hand_landmarks.landmark[8]
                h, w = image.shape[:2]
                x = int(finger_tip.x * w)
                y = int(finger_tip.y * h)
                
                # 计算置信度（基于多个关键点的稳定性）
                confidence = self.calculate_confidence(hand_landmarks)
                
                # 绘制手部关键点
                self.mp_drawing.draw_landmarks(
                    image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                return (x, y), confidence, hand_landmarks
        
        return None, 0, None
    
    def calculate_confidence(self, landmarks):
        """计算手指检测的置信度"""
        try:
            # 基于食指关键点的稳定性计算置信度
            tip = landmarks.landmark[8]    # 指尖
            pip = landmarks.landmark[6]    # PIP关节
            mcp = landmarks.landmark[5]    # MCP关节
            
            # 计算手指的笔直程度
            finger_straightness = abs((tip.y - pip.y) - (pip.y - mcp.y))
            confidence = max(0, 1 - finger_straightness * 10)
            
            return min(confidence, 1.0)
        except:
            return 0.5
    
    def calculate_disparity(self, left_pos, right_pos):
        """计算左右视图中的手指视差"""
        if left_pos is None or right_pos is None:
            return None
        
        left_x, left_y = left_pos
        right_x, right_y = right_pos
        
        # 检查y坐标是否匹配（同一水平线）
        y_diff = abs(left_y - right_y)
        if y_diff > 50:  # y坐标差异太大，可能不是同一个手指
            return None
        
        # 计算视差（左图x坐标 - 右图x坐标）
        disparity = left_x - right_x
        
        # 视差应该是正数（因为左相机在左边）
        if disparity < 0:
            return None
            
        return disparity
    
    def detect_click_from_disparity(self, current_disparity):
        """基于视差变大检测点击动作（越近视差越大）"""
        if current_disparity is None:
            return False
        
        # 更新历史数据
        self.disparity_history.append(current_disparity)
        if len(self.disparity_history) > self.history_size:
            self.disparity_history.pop(0)
        
        # 冷却期处理
        if self.click_cooldown > 0:
            self.click_cooldown -= 1
            return False
        
        # 计算平均视差作为基线
        if len(self.disparity_history) >= 5:
            baseline_disparity = np.mean(self.disparity_history[-5:])
        else:
            baseline_disparity = current_disparity
        
        # 检测视差突然增大（手指向前移动）
        disparity_change = current_disparity - baseline_disparity
        
        # 如果视差显著增大，检测到点击
        if disparity_change > self.click_threshold:
            self.click_cooldown = self.cooldown_frames
            return True
        
        return False
    
    def process_stereo_pair(self, left_img, right_img):
        """处理立体图像对，检测点击

        返回值:
            left_finger: (x,y) 或 None
            right_finger: (x,y) 或 None
            disparity: 视差（像素）或 None
            click_detected: 是否检测到点击（bool）
            confidence: 置信度（min(left,right)）
        """
        # 分别在左右图像中检测手指
        left_finger, left_confidence, _ = self.detect_finger_tip(left_img)
        right_finger, right_confidence, _ = self.detect_finger_tip(right_img)

        # 检查置信度
        if left_confidence < self.min_finger_confidence or right_confidence < self.min_finger_confidence:
            return None, None, None, False, min(left_confidence, right_confidence)

        # 计算视差
        disparity = self.calculate_disparity(left_finger, right_finger)

        # 检测点击
        click_detected = self.detect_click_from_disparity(disparity)

        return left_finger, right_finger, disparity, click_detected, min(left_confidence, right_confidence)

def open_stereo_cameras():
    """打开两台Basler相机"""
    devices = pylon.TlFactory.GetInstance().EnumerateDevices()
    if len(devices) < 2:
        print(f"错误: 找到 {len(devices)} 个相机，需要2个相机进行立体视觉")
        return None, None
    
    # 创建并打开两台相机
    camera_left = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateDevice(devices[0]))
    camera_right = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateDevice(devices[1]))
    
    camera_left.Open()
    camera_right.Open()
    
    print(f"左相机: {camera_left.GetDeviceInfo().GetModelName()}")
    print(f"右相机: {camera_right.GetDeviceInfo().GetModelName()}")
    
    return camera_left, camera_right

def setup_cameras(camera_left, camera_right):
    """配置相机参数"""
    for camera in [camera_left, camera_right]:
        camera.PixelFormat.SetValue('RGB8')
        camera.ExposureAuto.SetValue('Off')
        camera.ExposureTime.SetValue(30000)
        camera.GainAuto.SetValue('Off')
        camera.Gain.SetValue(10)

def main():
    # 初始化点击检测器
    detector = StereoClickDetector()
    
    # 打开相机（确保变量与物理左右一致）
    camera_right, camera_left = open_stereo_cameras()
    
    if camera_left is None or camera_right is None:
        return
    
    # 配置相机
    setup_cameras(camera_left, camera_right)
    
    # 开始采集
    camera_left.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    camera_right.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    # 图像格式转换为 BGR8（与OpenCV兼容）
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
    
    print("\n=== 立体视觉点击检测启动 ===")
    print("将食指指向相机，向前移动手指模拟点击")
    print("按 'q' 退出程序")
    
    click_count = 0
    # 目标最大显示宽度（左右并排后的总宽度），根据屏幕分辨率可调整
    target_max_width = 1200
    
    try:
        while camera_left.IsGrabbing() and camera_right.IsGrabbing():
            # 获取图像
            grabResult_left = camera_left.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            grabResult_right = camera_right.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            
            if grabResult_left.GrabSucceeded() and grabResult_right.GrabSucceeded():
                # 转换图像格式为 BGR（无需 YCbCr 转换）
                img_left_bgr = converter.Convert(grabResult_left).GetArray()
                img_right_bgr = converter.Convert(grabResult_right).GetArray()

                # 处理立体图像对（返回左右指尖）
                left_pos, right_pos, disparity, click_detected, confidence = detector.process_stereo_pair(
                    img_left_bgr.copy(), img_right_bgr.copy())

                # 为左右图像分别绘制可视化
                vis_left = img_left_bgr.copy()
                vis_right = img_right_bgr.copy()

                # 标注相机
                cv2.putText(vis_left, "Left Cam", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
                cv2.putText(vis_right, "Right Cam", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)

                # 绘制指尖位置
                if left_pos is not None:
                    lx, ly = left_pos
                    cv2.circle(vis_left, (lx, ly), 10, (0, 255, 0), -1)
                    cv2.putText(vis_left, f"Finger: ({lx},{ly})", (max(0, lx-70), max(15, ly-20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                if right_pos is not None:
                    rx, ry = right_pos
                    cv2.circle(vis_right, (rx, ry), 10, (0, 200, 255), -1)
                    cv2.putText(vis_right, f"Finger: ({rx},{ry})", (max(0, rx-70), max(15, ry-20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

                # 拼接显示（左右并排），根据目标最大宽度自适应缩放
                total_width = vis_left.shape[1] + vis_right.shape[1]
                scale = min(0.6, target_max_width / max(1, total_width))
                # 避免过小或过大
                scale = max(0.25, min(scale, 0.6))
                vis_left_small = cv2.resize(vis_left, None, fx=scale, fy=scale)
                vis_right_small = cv2.resize(vis_right, None, fx=scale, fy=scale)
                display_img = np.hstack((vis_left_small, vis_right_small))

                # 在整幅图上显示视差/置信度/计数
                cv2.putText(display_img, f"Disparity: {disparity:.1f} px" if disparity is not None else "Disparity: --",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(display_img, f"Confidence: {confidence:.2f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                # 点击状态与计数
                if click_detected:
                    click_count += 1
                    cv2.putText(display_img, "CLICK DETECTED!", (10, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    print(f"点击 #{click_count} 检测到!")
                cv2.putText(display_img, f"Clicks: {click_count}", (10, display_img.shape[0]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # 说明（越近视差越大）
                cv2.putText(display_img, "向前移动手指增大视差以触发点击", (10, display_img.shape[0]-40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                # 展示
                cv2.imshow('Stereo Click Detection', display_img)
                
                # 检查退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # 释放结果
            grabResult_left.Release()
            grabResult_right.Release()
    
    except Exception as e:
        print(f"发生错误: {e}")
    
    finally:
        # 清理资源
        camera_left.StopGrabbing()
        camera_right.StopGrabbing()
        camera_left.Close()
        camera_right.Close()
        cv2.destroyAllWindows()
        print(f"程序结束，总共检测到 {click_count} 次点击")

if __name__ == "__main__":
    main()