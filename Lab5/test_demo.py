import numpy as np
import cv2
import json
import os
from matplotlib import pyplot as plt
import matplotlib
matplotlib.rc("font",family='DengXian') # 更改显示字体

class StereoDepthMeasurer:
    def __init__(self, calibration_file):
        """
        初始化立体深度测量器
        
        参数:
        - calibration_file: 立体标定结果文件
        """
        with open(calibration_file, 'r') as f:
            self.calib_data = json.load(f)
        
        # 加载标定参数
        self.camera_matrix_left = np.array(self.calib_data['camera_matrix_left'])
        self.dist_left = np.array(self.calib_data['dist_coeffs_left'])
        self.camera_matrix_right = np.array(self.calib_data['camera_matrix_right'])
        self.dist_right = np.array(self.calib_data['dist_coeffs_right'])
        self.R1 = np.array(self.calib_data['rectification_transform_left'])
        self.R2 = np.array(self.calib_data['rectification_transform_right'])
        self.P1 = np.array(self.calib_data['projection_matrix_left'])
        self.P2 = np.array(self.calib_data['projection_matrix_right'])
        self.Q = np.array(self.calib_data['disparity_to_depth_matrix'])
        
        # 计算基线距离
        self.baseline = np.linalg.norm(np.array(self.calib_data['translation_vector']))
        self.focal_length = self.camera_matrix_left[0, 0]  # 左相机焦距
        
        print(f"基线距离: {self.baseline:.4f} 米")
        print(f"焦距: {self.focal_length:.2f} 像素")
        
    def preprocess_images(self, left_img, right_img):
        """
        预处理图像：立体校正和灰度转换
        """
        # 计算校正映射
        map1_left, map2_left = cv2.initUndistortRectifyMap(
            self.camera_matrix_left, self.dist_left, self.R1, self.P1, 
            left_img.shape[:2][::-1], cv2.CV_16SC2)
        map1_right, map2_right = cv2.initUndistortRectifyMap(
            self.camera_matrix_right, self.dist_right, self.R2, self.P2, 
            right_img.shape[:2][::-1], cv2.CV_16SC2)
        
        # 应用校正
        left_rect = cv2.remap(left_img, map1_left, map2_left, cv2.INTER_LINEAR)
        right_rect = cv2.remap(right_img, map1_right, map2_right, cv2.INTER_LINEAR)
        
        # 转换为灰度图
        left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
        
        return left_rect, right_rect, left_gray, right_gray

    def denoise_gray(self, left_gray, right_gray, method: str = 'bilateral',
                     bilateral_d: int = 7, bilateral_sigmaColor: float = 30, bilateral_sigmaSpace: float = 7,
                     nlm_h: float = 7, nlm_templateWindowSize: int = 7, nlm_searchWindowSize: int = 21,
                     gaussian_ksize: int = 5, median_ksize: int = 5):
        """
        降噪处理（在匹配之前）：尽量降低噪点，同时保持边缘
        
        参数:
        - method: 'bilateral'（默认，保边去噪）| 'nlm'（非局部均值）| 'gaussian' | 'median' | 'bilateral+nlm'
        其他参数为各方法的典型超参数。
        
        返回:
        - left_denoised, right_denoised: 去噪后的灰度图
        """
        method = (method or 'bilateral').lower()

        if method == 'gaussian':
            k = gaussian_ksize if gaussian_ksize % 2 == 1 else gaussian_ksize + 1
            left_d = cv2.GaussianBlur(left_gray, (k, k), 0)
            right_d = cv2.GaussianBlur(right_gray, (k, k), 0)
        elif method == 'median':
            k = median_ksize if median_ksize % 2 == 1 else median_ksize + 1
            left_d = cv2.medianBlur(left_gray, k)
            right_d = cv2.medianBlur(right_gray, k)
        elif method == 'nlm':
            left_d = cv2.fastNlMeansDenoising(left_gray, None, h=nlm_h,
                                              templateWindowSize=nlm_templateWindowSize,
                                              searchWindowSize=nlm_searchWindowSize)
            right_d = cv2.fastNlMeansDenoising(right_gray, None, h=nlm_h,
                                               templateWindowSize=nlm_templateWindowSize,
                                               searchWindowSize=nlm_searchWindowSize)
        elif method == 'bilateral+nlm':
            # 先做轻微双边滤波，再做轻微NLM，兼顾边缘与噪点
            left_tmp = cv2.bilateralFilter(left_gray, d=bilateral_d,
                                           sigmaColor=bilateral_sigmaColor,
                                           sigmaSpace=bilateral_sigmaSpace)
            right_tmp = cv2.bilateralFilter(right_gray, d=bilateral_d,
                                            sigmaColor=bilateral_sigmaColor,
                                            sigmaSpace=bilateral_sigmaSpace)
            left_d = cv2.fastNlMeansDenoising(left_tmp, None, h=max(3, nlm_h - 2),
                                              templateWindowSize=nlm_templateWindowSize,
                                              searchWindowSize=nlm_searchWindowSize)
            right_d = cv2.fastNlMeansDenoising(right_tmp, None, h=max(3, nlm_h - 2),
                                               templateWindowSize=nlm_templateWindowSize,
                                               searchWindowSize=nlm_searchWindowSize)
        else:  # 'bilateral'
            left_d = cv2.bilateralFilter(left_gray, d=bilateral_d,
                                         sigmaColor=bilateral_sigmaColor,
                                         sigmaSpace=bilateral_sigmaSpace)
            right_d = cv2.bilateralFilter(right_gray, d=bilateral_d,
                                          sigmaColor=bilateral_sigmaColor,
                                          sigmaSpace=bilateral_sigmaSpace)

        print(f"已完成去噪处理: method={method}")
        return left_d, right_d
    
    def compute_disparity_map(self, left_gray, right_gray, method='SGBM'):
        """
        计算视差图
        
        参数:
        - left_gray, right_gray: 左右灰度图像
        - method: 立体匹配方法 ('BM' 或 'SGBM')
        """
        if method == 'BM':
            # 使用BM算法
            stereo = cv2.StereoBM_create(numDisparities=80, blockSize=15)
        else:
            # 使用SGBM算法（通常效果更好）
            stereo = cv2.StereoSGBM_create(
                minDisparity=0,
                numDisparities=100,  # 最大视差 - 最小视差
                blockSize=9,
                P1=8 * 3 * 5 ** 2,
                P2=32 * 3 * 5 ** 2,
                disp12MaxDiff=1,
                uniquenessRatio=15,
                speckleWindowSize=0,
                speckleRange=2,
                preFilterCap=63,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
            )
        
        # 计算视差图
        disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
        
        # 过滤无效视差
        disparity[disparity <= 0] = 0.1
        
        return disparity
    
    def disparity_to_depth(self, disparity):
        """
        将视差图转换为深度图
        """
        # 使用Q矩阵进行重投影得到3D坐标
        points_3d = cv2.reprojectImageTo3D(disparity, self.Q)
        
        # 提取深度信息（Z坐标）
        depth_map = points_3d[:, :, 2]
        
        # 过滤无效深度值
        depth_map[depth_map <= 0] = np.nan
        depth_map[depth_map > 50] = np.nan  # 限制最大深度为50米
        
        return depth_map
    
    def measure_depth_at_point(self, depth_map, x, y):
        """
        测量指定点的深度值
        """
        if 0 <= x < depth_map.shape[1] and 0 <= y < depth_map.shape[0]:
            depth = depth_map[y, x]
            if not np.isnan(depth):
                return depth
        return None
    
    def visualize_results(self, left_rect, right_rect, disparity, depth_map, 
                         points_to_measure=None, save_path=None):
        """
        可视化结果
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 显示原始校正图像
        axes[0, 0].imshow(cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('左相机校正图像')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(cv2.cvtColor(right_rect, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('右相机校正图像')
        axes[0, 1].axis('off')
        
        # 显示视差图
        disparity_display = disparity.copy()
        disparity_display[disparity_display <= 0] = np.nan
        im3 = axes[1, 0].imshow(disparity_display, cmap='jet', vmin=0, vmax=80)
        axes[1, 0].set_title('视差图')
        axes[1, 0].axis('off')
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)
        
        # 显示深度图
        depth_display = depth_map.copy()
        depth_display[np.isnan(depth_display)] = 0
        im4 = axes[1, 1].imshow(depth_display, cmap='jet', vmin=0, vmax=5)
        axes[1, 1].set_title('深度图 (米)')
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)
        
        # 在深度图上标记测量点
        if points_to_measure:
            for i, (x, y) in enumerate(points_to_measure):
                depth = self.measure_depth_at_point(depth_map, x, y)
                if depth is not None:
                    axes[1, 1].plot(x, y, 'ro', markersize=8, markeredgecolor='white')
                    axes[1, 1].text(x + 10, y + 10, f'{depth:.3f}m', 
                                   color='white', fontsize=10, 
                                   bbox=dict(boxstyle="round,pad=0.3", 
                                           facecolor='red', alpha=0.7))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"结果图已保存到: {save_path}")
        
        plt.show()
        
        return fig

def demo_depth_measurement(calibration_file, left_img_path, right_img_path, 
                          output_dir="./depth_results", method='SGBM', denoise_method: str = 'bilateral'):
    """
    深度测量演示函数
    
    参数:
    - calibration_file: 标定文件路径
    - left_img_path, right_img_path: 左右图像路径
    - output_dir: 输出目录
    - method: 立体匹配方法 ('BM' 或 'SGBM')
    """
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化深度测量器
    depth_measurer = StereoDepthMeasurer(calibration_file)
    
    # 读取图像
    left_img = cv2.imread(left_img_path)
    right_img = cv2.imread(right_img_path)
    
    if left_img is None or right_img is None:
        print("错误: 无法读取图像文件")
        return
    
    print(f"图像尺寸: {left_img.shape}")
    
    # 预处理图像
    left_rect, right_rect, left_gray, right_gray = depth_measurer.preprocess_images(
        left_img, right_img)

    # 在匹配之前进行去噪，降低噪点对视差计算的干扰
    left_gray, right_gray = depth_measurer.denoise_gray(left_gray, right_gray, method=denoise_method)
    
    # 计算视差图
    print("计算视差图中...")
    disparity = depth_measurer.compute_disparity_map(left_gray, right_gray, method)
    
    # 计算深度图
    print("计算深度图中...")
    depth_map = depth_measurer.disparity_to_depth(disparity)
    
    # 选择一些点进行深度测量（例如棋盘格角点）
    height, width = left_gray.shape
    points_to_measure = [
        (width // 4, height // 4),      # 左上区域
        (width // 2, height // 2),      # 中心
        (3 * width // 4, height // 4),  # 右上区域
        (width // 4, 3 * height // 4),  # 左下区域
        (3 * width // 4, 3 * height // 4) # 右下区域
    ]
    
    # 显示测量结果
    print("\n深度测量结果:")
    for i, (x, y) in enumerate(points_to_measure):
        depth = depth_measurer.measure_depth_at_point(depth_map, x, y)
        if depth is not None:
            print(f"点 {i+1} (x={x}, y={y}): {depth:.3f} 米")
        else:
            print(f"点 {i+1} (x={x}, y={y}): 无效深度")
    
    # 可视化结果
    output_path = os.path.join(output_dir, "depth_measurement_result.png")
    depth_measurer.visualize_results(
        left_rect, right_rect, disparity, depth_map, 
        points_to_measure, output_path)
    
    # 保存深度数据
    depth_data = {
        'depth_map': depth_map.tolist(),
        'disparity_map': disparity.tolist(),
        'measured_points': [
            {'x': x, 'y': y, 'depth': depth_measurer.measure_depth_at_point(depth_map, x, y)}
            for x, y in points_to_measure
        ],
        'image_size': left_img.shape[:2]
    }
    
    depth_file = os.path.join(output_dir, "depth_data.json")
    with open(depth_file, 'w') as f:
        json.dump(depth_data, f, indent=2)
    
    print(f"深度数据已保存到: {depth_file}")
    
    return depth_measurer, depth_map

def interactive_depth_measurement(calibration_file, left_img_path, right_img_path):
    """
    交互式深度测量：允许用户点击图像测量深度
    """
    depth_measurer = StereoDepthMeasurer(calibration_file)
    
    # 读取和处理图像
    left_img = cv2.imread(left_img_path)
    right_img = cv2.imread(right_img_path)
    left_rect, right_rect, left_gray, right_gray = depth_measurer.preprocess_images(
        left_img, right_img)
    # 匹配前去噪
    left_gray, right_gray = depth_measurer.denoise_gray(left_gray, right_gray, method='bilateral')
    
    # 计算视差和深度图
    disparity = depth_measurer.compute_disparity_map(left_gray, right_gray)
    depth_map = depth_measurer.disparity_to_depth(disparity)
    
    # 创建显示窗口
    display_img = left_rect.copy()
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            depth = depth_measurer.measure_depth_at_point(depth_map, x, y)
            if depth is not None:
                print(f"坐标 ({x}, {y}): 深度 = {depth:.3f} 米")
                
                # 在图像上标记点
                cv2.circle(display_img, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(display_img, f'{depth:.3f}m', (x+10, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.imshow('深度测量 - 点击测量深度 (按ESC退出)', display_img)
            else:
                print(f"坐标 ({x}, {y}): 无法计算深度")
    
    cv2.imshow('深度测量 - 点击测量深度 (按ESC退出)', display_img)
    cv2.setMouseCallback('深度测量 - 点击测量深度 (按ESC退出)', mouse_callback)
    
    print("交互式深度测量模式:")
    print("- 在图像上点击任意点测量深度")
    print("- 按ESC键退出")
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC键
            break
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 配置参数
    CALIBRATION_FILE = "stereo_calibration.json"
    LEFT_IMAGE = "./item/left/000.png"  # 替换为你的左图像路径
    RIGHT_IMAGE = "./item/right/000.png"  # 替换为你的右图像路径
    OUTPUT_DIR = "./depth_demo_results"
    
    # 方法选择: 'BM' 或 'SGBM'
    STEREO_METHOD = 'SGBM'
    DENOISE_METHOD = 'bilateral'  # 可选: 'bilateral' | 'nlm' | 'gaussian' | 'median' | 'bilateral+nlm'
    
    print("=== 立体视觉深度测量演示 ===")
    
    # 检查文件是否存在
    if not os.path.exists(CALIBRATION_FILE):
        print(f"错误: 标定文件 {CALIBRATION_FILE} 不存在")
        print("请先运行 stereo_calibrator.py 进行立体标定")
        exit(1)
    
    if not os.path.exists(LEFT_IMAGE) or not os.path.exists(RIGHT_IMAGE):
        print("错误: 图像文件不存在")
        print(f"左图像: {LEFT_IMAGE}")
        print(f"右图像: {RIGHT_IMAGE}")
        exit(1)
    
    # 运行深度测量演示
    print("运行深度测量演示...")
    depth_measurer, depth_map = demo_depth_measurement(
        CALIBRATION_FILE, LEFT_IMAGE, RIGHT_IMAGE, OUTPUT_DIR, STEREO_METHOD, DENOISE_METHOD)
    
    # 运行交互式深度测量
    print("\n启动交互式深度测量...")
    interactive_depth_measurement(CALIBRATION_FILE, LEFT_IMAGE, RIGHT_IMAGE)
    
    print("\n演示完成！")