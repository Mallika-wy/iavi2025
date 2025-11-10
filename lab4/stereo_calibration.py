"""
立体相机标定模块
使用棋盘格进行双目相机标定
"""

import numpy as np
import cv2
import glob
import pickle
import os


class StereoCalibrator:
    """双目相机标定器"""
    
    def __init__(self, chessboard_size=(9, 6), square_size=1.0):
        """
        初始化标定器
        
        Args:
            chessboard_size: 棋盘格内角点数量 (宽, 高)
            square_size: 棋盘格方格大小（单位：mm或任意单位）
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        
        # 角点亚像素精化的终止条件
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # 准备3D物体点
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 
                                     0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        # 存储所有图像的物体点和图像点
        self.objpoints = []  # 3D点
        self.imgpoints_left = []  # 左相机2D点
        self.imgpoints_right = []  # 右相机2D点
        
        # 标定结果
        self.camera_matrix_left = None
        self.dist_coeffs_left = None
        self.camera_matrix_right = None
        self.dist_coeffs_right = None
        self.R = None  # 旋转矩阵
        self.T = None  # 平移向量
        self.E = None  # 本质矩阵
        self.F = None  # 基础矩阵
        
        # 单目标定每张图像的外参（用于重投影误差计算）
        self.rvecs_left = None
        self.tvecs_left = None
        self.rvecs_right = None
        self.tvecs_right = None
        
        # 立体校正参数
        self.R1 = None
        self.R2 = None
        self.P1 = None
        self.P2 = None
        self.Q = None
        self.roi_left = None
        self.roi_right = None
        self.map1_left = None
        self.map2_left = None
        self.map1_right = None
        self.map2_right = None
        
    def find_chessboard_corners(self, img_left, img_right, visualize=False, save_debug=False):
        """
        在左右图像中查找棋盘格角点
        
        Args:
            img_left: 左相机图像
            img_right: 右相机图像
            visualize: 是否可视化角点检测结果
            save_debug: 是否保存调试图像（带角点标记）
            
        Returns:
            bool: 是否成功找到角点
        """
        gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
        
        ret_left, corners_left = cv2.findChessboardCorners(
            gray_left, self.chessboard_size, None
        )
        ret_right, corners_right = cv2.findChessboardCorners(
            gray_right, self.chessboard_size, None
        )
        
        # 调试信息
        print(f"    左图: {'✓ 检测到' if ret_left else '✗ 未检测到'} | "
              f"右图: {'✓ 检测到' if ret_right else '✗ 未检测到'}")
        
        if ret_left and ret_right:
            # 细化角点位置（亚像素精化）
            corners_left = cv2.cornerSubPix(
                gray_left, corners_left, (11, 11), (-1, -1), self.criteria
            )
            corners_right = cv2.cornerSubPix(
                gray_right, corners_right, (11, 11), (-1, -1), self.criteria
            )
            
            self.objpoints.append(self.objp)
            self.imgpoints_left.append(corners_left)
            self.imgpoints_right.append(corners_right)
            
            # 保存调试图像
            if save_debug:
                output_dir = "output_stereo"
                os.makedirs(output_dir, exist_ok=True)
                
                img_left_vis = cv2.drawChessboardCorners(
                    img_left.copy(), self.chessboard_size, corners_left, ret_left
                )
                img_right_vis = cv2.drawChessboardCorners(
                    img_right.copy(), self.chessboard_size, corners_right, ret_right
                )
                
                # 保存单独的图像
                pair_idx = len(self.objpoints)
                cv2.imwrite(f"{output_dir}/left_{pair_idx:02d}.jpg", img_left_vis)
                cv2.imwrite(f"{output_dir}/right_{pair_idx:02d}.jpg", img_right_vis)
                
                # 保存组合图像
                combined = np.hstack((img_left_vis, img_right_vis))
                cv2.imwrite(f"{output_dir}/stereo_{pair_idx:02d}.jpg", combined)
            
            if visualize:
                # 显示结果
                img_left_vis = cv2.drawChessboardCorners(
                    img_left.copy(), self.chessboard_size, corners_left, ret_left
                )
                img_right_vis = cv2.drawChessboardCorners(
                    img_right.copy(), self.chessboard_size, corners_right, ret_right
                )
                combined = np.hstack((img_left_vis, img_right_vis))
                cv2.imshow('Chessboard Corners', cv2.resize(combined, None, fx=0.5, fy=0.5))
                cv2.waitKey(500)
                
            return True
        
        return False
    
    def calibrate_cameras(self, img_size):
        print("开始单目标定...")
        
        # 单独标定左相机
        ret_left, self.camera_matrix_left, self.dist_coeffs_left, rvecs_left, tvecs_left = \
            cv2.calibrateCamera(
                self.objpoints, self.imgpoints_left, img_size,
                None, None
            )
        
        # 单独标定右相机
        ret_right, self.camera_matrix_right, self.dist_coeffs_right, rvecs_right, tvecs_right = \
            cv2.calibrateCamera(
                self.objpoints, self.imgpoints_right, img_size,
                None, None
            )

        # 保存外参列表，后续用于重投影误差计算
        self.rvecs_left, self.tvecs_left = rvecs_left, tvecs_left
        self.rvecs_right, self.tvecs_right = rvecs_right, tvecs_right
        
        print(f"左相机标定误差: {ret_left:.4f}")
        print(f"右相机标定误差: {ret_right:.4f}")
        
        print("\n开始立体标定...")
        
        # 立体标定
        flags = 0
        flags |= cv2.CALIB_FIX_INTRINSIC  # 固定内参
        
        criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
        
        ret_stereo, self.camera_matrix_left, self.dist_coeffs_left, \
        self.camera_matrix_right, self.dist_coeffs_right, \
        self.R, self.T, self.E, self.F = cv2.stereoCalibrate(
            self.objpoints,
            self.imgpoints_left,
            self.imgpoints_right,
            self.camera_matrix_left,
            self.dist_coeffs_left,
            self.camera_matrix_right,
            self.dist_coeffs_right,
            img_size,
            criteria=criteria_stereo,
            flags=flags
        )
        
        print(f"立体标定误差: {ret_stereo:.4f}")
        print(f"基线距离: {np.linalg.norm(self.T):.2f} 单位")
        
        # 计算重投影误差
        print("\n计算重投影误差...")
        total_error_left = 0
        total_error_right = 0
        for i in range(len(self.objpoints)):
            # 使用 calibrateCamera 返回的每幅图像的 rvec/tvec 进行重投影
            # 注意：rvec 是罗德里格斯向量（3x1），不是 3x3 旋转矩阵
            imgpoints2_left, _ = cv2.projectPoints(
                self.objpoints[i],
                self.rvecs_left[i], self.tvecs_left[i],
                self.camera_matrix_left,
                self.dist_coeffs_left
            )
            error_left = cv2.norm(self.imgpoints_left[i], imgpoints2_left, cv2.NORM_L2) / len(imgpoints2_left)
            total_error_left += error_left

            imgpoints2_right, _ = cv2.projectPoints(
                self.objpoints[i],
                self.rvecs_right[i], self.tvecs_right[i],
                self.camera_matrix_right,
                self.dist_coeffs_right
            )
            error_right = cv2.norm(self.imgpoints_right[i], imgpoints2_right, cv2.NORM_L2) / len(imgpoints2_right)
            total_error_right += error_right
        
        mean_error_left = total_error_left / len(self.objpoints)
        mean_error_right = total_error_right / len(self.objpoints)
        print(f"左相机平均重投影误差: {mean_error_left:.4f} 像素")
        print(f"右相机平均重投影误差: {mean_error_right:.4f} 像素")
        
        if mean_error_left > 1.0 or mean_error_right > 1.0:
            print("警告: 重投影误差较大，标定质量可能不佳！")
            print("建议: 重新拍摄标定图像，确保:")
            print("  1. 左右相机严格同步")
            print("  2. 标定板清晰且覆盖视野的不同位置")
            print("  3. 至少15对高质量图像")
        
        return {
            'ret_stereo': ret_stereo,
            'camera_matrix_left': self.camera_matrix_left,
            'dist_coeffs_left': self.dist_coeffs_left,
            'camera_matrix_right': self.camera_matrix_right,
            'dist_coeffs_right': self.dist_coeffs_right,
            'R': self.R,
            'T': self.T,
            'E': self.E,
            'F': self.F
        }
    
    def stereo_rectify(self, img_size, alpha=-1):
        print("\n进行立体校正...")
        
        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi_left, self.roi_right = \
            cv2.stereoRectify(
                self.camera_matrix_left,
                self.dist_coeffs_left,
                self.camera_matrix_right,
                self.dist_coeffs_right,
                img_size,
                self.R,
                self.T,
                alpha=alpha  # 使用更合理的alpha值
            )
        
        # 计算重映射
        self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
            self.camera_matrix_left,
            self.dist_coeffs_left,
            self.R1,
            self.P1,
            img_size,
            cv2.CV_16SC2
        )
        
        self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
            self.camera_matrix_right,
            self.dist_coeffs_right,
            self.R2,
            self.P2,
            img_size,
            cv2.CV_16SC2
        )
        
        print("立体校正完成")
        
    def rectify_images(self, img_left, img_right):
        rectified_left = cv2.remap(
            img_left, self.map1_left, self.map2_left, cv2.INTER_LINEAR
        )
        rectified_right = cv2.remap(
            img_right, self.map1_right, self.map2_right, cv2.INTER_LINEAR
        )
        
        return rectified_left, rectified_right

    def visualize_rectification(self, img_left, img_right, save_path='output/rectification.png', show=True):
        # 矫正图像
        rectified_left, rectified_right = self.rectify_images(img_left, img_right)
        
        # 创建可视化图像 - 原始图像
        h, w = img_left.shape[:2]
        vis_original = np.hstack((img_left, img_right))
        
        # 在原始图像上绘制极线（用于对比）
        line_interval = 40
        for i in range(0, h, line_interval):
            cv2.line(vis_original, (0, i), (w*2, i), (0, 255, 0), 1)
        
        # 创建可视化图像 - 矫正后图像
        vis_rectified = np.hstack((rectified_left, rectified_right))
        
        # 在矫正后图像上绘制极线
        for i in range(0, h, line_interval):
            cv2.line(vis_rectified, (0, i), (w*2, i), (0, 255, 0), 1)
        
        # 添加文字标注
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(vis_original, 'Original (Before Rectification)', 
                   (10, 30), font, 1, (0, 255, 255), 2)
        cv2.putText(vis_rectified, 'Rectified (After Rectification)', 
                   (10, 30), font, 1, (0, 255, 255), 2)
        
        # 组合显示
        vis_combined = np.vstack((vis_original, vis_rectified))
        
        # 添加说明
        cv2.putText(vis_combined, 'Green lines should align horizontally after rectification', 
                   (10, h*2 - 10), font, 0.7, (255, 255, 255), 2)
        
        # 保存
        if save_path:
            cv2.imwrite(save_path, vis_combined)
            print(f"矫正可视化结果已保存到: {save_path}")
        
        # 显示
        if show:
            # 调整显示大小
            display_height = 1000
            scale = display_height / vis_combined.shape[0]
            display_width = int(vis_combined.shape[1] * scale)
            vis_display = cv2.resize(vis_combined, (display_width, display_height))
            
            cv2.imshow('Stereo Rectification Visualization', vis_display)
            print("\n矫正可视化:")
            print("- 上方: 矫正前的图像")
            print("- 下方: 矫正后的图像")
            print("- 绿色线: 极线，矫正后应该水平对齐")
            print("- 按任意键关闭窗口...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return vis_combined, rectified_left, rectified_right
    
    def save_calibration(self, filepath):
        """
        保存标定结果
        
        Args:
            filepath: 保存路径
        """
        calib_data = {
            'camera_matrix_left': self.camera_matrix_left,
            'dist_coeffs_left': self.dist_coeffs_left,
            'camera_matrix_right': self.camera_matrix_right,
            'dist_coeffs_right': self.dist_coeffs_right,
            'R': self.R,
            'T': self.T,
            'E': self.E,
            'F': self.F,
            'R1': self.R1,
            'R2': self.R2,
            'P1': self.P1,
            'P2': self.P2,
            'Q': self.Q,
            'roi_left': self.roi_left,
            'roi_right': self.roi_right,
            'map1_left': self.map1_left,
            'map2_left': self.map2_left,
            'map1_right': self.map1_right,
            'map2_right': self.map2_right
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(calib_data, f)
        
        print(f"\n标定数据已保存到: {filepath}")
    
    def load_calibration(self, filepath):
        """
        加载标定结果
        
        Args:
            filepath: 文件路径
        """
        with open(filepath, 'rb') as f:
            calib_data = pickle.load(f)
        
        self.camera_matrix_left = calib_data['camera_matrix_left']
        self.dist_coeffs_left = calib_data['dist_coeffs_left']
        self.camera_matrix_right = calib_data['camera_matrix_right']
        self.dist_coeffs_right = calib_data['dist_coeffs_right']
        self.R = calib_data['R']
        self.T = calib_data['T']
        self.E = calib_data['E']
        self.F = calib_data['F']
        self.R1 = calib_data['R1']
        self.R2 = calib_data['R2']
        self.P1 = calib_data['P1']
        self.P2 = calib_data['P2']
        self.Q = calib_data['Q']
        self.roi_left = calib_data['roi_left']
        self.roi_right = calib_data['roi_right']
        self.map1_left = calib_data['map1_left']
        self.map2_left = calib_data['map2_left']
        self.map1_right = calib_data['map1_right']
        self.map2_right = calib_data['map2_right']
        
        print(f"标定数据已从 {filepath} 加载")


def calibrate_from_images(left_images_path, right_images_path, 
                          chessboard_size=(11, 9), square_size=34.0,
                          save_path='calibration_data.pkl', visualize=False):
    # 获取图像列表
    left_images = sorted(glob.glob(left_images_path))
    right_images = sorted(glob.glob(right_images_path))
    
    if len(left_images) == 0 or len(right_images) == 0:
        raise ValueError("未找到标定图像！")
    
    if len(left_images) != len(right_images):
        raise ValueError(f"左右图像数量不匹配: {len(left_images)} vs {len(right_images)}\n"
                        f"请确保左右相机的图像是成对的！")
    
    print(f"找到 {len(left_images)} 对标定图像")
    print("\n重要提示：请确认左右图像是配对的（同一时刻拍摄同一标定板）")
    print(f"左图像示例: {os.path.basename(left_images[0])}")
    print(f"右图像示例: {os.path.basename(right_images[0])}")
    print()
    
    # 创建标定器
    calibrator = StereoCalibrator(chessboard_size, square_size)
    
    # 处理每对图像
    successful_pairs = 0
    img_size = None
    
    for left_path, right_path in zip(left_images, right_images):
        img_left = cv2.imread(left_path)
        img_right = cv2.imread(right_path)
        
        if img_size is None:
            img_size = (img_left.shape[1], img_left.shape[0])
        
        print(f"处理: {os.path.basename(left_path)} 和 {os.path.basename(right_path)}")
        
        if calibrator.find_chessboard_corners(img_left, img_right, visualize):
            successful_pairs += 1
            print(f"  ✓ 成功找到角点 ({successful_pairs}/{len(left_images)})")
        else:
            print(f"  ✗ 未找到角点")
    
    cv2.destroyAllWindows()
    
    if successful_pairs < 10:
        print(f"\n警告: 只有 {successful_pairs} 对图像成功，建议至少10对")
    
    # 执行标定
    calibrator.calibrate_cameras(img_size)
    calibrator.stereo_rectify(img_size)
    
    # 保存标定结果
    calibrator.save_calibration(save_path)
    
    return calibrator

if __name__ == "__main__":
    # 示例用法
    calibrator = calibrate_from_images(
        left_images_path='data_scene/left_seq/*.png',
        right_images_path='data_scene/right_seq/*.png',
        chessboard_size=(11, 8),
        square_size=16,
        save_path='calibration.pkl',
        visualize=True
    )

    # calibrator.visualize_rectification(
    #     cv2.imread('data_scene/left_seq/000.png'),
    #     cv2.imread('data_scene/right_seq/000.png')
    # )