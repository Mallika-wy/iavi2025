"""
辐射标定和颜色校正模块
解决两个相机视图之间的颜色不一致问题
"""

import numpy as np
import cv2
from scipy.optimize import least_squares


class ColorCalibrator:
    """颜色校正器"""
    
    def __init__(self):
        """初始化颜色校正器"""
        self.transform_matrix = None
        self.response_curves = None
        
    def estimate_color_transform(self, img_left, img_right, method='linear'):
        """
        估计颜色转换矩阵
        
        Args:
            img_left: 左图像（参考图像）
            img_right: 右图像（需要校正的图像）
            method: 转换方法 ('linear', 'affine', 'polynomial')
            
        Returns:
            numpy.ndarray: 转换矩阵或参数
        """
        # 将图像展平为像素列表
        left_pixels = img_left.reshape(-1, 3).astype(np.float32)
        right_pixels = img_right.reshape(-1, 3).astype(np.float32)
        
        if method == 'linear':
            # 线性颜色转换：right_corrected = right * M
            # 对每个通道分别计算
            M = np.zeros((3, 3))
            for i in range(3):
                # 最小二乘法求解
                M[i, i] = np.sum(left_pixels[:, i] * right_pixels[:, i]) / \
                          np.sum(right_pixels[:, i] ** 2)
            
            self.transform_matrix = M
            
        elif method == 'histogram_matching':
            # 直方图匹配
            self.transform_matrix = self._compute_histogram_matching(
                img_left, img_right
            )
        
        return self.transform_matrix
    
    def apply_color_correction(self, img_right, method='linear'):
        """
        应用颜色校正
        
        Args:
            img_right: 需要校正的右图像
            method: 使用的方法
            
        Returns:
            numpy.ndarray: 校正后的图像
        """
        if self.transform_matrix is None:
            raise ValueError("请先调用 estimate_color_transform")
        
        if method == 'linear':
            # 应用线性变换
            img_corrected = img_right.astype(np.float32)
            for i in range(3):
                img_corrected[:, :, i] *= self.transform_matrix[i, i]
            
            img_corrected = np.clip(img_corrected, 0, 255).astype(np.uint8)
            
        elif method == 'affine':
            # 应用仿射变换
            img_corrected = img_right.astype(np.float32)
            pixels = img_corrected.reshape(-1, 3)
            
            for i in range(3):
                pixels[:, i] = self.transform_matrix[i].predict(pixels[:, [i]]).flatten()
            
            img_corrected = pixels.reshape(img_right.shape)
            img_corrected = np.clip(img_corrected, 0, 255).astype(np.uint8)
            
        elif method == 'histogram_matching':
            img_corrected = self._apply_histogram_matching(
                img_right, self.transform_matrix
            )
        
        return img_corrected
    
    def _compute_histogram_matching(self, img_source, img_target):
        """
        计算直方图匹配的查找表
        
        Args:
            img_source: 源图像（参考）
            img_target: 目标图像
            
        Returns:
            list: 每个通道的查找表
        """
        luts = []
        
        for i in range(3):
            # 计算累积直方图
            source_hist, _ = np.histogram(img_source[:, :, i].flatten(), 
                                          bins=256, range=(0, 256))
            target_hist, _ = np.histogram(img_target[:, :, i].flatten(), 
                                          bins=256, range=(0, 256))
            
            source_cdf = source_hist.cumsum()
            target_cdf = target_hist.cumsum()
            
            # 归一化
            source_cdf = source_cdf / source_cdf[-1]
            target_cdf = target_cdf / target_cdf[-1]
            
            # 构建查找表
            lut = np.zeros(256, dtype=np.uint8)
            for j in range(256):
                idx = np.searchsorted(target_cdf, source_cdf[j])
                lut[j] = min(idx, 255)
            
            luts.append(lut)
        
        return luts
    
    def _apply_histogram_matching(self, img, luts):
        """
        应用直方图匹配
        
        Args:
            img: 输入图像
            luts: 查找表列表
            
        Returns:
            numpy.ndarray: 校正后的图像
        """
        img_corrected = img.copy()
        for i in range(3):
            img_corrected[:, :, i] = cv2.LUT(img[:, :, i], luts[i])
        
        return img_corrected
    
    def simple_color_correction(self, img_left, img_right):
        """
        简单的颜色校正方法
        使用通道均值和标准差进行校正
        
        Args:
            img_left: 左图像（参考）
            img_right: 右图像
            
        Returns:
            numpy.ndarray: 校正后的右图像
        """
        img_corrected = img_right.astype(np.float32)
        
        for i in range(3):
            # 计算均值和标准差
            left_mean = np.mean(img_left[:, :, i])
            left_std = np.std(img_left[:, :, i])
            right_mean = np.mean(img_right[:, :, i])
            right_std = np.std(img_right[:, :, i])
            
            # 标准化并重新缩放
            img_corrected[:, :, i] = (img_corrected[:, :, i] - right_mean) / right_std
            img_corrected[:, :, i] = img_corrected[:, :, i] * left_std + left_mean
        
        img_corrected = np.clip(img_corrected, 0, 255).astype(np.uint8)
        
        return img_corrected
