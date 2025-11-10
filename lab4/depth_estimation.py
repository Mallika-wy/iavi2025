import numpy as np
import cv2


class DepthEstimator:
    """深度估计器"""
    
    def __init__(self, calibrator, method='SGBM'):
        """
        初始化深度估计器
        
        Args:
            calibrator: 立体标定器对象
            method: 匹配方法 ('BM', 'SGBM', 'SGBM3Way')
        """
        self.calibrator = calibrator
        self.method = method
        self.stereo_matcher = None
        self.disparity = None
        self.depth_map = None
        
    def create_stereo_matcher(self, **params):
        """
        创建立体匹配器
        
        Args:
            **params: 匹配器参数
                - min_disparity: 最小视差值
                - num_disparities: 视差搜索范围（必须是16的倍数）
                - block_size: 匹配块大小（奇数，通常为3-11）
                - uniqueness_ratio: 唯一性比率（5-15）
                - speckle_window_size: 斑点窗口大小（50-200）
                - speckle_range: 斑点范围（1-2）
                - disp12_max_diff: 左右一致性检查（1或-1）
                - P1: 视差平滑参数1
                - P2: 视差平滑参数2
        """
        # 默认参数
        min_disparity = params.get('min_disparity', 0)
        num_disparities = params.get('num_disparities', 128)  # 必须是16的倍数
        block_size = params.get('block_size', 5)  # 奇数
        uniqueness_ratio = params.get('uniqueness_ratio', 10)
        speckle_window_size = params.get('speckle_window_size', 100)
        speckle_range = params.get('speckle_range', 2)
        disp12_max_diff = params.get('disp12_max_diff', 1)
        
        if self.method == 'BM':
            # 块匹配算法（快速但质量较低）
            self.stereo_matcher = cv2.StereoBM_create(
                numDisparities=num_disparities,
                blockSize=block_size
            )
            self.stereo_matcher.setMinDisparity(min_disparity)
            self.stereo_matcher.setUniquenessRatio(uniqueness_ratio)
            self.stereo_matcher.setSpeckleWindowSize(speckle_window_size)
            self.stereo_matcher.setSpeckleRange(speckle_range)
            self.stereo_matcher.setDisp12MaxDiff(disp12_max_diff)
            
        elif self.method == 'SGBM' or self.method == 'SGBM3Way':
            # 半全局块匹配（质量更好）
            P1 = params.get('P1', 8 * 3 * block_size ** 2)
            P2 = params.get('P2', 32 * 3 * block_size ** 2)
            
            if self.method == 'SGBM':
                mode = cv2.STEREO_SGBM_MODE_SGBM
            else:  # SGBM3Way
                mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY
            
            self.stereo_matcher = cv2.StereoSGBM_create(
                minDisparity=min_disparity,
                numDisparities=num_disparities,
                blockSize=block_size,
                P1=P1,
                P2=P2,
                disp12MaxDiff=disp12_max_diff,
                uniquenessRatio=uniqueness_ratio,
                speckleWindowSize=speckle_window_size,
                speckleRange=speckle_range,
                mode=mode
            )
        
        print(f"创建了 {self.method} 立体匹配器")
        print(f"  - 视差范围: {min_disparity} to {min_disparity + num_disparities}")
        print(f"  - 块大小: {block_size}x{block_size}")
        
        return self.stereo_matcher
    
    def compute_disparity(self, img_left, img_right):
        """
        计算视差图
        
        Args:
            img_left: 左图像
            img_right: 右图像

        Returns:
            numpy.ndarray: 视差图
        """
        if self.stereo_matcher is None:
            self.create_stereo_matcher()
        
        # 转换为灰度图（如果需要）
        if len(img_left.shape) == 3:
            gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
        else:
            gray_left = img_left
            gray_right = img_right
        
        # 计算视差
        self.disparity = self.stereo_matcher.compute(gray_left, gray_right)
        
        # 转换为浮点数并归一化
        self.disparity = self.disparity.astype(np.float32) / 16.0
        
        return self.disparity
    
    def compute_depth(self, disparity=None, Q=None):
        """
        从视差图计算深度图
        
        Args:
            disparity: 视差图（如果为None，使用之前计算的视差）
            Q: 重投影矩阵（如果为None，使用标定器中的Q矩阵）
            
        Returns:
            numpy.ndarray: 深度图
        """
        if disparity is None:
            disparity = self.disparity
        
        if Q is None:
            Q = self.calibrator.Q
        
        # 使用重投影矩阵计算3D坐标
        points_3d = cv2.reprojectImageTo3D(disparity, Q)
        
        # 提取深度（Z坐标）
        self.depth_map = points_3d[:, :, 2]
        
        # 处理无效深度
        self.depth_map[self.depth_map < 0] = 0
        self.depth_map[np.isinf(self.depth_map)] = 0
        self.depth_map[np.isnan(self.depth_map)] = 0
        
        return self.depth_map
    
    def filter_disparity(self, disparity=None):
        """
        使用WLS滤波器对视差图进行后处理
        
        Args:
            disparity: 视差图
            
        Returns:
            numpy.ndarray: 滤波后的视差图
        """
        if disparity is None:
            disparity = self.disparity
        
        # 创建右视图匹配器（用于一致性检查）
        right_matcher = cv2.ximgproc.createRightMatcher(self.stereo_matcher)
        
        # WLS滤波器
        wls_filter = cv2.ximgproc.createDisparityWLSFilter(self.stereo_matcher)
        wls_filter.setLambda(8000)
        wls_filter.setSigmaColor(1.5)
        
        # 应用滤波
        filtered_disparity = wls_filter.filter(disparity, None)
        
        return filtered_disparity
    
    def visualize_disparity(self, disparity=None, save_path=None):
        """
        可视化视差图
        
        Args:
            disparity: 视差图
            save_path: 保存路径
            
        Returns:
            numpy.ndarray: 可视化图像
        """
        if disparity is None:
            disparity = self.disparity
        
        # 归一化到0-255
        disparity_vis = cv2.normalize(
            disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
        )
        
        # 应用颜色映射
        disparity_color = cv2.applyColorMap(disparity_vis, cv2.COLORMAP_JET)
        
        if save_path:
            cv2.imwrite(save_path, disparity_color)
            print(f"视差图已保存到: {save_path}")
        
        return disparity_color
    
    def visualize_depth(self, depth_map=None, save_path=None, max_depth=None):
        """
        可视化深度图
        
        Args:
            depth_map: 深度图
            save_path: 保存路径
            max_depth: 最大深度值（用于归一化）
            
        Returns:
            numpy.ndarray: 可视化图像
        """
        if depth_map is None:
            depth_map = self.depth_map
        
        # 处理深度图
        depth_vis = depth_map.copy()
        
        if max_depth is not None:
            depth_vis[depth_vis > max_depth] = max_depth
        
        # 归一化到0-255
        depth_vis = cv2.normalize(
            depth_vis, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
        )
        
        # 应用颜色映射
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
        
        if save_path:
            cv2.imwrite(save_path, depth_color)
            print(f"深度图已保存到: {save_path}")
        
        return depth_color
