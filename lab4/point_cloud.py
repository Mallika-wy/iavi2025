"""
3D点云生成和PLY文件导出模块
"""

import numpy as np
import cv2
from plyfile import PlyData, PlyElement


class PointCloudGenerator:
    """点云生成器"""
    
    def __init__(self, calibrator):
        """
        初始化点云生成器
        
        Args:
            calibrator: 立体标定器对象
        """
        self.calibrator = calibrator
        self.points_3d = None
        self.colors = None
        
    def generate_point_cloud(self, disparity, img_color, min_disparity=1.0, 
                            max_depth=10000, downsample=1):
        """
        从视差图生成彩色点云
        
        Args:
            disparity: 视差图
            img_color: 彩色图像 (BGR格式)
            min_disparity: 最小有效视差值
            max_depth: 最大深度值（过滤远处噪点）
            downsample: 下采样因子（减少点数）
            
        Returns:
            tuple: (points_3d, colors) - 3D点和颜色
        """
        # 重投影到3D空间
        points_3d = cv2.reprojectImageTo3D(disparity, self.calibrator.Q)
        
        # 创建掩码：有效视差的区域
        mask = disparity > min_disparity
        
        # 下采样
        if downsample > 1:
            mask = mask[::downsample, ::downsample]
            points_3d = points_3d[::downsample, ::downsample]
            img_color = img_color[::downsample, ::downsample]
        
        # 提取有效点
        self.points_3d = points_3d[mask]
        self.colors = img_color[mask]
        
        # 过滤深度异常值
        depth_mask = (self.points_3d[:, 2] > 0) & (self.points_3d[:, 2] < max_depth)
        self.points_3d = self.points_3d[depth_mask]
        self.colors = self.colors[depth_mask]
        
        # 检查是否有有效点
        if len(self.points_3d) == 0:
            print("⚠️ 警告: 没有生成有效的3D点！")
            print("  可能原因：")
            print("  1. 视差图质量不好（视差值太小或全为0）")
            print("  2. min_disparity 参数设置过高")
            print("  3. max_depth 参数设置过小")
            print("  4. 图像区域没有有效的深度信息")
            print(f"\n  当前参数: min_disparity={min_disparity}, max_depth={max_depth}")
            print(f"  视差范围: min={disparity.min():.2f}, max={disparity.max():.2f}")
            return self.points_3d, self.colors
        
        # 转换颜色从BGR到RGB
        self.colors = cv2.cvtColor(self.colors.reshape(1, -1, 3), 
                                   cv2.COLOR_BGR2RGB).reshape(-1, 3)
        
        print(f"生成了 {len(self.points_3d)} 个3D点")
        
        return self.points_3d, self.colors
    
    def filter_point_cloud(self, statistical_filter=True, voxel_size=None):
        """
        过滤点云噪声
        
        Args:
            statistical_filter: 是否使用统计滤波器
            voxel_size: 体素下采样大小（None表示不下采样）
            
        Returns:
            tuple: (filtered_points, filtered_colors)
        """
        if self.points_3d is None:
            raise ValueError("请先生成点云")
        
        points = self.points_3d.copy()
        colors = self.colors.copy()
        
        # 统计滤波：移除离群点
        if statistical_filter:
            print("应用统计滤波...")
            from scipy.spatial import cKDTree
            
            # 构建KD树
            tree = cKDTree(points)
            
            # 计算每个点到最近邻的平均距离
            k = min(20, len(points) - 1)
            distances, _ = tree.query(points, k=k+1)
            mean_distances = np.mean(distances[:, 1:], axis=1)  # 排除自身
            
            # 过滤：保留距离小于均值+2*标准差的点
            threshold = np.mean(mean_distances) + 2 * np.std(mean_distances)
            mask = mean_distances < threshold
            
            points = points[mask]
            colors = colors[mask]
            
            print(f"  统计滤波后剩余 {len(points)} 个点")
        
        # 体素下采样
        if voxel_size is not None:
            print(f"应用体素下采样 (voxel_size={voxel_size})...")
            points, colors = self._voxel_downsample(points, colors, voxel_size)
            print(f"  体素下采样后剩余 {len(points)} 个点")
        
        self.points_3d = points
        self.colors = colors
        
        return points, colors
    
    def _voxel_downsample(self, points, colors, voxel_size):
        """
        体素下采样
        
        Args:
            points: 点坐标
            colors: 点颜色
            voxel_size: 体素大小
            
        Returns:
            tuple: (downsampled_points, downsampled_colors)
        """
        # 计算体素索引
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        
        # 使用字典去重
        voxel_dict = {}
        for i, idx in enumerate(voxel_indices):
            key = tuple(idx)
            if key not in voxel_dict:
                voxel_dict[key] = {'points': [], 'colors': []}
            voxel_dict[key]['points'].append(points[i])
            voxel_dict[key]['colors'].append(colors[i])
        
        # 计算每个体素的平均值
        downsampled_points = []
        downsampled_colors = []
        
        for voxel_data in voxel_dict.values():
            downsampled_points.append(np.mean(voxel_data['points'], axis=0))
            downsampled_colors.append(np.mean(voxel_data['colors'], axis=0))
        
        return np.array(downsampled_points), np.array(downsampled_colors, dtype=np.uint8)
    
    def save_ply(self, filename, include_cameras=True):
        """
        保存点云为PLY格式
        
        Args:
            filename: 输出文件名
            include_cameras: 是否包含相机位置
        """
        if self.points_3d is None or self.colors is None:
            raise ValueError("请先生成点云")
        
        print(f"保存点云到 {filename}...")
        
        # 准备顶点数据
        vertices = np.zeros(
            len(self.points_3d),
            dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        )
        
        vertices['x'] = self.points_3d[:, 0]
        vertices['y'] = self.points_3d[:, 1]
        vertices['z'] = self.points_3d[:, 2]
        vertices['red'] = self.colors[:, 0]
        vertices['green'] = self.colors[:, 1]
        vertices['blue'] = self.colors[:, 2]
        
        # 创建PLY元素
        vertex_element = PlyElement.describe(vertices, 'vertex')
        
        elements = [vertex_element]
        
        # 添加相机位置
        if include_cameras:
            camera_vertices = self._get_camera_vertices()
            camera_element = PlyElement.describe(camera_vertices, 'camera')
            elements.append(camera_element)
        
        # 写入文件
        PlyData(elements, text=False).write(filename)
        
        print(f"✓ PLY文件已保存: {filename}")
        print(f"  - 点数: {len(self.points_3d)}")
        if include_cameras:
            print(f"  - 包含相机位置")
    
    def _get_camera_vertices(self):
        """
        获取相机位置顶点
        
        Returns:
            numpy.ndarray: 相机顶点数据
        """
        # 左相机在原点
        left_camera = np.array([0, 0, 0])
        
        # 右相机位置由R和T决定
        # T是左相机坐标系下右相机的位置
        right_camera = -self.calibrator.R.T @ self.calibrator.T.flatten()
        
        cameras = np.zeros(
            2,
            dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        )
        
        cameras[0] = (left_camera[0], left_camera[1], left_camera[2], 255, 0, 0)  # 红色
        cameras[1] = (right_camera[0], right_camera[1], right_camera[2], 0, 0, 255)  # 蓝色
        
        return cameras
    
    def save_ply_with_normals(self, filename, compute_normals=True):
        """
        保存带法向量的PLY文件
        
        Args:
            filename: 输出文件名
            compute_normals: 是否计算法向量
        """
        if self.points_3d is None:
            raise ValueError("请先生成点云")
        
        if compute_normals:
            normals = self._estimate_normals()
        else:
            normals = np.zeros_like(self.points_3d)
        
        # 准备顶点数据
        vertices = np.zeros(
            len(self.points_3d),
            dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                   ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                   ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        )
        
        vertices['x'] = self.points_3d[:, 0]
        vertices['y'] = self.points_3d[:, 1]
        vertices['z'] = self.points_3d[:, 2]
        vertices['nx'] = normals[:, 0]
        vertices['ny'] = normals[:, 1]
        vertices['nz'] = normals[:, 2]
        vertices['red'] = self.colors[:, 0]
        vertices['green'] = self.colors[:, 1]
        vertices['blue'] = self.colors[:, 2]
        
        # 创建并保存PLY
        vertex_element = PlyElement.describe(vertices, 'vertex')
        PlyData([vertex_element], text=False).write(filename)
        
        print(f"✓ 带法向量的PLY文件已保存: {filename}")
    
    def _estimate_normals(self, k=30):
        """
        估计点云法向量
        
        Args:
            k: 用于法向量估计的邻近点数
            
        Returns:
            numpy.ndarray: 法向量
        """
        print("计算点云法向量...")
        from scipy.spatial import cKDTree
        
        # 构建KD树
        tree = cKDTree(self.points_3d)
        
        normals = np.zeros_like(self.points_3d)
        
        # 对每个点计算法向量
        for i in range(len(self.points_3d)):
            # 找到k个最近邻
            _, indices = tree.query(self.points_3d[i], k=min(k, len(self.points_3d)))
            neighbors = self.points_3d[indices]
            
            # 使用PCA计算法向量
            centered = neighbors - np.mean(neighbors, axis=0)
            cov = np.cov(centered.T)
            eigenvalues, eigenvectors = np.linalg.eig(cov)
            
            # 最小特征值对应的特征向量就是法向量
            normal = eigenvectors[:, np.argmin(eigenvalues)]
            normals[i] = normal
        
        print("法向量计算完成")
        
        return normals

