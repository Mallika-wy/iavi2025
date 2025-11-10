import cv2
import numpy as np
import os
import json
from typing import Dict, Tuple, List

class StereoReconstruction:
    def __init__(self, calibration_file: str):
        """
        初始化立体重建类
        
        参数:
        - calibration_file: 立体标定结果文件
        """
        with open(calibration_file, 'r') as f:
            self.calib_data = json.load(f)
        
        # 加载标定参数
        self.camera_matrix_left = np.array(self.calib_data['camera_matrix_left'])
        self.camera_matrix_right = np.array(self.calib_data['camera_matrix_right'])
        self.dist_coeffs_left = np.array(self.calib_data['dist_coeffs_left'])
        self.dist_coeffs_right = np.array(self.calib_data['dist_coeffs_right'])
        self.R = np.array(self.calib_data['rotation_matrix'])
        self.T = np.array(self.calib_data['translation_vector'])
        self.P1 = np.array(self.calib_data['projection_matrix_left'])
        self.P2 = np.array(self.calib_data['projection_matrix_right'])
        self.Q = np.array(self.calib_data['disparity_to_depth_matrix'])
        
        print("立体标定参数加载完成")
        print(f"基线距离: {np.linalg.norm(self.T):.4f} 米")
        
    def stereo_matching(self, left_coords: np.ndarray, right_coords: np.ndarray,
                       left_confidence: np.ndarray, right_confidence: np.ndarray,
                       confidence_threshold: float = 0.1, 
                       disparity_tolerance: int = 2,
                       search_range: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        基于格雷码解码结果的立体匹配
        
        参数:
        - left_coords: 左相机像素的投影仪坐标 (H, W, 2)
        - right_coords: 右相机像素的投影仪坐标 (H, W, 2)
        - left_confidence: 左相机解码置信度
        - right_confidence: 右相机解码置信度
        - confidence_threshold: 置信度阈值
        - disparity_tolerance: 视差容差
        - search_range: 搜索范围
        
        返回:
        - disparity_map: 视差图
        - valid_mask: 有效点掩码
        """
        height, width = left_coords.shape[:2]
        disparity_map = np.zeros((height, width), dtype=np.float32)
        valid_mask = np.zeros((height, width), dtype=np.bool_)
        
        print("开始立体匹配...")
        print(f"图像尺寸: {width} x {height}")
        
        # 统计信息
        total_pixels = height * width
        processed_pixels = 0
        
        # 遍历左图像的每个像素
        for y in range(height):
            for x in range(width):
                processed_pixels += 1
                if processed_pixels % 100000 == 0:
                    print(f"处理进度: {processed_pixels}/{total_pixels} ({processed_pixels/total_pixels*100:.1f}%)")
                
                # 检查置信度
                if (left_confidence[y, x] < confidence_threshold or 
                    right_confidence[y, x] < confidence_threshold):
                    continue
                
                # 获取左像素对应的投影仪坐标
                proj_x_left = left_coords[y, x, 0]
                proj_y_left = left_coords[y, x, 1]
                
                # 跳过无效的投影仪坐标
                if proj_x_left < 0 or proj_x_left >= self.camera_matrix_left[0, 0] or \
                   proj_y_left < 0 or proj_y_left >= self.camera_matrix_left[1, 1]:
                    continue
                
                # 在右图像中寻找匹配点（同一行）
                best_match_x = -1
                best_distance = float('inf')
                
                # 计算搜索范围
                start_x = max(0, x - search_range)
                end_x = min(width, x + search_range)
                
                for x_right in range(start_x, end_x):
                    # 检查投影仪坐标是否匹配
                    proj_x_right = right_coords[y, x_right, 0]
                    proj_y_right = right_coords[y, x_right, 1]
                    
                    # 跳过无效的投影仪坐标
                    if proj_x_right < 0 or proj_x_right >= self.camera_matrix_right[0, 0] or \
                       proj_y_right < 0 or proj_y_right >= self.camera_matrix_right[1, 1]:
                        continue
                    
                    # 计算坐标差异
                    x_diff = abs(proj_x_left - proj_x_right)
                    y_diff = abs(proj_y_left - proj_y_right)
                    
                    if x_diff <= disparity_tolerance and y_diff <= disparity_tolerance:
                        distance = np.sqrt(x_diff**2 + y_diff**2)
                        if distance < best_distance:
                            best_distance = distance
                            best_match_x = x_right
                
                # 如果找到匹配点，计算视差
                if best_match_x != -1:
                    disparity = x - best_match_x  # 左图像x坐标 - 右图像x坐标
                    # 视差应该是正数（左图像中的点在右图像的左侧）
                    if disparity > 0:
                        disparity_map[y, x] = disparity
                        valid_mask[y, x] = True
        
        valid_count = np.sum(valid_mask)
        print(f"立体匹配完成，有效匹配点: {valid_count}/{total_pixels} ({valid_count/total_pixels*100:.2f}%)")
        
        return disparity_map, valid_mask
    
    def reconstruct_3d_points(self, disparity_map: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """
        使用视差图重建三维点云
        
        参数:
        - disparity_map: 视差图
        - valid_mask: 有效点掩码
        
        返回:
        - points_3d: 三维点云 (N, 3)
        """
        print("开始三维重建...")
        
        # 使用重投影矩阵 Q 将视差转换为三维坐标
        points_3d = cv2.reprojectImageTo3D(disparity_map, self.Q)
        
        # 提取有效点
        valid_points = points_3d[valid_mask]
        
        # 转换为正确的坐标系（OpenCV使用右手坐标系）
        # 通常需要调整坐标轴方向
        valid_points[:, 1] = -valid_points[:, 1]  # Y轴取反
        valid_points[:, 2] = -valid_points[:, 2]  # Z轴取反
        
        print(f"生成 {len(valid_points)} 个三维点")
        
        # 打印点云统计信息
        if len(valid_points) > 0:
            print(f"点云范围:")
            print(f"  X: [{valid_points[:, 0].min():.3f}, {valid_points[:, 0].max():.3f}]")
            print(f"  Y: [{valid_points[:, 1].min():.3f}, {valid_points[:, 1].max():.3f}]")
            print(f"  Z: [{valid_points[:, 2].min():.3f}, {valid_points[:, 2].max():.3f}]")
        
        return valid_points
    
    def reproject_to_3d_manual(self, left_coords: np.ndarray, right_coords: np.ndarray,
                              valid_mask: np.ndarray) -> np.ndarray:
        """
        手动三角测量方法重建三维点云（备选方法）
        """
        height, width = left_coords.shape[:2]
        points_3d = []
        
        print("使用手动三角测量方法...")
        
        for y in range(height):
            for x in range(width):
                if not valid_mask[y, x]:
                    continue
                
                # 获取左右相机的投影仪坐标
                x_left = left_coords[y, x, 0]
                x_right = right_coords[y, x, 0]
                
                # 计算视差
                disparity = x_left - x_right
                
                if disparity <= 0:
                    continue
                
                # 使用三角测量公式计算深度
                # Z = (f * B) / disparity
                # 其中 f 是焦距，B 是基线距离
                f = self.camera_matrix_left[0, 0]  # 假设fx ≈ fy
                B = np.linalg.norm(self.T)  # 基线距离
                
                Z = (f * B) / disparity
                X = (x - self.camera_matrix_left[0, 2]) * Z / f
                Y = (y - self.camera_matrix_left[1, 2]) * Z / f
                
                points_3d.append([X, -Y, -Z])  # 调整坐标系
        
        points_3d = np.array(points_3d)
        print(f"手动三角测量生成 {len(points_3d)} 个点")
        
        return points_3d
    
    def save_ply(self, points_3d: np.ndarray, colors: np.ndarray = None, 
                filename: str = "reconstruction.ply"):
        """
        保存点云为PLY文件
        
        参数:
        - points_3d: 三维点云 (N, 3)
        - colors: 点云颜色 (N, 3)，可选
        - filename: 输出文件名
        """
        print(f"保存点云到: {filename}")
        
        with open(filename, 'w') as f:
            # PLY文件头
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points_3d)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            if colors is not None:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
            f.write("end_header\n")
            
            # 写入点数据
            for i, point in enumerate(points_3d):
                if colors is not None and i < len(colors):
                    color = colors[i]
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                           f"{int(color[2])} {int(color[1])} {int(color[0])}\n")
                else:
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
        
        print(f"PLY文件保存完成，包含 {len(points_3d)} 个点")
    
    def filter_point_cloud(self, points_3d: np.ndarray, 
                          z_range: Tuple[float, float] = None,
                          x_range: Tuple[float, float] = None,
                          y_range: Tuple[float, float] = None,
                          outlier_std: float = 3.0) -> np.ndarray:
        """
        过滤点云，去除离群点和无效点
        
        参数:
        - points_3d: 原始点云
        - z_range: Z轴范围过滤
        - x_range: X轴范围过滤
        - y_range: Y轴范围过滤
        - outlier_std: 离群点标准差阈值
        
        返回:
        - filtered_points: 过滤后的点云
        """
        if len(points_3d) == 0:
            return points_3d
        
        print(f"原始点云: {len(points_3d)} 个点")
        
        # 如果没有提供范围，自动计算合理的范围
        if z_range is None:
            z_min, z_max = np.percentile(points_3d[:, 2], [1, 99])
            z_range = (max(0.1, z_min), min(5.0, z_max))
            print(f"自动计算Z轴范围: [{z_range[0]:.3f}, {z_range[1]:.3f}]")
        
        if x_range is None:
            x_min, x_max = np.percentile(points_3d[:, 0], [1, 99])
            x_range = (x_min, x_max)
            print(f"自动计算X轴范围: [{x_range[0]:.3f}, {x_range[1]:.3f}]")
        
        if y_range is None:
            y_min, y_max = np.percentile(points_3d[:, 1], [1, 99])
            y_range = (y_min, y_max)
            print(f"自动计算Y轴范围: [{y_range[0]:.3f}, {y_range[1]:.3f}]")
        
        # 坐标范围过滤
        z_filter = (points_3d[:, 2] >= z_range[0]) & (points_3d[:, 2] <= z_range[1])
        x_filter = (points_3d[:, 0] >= x_range[0]) & (points_3d[:, 0] <= x_range[1])
        y_filter = (points_3d[:, 1] >= y_range[0]) & (points_3d[:, 1] <= y_range[1])
        
        range_filter = z_filter & x_filter & y_filter
        filtered_points = points_3d[range_filter]
        
        print(f"坐标范围过滤后: {len(filtered_points)} 个点")
        
        # 统计过滤（去除离群点）
        if len(filtered_points) > 10:  # 确保有足够的点进行统计
            # 使用更稳健的离群点检测方法
            from scipy import stats
            z_scores = np.abs(stats.zscore(filtered_points, axis=0))
            outlier_filter = np.all(z_scores < outlier_std, axis=1)
            filtered_points = filtered_points[outlier_filter]
            
            print(f"离群点过滤后: {len(filtered_points)} 个点")
        
        return filtered_points
    
    def analyze_point_cloud(self, points_3d: np.ndarray):
        """
        分析点云统计信息
        """
        if len(points_3d) == 0:
            print("点云为空")
            return
        
        print("\n=== 点云分析 ===")
        print(f"总点数: {len(points_3d)}")
        
        # 基本统计
        print(f"坐标范围:")
        print(f"  X: [{points_3d[:, 0].min():.3f}, {points_3d[:, 0].max():.3f}]")
        print(f"  Y: [{points_3d[:, 1].min():.3f}, {points_3d[:, 1].max():.3f}]")
        print(f"  Z: [{points_3d[:, 2].min():.3f}, {points_3d[:, 2].max():.3f}]")
        
        # 百分位数
        print(f"Z轴百分位数:")
        percentiles = [1, 5, 25, 50, 75, 95, 99]
        for p in percentiles:
            value = np.percentile(points_3d[:, 2], p)
            print(f"  {p}%: {value:.3f}")
        
        # 点密度
        volume = (points_3d[:, 0].max() - points_3d[:, 0].min()) * \
                 (points_3d[:, 1].max() - points_3d[:, 1].min()) * \
                 (points_3d[:, 2].max() - points_3d[:, 2].min())
        if volume > 0:
            density = len(points_3d) / volume
            print(f"点密度: {density:.2f} 点/立方米")

def load_decoding_results(decoding_dir: str) -> Dict:
    """
    加载格雷码解码结果
    """
    print(f"从 {decoding_dir} 加载解码结果...")
    
    left_coords = np.load(os.path.join(decoding_dir, 'left_coords.npy'))
    right_coords = np.load(os.path.join(decoding_dir, 'right_coords.npy'))
    left_confidence = np.load(os.path.join(decoding_dir, 'left_confidence.npy'))
    right_confidence = np.load(os.path.join(decoding_dir, 'right_confidence.npy'))
    
    print(f"左相机坐标形状: {left_coords.shape}")
    print(f"右相机坐标形状: {right_coords.shape}")
    print(f"左相机置信度范围: [{left_confidence.min():.3f}, {left_confidence.max():.3f}]")
    print(f"右相机置信度范围: [{right_confidence.min():.3f}, {right_confidence.max():.3f}]")
    
    return {
        'left_coords': left_coords,
        'right_coords': right_coords,
        'left_confidence': left_confidence,
        'right_confidence': right_confidence
    }

def generate_colors_from_texture(texture_img: np.ndarray, coords: np.ndarray, 
                                valid_mask: np.ndarray) -> np.ndarray:
    """
    从纹理图像生成点云颜色
    
    参数:
    - texture_img: 纹理图像（如全白参考图像）
    - coords: 坐标图
    - valid_mask: 有效点掩码
    
    返回:
    - colors: 颜色数组 (N, 3)
    """
    height, width = valid_mask.shape
    colors = []
    
    print("生成点云颜色...")
    
    # 如果纹理图像是彩色的，转换为RGB
    if len(texture_img.shape) == 3:
        if texture_img.shape[2] == 3:
            texture_rgb = cv2.cvtColor(texture_img, cv2.COLOR_BGR2RGB)
        else:
            texture_rgb = cv2.cvtColor(texture_img, cv2.COLOR_BGRA2RGB)
    else:
        # 灰度图转换为RGB
        texture_rgb = cv2.cvtColor(texture_img, cv2.COLOR_GRAY2RGB)
    
    for y in range(height):
        for x in range(width):
            if valid_mask[y, x]:
                # 获取纹理图像中对应位置的颜色
                if y < texture_rgb.shape[0] and x < texture_rgb.shape[1]:
                    color = texture_rgb[y, x]
                    colors.append(color)
                else:
                    colors.append([128, 128, 128])  # 默认灰色
    
    colors = np.array(colors)
    print(f"生成 {len(colors)} 个颜色")
    return colors

def complete_reconstruction_pipeline():
    """
    完整的立体匹配与三维重建流程
    """
    # 配置参数
    CALIBRATION_FILE = "stereo_calibration.json"
    DECODING_RESULTS_DIR = "./decoding_results"
    OUTPUT_PLY_RAW = "reconstruction_raw.ply"
    OUTPUT_PLY_FILTERED = "reconstruction_filtered.ply"
    
    # 参考图像路径（用于获取颜色）
    REFERENCE_IMAGE_LEFT = "./captured_data/reference/left/reference_white.png"
    
    # 加载解码结果
    decoding_results = load_decoding_results(DECODING_RESULTS_DIR)
    
    # 初始化重建器
    reconstructor = StereoReconstruction(CALIBRATION_FILE)
    
    # 立体匹配 - 使用更宽松的参数
    disparity_map, valid_mask = reconstructor.stereo_matching(
        decoding_results['left_coords'],
        decoding_results['right_coords'],
        decoding_results['left_confidence'],
        decoding_results['right_confidence'],
        confidence_threshold=0.05,  # 降低置信度阈值
        disparity_tolerance=5,      # 增加视差容差
        search_range=150            # 增加搜索范围
    )
    
    # 保存视差图用于调试
    if np.any(valid_mask):
        disparity_visual = cv2.normalize(disparity_map, None, 0, 255, cv2.NORM_MINMAX)
        disparity_visual = disparity_visual.astype(np.uint8)
        cv2.imwrite("disparity_map.png", disparity_visual)
        print("视差图已保存为 disparity_map.png")
    
    # 三维重建
    points_3d = reconstructor.reconstruct_3d_points(disparity_map, valid_mask)
    
    # 如果重建失败，尝试备选方法
    if len(points_3d) == 0:
        print("主重建方法失败，尝试备选方法...")
        points_3d = reconstructor.reproject_to_3d_manual(
            decoding_results['left_coords'],
            decoding_results['right_coords'],
            valid_mask
        )
    
    # 分析原始点云
    reconstructor.analyze_point_cloud(points_3d)
    
    # 生成颜色（可选）
    colors = None
    if os.path.exists(REFERENCE_IMAGE_LEFT) and len(points_3d) > 0:
        texture_img = cv2.imread(REFERENCE_IMAGE_LEFT)
        if texture_img is not None:
            colors = generate_colors_from_texture(texture_img, 
                                                decoding_results['left_coords'],
                                                valid_mask)
            # 确保颜色数量与点数量匹配
            if len(colors) != len(points_3d):
                print(f"颜色数量 ({len(colors)}) 与点数量 ({len(points_3d)}) 不匹配，使用默认颜色")
                colors = None
    
    # 保存原始点云（不过滤）
    if len(points_3d) > 0:
        reconstructor.save_ply(points_3d, colors, OUTPUT_PLY_RAW)
        
        # 点云过滤 - 使用更宽松的参数
        filtered_points = reconstructor.filter_point_cloud(
            points_3d, 
            z_range=(0.05, 3.0),    # 更宽松的深度范围
            outlier_std=4.0         # 更宽松的离群点阈值
        )
        
        # 保存过滤后的点云
        if len(filtered_points) > 0:
            # 过滤颜色（如果需要）
            filtered_colors = None
            if colors is not None and len(colors) == len(points_3d):
                # 创建与原始点云相同的过滤掩码
                from scipy.spatial import cKDTree
                tree = cKDTree(points_3d)
                _, indices = tree.query(filtered_points, k=1)
                filtered_colors = colors[indices]
            
            reconstructor.save_ply(filtered_points, filtered_colors, OUTPUT_PLY_FILTERED)
        else:
            print("警告: 过滤后点云为空，请调整过滤参数")
    else:
        print("错误: 无法生成任何三维点")
    
    return points_3d, colors

def visualize_point_cloud(ply_file: str):
    """
    使用Open3D可视化点云（可选）
    """
    try:
        import open3d as o3d
        
        print(f"加载点云 {ply_file} 进行可视化...")
        pcd = o3d.io.read_point_cloud(ply_file)
        
        if len(pcd.points) == 0:
            print("点云为空，无法可视化")
            return
        
        print(f"可视化点云，点数: {len(pcd.points)}")
        
        # 设置点云颜色（如果没有颜色）
        if not pcd.has_colors():
            pcd.paint_uniform_color([0.5, 0.5, 0.5])
        
        # 可视化
        o3d.visualization.draw_geometries([pcd])
        
    except ImportError:
        print("Open3D未安装，无法可视化点云")
        print("可以通过 pip install open3d 安装")

if __name__ == "__main__":
    print("=== 结构光三维重建系统 ===")
    
    # 执行完整重建流程
    points_3d, colors = complete_reconstruction_pipeline()
    
    # 可视化点云（可选）
    if len(points_3d) > 0:
        visualize_choice = input("\n是否可视化点云？(y/n): ")
        if visualize_choice.lower() == 'y':
            if os.path.exists("reconstruction_filtered.ply"):
                visualize_point_cloud("reconstruction_filtered.ply")
            elif os.path.exists("reconstruction_raw.ply"):
                visualize_point_cloud("reconstruction_raw.ply")
    
    print("\n=== 重建完成 ===")
    print("生成的文件:")
    if os.path.exists("reconstruction_raw.ply"):
        print("  - reconstruction_raw.ply (原始点云)")
    if os.path.exists("reconstruction_filtered.ply"):
        print("  - reconstruction_filtered.ply (过滤后点云)")
    if os.path.exists("disparity_map.png"):
        print("  - disparity_map.png (视差图)")
    
    print("\n下一步建议:")
    if len(points_3d) == 0:
        print("1. 检查解码结果是否正确")
        print("2. 调整立体匹配参数（降低置信度阈值，增加搜索范围）")
        print("3. 验证标定参数是否正确")
    else:
        print("1. 使用MeshLab或CloudCompare查看PLY文件")
        print("2. 根据重建质量进一步调整参数")
        print("3. 考虑添加点云后处理（网格化、平滑等）")