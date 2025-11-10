import cv2
import numpy as np
import glob
import os
import random

import csv
from matplotlib import pyplot as plt
import matplotlib
matplotlib.rc("font",family='DengXian') # 更改显示字体

class CameraCalibration:
    def __init__(self, chessboard_size=(11, 7), square_size=0.025):
        """
        初始化相机标定类
        
        参数:
        chessboard_size: 棋盘格内角点数量 (width, height)
        square_size: 每个方格的实际尺寸（米）
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # 准备物体点 (0,0,0), (1,0,0), (2,0,0) ....,(8,5,0)
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size
        
        # 存储物体点和图像点
        self.objpoints = []  # 3D点在世界坐标系中
        self.imgpoints = []  # 2D点在图像平面中
        
        # 相机参数
        self.mtx = None      # 相机内参矩阵
        self.dist = None     # 畸变系数
        self.rvecs = None    # 旋转向量
        self.tvecs = None    # 平移向量
        
    def find_chessboard_corners(self, images_path):
        """
        在所有图像中查找棋盘格角点
        
        参数:
        images_path: 图像路径模式，如 'calibration_images/*.jpg'
        """
        # 支持传入路径模式字符串或文件列表
        if isinstance(images_path, (list, tuple)):
            images = list(images_path)
        else:
            images = glob.glob(images_path)
        print(f"找到 {len(images)} 张图像")
        
        successful_detections = 0
        
        for i, fname in enumerate(images):
            img = cv2.imread(fname)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 查找棋盘格角点
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
            
            if ret:
                successful_detections += 1
                
                # 亚像素级角点检测
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                
                self.objpoints.append(self.objp)
                self.imgpoints.append(corners_refined)
                
                # 可视化角点检测结果
                img_with_corners = cv2.drawChessboardCorners(img.copy(), self.chessboard_size, corners_refined, ret)
                
                # 保存带角点的图像
                output_dir = "output"
                os.makedirs(output_dir, exist_ok=True)
                cv2.imwrite(f"{output_dir}/corners_{i+1}.jpg", img_with_corners)
                
                print(f"图像 {i+1}: 成功检测到角点")
            else:
                print(f"图像 {i+1}: 未检测到角点")
        
        print(f"\n成功检测角点的图像数量: {successful_detections}/{len(images)}")
        return successful_detections
    
    def calibrate_camera(self, image_shape):
        """
        相机标定
        
        参数:
        image_shape: 图像尺寸 (height, width)
        """
        if len(self.objpoints) < 5:
            print("警告: 样本数量较少，建议使用至少10-20张图像以获得更好的标定效果")
        
        ret, self.mtx, self.dist, self.rvecs, self.tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, image_shape, None, None
        )
        
        # 计算重投影误差
        mean_error = self.calculate_reprojection_error()
        
        print("\n=== 相机标定结果 ===")
        print(f"标定状态: {'成功' if ret else '失败'}")
        print(f"重投影误差: {mean_error:.4f} 像素")
        print(f"\n内参矩阵:")
        print(self.mtx)
        print(f"\n畸变系数:")
        print(self.dist)
        
        return ret, mean_error
    
    def calculate_reprojection_error(self):
        """计算平均重投影误差"""
        total_error = 0
        for i in range(len(self.objpoints)):
            imgpoints2, _ = cv2.projectPoints(self.objpoints[i], self.rvecs[i], self.tvecs[i], self.mtx, self.dist)
            error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_error += error
        return total_error / len(self.objpoints)
    
    def undistort_image(self, img_path, output_path=None, comparison_path=None):
        """
        对畸变图像进行校正
        
        参数:
        img_path: 输入图像路径
        output_path: 输出图像路径
        comparison_path: 对比图保存路径（可选）。若不提供，则保存为 output/undistortion_comparison.jpg
        """
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        
        # 优化相机矩阵
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(self.mtx, self.dist, (w, h), 1, (w, h))
        
        # 方法1: 使用undistort
        dst = cv2.undistort(img, self.mtx, self.dist, None, newcameramtx)
        
        # 裁剪图像
        x, y, w, h = roi
        dst_cropped = dst[y:y+h, x:x+w]
        
        if output_path:
            cv2.imwrite(output_path, dst)
            cv2.imwrite(output_path.replace('.jpg', '_cropped.jpg'), dst_cropped)
        
        # 显示对比结果
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title('原始图像 (有畸变)')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(cv2.cvtColor(dst, cv2.COLOR_BGR2RGB))
        plt.title('校正后图像')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(cv2.cvtColor(dst_cropped, cv2.COLOR_BGR2RGB))
        plt.title('校正后并裁剪')
        plt.axis('off')
        
        plt.tight_layout()
        comp_path = comparison_path if comparison_path else 'output/undistortion_comparison.jpg'
        plt.savefig(comp_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return dst, dst_cropped
    
    def save_camera_and_chessboard_ply(self, output_path="camera_scene.ply"):
        """
        将相机中心和棋盘格保存为PLY文件
        
        参数:
        output_path: 输出PLY文件路径
        """
        # 统一坐标系：使用棋盘格所在的世界坐标（Z=0 平面）作为全局坐标
        # 仅绘制一张棋盘（世界坐标中的网格），并绘制每一帧的相机中心
        if self.rvecs is None or self.tvecs is None:
            print("未找到相机位姿，先进行相机标定后再导出PLY。")
            return

        vertices = []  # 顶点列表
        faces = []     # 面列表（使用三角形）

        # 1) 相机中心（红色）：C_w = -R^T t
        camera_centers = []
        for i in range(len(self.rvecs)):
            R, _ = cv2.Rodrigues(self.rvecs[i])
            Cw = (-R.T @ self.tvecs[i]).flatten()
            camera_centers.append(Cw)
            vertices.append([float(Cw[0]), float(Cw[1]), float(Cw[2])])

        # 2) 棋盘网格（蓝色）：使用单一世界坐标网格（Z=0）
        board_w, board_h = self.chessboard_size
        s = self.square_size
        board_start_index = len(vertices)  # 棋盘顶点起始索引
        for y in range(board_h):
            for x in range(board_w):
                vertices.append([x * s, y * s, 0.0])

        # 生成棋盘三角面（两个三角构成一个方格）
        for y in range(board_h - 1):
            for x in range(board_w - 1):
                v0 = board_start_index + y * board_w + x
                v1 = v0 + 1
                v2 = v0 + board_w
                v3 = v2 + 1
                # 三角形 (v0, v1, v2) 和 (v1, v3, v2)
                faces.append([3, v0, v1, v2])
                faces.append([3, v1, v3, v2])

        # 写入PLY文件（相机中心为红色，棋盘为蓝色）
        with open(output_path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(vertices)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_index\n")
            f.write("end_header\n")
            
            # 写入顶点颜色
            for i, v in enumerate(vertices):
                if i < len(camera_centers):
                    f.write(f"{v[0]} {v[1]} {v[2]} 255 0 0\n")  # 相机中心-红色
                else:
                    f.write(f"{v[0]} {v[1]} {v[2]} 0 0 255\n")    # 棋盘-蓝色

            # 写入面
            for face in faces:
                f.write(f"{face[0]} {' '.join(map(str, face[1:]))}\n")

        print(f"PLY文件已保存: {output_path}")
        print(f"包含 {len(vertices)} 个顶点和 {len(faces)} 个面（红：相机，蓝：棋盘）")
    
    def draw_coordinate_axes(self, img_path, output_path=None, axis_length=0.1):
        """
        在图像上绘制坐标轴
        
        参数:
        img_path: 输入图像路径
        output_path: 输出图像路径
        axis_length: 坐标轴长度（米）
        """
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 查找棋盘格角点
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        
        if ret:
            # 亚像素级角点检测
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
            
            # 使用PnP求解姿态
            ret, rvec, tvec = cv2.solvePnP(self.objp, corners_refined, self.mtx, self.dist)
            
            if ret:
                # 定义坐标轴点
                axis_points = np.float32([[0, 0, 0],           # 原点
                                         [axis_length, 0, 0],  # X轴
                                         [0, axis_length, 0],  # Y轴
                                         [0, 0, axis_length]]).reshape(-1, 3)  # Z轴
                
                # 投影坐标轴点到图像平面
                img_points, _ = cv2.projectPoints(axis_points, rvec, tvec, self.mtx, self.dist)
                img_points = img_points.reshape(-1, 2)
                
                # 绘制坐标轴
                origin = tuple(img_points[0].astype(int))
                x_axis = tuple(img_points[1].astype(int))
                y_axis = tuple(img_points[2].astype(int))
                z_axis = tuple(img_points[3].astype(int))
                
                # 绘制线条
                img_with_axes = img.copy()
                cv2.line(img_with_axes, origin, x_axis, (0, 0, 255), 5)  # X轴 - 红色
                cv2.line(img_with_axes, origin, y_axis, (0, 255, 0), 5)  # Y轴 - 绿色
                cv2.line(img_with_axes, origin, z_axis, (255, 0, 0), 5)  # Z轴 - 蓝色
                
                # 添加标签
                cv2.putText(img_with_axes, 'X', x_axis, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(img_with_axes, 'Y', y_axis, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img_with_axes, 'Z', z_axis, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(img_with_axes, 'O', origin, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # 显示结果
                plt.figure(figsize=(10, 8))
                plt.imshow(cv2.cvtColor(img_with_axes, cv2.COLOR_BGR2RGB))
                plt.title('带坐标轴的增强现实显示')
                plt.axis('off')
                
                if output_path:
                    cv2.imwrite(output_path, img_with_axes)
                    print(f"带坐标轴的图像已保存: {output_path}")
                
                plt.show()
                return img_with_axes
        
        print("未能在图像中找到棋盘格角点")
        return None

    def draw_cube_on_board(self, img_path, output_path=None, cube_size_squares=3):
        """
        在棋盘上叠加一个立方体的AR效果。

        参数:
        - img_path: 输入图像路径
        - output_path: 输出路径，默认 output/image_with_cube.jpg
        - cube_size_squares: 立方体边长（以棋盘格的个数计）
        """
        img = cv2.imread(img_path)
        if img is None:
            print(f"无法读取图像: {img_path}")
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        if not ret:
            print("未能在图像中找到棋盘格角点")
            return None

        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)

        # 使用PnP估计位姿
        ok, rvec, tvec = cv2.solvePnP(self.objp, corners_refined, self.mtx, self.dist)
        if not ok:
            print("PnP求解失败")
            return None

        s = self.square_size * float(cube_size_squares)
        # 在棋盘的原点处放置立方体，向 -Z 立起来
        pts_3d = np.float32([
            [0, 0, 0],      [s, 0, 0],      [s, s, 0],      [0, s, 0],      # 底面4点
            [0, 0, -s],     [s, 0, -s],     [s, s, -s],     [0, s, -s]       # 顶面4点
        ]).reshape(-1, 3)

        img_pts, _ = cv2.projectPoints(pts_3d, rvec, tvec, self.mtx, self.dist)
        img_pts = img_pts.reshape(-1, 2).astype(int)

        def line(a, b, color, thickness=3):
            cv2.line(img, tuple(img_pts[a]), tuple(img_pts[b]), color, thickness)

        # 连接边：底面(0-1-2-3-0)，顶面(4-5-6-7-4)，竖边(0-4,1-5,2-6,3-7)
        for a, b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
            line(a, b, (0, 255, 0))

        if output_path is None:
            output_path = 'output/image_with_cube.jpg'
        cv2.imwrite(output_path, img)

        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title('AR 立方体叠加')
        plt.axis('off')
        plt.show()
        print(f"带立方体的图像已保存: {output_path}")
        return img

def analyze_calibration_quality(objpoints, imgpoints, mtx, dist, rvecs, tvecs, output_path='output/reprojection_errors.jpg'):
    """分析标定质量"""
    print("\n=== 标定质量分析 ===")
    
    # 计算每张图像的重投影误差
    errors = []
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        errors.append(error)
    
    print(f"平均重投影误差: {np.mean(errors):.4f} 像素")
    print(f"最大重投影误差: {np.max(errors):.4f} 像素")
    print(f"最小重投影误差: {np.min(errors):.4f} 像素")
    print(f"误差标准差: {np.std(errors):.4f} 像素")
    
    # 绘制误差分布图
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(errors)), errors)
    plt.xlabel('图像编号')
    plt.ylabel('重投影误差 (像素)')
    plt.title('各图像重投影误差分布')
    plt.axhline(y=np.mean(errors), color='r', linestyle='-', label=f'平均误差: {np.mean(errors):.4f}像素')
    plt.legend()
    plt.grid(True, alpha=0.3)
    # 保存至指定路径
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()


def _calibrate_from_files(image_files, chessboard_size=(11, 7), square_size=0.025):
    """给定图片文件列表执行一次完整标定，返回(calibrator, ret, mean_error, detections, image_shape)。"""
    calibrator = CameraCalibration(chessboard_size=chessboard_size, square_size=square_size)
    detections = calibrator.find_chessboard_corners(image_files)
    if detections < 1:
        print("有效角点图像不足，跳过标定")
        return calibrator, False, np.inf, detections, None
    # 读取图像尺寸（使用第一张）
    sample_img = cv2.imread(image_files[0])
    image_shape = sample_img.shape[:2]
    ret, mean_error = calibrator.calibrate_camera(image_shape)
    return calibrator, ret, mean_error, detections, image_shape


def analyze_number_of_images_effect(image_glob, counts=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15], repeats=3, seed=42, label='set'):
    """
    分析不同图片数量对标定质量的影响。
    - image_glob: 图像路径模式
    - counts: 使用的图片数量列表（默认基于数据集大小生成）
    - repeats: 每个数量重复试验次数，随机抽样
    - seed: 随机种子
    - label: 数据集标签（用于文件名）
    输出：误差-数量曲线图（含误差条），以及CSV结果。
    """
    all_files = glob.glob(image_glob)
    if not all_files:
        print(f"未找到图像: {image_glob}")
        return
    max_n = len(all_files)
    random.seed(seed)

    rows = []
    stats = {n: [] for n in counts}
    for n in counts:
        for r in range(repeats):
            subset = random.sample(all_files, n) if n < max_n else list(all_files)
            cal, ret, mean_err, det, _ = _calibrate_from_files(subset)
            if not ret:
                print(f"n={n}, repeat={r}: 标定失败或数据不足")
            else:
                stats[n].append(mean_err)
            fx = cal.mtx[0, 0] if cal.mtx is not None else np.nan
            fy = cal.mtx[1, 1] if cal.mtx is not None else np.nan
            cx = cal.mtx[0, 2] if cal.mtx is not None else np.nan
            cy = cal.mtx[1, 2] if cal.mtx is not None else np.nan
            k = cal.dist.flatten().tolist() if cal.dist is not None else []
            row = {
                'count': n,
                'repeat': r,
                'detections': det,
                'mean_reproj_error': mean_err,
                'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            }
            # 仅保存前5个畸变系数
            for i in range(min(5, len(k))):
                row[f'k{i+1}'] = k[i]
            rows.append(row)

    # 保存CSV
    csv_path = os.path.join('output', f'num_images_analysis_{label}.csv')
    os.makedirs('output', exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"已保存数量分析CSV: {csv_path}")

    # 绘制误差-数量曲线
    means = []
    stds = []
    xs = []
    for n in counts:
        vals = [v for v in stats[n] if np.isfinite(v)]
        if len(vals) == 0:
            continue
        xs.append(n)
        means.append(np.mean(vals))
        stds.append(np.std(vals))

    if xs:
        plt.figure(figsize=(8, 5))
        plt.errorbar(xs, means, yerr=stds, fmt='-o', capsize=4)
        plt.xlabel('Number of Images')
        plt.ylabel('Mean Reprojection Error (pixels)')
        plt.title(f'Calibration Error vs. Image Count ({label})')
        plt.grid(True, alpha=0.3)
        out_path = os.path.join('output', f'num_images_vs_error_{label}.jpg')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"已保存误差曲线: {out_path}")


def analyze_near_vs_far(close_glob, far_glob):
    """分别使用近距离与远距离数据进行标定，并对比可视化。"""
    results = {}
    for label, pattern in [('close', close_glob), ('far', far_glob)]:
        files = glob.glob(pattern)
        if not files:
            print(f"未找到{label}图像: {pattern}")
            continue
        cal, ret, mean_err, det, img_shape = _calibrate_from_files(files)
        results[label] = {'ret': ret, 'mean_err': mean_err, 'detections': det, 'cal': cal, 'files': files}
        if ret:
            # 保存该数据集的误差分布图
            analyze_calibration_quality(cal.objpoints, cal.imgpoints, cal.mtx, cal.dist, cal.rvecs, cal.tvecs,
                                        output_path=os.path.join('output', f'reprojection_errors_{label}.jpg'))
            # 去畸变对比图
            cal.undistort_image(files[0], output_path=os.path.join('output', f'undistorted_{label}.jpg'),
                                comparison_path=os.path.join('output', f'undistortion_comparison_{label}.jpg'))

    # 对比柱状图：均值重投影误差
    labels = []
    values = []
    for k in ['close', 'far']:
        if k in results and results[k]['ret']:
            labels.append(k)
            values.append(results[k]['mean_err'])
    if labels:
        plt.figure(figsize=(6, 5))
        plt.bar(labels, values, color=['#1f77b4', '#ff7f0e'][:len(labels)])
        plt.ylabel('Mean Reprojection Error (pixels)')
        plt.title('Near vs Far Calibration Error')
        for i, v in enumerate(values):
            plt.text(i, v, f"{v:.3f}", ha='center', va='bottom')
        out_path = os.path.join('output', 'mean_error_close_vs_far.jpg')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"已保存近远对比图: {out_path}")

def analyze_different_angles(base_dir="Lab3_pictures/different_angle"):
    """对不同视角覆盖程度的数据集（less/medium/more）进行标定质量对比分析。

    输出：
    - 每个子集的重投影误差分布图：output/reprojection_errors_{subset}.jpg
    - 每个子集的去畸变示例与对比图：output/undistorted_{subset}.jpg、output/undistortion_comparison_{subset}.jpg
    - 三个子集的均值重投影误差对比柱状图：output/mean_error_different_angles.jpg
    - 汇总CSV：output/different_angles_analysis.csv（包含fx、fy、cx、cy与前5个畸变系数）
    """
    os.makedirs('output', exist_ok=True)
    subsets = ['less', 'medium', 'more']
    results = {}
    rows = []

    for subset in subsets:
        pattern = os.path.join(base_dir, subset, '*.bmp')
        files = glob.glob(pattern)
        if not files:
            print(f"未找到{subset}图像: {pattern}")
            continue

        cal, ret, mean_err, det, _ = _calibrate_from_files(files)
        results[subset] = {'ret': ret, 'mean_err': mean_err, 'detections': det, 'cal': cal, 'files': files}

        # 记录参数到CSV
        fx = cal.mtx[0, 0] if cal.mtx is not None else np.nan
        fy = cal.mtx[1, 1] if cal.mtx is not None else np.nan
        cx = cal.mtx[0, 2] if cal.mtx is not None else np.nan
        cy = cal.mtx[1, 2] if cal.mtx is not None else np.nan
        k = cal.dist.flatten().tolist() if cal.dist is not None else []
        row = {
            'subset': subset,
            'count_images': len(files),
            'detections': det,
            'mean_reproj_error': mean_err,
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
        }
        for i in range(min(5, len(k))):
            row[f'k{i+1}'] = k[i]
        rows.append(row)

        if ret:
            # 误差分布
            analyze_calibration_quality(cal.objpoints, cal.imgpoints, cal.mtx, cal.dist, cal.rvecs, cal.tvecs,
                                        output_path=os.path.join('output', f'reprojection_errors_{subset}.jpg'))
            # 去畸变示例
            cal.undistort_image(files[0],
                                output_path=os.path.join('output', f'undistorted_{subset}.jpg'),
                                comparison_path=os.path.join('output', f'undistortion_comparison_{subset}.jpg'))

    # 保存CSV
    if rows:
        csv_path = os.path.join('output', 'different_angles_analysis.csv')
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"已保存不同视角分析CSV: {csv_path}")

    # 对比柱状图：均值重投影误差
    labels, values = [], []
    for subset in subsets:
        if subset in results and results[subset]['ret']:
            labels.append(subset)
            values.append(results[subset]['mean_err'])
    if labels:
        plt.figure(figsize=(7, 5))
        colors = ['#1f77b4', '#2ca02c', '#ff7f0e'][:len(labels)]
        plt.bar(labels, values, color=colors)
        plt.ylabel('Mean Reprojection Error (pixels)')
        plt.title('Calibration Error vs. Angle Coverage (less/medium/more)')
        for i, v in enumerate(values):
            plt.text(i, v, f"{v:.3f}", ha='center', va='bottom')
        out_path = os.path.join('output', 'mean_error_different_angles.jpg')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"已保存不同视角误差对比图: {out_path}")

def main():
    # 创建输出目录
    os.makedirs("output", exist_ok=True)
    
    # 初始化相机标定
    calibrator = CameraCalibration(chessboard_size=(11, 7), square_size=0.025)
    
    # 步骤1: 查找棋盘格角点
    print("步骤1: 查找棋盘格角点...")
    successful_detections = calibrator.find_chessboard_corners("Lab3_pictures/close/*.bmp")
    
    if successful_detections < 5:
        print("错误: 检测到角点的图像数量不足，无法进行标定")
        return
    
    # 获取图像尺寸（使用与检测相同的数据集以避免尺寸不匹配）
    close_list = glob.glob("Lab3_pictures/close/*.bmp")
    sample_img = cv2.imread(close_list[0]) if close_list else None
    image_shape = sample_img.shape[:2]
    
    # 步骤2: 相机标定
    print("\n步骤2: 进行相机标定...")
    ret, mean_error = calibrator.calibrate_camera(image_shape)
    
    if not ret:
        print("相机标定失败")
        return
    
    # 分析标定质量
    analyze_calibration_quality(calibrator.objpoints, calibrator.imgpoints, 
                               calibrator.mtx, calibrator.dist, 
                               calibrator.rvecs, calibrator.tvecs)
    
    # 步骤3: 图像校正
    print("\n步骤3: 图像校正...")
    # 选择一张图像进行校正
    test_images = glob.glob("Lab3_pictures/far/*.bmp") or close_list
    if test_images:
        calibrator.undistort_image(test_images[0], "output/undistorted.jpg")
    
    # 步骤4: 保存PLY文件
    print("\n步骤4: 生成PLY文件...")
    calibrator.save_camera_and_chessboard_ply("output/camera_scene.ply")
    
    # 步骤5: 增强现实显示
    print("\n步骤5: 增强现实显示...")
    if test_images:
        calibrator.draw_coordinate_axes(test_images[0], "output/image_with_axes.jpg")
        calibrator.draw_cube_on_board(test_images[0], "output/image_with_cube.jpg", cube_size_squares=3)
    
    # 分析A: 不同图片数量对误差的影响（close）
    print("\n分析A: 图片数量对标定误差的影响 (close/far)...")
    analyze_number_of_images_effect("Lab3_pictures/close/*.bmp", label='close', repeats=3)
    analyze_number_of_images_effect("Lab3_pictures/far/*.bmp", label='far', repeats=3)

    # 分析B: 近距离 vs 远距离 的对比
    print("\n分析B: 近距离 vs 远距离 对比...")
    analyze_near_vs_far("Lab3_pictures/close/*.bmp", "Lab3_pictures/far/*.bmp")
    
    # 分析C: 不同视角覆盖程度的数据集对比
    print("\n分析C: 不同视角覆盖程度的数据集对比...")
    analyze_different_angles("Lab3_pictures/different_angle")

    print("\n=== 所有任务完成 ===")
    print("生成的文件:")
    print("- output/corners_*.jpg: 带角点检测的图像")
    print("- output/undistorted.jpg: 校正后的图像")
    print("- output/camera_scene.ply: 3D场景文件")
    print("- output/image_with_axes.jpg: 带坐标轴的图像")
    print("- output/reprojection_errors.jpg: 误差分析图")
    print("- output/reprojection_errors_close.jpg / _far.jpg: 各数据集误差分布")
    print("- output/undistortion_comparison_close.jpg / _far.jpg: 去畸变对比图")
    print("- output/num_images_vs_error_close.jpg / _far.jpg: 数量-误差曲线")
    print("- output/num_images_analysis_close.csv / _far.csv: 数量分析CSV")
    print("- output/mean_error_close_vs_far.jpg: 近远对比柱状图")

if __name__ == "__main__":
    analyze_number_of_images_effect("Lab3_pictures/close/*.bmp", label='close', repeats=3)