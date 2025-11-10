import numpy as np
import cv2
import glob
import os
import json
from datetime import datetime

def stereo_calibration(images_left_dir, images_right_dir, chessboard_size, square_size, output_file="stereo_calibration.json"):
    """
    立体相机标定程序
    
    参数:
    - images_left_dir: 左相机棋盘格图像目录
    - images_right_dir: 右相机棋盘格图像目录
    - chessboard_size: 棋盘格内角点数量 (rows, cols)
    - square_size: 棋盘格方格实际尺寸 (单位: 米)
    - output_file: 标定结果输出文件
    """
    
    # 终止条件
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    
    # 准备对象点 (0,0,0), (1,0,0), (2,0,0) ....,(chessboard_size[0]-1,chessboard_size[1]-1,0)
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp = objp * square_size
    
    # 存储所有图像的对象点和图像点
    objpoints = []  # 3D点
    imgpoints_left = []  # 左相机2D点
    imgpoints_right = []  # 右相机2D点
    
    # 获取左右图像文件列表
    left_images = sorted(glob.glob(os.path.join(images_left_dir, "*.png")))
    right_images = sorted(glob.glob(os.path.join(images_right_dir, "*.png")))
    
    print(f"找到左图像: {len(left_images)} 张")
    print(f"找到右图像: {len(right_images)} 张")
    
    # 确保图像数量匹配
    min_images = min(len(left_images), len(right_images))
    left_images = left_images[:min_images]
    right_images = right_images[:min_images]
    
    print(f"使用 {min_images} 对图像进行标定")
    
    successful_pairs = 0
    
    for i, (left_img_path, right_img_path) in enumerate(zip(left_images, right_images)):
        print(f"处理图像对 {i+1}/{min_images}: {os.path.basename(left_img_path)} 和 {os.path.basename(right_img_path)}")
        
        # 读取图像
        img_left = cv2.imread(left_img_path)
        img_right = cv2.imread(right_img_path)
        
        if img_left is None or img_right is None:
            print(f"  无法读取图像，跳过")
            continue
        
        gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
        
        # 查找棋盘格角点
        ret_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size, None)
        ret_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size, None)
        
        # 如果两个图像都找到了角点
        if ret_left and ret_right:
            # 精化角点位置
            corners_left_refined = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), criteria)
            corners_right_refined = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), criteria)
            
            # 添加到列表
            objpoints.append(objp)
            imgpoints_left.append(corners_left_refined)
            imgpoints_right.append(corners_right_refined)
            
            successful_pairs += 1
            
            # 可视化角点（可选）
            cv2.drawChessboardCorners(img_left, chessboard_size, corners_left_refined, ret_left)
            cv2.drawChessboardCorners(img_right, chessboard_size, corners_right_refined, ret_right)
            
            # 显示结果
            combined = np.hstack([img_left, img_right])
            combined = cv2.resize(combined, (1600, 600))
            cv2.putText(combined, f"Pair {i+1} - Corners Found", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Chessboard Corners', combined)
            cv2.waitKey(500)  # 显示0.5秒
            
            print(f"  ✓ 成功找到角点")
        else:
            print(f"  ✗ 未找到角点 - 左: {ret_left}, 右: {ret_right}")
    
    cv2.destroyAllWindows()
    
    print(f"\n成功处理 {successful_pairs} 对图像")
    
    if successful_pairs < 10:
        print("警告: 成功标定的图像对较少，建议采集更多棋盘格图像")
    
    if successful_pairs == 0:
        print("错误: 没有找到任何有效的棋盘格图像对")
        return False
    
    # 单目标定左右相机
    print("\n=== 开始左相机单目标定 ===")
    ret_left, camera_matrix_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
        objpoints, imgpoints_left, gray_left.shape[::-1], None, None)
    # 打印左相机单目标定的重投影误差
    print(f"左相机单目标定重投影误差: {ret_left:.6f}")
    
    print("\n=== 开始右相机单目标定 ===")
    # 修正变量名，避免覆盖左相机的 rvecs/tvecs
    ret_right, camera_matrix_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
        objpoints, imgpoints_right, gray_right.shape[::-1], None, None)
    # 打印右相机单目标定的重投影误差
    print(f"右相机单目标定重投影误差: {ret_right:.6f}")
    
    print("\n=== 开始立体标定 ===")
    # 立体标定
    flags = cv2.CALIB_FIX_INTRINSIC
    ret, camera_matrix_left, dist_left, camera_matrix_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_left, imgpoints_right,
        camera_matrix_left, dist_left,
        camera_matrix_right, dist_right,
        gray_left.shape[::-1], criteria=criteria, flags=flags)
    
    print(f"立体标定重投影误差: {ret}")
    
    # 立体校正
    print("\n=== 计算立体校正参数 ===")
    R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
        camera_matrix_left, dist_left,
        camera_matrix_right, dist_right,
        gray_left.shape[::-1], R, T)
    
    # 保存标定结果
    calibration_data = {
        'timestamp': datetime.now().isoformat(),
        'camera_matrix_left': camera_matrix_left.tolist(),
        'dist_coeffs_left': dist_left.tolist(),
        'camera_matrix_right': camera_matrix_right.tolist(),
        'dist_coeffs_right': dist_right.tolist(),
        'rotation_matrix': R.tolist(),
        'translation_vector': T.tolist(),
        'essential_matrix': E.tolist(),
        'fundamental_matrix': F.tolist(),
        'rectification_transform_left': R1.tolist(),
        'rectification_transform_right': R2.tolist(),
        'projection_matrix_left': P1.tolist(),
        'projection_matrix_right': P2.tolist(),
        'disparity_to_depth_matrix': Q.tolist(),
        'image_size': gray_left.shape[::-1],
        'successful_pairs': successful_pairs,
        'reprojection_error': ret
    }
    
    with open(output_file, 'w') as f:
        json.dump(calibration_data, f, indent=4)
    
    print(f"\n=== 标定完成 ===")
    print(f"标定结果已保存到: {output_file}")
    
    # 打印关键参数
    print(f"\n关键参数:")
    print(f"左相机内参矩阵:\n{camera_matrix_left}")
    print(f"右相机内参矩阵:\n{camera_matrix_right}")
    print(f"旋转矩阵 R:\n{R}")
    print(f"平移向量 T: {T.flatten()}")
    print(f"基线距离: {np.linalg.norm(T):.4f} 米")
    
    return True

def test_rectification(calibration_file, left_img_path, right_img_path):
    """
    测试立体校正效果
    """
    with open(calibration_file, 'r') as f:
        data = json.load(f)
    
    # 加载标定参数
    camera_matrix_left = np.array(data['camera_matrix_left'])
    dist_left = np.array(data['dist_coeffs_left'])
    camera_matrix_right = np.array(data['camera_matrix_right'])
    dist_right = np.array(data['dist_coeffs_right'])
    R1 = np.array(data['rectification_transform_left'])
    R2 = np.array(data['rectification_transform_right'])
    P1 = np.array(data['projection_matrix_left'])
    P2 = np.array(data['projection_matrix_right'])
    
    # 读取测试图像
    img_left = cv2.imread(left_img_path)
    img_right = cv2.imread(right_img_path)
    
    # 计算校正映射
    map1_left, map2_left = cv2.initUndistortRectifyMap(
        camera_matrix_left, dist_left, R1, P1, img_left.shape[:2][::-1], cv2.CV_16SC2)
    map1_right, map2_right = cv2.initUndistortRectifyMap(
        camera_matrix_right, dist_right, R2, P2, img_right.shape[:2][::-1], cv2.CV_16SC2)
    
    # 应用校正
    img_left_rect = cv2.remap(img_left, map1_left, map2_left, cv2.INTER_LINEAR)
    img_right_rect = cv2.remap(img_right, map1_right, map2_right, cv2.INTER_LINEAR)
    
    # 绘制水平线用于检查校正效果
    for i in range(0, img_left_rect.shape[0], 50):
        cv2.line(img_left_rect, (0, i), (img_left_rect.shape[1], i), (0, 255, 0), 1)
        cv2.line(img_right_rect, (0, i), (img_right_rect.shape[1], i), (0, 255, 0), 1)
    
    # 显示结果
    combined = np.hstack([img_left_rect, img_right_rect])
    combined = cv2.resize(combined, (1600, 600))
    cv2.imshow('Stereo Rectification Test', combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 配置参数 - 请根据实际情况修改
    LEFT_IMAGES_DIR = "./images/calibration/left/"      # 左相机棋盘格图像目录
    RIGHT_IMAGES_DIR = "./images/calibration/right/"    # 右相机棋盘格图像目录
    CHESSBOARD_SIZE = (11, 8)             # 棋盘格内角点数量 (行, 列)
    SQUARE_SIZE = 0.015               # 棋盘格方格尺寸 (米)
    OUTPUT_FILE = "stereo_calibration.json"
    
    # 执行立体标定
    success = stereo_calibration(
        LEFT_IMAGES_DIR, RIGHT_IMAGES_DIR, 
        CHESSBOARD_SIZE, SQUARE_SIZE, OUTPUT_FILE
    )
    
    if success:
        print("\n标定成功！")
        
        # 测试校正效果（可选）
        test_left = os.path.join(LEFT_IMAGES_DIR, "left_0000.png")
        test_right = os.path.join(RIGHT_IMAGES_DIR, "right_0000.png")
        if os.path.exists(test_left) and os.path.exists(test_right):
            print("进行立体校正测试...")
            test_rectification(OUTPUT_FILE, test_left, test_right)
    else:
        print("\n标定失败，请检查图像和参数设置")