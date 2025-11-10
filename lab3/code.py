import cv2
import numpy as np
import glob
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rc("font",family='DengXian') # 更改显示字体

checkerboard_size = (11, 7)  # 内角点数量
square_size = 0.015          # 单位：米

obj_points = []   # 3D点（世界坐标系）
img_points = []   # 2D点（图像坐标系）

# 生成世界坐标系中的棋盘格角点坐标 (Z=0)
objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), dtype=np.float32)
objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2) * square_size

images = glob.glob('left/*.png')
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 查找棋盘格角点
    ret, corners = cv2.findChessboardCorners(gray, checkerboard_size, None)

    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        obj_points.append(objp)
        img_points.append(corners_refined)

# 标定相机
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, gray.shape[::-1], None, None
)

# 计算反投影误差
total_error = 0
errors = []
for i in range(len(obj_points)):
    img_points_repro, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], K, dist)
    error = cv2.norm(img_points[i], img_points_repro, cv2.NORM_L2) / len(img_points_repro)
    total_error += error
    errors.append(error)

mean_error = total_error / len(obj_points)
print(f"内参矩阵 K:\n{K}")
print(f"畸变系数 dist:\n{dist}")
print(f"平均反投影误差: {mean_error:.4f} 像素")

# 可视化第一张图像的角点与重投影点
img = cv2.imread(images[0])
img_points_repro, _ = cv2.projectPoints(obj_points[0], rvecs[0], tvecs[0], K, dist)

plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.scatter(img_points[0][:,0,0], img_points[0][:,0,1], c='red', s=40, label='检测角点')
plt.scatter(img_points_repro[:,0,0], img_points_repro[:,0,1], c='cyan', s=40, marker='x', label='重投影点')
plt.legend()
plt.title("角点检测 vs 重投影")
plt.show()

# 绘制所有图像的反投影误差分布
plt.figure(figsize=(10, 4))
plt.bar(range(len(errors)), errors, color='skyblue')
plt.axhline(mean_error, color='r', linestyle='--', label=f'平均误差: {mean_error:.2f} 像素')
plt.xlabel("图像编号")
plt.ylabel("反投影误差 (像素)")
plt.title("反投影误差分布")
plt.legend()
plt.show() # type: ignore