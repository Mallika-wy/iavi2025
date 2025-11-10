# 实验四：被动双视图立体视觉

完整的立体视觉处理流程，包括立体标定、深度重建、颜色校正和3D点云生成。

## 项目结构

```
lab4/
├── main.py                      # 主程序入口
├── stereo_calibration.py        # 立体相机标定模块
├── depth_estimation.py          # 深度估计模块
├── color_calibration.py         # 颜色校正模块
├── point_cloud.py               # 点云生成模块
├── parameter_evaluation.py      # 参数评估模块
├── requirements.txt             # 依赖包列表
└── README.md                    # 本文件
```

## 功能特性

### 1. 立体相机标定
- ✅ 基于棋盘格的双目相机标定
- ✅ 支持多对标定图像
- ✅ 自动角点检测和细化
- ✅ 立体校正（Rectification）
- ✅ 标定结果保存和加载

### 2. 深度图计算
- ✅ 多种立体匹配算法（BM, SGBM, SGBM 3-Way）
- ✅ 稠密视差图计算
- ✅ 三角测量深度重建
- ✅ 视差图可视化

### 3. 颜色校正
- ✅ 辐射标定
- ✅ 多种颜色校正方法（线性、仿射、直方图匹配）
- ✅ 白平衡校正
- ✅ 伽马校正

### 4. 3D点云生成
- ✅ 彩色点云生成
- ✅ 统计滤波去噪
- ✅ 体素下采样
- ✅ PLY格式导出（包含相机位置）
- ✅ 法向量计算（可选）

### 5. 参数评估
- ✅ 块大小（Block Size）影响评估
- ✅ 视差范围（Num Disparities）影响评估
- ✅ 算法性能比较
- ✅ 平滑参数（P1, P2）优化
- ✅ 自动生成评估报告和图表

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- numpy >= 1.21.0
- opencv-python >= 4.5.0
- opencv-contrib-python >= 4.5.0
- matplotlib >= 3.4.0
- scipy >= 1.7.0
- plyfile >= 0.7.4

## 使用方法

### 步骤1: 准备标定图像

使用棋盘格拍摄多对（建议10对以上）左右相机的标定图像。图像应该：
- 覆盖视野的不同区域
- 包含不同的角度和距离
- 确保棋盘格清晰可见

目录结构示例：
```
calibration_images/
├── left/
│   ├── left_01.jpg
│   ├── left_02.jpg
│   └── ...
└── right/
    ├── right_01.jpg
    ├── right_02.jpg
    └── ...
```

### 步骤2: 执行立体标定

```bash
python main.py calibrate \
    --left-calib "calibration_images/left/*.jpg" \
    --right-calib "calibration_images/right/*.jpg" \
    --chessboard-size 9 6 \
    --square-size 25.0 \
    --calib-file calibration.pkl \
    --visualize
```

参数说明：
- `--left-calib`: 左相机标定图像路径（支持通配符）
- `--right-calib`: 右相机标定图像路径
- `--chessboard-size`: 棋盘格内角点数量（宽 高）
- `--square-size`: 方格大小（单位：mm）
- `--calib-file`: 标定数据保存路径
- `--visualize`: 可视化角点检测过程

### 步骤3: 深度重建

```bash
python main.py reconstruct \
    --left-image test_images/left.jpg \
    --right-image test_images/right.jpg \
    --calib-file calibration.pkl \
    --output-dir output \
    --method SGBM \
    --block-size 5 \
    --num-disparities 128 \
    --color-correction \
    --filter-pointcloud \
    --visualize
```

参数说明：
- `--left-image`: 左图像路径
- `--right-image`: 右图像路径
- `--calib-file`: 标定数据文件
- `--output-dir`: 输出目录
- `--method`: 匹配算法（BM, SGBM, SGBM3Way）
- `--block-size`: 匹配块大小（奇数，推荐3-11）
- `--num-disparities`: 视差搜索范围（16的倍数）
- `--color-correction`: 执行颜色校正
- `--filter-pointcloud`: 过滤点云噪声
- `--visualize`: 显示结果

输出文件：
- `rectified_left.png` - 校正后的左图像
- `rectified_right.png` - 校正后的右图像
- `disparity.png` - 视差图
- `depth.png` - 深度图
- `pointcloud.ply` - 3D点云文件
- `results_overview.png` - 结果总览图

### 步骤4: 参数评估（可选）

评估不同参数对深度图质量的影响：

```bash
python main.py evaluate \
    --left-image test_images/left.jpg \
    --right-image test_images/right.jpg \
    --calib-file calibration.pkl \
    --output-dir evaluation
```

输出：
- `evaluation_plots.png` - 参数影响可视化
- `evaluation_report.txt` - 详细评估报告

## 使用Python API

除了命令行工具，你也可以直接在Python代码中使用这些模块：

```python
from stereo_calibration import StereoCalibrator
from depth_estimation import DepthEstimator
from point_cloud import PointCloudGenerator
import cv2

# 1. 加载标定数据
calibrator = StereoCalibrator()
calibrator.load_calibration('calibration.pkl')

# 2. 读取图像
img_left = cv2.imread('left.jpg')
img_right = cv2.imread('right.jpg')

# 3. 立体校正
rect_left, rect_right = calibrator.rectify_images(img_left, img_right)

# 4. 计算视差图
estimator = DepthEstimator(calibrator, method='SGBM')
estimator.create_stereo_matcher(block_size=5, num_disparities=128)
disparity = estimator.compute_disparity(rect_left, rect_right, rectify=False)

# 5. 生成点云
pcg = PointCloudGenerator(calibrator)
points_3d, colors = pcg.generate_point_cloud(disparity, rect_left)

# 6. 保存PLY文件
pcg.save_ply('output.ply', include_cameras=True)
```

## 参数调优建议

### 块大小（Block Size）
- **小值（3-5）**：更多细节，但噪声较多
- **大值（9-15）**：更平滑，但细节丢失
- **推荐**：5-7

### 视差范围（Num Disparities）
- 必须是16的倍数
- 取决于场景深度和相机基线
- **推荐**：从64开始，根据场景调整到128或更大

### 立体匹配算法
- **BM（Block Matching）**：最快，但质量较低
- **SGBM**：质量好，速度适中（推荐）
- **SGBM 3-Way**：质量最好，速度较慢

### 平滑参数（P1, P2）
- P1：小视差变化的惩罚
- P2：大视差变化的惩罚
- P2 > P1（通常P2 = 4*P1）
- 增大P1和P2会使结果更平滑

## 常见问题

### Q1: 标定失败或精度低
- 确保使用足够多的标定图像（>10对）
- 检查棋盘格是否清晰且完全可见
- 确保标定图像覆盖视野的不同区域
- 验证棋盘格尺寸参数是否正确

### Q2: 视差图有很多噪声
- 增大块大小（block_size）
- 调整唯一性比率（uniqueness_ratio）
- 启用斑点滤波（speckle_window_size）
- 使用WLS滤波器后处理

### Q3: 点云质量差
- 检查立体标定质量
- 启用颜色校正（--color-correction）
- 启用点云过滤（--filter-pointcloud）
- 调整最大深度限制（--max-depth）

### Q4: 左右图像颜色不一致
- 使用颜色校正模块
- 确保两个相机的曝光设置一致
- 考虑进行辐射标定

### Q5: 内存不足
- 增大下采样因子（--downsample）
- 使用体素下采样（--voxel-size）
- 处理较小分辨率的图像

## 查看PLY文件

生成的PLY点云文件可以使用以下软件查看：

- **MeshLab** (免费): http://www.meshlab.net/
- **CloudCompare** (免费): https://www.cloudcompare.org/
- **Blender** (免费): https://www.blender.org/
- **Open3D Viewer** (Python): `pip install open3d`

使用Open3D查看：
```python
import open3d as o3d

# 读取PLY文件
pcd = o3d.io.read_point_cloud("output/pointcloud.ply")

# 可视化
o3d.visualization.draw_geometries([pcd])
```

## 实验报告建议

撰写实验报告时，建议包含以下内容：

1. **立体标定部分**
   - 标定图像数量和质量
   - 标定误差统计
   - 相机内参和外参
   - 基线距离

2. **深度重建部分**
   - 不同参数的实验结果对比
   - 视差图和深度图可视化
   - 点云质量评估

3. **参数影响分析**
   - 块大小对结果的影响
   - 视差范围对结果的影响
   - 不同算法的性能比较

4. **颜色校正**
   - 校正前后的颜色差异对比
   - Delta E颜色差异指标

5. **最终结果**
   - 3D点云可视化
   - 点云质量分析
   - 潜在的改进方向

## 理论背景

### 立体视觉原理

立体视觉通过两个不同视角的图像重建场景的3D结构，基本原理：

1. **三角测量**：通过两个相机看到同一点的视差，计算该点的深度
   ```
   深度 Z = (焦距 × 基线距离) / 视差
   ```

2. **对极几何**：描述两个视图之间的几何关系
   - 本质矩阵 E：描述相机之间的旋转和平移
   - 基础矩阵 F：考虑相机内参的版本

3. **立体校正**：将左右图像转换到同一平面，使对应点位于同一水平线上

### 立体匹配算法

- **局部方法（BM）**：基于滑动窗口的块匹配
- **全局方法（SGBM）**：半全局匹配，考虑相邻像素的平滑约束

### 颜色校正

解决双相机间的辐射差异：
- 线性变换
- 直方图匹配
- 辐射响应函数标定

## 参考资料

- OpenCV官方文档: https://docs.opencv.org/master/d9/d0c/group__calib3d.html
- Multiple View Geometry in Computer Vision (Hartley & Zisserman)
- Learning OpenCV 3 (Gary Bradski, Adrian Kaehler)

## 作者

课程：iavi2025 - Lab 4
截止日期：2025年10月25日

## 许可证

本项目仅供教学使用。
