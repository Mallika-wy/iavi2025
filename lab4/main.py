"""
被动双视图立体视觉 - 主程序
完整的立体视觉处理流程
"""

import os
import argparse
import cv2

from stereo_calibration import StereoCalibrator, calibrate_from_images
from depth_estimation import DepthEstimator
from color_calibration import ColorCalibrator
from point_cloud import PointCloudGenerator


def calibration_workflow(args):
    """
    标定工作流程
    
    Args:
        args: 命令行参数
    """
    print("\n" + "="*70)
    print("立体相机标定流程")
    print("="*70)
    
    # 执行标定
    calibrator = calibrate_from_images(
        left_images_path=args.left_calib,
        right_images_path=args.right_calib,
        chessboard_size=tuple(args.chessboard_size),
        square_size=args.square_size,
        save_path=args.calib_file,
        visualize=args.visualize
    )
    
    print("\n✓ 标定完成！")
    return calibrator


def depth_reconstruction_workflow(args):
    """
    深度重建工作流程
    
    Args:
        args: 命令行参数
    """
    print("\n" + "="*70)
    print("深度重建流程")
    print("="*70)
    
    # 加载标定数据
    print("\n1. 加载标定数据...")
    calibrator = StereoCalibrator()
    calibrator.load_calibration(args.calib_file)
    
    # 读取图像
    print("\n2. 读取立体图像...")
    img_left = cv2.imread(args.left_image)
    img_right = cv2.imread(args.right_image)
    
    if img_left is None or img_right is None:
        print("错误: 无法读取图像文件")
        return
    
    print(f"  左图像尺寸: {img_left.shape}")
    print(f"  右图像尺寸: {img_right.shape}")
    
    # 立体校正
    print("\n3. 进行立体校正...")
    rect_left, rect_right = calibrator.rectify_images(img_left, img_right)
    
    # 保存校正后的图像
    os.makedirs(args.output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(args.output_dir, 'rectified_left.png'), rect_left)
    cv2.imwrite(os.path.join(args.output_dir, 'rectified_right.png'), rect_right)
    print("  ✓ 校正图像已保存")
    
    # 颜色校正
    if args.color_correction:
        print("\n4. 进行颜色校正...")
        color_calibrator = ColorCalibrator()
        # 保留校正前图像用于对比
        rect_right_before = rect_right.copy()
        # 生成校正后的右图（不要直接覆盖原始用于对比）
        rect_right_corrected = color_calibrator.simple_color_correction(rect_left, rect_right_before)
        # 确保尺寸一致
        if rect_right_before.shape != rect_right_corrected.shape:
            rect_right_corrected = cv2.resize(rect_right_corrected, (rect_right_before.shape[1], rect_right_before.shape[0]))
        # 保存校正后的右图
        cv2.imwrite(os.path.join(args.output_dir, 'rectified_right_color_corrected.png'), rect_right_corrected)
        # 生成并保存左右并排对比图（校正前 | 校正后）
        comparison = cv2.hconcat([rect_right_before, rect_right_corrected])
        cv2.imwrite(os.path.join(args.output_dir, 'rectified_right_color_comparison.png'), comparison)
        print("  ✓ 颜色校正完成（已保存校正前/后对比图）")
    
    # 计算视差图
    print("\n5. 计算视差图...")
    estimator = DepthEstimator(calibrator, method=args.method)
    
    # 配置匹配器参数
    estimator.create_stereo_matcher(
        block_size=args.block_size,
        num_disparities=args.num_disparities,
        uniqueness_ratio=args.uniqueness_ratio,
        speckle_window_size=args.speckle_window_size
    )
    
    # 计算视差
    disparity = estimator.compute_disparity(rect_left, rect_right)
    
    # 保存视差图
    disparity_vis = estimator.visualize_disparity(
        disparity,
        save_path=os.path.join(args.output_dir, 'disparity.png')
    )
    
    # 计算深度图
    print("\n6. 计算深度图...")
    depth_map = estimator.compute_depth(disparity)
    
    depth_vis = estimator.visualize_depth(
        depth_map,
        save_path=os.path.join(args.output_dir, 'depth.png'),
        max_depth=args.max_depth
    )
    
    # 生成点云
    print("\n7. 生成3D点云...")
    pcg = PointCloudGenerator(calibrator)
    points_3d, colors = pcg.generate_point_cloud(
        disparity,
        rect_left,
        min_disparity=args.min_disparity,
        max_depth=args.max_depth,
        downsample=args.downsample
    )
    
    # 过滤点云
    if args.filter_pointcloud:
        print("  过滤点云噪声...")
        points_3d, colors = pcg.filter_point_cloud(
            statistical_filter=True,
            voxel_size=args.voxel_size
        )
    
    # 保存PLY文件
    print("\n8. 保存PLY文件...")
    ply_path = os.path.join(args.output_dir, 'pointcloud.ply')
    pcg.save_ply(ply_path, include_cameras=True)

    print("\n" + "="*70)
    print("✓ 深度重建完成！")
    print(f"输出目录: {args.output_dir}")
    print("="*70)
    

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='被动双视图立体视觉系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  
  1. 立体标定:
     python main.py calibrate --left-calib "calib/left/*.jpg" --right-calib "calib/right/*.jpg"
  
  2. 深度重建:
     python main.py reconstruct --left-image left.jpg --right-image right.jpg
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='选择操作模式')
    
    # 标定命令
    calib_parser = subparsers.add_parser('calibrate', help='立体相机标定')
    calib_parser.add_argument('--left-calib', required=True, help='左相机标定图像路径模式')
    calib_parser.add_argument('--right-calib', required=True, help='右相机标定图像路径模式')
    calib_parser.add_argument('--chessboard-size', type=int, nargs=2, default=[9, 6],
                             help='棋盘格内角点数量 (宽 高)')
    calib_parser.add_argument('--square-size', type=float, default=1.0,
                             help='棋盘格方格大小')
    calib_parser.add_argument('--calib-file', default='calibration.pkl',
                             help='标定数据保存路径')
    calib_parser.add_argument('--visualize', action='store_true',
                             help='可视化角点检测')
    
    # 重建命令
    recon_parser = subparsers.add_parser('reconstruct', help='深度重建')
    recon_parser.add_argument('--left-image', required=True, help='左图像路径')
    recon_parser.add_argument('--right-image', required=True, help='右图像路径')
    recon_parser.add_argument('--calib-file', default='calibration.pkl',
                             help='标定数据文件路径')
    recon_parser.add_argument('--output-dir', default='output',
                             help='输出目录')
    recon_parser.add_argument('--method', default='SGBM',
                             choices=['BM', 'SGBM', 'SGBM3Way'],
                             help='立体匹配方法')
    recon_parser.add_argument('--block-size', type=int, default=5,
                             help='匹配块大小')
    recon_parser.add_argument('--num-disparities', type=int, default=128,
                             help='视差搜索范围')
    recon_parser.add_argument('--uniqueness-ratio', type=int, default=10,
                             help='唯一性比率')
    recon_parser.add_argument('--speckle-window-size', type=int, default=100,
                             help='斑点窗口大小')
    recon_parser.add_argument('--min-disparity', type=float, default=1.0,
                             help='最小有效视差')
    recon_parser.add_argument('--max-depth', type=float, default=10000,
                             help='最大深度值')
    recon_parser.add_argument('--downsample', type=int, default=1,
                             help='点云下采样因子')
    recon_parser.add_argument('--voxel-size', type=float, default=None,
                             help='体素下采样大小')
    recon_parser.add_argument('--color-correction', action='store_true',
                             help='执行颜色校正')
    recon_parser.add_argument('--filter-pointcloud', action='store_true',
                             help='过滤点云噪声')
    recon_parser.add_argument('--visualize', action='store_true',
                             help='可视化结果')

    
    args = parser.parse_args()
    
    if args.command == 'calibrate':
        calibration_workflow(args)
    elif args.command == 'reconstruct':
        depth_reconstruction_workflow(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
