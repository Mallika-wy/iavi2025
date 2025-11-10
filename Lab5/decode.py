import cv2
import numpy as np
import os
import glob
from typing import Tuple, List, Dict

class GrayCodeDecoder:
    def __init__(self, projector_width=1920, projector_height=1080):
        self.projector_width = projector_width
        self.projector_height = projector_height
        self.bits_horizontal = int(np.ceil(np.log2(projector_width)))
        self.bits_vertical = int(np.ceil(np.log2(projector_height)))
        
    def load_captured_images(self, pattern_type: str, camera_side: str, base_dir: str) -> List[np.ndarray]:
        """
        加载采集的格雷码图案图像
        
        参数:
        - pattern_type: 'horizontal' 或 'vertical'
        - camera_side: 'left' 或 'right'
        - base_dir: 采集图像的基础目录
        """
        pattern_dir = os.path.join(base_dir, f"graycode_{pattern_type}", camera_side)
        if not os.path.exists(pattern_dir):
            raise FileNotFoundError(f"目录不存在: {pattern_dir}")
        
        # 加载参考图像（全白和全黑）
        white_ref_path = os.path.join(base_dir, "reference", camera_side, "reference_white.png")
        black_ref_path = os.path.join(base_dir, "reference", camera_side, "reference_black.png")
        
        if not os.path.exists(white_ref_path) or not os.path.exists(black_ref_path):
            raise FileNotFoundError("参考图像不存在")
        
        white_ref = cv2.imread(white_ref_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        black_ref = cv2.imread(black_ref_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        
        # 加载格雷码图案
        patterns = []
        if pattern_type == 'horizontal':
            num_bits = self.bits_horizontal
        else:
            num_bits = self.bits_vertical
            
        for bit in range(num_bits):
            white_pattern_path = os.path.join(pattern_dir, f"{pattern_type}_graycode_bit{bit:02d}_white.png")
            black_pattern_path = os.path.join(pattern_dir, f"{pattern_type}_graycode_bit{bit:02d}_black.png")
            
            if not os.path.exists(white_pattern_path) or not os.path.exists(black_pattern_path):
                raise FileNotFoundError(f"格雷码图案文件缺失: bit {bit}")
            
            white_img = cv2.imread(white_pattern_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            black_img = cv2.imread(black_pattern_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            
            patterns.append({
                'white': white_img,
                'black': black_img,
                'bit': bit
            })
        
        return patterns, white_ref, black_ref
    
    def normalize_intensity(self, image: np.ndarray, white_ref: np.ndarray, black_ref: np.ndarray) -> np.ndarray:
        """
        标准化图像强度，消除环境光和表面反射率的影响
        """
        # 避免除零
        denominator = white_ref - black_ref
        denominator[denominator < 1] = 1
        
        # 标准化到 [0, 1] 范围
        normalized = (image - black_ref) / denominator
        normalized = np.clip(normalized, 0, 1)
        
        return normalized
    
    def gray_to_binary(self, gray_code: int) -> int:
        """
        将格雷码转换为二进制码
        """
        binary = gray_code
        mask = binary >> 1
        while mask != 0:
            binary ^= mask
            mask >>= 1
        return binary
    
    def decode_direction(self, patterns: List[Dict], white_ref: np.ndarray, 
                        black_ref: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        解码一个方向（水平或垂直）的格雷码
        """
        height, width = white_ref.shape
        decoded = np.zeros((height, width), dtype=np.int32)
        confidence = np.zeros((height, width), dtype=np.float32)
        
        # 对每个位进行解码
        for bit_data in patterns:
            bit = bit_data['bit']
            white_img = bit_data['white']
            black_img = bit_data['black']
            
            # 标准化图像
            white_norm = self.normalize_intensity(white_img, white_ref, black_ref)
            black_norm = self.normalize_intensity(black_img, white_ref, black_ref)
            
            # 计算差值并二值化
            diff = white_norm - black_norm
            bit_mask = (diff > threshold).astype(np.uint8)
            
            # 设置当前位
            decoded |= (bit_mask << bit)
            
            # 更新置信度（使用差值的绝对值）
            confidence += np.abs(diff)
        
        # 将格雷码转换为二进制码
        binary_decoded = np.zeros_like(decoded)
        for i in range(height):
            for j in range(width):
                binary_decoded[i, j] = self.gray_to_binary(decoded[i, j])
        
        # 平均置信度
        confidence /= len(patterns)
        
        return binary_decoded, confidence
    
    def decode_stereo_pair(self, base_dir: str, threshold: float = 0.3) -> Dict:
        """
        解码立体图像对
        
        返回:
        - left_coords: 左相机像素对应的投影仪坐标 (x, y)
        - right_coords: 右相机像素对应的投影仪坐标 (x, y)
        - left_confidence: 左相机解码置信度
        - right_confidence: 右相机解码置信度
        """
        print("开始解码左相机图像...")
        # 解码左相机
        left_horizontal, left_white_ref, left_black_ref = self.load_captured_images('horizontal', 'left', base_dir)
        left_vertical, _, _ = self.load_captured_images('vertical', 'left', base_dir)
        
        left_x, left_conf_x = self.decode_direction(left_horizontal, left_white_ref, left_black_ref, threshold)
        left_y, left_conf_y = self.decode_direction(left_vertical, left_white_ref, left_black_ref, threshold)
        left_confidence = (left_conf_x + left_conf_y) / 2
        
        print("开始解码右相机图像...")
        # 解码右相机
        right_horizontal, right_white_ref, right_black_ref = self.load_captured_images('horizontal', 'right', base_dir)
        right_vertical, _, _ = self.load_captured_images('vertical', 'right', base_dir)
        
        right_x, right_conf_x = self.decode_direction(right_horizontal, right_white_ref, right_black_ref, threshold)
        right_y, right_conf_y = self.decode_direction(right_vertical, right_white_ref, right_black_ref, threshold)
        right_confidence = (right_conf_x + right_conf_y) / 2
        
        # 组合坐标
        left_coords = np.dstack([left_x, left_y])
        right_coords = np.dstack([right_x, right_y])
        
        return {
            'left_coords': left_coords,
            'right_coords': right_coords,
            'left_confidence': left_confidence,
            'right_confidence': right_confidence
        }
    
    def filter_low_confidence(self, coords: np.ndarray, confidence: np.ndarray, 
                            min_confidence: float = 0.1) -> np.ndarray:
        """
        过滤低置信度的解码结果
        """
        filtered = coords.copy()
        mask = confidence < min_confidence
        filtered[mask] = -1  # 标记为无效点
        return filtered
    
    def visualize_decoding_results(self, coords: np.ndarray, confidence: np.ndarray, 
                                 title: str = "Decoding Results"):
        """
        可视化解码结果
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 显示X坐标
        im1 = axes[0].imshow(coords[:, :, 0], cmap='jet')
        axes[0].set_title(f'{title} - X Coordinates')
        plt.colorbar(im1, ax=axes[0])
        
        # 显示Y坐标
        im2 = axes[1].imshow(coords[:, :, 1], cmap='jet')
        axes[1].set_title(f'{title} - Y Coordinates')
        plt.colorbar(im2, ax=axes[1])
        
        # 显示置信度
        im3 = axes[2].imshow(confidence, cmap='hot')
        axes[2].set_title(f'{title} - Confidence')
        plt.colorbar(im3, ax=axes[2])
        
        plt.tight_layout()
        plt.show()
    
    def save_decoding_results(self, results: Dict, output_dir: str):
        """
        保存解码结果
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存坐标和置信度
        np.save(os.path.join(output_dir, 'left_coords.npy'), results['left_coords'])
        np.save(os.path.join(output_dir, 'right_coords.npy'), results['right_coords'])
        np.save(os.path.join(output_dir, 'left_confidence.npy'), results['left_confidence'])
        np.save(os.path.join(output_dir, 'right_confidence.npy'), results['right_confidence'])
        
        # 保存为图像便于查看
        cv2.imwrite(os.path.join(output_dir, 'left_x_coords.png'), 
                   (results['left_coords'][:, :, 0] / self.projector_width * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(output_dir, 'left_y_coords.png'), 
                   (results['left_coords'][:, :, 1] / self.projector_height * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(output_dir, 'right_x_coords.png'), 
                   (results['right_coords'][:, :, 0] / self.projector_width * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(output_dir, 'right_y_coords.png'), 
                   (results['right_coords'][:, :, 1] / self.projector_height * 255).astype(np.uint8))
        
        print(f"解码结果已保存到: {output_dir}")

def test_decoding():
    """
    测试解码功能
    """
    # 配置参数
    PROJECTOR_WIDTH = 1920
    PROJECTOR_HEIGHT = 1080
    CAPTURE_DIR = "./captured_data"  # 采集数据的目录
    OUTPUT_DIR = "./decoding_results"
    
    # 创建解码器
    decoder = GrayCodeDecoder(PROJECTOR_WIDTH, PROJECTOR_HEIGHT)
    
    try:
        # 解码立体图像对
        results = decoder.decode_stereo_pair(CAPTURE_DIR, threshold=0.3)
        
        # 过滤低置信度点
        filtered_left = decoder.filter_low_confidence(
            results['left_coords'], results['left_confidence'], min_confidence=0.2)
        filtered_right = decoder.filter_low_confidence(
            results['right_coords'], results['right_confidence'], min_confidence=0.2)
        
        # 可视化结果
        decoder.visualize_decoding_results(
            filtered_left, results['left_confidence'], "Left Camera")
        decoder.visualize_decoding_results(
            filtered_right, results['right_confidence'], "Right Camera")
        
        # 保存结果
        decoder.save_decoding_results(results, OUTPUT_DIR)
        
        # 打印统计信息
        valid_left = np.sum(results['left_confidence'] > 0.2)
        valid_right = np.sum(results['right_confidence'] > 0.2)
        total_pixels = results['left_confidence'].size
        
        print(f"\n解码统计:")
        print(f"左相机有效点: {valid_left}/{total_pixels} ({valid_left/total_pixels*100:.1f}%)")
        print(f"右相机有效点: {valid_right}/{total_pixels} ({valid_right/total_pixels*100:.1f}%)")
        
        return results
        
    except Exception as e:
        print(f"解码过程中出错: {e}")
        return None

def create_sample_data_for_testing():
    """
    创建测试数据（用于在没有真实采集数据时测试解码器）
    """
    test_dir = "./test_captured_data"
    
    # 创建目录结构
    dirs = [
        "graycode_horizontal/left", "graycode_horizontal/right",
        "graycode_vertical/left", "graycode_vertical/right",
        "reference/left", "reference/right"
    ]
    
    for dir_path in dirs:
        os.makedirs(os.path.join(test_dir, dir_path), exist_ok=True)
    
    # 创建简单的测试图像
    height, width = 1944, 2592  # 根据你的相机分辨率
    
    # 创建参考图像
    white_ref = np.ones((height, width), dtype=np.uint8) * 255
    black_ref = np.zeros((height, width), dtype=np.uint8)
    
    cv2.imwrite(os.path.join(test_dir, "reference/left/reference_white.png"), white_ref)
    cv2.imwrite(os.path.join(test_dir, "reference/left/reference_black.png"), black_ref)
    cv2.imwrite(os.path.join(test_dir, "reference/right/reference_white.png"), white_ref)
    cv2.imwrite(os.path.join(test_dir, "reference/right/reference_black.png"), black_ref)
    
    print(f"测试数据已创建到: {test_dir}")
    print("注意: 这是模拟数据，实际使用时请用真实采集的数据替换")

if __name__ == "__main__":
    # 如果需要测试，先创建测试数据
    # create_sample_data_for_testing()
    
    # 运行解码
    results = test_decoding()
    
    if results is not None:
        print("\n解码成功完成！")
        print("下一步: 使用解码得到的投影仪坐标进行立体匹配和三维重建")
    else:
        print("\n解码失败，请检查数据路径和图像文件")