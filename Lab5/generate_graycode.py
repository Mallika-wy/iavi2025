import cv2
import numpy as np
import os
from datetime import datetime

def generate_gray_code_patterns(projector_width=1920, projector_height=1080, output_dir="./images/graycode_patterns"):
    """
    生成格雷码结构光图案
    
    参数:
    - projector_width: 投影仪宽度
    - projector_height: 投影仪高度
    - output_dir: 图案输出目录
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算需要的格雷码位数
    bits_horizontal = int(np.ceil(np.log2(projector_width)))
    bits_vertical = int(np.ceil(np.log2(projector_height)))
    
    print(f"水平方向需要 {bits_horizontal} 位格雷码")
    print(f"垂直方向需要 {bits_vertical} 位格雷码")
    
    # 生成水平方向格雷码图案
    print("生成水平方向格雷码图案...")
    horizontal_patterns = []
    for bit in range(bits_horizontal):
        pattern = np.zeros((projector_height, projector_width), dtype=np.uint8)
        period = 2 ** (bit + 1)
        for x in range(projector_width):
            # 生成格雷码序列
            gray_code = (x >> 1) ^ x
            # 检查当前位
            if (gray_code >> bit) & 1:
                pattern[:, x] = 255
        horizontal_patterns.append(pattern)
        
        # 保存正反图案
        cv2.imwrite(os.path.join(output_dir, f"horizontal_graycode_bit{bit:02d}_white.png"), pattern)
        cv2.imwrite(os.path.join(output_dir, f"horizontal_graycode_bit{bit:02d}_black.png"), 255 - pattern)
    
    # 生成垂直方向格雷码图案
    print("生成垂直方向格雷码图案...")
    vertical_patterns = []
    for bit in range(bits_vertical):
        pattern = np.zeros((projector_height, projector_width), dtype=np.uint8)
        period = 2 ** (bit + 1)
        for y in range(projector_height):
            # 生成格雷码序列
            gray_code = (y >> 1) ^ y
            # 检查当前位
            if (gray_code >> bit) & 1:
                pattern[y, :] = 255
        vertical_patterns.append(pattern)
        
        # 保存正反图案
        cv2.imwrite(os.path.join(output_dir, f"vertical_graycode_bit{bit:02d}_white.png"), pattern)
        cv2.imwrite(os.path.join(output_dir, f"vertical_graycode_bit{bit:02d}_black.png"), 255 - pattern)
    
    # 生成全白和全黑参考图案
    white_pattern = np.ones((projector_height, projector_width), dtype=np.uint8) * 255
    black_pattern = np.zeros((projector_height, projector_width), dtype=np.uint8)
    
    cv2.imwrite(os.path.join(output_dir, "reference_white.png"), white_pattern)
    cv2.imwrite(os.path.join(output_dir, "reference_black.png"), black_pattern)
    
    print(f"生成的图案已保存到: {output_dir}")
    print(f"总共生成图案数量: {2 * (bits_horizontal + bits_vertical) + 2}")
    
    return horizontal_patterns, vertical_patterns

def generate_phase_shift_patterns(projector_width=1920, projector_height=1080, output_dir="./phaseshift_patterns", phases=4):
    """
    生成相移图案（可选，用于提高精度）
    
    参数:
    - phases: 相移步数，通常为3,4,5
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"生成 {phases} 步相移图案...")
    
    for direction in ['horizontal', 'vertical']:
        for phase in range(phases):
            pattern = np.zeros((projector_height, projector_width), dtype=np.uint8)
            
            if direction == 'horizontal':
                # 水平正弦条纹
                for x in range(projector_width):
                    intensity = 127.5 * (1 + np.sin(2 * np.pi * (x / projector_width + phase / phases)))
                    pattern[:, x] = intensity
            else:
                # 垂直正弦条纹
                for y in range(projector_height):
                    intensity = 127.5 * (1 + np.sin(2 * np.pi * (y / projector_height + phase / phases)))
                    pattern[y, :] = intensity
            
            cv2.imwrite(os.path.join(output_dir, f"{direction}_phaseshift_phase{phase:02d}.png"), pattern)
    
    print(f"相移图案已保存到: {output_dir}")

def display_patterns_for_capture(pattern_dir, fullscreen=True):
    """
    全屏显示图案用于采集
    """
    pattern_files = sorted([f for f in os.listdir(pattern_dir) if f.endswith('.png')])
    
    print("按以下顺序显示图案:")
    for i, pattern_file in enumerate(pattern_files):
        print(f"{i+1}. {pattern_file}")
    
    print("\n按空格键显示下一个图案，按ESC键退出")
    
    cv2.namedWindow('Pattern', cv2.WND_PROP_FULLSCREEN)
    if fullscreen:
        cv2.setWindowProperty('Pattern', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    for pattern_file in pattern_files:
        pattern_path = os.path.join(pattern_dir, pattern_file)
        img = cv2.imread(pattern_path)
        
        if img is None:
            print(f"无法读取图案: {pattern_file}")
            continue
        
        cv2.imshow('Pattern', img)
        print(f"显示图案: {pattern_file}")
        
        key = cv2.waitKey(0)
        if key == 27:  # ESC
            break
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 生成格雷码图案
    horizontal, vertical = generate_gray_code_patterns()
    
    # 可选：生成相移图案（提高精度）
    # generate_phase_shift_patterns()
    
    # 显示图案用于采集
    # print("\n准备显示图案进行采集...")
    # input("请确保投影仪已连接并按Enter键开始显示图案...")
    
    # display_patterns_for_capture("./graycode_patterns")