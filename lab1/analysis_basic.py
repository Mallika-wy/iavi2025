import os
import re
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import json

# ================================================================================
# File processing and analysis functions
# ================================================================================

def parse_filename(filename):
    """
    Extract exposure time and gain values from filename
    Filename format: exp_"time"_gain_"db".png
    """
    # Accept common image extensions
    if not re.search(r"\.(png|tif|tiff|jpg|jpeg)$", filename, re.IGNORECASE):
        return None

    # Find key-value tokens regardless of order
    tokens = dict(re.findall(r"(exp|gain|gamma|frame)_([0-9]+(?:\.[0-9]+)?)", filename, flags=re.IGNORECASE))
    if "exp" not in tokens or "gain" not in tokens:
        return None
    exp = float(tokens.get("exp"))
    gain = float(tokens.get("gain"))
    gamma = float(tokens.get("gamma", 100.0))
    frame = int(float(tokens.get("frame", 0)))
    return exp, gain


def analyze_image(image_path, roi_size=200):
    """
    Analyze statistical properties of a single image
    """
    # Read PNG image
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Cannot read image: {image_path}")
        return None
    
    # Check image channels
    if len(img.shape) == 2:
        # Grayscale image, convert to 3 channels
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        # PNG with alpha channel, remove alpha channel
        img = img[:, :, :3]
    
    # Convert color space (BGR to RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Get image dimensions
    h, w = img_rgb.shape[:2]
    
    # Extract center region (avoid edge effects)
    center_x, center_y = w // 2, h // 2
    half_size = roi_size // 2
    
    roi = img_rgb[
        max(0, center_y - half_size):min(h, center_y + half_size),
        max(0, center_x - half_size):min(w, center_x + half_size)
    ]
    
    # Calculate statistics
    results = {}
    for i, channel in enumerate(['R', 'G', 'B']):
        channel_data = roi[:, :, i].flatten()
        results[channel] = {
            'mean': float(np.mean(channel_data)),
            'min': float(np.min(channel_data)),
            'max': float(np.max(channel_data)),
            'median': float(np.median(channel_data)),
            'pixel_count': len(channel_data)
        }
    
    # Calculate overall brightness (convert to grayscale)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    results['Gray'] = {
        'mean': float(np.mean(gray.flatten()))
    }
    
    return results

def process_image_folder(folder_path):
    """
    Process all PNG images in folder, extract parameters and statistics
    """
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.png')]
    data = []
    
    print(f"Found {len(image_files)} PNG images")
    
    for filename in image_files:
        exposure, gain = parse_filename(filename)
        if exposure is None or gain is None:
            print(f"Skipping unparseable file: {filename}")
            continue
            
        image_path = os.path.join(folder_path, filename)
        stats = analyze_image(image_path)
        
        if stats is not None:
            row = {
                'filename': filename,
                'exposure': exposure,
                'gain': gain
            }
            
            # Add channel statistics
            for channel in ['R', 'G', 'B', 'Gray']:
                if channel in stats:
                    for stat_name, value in stats[channel].items():
                        row[f"{channel}_{stat_name}"] = value
            
            data.append(row)
            print(f"Processed: {filename}, Exposure: {exposure}μs, Gain: {gain}dB")
    
    return pd.DataFrame(data)

# ================================================================================
# Analysis functions
# ================================================================================

def analyze_exposure_effect(df, fixed_gain=None):
    """
    Analyze effect of exposure time on pixel values
    """
    if fixed_gain is not None:
        # Analyze exposure effect at fixed gain
        subset = df[df['gain'] == fixed_gain].copy()
        title_suffix = f" (Fixed Gain: {fixed_gain}dB)"
    else:
        # Analyze exposure effect across all data
        subset = df.copy()
        title_suffix = " (All Data)"
    
    # Select only numeric columns for grouping and averaging
    numeric_columns = subset.select_dtypes(include=[np.number]).columns.tolist()
    numeric_columns = [col for col in numeric_columns if col not in ['exposure', 'gain']]
    
    # Group by exposure and calculate mean
    grouped = subset.groupby('exposure')[numeric_columns].mean().reset_index()
    
    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(f'Exposure Time Effect on Pixel Values{title_suffix}', fontsize=16)
    
    # 1. Exposure time vs pixel mean
    for channel, color in zip(['R', 'G', 'B'], ['red', 'green', 'blue']):
        if f'{channel}_mean' in grouped.columns:
            axes[0].plot(grouped['exposure'], grouped[f'{channel}_mean'], 
                       'o-', color=color, label=channel, alpha=0.7)
    
    axes[0].set_xlabel('Exposure Time (μs)')
    axes[0].set_ylabel('Pixel Mean Value')
    axes[0].set_title('Exposure Time vs Pixel Mean')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Log scale: Exposure time vs pixel mean
    for channel, color in zip(['R', 'G', 'B'], ['red', 'green', 'blue']):
        if f'{channel}_mean' in grouped.columns:
            axes[1].semilogx(grouped['exposure'], grouped[f'{channel}_mean'], 
                           'o-', color=color, label=channel, alpha=0.7)
    
    axes[1].set_xlabel('Exposure Time (μs) - Log Scale')
    axes[1].set_ylabel('Pixel Mean Value')
    axes[1].set_title('Exposure Time vs Pixel Mean (Log Scale)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, grouped

def analyze_gain_effect(df, fixed_exposure=None):
    """
    Analyze effect of gain on pixel values
    """
    if fixed_exposure is not None:
        # Analyze gain effect at fixed exposure
        subset = df[df['exposure'] == fixed_exposure].copy()
        title_suffix = f" (Fixed Exposure: {fixed_exposure}μs)"
    else:
        # Analyze gain effect across all data
        subset = df.copy()
        title_suffix = " (All Data)"
    
    # Select only numeric columns for grouping and averaging
    numeric_columns = subset.select_dtypes(include=[np.number]).columns.tolist()
    numeric_columns = [col for col in numeric_columns if col not in ['exposure', 'gain']]
    
    # Group by gain and calculate mean
    grouped = subset.groupby('gain')[numeric_columns].mean().reset_index()
    
    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(f'Gain Effect on Pixel Values{title_suffix}', fontsize=16)
    
    # 1. Gain vs pixel mean
    for channel, color in zip(['R', 'G', 'B'], ['red', 'green', 'blue']):
        if f'{channel}_mean' in grouped.columns:
            axes[0].plot(grouped['gain'], grouped[f'{channel}_mean'], 
                       'o-', color=color, label=channel, alpha=0.7)
    
    axes[0].set_xlabel('Gain (dB)')
    axes[0].set_ylabel('Pixel Mean Value')
    axes[0].set_title('Gain vs Pixel Mean')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Gain vs pixel mean (log scale for gain)
    for channel, color in zip(['R', 'G', 'B'], ['red', 'green', 'blue']):
        if f'{channel}_mean' in grouped.columns:
            axes[1].semilogy(grouped['gain'], grouped[f'{channel}_mean'], 
                           'o-', color=color, label=channel, alpha=0.7)
    
    axes[1].set_xlabel('Gain (dB)')
    axes[1].set_ylabel('Pixel Mean Value - Log Scale')
    axes[1].set_title('Gain vs Pixel Mean (Log Scale)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, grouped

def analyze_combined_effect(df):
    """
    Analyze combined effect of exposure and gain on pixel values
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    # Ensure correct data types
    df = df.copy()
    for col in df.columns:
        if col not in ['filename', 'exposure', 'gain'] and df[col].dtype == object:
            df[col] = df[col].astype(float)
    
    fig = plt.figure(figsize=(12, 8))
    
    # 1. Exposure and gain vs pixel mean
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    scatter = ax.scatter(df['exposure'], df['gain'], df['Gray_mean'], 
                      c=df['Gray_mean'], cmap='viridis')
    ax.set_xlabel('Exposure Time (μs)')
    ax.set_ylabel('Gain (dB)')
    ax.set_zlabel('Pixel Mean Value')
    ax.set_title('Exposure and Gain vs Pixel Mean Value')
    fig.colorbar(scatter, ax=ax, label='Pixel Mean Value')
    
    plt.tight_layout()
    return fig

# ================================================================================
# Main program
# ================================================================================

def main():
    # Remember to replace this with your actual folder path
    folder_path = "./result/2025-09-26_15-16-20"
    
    if not os.path.exists(folder_path):
        print("Folder does not exist!")
        return
    
    # Process all images
    print("Processing PNG images...")
    df = process_image_folder(folder_path)
    
    if df.empty:
        print("No valid image data found!")
        return
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = f"exposure_gain_analysis_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save raw data
    df.to_csv(os.path.join(output_dir, "image_statistics.csv"), index=False)
    
    # Analyze exposure time effect
    print("Analyzing exposure time effect...")
    exposure_fig, exposure_data = analyze_exposure_effect(df)
    exposure_fig.savefig(os.path.join(output_dir, "exposure_analysis.png"), dpi=300)
    exposure_data.to_csv(os.path.join(output_dir, "exposure_analysis.csv"), index=False)
    
    # Analyze gain effect
    print("Analyzing gain effect...")
    gain_fig, gain_data = analyze_gain_effect(df)
    gain_fig.savefig(os.path.join(output_dir, "gain_analysis.png"), dpi=300)
    gain_data.to_csv(os.path.join(output_dir, "gain_analysis.csv"), index=False)
    
    # Analyze combined effect
    print("Analyzing combined exposure and gain effect...")
    combined_fig = analyze_combined_effect(df)
    combined_fig.savefig(os.path.join(output_dir, "combined_analysis.png"), dpi=300)
    
    # Analyze exposure effect for each fixed gain
    gains = df['gain'].unique()
    for gain in gains:
        print(f"Analyzing exposure effect at fixed gain {gain}dB...")
        exp_fig, exp_data = analyze_exposure_effect(df, fixed_gain=gain)
        exp_fig.savefig(os.path.join(output_dir, f"exposure_analysis_gain{gain}.png"), dpi=300)
        exp_data.to_csv(os.path.join(output_dir, f"exposure_analysis_gain{gain}.csv"), index=False)
        plt.close(exp_fig)
    
    # Analyze gain effect for each fixed exposure
    exposures = df['exposure'].unique()
    for exposure in exposures:
        print(f"Analyzing gain effect at fixed exposure {exposure}μs...")
        gain_fig, gain_data = analyze_gain_effect(df, fixed_exposure=exposure)
        gain_fig.savefig(os.path.join(output_dir, f"gain_analysis_exposure{exposure}.png"), dpi=300)
        gain_data.to_csv(os.path.join(output_dir, f"gain_analysis_exposure{exposure}.csv"), index=False)
        plt.close(gain_fig)
    
    # Create HTML report
    
    print(f"Analysis complete! Results saved to: {output_dir}")
    plt.show()


if __name__ == '__main__':
    main()
