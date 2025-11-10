# Lab5 Report: Projector-Camera Based Stereo Vision (Structured Light)

Group: 1  
Members: 王阳，颜磊，陈锟

## 1 Introduction

We built a projector-camera active stereo system with two cameras and one projector. The full Gray-code structured-light reconstruction pipeline has been implemented and verified end-to-end; however, the current 3D point cloud quality is unsatisfactory. The main tasks are:

1. Stereo calibration with OpenCV
2. Generating structured-light patterns and capturing the sequence
3. Decoding the captured images
4. Triangulation using decoding results together with calibration

We also compare the outcomes against our Lab4 passive stereo, focusing on where the current implementation underperforms.

## 2 Experimental setup

- Hardware: Two Basler Dart USB3 color industrial cameras + lenses; a workstation PC; one projector (1920×1080 @ 60 fps)
- Software: Python 3, OpenCV, NumPy, Matplotlib, PyPylon, MeshLab
- Target: Checkerboard, 11×8 inner corners; small toy as the test object
- Stereo calibration: OpenCV `stereoCalibrate`; RMS reprojection error as the main quality metric
- Reconstruction pipeline: Gray-code decoding -> projector-domain consistency matching -> disparity computation -> reproject with Q -> point-cloud filtering and visualization

## 3 Results and data processing

### 3.1 Pipeline and outputs

#### 3.1.1 Gray-code pattern generation and capture

- 11 pairs of positive/negative Gray-code patterns in the horizontal direction; 11 pairs in the vertical direction
- Reference patterns: one full-white and one full-black
- Synchronized capture with left and right cameras

#### 3.1.2 Loading calibration data

- Load pre-computed stereo parameters from the saved file
- Parameters include camera intrinsics, distortion, R, T, rectification maps, etc.
- The reprojection matrix Q is used for 3D reconstruction

#### 3.1.3 Reading stereo image pairs

- Load input images for both cameras
- Check image-size consistency for subsequent processing
- Image size: (1944, 2592, 3)

#### 3.1.4 Stereo rectification

- Use the precomputed rectification maps (`map1_left`, `map2_left`, `map1_right`, `map2_right`)
- Apply `cv2.remap` for epipolar alignment
- Save rectified images for quality checks (not included in this report)

#### 3.1.5 Color correction

- Simple statistics-based color matching across channels
- For each channel, compute mean and std, and shift/scale the right image to match the left image’s color distribution
- Formula: `img_corrected = (img_right - right_mean)/right_std * left_std + left_mean`

#### 3.1.6 Gray-code decoding and disparity computation

- Decoding:
  - Normalize each frame using the white/black references to suppress ambient-light and albedo effects: I_norm = (I − I_black) / (I_white − I_black)
  - For each bit, compare the positive/negative patterns to obtain the Gray bit; convert Gray to binary per-pixel to get projector-domain (x, y)
  - Outputs: `left_coords`/`right_coords` ∈ R^{H×W×2}, confidence maps `left_confidence`/`right_confidence` ∈ [0, 1]
- Matching in projector domain:
  - Keep only high-confidence pixels (decoding threshold ≈ 0.3; matching confidence threshold = 0.05)
  - Search along the same epipolar line for the right pixel whose projector x best matches the left’s; tolerance ±5 (projector-domain units), search range 150 px
  - Disparity: d = x_left − x_right; outputs `disparity_map` and `valid_mask`
  - Parameters (as in code): `confidence_threshold=0.05`, `disparity_tolerance=5`, `search_range=150`

Decoding results (projector-domain coordinates):

Left camera X  
![left_x](decoding_results/left_x_coords.png)

Left camera Y  
![left_y](decoding_results/left_y_coords.png)

Right camera X  
![right_x](decoding_results/right_x_coords.png)

Right camera Y  
![right_y](decoding_results/right_y_coords.png)

#### 3.1.7 Depth map computation

- Use Q to convert disparity to depth
- `cv2.reprojectImageTo3D` to compute 3D coordinates per pixel
- Extract Z as depth and filter invalid values (negative, ±Inf, NaN)

A depth visualization image was not saved for this experiment; we check results later at the point-cloud stage.

#### 3.1.8 3D point-cloud generation

- Build a colored point cloud from disparity and the rectified left image (or the left reference white)
- Filtering:
  - Statistical filtering to remove outliers
  - Optional voxel downsampling to reduce size

At this stage we only export the raw point cloud; no camera-pose visualization is included.

#### 3.1.9 Saving and visualization

- Save intermediate outputs such as disparity and the raw point cloud (depth visualization not saved)
- Raw point-cloud file: `reconstruction_raw.ply`

Disparity visualization:

![disparity](disparity_map.png)

Current 3D look (from root `3d.png`):

![3D](3d.png)

### 3.2 Stereo calibration results

From `stereo_calibration.json`:

- Valid checkerboard pairs: 19
- Image size: 2592×1944 (W×H)
- RMS reprojection error: 0.333 px
- Baseline |T| ≈ 0.0694 m (T = [−0.06936, 0.00026, 0.00150]^T)
- Consistency check: P2’s translation −256.6 ≈ −fx·baseline (fx≈3698.4), consistent with T_x

Notes: Left/right intrinsics are close (fx≈fy≈3.7e3), principal points near image centers. We use `CALIB_FIX_INTRINSIC` for stereo calibration and `stereoRectify` for R1/R2, P1/P2 and Q. The Q matrix is used for 3D reconstruction.

### 3.3 3D reconstruction results (current performance is poor)

We use `cv2.reprojectImageTo3D(disparity, Q)` to triangulate and export `reconstruction_raw.ply`. However, the resulting 3D does not reflect the actual object shape; it exhibits a cone-like global distortion (see the 3D snapshot above).

Observed issues:

- Cone-like convergence/divergence of the point cloud
- Local holes and outliers (“flying points”)
- Distorted scale along the depth direction

Artifacts produced so far:

- Disparity: `disparity_map.png`
- Raw point cloud: `reconstruction_raw.ply`

## 4 Analysis and discussion

### 4.1 Quality comparison

In this implementation, the theoretical advantages of active structured light are not realized; the current results are worse than expected and do not outperform our Lab4 passive stereo. The main problems lie in geometric distortion and data-consistency issues in triangulation, causing the 3D to deviate strongly from the real object.

### 4.2 Factors affecting accuracy

#### 4.2.1 Systematic error sources

- Image noise: sensor noise degrades binarization and bit decisions
- Lens distortion: residuals after calibration still affect mapping accuracy

#### 4.2.2 Environmental factors

- Ambient light: higher ambient intensity increases decoding error rate
- Surface reflectance: highly reflective regions saturate and break decoding locally

#### 4.2.3 Algorithm/data-consistency issues (likely causes of the “cone” shape)

- Disparity definition vs Q: Q from `stereoRectify` expects pixel disparity along x in the rectified domain. Feeding projector-domain coordinate differences or displacements measured on unrectified images leads to scale/sign errors and cone-like distortions.
- Not computing disparity in the rectified domain: if matching/disparity is done on unrectified images while Q comes from rectification, the triangulation assumptions break.
- Unit/size mismatch: if the image resolution used for reprojecting does not match the one used to compute Q (or if cropping/scaling happened without updating Q), principal point and focal length will be inconsistent.

## 5 Conclusion

We completed the end-to-end structured-light pipeline (pattern generation, capture, decoding, matching, triangulation, export) and obtained visual results; however, the current 3D point cloud is poor, showing a cone-like distortion and failing to recover the true shape.

Interim conclusions:

1. Calibration/rectification quality is acceptable (RMS≈0.333 px, baseline≈0.0694 m), but there may be inconsistencies with the disparity definition or the data used for reconstruction.
2. Decoding looks reasonable, but the matching/disparity/triangulation chain likely contains systematic errors that cause the 3D distortion.
3. Next steps: prioritize checking (a) disparity definition vs Q, (b) whether disparity is computed in the rectified domain, (c) left/right ordering and disparity sign, (d) consistency between image resolution/cropping and Q, while also tuning exposure and thresholds to reduce mismatches.

## 6 References

- OpenCV Structured Light tutorial: https://docs.opencv.org/4.6.0/d3/d81/tutorial_structured_light.html
- `grab_stereo_basler.py`: derived from our Lab4 capture code to synchronize the two cameras
- `stereo_calibrator.py`: derived from our Lab4 calibration code
- Structured-light code files: `generate_graycode.py` (pattern generation), `decode.py` (decoding/visualization), `test.py` (matching, reprojection, and PLY export)


## 7. Note

During the experiment, we used the following AI tools:

1. Copilot (GPT-5 model): helped us write most of the code, including calibration, analysis scripts, and the final report.
2. DeepSeek AI: helped us understand the problem and provided reference materials.