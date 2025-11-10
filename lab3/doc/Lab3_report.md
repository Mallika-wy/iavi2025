# Lab3 Experiment Report

Group：1
Team Members：王阳、颜磊、陈锟

We completed the Basic Part; Bonus Part not implemented yet.

## 1. Basic Part

### 1.1 Introduction
The goal of this lab is to calibrate a camera using a planar chessboard target and to rigorously evaluate the calibration quality. Our objectives are to:   
1. Calibrate the camera using a chessboard target
2. After calibration, perform image undistortion
3. visualize the camera–chessboard geometry and an AR overlay.
4. analyze factors that affect calibration quality, including number of image, view angle and target distance


### 1.2 Experiment Setup
- Hardware: Basler Dart USB3 color machine-vision camera + lens; PC.
- Software: Python 3, OpenCV, Matplotlib; capture assisted by Pylon Viewer.
- Target: Chessboard with 11×7 inner corners; square size = 0.034 m (set as world units).
- Calibration: OpenCV `calibrateCamera` using all valid views; reprojection error is the primary quality metric.

### 1.3 Results and Data Processing

#### 1.3.1 Corner detection and sub-pixel refinement
- Read each image; convert to grayscale to reduce photometric complexity.
- Detect corners: `cv2.findChessboardCorners(gray, (11,7))`.
- Refine to sub-pixel accuracy: `cv2.cornerSubPix` with the above criteria.
- Store 3D object points (grid on Z=0 plane, scaled by 0.034 m) and 2D refined image points.
- Successful detections: 15 images (see saved overlays below).
    
Examples (visual overlays of detected corners):

- ![Detected corners (example 1)](../output/corners_1.jpg)
- ![Detected corners (example 2)](../output/corners_10.jpg)
- ![Detected corners (example 3)](../output/corners_15.jpg)

#### 1.3.2 Camera calibration
- Execute `cv2.calibrateCamera(objpoints, imgpoints, image_shape)` to estimate intrinsics K, distortion d, and per-image poses (rvec, tvec).
- Compute mean reprojection error ϵ̄ and per-image errors for diagnostics.
- Matrices are printed to console at runtime; these parameters are then used for undistortion and AR.

#### 1.3.3 Undistortion and optimal new camera matrix
- Compute `newCameraMatrix, roi = cv2.getOptimalNewCameraMatrix(K, d, size, alpha=1)` to balance FoV and black borders.
- Undistort with `cv2.undistort`; optionally crop to ROI for a clean result.

Comparison (original vs undistorted vs cropped):

- ![Undistortion comparison](../output/undistortion_comparison.jpg)

#### 1.3.4 visualize the camera–chessboard geometry and an AR overlay
We visualize the 3D geometry between the camera and the chessboard: the chessboard is shown in blue points and the camera centers in red points:
![camera–chessboard geometry](../output/geometry.png)

AR overlay steps:
- For a chosen image, detect/refine corners and solve pose via `cv2.solvePnP(objp, corners_refined, K, d)`.
- Project 3D axes and draw colored lines (X red, Y green, Z blue).

Example AR overlay:

- ![AR coordinate axes](../output/image_with_axes.jpg)
- ![AR coordinate axes](../output/image_with_cube.jpg)

#### 1.3.5 Camera and chessboard 3D export (PLY)
- Convert each view’s rvec/tvec to world pose; export camera centers (red) and chessboard grids (blue) to `../output/camera_scene.ply` for 3D inspection in tools like MeshLab.

#### 1.3.6 Error distribution visualization
- Per-image reprojection errors are plotted for quick triage of outliers and consistency:

- ![Reprojection error distribution](../output/reprojection_errors.jpg)

### 1.4 Analysis and Discussion

#### 1.4.1 Near vs Far: Diagnostic Visuals and Analysis

To investigate how target distance affects calibration quality, we captured two separate datasets: one with the chessboard at close range and another at a farther distance. Each dataset was independently calibrated and evaluated.

**Error distributions per set:**

- ![Close set errors](../output/reprojection_errors_close.jpg)
- ![Far set errors](../output/reprojection_errors_far.jpg)

**Undistortion comparisons per set:**

- ![Undistortion comparison (close)](../output/undistortion_comparison_close.jpg)
- ![Undistortion comparison (far)](../output/undistortion_comparison_far.jpg)

**Observations from undistortion results:**
- Both close and far datasets successfully remove lens distortion, as evidenced by the straightening of previously curved lines near image borders.
- The close-range images show more pronounced distortion correction, particularly visible at the image periphery. This is expected because radial distortion effects are more apparent when the target fills a larger field of view.
- Far-range undistortion is subtler but still effective, demonstrating that the calibration correctly estimates distortion coefficients even when the target is smaller in the frame.

#### 1.4.2 Effect of View Angle Coverage (less / medium / more)

To analyze how view-angle diversity affects calibration quality, we grouped the data by angle coverage into `less`, `medium`, and `more`, and ran `analyze_different_angles()` to calibrate and evaluate each set independently. The script automatically produces error plots and undistortion comparisons.

Artifacts generated:

- Undistortion comparisons for each subset (original / undistorted / cropped):
	- ![Undistortion (less)](../output/undistortion_comparison_less.jpg)
	- ![Undistortion (medium)](../output/undistortion_comparison_medium.jpg)
	- ![Undistortion (more)](../output/undistortion_comparison_more.jpg)
- Summary table: `../output/different_angles_analysis.csv` (includes mean error, number of successful detections, intrinsics K, and the first five distortion coefficients)

Method overview for each subset (less/medium/more):

1. Detect chessboard corners for all images and refine to sub-pixel accuracy; count successful detections.
2. Run a full `calibrateCamera` using the successful views.
3. Compute and plot the per-image reprojection error distribution; record the mean error for cross-set comparison.
4. Pick one sample image for undistortion and cropping, and save the side-by-side comparison.

Key qualitative observations:

1. Richer angle diversity (more > medium > less) usually yields lower and more stable mean reprojection error. Diverse yaw/pitch/roll coverage provides stronger geometric constraints, helping decouple intrinsics from distortion and improving observability and conditioning.
2. A small set of similar angles (less) may appear “okay” on its own data but often generalizes worse to extreme oblique views or to image borders; undistortion comparisons show residual curvature or uneven stretching near edges.

Theoretical explanation (Why angle diversity helps):

- Oblique views strengthen constraints on radial/tangential distortion terms and the principal point, avoiding ambiguities that occur under near-frontal-only views.
- Different camera poses (including roll) help avoid degenerate configurations (e.g., near-collinear or near-coplanar patterns) that under-constrain parameters.
- Broader angle coverage spreads corner observations across the image plane, constraining both center and edges, which improves the global fit.

### 1.5 Conclusion
We implemented a complete chessboard-based calibration pipeline and validated the results via reprojection error visualization, undistortion comparison, AR overlay, and 3D PLY export. Calibration quality depends on view count, spatial coverage, view angle, distance, and image quality. Our outputs indicate consistent corner detection and effective undistortion. In future work, we will add automated outlier rejection and capture more diverse poses to further improve parameter stability.

## 2. Bonus Part (Proposal)
not implemented

## 3. References
- OpenCV Camera Calibration tutorial: https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html
- Zhang, Z. (2000). A flexible new technique for camera calibration. IEEE TPAMI.
- Heikkilä & Silvén (1997). A four-step camera calibration procedure with implicit image correction.

## 4. Note
During the experiment, we used the following AI tools:
1. Copilot (GPT-5 model): helped us write most of the code, including calibration, analysis scripts, and the final report.
2. DeepSeek AI: helped us understand the problem and provided reference materials.