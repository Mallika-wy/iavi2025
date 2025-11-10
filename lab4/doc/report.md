# Lab 4 Experiment Report: Passive Stereo Vision

Group：1
Team Members：王阳、颜磊、陈锟

## 1 Introduction
The goal of this experiment is to reconstruct a 3D scene from two calibrated camera views using stereo vision technology and analyze the factors affecting calibration and point cloud quality. The main tasks include:
1. Performing stereo calibration using OpenCV
2. Calculating dense depth maps/3D point clouds through triangulation
3. Analyzing the impact of different parameters (e.g., block size) on the final quality
4. Resolving color differences between the two views and generating the final colored 3D point cloud

We will also analyze various factors affecting calibration and point cloud quality, including block size, camera distance, and other parameters.

## 2 Experimental Setup
- **Hardware Configuration:** Two Basler Dart USB3 color industrial cameras + lenses; PC workstation
- **Software Environment:** Python 3, OpenCV, NumPy, Matplotlib, MeshLab
- **Calibration Target:** Chessboard with 11×8 inner corners; laboratory environment images
- **Stereo Calibration:** Using OpenCV `stereoCalibrate` function; reprojection error as the main quality metric
- **Stereo Matching:** Using the StereoSGBM algorithm, testing different block sizes and disparity ranges

## 3 Results and Data Processing

### 3.1 Workflow Steps and Outputs

#### 3.1.1 Loading Calibration Data
- Load precomputed stereo camera parameters from saved calibration files
- Includes camera intrinsic matrices, distortion coefficients, rotation matrix R, translation vector T, rectification mappings, etc.
- Reprojection matrix Q is used for subsequent 3D reconstruction

#### 3.1.2 Reading Stereo Image Pairs
- Simultaneously read input images from the left and right cameras
- Verify image size consistency to ensure subsequent processing feasibility
- Image size: (1944,2592,3)

#### 3.1.3 Stereo Rectification
- Use precomputed rectification mappings (`map1_left`, `map2_left`, `map1_right`, `map2_right`)
- Apply the `cv2.remap` function for image remapping to achieve epipolar alignment
- Save rectified images for quality verification

Stereo rectification verification (draw horizontal lines to check epipolar alignment):  
  ![alt text](output\rectification.png)

#### 3.1.4 Color Correction
- Implement a statistics-based color correction method
- Compute the mean and standard deviation for each color channel
- Match the color distribution of the right image to the statistical characteristics of the left image
- Formula: `img_corrected = (img_right - right_mean)/right_std * left_std + left_mean`

Color correction comparison before and after:  
  ![alt text](output\rectified_right_color_comparison.png)

#### 3.1.5 Stereo Matching and Disparity Calculation
- Perform semi-global stereo matching using the StereoSGBM algorithm
- Key parameter configurations:
  - Block size (block_size): Test values of 3, 5, 7, 9, 11, etc.
  - Disparity range (num_disparities): 256 (multiple of 16)
  - Uniqueness ratio: 5
- Convert the computed results to floating-point numbers and divide by 16 to obtain real disparity values

Disparity map visualization:  
  ![Disparity Map Visualization](output/disparity.png)

#### 3.1.6 Depth Map Calculation
- Use the reprojection matrix Q to convert the disparity map into a depth map
- Apply the `cv2.reprojectImageTo3D` function to compute 3D coordinates for each pixel
- Extract Z-coordinates as depth values and filter out invalid values (negative, infinite, NaN)

Depth map visualization:  
  ![Depth Map Visualization](output/depth.png)

#### 3.1.7 3D Point Cloud Generation
- Generate a colored point cloud based on the disparity map and the rectified left image's color information
- Implement point cloud filtering:
  - Statistical filtering to remove outliers
  - Voxel grid downsampling to reduce data size
- Include camera position information in the final point cloud

#### 3.1.8 Results Saving and Visualization
- Save all intermediate results such as disparity maps, depth maps, and point clouds
- Generate a PLY file containing camera positions, viewable in tools like MeshLab

Here is a result screenshot:  
![Point Cloud Screenshot](output/screenshot.png)  
The results appear satisfactory.

### 3.2 Analysis of Block Size Parameter Impact

To study the impact of block size on stereo matching quality, we systematically tested different block sizes ranging from 3 to 19 and evaluated the quality of disparity maps for each parameter setting.

**Disparity map comparison for different block sizes:**
- block size = 3:  
  ![alt text](data/blocksize_3/disparity.png)
- block size = 7:  
  ![alt text](data/blocksize_7/disparity.png)
- block size = 15:  
  ![alt text](data/blocksize_15/disparity.png)
- block size = 16:  
  ![alt text](data/blocksize_16/disparity.png)

**Observations from the results:**
- Smaller block sizes (3-7) retain more details and sharp edges but produce more noise and holes
- Larger block sizes (7-15) generate smoother and more complete disparity maps but blur edges and details
- A block size of 15 achieves the best balance between noise suppression and detail preservation (based on visual observation, which may not be precise)

**Theoretical Explanation:** Block size determines the local window size used for computing matching costs. Small windows are more accurate for texture-rich regions but sensitive to textureless areas; large windows improve robustness by aggregating more pixel information but reduce spatial resolution.

### 3.3 Analysis of Disparity Range Parameter

The disparity range (numDisparities) determines the pixel search range for the stereo matching algorithm, directly affecting the depth measurement range and accuracy.

**Depth map comparison for different disparity ranges:**
- num-disparities = 128:  
  ![alt text](data/nd_128/depth.png)
- num-disparities = 256:  
  ![alt text](data/blocksize_15/depth.png)
- num-disparities = 320:  
  ![alt text](data/nd_320/depth.png)

**Impact of disparity range selection:**
- **Too small (128):** Cannot cover the entire depth range, resulting in truncated objects
- **Moderate (256):** Covers the scene's depth range while maintaining reasonable computational efficiency
- **Too large (320):** Increases computational burden with limited quality improvement

## 4 Analysis and Discussion

### 4.1 Analysis of Stereo Calibration Quality
- **Impact of Object Distance:** From the formula `Z = (f * B) / d`, depth measurement is inversely proportional to disparity. For closer objects, larger disparities result in higher depth measurement accuracy; for farther objects, smaller disparities lead to significant depth errors, causing a sharp decline in accuracy.
- **Impact of Baseline Distance:** Due to time constraints, we did not change the camera baseline distance during the experiment. However, based on experience and theoretical analysis, we conclude: 
  - A longer baseline produces larger disparities for the same object distance, improving measurement accuracy. However, it reduces the common field of view, increases appearance differences between the two views, and may lead to matching errors or failures.
  - A shorter baseline provides a larger common field of view, better observation of nearby objects, and easier matching due to smaller image differences. In this experiment, we used the maximum baseline distance, but the calibration target was placed close to the cameras. This mismatch resulted in suboptimal calibration and reconstruction results. Reducing the camera distance could yield better results.
- **Impact of Object Surface Properties:** Rough surfaces with rich and unique grayscale or color variations provide abundant distinguishable features for the matching algorithm, leading to high confidence, low mismatch rates, and dense depth maps. Smooth, textureless surfaces result in matching failures, large disparity map holes, and significant noise, which was evident in the experiment.
- **Impact of Scene Depth Variation:** Scenes with large depth variations require a large disparity search range, increasing computational load and the probability of incorrect matches.

### 4.2 Parameter Optimization Strategies
Through systematic parameter scanning, we determined the optimal parameter combination:
- **Block Size:** 15×15 (balance between detail preservation and noise suppression)
- **Disparity Range:** 128 to 256 (cover the scene's depth range)
- **Uniqueness Ratio:** 5 (ensure matching uniqueness)

### 4.3 Importance of Color Correction
The experiment demonstrated that inconsistent colors significantly degrade stereo matching performance. Radiometric calibration establishes accurate color mapping relationships, laying the foundation for high-quality stereo matching.

## 5 Conclusion
We successfully implemented a relatively complete passive stereo vision workflow, including:
1. High-precision stereo calibration
2. Effective stereo rectification and epipolar alignment
3. Depth map generation based on parameter optimization
4. Resolution of color differences through color correction
5. Relatively complete colored point cloud reconstruction

**Key Findings:**
- A block size of 15 achieves the best balance between noise suppression and detail preservation
- The disparity range should be appropriately selected based on the scene's depth range
- The quality of stereo calibration directly affects all subsequent steps
- Scene and object selection are critical to experimental results; scenes with significant depth variations yield better results

## 6 References
Some parts of this experiment referenced the group's previous experimental code or AI-assisted generation, including:

- `grab_stereo_basler.py` was modified from the group's Lab 1 image acquisition code to include simultaneous image capture and saving functionality
- `stereo_calibration.py` was modified from the group's Lab 3 camera calibration code to include stereo calibration and file output
- Some functional code generation, such as `color_calibration.py`, `depth_estimation.py`, etc.
- Some code modifications and debugging, such as adjusting function logic and parameters in `main.py`

## 7. Note
During the experiment, we used the following AI tools:
1. Copilot (GPT-5 model): helped us write most of the code, including calibration, analysis scripts, and the final report.
2. DeepSeek AI: helped us understand the problem and provided reference materials.