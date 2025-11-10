# Lab1 Experiment Report

**Group：1**  
**Team Members：王阳、颜磊、陈锟**

## 1. Basic Study — Effects of Camera Parameters

### 1.1 Introduction

To study how camera settings affect captured pixels, we designed experiments to quantify the impact of two key parameters—gain and exposure time—on pixel values. We focus primarily on the channel-wise mean brightness (pixel mean).

### 1.2 Experiment Setup

#### 1.2.1 Hardware and Software

- **Hardware:** Basler Dart USB3 color machine-vision camera with lens, PC
- **Software:** Python, OpenCV, pypylon, Pylon Viewer

#### 1.2.2 Data Acquisition and Parameter Settings

We modified an example program and implemented the automatic capture script `sweep_exposure_gain.py` to obtain images under different parameter combinations. Key features:
- Fully controllable parameter ranges; in each sweep we fix one parameter and vary the other within a chosen range.
- A frame parameter to capture multiple frames per setting (e.g., 3 frames).
- A short sleep interval after each capture to ensure stability.
- A fixed filename pattern `exp_XXX_gain_YYY[_frame_Z].png` where `XXX` is exposure in microseconds, `YYY` is analog gain (dB), and `Z` is the zero-based frame index.

Controlled conditions used in this report:

- Fixed gain = 8.0, gamma = 1; exposure from 1000 to 50000 µs, 16 settings, 3 frames per setting.
- Fixed exposure = 20000 µs, gamma = 1; gain from 0.0 to 24.0 dB, 25 settings, 3 frames per setting.

### 1.3 Results and Data Processing
This subsection explains how we extract statistics from captured PNG images and generate the plots, following the pipeline in `analysis_basic.py`:

- Filename parsing (`parse_filename`): parse exposure (µs), gain (dB), optional gamma, and frame index from filenames; accept common extensions (png/jpg/tif).
- Image loading and channel handling (`analyze_image`):
  - Read the image with OpenCV (preserve original bit-depth) and convert to RGB.
  - Select a centered square ROI (~200×200 px) to avoid edge artifacts.
  - Compute per-channel means for R/G/B (optionally min/max/median).
  - Compute the ROI gray mean (`Gray_mean`) for reference.
- Batch processing and aggregation (`process_image_folder`): iterate through all images, extract parameters and statistics, and aggregate into a DataFrame for grouping and plotting.
- Curve building and visualization (`analyze_exposure_effect` / `analyze_gain_effect`):
  - For fixed gain, group by exposure and average channel means to plot “Exposure vs Channel Mean”.
  - For fixed exposure, group by gain to plot “Gain vs Channel Mean”.
  - Provide both linear and log-scale views to better visualize low-exposure/low-gain behavior.
- Saturation exclusion and linear fitting: when exposure or gain is large, pixel values approach the sensor limit and curves form a plateau. To estimate robust slopes, we fit straight lines (least squares) only in the pre-plateau linear region, per channel. The “fit” figures visualize this selection.

The figures below compare the full trends and the linear-region fits:
<p align="center">
  <img src="imgs/basic_exp.png" alt="Exposure vs Channel Mean (all points)" width="70%" />
  <br />
  <em>Exposure vs Channel Mean (including saturation plateau)</em>
  <br />
  <img src="imgs/basic_exp_fit.png" alt="Exposure vs Channel Mean (linear fit)" width="70%" />
  <br />
  <em>Exposure vs Channel Mean (linear fit after excluding saturated points)</em>
  <br />
  <img src="imgs/basic_gain.png" alt="Gain vs Channel Mean (all points)" width="70%" />
  <br />
  <em>Gain vs Channel Mean (including saturation plateau)</em>
  <br />
  <img src="imgs/basic_gain_fit.png" alt="Gain vs Channel Mean (linear fit)" width="70%" />
  <br />
  <em>Gain vs Channel Mean (linear fit after excluding saturated points)</em>
  <br />
</p>



### 1.4 Analysis and Discussion
Based on the four figures in Section 1.3, we observe and discuss the following:

1) Linear region vs. plateau
- With fixed gain, increasing exposure raises the channel means until a plateau forms at high exposure; with fixed exposure, increasing gain shows a similar plateau. This reflects the sensor’s saturation limit.
- Plateau points should be excluded from slope estimation; including them biases the linear-response slope downward and understates system sensitivity.

2) Linear fits and channel differences
- After removing plateau points, R/G/B channels show approximately linear relationships with exposure or gain in their respective ranges, with small residuals.
- The G-channel slope is typically larger, i.e., brightness increases more for the same parameter change. This aligns with the CFA’s higher sensitivity to green.

  
------------------

## 2. Bonus — Noise Modeling and Validation

### 2.1 Data Acquisition

Using the same script as in the main experiment (`sweep_exposure_gain.py`), we captured two datasets on a uniformly lit white desk:
- Fixed gain = 8.0; exposure varied from 1,000 to 60,000 µs, 23 settings, 3 frames per setting.
- Fixed exposure = 20,000 µs; gain varied from 1.0 to 24.0, 24 settings, 3 frames per setting.

### 2.2 Definition of Noise

For each parameter pair $(\text{exp}, \text{gain})$, within a selected small ROI, we pool pixels from all frames into one large sample set. Notation:
- For color channel $c \in \{R,G,B\}$, the samples are $\{x_i^{(c)}\}_{i=1}^{N}$.
- The sample mean (signal level) is
  $$
  \mu_c 
  = \frac{1}{N} \sum_{i=1}^N x_i^{(c)}
  $$
- Residuals are defined as $r_i^{(c)} = x_i^{(c)} - \mu_c$.

In this study, we quantify the noise strength of a parameter group by the sum of absolute residuals:
$$
\mathrm{NoiseSum}_c = \sum_{i=1}^N \lvert r_i^{(c)} \rvert
$$

### 2.3 Noise Model

We model the per-group noise strength as a Gaussian random variable (per channel):
$$
\mathrm{Noise}_c\mid(\text{exp},\text{gain}) \sim 
\mathcal{N}\big(\, m_c(\text{exp},\text{gain})\,,\; s_c^2(\text{exp},\text{gain})\,\big)
$$
- Here $m_c(\cdot)$ is the mean function of the noise strength and $s_c^2(\cdot)$ its variance function; both take exposure and gain as inputs. The specific forms are fitted from data.
- In the non-saturated linear region, both $m_c(\cdot)$ and $s_c^2(\cdot)$ increase monotonically with exposure and gain. When exposure or gain becomes too large and saturation occurs, observed noise strength tends to 0 because residuals are clipped.
- We fit $m_c(\cdot)$ and $s_c^2(\cdot)$ using the mean/variance-vs-exposure and mean/variance-vs-gain curves computed by `analysis_3.py`.

### 2.4 Data Distributions
(Figures below come from the statistics and optional fits produced by `analysis_3.py`.)

<p align="center">
  <img src="imgs/mean_vs_exp_with_fit.png" alt="Mean of |r| vs Exposure (with fit)" width="70%" />
  <br />
  <em>Mean of |r| vs Exposure (with linear fit)</em>
</p>

<p align="center">
  <img src="imgs/variance_vs_exp_with_fit.png" alt="Variance of |r| vs Exposure (with fit)" width="70%" />
  <br />
  <em>Variance of |r| vs Exposure (with linear fit)</em>
</p>

<p align="center">
  <img src="imgs/mean_vs_gain_with_fit.png" alt="Mean of |r| vs Gain (with fit)" width="70%" />
  <br />
  <em>Mean of |r| vs Gain (with linear fit)</em>
</p>

<p align="center">
  <img src="imgs/variance_vs_gain_with_fit.png" alt="Variance of |r| vs Gain (with fit)" width="70%" />
  <br />
  <em>Variance of |r| vs Gain (with linear fit)</em>
</p>

### 2.5 Data Analysis

Fixed gain $= 8.0$:

- [R] $\operatorname{mean}(|r|) \approx 9.48195\times 10^{-5}\,\text{exp} + 3.71463$
- [R] $\operatorname{var}(|r|) \approx 9.35342\times 10^{-4}\,\text{exp} + 6.61343$
- [G] $\operatorname{mean}(|r|) \approx 1.69567\times 10^{-4}\,\text{exp} + 3.05166$
- [G] $\operatorname{var}(|r|) \approx 1.64752\times 10^{-3}\,\text{exp} + 4.03425$
- [B] $\operatorname{mean}(|r|) \approx 1.71562\times 10^{-4}\,\text{exp} + 3.50064$
- [B] $\operatorname{var}(|r|) \approx 1.75229\times 10^{-3}\,\text{exp} + 4.77337$

Fixed exposure $= 20{,}000$ µs:

- [R] $\operatorname{mean}(|r|) \approx 0.114695\,\text{gain} + 1.69546$
- [R] $\operatorname{var}(|r|) \approx 0.309869\,\text{gain} + 1.57366$
- [G] $\operatorname{mean}(|r|) \approx 0.0790713\,\text{gain} + 1.48497$
- [G] $\operatorname{var}(|r|) \approx 0.210969\,\text{gain} + 1.0264$
- [B] $\operatorname{mean}(|r|) \approx 0.100994\,\text{gain} + 1.7419$
- [B] $\operatorname{var}(|r|) \approx 0.284064\,\text{gain} + 1.66601$

From the above, the slopes with respect to exposure and gain can be combined into a bilinear form (per channel):
$$
\operatorname{mean}(|r|) \approx a_{\text{exp}}\,\text{exp} + a_{\text{gain}}\,\text{gain} + A,\quad
\operatorname{var}(|r|) \approx b_{\text{exp}}\,\text{exp} + b_{\text{gain}}\,\text{gain} + A
$$
where $A$ is an intercept determined by a chosen operating point. Substituting one fixed point yields the following channel-wise models:

- [R] $\operatorname{mean}(|r|) \approx 9.48195\times 10^{-5}\,\text{exp} + 0.114695\,\text{gain} + 2.79707$
- [R] $\operatorname{var}(|r|) \approx 9.35342\times 10^{-4}\,\text{exp} + 0.309869\,\text{gain} + 4.134478$
- [G] $\operatorname{mean}(|r|) \approx 1.69567\times 10^{-4}\,\text{exp} + 0.0790713\,\text{gain} + 2.4190896$
- [G] $\operatorname{var}(|r|) \approx 1.64752\times 10^{-3}\,\text{exp} + 0.210969\,\text{gain} + 2.500858$
- [B] $\operatorname{mean}(|r|) \approx 1.71562\times 10^{-4}\,\text{exp} + 0.100994\,\text{gain} + 2.692688$
- [B] $\operatorname{var}(|r|) \approx 1.75229\times 10^{-3}\,\text{exp} + 0.284064\,\text{gain} + 2.500858$

### 2.6 Conclusions

Within a certain range, both the noise strength and its variance increase approximately linearly with exposure time and gain. Beyond this range, as exposure increases into saturation, noise strength and variance diminish toward 0; likewise when gain is increased into saturation, apparent noise rapidly collapses to 0 because pixel values are clamped at the maximum.

Note: AI assistance was used for code edits and for organizing the content of this report.