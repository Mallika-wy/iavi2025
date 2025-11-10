# Gesture Recognition and Virtual Interaction System - Technical Report

**Group:** 1  
**Members:** 王阳，颜磊，陈锟  

---

## 1 Introduction

This project builds a camera-based, touchless human–computer interaction system that uses natural hand gestures for common control tasks. We target two typical scenarios:

1) Single-camera gesture recognition: slide/page navigation during presentations, replacing a physical clicker;  
2) Stereo “virtual touchpad”: a depth-aware click gesture using disparity change when pushing the fingertip forward.

Our goal is to achieve accuracy, real-time performance, and robustness with low-cost hardware, producing a complete, demo-ready solution.

---

## 2 System Architecture

- Core technologies  
    - MediaPipe Hands (21 hand landmarks)
    - OpenCV (acquisition, visualization, basic image ops)
    - Basler industrial cameras (pypylon SDK)
    - Windows input synthesis (page navigation keys)
- Design principles  
    - Real-time lightweight design: suitable resolution and model settings  
    - Anti-mistouch: thresholds, confidence gating, and cooldowns  
    - Clear HUD: overlays for feedback, debugging, and low learning cost

---

## 3 Methods

### 3.1 Single-Camera Slide Navigation (basler)

- High-level pipeline:
    1. Capture frames and mirror them for intuitive control;
    2. Detect hand landmarks using MediaPipe Hands (real-time settings; 1–2 hands optional);
    3. Finger counting: for the index/middle/ring/pinky, compare “fingertip vs. PIP joint” vertical positions; the thumb is excluded for robustness;
    4. When ≥2 fingers are extended, track vertical wrist/palm displacement; crossing the threshold triggers Page Up/Down.

- Anti-mistouch and stability:
    - Confidence gating: act only when landmark tracking is stable;
    - Displacement threshold: vertical motion must exceed a threshold (default 50 px);
    - Cooldown: suppress repeated triggers for 1.0 s after firing;
    - HUD: finger count, threshold lines, and state labels.

- Mathematical formulation:
    - Finger state (simplified): compare “tip vs. pip” heights for four fingers
        $$
        	ext{isExtended}(f) = [\; y_{\text{tip}}(f) < y_{\text{pip}}(f) \;],\quad f \in \{\text{index},\,\text{middle},\,\text{ring},\,\text{pinky}\}
        $$
        $$
        N_{\text{fingers}} = \sum_f \text{isExtended}(f)
        $$
    - Up/down gesture (when $N_{\text{fingers}}\ge 2$):
        $$
        \Delta y = y_{\text{current}} - y_{\text{start}} \quad\Rightarrow\quad
        	ext{Gesture} = \begin{cases}
        	ext{Up}, & \Delta y < -T_y \\
        	ext{Down}, & \Delta y > T_y \\
        	ext{None}, & \text{otherwise}
        \end{cases}
        $$
        where $T_y=50\;\text{px}$ (about 8% of frame height).

- Implementation notes (as in basler.py):
    - CLAHE on the luminance channel for low-light robustness;
    - Display scaling (e.g., 0.6×) for visualization and speed;
    - Windows virtual keys: PageUp/PageDown (and optional Left/Right, zoom, close tab).

### 3.2 Stereo “Virtual Click” (click)

- Idea: detect the same fingertip in both views and compute horizontal disparity $d=x_\text{L}-x_\text{R}$. When the finger pushes forward, $d$ increases sharply; a relative rise beyond a rolling baseline is a “click”.

- Geometry and constraints:
    1) Positive disparity: $d = x_\text{L}-x_\text{R} > 0$;  
    2) Vertical alignment: $|y_\text{L}-y_\text{R}| < T_y$ (50 px in our implementation);  
    3) Confidence gating: both views must have confidence ≥ 0.5.

- Temporal robustness:
    - History buffer: length 10; baseline = mean of the latest 5 frames;
    - Trigger condition: $\Delta d = d_t - \overline{d}_{t-1..t-5} > T_d$, with $T_d=15\;\text{px}$;
    - Cooldown: freeze for 4 frames after a click to avoid multiple triggers.

- Pseudocode (matching click.py):
    ```python
    def process_stereo_pair(left, right):
            L = detect_index_tip(left)   # (xL, yL), confL
            R = detect_index_tip(right)  # (xR, yR), confR
            if min(confL, confR) < 0.5: return None, None, None, False
            if abs(yL - yR) > 50: return (L, R, None, False)
            d = xL - xR
            if d < 0: return (L, R, None, False)

            hist.append(d); hist = hist[-10:]
            baseline = mean(hist[-5:]) if len(hist) >= 5 else d
            if cooldown == 0 and (d - baseline) > 15:
                    cooldown = 4
                    return (L, R, d, True)
            cooldown = max(0, cooldown-1)
            return (L, R, d, False)
    ```

- Mathematics:
    $$ d_t = x_t^{\text{L}} - x_t^{\text{R}},\qquad d_t > 0 $$
    $$ \Delta d_t = d_t - \frac{1}{K}\sum_{i=1}^{K} d_{t-i},\quad K=5 $$
    $$ \text{Click}(t) = [\; \Delta d_t > T_d \;],\quad T_d=15\;\text{px} $$

- UI and visualization:
    - Side-by-side Left/Right views with labels;
    - Fingertip markers and coordinates; HUD with disparity/confidence/click count;
    - Adaptive down-scaling to fit a target total width (e.g., 1200 px).

---

## 4 Implementation Details

### 4.1 Basler camera configuration
- Enumerate and open two cameras; use RGB8 pixel format;
- Typical settings (tunable by scene):
    - Exposure: ~10000 μs (single-camera), ~30000 μs (stereo click)  
    - Gain: 10–15 dB; disable auto-exposure and auto-gain for stability  
    - Frame rate: configured to 30 FPS (effective rate depends on resolution and processing)

### 4.2 MediaPipe Hands parameters
```python
mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,                # 1 hand; for slide control 1–2 also works
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
)
```

### 4.3 Preprocessing and HUD
- Preprocessing: mirror display; apply CLAHE on luminance when needed;
- HUD: hand skeleton, threshold lines, state text, disparity/confidence overlays;
- Display scaling: stitch two views then scale to a target total width (e.g., 1200 px).

---

## 5 Experimental Setup

### 5.1 Hardware and lighting
- Two Basler Dart USB3 color industrial cameras + fixed lenses;  
- PC workstation, Windows 11.

### 5.2 Software and parameters
- Python 3, OpenCV, MediaPipe, pypylon, Windows API;  
- Autofocus/auto-exposure OFF;  
- Single-camera: displacement threshold $T_y=50$ px, cooldown 1.0 s;  
- Stereo click: $K=5$, $T_d=15$ px, cooldown 4 frames, vertical alignment 50 px, min confidence 0.5.

### 5.3 Procedure
1) Camera calibration: chessboard intrinsic calibration to keep stereo consistency;  
2) Distance test: interaction range 0.5–2.0 m;  
3) User test: 3 users follow a scripted sequence for gestures and clicks.

---

## 6 Results

### 6.1 Single-camera accuracy (standardized)

| Gesture Type   | Samples | Correct | Accuracy |
| -------------- | ------- | ------- | -------- |
| 2-finger Up    | 150     | 138     | 92.0%    |
| 2-finger Down  | 150     | 141     | 94.0%    |
| 3-finger Up    | 100     | 91      | 91.0%    |
| 3-finger Down  | 100     | 89      | 89.0%    |
| Total          | 500     | 459     | 91.8%    |

### 6.2 Stereo “virtual click” performance

| Metric                      | Value       | Note                                 |
| --------------------------- | ----------- | ------------------------------------ |
| Click detection accuracy    | 27/38       | correct triggers / intended triggers |
| False positive rate         | —           | during still/horizontal motion       |
| Per-click latency (ms)      | —           | push-to-HUD indication               |
| Processing frame rate (FPS) | —           | during side-by-side visualization    |


---

## 7 Analysis and Discussion

- Accuracy of fingertip/gesture detection:
    - Four-finger counting (excluding thumb) is robust to thumb occlusion/rotation;  
    - In stereo, $d>0$ and $|\Delta y|<50$ constraints significantly reduce mismatches.
- Performance:
    - Resolution and display scaling most directly improve FPS;  
    - Disable auto exposure/gain to avoid frame-to-frame brightness jitter that harms tracking;  
    - Optional: lower detection frequency or use template tracking in the second view.
- Reliability:
    - Cooldowns (1.0 s / 4 frames) reduce false triggers markedly (single-cam observed ~73% drop);  
    - Rolling baseline + relative surge is more stable than absolute thresholds across distances.
- Challenges and mitigations:
    1) Low light: CLAHE and gain tuning;  
    2) Busy background: hand-region validity via aspect ratio/shape cues;  
    3) Motion blur: exponential moving average / short-window smoothing.

---

## 8 Conclusion and Future Work

With low-cost hardware, we demonstrate:
- Stable slide navigation with a single camera (>90% overall accuracy sample);  
- A natural, disparity-based “push-to-click” stereo interaction;  
- Practical anti-mistouch design and clear HUD feedback.

Next steps:
- Richer depth gestures (drag/hover/double-click);  
- Cross-platform input backends and broader app mappings;  
- Multi-hand/multi-user personalization and adaptive parameters.

---

## 9 References

1. Lugaresi, C., et al. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.  
2. Zhang, F., et al. (2020). MediaPipe Hands: On-device Real-time Hand Tracking. arXiv:2006.10214.  
3. Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.  
4. Microsoft (2021). Windows API Reference: keyboard-input functions.  
5. Basler pypylon SDK Documentation.

---

**Project Repository:** https://github.com/Mallika-wy/iavi2025

