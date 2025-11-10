# Gesture Recognition and Virtual Interaction System

A camera-based interaction suite for slide navigation and virtual clicking. The system combines MediaPipe Hands, OpenCV, and Basler industrial cameras to enable natural, low-cost human–computer interaction.

## 1) Overview

- Problem
  - Traditional presentations rely on clickers; advanced interaction devices are costly.
  - Need for natural, touchless control that works with commodity cameras.
- Approach
  - Leverage visual hand cues from a single or stereo camera setup.
  - Map robust, low-latency gesture signals to system interactions (page navigation and virtual clicks).
- Core Technologies
  - MediaPipe Hands for 21-point hand landmarks
  - OpenCV for image handling and visualization
  - Basler cameras (pypylon SDK) for reliable stereo input
  - Windows input synthesis for page navigation
- Key Design Principles
  - Real-time performance with lightweight models and practical constraints
  - Anti-mistouch safety via thresholds, confidence gating, and cooldowns
  - Clear feedback through overlays and on-screen HUD

## 2) Single Camera Gesture Recognition

- Goal
  - Control slide navigation (Page Up/Down) using simple, reliable hand motions.
- Method (high level)
  - Capture camera frames and mirror for natural interaction.
  - Detect hand landmarks with MediaPipe Hands (single-hand, real-time settings).
  - Finger-state logic: estimate extended fingers by comparing fingertip vs. PIP joint vertical positions (index/middle/ring/pinky). Thumb is excluded for robustness.
  - Motion-based gesture: when 2+ fingers are extended, track the palm/wrist vertical position to infer up/down motion; map to page up/down.
- Robustness & Safety
  - Confidence gating: act only when landmarks are confidently detected.
  - Displacement threshold: trigger only if the vertical movement exceeds a distance threshold.
  - Temporal cooldown: prevent rapid repeated triggers.
  - Visual feedback: finger count, threshold lines, and state labels.
- Practical Hints
  - Use moderate frame scaling to improve speed.
  - Stabilize lighting; disable automatic camera effects that cause flicker or lag.

## 3) Stereo Camera Virtual Touchpad

- Goal
  - Emulate a “click” gesture by measuring fingertip depth change using stereo disparity.
- Stereo Setup
  - Two Basler cameras provide synchronized frames (RGB8). Frames are converted to BGR for OpenCV.
  - Typical camera settings: RGB8 pixel format; manual exposure and gain for stability.
- Method (disparity-based click)
  - Detect index fingertip (landmark 8) in both left and right images.
  - Geometry constraints for reliable pairing:
    - Positive horizontal disparity: disparity = x_left − x_right > 0
    - Vertical alignment: |y_left − y_right| within a narrow band
    - Confidence gating on both views
  - Temporal baseline and detection:
    - Maintain a short history buffer of disparities.
    - Compute a rolling baseline (mean of recent frames).
    - Trigger a click when current disparity increases beyond the baseline by a threshold ("closer" to cameras).
    - Apply a short cooldown period to avoid multiple triggers from one motion.
- Feedback & UI
  - Side-by-side display with “Left Cam” and “Right Cam” labels.
  - Fingertip markers and coordinates on each view.
  - HUD with Disparity, Confidence, and Click count; bold on-screen message on detection.
  - Adaptive down-scaling of the combined view to fit the screen.
- Practical Hints
  - Keep the hand roughly level across both views to satisfy the y-alignment constraint.
  - If devices enumerate inconsistently, validate which camera is “left/right” by checking disparity sign.
  - For performance: reduce resolution, stabilize exposure, and adjust the detection interval.

## 4) Summary

- What Works
  - Real-time hand landmark tracking for robust gesture control.
  - Reliable mapping from simple finger/palm states to navigation commands.
  - Stereo disparity turns a forward finger push into an intuitive virtual click.
- Why It’s Practical
  - Low hardware cost and portable setup; no special wearable required.
  - Safety features (thresholds, confidence checks, cooldowns) reduce false triggers.
  - Clear UI feedback shortens the learning curve and aids debugging.
- Next Steps
  - Depth-aware gestures (e.g., drag, hover) with refined disparity models.
  - Cross-platform input back-ends and broader application integrations.
  - Optional multi-hand and multi-gesture support with adaptive personalization.
