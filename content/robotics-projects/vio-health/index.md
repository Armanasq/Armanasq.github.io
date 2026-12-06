---
title: "Detecting visual-inertial estimator failure"
summary: "A preregistered EuRoC study comparing physical consistency, covariance, feature count and spectral diagnostics."
type: project
date: '2026-12-05'
tags:
  - Robotics
  - State Estimation
links:
  - icon: github
    icon_pack: fab
    name: Source and evidence
    url: https://github.com/Armanasq/vio-health-monitor-ros2
image:
  caption: "[Original experimental figure](https://github.com/Armanasq/vio-health-monitor-ros2/blob/cbc1c27e6dd169dc2c23cda37ad9e3580f9172bf/figs/auroc_test.png)"
  focal_point: Smart
---

The ROS 2 experimental harness injects camera faults into OpenVINS replay and evaluates candidate failure indicators on held-out EuRoC runs. The study distinguishes estimator-health classification from the estimator's underlying pose accuracy.

The independent inertial tilt check did not outperform the strongest internal diagnostic on the held-out runs. The reported negative result and the preregistered evaluation remain part of the project record.

[Preregistration and evaluation](https://github.com/Armanasq/vio-health-monitor-ros2)
