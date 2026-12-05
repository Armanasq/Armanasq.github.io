---
title: "Autonomous quadruped navigation"
summary: "ROS 2, Gazebo and Nav2: sensor-based odometry and a recorded indoor navigation mission."
type: project
date: '2026-12-05'
tags:
  - Robotics
  - State Estimation
links:
  - icon: github
    icon_pack: fab
    name: Source and evidence
    url: https://github.com/Armanasq/go2-nav-sim
image:
  caption: "[Original experimental figure](https://github.com/Armanasq/go2-nav-sim/blob/dc638e380831cd54b92f2a7804415d397dceb9c5/docs/img/c00-00-go2-render.png)"
  focal_point: Smart
---

The simulation separates robot dynamics and sensor drivers from odometry, localization, planning and control. LiDAR and IMU measurements feed the estimation pipeline. AMCL receives an initial simulator reference pose and subsequently uses sensor measurements; simulator ground truth is retained for evaluation.

The documented demonstration covers three repetitions of a known-map indoor mission. This is evidence for the recorded configuration, not physical hardware deployment or arbitrary-world performance.

[Project documentation and simulation demonstrations](https://armanasq.github.io/go2-nav-sim/) · [Source and results](https://github.com/Armanasq/go2-nav-sim)
