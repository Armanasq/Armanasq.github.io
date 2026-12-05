---
title: "Recovering an Oxford Spires reference trajectory"
summary: "Rigid-frame recovery and independent scan-to-map verification for Christ Church 01."
type: project
date: '2026-12-05'
tags:
  - Robotics
  - State Estimation
links:
  - icon: github
    icon_pack: fab
    name: Source and evidence
    url: https://github.com/Armanasq/oxford-spires-cc01-ground-truth
image:
  caption: "[Original experimental figure](https://github.com/Armanasq/oxford-spires-cc01-ground-truth/blob/03234e44a7c9bf204430deb54efa5aa73e667525/figs/fig2_residual_vs_time.png)"
  focal_point: Smart
---

Christ Church 01's withdrawn reference trajectory was expressed in an older map frame. The recovery estimates a single rigid transform and tests its consistency across the sequence, including independent map-registration residuals and a control trajectory.

The experiment assesses agreement with the public terrestrial laser-scanner map; it is not an independent measurement of absolute physical pose error.

[Dataset issue and context](https://github.com/ori-drs/oxford_spires_dataset/issues/55) · [Recovery code and validation](https://github.com/Armanasq/oxford-spires-cc01-ground-truth)
