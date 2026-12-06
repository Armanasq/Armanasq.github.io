---
title: Deep Learning based Inertial Attitude Estimation
summary: Generalizable end-to-end deep learning frameworks for real-time attitude estimation using 6DoF inertial measurement units
tags:
  - Deep Learning
date: '2023-04-27T00:00:00Z'
url: /project/deep-attitude/
# Optional external URL for project (replaces project detail page).
external_link: ''



links:
  - icon: github
    icon_pack: fab
    name: Project Code
    url: https://github.com/Armanasq/End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU
url_code: ''
url_pdf: ''
url_slides: ''
url_video: ''

# Slides (optional).
#   Associate this project with Markdown slides.
#   Simply enter your slide deck's filename without extension.
#   E.g. `slides = "example-slides"` references `content/slides/example-slides.md`.
#   Otherwise, set `slides = ""`.

---


Research implementation accompanying *Generalizable end-to-end deep learning frameworks for real-time attitude estimation using 6DoF inertial measurement units*, Measurement, 2023.

The model uses accelerometer and gyroscope windows, a sampling-frequency input and quaternion regression. Convolutional and bidirectional recurrent layers extract temporal features. The six-axis paper does not require magnetometer measurements. The published architecture and stored model artifact are available in the linked repository.

A centered window and bidirectional recurrence introduce observation latency; the reported inference runtime is not by itself a measurement of end-to-end causal latency. See the article for the original evaluation across datasets and motion conditions.

[Published article](https://doi.org/10.1016/j.measurement.2023.113105) · [Preprint](https://arxiv.org/abs/2302.06037) · [Research code and model](https://github.com/Armanasq/End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU) · [Archived release](https://doi.org/10.5281/zenodo.7850047).
