---
title: Carcinoma Classification - OxML 2023 Cases
summary: Histopathology image classification using pretrained CNNs and cross-validation.
tags:
  - Deep Learning
  - OxML
date: '2023-06-01T00:00:00Z'

# Optional external URL for project (replaces project detail page).
external_link: ''
url: /project/OxML2023/


links:
  - icon: github
    icon_pack: fab
    name: Project Code
    url: https://github.com/Armanasq/The-Health-and-Medicine-OxML-competition-track
  - icon: kaggle
    icon_pack: fab
    name: Project Code
    url: https://www.kaggle.com/code/armanasgharpoor1993/ensemble-learning-k-fold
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


This project records the 2023 OxML Health and Medicine competition approach to carcinoma classification in HES-stained histopathology images. The implementation uses pretrained convolutional backbones, stratified cross-validation, class weighting and ensemble predictions.

The [repository](https://github.com/Armanasq/The-Health-and-Medicine-OxML-competition-track) contains the original competition notebook and its reproduction requirements. The [Kaggle notebook](https://www.kaggle.com/code/armanasgharpoor1993/ensemble-learning-k-fold) contains the historical competition implementation.

The experiment is a competition study on limited labelled data. Image-level validation is not evidence of patient-level independence or clinical diagnostic performance. No clinical deployment is claimed.
