<!-- ---
title: CDCN Face Anti Spoofing
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
--- -->

# CDCN++ Face Anti-Spoofing Web Application

An end-to-end, multi-face Presentation Attack Detection (PAD) application powered by the **CDCN++** model checkpoint (`best_cdcnpp.pth`), based on CVPR 2020: *"Searching Central Difference Convolutional Networks for Face Anti-Spoofing"*.

## Features
- **Central Difference Convolution (CDC)** with parameter $\theta = 0.7$
- **Multi-face real-time detection** via OpenCV Haar Cascades
- **Direct camera input** with colorized JET 3D depth map reconstruction
- **Adjustable decision threshold** (Default: 0.56)

## Deployment

### Hugging Face Spaces (Recommended)
1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces).
2. Choose **Docker** as the Space SDK.
3. Push this repository or connect your GitHub repository.
4. Hugging Face Spaces will automatically build and serve the application on free HTTPS with 16GB RAM.

### Local Docker
```bash
docker build -t cdcn-anti-spoofing .
docker run -p 7860:7860 cdcn-anti-spoofing
```
Access at `http://localhost:7860`.
