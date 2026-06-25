# WGAN-GP Face Generator

## Overview
This project implements a **Wasserstein Generative Adversarial Network with Gradient Penalty (WGAN-GP)** using **PyTorch** to generate realistic **256×256 human face images**. The model uses a deep convolutional Generator and Critic, gradient penalty for stable training, and evaluates image quality using **Fréchet Inception Distance (FID)** and **Inception Score (IS)**.

## Features
- WGAN-GP architecture
- 256×256 face generation
- Stable adversarial training
- Automatic checkpointing
- Image sampling during training
- FID & Inception Score evaluation
- CPU and GPU support

## Technologies
- Python
- PyTorch
- TorchVision
- TorchMetrics
- Pillow
- tqdm

## Dataset
This project uses the CelebA dataset.

Kaggle:
https://www.kaggle.com/datasets/jessicali9530/celeba-dataset

Official:
https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html

Place the extracted images inside:

```
data_dir/
    000001.jpg
    000002.jpg
    ...
```

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python first_version_copy.py --data_dir ./data_dir --epochs 200
```

## Evaluation
- Fréchet Inception Distance (FID)
- Inception Score (IS)

## License
MIT License