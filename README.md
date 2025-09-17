# LowContrastLineOCR

A comprehensive OCR optimization system designed for low-contrast character recognition in automotive factory environments.

## Introduction

### Background Story

During my internship visit to the final assembly workshop, my mentor shared a critical production challenge: many vehicles have color schemes where the text/character colors perfectly match the body paint colors. This creates a significant problem for the production line's camera-based OCR systems, which fail to recognize or misidentify important data such as model numbers, VIN codes, and barcodes. These recognition failures prevent timely data upload to the backend systems, leading to production line stoppages or speed reductions.

Unable to continue investigating this issue during my internship, I found the problem fascinating and decided to tackle it independently. This project represents my attempt to solve this real-world industrial challenge through computer vision and machine learning techniques.

### Problem Statement

In automotive production lines, vehicle model numbers, VIN codes, barcodes, and QR codes need to be automatically recognized and uploaded through cameras. However, when character colors are similar to vehicle body colors (same color family, low contrast), OCR models are prone to recognition errors, leading to process tracking failures.

This project builds a **low-contrast character/QR code recognition optimization system** that first establishes a baseline using pre-trained OCR models, then combines image enhancement and few-shot fine-tuning to improve recognition accuracy in low-contrast scenarios.

### Project Motivation

The inspiration for this project came from witnessing firsthand the real-world impact of technical challenges in industrial settings. The production line efficiency directly depends on reliable data capture, and when OCR systems fail due to low contrast issues, it affects:

- **Production throughput**: Line stoppages reduce overall efficiency
- **Data integrity**: Missing or incorrect data affects quality tracking
- **Operational costs**: Manual intervention and rework increase costs
- **System reliability**: Frequent failures reduce trust in automated systems

This project aims to provide a robust solution that can be easily integrated into existing production line systems, helping automotive manufacturers maintain high efficiency while ensuring accurate data capture.

### Key Challenges Addressed

- **Low contrast scenarios**: Characters with similar colors to background
- **Industrial environment**: Noisy, varying lighting conditions
- **Real-time requirements**: Fast processing for production line integration
- **Multi-language support**: Chinese and English text recognition

## Core Features

### 1. Data Preparation
- **Real vehicle image loading**: Support for actual production line images
- **Synthetic data generation**: Generate low-contrast character samples with controlled ΔE color difference
- **Multi-format support**: JPG, PNG, BMP, TIFF image formats
- **Metadata management**: Image statistics and labeling support

### 2. Image Enhancement Pipeline
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Local contrast enhancement with noise control
- **Gamma Correction**: Non-linear brightness adjustment for better visibility
- **Lab Color Space Enhancement**: Independent luminance and chrominance channel processing
- **Modular Pipeline**: Combinable enhancement methods with flexible configuration
- **Preset Configurations**: Optimized settings for different contrast scenarios

### 3. OCR Recognition
- **PaddleOCR Integration**: Pre-trained model support with high accuracy
- **Multi-language Support**: Chinese, English, and mixed language recognition
- **Fine-tuning Capability**: Custom model training for specific scenarios
- **Batch Processing**: Efficient processing of multiple images
- **Confidence Scoring**: Recognition confidence metrics for quality assessment

### 4. Evaluation & Analysis
- **Comprehensive Metrics**: Accuracy, CER (Character Error Rate), WER (Word Error Rate)
- **ΔE Bucket Analysis**: Performance evaluation across different contrast levels
- **Enhancement Comparison**: Before vs. after enhancement performance analysis
- **Ablation Studies**: Individual component contribution analysis
- **Visualization Tools**: Image comparison and result visualization

### 5. Advanced Features
- **Few-shot Fine-tuning**: Custom model training with limited data
- **Model Export**: Inference model generation for deployment
- **Real-time Processing**: Optimized for production line integration
- **Configurable Parameters**: YAML-based configuration management

## Project Structure

```
LowContrastLineOCR/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   └── config.yaml                 # Configuration settings
├── data/
│   ├── raw/                        # Original vehicle images
│   ├── synthetic/                  # Generated low-contrast samples
│   ├── processed/                  # Preprocessed data
│   └── labels/                     # Annotation files
├── src/
│   ├── data/
│   │   ├── data_loader.py          # Vehicle image loader
│   │   └── synthetic_generator.py  # Synthetic data generator
│   ├── enhancement/
│   │   ├── clahe.py               # CLAHE enhancement
│   │   ├── gamma.py               # Gamma correction
│   │   ├── lab_enhancement.py     # Lab color space enhancement
│   │   └── pipeline.py            # Enhancement pipeline
│   ├── ocr/
│   │   ├── paddle_ocr.py          # PaddleOCR wrapper
│   │   └── fine_tuning.py         # Model fine-tuning
│   ├── evaluation/
│   │   ├── metrics.py             # Evaluation metrics
│   │   └── analyzer.py            # Result analysis
│   └── utils/
│       ├── color_utils.py         # Color processing utilities
│       └── visualization.py       # Visualization tools
├── experiments/
│   ├── baseline/                  # Baseline experiments
│   ├── enhancement/               # Enhancement experiments
│   └── fine_tuning/              # Fine-tuning experiments
├── models/
│   ├── pretrained/               # Pre-trained models
│   └── fine_tuned/              # Fine-tuned models
├── notebooks/
│   └── data_exploration.ipynb    # Data analysis notebooks
├── scripts/
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation script
│   └── demo.py                   # Demo script
├── import_car_images.py          # Car image import tool
├── car_image_example.py          # Usage examples
├── working_demo.py               # Working demonstration
└── simple_demo.py                # Simple demonstration
```
