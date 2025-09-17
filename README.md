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

## Usage Tutorial

### Prerequisites

- Python 3.8+
- OpenCV 4.5+
- PaddlePaddle 2.4+
- CUDA (optional, for GPU acceleration)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/LowContrastLineOCR.git
cd LowContrastLineOCR
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Quick Start

#### 1. Import Car Images

Use the built-in import tool to add your car images:

```bash
python import_car_images.py
```

Follow the interactive prompts to:
- Import images from a folder
- Create labels template
- Process images with different enhancements

#### 2. Basic Usage

```python
from src.data.data_loader import VehicleImageLoader
from src.enhancement.pipeline import EnhancementPipeline
from src.ocr.paddle_ocr import PaddleOCRWrapper

# Load car images
loader = VehicleImageLoader('data/raw/')
images = loader.load_images()

# Create enhancement pipeline
pipeline = EnhancementPipeline()
pipeline.add_clahe(clip_limit=2.0, tile_grid_size=(8, 8))
pipeline.add_gamma_correction(gamma=1.2)

# Initialize OCR
ocr = PaddleOCRWrapper(use_angle_cls=True, lang='ch')

# Process images
for image_data in images:
    # Apply enhancement
    enhanced_image = pipeline.process(image_data['image_bgr'])
    
    # Recognize text
    result = ocr.recognize(enhanced_image)
    print(f"Recognized text: {result['texts']}")
```

#### 3. Generate Synthetic Data

```python
from src.data.synthetic_generator import SyntheticGenerator

# Generate low-contrast samples
generator = SyntheticGenerator()
samples = generator.generate_samples(
    num_samples=1000,
    target_delta_e_ranges=[(0, 3), (3, 5), (5, 10), (10, 20)]
)

# Save samples
generator.save_samples(samples, 'data/synthetic/')
```

#### 4. Run Evaluation

```python
from src.evaluation.analyzer import EvaluationAnalyzer

# Create analyzer
analyzer = EvaluationAnalyzer()

# Run comprehensive evaluation
results = analyzer.evaluate(
    images=images,
    ground_truth=ground_truth_labels,
    ocr_model=ocr,
    enhancement_pipeline=pipeline,
    delta_e_values=delta_e_values
)

# Generate report
report_path = analyzer.generate_report(results)
print(f"Report saved to: {report_path}")
```

#### 5. Model Fine-tuning

```python
from src.ocr.fine_tuning import FineTuningManager

# Initialize fine-tuning manager
fine_tuning_manager = FineTuningManager()

# Prepare data
train_loader, val_loader, test_loader = fine_tuning_manager.prepare_data(
    data_dir='data/processed',
    label_file='data/labels/train_labels.txt'
)

# Fine-tune model
history = fine_tuning_manager.fine_tune_model(
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=100,
    learning_rate=0.001
)
```

### Advanced Usage

#### Custom Enhancement Pipeline

```python
# Create custom pipeline
pipeline = EnhancementPipeline()

# Add specific enhancements
pipeline.add_clahe(clip_limit=3.0, tile_grid_size=(4, 4))
pipeline.add_gamma_correction(gamma=1.5)
pipeline.add_lab_enhancement(l_alpha=1.5, a_alpha=1.2, b_alpha=1.2)

# Use preset configurations
pipeline.create_preset_pipeline('low_contrast')  # Optimized for very low contrast
pipeline.optimize_for_ocr()  # OCR-optimized settings
```

#### Batch Processing

```python
# Process multiple images
enhanced_images = pipeline.process_batch(images)

# Batch OCR recognition
results = ocr.recognize_batch(enhanced_images)
```

#### Visualization

```python
from src.utils.visualization import VisualizationUtils

viz = VisualizationUtils()

# Display image comparison
viz.display_image_comparison(
    [original_image, enhanced_image],
    ['Original', 'Enhanced']
)

# Show OCR results
viz.display_ocr_results(image, ocr_result)
```

### Configuration

Edit `config/config.yaml` to customize settings:

```yaml
# Image enhancement settings
enhancement:
  clahe:
    clip_limit: 2.0
    tile_grid_size: [8, 8]
  
  gamma:
    default_gamma: 1.2
    gamma_range: [0.5, 2.0]
  
  lab:
    l_channel_alpha: 1.2
    a_channel_alpha: 1.1
    b_channel_alpha: 1.1

# OCR settings
ocr:
  paddle_ocr:
    use_angle_cls: true
    lang: "ch"
    use_gpu: false
```

### Examples and Demos

Run the provided examples:

```bash
# Simple demonstration
python simple_demo.py

# Working demonstration with evaluation
python working_demo.py

# Car image processing example
python car_image_example.py
```

## Technical Details

### Enhancement Algorithms

1. **CLAHE**: Local contrast enhancement with noise control
2. **Gamma Correction**: Non-linear brightness adjustment
3. **Lab Enhancement**: Independent luminance/chrominance processing
4. **Combined Pipeline**: Sequential application of multiple methods

### Evaluation Metrics

- **Accuracy**: Exact match accuracy
- **CER**: Character Error Rate
- **WER**: Word Error Rate
- **Similarity**: Text similarity using sequence matching
- **ΔE Analysis**: Performance across contrast levels

### Performance Optimization

- **GPU Support**: CUDA acceleration for faster processing
- **Batch Processing**: Efficient multi-image processing
- **Memory Management**: Optimized for large datasets
- **Model Caching**: Reduced initialization overhead

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or suggestions, please open an issue or contact the project maintainers.