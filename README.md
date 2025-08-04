# Neural Style Transfer PyTorch

Advanced implementation of Neural Style Transfer using PyTorch with real-time processing capabilities, multiple style fusion, and comprehensive GPU optimization.

## Features

- **Real-time Style Transfer**: Optimized for live video processing
- **Multiple Style Fusion**: Blend multiple artistic styles simultaneously
- **GPU Acceleration**: CUDA optimization with mixed precision training
- **Batch Processing**: Handle multiple images efficiently
- **Custom Loss Functions**: Perceptual, style, and content loss implementations
- **Pre-trained Models**: Ready-to-use models for instant results
- **CLI Interface**: Easy command-line usage
- **Web Interface**: Flask-based web application

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Basic style transfer
python style_transfer.py --content input.jpg --style style.jpg --output result.jpg

# Real-time webcam processing
python realtime_transfer.py --style style.jpg --camera 0

# Multiple style fusion
python multi_style.py --content input.jpg --styles style1.jpg style2.jpg --weights 0.6 0.4

# Start web interface
python web_app.py
```

## Model Architecture

- **VGG19 Feature Extractor**: Pre-trained backbone for feature extraction
- **Custom Loss Network**: Optimized perceptual loss computation
- **Transformer Network**: Fast feed-forward style transfer
- **Attention Mechanisms**: Enhanced style feature learning

## Performance

- **Speed**: 30+ FPS on RTX 3080 for 512x512 images
- **Memory**: Optimized for 4GB+ VRAM
- **Quality**: State-of-the-art perceptual quality metrics

## License

MIT License