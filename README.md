# YOLO Webcam Object Detection App

Real-time object detection using YOLOv8 and your webcam feed.

## Features

- 🎥 Live webcam feed with real-time object detection
- 🤖 YOLOv8 AI model for accurate object recognition
- � **GPU acceleration support** (CUDA) for blazing fast inference
- �📊 FPS counter, detection count, and GPU memory usage display
- 🎯 Adjustable confidence threshold
- 🎨 Color-coded bounding boxes for different object classes
- ⚡ Optimized for performance with 8GB GPU support

## Requirements

- Python 3.8 or higher
- Node.js 14+ (for npm scripts - optional but recommended)
- Webcam connected to your computer
- Windows/Linux/macOS
- **GPU Recommended**: NVIDIA RTX 2000 Ada Generation (8GB) with CUDA 12.8 ✅

## Installation

### Quick Setup (Recommended for NVIDIA RTX 2000 Ada with CUDA 12.8)

Using npm scripts for easy setup:

```powershell
# Install everything with GPU support (CUDA 12.1+)
npm run install:gpu

# Run the app
npm start
```

### Manual Installation

1. Clone this repository or download the files

2. Install the required packages:
```powershell
pip install -r requirements.txt
```

This will install:
- `opencv-python` - For webcam access and image processing
- `ultralytics` - YOLOv8 model framework
- `numpy` - Numerical operations
- `torch` & `torchvision` - PyTorch for GPU acceleration

### GPU Support (Recommended)

For **NVIDIA GPU acceleration** (much faster), install PyTorch with CUDA:

```powershell
# For CUDA 12.1+ (Your RTX 2000 Ada with CUDA 12.8)
npm run install:gpu
# OR manually:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# For older CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Check your CUDA version:
```powershell
npm run check:gpu
# OR manually:
nvidia-smi
```

Verify PyTorch can see your GPU:
```powershell
npm run check:cuda
```

The app will automatically detect and use your GPU if available!

### All Available Commands

```powershell
npm run install:gpu      # Install with GPU support (CUDA 12.1+)
npm run install:cpu      # Install CPU-only version
npm start                # Run the application
npm run check:gpu        # Check GPU status with nvidia-smi
npm run check:cuda       # Verify CUDA and PyTorch installation
npm run info             # Show complete system information
npm run test:camera      # Test if webcam is accessible
npm run upgrade          # Upgrade all packages
npm run help             # Show all available commands
```

## Usage

### Quick Start

```powershell
# Using npm (recommended)
npm start

# Or directly with Python
python yolo_webcam_app.py
```

**Note:** The app is configured to use camera index 1 (USB camera) by default. To use a different camera, edit `yolo_webcam_app.py` and change the `camera_index` parameter in the `main()` function:
- `camera_index=0` - Integrated webcam
- `camera_index=1` - USB camera (default)
- `camera_index=2` - Third camera

The first time you run it, the app will automatically download the YOLOv8 model (about 6MB for the nano version).

### First Time Setup

```powershell
# 1. Check if everything is ready
npm run info

# 2. Install with GPU support
npm run install:gpu

# 3. Verify GPU is detected
npm run check:cuda

# 4. Run the app
npm start
```

### Controls

- **Press 'q'** - Quit the application
- **Press '+'** - Increase confidence threshold (shows fewer, more confident detections)
- **Press '-'** - Decrease confidence threshold (shows more detections)

## YOLO Models

The app uses YOLOv8n (nano) by default. With GPU acceleration, you can use larger models for better accuracy:

- `yolov8n.pt` - Nano (fastest, ~6MB) ⚡ **Recommended for CPU**
- `yolov8s.pt` - Small (~22MB) ⚡ **Recommended for GPU**
- `yolov8m.pt` - Medium (~52MB) 🎯 **Great balance with 8GB GPU**
- `yolov8l.pt` - Large (~87MB) 🎯 **High accuracy with 8GB GPU**
- `yolov8x.pt` - Extra Large (~136MB, most accurate)

**With your 8GB GPU**, you can comfortably run the Medium or Large models for significantly better accuracy while maintaining real-time performance!

## What Can It Detect?

YOLOv8 can detect 80 different object classes from the COCO dataset, including:
- People
- Vehicles (car, truck, bus, motorcycle, bicycle)
- Animals (cat, dog, bird, horse, etc.)
- Common objects (chair, table, laptop, phone, bottle, etc.)
- And many more!

## Troubleshooting

### Webcam not opening
- Make sure no other application is using your webcam
- Try changing the camera index in the code: `cv2.VideoCapture(1)` instead of `0`
- Check if your webcam is properly connected

### Low FPS / Slow performance
- Make sure GPU acceleration is working (check for "GPU detected" message)
- Install PyTorch with CUDA support (see GPU Support section)
- Use the nano or small model if on CPU
- Lower the camera resolution in the code
- Close other applications using your GPU

### GPU not detected
- Install PyTorch with CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
- Update NVIDIA drivers from [nvidia.com/drivers](https://www.nvidia.com/drivers)
- Verify CUDA installation: `nvidia-smi` in terminal

### Module not found errors
- Make sure you installed all requirements: `pip install -r requirements.txt`
- Try upgrading pip: `pip install --upgrade pip`

## License

This project uses the YOLOv8 model from Ultralytics, which is licensed under AGPL-3.0.

## Credits

- YOLOv8 by [Ultralytics](https://github.com/ultralytics/ultralytics)
- OpenCV for video capture and display
