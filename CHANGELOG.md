# Changelog

All notable changes to this project will be documented in this file.

## [1.1.0] - 2025-12-16

### Added
- GPU acceleration support with CUDA
- Automatic GPU detection and model loading on CUDA devices
- Real-time GPU memory usage monitoring in UI
- Device indicator (CPU/GPU) in info panel
- Support for NVIDIA RTX 2000 Ada Generation (8GB) with CUDA 12.8
- package.json with npm scripts for easy environment setup
- Automated setup script (setup.ps1) for Windows
- .npmrc configuration for PowerShell integration
- Comprehensive npm commands for installation, testing, and verification
- Enhanced README with npm workflow instructions
- GPU-specific installation commands and troubleshooting

### Changed
- Updated requirements.txt to include PyTorch and torchvision
- Expanded info panel to show GPU information
- Improved documentation for GPU setup and CUDA versions
- Recommended larger models (medium/large) for GPU users

### Fixed
- Better error handling for GPU detection failures
- Fallback to CPU if GPU not available

## [1.0.0] - 2025-12-16

### Added
- Initial release of YOLO Webcam Object Detection App
- Real-time object detection using YOLOv8
- Live webcam feed display
- Bounding boxes and labels for detected objects
- FPS counter and detection count display
- Adjustable confidence threshold with keyboard controls
- Color-coded bounding boxes for different object classes
- Support for multiple YOLO model sizes
- Comprehensive README with installation and usage instructions
