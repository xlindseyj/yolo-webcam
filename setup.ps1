# YOLO Webcam AI - Windows Setup Script
# This script sets up the complete Python environment for GPU-accelerated object detection

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "YOLO Webcam AI - Setup Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Python not found! Please install Python 3.8+ from python.org" -ForegroundColor Red
    exit 1
}

# Check pip
Write-Host "Checking pip..." -ForegroundColor Yellow
try {
    $pipVersion = pip --version 2>&1
    Write-Host "✓ pip installed" -ForegroundColor Green
} catch {
    Write-Host "✗ pip not found!" -ForegroundColor Red
    exit 1
}

# Check GPU
Write-Host ""
Write-Host "Checking NVIDIA GPU..." -ForegroundColor Yellow
try {
    $gpuInfo = nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1
    Write-Host "✓ GPU detected: $gpuInfo" -ForegroundColor Green
    $hasGPU = $true
} catch {
    Write-Host "⚠ No NVIDIA GPU detected. Will install CPU version." -ForegroundColor Yellow
    $hasGPU = $false
}

# Upgrade pip
Write-Host ""
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install requirements
Write-Host ""
Write-Host "Installing Python packages..." -ForegroundColor Yellow
pip install -r requirements.txt

# Install PyTorch with GPU support if available
if ($hasGPU) {
    Write-Host ""
    Write-Host "Installing PyTorch with CUDA 12.1 support..." -ForegroundColor Yellow
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
} else {
    Write-Host ""
    Write-Host "Installing PyTorch (CPU version)..." -ForegroundColor Yellow
    pip install torch torchvision
}

# Verify installation
Write-Host ""
Write-Host "Verifying installation..." -ForegroundColor Yellow
python -c "import cv2; import torch; from ultralytics import YOLO; print('✓ All packages installed successfully!')"

# Check CUDA
if ($hasGPU) {
    Write-Host ""
    Write-Host "Checking CUDA availability..." -ForegroundColor Yellow
    python -c "import torch; print(f'✓ CUDA Available: {torch.cuda.is_available()}'); print(f'✓ GPU: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else '⚠ CUDA not available')"
}

# Test camera
Write-Host ""
Write-Host "Testing webcam..." -ForegroundColor Yellow
python -c "import cv2; cap = cv2.VideoCapture(0); print('✓ Webcam is accessible!' if cap.isOpened() else '⚠ Webcam not found'); cap.release()"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "To run the app:" -ForegroundColor Yellow
Write-Host "  npm start" -ForegroundColor White
Write-Host "  OR" -ForegroundColor White
Write-Host "  python yolo_webcam_app.py" -ForegroundColor White
Write-Host ""
