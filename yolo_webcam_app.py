"""
YOLO Webcam Object Detection App
Real-time object detection using YOLOv8 and webcam feed with GPU acceleration
"""

import cv2
from ultralytics import YOLO
import numpy as np
import torch


class YOLOWebcamApp:
    def __init__(self, model_name='yolov8n.pt', use_gpu=True, camera_index=1):
        """
        Initialize the YOLO Webcam Application
        
        Args:
            model_name (str): YOLO model to use (yolov8n.pt is the fastest/smallest)
                            Options: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
            use_gpu (bool): Whether to use GPU acceleration if available
            camera_index (int): Camera index to use (0=integrated, 1=USB, etc.)
        """
        # Check GPU availability
        self.device = 'cpu'
        if use_gpu and torch.cuda.is_available():
            self.device = 'cuda'
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"✓ GPU detected: {gpu_name}")
            print(f"✓ GPU Memory: {gpu_memory:.1f} GB")
            print(f"✓ CUDA Version: {torch.version.cuda}")
        else:
            print("⚠ GPU not available or not enabled. Using CPU.")
            if use_gpu and not torch.cuda.is_available():
                print("  To use GPU, make sure you have:")
                print("  1. NVIDIA GPU with CUDA support")
                print("  2. PyTorch with CUDA installed")
                print("  3. Latest NVIDIA drivers")
        
        print(f"\nLoading YOLO model on {self.device.upper()}...")
        self.model = YOLO(model_name)
        
        # Move model to GPU if available
        if self.device == 'cuda':
            self.model.to(self.device)
        
        print(f"Model {model_name} loaded successfully on {self.device.upper()}!")
        
        # Initialize webcam
        print(f"\nInitializing webcam (camera index {camera_index})...")
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            print(f"Failed to open camera {camera_index}")
            # Try alternative cameras if the specified one fails
            alt_cameras = [0, 1, 2] if camera_index not in [0, 1, 2] else [i for i in [0, 1, 2] if i != camera_index]
            for alt_cam in alt_cameras:
                print(f"Trying camera {alt_cam}...")
                self.cap = cv2.VideoCapture(alt_cam)
                if self.cap.isOpened():
                    camera_index = alt_cam
                    print(f"✓ Successfully opened camera {alt_cam}")
                    break
            
        if not self.cap.isOpened():
            raise RuntimeError("Could not open any webcam. Please check your camera connection.")
        
        print(f"✓ Webcam {camera_index} connected successfully!")
        self.camera_index = camera_index
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Get actual camera properties
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        
        # Test read a frame to ensure camera is working
        ret, test_frame = self.cap.read()
        if not ret or test_frame is None:
            raise RuntimeError("Camera opened but failed to read frames. Try closing other camera apps.")
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Get actual camera properties
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        
        # Test read a frame to ensure camera is working
        ret, test_frame = self.cap.read()
        if not ret or test_frame is None:
            raise RuntimeError("Camera opened but failed to read frames. Try closing other camera apps.")
        
        # Configuration
        self.confidence_threshold = 0.5
        self.window_name = "YOLO Webcam - Real-time Object Detection"
        
    def draw_boxes(self, frame, results):
        """
        Draw bounding boxes and labels on the frame
        
        Args:
            frame: Current video frame
            results: YOLO detection results
            
        Returns:
            Annotated frame
        """
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get confidence and class
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                
                # Only draw if confidence is above threshold
                if confidence >= self.confidence_threshold:
                    # Draw bounding box
                    color = self.get_color(class_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Prepare label
                    label = f"{class_name}: {confidence:.2f}"
                    
                    # Draw label background
                    (label_width, label_height), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    cv2.rectangle(
                        frame,
                        (x1, y1 - label_height - 10),
                        (x1 + label_width, y1),
                        color,
                        -1
                    )
                    
                    # Draw label text
                    cv2.putText(
                        frame,
                        label,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )
        
        return frame
    
    def get_color(self, class_id):
        """
        Generate a consistent color for each class
        
        Args:
            class_id: Class ID from YOLO
            
        Returns:
            BGR color tuple
        """
        # Use class_id to generate consistent colors
        np.random.seed(class_id)
        color = tuple(map(int, np.random.randint(0, 255, 3)))
        return color
    
    def add_info_panel(self, frame, fps, num_detections):
        """
        Add information panel to the frame
        
        Args:
            frame: Current video frame
            fps: Current FPS
            num_detections: Number of objects detected
            
        Returns:
            Frame with info panel
        """
        # Create semi-transparent overlay for info panel
        overlay = frame.copy()
        panel_height = 130 if self.device == 'cuda' else 110
        cv2.rectangle(overlay, (10, 10), (300, panel_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Add text information
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Detections: {num_detections}", (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Device: {self.device.upper()}", (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Camera: {self.camera_index}", (20, 105),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Add GPU memory usage if using CUDA
        if self.device == 'cuda':
            gpu_memory_used = torch.cuda.memory_allocated(0) / (1024**2)  # MB
            cv2.putText(frame, f"GPU Mem: {gpu_memory_used:.0f} MB", (20, 125),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return frame
    
    def run(self):
        """
        Main loop to run the webcam app
        """
        print("\nStarting webcam feed...")
        print("Press 'q' to quit")
        print("Press '+' to increase confidence threshold")
        print("Press '-' to decrease confidence threshold")
        
        # For FPS calculation
        fps = 0
        frame_count = 0
        
        try:
            while True:
                # Read frame from webcam
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    print("Failed to grab frame, retrying...")
                    continue
                
                # Run YOLO inference on GPU/CPU
                results = self.model(frame, conf=self.confidence_threshold, verbose=False, device=self.device)
                
                # Count detections
                num_detections = sum([len(r.boxes) for r in results])
                
                # Draw boxes and labels
                frame = self.draw_boxes(frame, results)
                
                # Calculate FPS
                frame_count += 1
                if frame_count % 10 == 0:
                    fps = self.cap.get(cv2.CAP_PROP_FPS)
                    if fps == 0:
                        fps = 30  # Default value
                
                # Add info panel
                frame = self.add_info_panel(frame, fps, num_detections)
                
                # Display the frame
                cv2.imshow(self.window_name, frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nQuitting...")
                    break
                elif key == ord('+') or key == ord('='):
                    self.confidence_threshold = min(1.0, self.confidence_threshold + 0.05)
                    print(f"Confidence threshold: {self.confidence_threshold:.2f}")
                elif key == ord('-') or key == ord('_'):
                    self.confidence_threshold = max(0.0, self.confidence_threshold - 0.05)
                    print(f"Confidence threshold: {self.confidence_threshold:.2f}")
                    
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            # Cleanup
            self.cap.release()
            cv2.destroyAllWindows()
            print("Application closed successfully")


def main():
    """
    Main entry point
    """
    try:
        # Create and run the app
        # Camera index: 0=Integrated webcam, 1=USB camera
        # Model options:
        # 'yolov8n.pt' - Nano (fastest, least accurate)
        # 'yolov8s.pt' - Small
        # 'yolov8m.pt' - Medium
        # 'yolov8l.pt' - Large
        # 'yolov8x.pt' - Extra large (slowest, most accurate)
        
        # With GPU, you can use larger models for better accuracy without sacrificing speed
        app = YOLOWebcamApp(model_name='yolov8n.pt', use_gpu=True, camera_index=1)
        app.run()
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure you have:")
        print("1. A working webcam connected")
        print("2. Installed all requirements: pip install -r requirements.txt")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
