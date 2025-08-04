#!/usr/bin/env python3
"""
Real-time Neural Style Transfer for webcam/video processing
Optimized for live performance with FastStyleTransfer network
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np
import argparse
import time
from threading import Thread
import queue


class ResidualBlock(nn.Module):
    """Residual block for style transfer network"""
    
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.norm1 = nn.InstanceNorm2d(channels)
        self.norm2 = nn.InstanceNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return out + residual


class FastStyleTransferNet(nn.Module):
    """Fast feedforward style transfer network"""
    
    def __init__(self):
        super(FastStyleTransferNet, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 9, padding=4),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks
        self.residual_blocks = nn.Sequential(
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 3, 9, padding=4),
            nn.Tanh()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        residual_out = self.residual_blocks(encoded)
        decoded = self.decoder(residual_out)
        return decoded


class RealTimeStyleTransfer:
    """Real-time style transfer processor"""
    
    def __init__(self, model_path=None, device='cuda', input_size=256):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.input_size = input_size
        
        # Initialize model
        self.model = FastStyleTransferNet().to(self.device)
        
        if model_path and torch.cuda.is_available():
            self.model.load_state_dict(torch.load(model_path))
        
        self.model.eval()
        
        # Preprocessing transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.inverse_transform = transforms.Compose([
            transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                               std=[1/0.229, 1/0.224, 1/0.225]),
            transforms.Clamp(0, 1)
        ])
        
        # Threading for frame processing
        self.frame_queue = queue.Queue(maxsize=5)
        self.result_queue = queue.Queue(maxsize=5)
        self.processing = False
    
    def preprocess_frame(self, frame):
        """Preprocess OpenCV frame for neural network"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        tensor = self.transform(frame_rgb).unsqueeze(0)
        return tensor.to(self.device)
    
    def postprocess_frame(self, tensor, original_shape):
        """Convert tensor back to OpenCV frame"""
        # Denormalize and convert to numpy
        image = self.inverse_transform(tensor.squeeze(0).cpu())
        image = image.permute(1, 2, 0).numpy()
        image = (image * 255).astype(np.uint8)
        
        # Resize back to original shape
        image = cv2.resize(image, (original_shape[1], original_shape[0]))
        
        # Convert RGB back to BGR
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    def process_frame(self, frame):
        """Process single frame through style transfer"""
        original_shape = frame.shape[:2]
        
        # Preprocess
        input_tensor = self.preprocess_frame(frame)
        
        # Style transfer
        with torch.no_grad():
            styled_tensor = self.model(input_tensor)
        
        # Postprocess
        styled_frame = self.postprocess_frame(styled_tensor, original_shape)
        
        return styled_frame
    
    def frame_processor_worker(self):
        """Worker thread for processing frames"""
        while self.processing:
            try:
                frame = self.frame_queue.get(timeout=0.1)
                styled_frame = self.process_frame(frame)
                
                # Put result in queue (drop oldest if full)
                if self.result_queue.full():
                    try:
                        self.result_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                self.result_queue.put(styled_frame)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Processing error: {e}")
    
    def start_camera_processing(self, camera_id=0, display=True):
        """Start real-time camera processing"""
        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open camera {camera_id}")
        
        # Start processing thread
        self.processing = True
        processor_thread = Thread(target=self.frame_processor_worker)
        processor_thread.daemon = True
        processor_thread.start()
        
        print("Starting real-time style transfer...")
        print("Press 'q' to quit, 's' to save current frame")
        
        fps_counter = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Add frame to processing queue (drop oldest if full)
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                self.frame_queue.put(frame.copy())
                
                # Display results
                if display:
                    # Show original frame
                    cv2.imshow('Original', frame)
                    
                    # Show styled frame if available
                    try:
                        styled_frame = self.result_queue.get_nowait()
                        cv2.imshow('Styled', styled_frame)
                        
                        # FPS calculation
                        fps_counter += 1
                        if fps_counter % 30 == 0:
                            elapsed = time.time() - start_time
                            fps = fps_counter / elapsed
                            print(f"Processing FPS: {fps:.1f}")
                    
                    except queue.Empty:
                        pass
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and not self.result_queue.empty():
                    try:
                        styled_frame = self.result_queue.queue[-1]  # Get latest frame
                        timestamp = int(time.time())
                        filename = f"styled_frame_{timestamp}.jpg"
                        cv2.imwrite(filename, styled_frame)
                        print(f"Saved frame: {filename}")
                    except:
                        print("Could not save frame")
        
        finally:
            self.processing = False
            cap.release()
            cv2.destroyAllWindows()
    
    def process_video(self, input_path, output_path):
        """Process video file"""
        cap = cv2.VideoCapture(input_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Processing video: {total_frames} frames at {fps} FPS")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                styled_frame = self.process_frame(frame)
                out.write(styled_frame)
                
                frame_count += 1
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    progress = frame_count / total_frames * 100
                    eta = (elapsed / frame_count) * (total_frames - frame_count)
                    print(f"Progress: {progress:.1f}% | ETA: {eta:.1f}s")
        
        finally:
            cap.release()
            out.release()
            print(f"Video processing completed: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Real-time Neural Style Transfer')
    parser.add_argument('--camera', type=int, default=0, help='Camera ID')
    parser.add_argument('--model', help='Pre-trained model path')
    parser.add_argument('--input-video', help='Input video path')
    parser.add_argument('--output-video', help='Output video path')
    parser.add_argument('--size', type=int, default=256, help='Processing size')
    parser.add_argument('--device', default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Initialize style transfer
    style_transfer = RealTimeStyleTransfer(
        model_path=args.model,
        device=args.device,
        input_size=args.size
    )
    
    if args.input_video and args.output_video:
        # Process video file
        style_transfer.process_video(args.input_video, args.output_video)
    else:
        # Start camera processing
        style_transfer.start_camera_processing(camera_id=args.camera)


if __name__ == '__main__':
    main()