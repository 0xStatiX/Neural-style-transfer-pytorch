#!/usr/bin/env python3
"""
Utility functions for Neural Style Transfer
Common operations, image processing, and helper functions
"""

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from typing import List, Tuple, Union
import json


def load_image(image_path: str, size: Tuple[int, int] = None, device: str = 'cuda') -> torch.Tensor:
    """Load image as normalized tensor"""
    image = Image.open(image_path).convert('RGB')
    
    if size:
        image = image.resize(size, Image.Lanczos)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return transform(image).unsqueeze(0).to(device)


def save_tensor_as_image(tensor: torch.Tensor, path: str):
    """Save tensor as image file"""
    # Denormalize
    denorm = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    
    image_tensor = denorm(tensor.squeeze(0).cpu()).clamp(0, 1)
    image = transforms.ToPILImage()(image_tensor)
    image.save(path, quality=95)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor to numpy array for visualization"""
    denorm = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    
    image_tensor = denorm(tensor.squeeze(0).cpu()).clamp(0, 1)
    return image_tensor.permute(1, 2, 0).numpy()


def create_image_grid(images: List[torch.Tensor], titles: List[str] = None, 
                     figsize: Tuple[int, int] = (15, 5)) -> plt.Figure:
    """Create a grid of images for visualization"""
    n_images = len(images)
    fig, axes = plt.subplots(1, n_images, figsize=figsize)
    
    if n_images == 1:
        axes = [axes]
    
    for i, (image, ax) in enumerate(zip(images, axes)):
        img_np = tensor_to_numpy(image)
        ax.imshow(img_np)
        ax.axis('off')
        
        if titles and i < len(titles):
            ax.set_title(titles[i])
    
    plt.tight_layout()
    return fig


def enhance_image_quality(image_path: str, output_path: str, 
                         sharpness: float = 1.2, contrast: float = 1.1, 
                         brightness: float = 1.0, color: float = 1.1):
    """Enhance image quality using PIL filters"""
    image = Image.open(image_path)
    
    # Apply enhancements
    image = ImageEnhance.Sharpness(image).enhance(sharpness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Color(image).enhance(color)
    
    # Apply slight unsharp mask
    image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
    
    image.save(output_path, quality=95)


def create_style_transfer_comparison(content_path: str, style_path: str, 
                                   result_path: str, output_path: str):
    """Create before/after comparison image"""
    # Load images
    content = Image.open(content_path)
    style = Image.open(style_path)
    result = Image.open(result_path)
    
    # Resize for comparison
    size = (400, 400)
    content = content.resize(size, Image.Lanczos)
    style = style.resize(size, Image.Lanczos)
    result = result.resize(size, Image.Lanczos)
    
    # Create comparison grid
    comparison = Image.new('RGB', (1200, 450), (255, 255, 255))
    
    # Paste images with labels
    comparison.paste(content, (0, 50))
    comparison.paste(style, (400, 50))
    comparison.paste(result, (800, 50))
    
    # Add simple text (you might want to use PIL.ImageDraw for better text)
    comparison.save(output_path, quality=95)


def calculate_image_stats(tensor: torch.Tensor) -> dict:
    """Calculate image statistics"""
    img_np = tensor_to_numpy(tensor)
    
    return {
        'mean': float(np.mean(img_np)),
        'std': float(np.std(img_np)),
        'min': float(np.min(img_np)),
        'max': float(np.max(img_np)),
        'shape': img_np.shape
    }


def adaptive_resize(image: Image.Image, max_size: int = 1024, 
                   min_size: int = 256) -> Image.Image:
    """Adaptively resize image maintaining aspect ratio"""
    width, height = image.size
    max_dim = max(width, height)
    min_dim = min(width, height)
    
    if max_dim > max_size:
        # Resize down
        ratio = max_size / max_dim
        new_width = int(width * ratio)
        new_height = int(height * ratio)
    elif min_dim < min_size:
        # Resize up
        ratio = min_size / min_dim
        new_width = int(width * ratio)
        new_height = int(height * ratio)
    else:
        # No resize needed
        return image
    
    return image.resize((new_width, new_height), Image.Lanczos)


def create_video_from_images(image_dir: str, output_path: str, 
                           fps: int = 30, duration: float = None):
    """Create video from sequence of images"""
    images = sorted([f for f in os.listdir(image_dir) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if not images:
        raise ValueError("No images found in directory")
    
    # Read first image to get dimensions
    first_image = cv2.imread(os.path.join(image_dir, images[0]))
    height, width, layers = first_image.shape
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Calculate frame duration if total duration is specified
    if duration:
        frame_repeats = max(1, int(duration * fps / len(images)))
    else:
        frame_repeats = 1
    
    for image_name in images:
        image_path = os.path.join(image_dir, image_name)
        frame = cv2.imread(image_path)
        
        # Add frame multiple times for duration control
        for _ in range(frame_repeats):
            video.write(frame)
    
    video.release()
    print(f"Video created: {output_path}")


def extract_color_palette(image_path: str, n_colors: int = 8) -> List[Tuple[int, int, int]]:
    """Extract dominant color palette from image"""
    from sklearn.cluster import KMeans
    
    image = Image.open(image_path).convert('RGB')
    image = image.resize((150, 150))  # Reduce size for faster processing
    
    # Convert to numpy array and reshape
    img_array = np.array(image)
    img_array = img_array.reshape(-1, 3)
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(img_array)
    
    # Get color palette
    colors = kmeans.cluster_centers_.astype(int)
    return [tuple(color) for color in colors]


def apply_color_transfer(source_path: str, target_path: str, output_path: str):
    """Apply color transfer from source to target image"""
    def rgb_to_lab(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    
    def lab_to_rgb(image):
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_LAB2RGB)
    
    # Load images
    source = cv2.imread(source_path)
    target = cv2.imread(target_path)
    
    source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
    target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    
    # Convert to LAB color space
    source_lab = rgb_to_lab(source)
    target_lab = rgb_to_lab(target)
    
    # Calculate statistics for each channel
    source_mean = np.mean(source_lab, axis=(0, 1))
    source_std = np.std(source_lab, axis=(0, 1))
    
    target_mean = np.mean(target_lab, axis=(0, 1))
    target_std = np.std(target_lab, axis=(0, 1))
    
    # Apply color transfer
    result_lab = target_lab.copy()
    for i in range(3):
        result_lab[:, :, i] = ((target_lab[:, :, i] - target_mean[i]) * 
                              (source_std[i] / target_std[i])) + source_mean[i]
    
    # Clip values and convert back to RGB
    result_lab = np.clip(result_lab, 0, 255)
    result_rgb = lab_to_rgb(result_lab)
    
    # Save result
    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_bgr)


def create_style_preview_grid(style_dir: str, output_path: str, grid_size: int = 4):
    """Create a preview grid of style images"""
    style_files = [f for f in os.listdir(style_dir) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if len(style_files) < grid_size * grid_size:
        raise ValueError(f"Need at least {grid_size * grid_size} style images")
    
    # Select random styles
    import random
    selected_styles = random.sample(style_files, grid_size * grid_size)
    
    # Create grid
    preview_size = 200
    grid_image = Image.new('RGB', (grid_size * preview_size, grid_size * preview_size))
    
    for i, style_file in enumerate(selected_styles):
        row = i // grid_size
        col = i % grid_size
        
        style_image = Image.open(os.path.join(style_dir, style_file))
        style_image = style_image.resize((preview_size, preview_size), Image.Lanczos)
        
        x = col * preview_size
        y = row * preview_size
        grid_image.paste(style_image, (x, y))
    
    grid_image.save(output_path, quality=95)
    print(f"Style preview grid created: {output_path}")


def analyze_style_transfer_quality(content_path: str, style_path: str, 
                                 result_path: str) -> dict:
    """Analyze quality metrics of style transfer result"""
    import scipy.stats
    
    def calculate_structural_similarity(img1, img2):
        """Simple SSIM calculation"""
        # Convert to grayscale
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
        
        # Calculate means
        mu1 = np.mean(gray1)
        mu2 = np.mean(gray2)
        
        # Calculate correlation
        correlation = scipy.stats.pearsonr(gray1.flatten(), gray2.flatten())[0]
        
        return correlation
    
    # Load images
    content = np.array(Image.open(content_path).convert('RGB'))
    style = np.array(Image.open(style_path).convert('RGB'))
    result = np.array(Image.open(result_path).convert('RGB'))
    
    # Resize to same size for comparison
    size = (256, 256)
    content = cv2.resize(content, size)
    style = cv2.resize(style, size)
    result = cv2.resize(result, size)
    
    # Calculate metrics
    content_similarity = calculate_structural_similarity(content, result)
    style_similarity = calculate_structural_similarity(style, result)
    
    # Color distribution analysis
    content_hist = [cv2.calcHist([content], [i], None, [256], [0, 256]) for i in range(3)]
    style_hist = [cv2.calcHist([style], [i], None, [256], [0, 256]) for i in range(3)]
    result_hist = [cv2.calcHist([result], [i], None, [256], [0, 256]) for i in range(3)]
    
    color_transfer_score = np.mean([
        cv2.compareHist(style_hist[i], result_hist[i], cv2.HISTCMP_CORREL)
        for i in range(3)
    ])
    
    return {
        'content_preservation': float(content_similarity),
        'style_transfer_quality': float(style_similarity),
        'color_transfer_score': float(color_transfer_score),
        'overall_score': float((content_similarity + style_similarity + color_transfer_score) / 3)
    }


def save_experiment_config(config: dict, output_dir: str):
    """Save experiment configuration as JSON"""
    os.makedirs(output_dir, exist_ok=True)
    config_path = os.path.join(output_dir, 'config.json')
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Configuration saved: {config_path}")


def load_experiment_config(config_path: str) -> dict:
    """Load experiment configuration from JSON"""
    with open(config_path, 'r') as f:
        return json.load(f)


class ProgressiveResize:
    """Progressive resizing for better style transfer results"""
    
    def __init__(self, sizes: List[int] = [256, 512, 1024]):
        self.sizes = sizes
    
    def __call__(self, style_transfer_func, content_img, style_img, **kwargs):
        """Apply progressive resizing during style transfer"""
        current_result = None
        
        for size in self.sizes:
            print(f"Processing at size: {size}x{size}")
            
            # Resize inputs
            content_resized = F.interpolate(content_img, size=(size, size), 
                                          mode='bilinear', align_corners=False)
            style_resized = F.interpolate(style_img, size=(size, size), 
                                        mode='bilinear', align_corners=False)
            
            # Use previous result as initialization if available
            if current_result is not None:
                kwargs['initial_image'] = F.interpolate(
                    current_result, size=(size, size), 
                    mode='bilinear', align_corners=False
                )
            
            # Apply style transfer
            current_result = style_transfer_func(
                content_resized, style_resized, **kwargs
            )
        
        return current_result


def batch_process_images(input_dir: str, output_dir: str, 
                        style_transfer_func, style_path: str, **kwargs):
    """Batch process multiple images"""
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(input_dir) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    for i, filename in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {filename}")
        
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f"styled_{filename}")
        
        try:
            style_transfer_func(
                content_path=input_path,
                style_path=style_path,
                output_path=output_path,
                **kwargs
            )
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    
    print(f"Batch processing completed. Results in: {output_dir}")


if __name__ == '__main__':
    # Example usage
    print("🛠️ Neural Style Transfer Utilities")
    print("Available functions:")
    print("- load_image() - Load and preprocess images")
    print("- save_tensor_as_image() - Save tensors as images")  
    print("- create_image_grid() - Visualization grids")
    print("- enhance_image_quality() - Image enhancement")
    print("- extract_color_palette() - Color analysis")
    print("- analyze_style_transfer_quality() - Quality metrics")
    print("- batch_process_images() - Batch processing")
    print("- ProgressiveResize - Progressive optimization")