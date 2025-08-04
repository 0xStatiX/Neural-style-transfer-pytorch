#!/usr/bin/env python3
"""
Multi-Style Neural Style Transfer
Blend multiple artistic styles with controllable weights
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
import argparse
import numpy as np
from tqdm import tqdm
import os
from style_transfer import VGGFeatureExtractor, StyleLoss, ContentLoss


class MultiStyleLoss(nn.Module):
    """Loss function for multi-style transfer"""
    
    def __init__(self, content_weight=1e5, style_weight=1e10):
        super(MultiStyleLoss, self).__init__()
        self.feature_extractor = VGGFeatureExtractor()
        self.content_loss = ContentLoss()
        self.style_loss = StyleLoss()
        self.content_weight = content_weight
        self.style_weight = style_weight
        
        # Freeze VGG parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, input_img, content_img, style_imgs, style_weights):
        input_features = self.feature_extractor(input_img)
        content_features = self.feature_extractor(content_img)
        
        # Content loss
        content_loss = 0
        for layer in self.feature_extractor.content_layers:
            content_loss += self.content_loss(input_features[layer], content_features[layer])
        
        # Multi-style loss
        total_style_loss = 0
        for style_img, weight in zip(style_imgs, style_weights):
            style_features = self.feature_extractor(style_img)
            style_loss = 0
            
            for layer in self.feature_extractor.style_layers:
                style_loss += self.style_loss(input_features[layer], style_features[layer])
            
            total_style_loss += weight * style_loss
        
        total_loss = (self.content_weight * content_loss + 
                     self.style_weight * total_style_loss)
        
        return total_loss, content_loss, total_style_loss


class AdaptiveStyleBlender(nn.Module):
    """Adaptive blending of multiple style features"""
    
    def __init__(self, feature_dim=512):
        super(AdaptiveStyleBlender, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 4),
            nn.ReLU(),
            nn.Linear(feature_dim // 4, 1),
            nn.Sigmoid()
        )
    
    def forward(self, style_features, content_features):
        # Compute attention weights based on content
        batch_size, channels, height, width = content_features.shape
        content_flat = content_features.view(batch_size, channels, -1).mean(dim=2)
        
        blended_features = torch.zeros_like(content_features)
        total_weight = 0
        
        for style_feat in style_features:
            # Compute adaptive weight
            style_flat = style_feat.view(batch_size, channels, -1).mean(dim=2)
            similarity = torch.cosine_similarity(content_flat, style_flat, dim=1)
            weight = self.attention(style_flat).squeeze()
            
            blended_features += weight.view(-1, 1, 1, 1) * style_feat
            total_weight += weight.view(-1, 1, 1, 1)
        
        return blended_features / (total_weight + 1e-8)


class MultiStyleTransfer:
    """Multi-style transfer with advanced blending"""
    
    def __init__(self, device='cuda', image_size=512):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.image_size = image_size
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.inverse_transform = transforms.Compose([
            transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                               std=[1/0.229, 1/0.224, 1/0.225]),
            transforms.Clamp(0, 1)
        ])
        
        # Initialize loss function
        self.loss_fn = MultiStyleLoss().to(self.device)
        self.style_blender = AdaptiveStyleBlender().to(self.device)
    
    def load_image(self, image_path):
        """Load and preprocess image"""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def save_image(self, tensor, path):
        """Save tensor as image"""
        image = self.inverse_transform(tensor.squeeze(0).cpu())
        image = transforms.ToPILImage()(image)
        image.save(path)
    
    def normalize_weights(self, weights):
        """Normalize style weights to sum to 1"""
        weights = np.array(weights)
        return weights / weights.sum()
    
    def create_style_interpolation(self, style_imgs, weights, steps=10):
        """Create smooth interpolation between styles"""
        interpolated_styles = []
        
        for i in range(steps):
            alpha = i / (steps - 1)
            
            # Interpolate weights
            interp_weights = []
            for j, weight in enumerate(weights):
                if j == 0:
                    interp_weights.append(weight * (1 - alpha) + weights[-1] * alpha)
                else:
                    interp_weights.append(weight)
            
            interp_weights = self.normalize_weights(interp_weights)
            interpolated_styles.append(interp_weights)
        
        return interpolated_styles
    
    def optimize_multi_style(self, content_img, style_imgs, style_weights, 
                           num_iterations=1000, lr=0.01, adaptive_blending=False):
        """Optimize image for multi-style transfer"""
        # Normalize weights
        style_weights = self.normalize_weights(style_weights)
        
        # Initialize with content image
        input_img = content_img.clone().requires_grad_(True)
        
        # Optimizer
        optimizer = optim.LBFGS([input_img], lr=lr, max_iter=20)
        
        # Adaptive blending parameters
        if adaptive_blending:
            blend_optimizer = optim.Adam(self.style_blender.parameters(), lr=0.001)
        
        pbar = tqdm(range(num_iterations), desc="Multi-Style Transfer")
        
        for iteration in pbar:
            def closure():
                optimizer.zero_grad()
                if adaptive_blending:
                    blend_optimizer.zero_grad()
                
                total_loss, content_loss, style_loss = self.loss_fn(
                    input_img, content_img, style_imgs, style_weights
                )
                
                total_loss.backward()
                return total_loss
            
            optimizer.step(closure)
            
            if adaptive_blending and iteration % 10 == 0:
                blend_optimizer.step()
            
            # Update progress bar
            if iteration % 50 == 0:
                with torch.no_grad():
                    total_loss, content_loss, style_loss = self.loss_fn(
                        input_img, content_img, style_imgs, style_weights
                    )
                    pbar.set_postfix({
                        'Total': f'{total_loss.item():.2e}',
                        'Content': f'{content_loss.item():.2e}',
                        'Style': f'{style_loss.item():.2e}',
                        'Weights': [f'{w:.2f}' for w in style_weights]
                    })
        
        return input_img.detach()
    
    def transfer_multi_style(self, content_path, style_paths, style_weights, 
                           output_path, num_iterations=1000, lr=0.01,
                           adaptive_blending=False, create_interpolation=False):
        """Main multi-style transfer function"""
        print(f"Loading content image: {content_path}")
        content_img = self.load_image(content_path)
        
        print(f"Loading {len(style_paths)} style images...")
        style_imgs = [self.load_image(path) for path in style_paths]
        
        if len(style_weights) != len(style_paths):
            raise ValueError("Number of weights must match number of style images")
        
        print(f"Style weights: {style_weights}")
        print(f"Normalized weights: {self.normalize_weights(style_weights)}")
        
        if create_interpolation:
            print("Creating style interpolation sequence...")
            interpolation_weights = self.create_style_interpolation(style_weights, 10)
            
            for i, weights in enumerate(interpolation_weights):
                print(f"Processing interpolation step {i+1}/10...")
                result_img = self.optimize_multi_style(
                    content_img, style_imgs, weights, 
                    num_iterations//2, lr, adaptive_blending
                )
                
                interp_path = output_path.replace('.jpg', f'_interp_{i:02d}.jpg')
                self.save_image(result_img, interp_path)
        
        print(f"Starting multi-style optimization on {self.device}...")
        result_img = self.optimize_multi_style(
            content_img, style_imgs, style_weights, 
            num_iterations, lr, adaptive_blending
        )
        
        print(f"Saving result to {output_path}")
        self.save_image(result_img, output_path)
        print("Multi-style transfer completed!")
        
        return result_img


def create_style_grid(content_path, style_paths, output_dir, grid_size=5):
    """Create a grid of different style combinations"""
    style_transfer = MultiStyleTransfer()
    
    os.makedirs(output_dir, exist_ok=True)
    
    num_styles = len(style_paths)
    
    # Generate weight combinations
    import itertools
    
    weight_combinations = []
    for i in range(grid_size):
        for j in range(grid_size):
            # Create different weight distributions
            if num_styles == 2:
                w1 = i / (grid_size - 1)
                w2 = 1 - w1
                weights = [w1, w2]
            else:
                # Random weights for more than 2 styles
                weights = np.random.dirichlet(np.ones(num_styles))
            
            weight_combinations.append(weights)
    
    # Generate grid
    for idx, weights in enumerate(weight_combinations):
        output_path = os.path.join(output_dir, f'grid_{idx:02d}.jpg')
        print(f"Generating grid image {idx+1}/{len(weight_combinations)}")
        
        style_transfer.transfer_multi_style(
            content_path, style_paths, weights, output_path,
            num_iterations=300  # Reduced for grid generation
        )


def main():
    parser = argparse.ArgumentParser(description='Multi-Style Neural Style Transfer')
    parser.add_argument('--content', required=True, help='Content image path')
    parser.add_argument('--styles', required=True, nargs='+', help='Style image paths')
    parser.add_argument('--weights', required=True, nargs='+', type=float, 
                       help='Style weights (must sum to 1)')
    parser.add_argument('--output', required=True, help='Output image path')
    parser.add_argument('--size', type=int, default=512, help='Image size')
    parser.add_argument('--iterations', type=int, default=1000, help='Optimization iterations')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--device', default='cuda', help='Device to use')
    parser.add_argument('--adaptive', action='store_true', help='Use adaptive blending')
    parser.add_argument('--interpolation', action='store_true', help='Create interpolation sequence')
    parser.add_argument('--grid', help='Create style combination grid in this directory')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    if args.grid:
        # Generate style grid
        create_style_grid(args.content, args.styles, args.grid)
    else:
        # Initialize multi-style transfer
        style_transfer = MultiStyleTransfer(device=args.device, image_size=args.size)
        
        # Perform multi-style transfer
        style_transfer.transfer_multi_style(
            content_path=args.content,
            style_paths=args.styles,
            style_weights=args.weights,
            output_path=args.output,
            num_iterations=args.iterations,
            lr=args.lr,
            adaptive_blending=args.adaptive,
            create_interpolation=args.interpolation
        )


if __name__ == '__main__':
    main()