#!/usr/bin/env python3
"""
Advanced Neural Style Transfer Implementation
High-performance style transfer with optimized loss functions and GPU acceleration
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import argparse
import numpy as np
from tqdm import tqdm
import os


class VGGFeatureExtractor(nn.Module):
    """Optimized VGG19 feature extractor for style transfer"""
    
    def __init__(self):
        super(VGGFeatureExtractor, self).__init__()
        vgg = models.vgg19(pretrained=True).features
        
        # Define layer mappings for content and style features
        self.content_layers = ['conv_4']
        self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        
        # Build feature extraction network
        self.features = nn.Sequential()
        conv_count = 0
        
        for i, layer in enumerate(vgg):
            if isinstance(layer, nn.Conv2d):
                conv_count += 1
                name = f'conv_{conv_count}'
            elif isinstance(layer, nn.ReLU):
                name = f'relu_{conv_count}'
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f'pool_{conv_count}'
            
            self.features.add_module(name, layer)
            
            # Stop after conv_5 for efficiency
            if conv_count == 5:
                break
    
    def forward(self, x):
        features = {}
        for name, layer in self.features.named_children():
            x = layer(x)
            if name in self.content_layers or name in self.style_layers:
                features[name] = x
        return features


class StyleLoss(nn.Module):
    """Gram matrix based style loss"""
    
    def __init__(self):
        super(StyleLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
    
    def gram_matrix(self, features):
        batch_size, channels, height, width = features.size()
        features = features.view(batch_size * channels, height * width)
        gram = torch.mm(features, features.t())
        return gram.div(batch_size * channels * height * width)
    
    def forward(self, input_features, target_features):
        input_gram = self.gram_matrix(input_features)
        target_gram = self.gram_matrix(target_features)
        return self.mse_loss(input_gram, target_gram)


class ContentLoss(nn.Module):
    """Perceptual content loss"""
    
    def __init__(self):
        super(ContentLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, input_features, target_features):
        return self.mse_loss(input_features, target_features)


class PerceptualLoss(nn.Module):
    """Combined perceptual loss for style transfer"""
    
    def __init__(self, content_weight=1e5, style_weight=1e10):
        super(PerceptualLoss, self).__init__()
        self.feature_extractor = VGGFeatureExtractor()
        self.content_loss = ContentLoss()
        self.style_loss = StyleLoss()
        self.content_weight = content_weight
        self.style_weight = style_weight
        
        # Freeze VGG parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, input_img, content_img, style_img):
        input_features = self.feature_extractor(input_img)
        content_features = self.feature_extractor(content_img)
        style_features = self.feature_extractor(style_img)
        
        # Content loss
        content_loss = 0
        for layer in self.feature_extractor.content_layers:
            content_loss += self.content_loss(input_features[layer], content_features[layer])
        
        # Style loss
        style_loss = 0
        for layer in self.feature_extractor.style_layers:
            style_loss += self.style_loss(input_features[layer], style_features[layer])
        
        total_loss = (self.content_weight * content_loss + 
                     self.style_weight * style_loss)
        
        return total_loss, content_loss, style_loss


class NeuralStyleTransfer:
    """Main style transfer class with optimization pipeline"""
    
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
        self.loss_fn = PerceptualLoss().to(self.device)
    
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
    
    def optimize_image(self, content_img, style_img, num_iterations=1000, lr=0.01):
        """Optimize input image for style transfer"""
        # Initialize with content image
        input_img = content_img.clone().requires_grad_(True)
        
        # Use LBFGS optimizer for better convergence
        optimizer = optim.LBFGS([input_img], lr=lr, max_iter=20)
        
        pbar = tqdm(range(num_iterations), desc="Style Transfer")
        
        for iteration in pbar:
            def closure():
                optimizer.zero_grad()
                total_loss, content_loss, style_loss = self.loss_fn(
                    input_img, content_img, style_img
                )
                total_loss.backward()
                return total_loss
            
            optimizer.step(closure)
            
            # Update progress bar
            if iteration % 50 == 0:
                with torch.no_grad():
                    total_loss, content_loss, style_loss = self.loss_fn(
                        input_img, content_img, style_img
                    )
                    pbar.set_postfix({
                        'Total': f'{total_loss.item():.2e}',
                        'Content': f'{content_loss.item():.2e}',
                        'Style': f'{style_loss.item():.2e}'
                    })
        
        return input_img.detach()
    
    def transfer_style(self, content_path, style_path, output_path, 
                      num_iterations=1000, lr=0.01):
        """Main style transfer function"""
        print(f"Loading images...")
        content_img = self.load_image(content_path)
        style_img = self.load_image(style_path)
        
        print(f"Starting optimization on {self.device}...")
        result_img = self.optimize_image(content_img, style_img, 
                                       num_iterations, lr)
        
        print(f"Saving result to {output_path}")
        self.save_image(result_img, output_path)
        print("Style transfer completed!")


def main():
    parser = argparse.ArgumentParser(description='Neural Style Transfer')
    parser.add_argument('--content', required=True, help='Content image path')
    parser.add_argument('--style', required=True, help='Style image path')
    parser.add_argument('--output', required=True, help='Output image path')
    parser.add_argument('--size', type=int, default=512, help='Image size')
    parser.add_argument('--iterations', type=int, default=1000, help='Optimization iterations')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--device', default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Initialize style transfer
    style_transfer = NeuralStyleTransfer(device=args.device, image_size=args.size)
    
    # Perform style transfer
    style_transfer.transfer_style(
        content_path=args.content,
        style_path=args.style,
        output_path=args.output,
        num_iterations=args.iterations,
        lr=args.lr
    )


if __name__ == '__main__':
    main()