#!/usr/bin/env python3
"""
Training script for Fast Style Transfer Network
Train feedforward networks for real-time style transfer
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from PIL import Image
import argparse
import os
from tqdm import tqdm
import numpy as np
from style_transfer import VGGFeatureExtractor, StyleLoss, ContentLoss
from realtime_transfer import FastStyleTransferNet


class ContentDataset(Dataset):
    """Dataset for content images (COCO or similar)"""
    
    def __init__(self, data_dir, transform=None, image_size=256):
        self.data_dir = data_dir
        self.image_size = image_size
        self.transform = transform or transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Collect all image files
        self.image_files = []
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_files.append(os.path.join(root, file))
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        try:
            image_path = self.image_files[idx]
            image = Image.open(image_path).convert('RGB')
            return self.transform(image)
        except:
            # Return random tensor if image loading fails
            return torch.randn(3, self.image_size, self.image_size)


class FastStyleTrainer:
    """Trainer for fast style transfer networks"""
    
    def __init__(self, style_image_path, content_weight=1e5, style_weight=1e10, 
                 tv_weight=1e-7, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.tv_weight = tv_weight
        
        # Load and preprocess style image
        self.style_transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        style_image = Image.open(style_image_path).convert('RGB')
        self.style_image = self.style_transform(style_image).unsqueeze(0).to(self.device)
        
        # Initialize networks
        self.style_transfer_net = FastStyleTransferNet().to(self.device)
        self.feature_extractor = VGGFeatureExtractor().to(self.device)
        
        # Freeze VGG parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        # Loss functions
        self.content_loss = ContentLoss()
        self.style_loss = StyleLoss()
        
        # Extract style features once
        with torch.no_grad():
            self.style_features = self.feature_extractor(self.style_image)
    
    def total_variation_loss(self, img):
        """Compute total variation loss for smoothness"""
        batch_size, channels, height, width = img.size()
        
        tv_h = torch.pow(img[:, :, 1:, :] - img[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(img[:, :, :, 1:] - img[:, :, :, :-1], 2).sum()
        
        return (tv_h + tv_w) / (batch_size * channels * height * width)
    
    def compute_loss(self, generated_img, content_img):
        """Compute combined loss for style transfer"""
        # Extract features
        generated_features = self.feature_extractor(generated_img)
        content_features = self.feature_extractor(content_img)
        
        # Content loss
        content_loss = 0
        for layer in self.feature_extractor.content_layers:
            content_loss += self.content_loss(
                generated_features[layer], 
                content_features[layer]
            )
        
        # Style loss
        style_loss = 0
        for layer in self.feature_extractor.style_layers:
            style_loss += self.style_loss(
                generated_features[layer], 
                self.style_features[layer].expand_as(generated_features[layer])
            )
        
        # Total variation loss
        tv_loss = self.total_variation_loss(generated_img)
        
        # Combined loss
        total_loss = (self.content_weight * content_loss + 
                     self.style_weight * style_loss + 
                     self.tv_weight * tv_loss)
        
        return total_loss, content_loss, style_loss, tv_loss
    
    def train(self, content_dataset, epochs=2, batch_size=4, lr=1e-3, 
              save_interval=1000, checkpoint_dir='checkpoints'):
        """Train the fast style transfer network"""
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Data loader
        dataloader = DataLoader(content_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=4, drop_last=True)
        
        # Optimizer
        optimizer = optim.Adam(self.style_transfer_net.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
        
        self.style_transfer_net.train()
        
        global_step = 0
        
        for epoch in range(epochs):
            epoch_loss = 0
            epoch_content_loss = 0
            epoch_style_loss = 0
            epoch_tv_loss = 0
            
            pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            
            for batch_idx, content_batch in enumerate(pbar):
                content_batch = content_batch.to(self.device)
                
                # Generate styled images
                generated_batch = self.style_transfer_net(content_batch)
                
                # Compute loss
                total_loss, content_loss, style_loss, tv_loss = self.compute_loss(
                    generated_batch, content_batch
                )
                
                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
                # Update metrics
                epoch_loss += total_loss.item()
                epoch_content_loss += content_loss.item()
                epoch_style_loss += style_loss.item()
                epoch_tv_loss += tv_loss.item()
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{total_loss.item():.2e}',
                    'Content': f'{content_loss.item():.2e}',
                    'Style': f'{style_loss.item():.2e}',
                    'TV': f'{tv_loss.item():.2e}',
                    'LR': f'{optimizer.param_groups[0]["lr"]:.2e}'
                })
                
                # Save checkpoint
                if global_step % save_interval == 0:
                    checkpoint_path = os.path.join(
                        checkpoint_dir, 
                        f'style_transfer_step_{global_step}.pth'
                    )
                    torch.save({
                        'model_state_dict': self.style_transfer_net.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'step': global_step,
                        'epoch': epoch,
                        'loss': total_loss.item()
                    }, checkpoint_path)
                    
                    print(f"\nCheckpoint saved: {checkpoint_path}")
                
                global_step += 1
            
            # End of epoch
            avg_loss = epoch_loss / len(dataloader)
            avg_content_loss = epoch_content_loss / len(dataloader)
            avg_style_loss = epoch_style_loss / len(dataloader)
            avg_tv_loss = epoch_tv_loss / len(dataloader)
            
            print(f"\nEpoch {epoch+1} completed:")
            print(f"  Average Loss: {avg_loss:.2e}")
            print(f"  Content Loss: {avg_content_loss:.2e}")
            print(f"  Style Loss: {avg_style_loss:.2e}")
            print(f"  TV Loss: {avg_tv_loss:.2e}")
            
            # Step scheduler
            scheduler.step()
            
            # Save epoch checkpoint
            epoch_checkpoint_path = os.path.join(
                checkpoint_dir, 
                f'style_transfer_epoch_{epoch+1}.pth'
            )
            torch.save({
                'model_state_dict': self.style_transfer_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch + 1,
                'loss': avg_loss
            }, epoch_checkpoint_path)
        
        # Save final model
        final_model_path = os.path.join(checkpoint_dir, 'final_style_transfer.pth')
        torch.save(self.style_transfer_net.state_dict(), final_model_path)
        print(f"Final model saved: {final_model_path}")
        
        return final_model_path


def create_sample_images(model_path, content_dir, output_dir, device='cuda'):
    """Create sample images using trained model"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model = FastStyleTransferNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Transform
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    inverse_transform = transforms.Compose([
        transforms.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                           std=[1/0.229, 1/0.224, 1/0.225]),
        transforms.Clamp(0, 1)
    ])
    
    # Process sample images
    content_files = [f for f in os.listdir(content_dir) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:10]
    
    for filename in content_files:
        try:
            # Load and process image
            image_path = os.path.join(content_dir, filename)
            image = Image.open(image_path).convert('RGB')
            
            input_tensor = transform(image).unsqueeze(0).to(device)
            
            # Generate styled image
            with torch.no_grad():
                styled_tensor = model(input_tensor)
            
            # Save result
            styled_image = inverse_transform(styled_tensor.squeeze(0).cpu())
            styled_image = transforms.ToPILImage()(styled_image)
            
            output_path = os.path.join(output_dir, f'styled_{filename}')
            styled_image.save(output_path)
            
            print(f"Generated: {output_path}")
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")


def main():
    parser = argparse.ArgumentParser(description='Train Fast Style Transfer Network')
    parser.add_argument('--style', required=True, help='Style image path')
    parser.add_argument('--content-dir', required=True, help='Content images directory')
    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--content-weight', type=float, default=1e5, help='Content loss weight')
    parser.add_argument('--style-weight', type=float, default=1e10, help='Style loss weight')
    parser.add_argument('--tv-weight', type=float, default=1e-7, help='Total variation loss weight')
    parser.add_argument('--checkpoint-dir', default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--save-interval', type=int, default=1000, help='Save interval')
    parser.add_argument('--device', default='cuda', help='Device to use')
    parser.add_argument('--sample-dir', help='Generate sample images in this directory')
    
    args = parser.parse_args()
    
    # Validate paths
    if not os.path.exists(args.style):
        raise FileNotFoundError(f"Style image not found: {args.style}")
    
    if not os.path.exists(args.content_dir):
        raise FileNotFoundError(f"Content directory not found: {args.content_dir}")
    
    print(f"🎨 Training Fast Style Transfer")
    print(f"📱 Device: {args.device}")
    print(f"🖼️ Style: {args.style}")
    print(f"📁 Content: {args.content_dir}")
    
    # Create dataset
    content_dataset = ContentDataset(args.content_dir)
    print(f"📊 Dataset size: {len(content_dataset)} images")
    
    # Initialize trainer
    trainer = FastStyleTrainer(
        style_image_path=args.style,
        content_weight=args.content_weight,
        style_weight=args.style_weight,
        tv_weight=args.tv_weight,
        device=args.device
    )
    
    # Train model
    final_model_path = trainer.train(
        content_dataset=content_dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_interval=args.save_interval,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Generate sample images
    if args.sample_dir:
        print(f"🎯 Generating sample images...")
        create_sample_images(
            model_path=final_model_path,
            content_dir=args.content_dir,
            output_dir=args.sample_dir,
            device=args.device
        )
    
    print(f"✅ Training completed! Model saved: {final_model_path}")


if __name__ == '__main__':
    main()