#!/usr/bin/env python3
"""
Ki-67 Simple Training Script for VS Code + i7 Processor
=======================================================

Simplified training script that addresses the 2.57:1 bias ratio discovered
in the dataset analysis. Optimized for immediate training start.

Key Features:
- Handles 2.57:1 bias (72% negative, 28% positive)
- i7 CPU optimized (EfficientNet-B2, 224x224, batch size 8)
- Uses corrected labels from bias analysis
- Expected training time: 2-4 hours
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import timm
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score
import time
from datetime import datetime

class SimpleKi67Dataset(Dataset):
    """Simple dataset loader with bias correction"""
    
    def __init__(self, split='train', transform=None):
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []
        
        self.load_data()
    
    def load_data(self):
        """Load data using corrected labels"""
        
        # Load corrected labels
        corrected_labels_file = Path("corrected_labels.json")
        if corrected_labels_file.exists():
            print(f"📂 Loading corrected labels for {self.split}...")
            with open(corrected_labels_file, 'r') as f:
                data = json.load(f)
            
            if self.split in data:
                dataset_path = Path("Ki67_Dataset_for_Colab")
                images_dir = dataset_path / "images" / self.split
                
                for item in data[self.split]:
                    # Add .png extension if not present
                    img_name = item['image_name']
                    if not img_name.endswith('.png'):
                        img_name = img_name + '.png'
                    
                    img_path = images_dir / img_name
                    if img_path.exists():
                        self.images.append(str(img_path))
                        self.labels.append(item['corrected_label'])
                
                pos_count = sum(self.labels)
                neg_count = len(self.labels) - pos_count
                print(f"   ✅ {len(self.images)} samples loaded")
                if len(self.labels) > 0:
                    print(f"   Positive: {pos_count} ({pos_count/len(self.labels)*100:.1f}%)")
                    print(f"   Negative: {neg_count} ({neg_count/len(self.labels)*100:.1f}%)")
                else:
                    print("   ⚠️  No samples loaded - check image paths")
            else:
                print(f"❌ Split '{self.split}' not found in corrected labels")
        else:
            print(f"❌ Corrected labels file not found")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            image = Image.open(self.images[idx]).convert('RGB')
            label = self.labels[idx]
            
            if self.transform:
                image = self.transform(image)
            
            return image, torch.tensor(label, dtype=torch.float32)
        except:
            # Fallback for corrupted images
            return torch.zeros((3, 224, 224)), torch.tensor(0.0)

def create_transforms():
    """Create CPU-optimized transforms"""
    
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_model():
    """Main training function"""
    
    print("🚀 Starting Ki-67 Training on i7 CPU with Bias Correction")
    print("=" * 60)
    
    # Device
    device = torch.device('cpu')
    print(f"🖥️  Device: {device}")
    
    # Create transforms
    train_transform, val_transform = create_transforms()
    print("✅ Transforms created")
    
    # Create datasets
    train_dataset = SimpleKi67Dataset('train', train_transform)
    val_dataset = SimpleKi67Dataset('validation', val_transform)
    
    if len(train_dataset) == 0:
        print("❌ No training data found")
        return
    
    # Calculate class weights for bias correction (2.57:1 ratio)
    labels = [train_dataset[i][1].item() for i in range(len(train_dataset))]
    pos_count = sum(labels)
    neg_count = len(labels) - pos_count
    
    # Weight ratio for bias correction
    pos_weight_ratio = neg_count / pos_count if pos_count > 0 else 1.0
    print(f"📊 Class weight ratio: {pos_weight_ratio:.3f}")
    
    # Create data loaders (i7 optimized)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    
    print(f"✅ Data loaders created")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Validation batches: {len(val_loader)}")
    
    # Create model (CPU efficient)
    print("🏗️  Creating EfficientNet-B2 model...")
    model = timm.create_model('efficientnet_b2', pretrained=True, num_classes=1)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model created: {total_params:,} parameters")
    
    # Loss function with class weights
    pos_weight = torch.tensor(pos_weight_ratio)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Optimizer (CPU optimized)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    print("✅ Training setup complete")
    print(f"🎯 Starting training for 25 epochs...")
    print(f"⏱️  Expected time: 2-4 hours")
    
    # Training loop
    best_val_acc = 0.0
    start_time = time.time()
    
    for epoch in range(25):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_targets = []
        
        print(f"\nEpoch {epoch+1}/25:")
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            targets = targets.unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Store predictions
            preds = (torch.sigmoid(outputs) > 0.5).float()
            train_preds.extend(preds.cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            
            # Progress
            if (batch_idx + 1) % max(1, len(train_loader) // 3) == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                targets = targets.unsqueeze(1)
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
        
        # Calculate metrics
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        train_acc = accuracy_score(train_targets, train_preds) * 100
        val_acc = accuracy_score(val_targets, val_preds) * 100
        
        train_balanced = balanced_accuracy_score(train_targets, train_preds) * 100
        val_balanced = balanced_accuracy_score(val_targets, val_preds) * 100
        
        val_precision = precision_score(val_targets, val_preds, zero_division=0) * 100
        val_recall = recall_score(val_targets, val_preds, zero_division=0) * 100
        val_f1 = f1_score(val_targets, val_preds, zero_division=0) * 100
        
        epoch_time = time.time() - epoch_start
        
        # Print results
        print(f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}%, Balanced: {train_balanced:.1f}%")
        print(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}%, Balanced: {val_balanced:.1f}%")
        print(f"  Val Precision: {val_precision:.1f}%, Recall: {val_recall:.1f}%, F1: {val_f1:.1f}%")
        print(f"  Time: {epoch_time:.1f}s")
        
        # Update scheduler
        scheduler.step(val_balanced)
        
        # Save best model
        if val_balanced > best_val_acc:
            best_val_acc = val_balanced
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'val_accuracy': val_acc,
                'val_balanced_accuracy': val_balanced,
                'pos_weight_ratio': pos_weight_ratio
            }, 'best_ki67_model.pth')
            print(f"  🏆 New best balanced accuracy: {best_val_acc:.1f}%")
        
        # Progress update
        elapsed = time.time() - start_time
        remaining = (elapsed / (epoch + 1)) * (25 - epoch - 1)
        print(f"  Progress: {epoch+1}/25, Elapsed: {elapsed/3600:.1f}h, Remaining: {remaining/3600:.1f}h")
    
    total_time = time.time() - start_time
    
    print(f"\n🎉 Training completed in {total_time/3600:.1f} hours!")
    print(f"🏆 Best validation balanced accuracy: {best_val_acc:.1f}%")
    print(f"💾 Best model saved as: best_ki67_model.pth")
    
    return best_val_acc

if __name__ == "__main__":
    train_model()