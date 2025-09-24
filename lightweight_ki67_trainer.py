#!/usr/bin/env python3
"""
Lightweight Ki-67 Trainer for Maximum Compatibility
Uses ResNet18 for reliable training with minimal memory usage
"""

import os
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18
from pathlib import Path
import json
from datetime import datetime
import time
from PIL import Image

class LightweightKi67Dataset(Dataset):
    """Lightweight dataset for reliable training"""
    
    def __init__(self, image_root, split='train', transform=None, limit_per_class=200):
        self.image_root = Path(image_root)
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []
        self.limit_per_class = limit_per_class
        
        self._load_dataset()
        
        print(f"📁 {split.title()} Dataset: {len(self.images)} images")
        if len(self.images) > 0:
            pos_count = sum(self.labels)
            neg_count = len(self.labels) - pos_count
            balance = pos_count / (pos_count + neg_count) * 100
            print(f"   ✅ Positive: {pos_count}, Negative: {neg_count} (Balance: {balance:.1f}%)")
    
    def _load_dataset(self):
        """Load balanced dataset with memory limits"""
        pos_images = []
        neg_images = []
        
        # Load positive samples
        pos_dir = self.image_root / "annotations" / self.split / "positive"
        if pos_dir.exists():
            for ann_file in list(pos_dir.glob("*.h5"))[:self.limit_per_class]:
                img_name = ann_file.stem + ".png"
                img_path = self.image_root / "images" / self.split / img_name
                if img_path.exists():
                    pos_images.append(str(img_path))
        
        # Load negative samples
        neg_dir = self.image_root / "annotations" / self.split / "negative"
        if neg_dir.exists():
            for ann_file in list(neg_dir.glob("*.h5"))[:self.limit_per_class]:
                img_name = ann_file.stem + ".png"
                img_path = self.image_root / "images" / self.split / img_name
                if img_path.exists():
                    neg_images.append(str(img_path))
        
        # Create balanced dataset
        for img_path in pos_images:
            self.images.append(img_path)
            self.labels.append(1)
        
        for img_path in neg_images:
            self.images.append(img_path)
            self.labels.append(0)
        
        print(f"   📊 Loaded {len(pos_images)} positive, {len(neg_images)} negative samples")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            img_path = self.images[idx]
            label = self.labels[idx]
            
            # Load and process image
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return image, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            print(f"⚠️  Error loading image {idx}: {e}")
            # Return dummy data
            dummy_image = torch.randn(3, 224, 224)
            return dummy_image, torch.tensor(0, dtype=torch.long)

def create_lightweight_model():
    """Create lightweight ResNet18 model"""
    model = resnet18(pretrained=True)
    
    # Replace classifier for binary classification
    model.fc = nn.Linear(model.fc.in_features, 2)
    
    return model

def train_lightweight_ki67():
    """Lightweight training for maximum compatibility"""
    
    print("⚡ LIGHTWEIGHT Ki-67 TRAINER")
    print("=" * 50)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Device: {device}")
    
    # Create model
    model = create_lightweight_model()
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"🧠 Model: ResNet18")
    print(f"🔢 Parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"🖼️  Input Size: 224x224")
    
    # Simple transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets with limits
    dataset_root = "Ki67_Dataset_for_Colab"
    
    train_dataset = LightweightKi67Dataset(
        dataset_root, 
        split='train', 
        transform=train_transform,
        limit_per_class=200  # 200 per class = 400 total
    )
    
    val_dataset = LightweightKi67Dataset(
        dataset_root, 
        split='validation', 
        transform=val_transform,
        limit_per_class=100  # 100 per class = 200 total
    )
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("❌ No data loaded!")
        return None
    
    # Small batch size for memory efficiency
    batch_size = 16
    print(f"🔥 Batch size: {batch_size}")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0
    )
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training configuration
    num_epochs = 15
    best_accuracy = 0.0
    
    results = {
        'model': 'ResNet18',
        'total_params': total_params,
        'dataset_sizes': {
            'train': len(train_dataset),
            'validation': len(val_dataset)
        },
        'epochs': num_epochs,
        'batch_size': batch_size,
        'training_history': [],
        'best_accuracy': 0.0
    }
    
    print(f"\n🎯 Starting Training - {num_epochs} epochs")
    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} validation")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        print(f"\n🔄 Epoch {epoch+1}/{num_epochs} - Training...")
        
        for batch_idx, (data, target) in enumerate(train_loader):
            try:
                data, target = data.to(device), target.to(device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                
                if batch_idx % 5 == 0:
                    batch_acc = 100 * (predicted == target).sum().item() / target.size(0)
                    print(f"  Batch {batch_idx+1:2d}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {batch_acc:.1f}%")
            
            except Exception as e:
                print(f"⚠️  Error in batch {batch_idx}: {e}")
                continue
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        print(f"📊 Epoch {epoch+1}/{num_epochs} - Validation...")
        
        with torch.no_grad():
            for data, target in val_loader:
                try:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    loss = criterion(output, target)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(output.data, 1)
                    val_total += target.size(0)
                    val_correct += (predicted == target).sum().item()
                
                except Exception as e:
                    print(f"⚠️  Validation error: {e}")
                    continue
        
        # Calculate metrics
        train_accuracy = 100 * train_correct / train_total if train_total > 0 else 0
        val_accuracy = 100 * val_correct / val_total if val_total > 0 else 0
        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        epoch_time = time.time() - start_time
        
        scheduler.step()
        
        # Save epoch results
        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'train_accuracy': train_accuracy,
            'val_loss': avg_val_loss,
            'val_accuracy': val_accuracy,
            'time': epoch_time
        }
        results['training_history'].append(epoch_result)
        
        # Print results
        print(f"\n🏆 EPOCH {epoch+1} RESULTS:")
        print(f"  📈 Train: Loss {avg_train_loss:.4f}, Accuracy {train_accuracy:.2f}%")
        print(f"  📊 Val:   Loss {avg_val_loss:.4f}, Accuracy {val_accuracy:.2f}%")
        print(f"  ⏱️  Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            results['best_accuracy'] = best_accuracy
            
            # Save model
            model_path = Path("models") / f"lightweight_ki67_resnet18_acc_{val_accuracy:.1f}.pth"
            model_path.parent.mkdir(exist_ok=True)
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'accuracy': val_accuracy,
                'model': 'ResNet18'
            }, model_path)
            
            print(f"  ⭐ NEW BEST: {val_accuracy:.2f}% → {model_path.name}")
    
    # Final results
    results['training_completed'] = datetime.now().isoformat()
    
    # Save results
    results_path = Path("lightweight_ki67_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 TRAINING COMPLETED!")
    print(f"🏆 Best Accuracy: {best_accuracy:.2f}%")
    print(f"🧠 Model: ResNet18 ({trainable_params:,} parameters)")
    print(f"📊 Dataset: {len(train_dataset)} train samples")
    print(f"💾 Results: {results_path}")
    
    return results

if __name__ == "__main__":
    try:
        results = train_lightweight_ki67()
        
        if results and results['best_accuracy'] > 0:
            accuracy = results['best_accuracy']
            print(f"\n✅ TRAINING SUCCESS!")
            print(f"🎯 Final Accuracy: {accuracy:.2f}%")
            
            if accuracy >= 85:
                print("🌟 EXCELLENT RESULTS! >85% accuracy achieved")
            elif accuracy >= 75:
                print("⭐ VERY GOOD RESULTS! >75% accuracy achieved")
            elif accuracy >= 65:
                print("👍 GOOD RESULTS! >65% accuracy achieved")
            else:
                print("📈 BASELINE ESTABLISHED - Can be improved with more training")
        else:
            print("❌ Training failed to complete")
            
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()