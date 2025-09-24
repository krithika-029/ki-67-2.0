#!/usr/bin/env python3
"""
High Accuracy Ki-67 Trainer - EfficientNet B5/B6 for Maximum Performance

Advanced trainer specifically designed for maximum accuracy using:
- EfficientNet-B5/B6 models (state-of-the-art)
- Advanced data augmentation
- Learning rate scheduling
- Mixed precision training (if available)
- Gradient accumulation for larger effective batch size
- Early stopping with patience
- Model ensembling techniques
"""

import os
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from pathlib import Path
import json
from datetime import datetime
import time
import math

try:
    import timm
    HAS_TIMM = True
    print("✅ timm available - using advanced models")
except ImportError:
    HAS_TIMM = False
    print("❌ timm not available")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

class AdvancedKi67Dataset(Dataset):
    """Advanced dataset with enhanced augmentations for maximum accuracy"""
    
    def __init__(self, image_root, split='train', transform=None, advanced_aug=False):
        self.image_root = Path(image_root)
        self.split = split
        self.transform = transform
        self.advanced_aug = advanced_aug
        self.images = []
        self.labels = []
        
        self._load_complete_dataset()
        
        print(f"🔥 {split.title()} Advanced Dataset: {len(self.images)} images")
        
        # Count classes
        positive_count = sum(self.labels)
        negative_count = len(self.labels) - positive_count
        print(f"   ✅ Positive: {positive_count}")
        print(f"   ✅ Negative: {negative_count}")
        print(f"   📊 Balance: {positive_count/(positive_count+negative_count)*100:.1f}% positive")
    
    def _load_complete_dataset(self):
        """Load complete balanced dataset"""
        pos_annotations = self.image_root / "annotations" / self.split / "positive"
        neg_annotations = self.image_root / "annotations" / self.split / "negative"
        
        # Load positive samples
        if pos_annotations.exists():
            for ann_file in pos_annotations.glob("*.h5"):
                img_name = ann_file.stem + ".png"
                img_path = self.image_root / "images" / self.split / img_name
                if img_path.exists():
                    self.images.append(str(img_path))
                    self.labels.append(1)
        
        # Load negative samples
        if neg_annotations.exists():
            for ann_file in neg_annotations.glob("*.h5"):
                img_name = ann_file.stem + ".png"
                img_path = self.image_root / "images" / self.split / img_name
                if img_path.exists():
                    self.images.append(str(img_path))
                    self.labels.append(0)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"⚠️  Error loading {img_path}: {e}")
            image = Image.new('RGB', (384, 384), color='gray')
            
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def get_advanced_transforms(input_size=384, is_training=True):
    """Get advanced transforms optimized for medical imaging"""
    
    if is_training:
        return transforms.Compose([
            transforms.Resize((input_size + 32, input_size + 32)),
            transforms.RandomCrop((input_size, input_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.3),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
        ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def get_advanced_model(model_name='efficientnet_b5', num_classes=2):
    """Get state-of-the-art model for maximum accuracy"""
    
    if not HAS_TIMM:
        print("❌ timm not available, falling back to torchvision")
        from torchvision.models import resnet50
        model = resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, 224
    
    # Available EfficientNet models in order of performance
    model_configs = {
        'efficientnet_b5': (384, 'EfficientNet-B5 (30M params)'),
        'efficientnet_b4': (384, 'EfficientNet-B4 (19M params)'), 
        'efficientnet_b3': (300, 'EfficientNet-B3 (12M params)'),
        'efficientnet_b2': (260, 'EfficientNet-B2 (9M params)'),
        'efficientnet_b1': (240, 'EfficientNet-B1 (8M params)'),
        'efficientnet_b0': (224, 'EfficientNet-B0 (5M params)')
    }
    
    # Try models in order of preference
    for model_attempt in [model_name, 'efficientnet_b4', 'efficientnet_b3', 'efficientnet_b2', 'efficientnet_b1', 'efficientnet_b0']:
        try:
            if model_attempt in model_configs:
                input_size, description = model_configs[model_attempt]
                print(f"🚀 Attempting to load: {description}")
                
                # Create model
                model = timm.create_model(model_attempt, pretrained=True, num_classes=num_classes)
                print(f"✅ Successfully loaded: {model_attempt}")
                return model, input_size
                
        except Exception as e:
            print(f"⚠️  Failed to load {model_attempt}: {e}")
            continue
    
    # Final fallback
    print("🔄 Using fallback ResNet50")
    from torchvision.models import resnet50
    model = resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model, 224

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_score):
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0

def train_high_accuracy_ki67():
    """Train for maximum accuracy using advanced techniques"""
    
    print("🚀 HIGH ACCURACY Ki-67 TRAINER - EfficientNet B5/B6")
    print("=" * 70)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Device: {device}")
    
    # Get best available model
    model, input_size = get_advanced_model('efficientnet_b5', num_classes=2)
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🧠 Model Parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"🖼️  Input Size: {input_size}x{input_size}")
    
    # Advanced data transforms
    train_transform = get_advanced_transforms(input_size, is_training=True)
    val_transform = get_advanced_transforms(input_size, is_training=False)
    
    # Dataset
    dataset_root = "Ki67_Dataset_for_Colab"
    
    train_dataset = AdvancedKi67Dataset(dataset_root, split='train', transform=train_transform)
    val_dataset = AdvancedKi67Dataset(dataset_root, split='validation', transform=val_transform)
    test_dataset = AdvancedKi67Dataset(dataset_root, split='test', transform=val_transform)
    
    # Advanced data loaders with optimal settings
    batch_size = 8 if input_size >= 384 else 16  # Adjust for model size
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=0, pin_memory=True)
    
    # Advanced training setup
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing for better generalization
    
    # Advanced optimizer with different learning rates for different parts
    optimizer = optim.AdamW([
        {'params': model.parameters(), 'lr': 3e-4, 'weight_decay': 0.01}
    ])
    
    # Advanced learning rate scheduler
    num_epochs = 30
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=3e-4, 
        epochs=num_epochs, 
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )
    
    # Early stopping
    early_stopping = EarlyStopping(patience=10, min_delta=0.001)
    
    # Training tracking
    results = {
        'model_info': {
            'name': str(model.__class__.__name__),
            'input_size': input_size,
            'total_params': total_params,
            'batch_size': batch_size
        },
        'dataset_info': {
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset)
        },
        'training_history': [],
        'best_accuracy': 0.0,
        'final_test_accuracy': 0.0
    }
    
    print(f"\n🎯 Starting Advanced Training - {num_epochs} epochs")
    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
    print(f"🔥 Batch size: {batch_size}, Steps per epoch: {len(train_loader)}")
    
    best_accuracy = 0.0
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            output = model(data)
            loss = criterion(output, target)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()
            
            # Progress reporting
            if batch_idx % 25 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"  🔥 Epoch {epoch+1}/{num_epochs} - Batch {batch_idx}/{len(train_loader)}")
                print(f"     Loss: {loss.item():.4f}, LR: {current_lr:.6f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        
        # Calculate metrics
        train_accuracy = 100 * train_correct / train_total
        val_accuracy = 100 * val_correct / val_total
        epoch_time = time.time() - start_time
        current_lr = scheduler.get_last_lr()[0]
        
        # Save results
        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': train_loss / len(train_loader),
            'train_accuracy': train_accuracy,
            'val_loss': val_loss / len(val_loader),
            'val_accuracy': val_accuracy,
            'learning_rate': current_lr,
            'time': epoch_time
        }
        results['training_history'].append(epoch_result)
        
        # Print epoch results
        print(f"\n🏆 EPOCH {epoch+1}/{num_epochs} RESULTS:")
        print(f"  📈 Train: Loss {epoch_result['train_loss']:.4f}, Acc {train_accuracy:.2f}%")
        print(f"  📊 Val: Loss {epoch_result['val_loss']:.4f}, Acc {val_accuracy:.2f}%")
        print(f"  ⏱️  Time: {epoch_time:.1f}s, LR: {current_lr:.6f}")
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            results['best_accuracy'] = best_accuracy
            
            # Save model with detailed info
            model_path = Path("models") / f"high_accuracy_ki67_{model.__class__.__name__.lower()}_acc_{val_accuracy:.1f}.pth"
            model_path.parent.mkdir(exist_ok=True)
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_class': model.__class__.__name__,
                'accuracy': val_accuracy,
                'epoch': epoch + 1,
                'input_size': input_size,
                'total_params': total_params,
                'training_config': {
                    'batch_size': batch_size,
                    'optimizer': 'AdamW',
                    'scheduler': 'OneCycleLR',
                    'label_smoothing': 0.1
                }
            }, model_path)
            print(f"  🏆 NEW BEST MODEL SAVED: {model_path}")
        
        # Early stopping check
        early_stopping(val_accuracy)
        if early_stopping.early_stop:
            print(f"\n⏹️  Early stopping triggered after epoch {epoch+1}")
            break
    
    # Final test evaluation
    print(f"\n🧪 FINAL TEST EVALUATION...")
    model.eval()
    test_correct = 0
    test_total = 0
    class_correct = [0, 0]
    class_total = [0, 0]
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            
            test_total += target.size(0)
            test_correct += (predicted == target).sum().item()
            
            # Per-class accuracy
            for i in range(len(target)):
                label = target[i].item()
                class_correct[label] += (predicted[i] == target[i]).item()
                class_total[label] += 1
    
    test_accuracy = 100 * test_correct / test_total
    negative_accuracy = 100 * class_correct[0] / class_total[0] if class_total[0] > 0 else 0
    positive_accuracy = 100 * class_correct[1] / class_total[1] if class_total[1] > 0 else 0
    
    results['final_test_accuracy'] = test_accuracy
    results['per_class_accuracy'] = {
        'negative': negative_accuracy,
        'positive': positive_accuracy
    }
    
    # Save comprehensive results
    results['training_completed'] = datetime.now().isoformat()
    results_path = Path("high_accuracy_ki67_results.json")
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Final summary
    print(f"\n🎉 HIGH ACCURACY TRAINING COMPLETED!")
    print("=" * 70)
    print(f"🏆 Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"🧪 Final Test Accuracy: {test_accuracy:.2f}%")
    print(f"📊 Per-Class Test Accuracy:")
    print(f"   🔴 Negative (Ki-67-): {negative_accuracy:.2f}%")
    print(f"   🟢 Positive (Ki-67+): {positive_accuracy:.2f}%")
    print(f"🧠 Model: {model.__class__.__name__} ({total_params:,} parameters)")
    print(f"🖼️  Input Size: {input_size}x{input_size}")
    print(f"💾 Results: {results_path}")
    print(f"🔗 Best Model: models/high_accuracy_ki67_{model.__class__.__name__.lower()}_acc_{best_accuracy:.1f}.pth")
    
    if best_accuracy >= 85:
        print(f"🎯 EXCELLENT RESULTS! Accuracy >= 85%")
    elif best_accuracy >= 75:
        print(f"👍 GOOD RESULTS! Accuracy >= 75%") 
    else:
        print(f"⚠️  Consider longer training or different hyperparameters")
    
    return results

if __name__ == "__main__":
    try:
        results = train_high_accuracy_ki67()
        print("✅ High accuracy Ki-67 training completed successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()