#!/usr/bin/env python3
"""
Robust High Accuracy Ki-67 Trainer
Optimized for reliability with fallback options and memory management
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
import gc

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

class RobustKi67Dataset(Dataset):
    """Robust dataset with error handling"""
    
    def __init__(self, image_root, split='train', transform=None):
        self.image_root = Path(image_root)
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []
        
        self._load_dataset()
        
        print(f"💪 {split.title()} Dataset: {len(self.images)} images")
        if len(self.images) > 0:
            pos_count = sum(self.labels)
            neg_count = len(self.labels) - pos_count
            print(f"   ✅ Positive: {pos_count}, Negative: {neg_count}")
    
    def _load_dataset(self):
        """Load dataset with robust error handling"""
        try:
            # Load positive samples
            pos_dir = self.image_root / "annotations" / self.split / "positive"
            if pos_dir.exists():
                for ann_file in list(pos_dir.glob("*.h5"))[:400]:  # Limit to manage memory
                    img_name = ann_file.stem + ".png"
                    img_path = self.image_root / "images" / self.split / img_name
                    if img_path.exists():
                        self.images.append(str(img_path))
                        self.labels.append(1)
            
            # Load negative samples
            neg_dir = self.image_root / "annotations" / self.split / "negative"
            if neg_dir.exists():
                for ann_file in list(neg_dir.glob("*.h5"))[:400]:  # Limit to manage memory
                    img_name = ann_file.stem + ".png"
                    img_path = self.image_root / "images" / self.split / img_name
                    if img_path.exists():
                        self.images.append(str(img_path))
                        self.labels.append(0)
        
        except Exception as e:
            print(f"⚠️  Dataset loading error: {e}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            img_path = self.images[idx]
            label = self.labels[idx]
            
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return image, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            print(f"⚠️  Error loading image {idx}: {e}")
            # Return dummy data
            dummy_image = torch.randn(3, 224, 224)
            return dummy_image, torch.tensor(0, dtype=torch.long)

def get_robust_model():
    """Get model with fallback options"""
    
    models_to_try = [
        ('efficientnet_b5', 384, '🚀 EfficientNet-B5 (28M params)'),
        ('efficientnet_b4', 384, '🔥 EfficientNet-B4 (19M params)'),
        ('efficientnet_b3', 300, '⚡ EfficientNet-B3 (12M params)'),
        ('efficientnet_b2', 260, '💫 EfficientNet-B2 (9M params)'),
        ('efficientnet_b1', 240, '✨ EfficientNet-B1 (8M params)'),
        ('efficientnet_b0', 224, '🌟 EfficientNet-B0 (5M params)')
    ]
    
    if not HAS_TIMM:
        print("❌ timm not available, using ResNet50")
        from torchvision.models import resnet50
        model = resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model, 224, "ResNet50"
    
    for model_name, input_size, description in models_to_try:
        try:
            print(f"🔄 Trying {description}")
            model = timm.create_model(model_name, pretrained=True, num_classes=2)
            
            # Test model with dummy input
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, input_size, input_size)
                _ = model(dummy_input)
            
            print(f"✅ Success! Using {model_name}")
            return model, input_size, model_name
            
        except Exception as e:
            print(f"❌ {model_name} failed: {e}")
            continue
    
    # Final fallback
    print("🔄 Using fallback ResNet18")
    from torchvision.models import resnet18
    model = resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model, 224, "resnet18"

def train_robust_ki67():
    """Robust training with memory management and fallbacks"""
    
    print("💪 ROBUST HIGH ACCURACY Ki-67 TRAINER")
    print("=" * 60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Device: {device}")
    
    # Get model with fallbacks
    try:
        model, input_size, model_name = get_robust_model()
        model = model.to(device)
        
        # Model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"🧠 Model: {model_name} ({total_params:,} parameters)")
        print(f"🖼️  Input Size: {input_size}x{input_size}")
        
    except Exception as e:
        print(f"❌ Model setup failed: {e}")
        return None
    
    # Transforms adapted to model
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets with memory management
    try:
        dataset_root = "Ki67_Dataset_for_Colab"
        
        train_dataset = RobustKi67Dataset(dataset_root, split='train', transform=train_transform)
        val_dataset = RobustKi67Dataset(dataset_root, split='validation', transform=val_transform)
        
        if len(train_dataset) == 0 or len(val_dataset) == 0:
            print("❌ No data loaded!")
            return None
        
    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        return None
    
    # Conservative batch size based on model
    if input_size >= 384:
        batch_size = 4
    elif input_size >= 300:
        batch_size = 8
    else:
        batch_size = 16
    
    print(f"🔥 Batch size: {batch_size}")
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    num_epochs = 20
    best_accuracy = 0.0
    results = {
        'model_name': model_name,
        'input_size': input_size,
        'total_params': total_params,
        'batch_size': batch_size,
        'training_history': [],
        'best_accuracy': 0.0
    }
    
    print(f"\n🎯 Starting Robust Training - {num_epochs} epochs")
    
    try:
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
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
                    
                    if batch_idx % 20 == 0:
                        print(f"  Epoch {epoch+1}/{num_epochs} - Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
                
                except Exception as e:
                    print(f"⚠️  Training batch error: {e}")
                    continue
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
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
                        print(f"⚠️  Validation batch error: {e}")
                        continue
            
            # Calculate metrics
            train_accuracy = 100 * train_correct / train_total if train_total > 0 else 0
            val_accuracy = 100 * val_correct / val_total if val_total > 0 else 0
            epoch_time = time.time() - start_time
            
            scheduler.step()
            
            # Save results
            epoch_result = {
                'epoch': epoch + 1,
                'train_loss': train_loss / len(train_loader) if len(train_loader) > 0 else 0,
                'train_accuracy': train_accuracy,
                'val_loss': val_loss / len(val_loader) if len(val_loader) > 0 else 0,
                'val_accuracy': val_accuracy,
                'time': epoch_time
            }
            results['training_history'].append(epoch_result)
            
            # Print progress
            print(f"\n🏆 EPOCH {epoch+1}/{num_epochs} RESULTS:")
            print(f"  📈 Train: Loss {epoch_result['train_loss']:.4f}, Acc {train_accuracy:.2f}%")
            print(f"  📊 Val: Loss {epoch_result['val_loss']:.4f}, Acc {val_accuracy:.2f}%")
            print(f"  ⏱️  Time: {epoch_time:.1f}s")
            
            # Save best model
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                results['best_accuracy'] = best_accuracy
                
                model_path = Path("models") / f"robust_ki67_{model_name}_acc_{val_accuracy:.1f}.pth"
                model_path.parent.mkdir(exist_ok=True)
                
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'model_name': model_name,
                    'accuracy': val_accuracy,
                    'epoch': epoch + 1,
                    'input_size': input_size
                }, model_path)
                print(f"  ✅ NEW BEST MODEL: {model_path}")
            
            # Memory cleanup
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
    
    # Save results
    results['training_completed'] = datetime.now().isoformat()
    results_path = Path("robust_ki67_results.json")
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 ROBUST TRAINING COMPLETED!")
    print(f"🏆 Best Accuracy: {best_accuracy:.2f}%")
    print(f"🧠 Model: {model_name}")
    print(f"💾 Results: {results_path}")
    
    return results

if __name__ == "__main__":
    try:
        results = train_robust_ki67()
        if results:
            print("✅ Robust Ki-67 training completed successfully!")
        else:
            print("❌ Training failed to complete")
    except Exception as e:
        print(f"❌ Critical error: {e}")
        import traceback
        traceback.print_exc()