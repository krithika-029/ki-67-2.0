#!/usr/bin/env python3
"""
Memory-Optimized Ki-67 Trainer
Designed for high accuracy with efficient resource usage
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

class OptimizedKi67Dataset(Dataset):
    """Memory-optimized dataset"""
    
    def __init__(self, image_root, split='train', transform=None, max_samples=None):
        self.image_root = Path(image_root)
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []
        self.max_samples = max_samples
        
        self._load_dataset()
        
        print(f"🚀 {split.title()} Dataset: {len(self.images)} images")
        if len(self.images) > 0:
            pos_count = sum(self.labels)
            neg_count = len(self.labels) - pos_count
            print(f"   ✅ Positive: {pos_count}, Negative: {neg_count}, Balance: {pos_count/(pos_count+neg_count)*100:.1f}%")
    
    def _load_dataset(self):
        """Load balanced dataset with memory optimization"""
        try:
            pos_images = []
            neg_images = []
            
            # Load positive samples
            pos_dir = self.image_root / "annotations" / self.split / "positive"
            if pos_dir.exists():
                for ann_file in pos_dir.glob("*.h5"):
                    img_name = ann_file.stem + ".png"
                    img_path = self.image_root / "images" / self.split / img_name
                    if img_path.exists():
                        pos_images.append(str(img_path))
            
            # Load negative samples
            neg_dir = self.image_root / "annotations" / self.split / "negative"
            if neg_dir.exists():
                for ann_file in neg_dir.glob("*.h5"):
                    img_name = ann_file.stem + ".png"
                    img_path = self.image_root / "images" / self.split / img_name
                    if img_path.exists():
                        neg_images.append(str(img_path))
            
            # Balance and limit samples for memory efficiency
            if self.max_samples:
                max_per_class = min(self.max_samples // 2, len(pos_images), len(neg_images))
                pos_images = pos_images[:max_per_class]
                neg_images = neg_images[:max_per_class]
            
            # Create balanced dataset
            for img_path in pos_images:
                self.images.append(img_path)
                self.labels.append(1)
            
            for img_path in neg_images:
                self.images.append(img_path)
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
            if self.transform:
                dummy_image = torch.randn(3, 224, 224)
            else:
                dummy_image = torch.randn(3, 224, 224)
            return dummy_image, torch.tensor(0, dtype=torch.long)

def get_efficient_model():
    """Get memory-efficient but accurate model"""
    
    if not HAS_TIMM:
        print("🔄 Using torchvision ResNet50")
        from torchvision.models import resnet50
        model = resnet50(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model, 224, "ResNet50", "25M"
    
    # Try efficient models in order of preference
    efficient_models = [
        ('efficientnet_b2', 260, 'EfficientNet-B2', '9M'),
        ('efficientnet_b1', 240, 'EfficientNet-B1', '8M'),
        ('efficientnet_b0', 224, 'EfficientNet-B0', '5M'),
        ('mobilenetv3_large_100', 224, 'MobileNetV3-Large', '5.4M'),
        ('resnet50', 224, 'ResNet50', '25M')
    ]
    
    for model_name, input_size, description, params in efficient_models:
        try:
            print(f"🔄 Trying {description} ({params} parameters)")
            
            if model_name in ['resnet50']:
                from torchvision.models import resnet50
                model = resnet50(pretrained=True)
                model.fc = nn.Linear(model.fc.in_features, 2)
            else:
                model = timm.create_model(model_name, pretrained=True, num_classes=2)
            
            # Quick memory test
            model.eval()
            with torch.no_grad():
                dummy_input = torch.randn(2, 3, input_size, input_size)  # Small batch test
                _ = model(dummy_input)
            
            print(f"✅ Successfully loaded: {description}")
            return model, input_size, description, params
            
        except Exception as e:
            print(f"❌ {model_name} failed: {e}")
            continue
    
    # Ultimate fallback
    print("🔄 Using basic ResNet18 fallback")
    from torchvision.models import resnet18
    model = resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model, 224, "ResNet18", "11M"

def train_optimized_ki67():
    """Memory-optimized high accuracy training"""
    
    print("🚀 MEMORY-OPTIMIZED HIGH ACCURACY Ki-67 TRAINER")
    print("=" * 60)
    
    # Device and memory info
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Device: {device}")
    
    # Get efficient model
    model, input_size, model_name, params = get_efficient_model()
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"🧠 Model: {model_name}")
    print(f"🔢 Parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"🖼️  Input Resolution: {input_size}x{input_size}")
    
    # Memory-efficient transforms
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets with memory limits
    dataset_root = "Ki67_Dataset_for_Colab"
    
    # Memory-conscious sample limits
    train_max = 800  # Balanced 400+400
    val_max = 300    # Balanced 150+150
    
    train_dataset = OptimizedKi67Dataset(
        dataset_root, 
        split='train', 
        transform=train_transform,
        max_samples=train_max
    )
    
    val_dataset = OptimizedKi67Dataset(
        dataset_root, 
        split='validation', 
        transform=val_transform,
        max_samples=val_max
    )
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("❌ No data loaded!")
        return None
    
    # Conservative batch size
    if input_size >= 260:
        batch_size = 8
    else:
        batch_size = 16
    
    print(f"🔥 Batch size: {batch_size}")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0,
        pin_memory=False
    )
    
    # Optimized training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    # Advanced scheduler for better convergence
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=1e-3,
        epochs=25,
        steps_per_epoch=len(train_loader)
    )
    
    # Training configuration
    num_epochs = 25
    best_accuracy = 0.0
    patience = 8
    patience_counter = 0
    
    results = {
        'model_name': model_name,
        'input_size': input_size,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'dataset_sizes': {
            'train': len(train_dataset),
            'validation': len(val_dataset)
        },
        'training_history': [],
        'best_accuracy': 0.0,
        'early_stopped': False
    }
    
    print(f"\n🎯 Starting Optimized Training")
    print(f"📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} validation")
    print(f"🔄 Epochs: {num_epochs}, Early stopping patience: {patience}")
    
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
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                
                if batch_idx % 10 == 0:
                    batch_acc = 100 * (predicted == target).sum().item() / target.size(0)
                    current_lr = scheduler.get_last_lr()[0]
                    print(f"  📈 Epoch {epoch+1}/{num_epochs} - Batch {batch_idx:3d}/{len(train_loader)} | "
                          f"Loss: {loss.item():.4f} | Acc: {batch_acc:.1f}% | LR: {current_lr:.6f}")
            
            except Exception as e:
                print(f"⚠️  Training batch {batch_idx} error: {e}")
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
                    print(f"⚠️  Validation error: {e}")
                    continue
        
        # Calculate metrics
        train_accuracy = 100 * train_correct / train_total if train_total > 0 else 0
        val_accuracy = 100 * val_correct / val_total if val_total > 0 else 0
        avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else 0
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        epoch_time = time.time() - start_time
        current_lr = scheduler.get_last_lr()[0]
        
        # Save epoch results
        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'train_accuracy': train_accuracy,
            'val_loss': avg_val_loss,
            'val_accuracy': val_accuracy,
            'learning_rate': current_lr,
            'time': epoch_time
        }
        results['training_history'].append(epoch_result)
        
        # Print epoch summary
        print(f"\n🏆 EPOCH {epoch+1}/{num_epochs} COMPLETE:")
        print(f"  📈 Train: Loss {avg_train_loss:.4f}, Accuracy {train_accuracy:.2f}%")
        print(f"  📊 Val:   Loss {avg_val_loss:.4f}, Accuracy {val_accuracy:.2f}%")
        print(f"  🎯 LR: {current_lr:.6f}, Time: {epoch_time:.1f}s")
        
        # Save best model and early stopping
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            results['best_accuracy'] = best_accuracy
            patience_counter = 0
            
            # Save best model
            model_path = Path("models") / f"optimized_ki67_{model_name.lower().replace('-', '_')}_acc_{val_accuracy:.1f}.pth"
            model_path.parent.mkdir(exist_ok=True)
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'model_name': model_name,
                'input_size': input_size,
                'accuracy': val_accuracy,
                'loss': avg_val_loss
            }
            
            torch.save(checkpoint, model_path)
            print(f"  ⭐ NEW BEST MODEL SAVED: {val_accuracy:.2f}% → {model_path.name}")
            
        else:
            patience_counter += 1
            print(f"  ⏳ No improvement ({patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"  🛑 EARLY STOPPING: No improvement for {patience} epochs")
                results['early_stopped'] = True
                results['stopped_epoch'] = epoch + 1
                break
    
    # Training completion
    results['training_completed'] = datetime.now().isoformat()
    results['final_epoch'] = epoch + 1
    
    # Save comprehensive results
    results_path = Path("optimized_ki67_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 OPTIMIZED TRAINING COMPLETED!")
    print(f"🏆 Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"🧠 Model: {model_name} ({trainable_params:,} parameters)")
    print(f"📊 Training: {len(train_dataset)} samples")
    print(f"💾 Results saved to: {results_path}")
    
    if results.get('early_stopped'):
        print(f"⏹️  Training stopped early at epoch {results['stopped_epoch']}")
    
    return results

if __name__ == "__main__":
    try:
        results = train_optimized_ki67()
        if results and results['best_accuracy'] > 0:
            print(f"\n✅ SUCCESS: Achieved {results['best_accuracy']:.2f}% accuracy!")
            
            # Quick analysis
            if results['best_accuracy'] >= 90:
                print("🌟 EXCELLENT: >90% accuracy achieved!")
            elif results['best_accuracy'] >= 80:
                print("⭐ VERY GOOD: >80% accuracy achieved!")
            elif results['best_accuracy'] >= 70:
                print("👍 GOOD: >70% accuracy achieved!")
            else:
                print("📈 ROOM FOR IMPROVEMENT: Consider data augmentation or model tuning")
        else:
            print("❌ Training failed to produce results")
            
    except Exception as e:
        print(f"❌ Critical error: {e}")
        import traceback
        traceback.print_exc()