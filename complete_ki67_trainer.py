#!/usr/bin/env python3
"""
Complete Ki-67 Trainer - Uses Full Dataset with Both Positive and Negative Samples
Reconstructs the complete dataset by using both positive and negative annotation folders.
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

class CompleteKi67Dataset(Dataset):
    """Dataset that uses annotation folders to get both positive and negative samples"""
    
    def __init__(self, image_root, split='train', transform=None):
        self.image_root = Path(image_root)
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []
        
        self._load_complete_dataset()
        
        print(f"📊 {split.title()} Complete Dataset loaded: {len(self.images)} images")
        
        # Count classes
        positive_count = sum(self.labels)
        negative_count = len(self.labels) - positive_count
        print(f"   ✅ Positive: {positive_count}")
        print(f"   ✅ Negative: {negative_count}")
        print(f"   📊 Balance: {positive_count/(positive_count+negative_count)*100:.1f}% positive")
    
    def _load_complete_dataset(self):
        """Load complete dataset using annotation structure"""
        
        # Paths to annotation folders
        pos_annotations = self.image_root / "annotations" / self.split / "positive"
        neg_annotations = self.image_root / "annotations" / self.split / "negative"
        
        # Load positive samples
        if pos_annotations.exists():
            for ann_file in pos_annotations.glob("*.h5"):
                # Get corresponding image file
                img_name = ann_file.stem + ".png"
                img_path = self.image_root / "images" / self.split / img_name
                
                if img_path.exists():
                    self.images.append(str(img_path))
                    self.labels.append(1)  # positive
        
        # Load negative samples
        if neg_annotations.exists():
            for ann_file in neg_annotations.glob("*.h5"):
                # Get corresponding image file
                img_name = ann_file.stem + ".png"
                img_path = self.image_root / "images" / self.split / img_name
                
                if img_path.exists():
                    self.images.append(str(img_path))
                    self.labels.append(0)  # negative
        
        # Also check if images exist without corresponding annotations
        image_dir = self.image_root / "images" / self.split
        if image_dir.exists():
            for img_file in image_dir.glob("*.png"):
                img_path = str(img_file)
                if img_path not in self.images:
                    # Check if we can infer label from filename or default to negative
                    # For now, default unmatched images to negative
                    self.images.append(img_path)
                    self.labels.append(0)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            if HAS_PIL:
                image = Image.open(img_path).convert('RGB')
            else:
                import cv2
                image = cv2.imread(img_path)
                if image is not None:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(image)
                else:
                    image = Image.new('RGB', (224, 224), color='gray')
                    
        except Exception as e:
            print(f"⚠️  Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color='gray')
            
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def get_model(model_name='efficientnet_b0', num_classes=2):
    """Get model with preference for EfficientNet"""
    
    if HAS_TIMM and 'efficientnet' in model_name:
        print(f"🚀 Using timm EfficientNet: {model_name}")
        model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        return model
    else:
        print("🚀 Using torchvision ResNet18")
        from torchvision.models import resnet18
        model = resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

def train_complete_ki67():
    """Train on complete Ki-67 dataset with both positive and negative samples"""
    
    print("🚀 Complete Ki-67 Trainer - Full Dataset")
    print("=" * 60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Device: {device}")
    
    # Enhanced data transforms for better training
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.3),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Dataset paths
    dataset_root = "Ki67_Dataset_for_Colab"
    
    if not Path(dataset_root).exists():
        print(f"❌ Dataset root not found: {dataset_root}")
        return
    
    # Create complete datasets
    train_dataset = CompleteKi67Dataset(dataset_root, split='train', transform=train_transform)
    val_dataset = CompleteKi67Dataset(dataset_root, split='validation', transform=val_transform)
    test_dataset = CompleteKi67Dataset(dataset_root, split='test', transform=val_transform)
    
    if len(train_dataset) == 0:
        print("❌ No training images found!")
        return
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Model - Use EfficientNet for better accuracy
    model = get_model('efficientnet_b0', num_classes=2)
    model = model.to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    
    # Training loop
    num_epochs = 25
    best_accuracy = 0.0
    results = {
        'training_history': [],
        'best_accuracy': 0.0,
        'final_test_accuracy': 0.0,
        'model_info': str(model.__class__.__name__),
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'device': str(device)
    }
    
    print(f"\n🎯 Starting Training for {num_epochs} epochs...")
    print(f"📊 Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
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
        
        # Update scheduler
        scheduler.step()
        
        # Save results
        epoch_result = {
            'epoch': epoch + 1,
            'train_loss': train_loss / len(train_loader),
            'train_accuracy': train_accuracy,
            'val_loss': val_loss / len(val_loader),
            'val_accuracy': val_accuracy,
            'learning_rate': scheduler.get_last_lr()[0],
            'time': epoch_time
        }
        results['training_history'].append(epoch_result)
        
        # Print progress
        print(f"\n🎯 Epoch {epoch+1}/{num_epochs} Results:")
        print(f"  📈 Train: Loss {epoch_result['train_loss']:.4f}, Acc {train_accuracy:.2f}%")
        print(f"  📊 Val: Loss {epoch_result['val_loss']:.4f}, Acc {val_accuracy:.2f}%")
        print(f"  ⏱️ Time: {epoch_time:.2f}s, LR: {epoch_result['learning_rate']:.6f}")
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            results['best_accuracy'] = best_accuracy
            
            # Save model
            model_path = Path("models") / f"complete_ki67_model_acc_{val_accuracy:.1f}.pth"
            model_path.parent.mkdir(exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'accuracy': val_accuracy,
                'epoch': epoch + 1,
                'model_class': model.__class__.__name__,
                'dataset_info': {
                    'train_size': len(train_dataset),
                    'val_size': len(val_dataset),
                    'test_size': len(test_dataset)
                }
            }, model_path)
            print(f"  ✅ New best model saved: {model_path}")
    
    # Final test evaluation
    print(f"\n🧪 Final Test Evaluation...")
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            test_total += target.size(0)
            test_correct += (predicted == target).sum().item()
    
    test_accuracy = 100 * test_correct / test_total
    results['final_test_accuracy'] = test_accuracy
    
    # Save final results
    results['training_completed'] = datetime.now().isoformat()
    results_path = Path("complete_ki67_training_results.json")
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 COMPLETE TRAINING FINISHED!")
    print("=" * 60)
    print(f"🏆 Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"🧪 Final Test Accuracy: {test_accuracy:.2f}%")
    print(f"📊 Dataset Used: {len(train_dataset)} train + {len(val_dataset)} val + {len(test_dataset)} test")
    print(f"💾 Results: {results_path}")
    print(f"🧠 Model: models/complete_ki67_model_acc_{best_accuracy:.1f}.pth")
    
    return results

if __name__ == "__main__":
    try:
        results = train_complete_ki67()
        print("✅ Complete Ki-67 training finished successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()