#!/usr/bin/env python3
"""
Simple Ki-67 Trainer - No Complex Dependencies
A streamlined trainer that avoids package conflicts and focuses on working training.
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

# Try to import optional packages
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("⚠️  timm not available, using torchvision models")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("⚠️  PIL not available")

class SimpleKi67Dataset(Dataset):
    """Simple dataset without complex dependencies"""
    
    def __init__(self, image_dir, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Load images from directory structure
        self._load_images()
        
        print(f"📊 Dataset loaded: {len(self.images)} images")
        print(f"   Positive: {sum(self.labels)}, Negative: {len(self.labels) - sum(self.labels)}")
    
    def _load_images(self):
        """Load images from train/test/validation directories"""
        
        # Check different possible directory structures
        subdirs = ['train', 'test', 'validation']
        
        for subdir in subdirs:
            subdir_path = self.image_dir / subdir
            if subdir_path.exists():
                # Look for positive/negative folders
                pos_dir = subdir_path / 'positive'
                neg_dir = subdir_path / 'negative'
                
                if pos_dir.exists():
                    for img_file in pos_dir.glob('*'):
                        if img_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                            self.images.append(str(img_file))
                            self.labels.append(1)
                
                if neg_dir.exists():
                    for img_file in neg_dir.glob('*'):
                        if img_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                            self.images.append(str(img_file))
                            self.labels.append(0)
                
                # Also check for direct images in subdir
                for img_file in subdir_path.glob('*.png'):
                    if 'positive' in img_file.name or 'pos' in img_file.name:
                        self.images.append(str(img_file))
                        self.labels.append(1)
                    else:
                        self.images.append(str(img_file))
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
                # Fallback to basic loading
                import cv2
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(image)
        except Exception as e:
            print(f"⚠️  Error loading {img_path}: {e}")
            # Return a dummy image
            if HAS_PIL:
                image = Image.new('RGB', (224, 224), color='white')
            
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def get_model(model_name='resnet18', num_classes=2):
    """Get a simple model without complex dependencies"""
    
    if HAS_TIMM and 'efficientnet' in model_name:
        print(f"🚀 Using timm model: {model_name}")
        model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        return model
    else:
        # Fallback to torchvision models
        print("🚀 Using torchvision ResNet18")
        from torchvision.models import resnet18
        model = resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

def train_simple_model():
    """Train a simple model without complex setup"""
    
    print("🚀 Simple Ki-67 Trainer Starting")
    print("=" * 50)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Device: {device}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Dataset
    dataset_dir = Path("Ki67_Dataset_for_Colab/images")
    if not dataset_dir.exists():
        print(f"❌ Dataset directory not found: {dataset_dir}")
        return
    
    # Create dataset
    dataset = SimpleKi67Dataset(dataset_dir, transform=transform)
    
    if len(dataset) == 0:
        print("❌ No images found in dataset!")
        return
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"📊 Training samples: {train_size}")
    print(f"📊 Validation samples: {val_size}")
    
    # Model
    model = get_model('efficientnet_b0' if HAS_TIMM else 'resnet18', num_classes=2)
    model = model.to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Training loop
    num_epochs = 20
    best_accuracy = 0.0
    results = {
        'training_history': [],
        'best_accuracy': 0.0,
        'model_info': str(model.__class__.__name__),
        'dataset_size': len(dataset),
        'device': str(device)
    }
    
    print(f"\n🎯 Starting Training for {num_epochs} epochs...")
    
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
            
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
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
            'time': epoch_time
        }
        results['training_history'].append(epoch_result)
        
        # Print progress
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {epoch_result['train_loss']:.4f}, Train Acc: {train_accuracy:.2f}%")
        print(f"  Val Loss: {epoch_result['val_loss']:.4f}, Val Acc: {val_accuracy:.2f}%")
        print(f"  Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            results['best_accuracy'] = best_accuracy
            
            # Save model
            model_path = Path("models") / f"simple_ki67_model_acc_{val_accuracy:.1f}.pth"
            model_path.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), model_path)
            print(f"  ✅ New best model saved: {model_path}")
    
    # Save final results
    results['training_completed'] = datetime.now().isoformat()
    results_path = Path("simple_ki67_results.json")
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 Training Complete!")
    print(f"📊 Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"💾 Results saved: {results_path}")
    print(f"🧠 Model saved in: models/")
    
    return results

if __name__ == "__main__":
    try:
        results = train_simple_model()
        print("✅ Training completed successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()