#!/usr/bin/env python3
"""
Ki-67 CSV-Based Trainer
Uses the metadata CSV file for proper labeling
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
import pandas as pd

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

class Ki67CSVDataset(Dataset):
    """Dataset that uses CSV metadata for labeling"""
    
    def __init__(self, csv_file, image_root, split='train', transform=None):
        self.csv_file = csv_file
        self.image_root = Path(image_root)
        self.transform = transform
        self.split = split
        
        # Load CSV and filter by split
        self.df = pd.read_csv(csv_file)
        self.df = self.df[self.df['split'] == split].reset_index(drop=True)
        
        print(f"📊 {split.title()} Dataset loaded: {len(self.df)} images")
        
        # Count classes
        positive_count = (self.df['label'] == 1).sum()
        negative_count = (self.df['label'] == 0).sum()
        print(f"   Positive: {positive_count}, Negative: {negative_count}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Build image path
        img_path = self.image_root / row['image_path']
        label = row['label']
        
        try:
            if HAS_PIL:
                image = Image.open(img_path).convert('RGB')
            else:
                # Fallback to OpenCV
                import cv2
                image = cv2.imread(str(img_path))
                if image is not None:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(image)
                else:
                    # Create dummy image if file not found
                    image = Image.new('RGB', (224, 224), color='gray')
                    
        except Exception as e:
            print(f"⚠️  Error loading {img_path}: {e}")
            # Return a dummy image
            image = Image.new('RGB', (224, 224), color='gray')
            
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def get_model(model_name='resnet18', num_classes=2):
    """Get a simple model"""
    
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

def train_ki67_model():
    """Train Ki-67 model using CSV metadata"""
    
    print("🚀 Ki-67 CSV-Based Trainer Starting")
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
    
    # Dataset paths
    csv_file = "Ki67_Dataset_for_Colab/ki67_dataset_metadata.csv"
    image_root = "Ki67_Dataset_for_Colab"
    
    if not Path(csv_file).exists():
        print(f"❌ CSV file not found: {csv_file}")
        return
    
    # Create datasets
    train_dataset = Ki67CSVDataset(csv_file, image_root, split='train', transform=transform)
    val_dataset = Ki67CSVDataset(csv_file, image_root, split='validation', transform=transform)
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("❌ No images found in datasets!")
        return
    
    # Data loaders (smaller batch size for CPU)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # Model (simpler for CPU training)
    model = get_model('resnet18', num_classes=2)  # Use ResNet18 for faster CPU training
    model = model.to(device)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training loop
    num_epochs = 15
    best_accuracy = 0.0
    results = {
        'training_history': [],
        'best_accuracy': 0.0,
        'model_info': str(model.__class__.__name__),
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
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
            
            if batch_idx % 20 == 0:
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
            model_path = Path("models") / f"ki67_csv_model_acc_{val_accuracy:.1f}.pth"
            model_path.parent.mkdir(exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'accuracy': val_accuracy,
                'epoch': epoch + 1,
                'model_class': model.__class__.__name__
            }, model_path)
            print(f"  ✅ New best model saved: {model_path}")
    
    # Save final results
    results['training_completed'] = datetime.now().isoformat()
    results_path = Path("ki67_csv_training_results.json")
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 Training Complete!")
    print(f"📊 Best Validation Accuracy: {best_accuracy:.2f}%")
    print(f"💾 Results saved: {results_path}")
    print(f"🧠 Best model saved in: models/")
    
    # Create summary
    summary = f"""
Ki-67 Training Summary:
======================
✅ Training Completed Successfully!
📊 Dataset: {len(train_dataset)} train, {len(val_dataset)} validation
🎯 Best Accuracy: {best_accuracy:.2f}%
⚡ Device: {device}
🧠 Model: {model.__class__.__name__}
📈 Epochs: {num_epochs}
💾 Results: {results_path}
🔗 Model: models/ki67_csv_model_acc_{best_accuracy:.1f}.pth
"""
    
    print(summary)
    
    return results

if __name__ == "__main__":
    try:
        results = train_ki67_model()
        print("✅ Training completed successfully!")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()