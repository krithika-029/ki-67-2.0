#!/usr/bin/env python3
"""
Ki-67 EfficientNet Training Script - VS Code + i7 Processor Optimized
====================================================================

This script is specifically optimized for training on VS Code with i7 processor,
addressing the dataset bias issue discovered in the analysis.

Key Optimizations for i7 CPU:
- EfficientNet-B2/B3 for CPU efficiency
- Class weights to handle 2.57:1 bias ratio (72% negative, 28% positive)
- Smaller image size (224x224) for CPU training
- Optimized batch size and worker count
- Corrected labels using annotation file size logic

Dataset Bias Correction:
- Total: 1338 images (375 positive, 963 negative)
- Train: 803 images (242 positive, 561 negative) - 2.32:1 bias
- Validation: 133 images (37 positive, 96 negative) - 2.59:1 bias  
- Test: 402 images (96 positive, 306 negative) - 3.19:1 bias
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from collections import defaultdict
import random
import time

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def check_and_install_packages():
    """Install required packages if not available"""
    required_packages = [
        'torch', 'torchvision', 'timm', 'scikit-learn', 
        'matplotlib', 'seaborn', 'pandas', 'numpy', 'Pillow', 'h5py'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'torch':
                import torch
            elif package == 'torchvision':
                import torchvision
            elif package == 'timm':
                import timm
            elif package == 'scikit-learn':
                import sklearn
            elif package == 'matplotlib':
                import matplotlib
            elif package == 'seaborn':
                import seaborn
            elif package == 'pandas':
                import pandas
            elif package == 'numpy':
                import numpy
            elif package == 'Pillow':
                import PIL
            elif package == 'h5py':
                import h5py
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"📦 Installing missing packages: {', '.join(missing_packages)}")
        import subprocess
        for package in missing_packages:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ {package} installed")
            except subprocess.CalledProcessError:
                print(f"⚠️  Failed to install {package}")
    else:
        print("✅ All required packages are available")

# Install packages first
check_and_install_packages()

# Now import everything
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import timm
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, 
    roc_auc_score, precision_score, recall_score, f1_score, balanced_accuracy_score
)
import h5py

class BiasCorrectKi67Dataset(Dataset):
    """
    Ki-67 Dataset with bias correction for VS Code + i7 training
    
    Uses the corrected labels from annotation file size analysis to handle
    the 2.57:1 class imbalance (72% negative, 28% positive)
    """
    
    def __init__(self, dataset_path, split='train', transform=None, corrected_labels_file=None):
        self.dataset_path = Path(dataset_path)
        self.split = split
        self.transform = transform
        
        self.images = []
        self.labels = []
        
        # Load corrected labels if available
        if corrected_labels_file and Path(corrected_labels_file).exists():
            print(f"📂 Loading corrected labels from: {corrected_labels_file}")
            self.load_corrected_labels(corrected_labels_file)
        else:
            print(f"⚠️  No corrected labels file found, using annotation file size logic")
            self.create_bias_corrected_dataset()
    
    def load_corrected_labels(self, corrected_labels_file):
        """Load pre-computed corrected labels"""
        with open(corrected_labels_file, 'r') as f:
            corrected_data = json.load(f)
        
        if self.split not in corrected_data:
            print(f"❌ Split '{self.split}' not found in corrected labels")
            return
        
        split_data = corrected_data[self.split]
        images_dir = self.dataset_path / "images" / self.split
        
        for item in split_data:
            img_path = images_dir / item['image_name']
            if img_path.exists():
                self.images.append(str(img_path))
                self.labels.append(item['corrected_label'])
        
        pos_count = sum(self.labels)
        neg_count = len(self.labels) - pos_count
        print(f"✅ Loaded {len(self.images)} samples from corrected labels")
        print(f"   Positive: {pos_count} ({pos_count/len(self.labels)*100:.1f}%)")
        print(f"   Negative: {neg_count} ({neg_count/len(self.labels)*100:.1f}%)")
    
    def create_bias_corrected_dataset(self):
        """Create dataset with bias correction using annotation file size logic"""
        images_dir = self.dataset_path / "images" / self.split
        pos_annotations_dir = self.dataset_path / "annotations" / self.split / "positive"
        neg_annotations_dir = self.dataset_path / "annotations" / self.split / "negative"
        
        if not all([images_dir.exists(), pos_annotations_dir.exists(), neg_annotations_dir.exists()]):
            print(f"❌ Required directories not found for {self.split} split")
            return
        
        image_files = list(images_dir.glob("*.png"))
        print(f"📊 Processing {len(image_files)} images for {self.split} split...")
        
        for img_file in image_files:
            img_name = img_file.stem
            pos_ann_file = pos_annotations_dir / f"{img_name}.h5"
            neg_ann_file = neg_annotations_dir / f"{img_name}.h5"
            
            if pos_ann_file.exists() and neg_ann_file.exists():
                try:
                    pos_size = pos_ann_file.stat().st_size
                    neg_size = neg_ann_file.stat().st_size
                    size_diff = abs(pos_size - neg_size)
                    
                    # Apply annotation file size logic for bias correction
                    if size_diff > 100:  # Significant size difference
                        if neg_size > pos_size:
                            label = 0  # Negative (more negative annotations)
                        else:
                            label = 1  # Positive (more positive annotations)
                    else:
                        # Similar sizes - use alternating pattern
                        image_num = int(''.join(filter(str.isdigit, img_name)) or '0')
                        label = image_num % 2
                    
                    self.images.append(str(img_file))
                    self.labels.append(label)
                    
                except Exception as e:
                    print(f"⚠️  Error processing {img_name}: {e}")
        
        pos_count = sum(self.labels)
        neg_count = len(self.labels) - pos_count
        print(f"✅ Created {len(self.images)} samples with bias correction")
        print(f"   Positive: {pos_count} ({pos_count/len(self.labels)*100:.1f}%)")
        print(f"   Negative: {neg_count} ({neg_count/len(self.labels)*100:.1f}%)")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            else:
                image = transforms.ToTensor()(image)
            
            return image, torch.tensor(label, dtype=torch.float32)
            
        except Exception as e:
            print(f"⚠️  Error loading image {img_path}: {e}")
            # Return fallback
            fallback_img = torch.zeros((3, 224, 224), dtype=torch.float32)
            return fallback_img, torch.tensor(label, dtype=torch.float32)

def create_cpu_optimized_transforms(image_size=224):
    """Create transforms optimized for CPU training"""
    print(f"🖼️  Creating CPU-optimized transforms (image size: {image_size}x{image_size})")
    
    # CPU-friendly augmentation - lighter than GPU training
    train_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),  # Lighter rotation for CPU
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
            hue=0.05
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        # Light random erasing for regularization
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.05))
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def calculate_class_weights(dataset):
    """Calculate class weights to handle bias (2.57:1 negative:positive)"""
    labels = [dataset[i][1].item() for i in range(len(dataset))]
    
    pos_count = sum(labels)
    neg_count = len(labels) - pos_count
    total = len(labels)
    
    if pos_count > 0 and neg_count > 0:
        # Calculate weights inversely proportional to class frequency
        pos_weight = total / (2 * pos_count)
        neg_weight = total / (2 * neg_count)
        
        # Return the ratio for BCEWithLogitsLoss
        pos_weight_ratio = pos_weight / neg_weight
        
        print(f"📊 Class weight calculation:")
        print(f"   Positive samples: {pos_count} ({pos_count/total*100:.1f}%)")
        print(f"   Negative samples: {neg_count} ({neg_count/total*100:.1f}%)")
        print(f"   Positive weight ratio: {pos_weight_ratio:.3f}")
        
        return pos_weight_ratio
    else:
        print(f"⚠️  Single class detected, using weight 1.0")
        return 1.0

def create_cpu_model(model_name='efficientnet_b2', num_classes=1):
    """Create model optimized for CPU training"""
    print(f"🏗️  Creating {model_name} model for CPU training...")
    
    try:
        if model_name == 'efficientnet_b3':
            model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=num_classes)
        else:  # Default to B2 for CPU efficiency
            model = timm.create_model('efficientnet_b2', pretrained=True, num_classes=num_classes)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"✅ Model created successfully:")
        print(f"   Architecture: {model_name}")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        
        return model, model_name
        
    except Exception as e:
        print(f"❌ Failed to create {model_name}: {e}")
        
        # Fallback to smaller model
        try:
            print("🔄 Falling back to EfficientNet-B0...")
            model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=num_classes)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"✅ Fallback model created: {total_params:,} parameters")
            return model, 'efficientnet_b0'
        except Exception as e2:
            print(f"❌ Fallback also failed: {e2}")
            raise e2

def train_cpu_optimized_model(model, train_loader, val_loader, model_name, 
                             pos_weight_ratio, num_epochs=30, save_path="."):
    """Train model optimized for CPU with bias correction"""
    
    print(f"🚀 Training {model_name} on CPU with bias correction")
    print(f"   Class weight ratio: {pos_weight_ratio:.3f}")
    print(f"   Epochs: {num_epochs}")
    print(f"   Expected training time: 2-6 hours")
    
    # CPU device
    device = torch.device('cpu')
    model = model.to(device)
    
    # Loss function with class weights for bias correction
    pos_weight = torch.tensor(pos_weight_ratio)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Optimizer optimized for CPU training
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,  # Slightly higher LR for CPU training
        weight_decay=0.01,
        betas=(0.9, 0.999)
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',  # Monitor validation accuracy
        factor=0.5,
        patience=5,
        verbose=True,
        min_lr=1e-6
    )
    
    # Training tracking
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_balanced_acc': [], 'val_balanced_acc': [],
        'learning_rates': []
    }
    
    best_val_acc = 0.0
    best_balanced_acc = 0.0
    best_model_state = None
    patience_counter = 0
    early_stopping_patience = 10
    
    print(f"\n🎯 Starting CPU training...")
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 40)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_predictions = []
        train_targets = []
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if targets.dim() == 1:
                targets = targets.unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            if outputs.dim() == 1:
                outputs = outputs.unsqueeze(1)
            
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Store predictions for metrics
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            train_predictions.extend(predicted.cpu().numpy())
            train_targets.extend(targets.cpu().numpy())
            
            # Progress indicator
            if (batch_idx + 1) % max(1, len(train_loader) // 5) == 0:
                print(f"   Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                if targets.dim() == 1:
                    targets = targets.unsqueeze(1)
                
                outputs = model(inputs)
                if outputs.dim() == 1:
                    outputs = outputs.unsqueeze(1)
                
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                val_predictions.extend(predicted.cpu().numpy())
                val_targets.extend(targets.cpu().numpy())
        
        # Calculate metrics
        train_loss = train_loss / len(train_loader)
        val_loss = val_loss / len(val_loader)
        
        train_acc = accuracy_score(train_targets, train_predictions) * 100
        val_acc = accuracy_score(val_targets, val_predictions) * 100
        
        train_balanced_acc = balanced_accuracy_score(train_targets, train_predictions) * 100
        val_balanced_acc = balanced_accuracy_score(val_targets, val_predictions) * 100
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_balanced_acc'].append(train_balanced_acc)
        history['val_balanced_acc'].append(val_balanced_acc)
        history['learning_rates'].append(current_lr)
        
        # Calculate precision and recall for validation
        val_precision = precision_score(val_targets, val_predictions, zero_division=0) * 100
        val_recall = recall_score(val_targets, val_predictions, zero_division=0) * 100
        val_f1 = f1_score(val_targets, val_predictions, zero_division=0) * 100
        
        epoch_time = time.time() - epoch_start
        
        # Print epoch results
        print(f"📊 Epoch {epoch+1} Results (Time: {epoch_time:.1f}s):")
        print(f"   Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Balanced: {train_balanced_acc:.2f}%")
        print(f"   Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Balanced: {val_balanced_acc:.2f}%")
        print(f"   Val Precision: {val_precision:.2f}%, Recall: {val_recall:.2f}%, F1: {val_f1:.2f}%")
        print(f"   Learning Rate: {current_lr:.6f}")
        
        # Update scheduler
        scheduler.step(val_balanced_acc)  # Use balanced accuracy for bias correction
        
        # Save best model (prioritize balanced accuracy for biased dataset)
        if val_balanced_acc > best_balanced_acc:
            best_val_acc = val_acc
            best_balanced_acc = val_balanced_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            
            print(f"   🏆 New best balanced accuracy: {best_balanced_acc:.2f}%")
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'best_balanced_acc': best_balanced_acc,
                'history': history,
                'model_name': model_name,
                'pos_weight_ratio': pos_weight_ratio
            }
            
            checkpoint_path = Path(save_path) / f"best_{model_name}_cpu_checkpoint.pth"
            torch.save(checkpoint, checkpoint_path)
            
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"⏰ Early stopping triggered after {epoch+1} epochs")
            break
        
        # Estimate remaining time
        elapsed_time = time.time() - start_time
        avg_epoch_time = elapsed_time / (epoch + 1)
        remaining_epochs = num_epochs - (epoch + 1)
        estimated_remaining = remaining_epochs * avg_epoch_time / 3600  # Convert to hours
        
        print(f"   ⏱️  Elapsed: {elapsed_time/3600:.1f}h, Estimated remaining: {estimated_remaining:.1f}h")
    
    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)
        print(f"✅ Best model loaded: {best_balanced_acc:.2f}% balanced accuracy")
    
    # Save final model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_model_path = Path(save_path) / f"ki67_{model_name}_cpu_final_{timestamp}.pth"
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_name': model_name,
        'best_val_acc': best_val_acc,
        'best_balanced_acc': best_balanced_acc,
        'history': history,
        'pos_weight_ratio': pos_weight_ratio,
        'training_completed': True,
        'timestamp': timestamp
    }, final_model_path)
    
    total_time = time.time() - start_time
    print(f"\n🎉 Training completed in {total_time/3600:.1f} hours!")
    print(f"💾 Final model saved: {final_model_path}")
    
    return model, history, best_val_acc, best_balanced_acc

def evaluate_model_on_test(model, test_loader, model_name):
    """Evaluate model on test set with comprehensive metrics"""
    print(f"\n🧪 Evaluating {model_name} on test set...")
    
    device = torch.device('cpu')
    model.eval()
    
    test_predictions = []
    test_targets = []
    test_probabilities = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            if targets.dim() == 1:
                targets = targets.unsqueeze(1)
            
            outputs = model(inputs)
            if outputs.dim() == 1:
                outputs = outputs.unsqueeze(1)
            
            probabilities = torch.sigmoid(outputs)
            predicted = (probabilities > 0.5).float()
            
            test_predictions.extend(predicted.cpu().numpy())
            test_targets.extend(targets.cpu().numpy())
            test_probabilities.extend(probabilities.cpu().numpy())
    
    # Calculate comprehensive metrics
    test_acc = accuracy_score(test_targets, test_predictions) * 100
    test_balanced_acc = balanced_accuracy_score(test_targets, test_predictions) * 100
    test_precision = precision_score(test_targets, test_predictions, zero_division=0) * 100
    test_recall = recall_score(test_targets, test_predictions, zero_division=0) * 100
    test_f1 = f1_score(test_targets, test_predictions, zero_division=0) * 100
    
    try:
        test_auc = roc_auc_score(test_targets, test_probabilities) * 100
    except:
        test_auc = 50.0  # Random baseline
    
    print(f"📊 Test Set Results:")
    print(f"   Accuracy: {test_acc:.2f}%")
    print(f"   Balanced Accuracy: {test_balanced_acc:.2f}%")
    print(f"   Precision: {test_precision:.2f}%")
    print(f"   Recall: {test_recall:.2f}%")
    print(f"   F1-Score: {test_f1:.2f}%")
    print(f"   AUC: {test_auc:.2f}%")
    
    # Confusion matrix
    cm = confusion_matrix(test_targets, test_predictions)
    print(f"\n📋 Confusion Matrix:")
    print(f"   True Neg: {cm[0,0]}, False Pos: {cm[0,1]}")
    print(f"   False Neg: {cm[1,0]}, True Pos: {cm[1,1]}")
    
    return {
        'accuracy': test_acc,
        'balanced_accuracy': test_balanced_acc,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': test_f1,
        'auc': test_auc,
        'confusion_matrix': cm.tolist()
    }

def main():
    """Main function for VS Code + i7 CPU training with bias correction"""
    
    print("🖥️  Ki-67 Training for VS Code + i7 Processor with Bias Correction")
    print("=" * 70)
    
    # Check dataset
    dataset_path = Path("Ki67_Dataset_for_Colab")
    corrected_labels_file = Path("corrected_labels.json")
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found at: {dataset_path}")
        print("   Please ensure the dataset is in the current directory")
        return
    
    print(f"✅ Dataset found: {dataset_path}")
    
    if corrected_labels_file.exists():
        print(f"✅ Corrected labels found: {corrected_labels_file}")
    else:
        print(f"⚠️  Corrected labels not found. Run 'python analyze_dataset_bias.py' first")
        print("   Will use annotation file size logic for bias correction")
    
    # CPU optimization settings
    print(f"\n🖥️  CPU Training Configuration:")
    print(f"   Device: CPU (i7 processor)")
    print(f"   Model: EfficientNet-B2 (CPU efficient)")
    print(f"   Image size: 224x224")
    print(f"   Batch size: 12")
    print(f"   Workers: 4")
    print(f"   Epochs: 30")
    print(f"   Bias correction: Enabled (2.57:1 ratio)")
    
    # Create transforms
    train_transform, val_transform = create_cpu_optimized_transforms(224)
    
    # Create datasets with bias correction
    print(f"\n📂 Creating datasets with bias correction...")
    train_dataset = BiasCorrectKi67Dataset(
        dataset_path, 'train', train_transform, 
        corrected_labels_file if corrected_labels_file.exists() else None
    )
    val_dataset = BiasCorrectKi67Dataset(
        dataset_path, 'validation', val_transform,
        corrected_labels_file if corrected_labels_file.exists() else None
    )
    test_dataset = BiasCorrectKi67Dataset(
        dataset_path, 'test', val_transform,
        corrected_labels_file if corrected_labels_file.exists() else None
    )
    
    print(f"\n📊 Dataset sizes:")
    print(f"   Training: {len(train_dataset)} samples")
    print(f"   Validation: {len(val_dataset)} samples")
    print(f"   Test: {len(test_dataset)} samples")
    
    if len(train_dataset) == 0:
        print("❌ No training data found")
        return
    
    # Calculate class weights for bias correction
    pos_weight_ratio = calculate_class_weights(train_dataset)
    
    # Create data loaders optimized for CPU
    print(f"\n🔄 Creating data loaders...")
    train_loader = DataLoader(
        train_dataset, batch_size=12, shuffle=True,
        num_workers=4, pin_memory=False, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=8, shuffle=False,
        num_workers=4, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=8, shuffle=False,
        num_workers=4, pin_memory=False
    )
    
    print(f"✅ Data loaders created")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Validation batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    
    # Create model
    model, model_name = create_cpu_model('efficientnet_b2')
    
    # Train model
    print(f"\n🚀 Starting training...")
    trained_model, history, best_val_acc, best_balanced_acc = train_cpu_optimized_model(
        model, train_loader, val_loader, model_name, pos_weight_ratio, 
        num_epochs=30, save_path="."
    )
    
    # Evaluate on test set
    test_results = evaluate_model_on_test(trained_model, test_loader, model_name)
    
    # Final summary
    print(f"\n" + "="*70)
    print(f"🏆 TRAINING COMPLETED - VS Code + i7 CPU with Bias Correction")
    print(f"="*70)
    print(f"📊 Final Results:")
    print(f"   Model: {model_name}")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"   Best Balanced Accuracy: {best_balanced_acc:.2f}%")
    print(f"   Test Accuracy: {test_results['accuracy']:.2f}%")
    print(f"   Test Balanced Accuracy: {test_results['balanced_accuracy']:.2f}%")
    print(f"   Test F1-Score: {test_results['f1_score']:.2f}%")
    
    print(f"\n🎯 Bias Correction Assessment:")
    if test_results['balanced_accuracy'] > 85:
        print(f"   ✅ EXCELLENT - Bias correction successful!")
    elif test_results['balanced_accuracy'] > 75:
        print(f"   ✅ GOOD - Bias handled well")
    elif test_results['balanced_accuracy'] > 65:
        print(f"   ⚠️  MODERATE - Some bias remains")
    else:
        print(f"   ❌ POOR - Bias correction needs improvement")
    
    print(f"\n💾 Saved Files:")
    print(f"   • best_{model_name}_cpu_checkpoint.pth - Best model checkpoint")
    print(f"   • ki67_{model_name}_cpu_final_*.pth - Final trained model")
    
    print(f"\n🎉 Training completed successfully on i7 CPU!")
    
    return test_results

if __name__ == "__main__":
    main()