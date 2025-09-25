#!/usr/bin/env python3
"""
Enhanced Preprocessing for Ki-67 Analysis - Accuracy Improvement
==============================================================

This script implements advanced preprocessing techniques to increase model accuracy:
1. Enhanced data augmentation
2. Advanced image preprocessing
3. Improved dataset balancing
4. Quality filtering
5. Multi-scale training data preparation
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.transforms import functional as TF
from PIL import Image, ImageEnhance, ImageFilter
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    import timm
except ImportError:
    os.system("pip install timm albumentations")
    import timm

class AdvancedAugmentations:
    """Advanced augmentation strategies for Ki-67 cells"""
    
    def __init__(self, image_size=224):
        self.image_size = image_size
        
    def get_heavy_augmentation(self):
        """Heavy augmentation for training data"""
        return A.Compose([
            # Geometric transformations
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=30, p=0.7),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Transpose(p=0.3),
            
            # Spatial transformations
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=30,
                p=0.7
            ),
            A.ElasticTransform(
                alpha=1, sigma=50, alpha_affine=50, p=0.3
            ),
            A.GridDistortion(p=0.3),
            A.OpticalDistortion(p=0.3),
            
            # Color and lighting augmentations
            A.CLAHE(clip_limit=2.0, p=0.5),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.05,
                p=0.7
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.6
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=0.5
            ),
            
            # Noise and blur
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0)),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)),
            ], p=0.3),
            
            A.OneOf([
                A.Blur(blur_limit=3),
                A.GaussianBlur(blur_limit=3),
                A.MedianBlur(blur_limit=3),
            ], p=0.2),
            
            # Cutout and mixup-style augmentations
            A.CoarseDropout(
                max_holes=8,
                max_height=16,
                max_width=16,
                min_holes=1,
                min_height=4,
                min_width=4,
                p=0.3
            ),
            
            # Final resize and normalize
            A.Resize(self.image_size, self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def get_test_time_augmentation(self):
        """Multiple augmentations for test-time augmentation"""
        base_transforms = [
            A.Resize(self.image_size, self.image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]
        
        augmentations = [
            # Original
            A.Compose(base_transforms),
            
            # Horizontal flip
            A.Compose([A.HorizontalFlip(p=1.0)] + base_transforms),
            
            # Vertical flip
            A.Compose([A.VerticalFlip(p=1.0)] + base_transforms),
            
            # Rotation variants
            A.Compose([A.Rotate(limit=15, p=1.0)] + base_transforms),
            A.Compose([A.Rotate(limit=-15, p=1.0)] + base_transforms),
            
            # Brightness variants
            A.Compose([A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0)] + base_transforms),
            
            # Scale variants
            A.Compose([A.ShiftScaleRotate(shift_limit=0, scale_limit=0.1, rotate_limit=0, p=1.0)] + base_transforms),
        ]
        
        return augmentations

class QualityFilter:
    """Filter low-quality images that might hurt training"""
    
    def __init__(self):
        pass
    
    def calculate_image_quality_score(self, image_path):
        """Calculate quality score for an image"""
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return 0.0
                
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Blur detection (Laplacian variance)
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Contrast measurement
            contrast_score = gray.std()
            
            # Brightness measurement (avoid too dark/bright images)
            brightness = gray.mean()
            brightness_score = 1.0 - abs(brightness - 127) / 127
            
            # Edge density (more edges usually mean better quality)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Combine scores
            quality_score = (
                min(blur_score / 1000, 1.0) * 0.3 +  # Normalize blur score
                min(contrast_score / 100, 1.0) * 0.3 +  # Normalize contrast
                brightness_score * 0.2 +
                edge_density * 0.2
            )
            
            return quality_score
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return 0.0
    
    def filter_dataset(self, image_paths, quality_threshold=0.3):
        """Filter out low-quality images"""
        print("🔍 Filtering dataset for quality...")
        
        quality_scores = []
        filtered_paths = []
        
        for i, path in enumerate(image_paths):
            score = self.calculate_image_quality_score(path)
            quality_scores.append(score)
            
            if score >= quality_threshold:
                filtered_paths.append(path)
            
            if (i + 1) % 100 == 0:
                print(f"   Processed {i + 1}/{len(image_paths)} images")
        
        removed_count = len(image_paths) - len(filtered_paths)
        print(f"✅ Quality filtering complete:")
        print(f"   Original: {len(image_paths)} images")
        print(f"   Filtered: {len(filtered_paths)} images")
        print(f"   Removed: {removed_count} low-quality images ({removed_count/len(image_paths)*100:.1f}%)")
        
        return filtered_paths, quality_scores

class EnhancedKi67Dataset(Dataset):
    """Enhanced Ki-67 dataset with advanced preprocessing"""
    
    def __init__(self, dataset_path, split='train', use_heavy_aug=False, 
                 quality_filter=True, balance_classes=True):
        self.dataset_path = Path(dataset_path)
        self.split = split
        self.use_heavy_aug = use_heavy_aug
        
        # Initialize augmentations
        self.aug = AdvancedAugmentations()
        
        if use_heavy_aug and split == 'train':
            self.transform = self.aug.get_heavy_augmentation()
        else:
            self.transform = A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        
        # Initialize quality filter
        self.quality_filter = QualityFilter() if quality_filter else None
        
        # Load dataset
        self.images = []
        self.labels = []
        self.image_paths = []
        
        self.load_dataset()
        
        if balance_classes and split == 'train':
            self.balance_dataset()
    
    def load_dataset(self):
        """Load dataset from directory structure"""
        print(f"📂 Loading {self.split} dataset...")
        
        # Try different possible dataset structures
        possible_paths = [
            self.dataset_path / "ki67_dataset",
            self.dataset_path / "Ki67_Dataset_for_Colab",
            self.dataset_path / "BCData",
            self.dataset_path
        ]
        
        base_path = None
        for path in possible_paths:
            if path.exists():
                base_path = path
                break
        
        if base_path is None:
            raise ValueError(f"No valid dataset path found in {self.dataset_path}")
        
        # Load from directory structure
        images_dir = base_path / "images" / self.split
        pos_annotations_dir = base_path / "annotations" / self.split / "positive"
        neg_annotations_dir = base_path / "annotations" / self.split / "negative"
        
        if images_dir.exists():
            self.load_from_annotations(images_dir, pos_annotations_dir, neg_annotations_dir)
        else:
            # Try alternative structure
            pos_dir = base_path / self.split / "positive"
            neg_dir = base_path / self.split / "negative"
            if pos_dir.exists() and neg_dir.exists():
                self.load_from_class_dirs(pos_dir, neg_dir)
            else:
                raise ValueError(f"Cannot find valid dataset structure in {base_path}")
    
    def load_from_annotations(self, images_dir, pos_annotations_dir, neg_annotations_dir):
        """Load using annotation-based approach"""
        print("🔧 Loading from annotation structure...")
        
        all_image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))
        
        temp_paths = []
        temp_labels = []
        
        for image_file in all_image_files:
            pos_annotation = pos_annotations_dir / f"{image_file.stem}.h5"
            neg_annotation = neg_annotations_dir / f"{image_file.stem}.h5"
            
            # Determine label based on annotation file sizes
            pos_size = pos_annotation.stat().st_size if pos_annotation.exists() else 0
            neg_size = neg_annotation.stat().st_size if neg_annotation.exists() else 0
            
            if pos_size > neg_size:
                label = 1  # Positive
            else:
                label = 0  # Negative
            
            temp_paths.append(image_file)
            temp_labels.append(label)
        
        # Apply quality filtering if enabled
        if self.quality_filter and self.split == 'train':
            filtered_paths, quality_scores = self.quality_filter.filter_dataset(temp_paths)
            filtered_labels = [temp_labels[i] for i, path in enumerate(temp_paths) if path in filtered_paths]
            self.image_paths = filtered_paths
            self.labels = filtered_labels
        else:
            self.image_paths = temp_paths
            self.labels = temp_labels
        
        print(f"✅ Loaded {len(self.labels)} images from annotation structure")
    
    def load_from_class_dirs(self, pos_dir, neg_dir):
        """Load from separate class directories"""
        print("🔧 Loading from class directory structure...")
        
        # Load positive images
        pos_files = list(pos_dir.glob("*.png")) + list(pos_dir.glob("*.jpg"))
        neg_files = list(neg_dir.glob("*.png")) + list(neg_dir.glob("*.jpg"))
        
        temp_paths = pos_files + neg_files
        temp_labels = [1] * len(pos_files) + [0] * len(neg_files)
        
        # Apply quality filtering if enabled
        if self.quality_filter and self.split == 'train':
            filtered_paths, quality_scores = self.quality_filter.filter_dataset(temp_paths)
            filtered_labels = [temp_labels[i] for i, path in enumerate(temp_paths) if path in filtered_paths]
            self.image_paths = filtered_paths
            self.labels = filtered_labels
        else:
            self.image_paths = temp_paths
            self.labels = temp_labels
        
        print(f"✅ Loaded {len(self.labels)} images from class directories")
    
    def balance_dataset(self):
        """Balance the dataset by oversampling minority class"""
        print("⚖️ Balancing dataset...")
        
        pos_indices = [i for i, label in enumerate(self.labels) if label == 1]
        neg_indices = [i for i, label in enumerate(self.labels) if label == 0]
        
        pos_count = len(pos_indices)
        neg_count = len(neg_indices)
        
        print(f"   Original: {pos_count} positive, {neg_count} negative")
        
        # Oversample minority class
        if pos_count < neg_count:
            # Oversample positive class
            needed = neg_count - pos_count
            oversampled_indices = np.random.choice(pos_indices, size=needed, replace=True)
            
            for idx in oversampled_indices:
                self.image_paths.append(self.image_paths[idx])
                self.labels.append(self.labels[idx])
        elif neg_count < pos_count:
            # Oversample negative class
            needed = pos_count - neg_count
            oversampled_indices = np.random.choice(neg_indices, size=needed, replace=True)
            
            for idx in oversampled_indices:
                self.image_paths.append(self.image_paths[idx])
                self.labels.append(self.labels[idx])
        
        final_pos = sum(self.labels)
        final_neg = len(self.labels) - final_pos
        print(f"   Balanced: {final_pos} positive, {final_neg} negative")
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Apply transformations
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            image = torch.FloatTensor(image).permute(2, 0, 1) / 255.0
        
        return image, torch.LongTensor([label])[0]

class CutMix:
    """CutMix augmentation for improved generalization"""
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    
    def __call__(self, batch):
        images, labels = batch
        batch_size = images.size(0)
        
        # Generate random indices for mixing
        indices = torch.randperm(batch_size)
        
        # Generate lambda from beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Generate bounding box
        W = images.size(3)
        H = images.size(2)
        cut_rat = np.sqrt(1. - lam)
        cut_w = np.int(W * cut_rat)
        cut_h = np.int(H * cut_rat)
        
        # Generate random center point
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        # Generate bounding box coordinates
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Apply cutmix
        images[:, :, bby1:bby2, bbx1:bbx2] = images[indices, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda based on actual cut area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        return images, labels, indices, lam

def create_enhanced_dataloaders(dataset_path, batch_size=16, num_workers=4):
    """Create enhanced dataloaders with all improvements"""
    print("🚀 Creating enhanced dataloaders...")
    
    # Training dataset with heavy augmentation
    train_dataset = EnhancedKi67Dataset(
        dataset_path=dataset_path,
        split='train',
        use_heavy_aug=True,
        quality_filter=True,
        balance_classes=True
    )
    
    # Validation dataset with light augmentation
    val_dataset = EnhancedKi67Dataset(
        dataset_path=dataset_path,
        split='val',
        use_heavy_aug=False,
        quality_filter=False,
        balance_classes=False
    )
    
    # Test dataset with no augmentation
    test_dataset = EnhancedKi67Dataset(
        dataset_path=dataset_path,
        split='test',
        use_heavy_aug=False,
        quality_filter=False,
        balance_classes=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"✅ Enhanced dataloaders created:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val: {len(val_dataset)} samples")  
    print(f"   Test: {len(test_dataset)} samples")
    
    return train_loader, val_loader, test_loader

def analyze_dataset_statistics(dataset_path):
    """Analyze dataset for potential improvements"""
    print("\n📊 DATASET ANALYSIS FOR ACCURACY IMPROVEMENT")
    print("=" * 60)
    
    try:
        # Create dataset instances
        train_dataset = EnhancedKi67Dataset(dataset_path, 'train', use_heavy_aug=False, quality_filter=False)
        val_dataset = EnhancedKi67Dataset(dataset_path, 'val', use_heavy_aug=False, quality_filter=False)
        test_dataset = EnhancedKi67Dataset(dataset_path, 'test', use_heavy_aug=False, quality_filter=False)
        
        # Analyze class distributions
        train_pos = sum(train_dataset.labels)
        train_neg = len(train_dataset.labels) - train_pos
        val_pos = sum(val_dataset.labels)
        val_neg = len(val_dataset.labels) - val_pos
        test_pos = sum(test_dataset.labels)
        test_neg = len(test_dataset.labels) - test_pos
        
        print(f"Class Distribution Analysis:")
        print(f"  Train: {train_pos} positive ({train_pos/(train_pos+train_neg)*100:.1f}%), {train_neg} negative")
        print(f"  Val:   {val_pos} positive ({val_pos/(val_pos+val_neg)*100:.1f}%), {val_neg} negative")
        print(f"  Test:  {test_pos} positive ({test_pos/(test_pos+test_neg)*100:.1f}%), {test_neg} negative")
        
        # Quality analysis
        print(f"\nQuality Analysis:")
        quality_filter = QualityFilter()
        
        sample_paths = train_dataset.image_paths[:min(100, len(train_dataset.image_paths))]
        _, quality_scores = quality_filter.filter_dataset(sample_paths, quality_threshold=0.0)
        
        avg_quality = np.mean(quality_scores)
        low_quality_count = sum(1 for score in quality_scores if score < 0.3)
        
        print(f"  Average quality score: {avg_quality:.3f}")
        print(f"  Low quality images: {low_quality_count}/{len(quality_scores)} ({low_quality_count/len(quality_scores)*100:.1f}%)")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS FOR ACCURACY IMPROVEMENT:")
        
        if abs(train_pos - train_neg) > 0.2 * (train_pos + train_neg):
            print(f"  ⚠️  Class imbalance detected - use balanced sampling")
        else:
            print(f"  ✅ Class distribution is reasonably balanced")
        
        if avg_quality < 0.5:
            print(f"  ⚠️  Low average quality - enable quality filtering")
        else:
            print(f"  ✅ Good average image quality")
        
        if low_quality_count > len(quality_scores) * 0.1:
            print(f"  ⚠️  High proportion of low-quality images - apply stricter filtering")
        else:
            print(f"  ✅ Low proportion of poor-quality images")
        
        return {
            'train_samples': len(train_dataset),
            'val_samples': len(val_dataset),
            'test_samples': len(test_dataset),
            'train_balance': train_pos / (train_pos + train_neg),
            'avg_quality': avg_quality,
            'low_quality_ratio': low_quality_count / len(quality_scores)
        }
        
    except Exception as e:
        print(f"❌ Error analyzing dataset: {e}")
        return None

def main():
    """Main function to demonstrate enhanced preprocessing"""
    print("🚀 Ki-67 Enhanced Preprocessing for Accuracy Improvement")
    print("=" * 70)
    
    # Example usage
    dataset_path = "Ki67_Dataset_for_Colab"  # Adjust path as needed
    
    # Analyze current dataset
    stats = analyze_dataset_statistics(dataset_path)
    
    if stats:
        print(f"\n🔧 Creating enhanced dataloaders with improvements...")
        
        try:
            train_loader, val_loader, test_loader = create_enhanced_dataloaders(
                dataset_path=dataset_path,
                batch_size=16,
                num_workers=4
            )
            
            print(f"\n✅ Enhanced preprocessing pipeline ready!")
            print(f"Key improvements implemented:")
            print(f"  ✅ Advanced augmentation with 15+ techniques")
            print(f"  ✅ Quality filtering to remove poor images")
            print(f"  ✅ Class balancing via intelligent oversampling")
            print(f"  ✅ Test-time augmentation support")
            print(f"  ✅ CutMix augmentation for better generalization")
            
        except Exception as e:
            print(f"❌ Error creating dataloaders: {e}")
    
    print(f"\n🎯 Next steps for accuracy improvement:")
    print(f"  1. Use the enhanced dataloaders for training")
    print(f"  2. Implement ensemble with 5+ different models")
    print(f"  3. Apply test-time augmentation during inference")
    print(f"  4. Use confidence-based prediction filtering")
    print(f"  5. Implement progressive resizing during training")

if __name__ == "__main__":
    main()
