#!/usr/bin/env python3
"""
Quick Ki-67 Bias Detection and Training Status
===============================================

This script provides a quick overview of the dataset bias and training readiness
for VS Code + i7 processor environment without heavy dependencies.
"""

import os
import json
from pathlib import Path
from collections import Counter

def quick_bias_check():
    """Quick bias check using the already generated corrected_labels.json"""
    
    print("🔍 Quick Ki-67 Dataset Bias Check for VS Code + i7")
    print("=" * 55)
    
    # Check if corrected labels exist
    corrected_labels_file = Path("corrected_labels.json")
    
    if not corrected_labels_file.exists():
        print("❌ corrected_labels.json not found")
        print("   Please run: python analyze_dataset_bias.py first")
        return False
    
    # Load and analyze corrected labels
    with open(corrected_labels_file, 'r') as f:
        data = json.load(f)
    
    print("✅ Corrected labels found. Analyzing bias...")
    
    total_stats = {
        'total_images': 0,
        'total_positive': 0,
        'total_negative': 0
    }
    
    print(f"\n📊 Dataset Analysis:")
    print("-" * 30)
    
    for split in ['train', 'validation', 'test']:
        if split in data:
            split_data = data[split]
            total_samples = len(split_data)
            positive_samples = sum(1 for item in split_data if item['corrected_label'] == 1)
            negative_samples = total_samples - positive_samples
            
            total_stats['total_images'] += total_samples
            total_stats['total_positive'] += positive_samples
            total_stats['total_negative'] += negative_samples
            
            pos_pct = positive_samples / total_samples * 100 if total_samples > 0 else 0
            neg_pct = negative_samples / total_samples * 100 if total_samples > 0 else 0
            
            if positive_samples > 0 and negative_samples > 0:
                bias_ratio = max(positive_samples, negative_samples) / min(positive_samples, negative_samples)
            else:
                bias_ratio = float('inf')
            
            print(f"{split.upper()}:")
            print(f"  Total: {total_samples} images")
            print(f"  Positive: {positive_samples} ({pos_pct:.1f}%)")
            print(f"  Negative: {negative_samples} ({neg_pct:.1f}%)")
            print(f"  Bias ratio: {bias_ratio:.2f}:1")
            print()
    
    # Overall statistics
    total_images = total_stats['total_images']
    total_pos = total_stats['total_positive']
    total_neg = total_stats['total_negative']
    
    overall_bias = max(total_pos, total_neg) / min(total_pos, total_neg) if total_pos > 0 and total_neg > 0 else float('inf')
    
    print(f"🎯 OVERALL DATASET:")
    print(f"  Total images: {total_images}")
    print(f"  Positive: {total_pos} ({total_pos/total_images*100:.1f}%)")
    print(f"  Negative: {total_neg} ({total_neg/total_images*100:.1f}%)")
    print(f"  Overall bias ratio: {overall_bias:.2f}:1")
    
    # Bias assessment
    if overall_bias > 3:
        bias_level = "🚨 SEVERELY BIASED"
        recommendation = "CRITICAL - Use strong class weights and focal loss"
    elif overall_bias > 2:
        bias_level = "⚠️  MODERATELY BIASED"
        recommendation = "IMPORTANT - Use class weights in training"
    elif overall_bias > 1.5:
        bias_level = "⚠️  SLIGHTLY BIASED"
        recommendation = "RECOMMENDED - Monitor precision/recall"
    else:
        bias_level = "✅ BALANCED"
        recommendation = "GOOD - Standard training should work"
    
    print(f"  Assessment: {bias_level}")
    print(f"  Recommendation: {recommendation}")
    
    return True, overall_bias, total_pos, total_neg, total_images

def check_training_readiness():
    """Check if system is ready for training"""
    
    print(f"\n🖥️  VS Code + i7 Training Readiness Check:")
    print("-" * 45)
    
    # Check dataset
    dataset_path = Path("Ki67_Dataset_for_Colab")
    if dataset_path.exists():
        print("✅ Dataset found: Ki67_Dataset_for_Colab")
    else:
        print("❌ Dataset not found")
        return False
    
    # Check corrected labels
    if Path("corrected_labels.json").exists():
        print("✅ Corrected labels available")
    else:
        print("⚠️  Corrected labels missing (will use file size logic)")
    
    # Check Python packages
    missing_packages = []
    
    packages_to_check = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('timm', 'Timm'),
        ('sklearn', 'Scikit-learn'),
        ('PIL', 'Pillow'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas')
    ]
    
    for package, name in packages_to_check:
        try:
            __import__(package)
            print(f"✅ {name} available")
        except ImportError:
            print(f"❌ {name} missing")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n📦 Install missing packages:")
        print(f"   pip install torch torchvision timm scikit-learn pillow numpy pandas")
        return False
    
    print(f"\n🚀 System Ready for Training!")
    return True

def training_recommendations(bias_ratio, total_pos, total_neg):
    """Provide specific training recommendations"""
    
    print(f"\n💡 Training Recommendations for i7 Processor:")
    print("-" * 50)
    
    print(f"🔧 Configuration:")
    print(f"  • Model: EfficientNet-B2 or B3 (CPU efficient)")
    print(f"  • Image size: 224x224 (CPU optimized)")
    print(f"  • Batch size: 8-12 (i7 memory optimized)")
    print(f"  • Workers: 4-6 (match i7 cores)")
    print(f"  • Epochs: 25-35 (reasonable for CPU)")
    print(f"  • Expected time: 2-6 hours")
    
    print(f"\n⚖️  Bias Correction:")
    if bias_ratio > 3:
        weight_ratio = bias_ratio
        print(f"  • 🚨 CRITICAL BIAS: {bias_ratio:.2f}:1 ratio")
        print(f"  • Use positive weight: {weight_ratio:.3f}")
        print(f"  • Apply focal loss (gamma=2.0)")
        print(f"  • Monitor precision AND recall")
        print(f"  • Use balanced accuracy metric")
    elif bias_ratio > 2:
        weight_ratio = bias_ratio * 0.8  # Slightly reduced
        print(f"  • ⚠️  MODERATE BIAS: {bias_ratio:.2f}:1 ratio")
        print(f"  • Use positive weight: {weight_ratio:.3f}")
        print(f"  • Monitor both precision and recall")
        print(f"  • Consider data augmentation for minority class")
    else:
        print(f"  • ✅ MANAGEABLE BIAS: {bias_ratio:.2f}:1 ratio")
        print(f"  • Standard class weights should work")
        print(f"  • Monitor standard accuracy metrics")
    
    print(f"\n📊 Expected Performance:")
    if total_pos < 50:
        print(f"  • ⚠️  Limited positive samples ({total_pos}) - challenging")
        print(f"  • Target accuracy: 70-85% (realistic for small dataset)")
        print(f"  • Focus on precision for positive class")
    elif total_pos < 200:
        print(f"  • 📈 Moderate positive samples ({total_pos}) - good potential")
        print(f"  • Target accuracy: 75-90%")
        print(f"  • Balanced approach should work")
    else:
        print(f"  • ✅ Good positive samples ({total_pos}) - excellent potential")
        print(f"  • Target accuracy: 85-95%")
        print(f"  • Strong performance expected")

def main():
    """Main function for quick bias check"""
    
    success, bias_ratio, total_pos, total_neg, total_images = quick_bias_check()
    
    if not success:
        return
    
    ready = check_training_readiness()
    
    training_recommendations(bias_ratio, total_pos, total_neg)
    
    print(f"\n🎯 Next Steps:")
    print("-" * 15)
    
    if ready:
        print("1. ✅ All systems ready!")
        print("2. 🚀 Run training script:")
        print("   python train_ki67_vscode_i7.py")
        print("3. ⏱️  Expected completion: 2-6 hours")
        print("4. 📊 Monitor both accuracy and balanced accuracy")
    else:
        print("1. 📦 Install missing packages first")
        print("2. 🔄 Re-run this check")
        print("3. 🚀 Then start training")
    
    print(f"\n📋 Summary:")
    print(f"  Dataset: {total_images} images ({total_pos} pos, {total_neg} neg)")
    print(f"  Bias: {bias_ratio:.2f}:1 ratio")
    print(f"  Platform: VS Code + i7 CPU optimized")
    print(f"  Ready: {'✅ Yes' if ready else '❌ Install packages first'}")

if __name__ == "__main__":
    main()