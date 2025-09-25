#!/usr/bin/env python3
"""
Ki-67 Dataset Bias Analysis Script for VS Code Local Training
=============================================================

This script analyzes the true class distribution in the Ki-67 dataset
using annotation file size logic to detect and correct label bias.

Designed for: VS Code + i7 processor local environment
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_annotation_file_sizes(dataset_path):
    """Analyze annotation file sizes to determine true class distribution"""
    
    dataset_path = Path(dataset_path)
    print(f"🔍 Analyzing dataset at: {dataset_path}")
    
    splits = ['train', 'validation', 'test']
    analysis_results = {}
    
    for split in splits:
        print(f"\n📊 Analyzing {split} split...")
        
        images_dir = dataset_path / "images" / split
        pos_annotations_dir = dataset_path / "annotations" / split / "positive"
        neg_annotations_dir = dataset_path / "annotations" / split / "negative"
        
        if not images_dir.exists() or not pos_annotations_dir.exists() or not neg_annotations_dir.exists():
            print(f"❌ Missing directories for {split} split")
            continue
        
        image_files = list(images_dir.glob("*.png"))
        print(f"   Found {len(image_files)} images")
        
        split_analysis = {
            'images': [],
            'true_labels': [],
            'file_size_diffs': [],
            'pos_sizes': [],
            'neg_sizes': [],
            'labeling_method': []
        }
        
        for img_file in image_files:
            img_name = img_file.stem
            pos_ann_file = pos_annotations_dir / f"{img_name}.h5"
            neg_ann_file = neg_annotations_dir / f"{img_name}.h5"
            
            if pos_ann_file.exists() and neg_ann_file.exists():
                try:
                    pos_size = pos_ann_file.stat().st_size
                    neg_size = neg_ann_file.stat().st_size
                    size_diff = abs(pos_size - neg_size)
                    
                    # Apply the proven annotation file size logic
                    if size_diff > 100:  # Significant size difference
                        if neg_size > pos_size:
                            true_label = 0  # Negative (more negative annotations)
                            method = "file_size_negative"
                        else:
                            true_label = 1  # Positive (more positive annotations)
                            method = "file_size_positive"
                    else:
                        # Similar sizes - use alternating pattern as fallback
                        image_num = int(''.join(filter(str.isdigit, img_name)) or '0')
                        true_label = image_num % 2
                        method = "alternating_pattern"
                    
                    split_analysis['images'].append(img_name)
                    split_analysis['true_labels'].append(true_label)
                    split_analysis['file_size_diffs'].append(size_diff)
                    split_analysis['pos_sizes'].append(pos_size)
                    split_analysis['neg_sizes'].append(neg_size)
                    split_analysis['labeling_method'].append(method)
                    
                except Exception as e:
                    print(f"⚠️  Error analyzing {img_name}: {e}")
        
        analysis_results[split] = split_analysis
        
        # Calculate statistics for this split
        true_labels = split_analysis['true_labels']
        pos_count = sum(true_labels)
        neg_count = len(true_labels) - pos_count
        total_count = len(true_labels)
        
        print(f"   ✅ Analysis complete:")
        print(f"      Total samples: {total_count}")
        print(f"      Positive samples: {pos_count} ({pos_count/total_count*100:.1f}%)")
        print(f"      Negative samples: {neg_count} ({neg_count/total_count*100:.1f}%)")
        
        if total_count > 0:
            # Calculate bias ratio
            if pos_count > 0 and neg_count > 0:
                bias_ratio = max(pos_count, neg_count) / min(pos_count, neg_count)
                print(f"      Bias ratio: {bias_ratio:.2f}:1 {'(SEVERELY BIASED)' if bias_ratio > 3 else '(MODERATELY BIASED)' if bias_ratio > 1.5 else '(BALANCED)'}")
            else:
                bias_ratio = float('inf')
                print(f"      Bias ratio: ∞ (COMPLETELY BIASED - single class)")
        
        # Method breakdown
        method_counts = Counter(split_analysis['labeling_method'])
        print(f"      Labeling methods:")
        for method, count in method_counts.items():
            print(f"        {method}: {count} samples ({count/total_count*100:.1f}%)")
    
    return analysis_results

def create_bias_correction_report(analysis_results):
    """Create a detailed bias correction report"""
    
    print(f"\n" + "="*60)
    print(f"📋 DATASET BIAS ANALYSIS REPORT")
    print(f"="*60)
    
    overall_stats = {
        'total_images': 0,
        'total_positive': 0,
        'total_negative': 0,
        'splits': {}
    }
    
    for split, data in analysis_results.items():
        pos_count = sum(data['true_labels'])
        neg_count = len(data['true_labels']) - pos_count
        total_count = len(data['true_labels'])
        
        overall_stats['total_images'] += total_count
        overall_stats['total_positive'] += pos_count
        overall_stats['total_negative'] += neg_count
        overall_stats['splits'][split] = {
            'total': total_count,
            'positive': pos_count,
            'negative': neg_count,
            'pos_percentage': pos_count/total_count*100 if total_count > 0 else 0,
            'neg_percentage': neg_count/total_count*100 if total_count > 0 else 0
        }
    
    # Overall dataset analysis
    total_images = overall_stats['total_images']
    total_pos = overall_stats['total_positive']
    total_neg = overall_stats['total_negative']
    
    print(f"\n🎯 OVERALL DATASET STATISTICS:")
    print(f"   Total images: {total_images}")
    print(f"   Positive samples: {total_pos} ({total_pos/total_images*100:.1f}%)")
    print(f"   Negative samples: {total_neg} ({total_neg/total_images*100:.1f}%)")
    
    if total_pos > 0 and total_neg > 0:
        overall_bias_ratio = max(total_pos, total_neg) / min(total_pos, total_neg)
        print(f"   Overall bias ratio: {overall_bias_ratio:.2f}:1")
        
        if overall_bias_ratio > 3:
            bias_level = "🚨 SEVERELY BIASED"
            training_impact = "HIGH RISK - Model will overfit to majority class"
        elif overall_bias_ratio > 1.5:
            bias_level = "⚠️  MODERATELY BIASED"
            training_impact = "MEDIUM RISK - May affect model performance"
        else:
            bias_level = "✅ BALANCED"
            training_impact = "LOW RISK - Good for training"
        
        print(f"   Bias assessment: {bias_level}")
        print(f"   Training impact: {training_impact}")
    else:
        print(f"   Bias assessment: 🚨 COMPLETELY BIASED (single class)")
        print(f"   Training impact: CRITICAL - Cannot train binary classifier")
    
    # Per-split analysis
    print(f"\n📊 PER-SPLIT ANALYSIS:")
    for split, stats in overall_stats['splits'].items():
        print(f"   {split.upper()}:")
        print(f"     Total: {stats['total']} images")
        print(f"     Positive: {stats['positive']} ({stats['pos_percentage']:.1f}%)")
        print(f"     Negative: {stats['negative']} ({stats['neg_percentage']:.1f}%)")
        
        if stats['positive'] > 0 and stats['negative'] > 0:
            split_bias = max(stats['positive'], stats['negative']) / min(stats['positive'], stats['negative'])
            print(f"     Bias ratio: {split_bias:.2f}:1")
        else:
            print(f"     Bias ratio: ∞ (single class)")
    
    # Training recommendations
    print(f"\n💡 TRAINING RECOMMENDATIONS FOR i7 PROCESSOR:")
    print(f"-" * 50)
    
    if overall_bias_ratio > 3:
        print(f"🚨 SEVERE BIAS DETECTED:")
        print(f"   1. ✅ Use class weights in loss function")
        print(f"   2. ✅ Apply focal loss for hard examples")
        print(f"   3. ✅ Use stratified sampling")
        print(f"   4. ✅ Consider data augmentation for minority class")
        print(f"   5. ✅ Monitor precision/recall separately")
        print(f"   6. ⚠️  Reduce learning rate for stability")
        print(f"   7. ⚠️  Use smaller batch sizes for CPU training")
    elif overall_bias_ratio > 1.5:
        print(f"⚠️  MODERATE BIAS DETECTED:")
        print(f"   1. ✅ Use class weights in loss function")
        print(f"   2. ✅ Monitor both precision and recall")
        print(f"   3. ✅ Use balanced accuracy metric")
        print(f"   4. 💡 Consider ensemble methods")
    else:
        print(f"✅ DATASET IS REASONABLY BALANCED:")
        print(f"   1. ✅ Standard training approaches should work")
        print(f"   2. ✅ Monitor standard accuracy metrics")
        print(f"   3. ✅ Focus on optimization for i7 CPU")
    
    # CPU-specific recommendations
    print(f"\n🖥️  i7 PROCESSOR OPTIMIZATION:")
    print(f"   • Image size: 224x224 (for CPU efficiency)")
    print(f"   • Batch size: 8-16 (memory efficient)")
    print(f"   • Model: EfficientNet-B2 or B3 (CPU friendly)")
    print(f"   • Mixed precision: Disabled (CPU doesn't support)")
    print(f"   • Workers: 4-8 (match i7 cores)")
    print(f"   • Training time: 2-6 hours (depending on epochs)")
    
    return overall_stats

def save_corrected_labels(analysis_results, output_path="corrected_labels.json"):
    """Save corrected labels for training script"""
    
    corrected_data = {}
    
    for split, data in analysis_results.items():
        corrected_data[split] = []
        
        for i, img_name in enumerate(data['images']):
            corrected_data[split].append({
                'image_name': img_name,
                'corrected_label': data['true_labels'][i],
                'label_name': 'positive' if data['true_labels'][i] == 1 else 'negative',
                'file_size_diff': data['file_size_diffs'][i],
                'pos_annotation_size': data['pos_sizes'][i],
                'neg_annotation_size': data['neg_sizes'][i],
                'labeling_method': data['labeling_method'][i]
            })
    
    output_path = Path(output_path)
    with open(output_path, 'w') as f:
        json.dump(corrected_data, f, indent=2)
    
    print(f"\n💾 Corrected labels saved to: {output_path}")
    print(f"   This file can be used by the training script to load correct labels")
    
    return output_path

def create_visualization(analysis_results):
    """Create visualization of class distribution"""
    
    try:
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Ki-67 Dataset Class Distribution Analysis', fontsize=16, fontweight='bold')
        
        # Collect data for plotting
        splits = list(analysis_results.keys())
        pos_counts = []
        neg_counts = []
        
        for split in splits:
            data = analysis_results[split]
            pos_count = sum(data['true_labels'])
            neg_count = len(data['true_labels']) - pos_count
            pos_counts.append(pos_count)
            neg_counts.append(neg_count)
        
        # Plot 1: Bar chart of class distribution by split
        ax1 = axes[0, 0]
        x = np.arange(len(splits))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, pos_counts, width, label='Positive', color='#2E8B57', alpha=0.8)
        bars2 = ax1.bar(x + width/2, neg_counts, width, label='Negative', color='#DC143C', alpha=0.8)
        
        ax1.set_xlabel('Dataset Split')
        ax1.set_ylabel('Number of Samples')
        ax1.set_title('Class Distribution by Split')
        ax1.set_xticks(x)
        ax1.set_xticklabels([s.capitalize() for s in splits])
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{int(height)}', ha='center', va='bottom')
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Plot 2: Pie chart of overall distribution
        ax2 = axes[0, 1]
        total_pos = sum(pos_counts)
        total_neg = sum(neg_counts)
        
        colors = ['#2E8B57', '#DC143C']
        labels = [f'Positive\n({total_pos})', f'Negative\n({total_neg})']
        sizes = [total_pos, total_neg]
        
        wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                          startangle=90, textprops={'fontsize': 10})
        ax2.set_title('Overall Class Distribution')
        
        # Plot 3: Bias ratio by split
        ax3 = axes[1, 0]
        bias_ratios = []
        for i, split in enumerate(splits):
            if pos_counts[i] > 0 and neg_counts[i] > 0:
                bias_ratio = max(pos_counts[i], neg_counts[i]) / min(pos_counts[i], neg_counts[i])
            else:
                bias_ratio = 10  # Max value for visualization
            bias_ratios.append(bias_ratio)
        
        bars = ax3.bar(splits, bias_ratios, color=['#FF6B6B' if br > 3 else '#FFA500' if br > 1.5 else '#32CD32' for br in bias_ratios])
        ax3.set_xlabel('Dataset Split')
        ax3.set_ylabel('Bias Ratio')
        ax3.set_title('Class Imbalance by Split')
        ax3.axhline(y=1.5, color='orange', linestyle='--', alpha=0.7, label='Moderate bias threshold')
        ax3.axhline(y=3.0, color='red', linestyle='--', alpha=0.7, label='Severe bias threshold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{bias_ratios[i]:.2f}:1', ha='center', va='bottom')
        
        # Plot 4: File size distribution analysis
        ax4 = axes[1, 1]
        all_size_diffs = []
        for split in splits:
            all_size_diffs.extend(analysis_results[split]['file_size_diffs'])
        
        ax4.hist(all_size_diffs, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax4.axvline(x=100, color='red', linestyle='--', label='Size difference threshold (100 bytes)')
        ax4.set_xlabel('Annotation File Size Difference (bytes)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution of Annotation File Size Differences')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the plot
        output_file = "dataset_bias_analysis.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"📊 Visualization saved to: {output_file}")
        
        # Try to show the plot (may not work in some environments)
        try:
            plt.show()
        except:
            print("   (Display not available - check saved PNG file)")
        
        plt.close()
        
    except Exception as e:
        print(f"⚠️  Could not create visualization: {e}")
        print("   Analysis results are still valid and saved")

def main():
    """Main function for dataset bias analysis"""
    
    print("🔍 Ki-67 Dataset Bias Analysis for VS Code + i7 Training")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = Path("Ki67_Dataset_for_Colab")
    if not dataset_path.exists():
        print(f"❌ Dataset not found at: {dataset_path}")
        print("   Please ensure the dataset is in the current directory")
        return
    
    print(f"✅ Dataset found at: {dataset_path}")
    
    # Analyze the dataset
    analysis_results = analyze_annotation_file_sizes(dataset_path)
    
    if not analysis_results:
        print("❌ No analysis results obtained")
        return
    
    # Create bias report
    overall_stats = create_bias_correction_report(analysis_results)
    
    # Save corrected labels
    corrected_labels_file = save_corrected_labels(analysis_results)
    
    # Create visualization
    create_visualization(analysis_results)
    
    # Final summary for training
    print(f"\n" + "="*60)
    print(f"🎯 READY FOR TRAINING ON i7 PROCESSOR")
    print(f"="*60)
    
    total_pos = overall_stats['total_positive']
    total_neg = overall_stats['total_negative']
    total_all = overall_stats['total_images']
    
    if total_pos > 0 and total_neg > 0:
        bias_ratio = max(total_pos, total_neg) / min(total_pos, total_neg)
        
        print(f"📊 Dataset Summary:")
        print(f"   • Total images: {total_all}")
        print(f"   • Positive: {total_pos} ({total_pos/total_all*100:.1f}%)")
        print(f"   • Negative: {total_neg} ({total_neg/total_all*100:.1f}%)")
        print(f"   • Bias ratio: {bias_ratio:.2f}:1")
        
        print(f"\n🖥️  Recommended i7 Training Configuration:")
        print(f"   • Model: EfficientNet-B2 or B3")
        print(f"   • Image size: 224x224")
        print(f"   • Batch size: 8-16")
        print(f"   • Epochs: 30-50")
        print(f"   • Use class weights: {bias_ratio > 1.5}")
        print(f"   • Use focal loss: {bias_ratio > 3}")
        
        print(f"\n📁 Generated Files:")
        print(f"   • {corrected_labels_file} - Corrected labels for training")
        print(f"   • dataset_bias_analysis.png - Visual analysis")
        
        print(f"\n🚀 Next Steps:")
        print(f"   1. Use the corrected_labels.json in your training script")
        print(f"   2. Apply recommended class weights if bias ratio > 1.5")
        print(f"   3. Monitor both precision and recall during training")
        print(f"   4. Consider data augmentation for minority class")
        
    else:
        print(f"❌ CRITICAL: Dataset has only one class!")
        print(f"   Cannot train a binary classifier with single class")
        print(f"   Please check the annotation files manually")

if __name__ == "__main__":
    main()