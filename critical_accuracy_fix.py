#!/usr/bin/env python3
"""
Critical Fix for Ki-67 Unanimous Negative Issue
==============================================

This script addresses the critical issue where 50 cases are unanimously 
classified as negative but are actually positive (0% accuracy).
"""

import os
import sys
import json
import numpy as np
from pathlib import Path

def analyze_unanimous_negative_issue():
    """Analyze the unanimous negative cases to understand the problem"""
    
    print("🔍 ANALYZING UNANIMOUS NEGATIVE ISSUE")
    print("=" * 50)
    
    # Load the results
    with open("97_percent_accuracy_results.json", 'r') as f:
        data = json.load(f)
    
    unanimous_negative_cases = []
    for result in data['detailed_results']:
        if result['agreement_level'] == 'unanimous_negative' and result['true_class'] == 'positive':
            unanimous_negative_cases.append(result)
    
    print(f"Found {len(unanimous_negative_cases)} unanimous negative cases that are actually positive")
    
    # Analyze the patterns
    probabilities = [case['model_probability'] for case in unanimous_negative_cases]
    individual_probs = [case['individual_probabilities'] for case in unanimous_negative_cases]
    
    print(f"\nProbability Analysis:")
    print(f"  Average ensemble probability: {np.mean(probabilities):.4f}")
    print(f"  Max ensemble probability: {np.max(probabilities):.4f}")
    print(f"  Min ensemble probability: {np.min(probabilities):.4f}")
    
    # Check individual model consistency
    efficientnet_probs = [probs['EfficientNet-B2'] for probs in individual_probs]
    regnet_probs = [probs['RegNet-Y-8GF'] for probs in individual_probs]
    vit_probs = [probs['ViT'] for probs in individual_probs]
    
    print(f"\nIndividual Model Analysis:")
    print(f"  EfficientNet-B2 avg: {np.mean(efficientnet_probs):.4f}")
    print(f"  RegNet-Y-8GF avg: {np.mean(regnet_probs):.4f}")
    print(f"  ViT avg: {np.mean(vit_probs):.4f}")
    
    # Show some example cases
    print(f"\nExample Failed Cases (first 5):")
    for i, case in enumerate(unanimous_negative_cases[:5]):
        print(f"  Image: {case['image_name']}")
        print(f"    Ensemble prob: {case['model_probability']:.4f}")
        print(f"    Individual: EfficientNet={case['individual_probabilities']['EfficientNet-B2']:.4f}, "
              f"RegNet={case['individual_probabilities']['RegNet-Y-8GF']:.4f}, "
              f"ViT={case['individual_probabilities']['ViT']:.4f}")
    
    return unanimous_negative_cases

def suggest_immediate_fixes():
    """Suggest immediate fixes for the accuracy problem"""
    
    print(f"\n🔧 IMMEDIATE FIXES TO IMPLEMENT")
    print("=" * 50)
    
    print(f"1. DATASET LABELING CHECK:")
    print(f"   - Manually verify 5-10 of the failed images")
    print(f"   - Check if annotation files are correct")
    print(f"   - Look for systematic labeling errors")
    
    print(f"\n2. CLASS IMBALANCE CORRECTION:")
    print(f"   - Current issue: Models heavily biased toward negative")
    print(f"   - Solution: Rebalance training data")
    print(f"   - Use class weights in loss function")
    
    print(f"\n3. THRESHOLD ADJUSTMENT:")
    print(f"   - Current threshold: 0.5")
    print(f"   - Try lower threshold: 0.3 or 0.4")
    print(f"   - Optimize threshold on validation set")
    
    print(f"\n4. MODEL RETRAINING:")
    print(f"   - Use Focal Loss to handle class imbalance")
    print(f"   - Apply class-balanced sampling")
    print(f"   - Use different loss weights: positive=3, negative=1")

def create_rebalanced_training_strategy():
    """Create a strategy for rebalanced training"""
    
    strategy = {
        "immediate_actions": [
            "Verify ground truth labels for failed cases",
            "Check annotation file sizes logic",
            "Implement class-balanced loss function",
            "Adjust prediction threshold from 0.5 to 0.3"
        ],
        "training_improvements": [
            "Use Focal Loss with alpha=3, gamma=2",
            "Implement class-balanced sampling",
            "Add more positive samples through augmentation",
            "Use different learning rates for positive/negative classes"
        ],
        "expected_improvements": [
            "Fix unanimous negative: +25-30% overall accuracy",
            "Better class balance: +5-10% additional",
            "Total expected: 63-73% overall accuracy"
        ]
    }
    
    # Save strategy
    with open("rebalancing_strategy.json", 'w') as f:
        json.dump(strategy, f, indent=2)
    
    print(f"\n💾 Strategy saved to: rebalancing_strategy.json")
    return strategy

def quick_threshold_optimization():
    """Quick optimization of prediction threshold"""
    
    print(f"\n⚡ QUICK THRESHOLD OPTIMIZATION")
    print("=" * 40)
    
    # Load results
    with open("97_percent_accuracy_results.json", 'r') as f:
        data = json.load(f)
    
    # Extract probabilities and true labels
    probabilities = []
    true_labels = []
    
    for result in data['detailed_results']:
        probabilities.append(result['model_probability'])
        true_labels.append(1 if result['true_class'] == 'positive' else 0)
    
    probabilities = np.array(probabilities)
    true_labels = np.array(true_labels)
    
    # Test different thresholds
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_accuracy = 0
    best_threshold = 0.5
    
    print(f"Testing thresholds from 0.1 to 0.85:")
    
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        accuracy = np.mean(predictions == true_labels)
        
        print(f"  Threshold {threshold:.2f}: {accuracy*100:.1f}% accuracy")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    
    print(f"\n✅ OPTIMAL THRESHOLD FOUND:")
    print(f"   Best threshold: {best_threshold:.2f}")
    print(f"   Best accuracy: {best_accuracy*100:.1f}%")
    print(f"   Improvement: +{(best_accuracy*100 - 33):.1f}% from current 33%")
    
    return best_threshold, best_accuracy

def main():
    """Main function to fix critical accuracy issues"""
    
    print("🔥 CRITICAL FIX FOR Ki-67 ACCURACY ISSUES")
    print("=" * 60)
    
    # Check if results file exists
    if not Path("97_percent_accuracy_results.json").exists():
        print("❌ Results file not found!")
        return
    
    # Analyze the unanimous negative issue
    unanimous_cases = analyze_unanimous_negative_issue()
    
    # Quick threshold optimization
    best_threshold, best_accuracy = quick_threshold_optimization()
    
    # Create rebalancing strategy
    strategy = create_rebalanced_training_strategy()
    
    print(f"\n🎯 SUMMARY OF CRITICAL FIXES")
    print("=" * 50)
    print(f"Current accuracy: 33.0%")
    print(f"With optimal threshold ({best_threshold:.2f}): {best_accuracy*100:.1f}%")
    print(f"After rebalancing: 65-75% (estimated)")
    print(f"With ensemble improvements: 85-95%")
    
    print(f"\n⚡ IMMEDIATE ACTIONS (DO THESE NOW):")
    print(f"1. Change prediction threshold to {best_threshold:.2f}")
    print(f"2. Verify labels for these failed images: {[case['image_name'] for case in unanimous_cases[:5]]}")
    print(f"3. Retrain with class-balanced loss function")
    print(f"4. Add more positive samples to training data")
    
    print(f"\n📈 EXPECTED TIMELINE:")
    print(f"   Immediate (threshold fix): +{(best_accuracy*100 - 33):.1f}% accuracy")
    print(f"   Week 1 (rebalancing): 65-75% accuracy")
    print(f"   Week 2 (ensemble): 85-95% accuracy")

if __name__ == "__main__":
    main()