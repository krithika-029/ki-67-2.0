#!/usr/bin/env python3
"""
Training Monitor for Ki-67 Model
================================

This script monitors the training progress and provides status updates.
"""

import time
import os
from pathlib import Path

def check_training_status():
    """Check if training is running and show status"""
    
    print("🔍 Ki-67 Training Status Monitor")
    print("=" * 40)
    
    # Check if model file exists (indicates training started)
    model_file = Path("best_ki67_model.pth")
    
    if model_file.exists():
        # Get file modification time
        mod_time = model_file.stat().st_mtime
        current_time = time.time()
        time_since_update = current_time - mod_time
        
        print(f"✅ Training in progress!")
        print(f"📁 Model file: {model_file}")
        print(f"⏱️  Last updated: {time_since_update/60:.1f} minutes ago")
        
        if time_since_update < 300:  # 5 minutes
            print(f"🟢 Status: ACTIVE (recently updated)")
        elif time_since_update < 900:  # 15 minutes  
            print(f"🟡 Status: RUNNING (batch processing)")
        else:
            print(f"🔴 Status: POSSIBLY STUCK (check logs)")
        
    else:
        print(f"⚠️  Model file not found - training may not have started yet")
        print(f"💡 Expected files after training starts:")
        print(f"   • best_ki67_model.pth")
    
    # Training expectations
    print(f"\n📊 Training Expectations:")
    print(f"   Dataset: 1338 images (28% positive, 72% negative)")
    print(f"   Bias correction: 2.32x positive weight")
    print(f"   Architecture: EfficientNet-B2")
    print(f"   Training time: 2-4 hours on i7 CPU")
    print(f"   Target accuracy: 75-90% (with bias correction)")
    
    print(f"\n🎯 Success Indicators:")
    print(f"   • Balanced accuracy > 75%")
    print(f"   • Training loss decreasing")
    print(f"   • Validation accuracy improving")
    print(f"   • Both precision and recall > 70%")

if __name__ == "__main__":
    check_training_status()