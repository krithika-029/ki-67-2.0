#!/usr/bin/env python3
"""
Aggressive Ki-67 Project Cleanup Script
Keeps only essential files needed for the project to function

This script will:
1. Remove all backup folders and redundant files
2. Keep only 2-3 best training scripts 
3. Keep core frontend/backend/dataset
4. Remove duplicate results and old training attempts
5. Keep only essential documentation
"""

import os
import shutil
from pathlib import Path
import json
from datetime import datetime

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.absolute()

def create_backup_before_cleanup():
    """Create a final backup before aggressive cleanup"""
    backup_dir = SCRIPT_DIR / f"final_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Only backup essential files we might accidentally delete
    essential_backups = [
        "backend",
        "frontend", 
        "Ki67_Dataset_for_Colab",
        "README.md",
        "PROJECT_SUMMARY.md"
    ]
    
    backup_dir.mkdir(exist_ok=True)
    
    for item in essential_backups:
        src_path = SCRIPT_DIR / item
        if src_path.exists():
            if src_path.is_dir():
                shutil.copytree(src_path, backup_dir / item, dirs_exist_ok=True)
            else:
                shutil.copy2(src_path, backup_dir / item)
    
    return backup_dir

def get_files_to_keep():
    """Define the minimal set of files needed for the project"""
    
    # Core training scripts (keep only the best 3)
    core_training = [
        "ultra_high_accuracy_trainer.py",  # Main advanced trainer
        "maximum_accuracy_ensemble.py",    # Ultimate ensemble
        "fixed_quick_trainer.py"           # Working demo version
    ]
    
    # Essential directories
    core_directories = [
        "backend",                    # Flask API
        "frontend",                   # React frontend  
        "Ki67_Dataset_for_Colab",     # Training data
        "models"                      # Saved models directory
    ]
    
    # Essential configuration and documentation
    core_docs = [
        "README.md",
        "PROJECT_SUMMARY.md", 
        "DEPLOYMENT_READY.md",
        "setup.sh",
        "Ki67_YOLOv8_Cell_Detection_Colab.ipynb"
    ]
    
    # Essential result files (keep only the latest/best)
    essential_results = [
        "97_percent_accuracy_results.json",
        "true_97_percent_results.json"
    ]
    
    return {
        'training': core_training,
        'directories': core_directories, 
        'docs': core_docs,
        'results': essential_results
    }

def aggressive_cleanup():
    """Perform aggressive cleanup keeping only essentials"""
    
    print("🚨 AGGRESSIVE CLEANUP - Keeping only essential files!")
    
    # Create backup first
    backup_dir = create_backup_before_cleanup()
    print(f"✅ Created backup: {backup_dir}")
    
    keep_files = get_files_to_keep()
    all_keep_items = (
        keep_files['training'] + 
        keep_files['directories'] + 
        keep_files['docs'] + 
        keep_files['results'] +
        ["aggressive_cleanup.py"]  # Keep this script itself
    )
    
    # Get all items in directory
    all_items = [item.name for item in SCRIPT_DIR.iterdir() 
                 if item.name != '.git']  # Never delete .git
    
    deleted_count = 0
    kept_count = 0
    deletion_log = []
    
    for item_name in all_items:
        item_path = SCRIPT_DIR / item_name
        
        if item_name in all_keep_items:
            print(f"✅ KEEPING: {item_name}")
            kept_count += 1
        else:
            try:
                if item_path.is_dir():
                    shutil.rmtree(item_path)
                    print(f"🗑️  DELETED DIR: {item_name}")
                else:
                    item_path.unlink()
                    print(f"🗑️  DELETED FILE: {item_name}")
                
                deleted_count += 1
                deletion_log.append({
                    'name': item_name,
                    'type': 'directory' if item_path.is_dir() else 'file',
                    'size': item_path.stat().st_size if item_path.is_file() else 0
                })
            except Exception as e:
                print(f"❌ Failed to delete {item_name}: {e}")
    
    # Save cleanup log
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'operation': 'aggressive_cleanup',
        'kept_count': kept_count,
        'deleted_count': deleted_count,
        'backup_location': str(backup_dir),
        'kept_items': all_keep_items,
        'deleted_items': deletion_log
    }
    
    log_file = SCRIPT_DIR / f"cleanup_log_aggressive_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    print("\n" + "="*60)
    print("🎯 AGGRESSIVE CLEANUP COMPLETE!")
    print(f"✅ Kept: {kept_count} items")
    print(f"🗑️  Deleted: {deleted_count} items")
    print(f"💾 Backup: {backup_dir}")
    print(f"📋 Log: {log_file.name}")
    print("\n🚀 Your project is now MINIMAL and ready for production!")
    
    # Show final directory structure
    print("\n📁 FINAL PROJECT STRUCTURE:")
    print("-" * 40)
    for item in sorted(SCRIPT_DIR.iterdir()):
        if item.name.startswith('.'):
            continue
        icon = "📁" if item.is_dir() else "📄"
        print(f"{icon} {item.name}")

def verify_essentials():
    """Verify that all essential components are present"""
    keep_files = get_files_to_keep()
    all_essentials = (
        keep_files['training'] + 
        keep_files['directories'] + 
        keep_files['docs']
    )
    
    missing = []
    for item in all_essentials:
        if not (SCRIPT_DIR / item).exists():
            missing.append(item)
    
    if missing:
        print("⚠️  WARNING: Missing essential files:")
        for item in missing:
            print(f"   ❌ {item}")
        print("\nProceed anyway? (y/N): ", end="")
        response = input().strip().lower()
        if response != 'y':
            print("Cleanup cancelled.")
            return False
    
    return True

if __name__ == "__main__":
    import sys
    
    print("Ki-67 Aggressive Project Cleanup")
    print("=" * 50)
    print("This will keep only the absolute essentials:")
    print("✅ 3 core training scripts")
    print("✅ Backend + Frontend + Dataset")  
    print("✅ Essential documentation")
    print("✅ Key result files")
    print("🗑️  Everything else will be DELETED")
    
    print("\nCurrent directory:", SCRIPT_DIR)
    
    # Auto-proceed if --force flag is used
    if len(sys.argv) > 1 and sys.argv[1] == '--force':
        print("🚀 Force mode enabled - proceeding with cleanup...")
        aggressive_cleanup()
    elif verify_essentials():
        print("\nProceed with aggressive cleanup? (y/N): ", end="")
        response = input().strip().lower()
        
        if response == 'y':
            aggressive_cleanup()
        else:
            print("Cleanup cancelled.")
    else:
        print("Please restore missing files before cleanup.")