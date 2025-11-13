import os
import shutil
from sklearn.model_selection import train_test_split
from pathlib import Path

def split_dataset(processed_dir='data/processed', 
                  splits_dir='data/splits',
                  train_ratio=0.7, val_ratio=0.15):
    """Split dataset into train/val/test sets"""
    
    # Create directories
    for split in ['train', 'val', 'test']:
        os.makedirs(f"{splits_dir}/{split}/images", exist_ok=True)
        os.makedirs(f"{splits_dir}/{split}/labels", exist_ok=True)
    
    # Collect all annotated images
    all_images = []
    for sign_dir in Path(processed_dir).iterdir():
        if sign_dir.is_dir():
            for img_file in sign_dir.glob('*.jpg'):
                label_file = img_file.with_suffix('.txt')
                if label_file.exists():
                    all_images.append((img_file, label_file))
    
    print(f"Total annotated images: {len(all_images)}")
    
    # Split dataset
    train_data, temp_data = train_test_split(all_images, train_size=train_ratio, random_state=42)
    val_data, test_data = train_test_split(temp_data, train_size=val_ratio/(1-train_ratio), random_state=42)
    
    # Copy files to respective directories
    def copy_files(data_list, split_name):
        for img_path, label_path in data_list:
            shutil.copy(img_path, f"{splits_dir}/{split_name}/images/{img_path.name}")
            shutil.copy(label_path, f"{splits_dir}/{split_name}/labels/{label_path.name}")
    
    copy_files(train_data, 'train')
    copy_files(val_data, 'val')
    copy_files(test_data, 'test')
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    print("Dataset split complete!")

if __name__ == "__main__":
    split_dataset()