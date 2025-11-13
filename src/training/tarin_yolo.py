from ultralytics import YOLO
import torch
import os
from pathlib import Path
import yaml

def check_dataset():
    """Verify dataset exists and is properly formatted"""
    print("\n" + "="*60)
    print("CHECKING DATASET")
    print("="*60)
    
    data_yaml_path = 'config/data.yaml'
    
    if not os.path.exists(data_yaml_path):
        print("❌ Error: config/data.yaml not found!")
        print("Please create config/data.yaml first.")
        return False
    
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    required_fields = ['path', 'train', 'val', 'nc', 'names']
    for field in required_fields:
        if field not in data_config:
            print(f"❌ Error: '{field}' not found in data.yaml")
            return False
    
    base_path = Path(data_config['path'])
    train_path = base_path / data_config['train']
    val_path = base_path / data_config['val']
    
    if not train_path.exists():
        print(f"❌ Error: Training directory not found: {train_path}")
        return False
    
    if not val_path.exists():
        print(f"❌ Error: Validation directory not found: {val_path}")
        return False
    
    train_images = list(train_path.glob('*.jpg')) + list(train_path.glob('*.png'))
    val_images = list(val_path.glob('*.jpg')) + list(val_path.glob('*.png'))
    
    print(f"\n✓ Dataset configuration valid")
    print(f"✓ Training images: {len(train_images)}")
    print(f"✓ Validation images: {len(val_images)}")
    print(f"✓ Number of classes: {data_config['nc']}")
    print(f"✓ Class names: {data_config['names']}")
    
    if len(train_images) < 10:
        print("\n⚠️  WARNING: Very few training images!")
        print("   Recommended: 100+ images per class for good results")
    
    return True

def train_model(epochs=100, batch_size=16, img_size=640, model_size='n'):
    """
    Train YOLOv8 model for sign detection
    
    Args:
        epochs: Number of training epochs (default: 100)
        batch_size: Batch size (default: 16, reduce if memory issues)
        img_size: Image size for training (default: 640)
        model_size: YOLO model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
    """
    
    print("\n" + "="*60)
    print("YOLO TRAINING SCRIPT - MARATHI SIGN LANGUAGE")
    print("="*60)
    
    if not check_dataset():
        print("\n❌ Dataset check failed. Please fix the issues above.")
        return
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Using device: {device}")
    
    if device == 'cpu':
        print("⚠️  Training on CPU will be slow. GPU recommended.")
        batch_size = min(batch_size, 8)  # Reduce batch size for CPU
        print(f"   Adjusted batch size to {batch_size} for CPU")
    
    output_dir = 'models/yolo'
    os.makedirs(output_dir, exist_ok=True)
    
    model_name = f'yolov8{model_size}.pt'
    print(f"\n📥 Loading pre-trained model: {model_name}")
    
    try:
        model = YOLO(model_name)
        print(f"✓ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    print("\n" + "="*60)
    print("TRAINING PARAMETERS")
    print("="*60)
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {img_size}")
    print(f"Model: YOLOv8{model_size}")
    print(f"Device: {device}")
    print("="*60)
    
    
    print("\n🚀 Starting training...")
    print("This may take 1-4 hours depending on your hardware.")
    print("You can monitor progress in the terminal.\n")
    
    try:
        results = model.train(
            data='config/data.yaml',
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            name='marathi_sign_detector',
            patience=20,              # Early stopping patience
            save=True,                # Save checkpoints
            device=device,
            workers=4,                # Number of dataloader workers
            project=output_dir,
            exist_ok=True,            
            pretrained=True,          
            optimizer='auto',         
            verbose=True,             
            seed=42,                  
            deterministic=True,       
            single_cls=False,         
            rect=False,               
            cos_lr=False,             
            close_mosaic=10,          
            resume=False,             
            amp=True,                 
            fraction=1.0,             
            profile=False,            
            freeze=None,              
            
            hsv_h=0.015,              
            hsv_s=0.7,                
            hsv_v=0.4,                
            degrees=0.0,              
            translate=0.1,            
            scale=0.5,                
            shear=0.0,                
            perspective=0.0,          
            flipud=0.0,               
            fliplr=0.5,               
            mosaic=1.0,               
            mixup=0.0,                
            copy_paste=0.0,           
        )
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        print(f"\n📊 Training Results:")
        print(f"   Best model saved at: {output_dir}/marathi_sign_detector/weights/best.pt")
        print(f"   Last model saved at: {output_dir}/marathi_sign_detector/weights/last.pt")
        print(f"   Training plots saved in: {output_dir}/marathi_sign_detector/")
        
        # Print metrics if available
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            print(f"\n📈 Final Metrics:")
            if 'metrics/mAP50(B)' in metrics:
                print(f"   mAP@50: {metrics['metrics/mAP50(B)']:.4f}")
            if 'metrics/mAP50-95(B)' in metrics:
                print(f"   mAP@50-95: {metrics['metrics/mAP50-95(B)']:.4f}")
        
        print("\n🎉 You can now run inference with:")
        print("   python src/inference/detect.py")
        print("   OR")
        print("   python main.py")
        
        return results
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("Partial results saved in:", output_dir)
        return None
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        print("\nTroubleshooting tips:")
        print("1. Reduce batch_size if you get memory errors")
        print("2. Check if all annotation files are in correct YOLO format")
        print("3. Ensure images and labels have matching filenames")
        return None

def validate_model(model_path='models/yolo/marathi_sign_detector/weights/best.pt'):
    """Validate trained model"""
    print("\n" + "="*60)
    print("VALIDATING MODEL")
    print("="*60)
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    model = YOLO(model_path)
    results = model.val(data='config/data.yaml')
    
    print("\n✓ Validation complete!")
    return results

if __name__ == "__main__":
    EPOCHS = 100         
    BATCH_SIZE = 16       
    IMG_SIZE = 640        
    MODEL_SIZE = 'n'      
    
    
    
    print("\n" + "="*60)
    print("Starting YOLO Training for Marathi Sign Language Detection")
    print("="*60)
    print("\nPress Ctrl+C at any time to stop training")
    print("(Progress will be saved)")
    
    input("\nPress Enter to start training...")
    
    results = train_model(
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        model_size=MODEL_SIZE
    )
    
    if results:
        print("\n" + "="*60)
        print("Training session completed successfully!")
        print("="*60)
        
        validate = input("\nWould you like to validate the model? (y/n): ")
        if validate.lower() == 'y':
            validate_model()