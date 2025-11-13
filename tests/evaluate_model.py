from ultralytics import YOLO
import os

# Load best model
model = YOLO('models/yolo/marathi_sign_detector/weights/best.pt')

# Validate on test set
results = model.val(data='config/data.yaml', split='test')

print("\n" + "="*60)
print("MODEL EVALUATION RESULTS")
print("="*60)
print(f"mAP@50: {results.box.map50:.3f}")
print(f"mAP@50-95: {results.box.map:.3f}")
print(f"Precision: {results.box.mp:.3f}")
print(f"Recall: {results.box.mr:.3f}")
print("="*60)