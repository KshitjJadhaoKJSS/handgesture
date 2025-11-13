import cv2
import os
import json
from pathlib import Path

class SimpleAnnotator:
    def __init__(self, raw_dir='data/raw', processed_dir='data/processed'):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.current_box = None
        
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for drawing bounding boxes"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            self.current_box = (self.start_point, self.end_point)
    
    def normalize_bbox(self, bbox, img_width, img_height):
        """Convert bbox to YOLO format (normalized coordinates)"""
        x1, y1 = bbox[0]
        x2, y2 = bbox[1]
        
        # Ensure correct order
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # Calculate center, width, height (normalized)
        center_x = ((x1 + x2) / 2) / img_width
        center_y = ((y1 + y2) / 2) / img_height
        width = (x2 - x1) / img_width
        height = (y2 - y1) / img_height
        
        return center_x, center_y, width, height
    
    def save_annotation(self, img_path, bbox, class_id, class_name):
        """Save annotation in YOLO format"""
        img = cv2.imread(str(img_path))
        img_height, img_width = img.shape[:2]
        
        # Normalize bbox
        center_x, center_y, width, height = self.normalize_bbox(bbox, img_width, img_height)
        
        # Create output directory
        sign_output_dir = Path(self.processed_dir) / class_name
        sign_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save annotation file
        txt_filename = sign_output_dir / f"{img_path.stem}.txt"
        with open(txt_filename, 'w') as f:
            f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
        
        # Copy image to processed directory
        img_filename = sign_output_dir / img_path.name
        cv2.imwrite(str(img_filename), img)
        
        print(f"✓ Saved: {txt_filename.name}")
    
    def annotate_sign(self, sign_name, class_id):
        """Annotate all images for a specific sign"""
        sign_dir = Path(self.raw_dir) / sign_name
        
        if not sign_dir.exists():
            print(f"Directory not found: {sign_dir}")
            return
        
        images = list(sign_dir.glob('*.jpg')) + list(sign_dir.glob('*.png'))
        
        if not images:
            print(f"No images found in {sign_dir}")
            return
        
        print(f"\n{'='*60}")
        print(f"Annotating: {sign_name} (Class ID: {class_id})")
        print(f"Total images: {len(images)}")
        print(f"{'='*60}")
        print("\nInstructions:")
        print("  - Click and drag to draw bounding box around hand gesture")
        print("  - Press SPACE to save annotation")
        print("  - Press S to skip image")
        print("  - Press Q to quit")
        print(f"{'='*60}\n")
        
        for idx, img_path in enumerate(images, 1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            self.current_box = None
            clone = img.copy()
            
            cv2.namedWindow('Annotator')
            cv2.setMouseCallback('Annotator', self.mouse_callback)
            
            while True:
                display_img = img.copy()
                
                # Draw current box while dragging
                if self.drawing and self.start_point and self.end_point:
                    cv2.rectangle(display_img, self.start_point, self.end_point, (0, 255, 0), 2)
                
                # Draw saved box
                if self.current_box and not self.drawing:
                    cv2.rectangle(display_img, self.current_box[0], self.current_box[1], (0, 255, 0), 2)
                
                # Display info
                info_text = f"Image {idx}/{len(images)} | {sign_name}"
                cv2.putText(display_img, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if self.current_box:
                    cv2.putText(display_img, "Press SPACE to save", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(display_img, "Draw bounding box", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                cv2.imshow('Annotator', display_img)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord(' ') and self.current_box:  # Save
                    self.save_annotation(img_path, self.current_box, class_id, sign_name)
                    break
                    
                elif key == ord('s'):  # Skip
                    print(f"⊘ Skipped: {img_path.name}")
                    break
                    
                elif key == ord('q'):  # Quit
                    cv2.destroyAllWindows()
                    return
            
            cv2.destroyAllWindows()
        
        print(f"\n✓ Completed annotating {sign_name}!\n")

def main():
    annotator = SimpleAnnotator()
    
    # Define your signs with class IDs
    signs = {
        'namaste': 0,
        'dhanyavad': 1,
        'ha': 2,
        'nahi': 3,
        'number_1': 4
    }
    
    print("\n" + "="*60)
    print("SIMPLE IMAGE ANNOTATOR FOR YOLO")
    print("="*60)
    
    for sign_name, class_id in signs.items():
        annotator.annotate_sign(sign_name, class_id)
    
    print("\n" + "="*60)
    print("All annotations complete!")
    print("="*60)

if __name__ == "__main__":
    main()