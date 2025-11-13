from ultralytics import YOLO
import cv2
import numpy as np
import os
from pathlib import Path

class SignDetector:
    def __init__(self, model_path='models/yolo/marathi_sign_detector/weights/best.pt'):
        """Initialize the sign detector with trained model"""
        
        if not os.path.exists(model_path):
            print(f"❌ Error: Model not found at {model_path}")
            print("Please train the model first using: python src/training/train_yolo.py")
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        print("Loading model...")
        self.model = YOLO(model_path)
        self.class_names = self.model.names
        print(f"✓ Model loaded successfully")
        print(f"✓ Classes: {self.class_names}")
        
    def detect_from_webcam(self, confidence_threshold=0.5, show_fps=True):
        """
        Real-time sign detection from webcam
        
        Args:
            confidence_threshold: Minimum confidence for detection (0-1)
            show_fps: Display FPS on screen
        """
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return
        
        # Set camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "="*60)
        print("REAL-TIME SIGN DETECTION")
        print("="*60)
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save screenshot")
        print("  - Press '+' to increase confidence threshold")
        print("  - Press '-' to decrease confidence threshold")
        print(f"Current confidence threshold: {confidence_threshold:.2f}")
        print("="*60 + "\n")
        
        # For FPS calculation
        fps_list = []
        screenshot_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Calculate FPS
            if show_fps:
                import time
                start_time = time.time()
            
            # Run inference
            results = self.model(frame, conf=confidence_threshold, verbose=False)
            
            # Calculate FPS
            if show_fps:
                end_time = time.time()
                fps = 1 / (end_time - start_time)
                fps_list.append(fps)
                if len(fps_list) > 30:
                    fps_list.pop(0)
                avg_fps = sum(fps_list) / len(fps_list)
            
            # Get detections
            detection_found = False
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    detection_found = True
                    
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    # Draw bounding box
                    color = (0, 255, 0)  # Green
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    
                    # Create label
                    label = f"{class_name}: {confidence:.2f}"
                    
                    # Draw label background
                    (label_width, label_height), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                    )
                    cv2.rectangle(
                        frame, 
                        (x1, y1 - label_height - 10), 
                        (x1 + label_width, y1),
                        color, 
                        -1
                    )
                    
                    # Draw label text
                    cv2.putText(
                        frame, 
                        label, 
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.8, 
                        (0, 0, 0), 
                        2
                    )
            
            # Display info panel
            info_panel_height = 120
            info_panel = np.zeros((info_panel_height, frame.shape[1], 3), dtype=np.uint8)
            info_panel[:] = (40, 40, 40)  # Dark gray background
            
            # Add text to info panel
            y_offset = 30
            cv2.putText(info_panel, "Marathi Sign Language Detector", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            y_offset += 30
            status = "Detecting..." if detection_found else "No sign detected"
            status_color = (0, 255, 0) if detection_found else (0, 165, 255)
            cv2.putText(info_panel, f"Status: {status}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            
            y_offset += 30
            cv2.putText(info_panel, f"Confidence Threshold: {confidence_threshold:.2f}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if show_fps:
                cv2.putText(info_panel, f"FPS: {avg_fps:.1f}", 
                           (frame.shape[1] - 120, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Combine frame and info panel
            display_frame = np.vstack([info_panel, frame])
            
            # Display instructions
            cv2.putText(display_frame, "Press 'q' to quit | 's' to save | '+/-' adjust threshold", 
                       (10, display_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Marathi Sign Detection', display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
                
            elif key == ord('s'):
                # Save screenshot
                screenshot_count += 1
                screenshot_dir = 'screenshots'
                os.makedirs(screenshot_dir, exist_ok=True)
                screenshot_path = f"{screenshot_dir}/detection_{screenshot_count}.jpg"
                cv2.imwrite(screenshot_path, frame)
                print(f"✓ Screenshot saved: {screenshot_path}")
                
            elif key == ord('+') or key == ord('='):
                confidence_threshold = min(0.95, confidence_threshold + 0.05)
                print(f"Confidence threshold: {confidence_threshold:.2f}")
                
            elif key == ord('-') or key == ord('_'):
                confidence_threshold = max(0.05, confidence_threshold - 0.05)
                print(f"Confidence threshold: {confidence_threshold:.2f}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Detection stopped")
    
    def detect_from_image(self, image_path, save_result=True, show_result=True):
        """
        Detect signs in a single image
        
        Args:
            image_path: Path to input image
            save_result: Save annotated image
            show_result: Display result
        """
        if not os.path.exists(image_path):
            print(f"❌ Error: Image not found at {image_path}")
            return
        
        print(f"\nProcessing: {image_path}")
        
        # Read image
        img = cv2.imread(image_path)
        
        # Run inference
        results = self.model(img)
        
        # Get annotated image
        annotated_img = results[0].plot()
        
        # Print detections
        boxes = results[0].boxes
        if len(boxes) > 0:
            print(f"✓ Found {len(boxes)} detection(s):")
            for i, box in enumerate(boxes, 1):
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = self.class_names[class_id]
                print(f"  {i}. {class_name} (confidence: {confidence:.2f})")
        else:
            print("✗ No detections found")
        
        # Save result
        if save_result:
            output_dir = 'detection_results'
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"result_{Path(image_path).name}")
            cv2.imwrite(output_path, annotated_img)
            print(f"✓ Result saved: {output_path}")
        
        # Show result
        if show_result:
            cv2.imshow('Detection Result', annotated_img)
            print("Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return results
    
    def detect_from_folder(self, folder_path, confidence_threshold=0.5):
        """
        Batch detection on all images in a folder
        
        Args:
            folder_path: Path to folder containing images
            confidence_threshold: Minimum confidence threshold
        """
        if not os.path.exists(folder_path):
            print(f"❌ Error: Folder not found at {folder_path}")
            return
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [
            f for f in os.listdir(folder_path) 
            if Path(f).suffix.lower() in image_extensions
        ]
        
        if not image_files:
            print(f"❌ No images found in {folder_path}")
            return
        
        print(f"\nProcessing {len(image_files)} images from {folder_path}...")
        
        output_dir = 'batch_detection_results'
        os.makedirs(output_dir, exist_ok=True)
        
        results_summary = []
        
        for i, img_file in enumerate(image_files, 1):
            img_path = os.path.join(folder_path, img_file)
            
            # Run inference
            results = self.model(img_path, conf=confidence_threshold, verbose=False)
            
            # Save annotated image
            annotated = results[0].plot()
            output_path = os.path.join(output_dir, f"result_{img_file}")
            cv2.imwrite(output_path, annotated)
            
            # Collect results
            num_detections = len(results[0].boxes)
            results_summary.append({
                'file': img_file,
                'detections': num_detections
            })
            
            print(f"[{i}/{len(image_files)}] {img_file}: {num_detections} detection(s)")
        
        # Print summary
        print("\n" + "="*60)
        print("BATCH DETECTION SUMMARY")
        print("="*60)
        print(f"Total images processed: {len(image_files)}")
        print(f"Images with detections: {sum(1 for r in results_summary if r['detections'] > 0)}")
        print(f"Total detections: {sum(r['detections'] for r in results_summary)}")
        print(f"Results saved in: {output_dir}")
        print("="*60)


def main():
    """Main function to run detection"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Marathi Sign Language Detection')
    parser.add_argument('--mode', type=str, default='webcam', 
                       choices=['webcam', 'image', 'folder'],
                       help='Detection mode: webcam, image, or folder')
    parser.add_argument('--source', type=str, default=None,
                       help='Path to image or folder (required for image/folder mode)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (0-1)')
    parser.add_argument('--model', type=str, 
                       default='models/yolo/marathi_sign_detector/weights/best.pt',
                       help='Path to trained model')
    
    args = parser.parse_args()
    
    try:
        # Initialize detector
        detector = SignDetector(model_path=args.model)
        
        # Run detection based on mode
        if args.mode == 'webcam':
            detector.detect_from_webcam(confidence_threshold=args.conf)
            
        elif args.mode == 'image':
            if not args.source:
                print("❌ Error: --source required for image mode")
                print("Example: python src/inference/detect.py --mode image --source path/to/image.jpg")
                return
            detector.detect_from_image(args.source)
            
        elif args.mode == 'folder':
            if not args.source:
                print("❌ Error: --source required for folder mode")
                print("Example: python src/inference/detect.py --mode folder --source path/to/folder")
                return
            detector.detect_from_folder(args.source, confidence_threshold=args.conf)
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()