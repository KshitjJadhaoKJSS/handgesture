import cv2
import os
from datetime import datetime

class DataCollector:
    def __init__(self, save_dir='data/raw'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def collect_images(self, sign_name, num_images=100):
        """Collect images for a specific sign"""
        sign_dir = os.path.join(self.save_dir, sign_name)
        os.makedirs(sign_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(0)
        count = 0
        
        print(f"Collecting images for sign: {sign_name}")
        print(f"Press SPACE to capture, 'q' to quit")
        print(f"Target: {num_images} images")
        
        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Display instructions
            cv2.putText(frame, f"Sign: {sign_name}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Captured: {count}/{num_images}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press SPACE to capture", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space bar
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"{sign_name}_{count}_{timestamp}.jpg"
                filepath = os.path.join(sign_dir, filename)
                cv2.imwrite(filepath, frame)
                count += 1
                print(f"Saved: {filename}")
                
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"Collection complete! Total images: {count}")

if __name__ == "__main__":
    collector = DataCollector()
    
    # Define your signs
    signs = ['namaste', 'dhanyavad', 'ha', 'nahi', 'number_1']
    
    for sign in signs:
        input(f"\nPress Enter to start collecting '{sign}' images...")
        collector.collect_images(sign, num_images=100)