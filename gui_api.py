import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
import os
import time
from ultralytics import YOLO
from src.utils.text_converter import MarathiTextConverter
from src.utils.speech_synthesis import MarathiSpeechSynthesizer

class MarathiSignLanguageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Marathi Sign Language Converter")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2C3E50')
        
        # Model path
        self.model_path = 'models/yolo/marathi_sign_detector/weights/best.pt'
        
        # Check if model exists
        if not os.path.exists(self.model_path):
            messagebox.showerror(
                "Model Not Found",
                f"Trained model not found at:\n{self.model_path}\n\n"
                "Please train the model first using:\n"
                "python src/training/train_yolo.py"
            )
            self.root.quit()
            return
        
        # Load model
        try:
            print("Loading model...")
            self.model = YOLO(self.model_path)
            self.text_converter = MarathiTextConverter()
            self.speech_synthesizer = MarathiSpeechSynthesizer()
            print("Model loaded successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{e}")
            self.root.quit()
            return
        
        # Variables
        self.cap = None
        self.is_running = False
        self.current_detection = ""
        self.detected_marathi = ""
        self.confidence_threshold = 0.6
        self.detection_history = []
        self.last_detection_time = 0
        self.detection_cooldown = 2.0  # seconds between auto-speech
        
        # Create GUI
        self.create_widgets()
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
    def create_widgets(self):
        """Create all GUI widgets"""
        
        # Title
        title_frame = tk.Frame(self.root, bg='#34495E', height=80)
        title_frame.pack(fill='x', pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🤟 Marathi Sign Language Converter",
            font=("Arial", 28, "bold"),
            bg='#34495E',
            fg='white'
        )
        title_label.pack(pady=15)
        
        # Main content frame
        content_frame = tk.Frame(self.root, bg='#2C3E50')
        content_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - Video
        left_panel = tk.Frame(content_frame, bg='#34495E', relief='raised', bd=2)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        video_label = tk.Label(left_panel, text="Camera Feed", 
                              font=("Arial", 14, "bold"), bg='#34495E', fg='white')
        video_label.pack(pady=10)
        
        self.video_canvas = tk.Label(left_panel, bg='black')
        self.video_canvas.pack(padx=10, pady=10, fill='both', expand=True)
        
        # Right panel - Controls and Output
        right_panel = tk.Frame(content_frame, bg='#34495E', width=350, relief='raised', bd=2)
        right_panel.pack(side='right', fill='y')
        right_panel.pack_propagate(False)
        
        # Detection output
        output_frame = tk.LabelFrame(
            right_panel,
            text="Detection Output",
            font=("Arial", 12, "bold"),
            bg='#34495E',
            fg='white',
            relief='groove',
            bd=2
        )
        output_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(output_frame, text="English:", font=("Arial", 10), 
                bg='#34495E', fg='#BDC3C7').pack(anchor='w', padx=10, pady=(10, 0))
        
        self.english_text = tk.Label(
            output_frame,
            text="Waiting for sign...",
            font=("Arial", 16),
            bg='#34495E',
            fg='#3498DB',
            wraplength=300
        )
        self.english_text.pack(fill='x', padx=10, pady=5)
        
        tk.Label(output_frame, text="Marathi:", font=("Arial", 10), 
                bg='#34495E', fg='#BDC3C7').pack(anchor='w', padx=10, pady=(10, 0))
        
        self.marathi_text = tk.Label(
            output_frame,
            text="चिन्ह प्रतीक्षा...",
            font=("Nirmala UI", 24, "bold"),
            bg='#34495E',
            fg='#2ECC71',
            wraplength=300
        )
        self.marathi_text.pack(fill='x', padx=10, pady=10)
        
        # Confidence display
        self.confidence_label = tk.Label(
            output_frame,
            text="Confidence: --",
            font=("Arial", 10),
            bg='#34495E',
            fg='#F39C12'
        )
        self.confidence_label.pack(pady=5)
        
        # Control buttons
        control_frame = tk.LabelFrame(
            right_panel,
            text="Controls",
            font=("Arial", 12, "bold"),
            bg='#34495E',
            fg='white',
            relief='groove',
            bd=2
        )
        control_frame.pack(fill='x', padx=10, pady=10)
        
        self.start_button = tk.Button(
            control_frame,
            text="▶ Start Detection",
            command=self.start_detection,
            font=("Arial", 12, "bold"),
            bg='#27AE60',
            fg='white',
            activebackground='#229954',
            relief='raised',
            bd=3,
            cursor='hand2'
        )
        self.start_button.pack(fill='x', padx=10, pady=5)
        
        self.stop_button = tk.Button(
            control_frame,
            text="⏸ Stop Detection",
            command=self.stop_detection,
            font=("Arial", 12, "bold"),
            bg='#E74C3C',
            fg='white',
            activebackground='#C0392B',
            relief='raised',
            bd=3,
            cursor='hand2',
            state='disabled'
        )
        self.stop_button.pack(fill='x', padx=10, pady=5)
        
        self.speak_button = tk.Button(
            control_frame,
            text="🔊 Speak",
            command=self.speak_text,
            font=("Arial", 12, "bold"),
            bg='#3498DB',
            fg='white',
            activebackground='#2980B9',
            relief='raised',
            bd=3,
            cursor='hand2'
        )
        self.speak_button.pack(fill='x', padx=10, pady=5)
        
        self.clear_button = tk.Button(
            control_frame,
            text="🗑 Clear",
            command=self.clear_output,
            font=("Arial", 12, "bold"),
            bg='#95A5A6',
            fg='white',
            activebackground='#7F8C8D',
            relief='raised',
            bd=3,
            cursor='hand2'
        )
        self.clear_button.pack(fill='x', padx=10, pady=5)
        
        # Auto-speak checkbox
        self.auto_speak_var = tk.BooleanVar(value=True)
        auto_speak_check = tk.Checkbutton(
            control_frame,
            text="Auto-speak detections",
            variable=self.auto_speak_var,
            font=("Arial", 10),
            bg='#34495E',
            fg='white',
            selectcolor='#2C3E50',
            activebackground='#34495E',
            activeforeground='white'
        )
        auto_speak_check.pack(pady=5)
        
        # Settings
        settings_frame = tk.LabelFrame(
            right_panel,
            text="Settings",
            font=("Arial", 12, "bold"),
            bg='#34495E',
            fg='white',
            relief='groove',
            bd=2
        )
        settings_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(
            settings_frame,
            text="Confidence Threshold:",
            font=("Arial", 10),
            bg='#34495E',
            fg='white'
        ).pack(anchor='w', padx=10, pady=(10, 0))
        
        self.threshold_var = tk.DoubleVar(value=0.6)
        threshold_scale = tk.Scale(
            settings_frame,
            from_=0.1,
            to=0.9,
            resolution=0.05,
            orient='horizontal',
            variable=self.threshold_var,
            command=self.update_threshold,
            bg='#34495E',
            fg='white',
            highlightbackground='#34495E',
            troughcolor='#2C3E50',
            activebackground='#3498DB'
        )
        threshold_scale.pack(fill='x', padx=10, pady=5)
        
        self.threshold_value_label = tk.Label(
            settings_frame,
            text="0.60",
            font=("Arial", 10, "bold"),
            bg='#34495E',
            fg='#F39C12'
        )
        self.threshold_value_label.pack(pady=(0, 10))
        
        # History
        history_frame = tk.LabelFrame(
            right_panel,
            text="Detection History",
            font=("Arial", 12, "bold"),
            bg='#34495E',
            fg='white',
            relief='groove',
            bd=2
        )
        history_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Scrollbar for history
        history_scroll = tk.Scrollbar(history_frame)
        history_scroll.pack(side='right', fill='y')
        
        self.history_text = tk.Text(
            history_frame,
            height=10,
            font=("Arial", 9),
            bg='#2C3E50',
            fg='white',
            wrap='word',
            state='disabled',
            yscrollcommand=history_scroll.set
        )
        self.history_text.pack(fill='both', expand=True, padx=5, pady=5)
        history_scroll.config(command=self.history_text.yview)
        
        # Status bar
        status_frame = tk.Frame(self.root, bg='#34495E', height=30)
        status_frame.pack(fill='x', side='bottom')
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready | Model loaded successfully",
            font=("Arial", 9),
            bg='#34495E',
            fg='#95A5A6',
            anchor='w'
        )
        self.status_label.pack(side='left', padx=10)
        
        self.fps_label = tk.Label(
            status_frame,
            text="FPS: --",
            font=("Arial", 9),
            bg='#34495E',
            fg='#95A5A6',
            anchor='e'
        )
        self.fps_label.pack(side='right', padx=10)
        
    def start_detection(self):
        """Start webcam detection"""
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open webcam!")
                return
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            self.is_running = True
            self.start_button.config(state='disabled')
            self.stop_button.config(state='normal')
            self.status_label.config(text="Detection running...", fg='#2ECC71')
            self.update_frame()
    
    def stop_detection(self):
        """Stop webcam detection"""
        if self.is_running:
            self.is_running = False
            if self.cap:
                self.cap.release()
            self.start_button.config(state='normal')
            self.stop_button.config(state='disabled')
            self.status_label.config(text="Detection stopped", fg='#E74C3C')
            self.fps_label.config(text="FPS: --")
            self.video_canvas.config(image='')
    
    def update_frame(self):
        """Update video frame"""
        if self.is_running and self.cap:
            start_time = time.time()
            
            ret, frame = self.cap.read()
            if ret:
                # Run detection
                results = self.model(frame, conf=self.confidence_threshold, verbose=False)
                
                # Process results
                detection_made = False
                if len(results[0].boxes) > 0:
                    box = results[0].boxes[0]
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    sign_name = self.model.names[class_id]
                    marathi_text = self.text_converter.convert(sign_name)
                    
                    # Check if this is a new detection
                    current_time = time.time()
                    if sign_name != self.current_detection or \
                       (current_time - self.last_detection_time) > self.detection_cooldown:
                        
                        self.current_detection = sign_name
                        self.detected_marathi = marathi_text
                        detection_made = True
                        
                        # Update display
                        self.english_text.config(text=sign_name.replace('_', ' ').title())
                        self.marathi_text.config(text=marathi_text)
                        self.confidence_label.config(text=f"Confidence: {confidence:.2%}")
                        
                        # Add to history
                        self.add_to_history(sign_name, marathi_text, confidence)
                        
                        # Auto-speak if enabled
                        if self.auto_speak_var.get():
                            self.speech_synthesizer.speak(marathi_text)
                        
                        self.last_detection_time = current_time
                    else:
                        # Same detection, just update confidence
                        self.confidence_label.config(text=f"Confidence: {confidence:.2%}")
                else:
                    # No detection
                    if self.current_detection:
                        self.current_detection = ""
                        self.english_text.config(text="No sign detected")
                        self.marathi_text.config(text="कोणतेही चिन्ह आढळले नाही")
                        self.confidence_label.config(text="Confidence: --")
                
                # Draw on frame
                annotated_frame = results[0].plot()
                
                # Convert to PhotoImage
                frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Resize to fit canvas
                canvas_width = 640
                canvas_height = 480
                frame_pil = frame_pil.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
                
                photo = ImageTk.PhotoImage(frame_pil)
                
                self.video_canvas.config(image=photo)
                self.video_canvas.image = photo
                
                # Calculate FPS
                end_time = time.time()
                fps = 1 / (end_time - start_time)
                self.fps_label.config(text=f"FPS: {fps:.1f}")
            
            self.root.after(10, self.update_frame)
    
    def speak_text(self):
        """Speak the detected Marathi text"""
        if self.detected_marathi and self.detected_marathi != "चिन्ह प्रतीक्षा...":
            self.status_label.config(text="Speaking...", fg='#3498DB')
            self.speech_synthesizer.speak(self.detected_marathi)
            self.root.after(2000, lambda: self.status_label.config(
                text="Detection running..." if self.is_running else "Ready", 
                fg='#2ECC71' if self.is_running else '#95A5A6'
            ))
        else:
            messagebox.showwarning("No Detection", "No sign detected to speak!")
    
    def clear_output(self):
        """Clear detection output"""
        self.english_text.config(text="Waiting for sign...")
        self.marathi_text.config(text="चिन्ह प्रतीक्षा...")
        self.confidence_label.config(text="Confidence: --")
        self.current_detection = ""
        self.detected_marathi = ""
        self.detection_history.clear()
        self.history_text.config(state='normal')
        self.history_text.delete('1.0', 'end')
        self.history_text.config(state='disabled')
    
    def update_threshold(self, value):
        """Update confidence threshold"""
        self.confidence_threshold = float(value)
        self.threshold_value_label.config(text=f"{self.confidence_threshold:.2f}")
    
    def add_to_history(self, english, marathi, confidence):
        """Add detection to history"""
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {english} ({marathi}) - {confidence:.2%}\n"
        
        # Always add to history list
        self.detection_history.append(entry)
        
        # Update text widget
        self.history_text.config(state='normal')
        self.history_text.insert('1.0', entry)
        
        # Keep only last 50 entries
        lines = self.history_text.get('1.0', 'end').split('\n')
        if len(lines) > 50:
            self.history_text.delete('51.0', 'end')
        
        self.history_text.config(state='disabled')
    
    def on_closing(self):
        """Handle window close event"""
        if self.is_running:
            self.stop_detection()
        self.root.destroy()


def main():
    """Main function to run the GUI application"""
    root = tk.Tk()
    app = MarathiSignLanguageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()