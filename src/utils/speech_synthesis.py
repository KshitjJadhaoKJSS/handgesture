from gtts import gTTS
import os
import platform
import tempfile
import threading
import time

class MarathiSpeechSynthesizer:
    """Text-to-Speech for Marathi language"""
    
    def __init__(self, language='mr', slow=False):
        """
        Initialize speech synthesizer
        
        Args:
            language: Language code ('mr' for Marathi, 'hi' for Hindi)
            slow: Speak slowly if True
        """
        self.language = language
        self.slow = slow
        self.is_speaking = False
        self.temp_dir = tempfile.gettempdir()
        
        # Try to import pygame for better audio playback
        self.use_pygame = False
        try:
            import pygame
            pygame.mixer.init()
            self.use_pygame = True
            print("✓ Using pygame for audio playback")
        except ImportError:
            print("⚠️  pygame not found, using system audio player")
            print("   Install pygame for better performance: pip install pygame")
        
    def speak(self, text, blocking=False):
        """
        Convert text to speech and play it
        
        Args:
            text: Marathi text to speak
            blocking: If True, wait for speech to finish before returning
        """
        if not text or text.strip() == "":
            print("⚠️  No text to speak")
            return
        
        if self.is_speaking and not blocking:
            print("⚠️  Already speaking, skipping...")
            return
        
        if blocking:
            self._speak_sync(text)
        else:
            # Speak in separate thread to avoid blocking
            thread = threading.Thread(target=self._speak_sync, args=(text,))
            thread.daemon = True
            thread.start()
    
    def _speak_sync(self, text):
        """Internal method to speak synchronously"""
        try:
            self.is_speaking = True
            
            # Generate speech
            tts = gTTS(text=text, lang=self.language, slow=self.slow)
            
            # Save to temporary file
            temp_file = os.path.join(self.temp_dir, f'marathi_speech_{int(time.time()*1000)}.mp3')
            tts.save(temp_file)
            
            # Play audio based on available method
            if self.use_pygame:
                self._play_with_pygame(temp_file)
            else:
                self._play_with_system(temp_file)
            
            # Clean up
            time.sleep(0.3)
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except:
                    pass
            
        except Exception as e:
            print(f"❌ Error in speech synthesis: {e}")
        finally:
            self.is_speaking = False
    
    def _play_with_pygame(self, audio_file):
        """Play audio using pygame (recommended)"""
        try:
            import pygame
            
            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()
            
            # Wait for playback to finish
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
                
        except Exception as e:
            print(f"❌ Pygame playback error: {e}")
            # Fallback to system player
            self._play_with_system(audio_file)
    
    def _play_with_system(self, audio_file):
        """Play audio using system audio player"""
        system = platform.system()
        
        try:
            if system == 'Windows':
                # Use Windows Media Player command line (silent)
                import subprocess
                subprocess.run(
                    ['powershell', '-c', 
                     f'(New-Object Media.SoundPlayer "{audio_file}").PlaySync()'],
                    capture_output=True,
                    timeout=10
                )
                
            elif system == 'Darwin':
                # macOS
                os.system(f'afplay "{audio_file}"')
                
            elif system == 'Linux':
                # Linux - try multiple players
                players = ['mpg123 -q', 'ffplay -nodisp -autoexit', 'cvlc --play-and-exit']
                for player in players:
                    cmd = f'{player} "{audio_file}" 2>/dev/null'
                    if os.system(cmd) == 0:
                        break
            else:
                print(f"⚠️  Unsupported OS: {system}")
                
        except Exception as e:
            print(f"❌ Error playing audio: {e}")
    
    def speak_blocking(self, text):
        """Speak and wait for completion"""
        self.speak(text, blocking=True)
    
    def set_speed(self, slow=False):
        """Set speech speed"""
        self.slow = slow
    
    def set_language(self, language='mr'):
        """
        Change language
        
        Args:
            language: 'mr' for Marathi, 'hi' for Hindi, 'en' for English
        """
        self.language = language
    
    def stop(self):
        """Stop current playback"""
        if self.use_pygame:
            try:
                import pygame
                pygame.mixer.music.stop()
            except:
                pass


class OfflineSpeechSynthesizer:
    """Fallback offline speech synthesizer using pyttsx3"""
    
    def __init__(self):
        """Initialize offline TTS engine"""
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.available = True
            
            # Configure voice
            voices = self.engine.getProperty('voices')
            # Try to find Hindi/Marathi voice
            for voice in voices:
                if 'hindi' in voice.name.lower() or 'marathi' in voice.name.lower():
                    self.engine.setProperty('voice', voice.id)
                    break
            
            # Set properties
            self.engine.setProperty('rate', 150)
            self.engine.setProperty('volume', 0.9)
            
        except Exception as e:
            print(f"⚠️  Offline TTS not available: {e}")
            self.available = False
    
    def speak(self, text):
        """Speak using offline engine"""
        if not self.available:
            print(f"Text to speak: {text}")
            return
        
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            print(f"❌ Error in offline speech: {e}")
            print(f"Text: {text}")


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print("MARATHI SPEECH SYNTHESIZER - TEST")
    print("=" * 60)
    
    # Test with gTTS
    print("\n1. Testing online TTS (gTTS)...")
    synthesizer = MarathiSpeechSynthesizer()
    
    test_phrases = [
        'नमस्कार',
        'धन्यवाद',
        'हो',
        'नाही'
    ]
    
    for phrase in test_phrases:
        print(f"   Speaking: {phrase}")
        synthesizer.speak_blocking(phrase)
        time.sleep(0.5)
    
    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)