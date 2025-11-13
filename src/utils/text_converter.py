class MarathiTextConverter:
    """Convert English sign labels to Marathi text"""
    
    def __init__(self):
        # Mapping from sign labels to Marathi text
        self.sign_to_text = {
            # Basic greetings
            'namaste': 'नमस्कार',
            'namaskar': 'नमस्कार',
            'hello': 'नमस्कार',
            
            # Thanks and responses
            'dhanyavad': 'धन्यवाद',
            'thank_you': 'धन्यवाद',
            'thanks': 'धन्यवाद',
            
            # Yes/No
            'ha': 'हो',
            'yes': 'हो',
            'hoy': 'हो',
            
            'nahi': 'नाही',
            'no': 'नाही',
            'nako': 'नको',
            
            # Numbers
            'number_0': '०',
            'number_1': '१',
            'number_2': '२',
            'number_3': '३',
            'number_4': '४',
            'number_5': '५',
            'number_6': '६',
            'number_7': '७',
            'number_8': '८',
            'number_9': '९',
            'number_10': '१०',
            
            # Common phrases
            'krupaya': 'कृपया',
            'please': 'कृपया',
            
            'maaf_kara': 'माफ करा',
            'sorry': 'माफ करा',
            
            'welcome': 'स्वागत आहे',
            'swagat': 'स्वागत आहे',
            
            'good_morning': 'शुभ प्रभात',
            'good_night': 'शुभ रात्री',
            
            'help': 'मदत',
            'madad': 'मदत',
            
            'water': 'पाणी',
            'pani': 'पाणी',
            
            'food': 'जेवण',
            'jevan': 'जेवण',
            
            # Family
            'aai': 'आई',
            'mother': 'आई',
            
            'baba': 'बाबा',
            'father': 'बाबा',
            
            'bhau': 'भाऊ',
            'brother': 'भाऊ',
            
            'bahin': 'बहीण',
            'sister': 'बहीण',
            
            # Actions
            'ja': 'जा',
            'go': 'जा',
            
            'ye': 'ये',
            'come': 'ये',
            
            'ubha_raha': 'उभा राहा',
            'stand': 'उभा राहा',
            
            'bas': 'बस',
            'sit': 'बस',
            'enough': 'बस',
            
            # Questions
            'kay': 'काय',
            'what': 'काय',
            
            'kuthe': 'कुठे',
            'where': 'कुठे',
            
            'kasa': 'कसा',
            'how': 'कसा',
            
            'kon': 'कोण',
            'who': 'कोण',
            
            'kadhi': 'कधी',
            'when': 'कधी',
            
            'ka': 'का',
            'why': 'का',
        }
        
        # Additional mappings for variations
        self.text_to_english = {v: k for k, v in self.sign_to_text.items()}
    
    def convert(self, sign_label):
        """
        Convert sign label to Marathi text
        
        Args:
            sign_label: English sign label (e.g., 'namaste', 'number_1')
            
        Returns:
            Marathi text representation
        """
        # Convert to lowercase for case-insensitive matching
        sign_label_lower = sign_label.lower().strip()
        
        # Try direct mapping
        if sign_label_lower in self.sign_to_text:
            return self.sign_to_text[sign_label_lower]
        
        # Try with underscores replaced by spaces
        sign_label_spaces = sign_label_lower.replace('_', ' ')
        if sign_label_spaces in self.sign_to_text:
            return self.sign_to_text[sign_label_spaces]
        
        # If no mapping found, return original label
        return sign_label
    
    def add_mapping(self, english_label, marathi_text):
        """
        Add a new sign-to-text mapping
        
        Args:
            english_label: English sign label
            marathi_text: Corresponding Marathi text
        """
        self.sign_to_text[english_label.lower()] = marathi_text
        self.text_to_english[marathi_text] = english_label.lower()
    
    def get_all_mappings(self):
        """Get all available sign-to-text mappings"""
        return self.sign_to_text.copy()
    
    def marathi_to_english(self, marathi_text):
        """
        Convert Marathi text back to English label (reverse lookup)
        
        Args:
            marathi_text: Marathi text
            
        Returns:
            English sign label
        """
        return self.text_to_english.get(marathi_text, marathi_text)


# Example usage and testing
if __name__ == "__main__":
    converter = MarathiTextConverter()
    
    print("=" * 60)
    print("MARATHI TEXT CONVERTER - TEST")
    print("=" * 60)
    
    # Test conversions
    test_signs = [
        'namaste',
        'dhanyavad',
        'ha',
        'nahi',
        'number_1',
        'number_5',
        'please',
        'thank_you'
    ]
    
    print("\nTest Conversions:")
    for sign in test_signs:
        marathi = converter.convert(sign)
        print(f"  {sign:15} → {marathi}")
    
    print("\n" + "=" * 60)
    print(f"Total mappings available: {len(converter.sign_to_text)}")
    print("=" * 60)