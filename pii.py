#%%
import re
from gliner import GLiNER

class BulletproofPIIDetector:
    def __init__(self):
        print("Initializing High-Accuracy System...")
        self.model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
        
        # Keywords that trigger a mobile number detection
        self.mobile_triggers = ["call", "ph", "ph no", "phone", "mobile", "contact", "mob", "cell"]
        
        self.label_map = {
            "person": "Name",
            "phone number": "Mobile",
            "email address": "Email",
            "pan card": "PAN",
            "aadhaar number": "Aadhaar",
            "bank account number": "Account_No",
            "ifsc code": "IFSC",
            "full address": "Address"
        }
        self.labels = list(self.label_map.keys())

    def contextual_mobile_search(self, text):
        """
        If the ML model misses a number, 
        this logic catches it based on your 'keyword before number' rule.
        """
        found_mobiles = set()
        # Find every 10-digit sequence in the text
        potential_numbers = re.finditer(r'\b\d{10}\b', text)
        
        for match in potential_numbers:
            start_pos = match.start()
            # Look at the 40 characters before the number for keywords
            context_window = text[max(0, start_pos - 40):start_pos].lower()
            
            if any(trigger in context_window for trigger in self.mobile_triggers):
                found_mobiles.add(match.group())
        
        return found_mobiles

    def validate_and_clean(self, text, label):
        """Standardizes digits for PAN, Aadhaar, and IFSC."""
        if label in ["phone number", "aadhaar number", "bank account number"]:
            digits = "".join(re.findall(r'\d+', text))
            if label == "phone number": return digits[-10:] if len(digits) >= 10 else None
            if label == "aadhaar number": return digits if len(digits) == 12 else None
            return digits if 9 <= len(digits) <= 18 else None

        if label == "pan card":
            match = re.search(r'[A-Z]{5}[0-9]{4}[A-Z]{1}', text.upper().replace(" ", ""))
            return match.group(0) if match else None

        if label == "ifsc code":
            match = re.search(r'[A-Z]{4}0[A-Z0-9]{6}', text.upper().replace(" ", ""))
            return match.group(0) if match else None

        return text.strip()

    def detect(self, text):
        # 1. ML Detection (Handles names, emails, addresses)
        entities = self.model.predict_entities(text, self.labels, threshold=0.3)
        
        results = {}
        for ent in entities:
            m_label = ent['label']
            val = self.validate_and_clean(ent['text'], m_label)
            if val:
                friendly_name = self.label_map[m_label]
                if friendly_name not in results: results[friendly_name] = set()
                results[friendly_name].add(val)

        # 2. Contextual Catch-All (Specifically for your 'call', 'ph' requirement)
        keyword_mobiles = self.contextual_mobile_search(text)
        if keyword_mobiles:
            if "Mobile" not in results: results["Mobile"] = set()
            results["Mobile"].update(keyword_mobiles)

        # 3. Clean Address (Join fragments into one string)
        if "Address" in results:
            results["Address"] = [" ".join(sorted(list(results["Address"]), key=len, reverse=True))]

        return {k: list(v) for k, v in results.items()}

# --- TEST ---
detector = BulletproofPIIDetector()

input_text = """
Abhishek Kumar Sharma, born on 18 August 1994, is currently residing at Flat 402, 
Shanti Residency, Sector 62, Noida, Uttar Pradesh, 201309. 
His ph no is 9876543210 and his email address is abhishek.sharma94@gmail.com. 
He works as a Senior Software Engineer at Infosys Limited, Bangalore. 
His PAN number is AABCS1234F and Aadhaar number is 1234 5678 9012. 
Abhishek holds a State Bank of India savings account with ac no 32567891234 
and IFSC code SBIN0000456. Voter ID (EPIC): UPX1234567. 
Emergency contact: Sunita Sharma (mother) at 9123456789
"""

output = detector.detect(input_text)

print("\n🚀 BULLETPROOF EXTRACTION:")
print("=" * 40)
for key, values in sorted(output.items()):
    print(f"{key.ljust(15)}: {values}")
# %%
