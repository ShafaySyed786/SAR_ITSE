#!/usr/bin/env python3
"""
SAR Audio-to-Form System - Local LLM Version using Ollama
Provides:
 - WhisperTranscriber (lazy model load)
 - SARFormProcessor (using Ollama for local LLM processing)
 - SARAudioFormSystem (orchestrator)
 - CLI entrypoint
"""

import argparse
import json
import os
import re
import requests
from pathlib import Path
from datetime import datetime
import whisper


def _safe_json_load(text):
    """Try to parse JSON, falling back to extracting the first {...} block."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON block in the text
        m = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        # Try to clean common issues
        text = text.strip()
        if text.startswith('```json'):
            text = text[7:]
        if text.startswith('```'):
            text = text[3:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()
        try:
            return json.loads(text)
        except:
            return None


class WhisperTranscriber:
    def __init__(self, model_name="base"):
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            print(f"Loading Whisper model '{self.model_name}'...")
            self._model = whisper.load_model(self.model_name)

    def transcribe(self, audio_path):
        self._ensure_model()
        print(f"Transcribing: {audio_path}")
        result = self._model.transcribe(audio_path)
        return result.get("text", "")


class SARFormProcessor:
    def __init__(self, ollama_model="llama3.2", ollama_url="http://localhost:11434", temperature=0.1):
        """
        Initialize with Ollama settings.
        
        Popular models for Ollama (install with 'ollama pull MODEL_NAME'):
        - llama3.2 (3B parameters, fast and efficient)
        - mistral (7B parameters, good balance)
        - llama2:13b (13B parameters, more accurate but slower)
        - mixtral (mixture of experts, very good but resource intensive)
        """
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self.temperature = temperature

    @staticmethod
    def create_sar_form_template():
        json_path = Path(__file__).with_name("sar_form_template.json")

        if json_path.exists():
            try:
                with open(json_path, "r") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
                else:
                    print(
                        "Warning: sar_form_template.json must contain a JSON object; "
                        "using built-in template instead."
                    )
            except Exception as e:
                print(
                    f"Warning: failed to load sar_form_template.json: {e}. "
                    "Using built-in template instead."
                )
        return {
            # A. INCIDENT INFORMATION
            "incident_title": "Title or name of the search incident",
            "todays_date": "Date of interview (YYYY-MM-DD)",
            "interview_time": "Time interview was conducted",
            "interviewer_names": "Names of people conducting interview",
            "incident_number": "Official incident/case number",
            # B. SOURCE OF INFORMATION
            "informant_name": "Name of person providing information",
            "informant_relationship": "Relationship to lost person",
            "informant_phone_1": "Primary phone number",
            "informant_phone_2": "Secondary phone number",
            "informant_address": "Home address of informant",
            "contact_information": "How to contact informant now and later",
            "what_informant_believes_happened": "Informant's theory about what occurred",
            # C. LOST PERSON
            "full_name": "Complete name of lost person",
            "date_of_birth": "DOB in YYYY-MM-DD format",
            "sex": "Male/Female",
            "age": "Age in years",
            "nicknames": "Any nicknames or alternate names",
            "home_address": "Permanent home address",
            "local_address": "Temporary local address if different",
            "home_phone": "Home phone number",
            "cell_phone": "Cell phone number",
            "email_address": "Email address",
            "occupation": "Job or student status",
            "drivers_license_number": "Driver's license number and state",
            # D. PHYSICAL DESCRIPTION
            "height": "Height in feet and inches",
            "weight": "Weight in pounds",
            "build": "Body build (slim, average, heavy, etc.)",
            "eye_color": "Color of eyes",
            "hair_color_current": "Current hair color",
            "hair_length": "Length of hair",
            "hair_style": "Hair style or how it's worn",
            "facial_hair": "Beard, mustache, sideburns description",
            "skin_color": "Skin tone and complexion",
            "distinguishing_marks": "Scars, moles, tattoos, piercings",
            "eyewear": "Glasses, contacts, sunglasses",
            "overall_appearance": "General appearance description",
            # E. CLOTHING (when last seen)
            "shirt_description": "Style, color, size of shirt/blouse",
            "pants_description": "Style, color, size of pants",
            "outerwear": "Jacket, coat, sweater description",
            "underwear_socks": "Undergarments description if known",
            "headwear": "Hat, cap, or head covering",
            "footwear": "Shoes or boots description",
            "jewelry": "Any jewelry worn including medical bracelets",
            "overall_coloration": "How person would appear from air",
            # F. TRIP PLANS
            "started_from": "Starting location",
            "start_date": "Date trip began",
            "start_time": "Time departed",
            "destination": "Where they were going",
            "trip_purpose": "Reason for trip",
            "expected_duration": "How long trip should take",
            "planned_return_date": "When expected back",
            "alone_or_group": "Traveling alone or with others",
            "vehicle_description": "Type, color, license of vehicle",
            "vehicle_location": "Where vehicle is parked/located",
            # G. LAST SEEN
            "last_seen_time": "Time person was last seen",
            "last_seen_location": "Where person was last seen",
            "last_seen_by_whom": "Who last saw the person",
            "last_conversation_details": "Last conversation with person",
            "weather_conditions": "Weather at time last seen",
            "person_attitude": "Mood/attitude when last seen",
            "direction_headed": "Which way person was going",
            "reason_for_leaving": "Why person left",
            # H. OUTDOOR EXPERIENCE
            "familiar_with_area": "How well person knows the area",
            "outdoor_training": "Formal outdoor/survival training",
            "military_experience": "Military service and training",
            "scouting_experience": "Boy/Girl Scout experience",
            "previous_lost_incidents": "Ever been lost before",
            "hiking_speed": "How fast person typically hikes",
            "climbing_experience": "Rock climbing or mountaineering experience",
            # I. HABITS/PERSONALITY
            "smoking_habits": "Smoking frequency and brand",
            "alcohol_use": "Drinking habits",
            "drug_use": "Recreational drug use",
            "personality_type": "Outgoing/quiet, leader/follower",
            "response_to_stress": "How person handles difficult situations",
            "religious_background": "Religious affiliation if any",
            "hitchhiking_tendency": "Likelihood to accept rides from strangers",
            # J. HEALTH/MEDICAL
            "overall_health": "General health condition",
            "medical_problems": "Known medical conditions",
            "medications": "Regular medications and dosages",
            "doctor_contact": "Primary doctor name and phone",
            "psychological_issues": "Mental health concerns",
            "suicidal_tendencies": "Any history of suicidal thoughts",
            "physical_limitations": "Handicaps, injuries, or limitations",
            # K. EQUIPMENT (if applicable)
            "backpack_description": "Pack type, color, brand",
            "tent_sleeping_bag": "Camping gear descriptions",
            "food_water": "Food and water supplies",
            "navigation_equipment": "Map, compass, GPS details",
            "clothing_layers": "Extra clothing carried",
            "survival_equipment": "Knife, light, first aid, etc.",
            # L. ELECTRONIC DEVICES
            "cell_phone_details": "Phone type, provider, battery status",
            "gps_device": "GPS unit model and settings",
            "radio_equipment": "Two-way radio information",
            "emergency_beacon": "PLB, EPIRB, or similar device",
            # Additional Key Information
            "special_skills": "Relevant skills (medical training, etc.)",
            "fears_phobias": "Afraid of dark, animals, heights, etc.",
            "likely_actions_if_lost": "What person would probably do if lost",
            "previous_search_actions": "What has already been done to find person",
            "additional_contacts": "Other people who might know whereabouts",
            "investigator_notes": "Additional relevant information"
        }

    def check_ollama_connection(self):
        """Check if Ollama is running and accessible."""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'].split(':')[0] for m in models]
                if self.ollama_model.split(':')[0] not in model_names:
                    print(f"Warning: Model '{self.ollama_model}' not found in Ollama.")
                    print(f"Available models: {', '.join(model_names)}")
                    print(f"Install with: ollama pull {self.ollama_model}")
                    return False
                return True
            return False
        except requests.exceptions.ConnectionError:
            print("Error: Cannot connect to Ollama. Make sure Ollama is running.")
            print("Start Ollama with: ollama serve")
            return False

    def populate_from_transcript(self, transcript, form_template=None):
        if form_template is None:
            form_template = self.create_sar_form_template()

        # Check Ollama connection first
        if not self.check_ollama_connection():
            return {"error": "Ollama is not running or model not available"}

        # Create a simplified template for the prompt with nulls (no descriptions)
        simple_template = {k: None for k in form_template.keys()}
        
        prompt = f"""
You are a Search and Rescue specialist extracting information
from an interview transcript to fill out a SAR (Search and Rescue) intake form.

Your job is to:
- FILL IN any fields that are clearly and explicitly supported by the transcript.
- LEAVE FIELDS AS null when the transcript does not provide that information.

RULES:

1. SOURCE OF TRUTH
- Use ONLY the transcript below.
- If the transcript clearly gives a value (e.g. "His name is Mike Johnson", "He's 28 years old"),
  you MUST populate the corresponding field.
- If it does NOT give a value, or you are unsure, leave the field as null.

2. NO HALLUCINATED IDENTIFIERS
- You MUST NOT make up:
  - phone numbers
  - email addresses
  - ID numbers
  - exact calendar dates
- For these fields: "todays_date", "start_date", "start_time",
  "planned_return_date", "interview_time", "last_seen_time":
  - Only fill them if the exact date or time is written in the transcript
    (like "2023-03-11", "March 11", "6pm", "18:00").
  - Relative phrases like "yesterday", "last night", "this morning" are NOT enough.
  - If the transcript has only relative phrases, keep these fields as null.

3. WHAT YOU SHOULD STILL FILL
- Names, ages, relationships, basic descriptions, locations, and narrative
  are ALL safe to extract as long as they are clearly stated.
  Examples:
  - "His name is Mike Johnson." -> full_name = "Mike Johnson"
  - "He's 28 years old." -> age = 28
  - "He was wearing a red jacket and blue jeans." -> outerwear / pants_description
  - "He went hiking on the Pacific Crest Trail near Milemarker 150."
    -> last_seen_location or destination
  - "He's an experienced hiker." -> outdoor_training or experience field
  - "His phone battery might be dead." -> cell_phone_details or similar notes

4. OUTPUT FORMAT
- Use exactly the field names shown in the form template.
- Use null for any field you cannot fill from the transcript.
- Return ONLY a valid JSON object, no extra text or commentary.

FORM FIELDS TO POPULATE:
{json.dumps(simple_template, indent=2)}

TRANSCRIPT:
\"\"\"{transcript}\"\"\"
"""

        try:
            # Call Ollama API
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "temperature": 0,
                    "stream": False,
                    "format": "json",
                    "options": { "seed": 1, "top_k": 1, "top_p": 0.1 }
                }
            )
            
            if response.status_code != 200:
                return {"error": f"Ollama API error: {response.status_code}"}
            
            response_data = response.json()
            response_text = response_data.get('response', '')
            
            # Try to parse the JSON response
            parsed = _safe_json_load(response_text)
            if parsed is None:
                # If parsing fails, try a simpler extraction
                print("Warning: Could not parse JSON response, attempting fallback extraction...")
                return self._fallback_extraction(transcript, form_template)
            
            # Ensure all fields from template are present (set to null if missing)
            for key in form_template.keys():
                if key not in parsed:
                    parsed[key] = None
                    
            return parsed
            
        except Exception as exc:
            print(f"Error calling Ollama: {str(exc)}")
            return self._fallback_extraction(transcript, form_template)

    def _fallback_extraction(self, transcript, form_template):
        """Simple rule-based extraction as fallback."""
        result = {k: None for k in form_template.keys()}
        
        # Simple pattern matching for common fields
        transcript_lower = transcript.lower()
        
        # Try to extract names (looking for "name is" or "called")
        name_patterns = [
            r"name is ([A-Z][a-z]+ [A-Z][a-z]+)",
            r"called ([A-Z][a-z]+ [A-Z][a-z]+)",
            r"looking for ([A-Z][a-z]+ [A-Z][a-z]+)"
        ]
        for pattern in name_patterns:
            match = re.search(pattern, transcript)
            if match:
                result["full_name"] = match.group(1)
                break
        
        # Extract age
        age_match = re.search(r"(\d{1,2}) years? old", transcript_lower)
        if age_match:
            result["age"] = age_match.group(1)
        
        # Extract phone numbers
        phone_pattern = r"(\d{3}[-.\s]?\d{3}[-.\s]?\d{4})"
        phones = re.findall(phone_pattern, transcript)
        if phones:
            result["cell_phone"] = phones[0]
            if len(phones) > 1:
                result["informant_phone_1"] = phones[1]
        
        # Extract clothing colors
        colors = ["red", "blue", "green", "black", "white", "gray", "brown", "yellow", "orange", "purple"]
        for color in colors:
            if color in transcript_lower:
                if "shirt" in transcript_lower or "jacket" in transcript_lower:
                    result["shirt_description"] = f"{color} colored clothing mentioned"
                break
        
        return result


class SARAudioFormSystem:
    def __init__(self, ollama_model="llama3.2", whisper_model="base"):
        self.transcriber = WhisperTranscriber(model_name=whisper_model)
        self.processor = SARFormProcessor(ollama_model=ollama_model)

    def process_audio(self, audio_path):
        transcript = self.transcriber.transcribe(audio_path) or ""
        form_data = self.processor.populate_from_transcript(transcript)
        template_size = len(self.processor.create_sar_form_template())

        fields_populated = 0
        if isinstance(form_data, dict) and "error" not in form_data:
            fields_populated = len([k for k, v in form_data.items() if v is not None and v != ""])

        return {
            "timestamp": datetime.now().isoformat(),
            "audio_file": str(audio_path),
            "transcript": transcript,
            "sar_form_data": form_data,
            "processing_notes": {
                "transcript_length": len(transcript),
                "fields_populated": fields_populated,
                "total_fields": template_size,
                "model_used": self.processor.ollama_model
            }
        }


def save_results(results, output_path):
    try:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved: {output_path}")
    except Exception as exc:
        print(f"Error saving results: {exc}")


def display_sar_summary(results):
    sar = results.get("sar_form_data", {})
    if isinstance(sar, dict) and "error" in sar:
        print("ERROR in form processing:", sar["error"])
        return

    print("\n" + "=" * 60)
    print("SEARCH AND RESCUE - LOST PERSON SUMMARY")
    print("=" * 60)

    critical_fields = [
        ("Name", "full_name"),
        ("Age/DOB", "age"),
        ("Last Seen Location", "last_seen_location"),
        ("Last Seen Time", "last_seen_time"),
        ("Clothing", "shirt_description"),
        ("Vehicle", "vehicle_description")
    ]
    for label, key in critical_fields:
        val = sar.get(key, None)
        if val:
            print(f"  {label}: {val}")

    print("\n👤 PHYSICAL DESCRIPTION:")
    phys = [
        ("Height/Weight", ["height", "weight"]),
        ("Hair", "hair_color_current"),
        ("Eyes", "eye_color"),
        ("Distinguishing Marks", "distinguishing_marks")
    ]
    for label, key in phys:
        if isinstance(key, list):
            vals = [sar.get(k, "") for k in key if sar.get(k)]
            if vals:
                print(f"  {label}: {' / '.join(vals)}")
        else:
            v = sar.get(key)
            if v:
                print(f"  {label}: {v}")

    print("\n🏥 MEDICAL/SPECIAL CONSIDERATIONS:")
    med = [
        ("Medical Conditions", "medical_problems"),
        ("Medications", "medications"),
        ("Physical Limitations", "physical_limitations"),
        ("Mental Health", "psychological_issues")
    ]
    for label, key in med:
        v = sar.get(key)
        if v:
            print(f"  {label}: {v}")

    notes = results.get("processing_notes", {})
    print(f"\n📊 PROCESSING STATS:")
    print(f"  Fields Populated: {notes.get('fields_populated', 0)}/{notes.get('total_fields', 0)}")
    print(f"  Transcript Length: {notes.get('transcript_length', 0)} characters")
    print(f"  Model Used: {notes.get('model_used', 'unknown')}")


def check_dependencies():
    """Check if required dependencies are installed."""
    issues = []
    
    # Check for Whisper
    try:
        import whisper
    except ImportError:
        issues.append("Whisper not installed. Install with: pip install openai-whisper")
    
    # Check for requests
    try:
        import requests
    except ImportError:
        issues.append("Requests not installed. Install with: pip install requests")
    
    # Check if Ollama is running
    try:
        response = requests.get("http://localhost:11434/api/tags")
        if response.status_code != 200:
            issues.append("Ollama is not responding properly")
    except:
        issues.append("Ollama is not running. Start with: ollama serve")
    
    return issues


def _cli():
    parser = argparse.ArgumentParser(description="SAR Audio-to-Form System (Local LLM Version)")
    parser.add_argument("--audio", required=True, help="Path to audio file")
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--save-transcript", action="store_true", help="Save transcript to separate file")
    parser.add_argument("--ollama-model", default="llama3.2", 
                       help="Ollama model to use (default: llama3.2, alternatives: mistral, llama2:13b, mixtral)")
    parser.add_argument("--whisper-model", default="base", 
                       help="Whisper model to load (tiny, base, small, medium, large)")
    parser.add_argument("--no-summary", dest="summary", action="store_false", help="Do not print summary")
    parser.add_argument("--check", action="store_true", help="Check dependencies and exit")
    args = parser.parse_args()

    if args.check:
        issues = check_dependencies()
        if issues:
            print("Dependency issues found:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("All dependencies OK!")
        return

    audio_path = args.audio
    if not os.path.exists(audio_path):
        print(f"Audio file not found: {audio_path}")
        return

    # Check dependencies before processing
    issues = check_dependencies()
    if issues:
        print("Warning: Some dependencies may be missing:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nContinuing anyway...\n")

    system = SARAudioFormSystem(ollama_model=args.ollama_model, whisper_model=args.whisper_model)

    try:
        print(f"Processing audio file: {audio_path}")
        print(f"Using Ollama model: {args.ollama_model}")
        print(f"Using Whisper model: {args.whisper_model}")
        
        results = system.process_audio(audio_path)

        if args.summary:
            display_sar_summary(results)

        if args.save_transcript:
            tpath = Path(audio_path).stem + "_transcript.txt"
            with open(tpath, "w") as f:
                f.write(results["transcript"])
            print(f"Transcript saved: {tpath}")

        out = args.output or (Path(audio_path).stem + "_sar_form.json")
        save_results(results, out)

    except Exception as exc:
        print(f"Error processing audio: {exc}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    _cli()