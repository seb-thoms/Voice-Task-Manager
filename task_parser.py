"""
Task Parser Module
Extracts task information from voice commands locally (no external APIs)
"""

import re
from datetime import datetime, timedelta
from typing import Dict, Optional

class TaskParser:
    """
    Parse voice commands into Google Tasks format
    Uses simple but effective NLP techniques - all local
    """
    
    def __init__(self):
        # Action keywords that indicate task creation
        self.action_keywords = [
            'remind', 'reminder', 'create', 'add', 'make', 'schedule',
            'task', 'todo', 'to do', 'note', 'remember'
        ]
        
        # Time indicators
        self.time_patterns = {
            'today': 0,
            'tonight': 0,
            'tomorrow': 1,
            'day after tomorrow': 2,
            'next week': 7,
            'next month': 30,
        }
        
        # Time of day
        self.time_of_day = {
            'morning': '09:00',
            'afternoon': '14:00',
            'evening': '18:00',
            'night': '20:00',
            'noon': '12:00',
            'midnight': '00:00',
        }
    
    def parse(self, text: str) -> Optional[Dict]:
        """
        Parse voice command into task details
        
        Args:
            text: Transcribed voice command
        
        Returns:
            Dict with 'title', 'notes', 'due' (optional)
            None if not a valid task command
        """
        text = text.lower().strip()
        
        # Check if this is a task command
        if not self._is_task_command(text):
            return None
        
        # Extract task title
        title = self._extract_task_title(text)
        
        if not title:
            return None
        
        # Extract due date if mentioned
        due_date = self._extract_due_date(text)
        
        # Build task
        task = {
            'title': title.strip(),
            'notes': f'Created via voice command: "{text}"'
        }
        
        if due_date:
            task['due'] = due_date
        
        return task
    
    def _is_task_command(self, text: str) -> bool:
        """Check if text contains task creation keywords"""
        for keyword in self.action_keywords:
            if keyword in text:
                return True
        return False
    
    def _extract_task_title(self, text: str) -> str:
        """
        Extract the actual task from the command
        Examples:
            "remind me to buy milk" -> "buy milk"
            "add task call john" -> "call john"
            "create reminder finish report" -> "finish report"
        """
        # Remove action keywords and common filler words
        cleaned = text
        
        # Remove action phrases
        patterns_to_remove = [
            r'remind me to\s+',
            r'reminder to\s+',
            r'create (a )?(task|reminder) (to )?\s*',
            r'add (a )?(task|reminder) (to )?\s*',
            r'make (a )?(task|reminder) (to )?\s*',
            r'schedule (a )?(task|reminder) (to )?\s*',
            r'(new )?(task|todo|to do):?\s*',
            r'remember to\s+',
            r'don\'t forget to\s+',
        ]
        
        for pattern in patterns_to_remove:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove time indicators from title (they're metadata, not part of task)
        for time_word in list(self.time_patterns.keys()) + list(self.time_of_day.keys()):
            # Only remove if it's at the beginning or end
            cleaned = re.sub(rf'\b{time_word}\b\s*', '', cleaned, flags=re.IGNORECASE)
        
        # Clean up extra spaces
        cleaned = ' '.join(cleaned.split())
        
        # Capitalize first letter
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        
        return cleaned
    
    def _extract_due_date(self, text: str) -> Optional[str]:
        """
        Extract due date from text
        Returns ISO format datetime string if date found
        """
        # Check for relative dates (today, tomorrow, etc.)
        for time_word, days_offset in self.time_patterns.items():
            if time_word in text:
                due_date = datetime.now() + timedelta(days=days_offset)
                
                # Check for time of day
                for time_phrase, time_str in self.time_of_day.items():
                    if time_phrase in text:
                        hour, minute = map(int, time_str.split(':'))
                        due_date = due_date.replace(hour=hour, minute=minute, second=0)
                        break
                else:
                    # Default to 9 AM if no time specified
                    due_date = due_date.replace(hour=9, minute=0, second=0)
                
                # Return in RFC 3339 format for Google Tasks
                return due_date.strftime('%Y-%m-%dT%H:%M:%S.000Z')
        
        # Check for specific times (e.g., "at 3pm", "at 15:00")
        time_match = re.search(r'at (\d{1,2})(?::(\d{2}))?\s*(am|pm)?', text, re.IGNORECASE)
        if time_match:
            hour = int(time_match.group(1))
            minute = int(time_match.group(2)) if time_match.group(2) else 0
            meridiem = time_match.group(3)
            
            if meridiem:
                if meridiem.lower() == 'pm' and hour != 12:
                    hour += 12
                elif meridiem.lower() == 'am' and hour == 12:
                    hour = 0
            
            due_date = datetime.now().replace(hour=hour, minute=minute, second=0)
            return due_date.strftime('%Y-%m-%dT%H:%M:%S.000Z')
        
        return None


class VoiceTranscriptionManager:
    """
    Manages voice transcription lifecycle
    Integrates Whisper transcription with task parsing
    """
    
    def __init__(self, whisper_model="base", sample_rate=16000, chunk_duration=5):
        """Initialize manager with Whisper model and task parser"""
        print("🎤 Initializing Voice Transcription Manager...")
        
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        self.silence_threshold = 0.01
        
        # Load Whisper
        print(f"   Loading Whisper '{whisper_model}' model...")
        self.model = whisper.load_model(whisper_model)
        print(f"   ✅ Whisper loaded")
        
        # Initialize task parser
        self.parser = TaskParser()
        print(f"   ✅ Task parser ready")
        
        # Audio processing
        self.audio_queue = queue.Queue()
        self.is_active = False
        self.stop_event = threading.Event()
        self.record_thread = None
        self.process_thread = None
        
        # Callback for parsed tasks
        self.on_task_parsed = None  # Set this externally
        
        print("✅ Voice Transcription Manager ready!\n")
    
    def set_task_callback(self, callback):
        """
        Set callback to receive parsed tasks
        
        Args:
            callback: Function(task_dict) - receives parsed task
        """
        self.on_task_parsed = callback
    
    def start(self):
        """Start listening and transcribing"""
        if self.is_active:
            return
        
        print("🎤 Voice transcription ACTIVE")
        self.is_active = True
        self.stop_event.clear()
        
        # Start threads
        self.record_thread = threading.Thread(target=self._record_audio)
        self.record_thread.daemon = True
        self.record_thread.start()
        
        self.process_thread = threading.Thread(target=self._process_audio)
        self.process_thread.daemon = True
        self.process_thread.start()
    
    def stop(self):
        """Stop listening and transcribing"""
        if not self.is_active:
            return
        
        print("🔇 Voice transcription STOPPED")
        self.is_active = False
        self.stop_event.set()
        
        # Clear queue
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
    
    def _record_audio(self):
        """Record audio from microphone"""
        def callback(indata, frames, time_info, status):
            if self.is_active:
                self.audio_queue.put(indata.copy())
        
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=callback
            ):
                while not self.stop_event.is_set():
                    time.sleep(0.1)
        except Exception as e:
            print(f"❌ Audio recording error: {e}")
    
    def _process_audio(self):
        """Process and transcribe audio chunks"""
        buffer = np.array([], dtype=np.float32)
        
        while not self.stop_event.is_set():
            try:
                audio_chunk = self.audio_queue.get(timeout=1.0)
                audio_chunk = audio_chunk.flatten()
                buffer = np.concatenate([buffer, audio_chunk])
                
                # Process complete chunks
                if len(buffer) >= self.chunk_samples:
                    current_chunk = buffer[:self.chunk_samples]
                    buffer = buffer[self.chunk_samples:]
                    
                    # Skip silence
                    if np.abs(current_chunk).mean() < self.silence_threshold:
                        continue
                    
                    # Transcribe
                    try:
                        result = self.model.transcribe(
                            current_chunk,
                            language="en",
                            fp16=False
                        )
                        
                        text = result["text"].strip()
                        
                        if text:
                            print(f"   🗣️  Transcribed: \"{text}\"")
                            
                            # Parse as task
                            task = self.parser.parse(text)
                            
                            if task:
                                print(f"   ✅ Parsed task: {task['title']}")
                                if self.on_task_parsed:
                                    self.on_task_parsed(task)
                            else:
                                print(f"   ℹ️  Not a task command")
                    
                    except Exception as e:
                        print(f"❌ Transcription error: {e}")
            
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ Processing error: {e}")


# Test script
if __name__ == "__main__":
    print("\n🧪 Testing Voice Transcription Manager\n")
    
    def test_callback(task):
        print("\n" + "="*60)
        print("📋 TASK PARSED:")
        print(f"   Title: {task['title']}")
        print(f"   Notes: {task.get('notes', 'N/A')}")
        print(f"   Due: {task.get('due', 'Not specified')}")
        print("="*60 + "\n")
    
    manager = VoiceTranscriptionManager(whisper_model="base")
    manager.set_task_callback(test_callback)
    
    print("Starting in 2 seconds...")
    time.sleep(2)
    
    manager.start()
    
    print("\n🎤 Listening... Try saying:")
    print("   • 'Remind me to buy milk'")
    print("   • 'Add task call John tomorrow'")
    print("   • 'Create reminder finish report tonight'")
    print("\nPress Ctrl+C to stop...\n")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\nStopping...")
        manager.stop()
        print("✅ Test complete!")