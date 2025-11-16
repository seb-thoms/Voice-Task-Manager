"""
Integrated Voice Task Manager System
Combines: Face Recognition → Voice Commands → Google Tasks

Flow:
1. Recognize user's face
2. When authenticated user detected → start voice transcription
3. Parse voice commands into tasks
4. Create tasks in user's Google Tasks
5. When user leaves → stop transcription
"""

import cv2
import numpy as np
import pickle
import onnxruntime as ort
import mediapipe as mp
import time
import json
from pathlib import Path
from datetime import datetime
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

# Import our custom modules
from voice_transcriber import VoiceTranscriptionManager
from task_parser import TaskParser

# --- Configuration ---
MODEL_PATH = "models/insightface_w600k_mbf.onnx"
EMBEDDINGS_PATH = 'models/face_embeddings.pkl'
USER_PROFILES_FILE = Path('config/user_profiles.json')
RECOGNITION_THRESHOLD = 0.60
TARGET_SIZE = (112, 112)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Camera settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
MIN_FACE_AREA_PERCENT = 3.0

# Session management
CONSECUTIVE_FRAMES_TO_AUTH = 3  # Frames needed to authenticate
CONSECUTIVE_FRAMES_TO_DEAUTH = 10  # Frames needed to deauthenticate

print("\n" + "="*60)
print("INTEGRATED VOICE TASK MANAGER")
print("="*60)

# --- Face Recognition Functions ---

def preprocess_face(face_img):
    """Preprocess face image for InsightFace"""
    face_img = cv2.resize(face_img, TARGET_SIZE)
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    face_img = (face_img - 0.5) / 0.5
    face_img = np.transpose(face_img, (2, 0, 1))
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

def extract_embedding(face_img, model_session, input_name):
    """Extract embedding from face"""
    input_data = preprocess_face(face_img)
    embedding = model_session.run(None, {input_name: input_data})[0].flatten()
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def calculate_centroids(embeddings_database):
    """Calculate centroids for each user"""
    centroids = {}
    for name, embeddings in embeddings_database.items():
        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        centroids[name] = centroid
    return centroids

def recognize_face(new_embedding, centroids_database, threshold):
    """Recognize face"""
    best_match_name = "Unknown"
    max_similarity = -1.0
    all_scores = {}
    
    if len(centroids_database) == 0:
        return "Unknown", 0.0, {}

    new_embedding = new_embedding / np.linalg.norm(new_embedding)
    
    for name, centroid in centroids_database.items():
        similarity = np.dot(new_embedding, centroid)
        all_scores[name] = similarity
        
        if similarity > max_similarity:
            max_similarity = similarity
            best_match_name = name
            
    if max_similarity >= threshold:
        return best_match_name, max_similarity, all_scores
    else:
        return "Unknown", max_similarity, all_scores

# --- Google Tasks Integration ---

def load_user_profiles():
    """Load user profiles with Google credentials"""
    if USER_PROFILES_FILE.exists():
        with open(USER_PROFILES_FILE, 'r') as f:
            return json.load(f)
    return {}

def get_google_service(user_name):
    """Get Google Tasks service for a user"""
    profiles = load_user_profiles()
    
    if user_name not in profiles:
        print(f"❌ No profile found for {user_name}")
        return None
    
    creds_path = profiles[user_name].get('google_credentials')
    if not creds_path or not Path(creds_path).exists():
        print(f"❌ No credentials found for {user_name}")
        return None
    
    try:
        creds = Credentials.from_authorized_user_file(
            creds_path,
            ['https://www.googleapis.com/auth/tasks']
        )
        service = build('tasks', 'v1', credentials=creds)
        return service
    except Exception as e:
        print(f"❌ Error loading credentials for {user_name}: {e}")
        return None

def create_google_task(user_name, task_data):
    """
    Create a task in user's Google Tasks
    
    Args:
        user_name: Name of authenticated user
        task_data: Dict with 'title', 'notes', 'due' (optional)
    
    Returns:
        True if successful, False otherwise
    """
    service = get_google_service(user_name)
    if not service:
        return False
    
    try:
        # Build task body
        task = {
            'title': task_data['title']
        }
        
        if 'notes' in task_data:
            task['notes'] = task_data['notes']
        
        if 'due' in task_data:
            task['due'] = task_data['due']
        
        # Create task
        result = service.tasks().insert(
            tasklist='@default',
            body=task
        ).execute()
        
        print(f"\n✅ Task created in {user_name}'s Google Tasks!")
        print(f"   📋 {result['title']}")
        if 'due' in result:
            print(f"   📅 Due: {result['due']}")
        
        return True
    
    except Exception as e:
        print(f"❌ Error creating task: {e}")
        return False

# --- Main Integrated System ---

class IntegratedVoiceTaskSystem:
    """
    Integrated system combining face recognition and voice commands
    """
    
    def __init__(self):
        print("\n🚀 Initializing Integrated System...")
        
        # Load face recognition components
        self._init_face_recognition()
        
        # Initialize voice transcription
        self.voice_manager = VoiceTranscriptionManager(
            model_size="base",  # Fixed parameter name
            sample_rate=16000,
            chunk_duration=5
        )
        
        # Set callback for when tasks are parsed
        self.voice_manager.set_task_callback(self._handle_parsed_task)
        
        # User session tracking
        self.current_user = None
        self.user_auth_counter = 0  # Consecutive frames user is recognized
        self.user_deauth_counter = 0  # Consecutive frames user is NOT recognized
        self.voice_active = False
        
        print("="*60)
        print("✅ INTEGRATED SYSTEM READY")
        print("="*60 + "\n")
    
    def _init_face_recognition(self):
        """Initialize face recognition components"""
        # Load embeddings
        try:
            print("   📦 Loading face embeddings...")
            with open(EMBEDDINGS_PATH, 'rb') as f:
                full_database = pickle.load(f)
            self.centroids = calculate_centroids(full_database)
            print(f"   ✅ Loaded {len(self.centroids)} users")
        except Exception as e:
            print(f"   ❌ Error loading embeddings: {e}")
            self.centroids = {}
        
        # Load InsightFace model
        print("   📦 Loading face recognition model...")
        self.face_session = ort.InferenceSession(MODEL_PATH)
        self.face_input_name = self.face_session.get_inputs()[0].name
        print("   ✅ Face model loaded")
        
        # Initialize MediaPipe
        print("   📦 Initializing face detection...")
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )
        print("   ✅ Face detection ready")
        
        self.threshold = RECOGNITION_THRESHOLD
    
    def _process_face_frame(self, frame):
        """Process frame for face recognition - returns single primary face"""
        h, w, _ = frame.shape
        frame_area = w * h
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detection_results = self.face_detection.process(rgb_frame)
        
        if not detection_results.detections:
            return None
        
        # Get largest face
        detection = max(
            detection_results.detections,
            key=lambda d: d.location_data.relative_bounding_box.width * 
                         d.location_data.relative_bounding_box.height
        )
        
        bbox = detection.location_data.relative_bounding_box
        xmin = int(bbox.xmin * w)
        ymin = int(bbox.ymin * h)
        width = int(bbox.width * w)
        height = int(bbox.height * h)
        xmax = xmin + width
        ymax = ymin + height
        
        # Check face size
        face_area = width * height
        face_area_percent = (face_area / frame_area) * 100
        
        if face_area_percent < MIN_FACE_AREA_PERCENT:
            return {
                'name': 'Too Far',
                'bbox': (xmin, ymin, xmax, ymax),
                'confidence': 0.0,
                'all_scores': {}
            }
        
        # Extract and recognize
        padding = int(max(width, height) * 0.1)
        xmin_p = max(0, xmin - padding)
        ymin_p = max(0, ymin - padding)
        xmax_p = min(w, xmax + padding)
        ymax_p = min(h, ymax + padding)
        
        face_crop = frame[ymin_p:ymax_p, xmin_p:xmax_p]
        
        if face_crop.size == 0:
            return None
        
        try:
            embedding = extract_embedding(face_crop, self.face_session, self.face_input_name)
            name, confidence, all_scores = recognize_face(embedding, self.centroids, self.threshold)
            
            return {
                'name': name,
                'bbox': (xmin, ymin, xmax, ymax),
                'confidence': confidence,
                'all_scores': all_scores
            }
        except Exception as e:
            print(f"❌ Face processing error: {e}")
            return None
    
    def _handle_user_authentication(self, recognized_name):
        """
        Handle user authentication state changes
        Uses consecutive frame counting for stability
        """
        # Debug output every 30 frames
        if hasattr(self, '_debug_frame_count'):
            self._debug_frame_count += 1
        else:
            self._debug_frame_count = 0
        
        if self._debug_frame_count % 30 == 0:
            print(f"🔍 Debug: recognized={recognized_name}, current={self.current_user}, auth_count={self.user_auth_counter}, deauth_count={self.user_deauth_counter}")
        
        # Check if we have a valid recognized user
        if recognized_name and recognized_name not in ["Unknown", "Too Far"]:
            # User is recognized
            self.user_deauth_counter = 0
            
            if recognized_name == self.current_user:
                # Same user, maintain session
                self.user_auth_counter += 1
            else:
                # Different user detected
                self.user_auth_counter += 1  # Increment counter
                
                # If new user persists for enough frames, switch
                if self.user_auth_counter >= CONSECUTIVE_FRAMES_TO_AUTH:
                    self._switch_user(recognized_name)
        else:
            # No valid user detected
            self.user_auth_counter = 0
            
            if self.current_user:
                # We had a user, count frames without them
                self.user_deauth_counter += 1
                
                # Deauthenticate if user gone for too long
                if self.user_deauth_counter >= CONSECUTIVE_FRAMES_TO_DEAUTH:
                    self._deauthenticate_user()
    
    def _switch_user(self, new_user_name):
        """Switch to a new authenticated user"""
        # Stop voice for old user
        if self.voice_active:
            self.voice_manager.stop()
            self.voice_active = False
        
        self.current_user = new_user_name
        print(f"\n{'='*60}")
        print(f"👤 USER AUTHENTICATED: {new_user_name}")
        print(f"{'='*60}")
        
        # Start voice transcription
        self.voice_manager.start()
        self.voice_active = True
        
        print(f"🎤 Voice commands active for {new_user_name}")
        print(f"{'='*60}\n")
    
    def _deauthenticate_user(self):
        """Deauthenticate current user"""
        if not self.current_user:
            return
        
        print(f"\n{'='*60}")
        print(f"👋 USER LEFT: {self.current_user}")
        print(f"{'='*60}\n")
        
        # Stop voice
        if self.voice_active:
            self.voice_manager.stop()
            self.voice_active = False
        
        self.current_user = None
        self.user_auth_counter = 0
        self.user_deauth_counter = 0
    
    def _handle_parsed_task(self, task_data):
        """
        Handle parsed task from voice command
        Creates task in current user's Google Tasks
        """
        if not self.current_user:
            print("⚠️  No authenticated user - cannot create task")
            return
        
        print(f"\n{'='*60}")
        print(f"📋 CREATING TASK FOR: {self.current_user}")
        print(f"   Title: {task_data['title']}")
        if 'due' in task_data:
            print(f"   Due: {task_data['due']}")
        print(f"{'='*60}")
        
        # Create task in Google Tasks
        success = create_google_task(self.current_user, task_data)
        
        if success:
            print(f"✅ Task successfully created!\n")
        else:
            print(f"❌ Failed to create task\n")
    
    def run(self):
        """Main system loop"""
        # Open camera
        print("📷 Opening camera...")
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        
        if not cap.isOpened():
            print("❌ Could not open camera")
            return
        
        print("✅ Camera ready\n")
        print("="*60)
        print("SYSTEM RUNNING")
        print("="*60)
        print("\nControls:")
        print("  • Press 'q' to quit")
        print("  • Press 'i' for system info")
        print("="*60 + "\n")
        
        frame_count = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process face recognition
                result = self._process_face_frame(frame)
                
                # Update user authentication state
                recognized_name = result['name'] if result else None
                self._handle_user_authentication(recognized_name)
                
                # Draw UI on frame
                self._draw_ui(frame, result)
                
                # Display
                cv2.imshow('Voice Task Manager', frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n👋 Shutting down...")
                    break
                
                elif key == ord('i'):
                    self._print_system_info()
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
        
        finally:
            print("\n🧹 Cleaning up...")
            
            # Stop voice if active
            if self.voice_active:
                self.voice_manager.stop()
            
            # Release resources
            cap.release()
            cv2.destroyAllWindows()
            self.face_detection.close()
            
            print("✅ Shutdown complete")
    
    def _draw_ui(self, frame, result):
        """Draw UI elements on frame"""
        h, w, _ = frame.shape
        
        # Draw face bounding box if detected
        if result:
            name = result['name']
            xmin, ymin, xmax, ymax = result['bbox']
            confidence = result['confidence']
            
            # Color based on authentication
            if name == self.current_user:
                color = (0, 255, 0)  # Green - authenticated
                status = "AUTHENTICATED"
            elif name == "Unknown":
                color = (0, 0, 255)  # Red
                status = "UNKNOWN"
            elif name == "Too Far":
                color = (255, 0, 255)  # Magenta
                status = "TOO FAR"
            else:
                color = (255, 165, 0)  # Orange - recognized but not current user
                status = "RECOGNIZED"
            
            # Draw box
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 3)
            
            # Draw label
            label = f"{name} - {status}"
            if confidence > 0:
                label += f" ({confidence:.2f})"
            
            (text_width, text_height), _ = cv2.getTextSize(label, FONT, 0.7, 2)
            cv2.rectangle(frame, (xmin, ymin - 35), (xmin + text_width + 10, ymin), color, -1)
            cv2.putText(frame, label, (xmin + 5, ymin - 10), FONT, 0.7, (255, 255, 255), 2)
        
        # Draw status overlay
        status_bg_color = (0, 100, 0) if self.current_user else (100, 0, 0)
        cv2.rectangle(frame, (0, 0), (w, 120), status_bg_color, -1)
        
        status_lines = [
            f"Voice Task Manager",
            f"User: {self.current_user if self.current_user else 'None'}",
            f"Voice: {'ACTIVE' if self.voice_active else 'INACTIVE'}"
        ]
        
        y_offset = 30
        for line in status_lines:
            cv2.putText(frame, line, (10, y_offset), FONT, 0.8, (255, 255, 255), 2)
            y_offset += 35
    
    def _print_system_info(self):
        """Print current system information"""
        print("\n" + "="*60)
        print("SYSTEM INFORMATION")
        print("="*60)
        print(f"  Current user: {self.current_user if self.current_user else 'None'}")
        print(f"  Voice active: {self.voice_active}")
        print(f"  Enrolled users: {len(self.centroids)}")
        for user in self.centroids.keys():
            print(f"    • {user}")
        print(f"  Recognition threshold: {self.threshold:.2f}")
        print(f"  Auth frames needed: {CONSECUTIVE_FRAMES_TO_AUTH}")
        print(f"  Deauth frames needed: {CONSECUTIVE_FRAMES_TO_DEAUTH}")
        print("="*60 + "\n")


def create_google_task(user_name, task_data):
    """Create task in Google Tasks (defined at module level for voice_transcriber import)"""
    service = get_google_service(user_name)
    if not service:
        return False
    
    try:
        task = {'title': task_data['title']}
        
        if 'notes' in task_data:
            task['notes'] = task_data['notes']
        if 'due' in task_data:
            task['due'] = task_data['due']
        
        result = service.tasks().insert(tasklist='@default', body=task).execute()
        
        print(f"\n✅ TASK CREATED!")
        print(f"   📋 {result['title']}")
        if 'due' in result:
            print(f"   📅 Due: {result['due']}")
        
        return True
    
    except Exception as e:
        print(f"❌ Task creation error: {e}")
        return False


def main():
    """Main entry point"""
    system = IntegratedVoiceTaskSystem()
    system.run()


if __name__ == "__main__":
    main()