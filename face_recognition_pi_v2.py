import cv2
import numpy as np
import pickle
import onnxruntime as ort
import mediapipe as mp
import time
from pathlib import Path
from cv2 import CAP_V4L2

# --- Configuration ---
MODEL_PATH = "models/insightface_w600k_mbf.onnx"
EMBEDDINGS_PATH = 'models/face_embeddings.pkl'
RECOGNITION_THRESHOLD = 0.45  # Tune based on your testing
TARGET_SIZE = (112, 112)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

print("\n" + "="*60)
print("FACE RECOGNITION SYSTEM - RUBIK PI")
print("="*60)

# --- Helper Functions ---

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
    """Extract 512-dim embedding from face image"""
    input_data = preprocess_face(face_img)
    embedding = model_session.run(None, {input_name: input_data})[0].flatten()
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def calculate_centroids(embeddings_database):
    """Calculate mean (centroid) embedding for each user"""
    centroids = {}
    for name, embeddings in embeddings_database.items():
        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        centroids[name] = centroid
    return centroids

def recognize_face(new_embedding, centroids_database, threshold):
    """Perform open-set face recognition using thresholded cosine similarity"""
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

# --- System Initialization ---

class FaceRecognitionSystem:
    """Face Recognition System for RUBIK Pi"""
    
    def __init__(self):
        print("\n📦 Initializing system...")
        
        # Load embeddings and calculate centroids
        try:
            print(f"   Loading embeddings from {EMBEDDINGS_PATH}")
            with open(EMBEDDINGS_PATH, 'rb') as f:
                full_database = pickle.load(f)
            
            self.centroids = calculate_centroids(full_database)
            print(f"   ✅ Loaded {len(self.centroids)} users:")
            for user_name in self.centroids.keys():
                print(f"      • {user_name}")
            
        except Exception as e:
            print(f"   ❌ Error loading embeddings: {e}")
            self.centroids = {}
        
        # Load InsightFace model
        try:
            print(f"   Loading model from {MODEL_PATH}")
            self.session = ort.InferenceSession(MODEL_PATH)
            self.input_name = self.session.get_inputs()[0].name
            print(f"   ✅ Model loaded successfully")
        except Exception as e:
            print(f"   ❌ Error loading model: {e}")
            raise
        
        # Initialize face detection
        print("   Initializing MediaPipe face detection...")
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            min_detection_confidence=0.5
        )
        print("   ✅ Face detection ready")
        
        self.threshold = RECOGNITION_THRESHOLD
        print(f"\n🎯 Recognition threshold: {self.threshold:.2f}")
        
        print("\n" + "="*60)
        print("✅ SYSTEM READY")
        print("="*60 + "\n")
    
    def process_frame(self, frame):
        """
        Process a single frame for face recognition
        
        Returns:
            results: List of dicts with {name, bbox, confidence, all_scores}
        """
        h, w, _ = frame.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        detection_results = self.face_detection.process(rgb_frame)
        
        results = []
        
        if detection_results.detections:
            for detection in detection_results.detections:
                bbox = detection.location_data.relative_bounding_box
                
                # Convert relative to absolute coordinates
                xmin = int(bbox.xmin * w)
                ymin = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                xmax = xmin + width
                ymax = ymin + height
                
                # Add padding
                padding = int(max(width, height) * 0.1)
                xmin_p = max(0, xmin - padding)
                ymin_p = max(0, ymin - padding)
                xmax_p = min(w, xmax + padding)
                ymax_p = min(h, ymax + padding)
                
                # Crop face
                face_crop = frame[ymin_p:ymax_p, xmin_p:xmax_p]
                
                if face_crop.size > 0:
                    try:
                        # Extract embedding
                        embedding = extract_embedding(
                            face_crop, 
                            self.session, 
                            self.input_name
                        )
                        
                        # Recognize
                        name, confidence, all_scores = recognize_face(
                            embedding,
                            self.centroids,
                            self.threshold
                        )
                        
                        results.append({
                            'name': name,
                            'bbox': (xmin, ymin, xmax, ymax),
                            'confidence': confidence,
                            'all_scores': all_scores
                        })
                        
                    except Exception as e:
                        print(f"Error processing face: {e}")
                        results.append({
                            'name': 'Error',
                            'bbox': (xmin, ymin, xmax, ymax),
                            'confidence': 0.0,
                            'all_scores': {}
                        })
        
        return results
    
    def cleanup(self):
        """Cleanup resources"""
        self.face_detection.close()

# --- Main Application ---

def main():
    """Main application loop"""
    
    # Initialize system
    system = FaceRecognitionSystem()
    
    print("📷 Opening camera...")
    # Try 0, 1, or 2 based on your specific setup
    cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    print("✅ Camera opened")
    print(f"   Resolution: {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
    print(f"   Target FPS: {CAMERA_FPS}")
    
    print("\n" + "="*60)
    print("STARTING FACE RECOGNITION")
    print("="*60)
    print("\nControls:")
    print("  • Press 'q' to quit")
    print("  • Press 's' to save screenshot")
    print("  • Press '+' to increase threshold")
    print("  • Press '-' to decrease threshold")
    print("="*60 + "\n")
    
    # Performance tracking
    frame_count = 0
    start_time = time.time()
    fps_update_interval = 30  # Update FPS every 30 frames
    latencies = []
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_start = time.time()
            
            # Process frame
            results = system.process_frame(frame)
            
            # Calculate latency
            latency = (time.time() - frame_start) * 1000
            latencies.append(latency)
            if len(latencies) > 100:
                latencies.pop(0)
            
            # Draw results on frame
            for result in results:
                name = result['name']
                xmin, ymin, xmax, ymax = result['bbox']
                confidence = result['confidence']
                all_scores = result['all_scores']
                
                # Choose color based on recognition
                if name == "Unknown":
                    color = (0, 0, 255)  # Red
                elif name == "Error":
                    color = (128, 128, 128)  # Gray
                else:
                    color = (0, 255, 0)  # Green
                
                # Draw bounding box
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 3)
                
                # Draw label
                label = f"{name} ({confidence:.2f})"
                
                # Background for text
                (text_width, text_height), _ = cv2.getTextSize(
                    label, FONT, 0.8, 2
                )
                cv2.rectangle(
                    frame, 
                    (xmin, ymin - 35), 
                    (xmin + text_width + 10, ymin), 
                    color, 
                    -1
                )
                
                # Text
                cv2.putText(
                    frame, 
                    label, 
                    (xmin + 5, ymin - 10), 
                    FONT, 
                    0.8, 
                    (255, 255, 255), 
                    2
                )
                
                # Draw all scores (small text)
                if all_scores:
                    y_offset = ymax + 25
                    for user_name, score in all_scores.items():
                        score_text = f"{user_name}: {score:.2f}"
                        score_color = (0, 255, 0) if score >= system.threshold else (0, 0, 255)
                        cv2.putText(
                            frame,
                            score_text,
                            (xmin, y_offset),
                            FONT,
                            0.5,
                            score_color,
                            1
                        )
                        y_offset += 20
            
            # Draw stats overlay
            avg_latency = sum(latencies) / len(latencies) if latencies else 0
            fps = 1000 / avg_latency if avg_latency > 0 else 0
            
            stats = [
                f"Latency: {latency:.1f}ms",
                f"Avg: {avg_latency:.1f}ms",
                f"FPS: {fps:.1f}",
                f"Threshold: {system.threshold:.2f}"
            ]
            
            y_offset = 30
            for stat in stats:
                cv2.putText(
                    frame,
                    stat,
                    (10, y_offset),
                    FONT,
                    0.6,
                    (0, 255, 255),
                    2
                )
                y_offset += 30
            
            # Display frame
            cv2.imshow('Face Recognition - RUBIK Pi', frame)
            
            # Update frame count
            frame_count += 1
            
            # Print stats every N frames
            if frame_count % fps_update_interval == 0:
                elapsed = time.time() - start_time
                actual_fps = frame_count / elapsed
                
                # Print recognition results
                if results:
                    for result in results:
                        scores_str = ", ".join([
                            f"{n}: {s:.2f}" 
                            for n, s in result['all_scores'].items()
                        ])
                        print(f"Frame {frame_count:4d} | {result['name']:10s} | "
                              f"Conf: {result['confidence']:.2f} | "
                              f"Scores: [{scores_str}] | "
                              f"Latency: {latency:.1f}ms")
                else:
                    print(f"Frame {frame_count:4d} | No face detected")
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Quitting...")
                break
            
            elif key == ord('s'):
                filename = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Saved screenshot: {filename}")
            
            elif key == ord('+') or key == ord('='):
                system.threshold = min(1.0, system.threshold + 0.05)
                print(f"🎯 Threshold increased to: {system.threshold:.2f}")
            
            elif key == ord('-') or key == ord('_'):
                system.threshold = max(0.0, system.threshold - 0.05)
                print(f"🎯 Threshold decreased to: {system.threshold:.2f}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    
    finally:
        # Cleanup
        print("\n🧹 Cleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        system.cleanup()
        
        # Print final stats
        if frame_count > 0:
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time
            avg_latency = sum(latencies) / len(latencies) if latencies else 0
            
            print("\n" + "="*60)
            print("SESSION SUMMARY")
            print("="*60)
            print(f"  Total frames: {frame_count}")
            print(f"  Total time: {total_time:.1f}s")
            print(f"  Average FPS: {avg_fps:.1f}")
            print(f"  Average latency: {avg_latency:.1f}ms")
            print(f"  Final threshold: {system.threshold:.2f}")
            print("="*60 + "\n")

if __name__ == "__main__":
    main()