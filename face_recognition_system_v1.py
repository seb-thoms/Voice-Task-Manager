import cv2
import numpy as np
import pickle
import onnxruntime as ort
import mediapipe as mp
import time

class FaceRecognitionSystem:
    def __init__(self, 
                 model_path='models/arcfaceresnet100-8.onnx',
                 classifier_path='models/face_classifier_knn.pkl',
                 min_detection_confidence=0.5,
                 recognition_threshold=0.5):
        
        print("\n" + "="*60)
        print("INITIALIZING FACE RECOGNITION SYSTEM")
        print("="*60)
        
        # Load face detection
        print("\n📦 Loading face detection model...")
        self.mp_face_detection = mp.solutions.face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence
        )
        print("   ✅ Face detection ready!")
        
        # Load face embedding model (ONNX)
        print(f"\n📦 Loading face embedding model: {model_path}")
        self.embedding_model = ort.InferenceSession(model_path)
        self.input_name = self.embedding_model.get_inputs()[0].name
        print("   ✅ Embedding model loaded!")
        
        # Load classifier
        print(f"\n📦 Loading classifier: {classifier_path}")
        with open(classifier_path, 'rb') as f:
            self.classifier = pickle.load(f)
        print("   ✅ Classifier loaded!")
        
        self.recognition_threshold = recognition_threshold
        
        print("\n" + "="*60)
        print("✅ SYSTEM READY!")
        print("="*60 + "\n")
    
    def preprocess_face(self, face_img, target_size=(112, 112)):
        """Preprocess face image for embedding model"""
        
        # Resize to model input size
        face_img = cv2.resize(face_img, target_size)
        
        # Convert BGR to RGB
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        face_img = face_img.astype(np.float32) / 255.0
        
        # Transpose to CHW format
        face_img = np.transpose(face_img, (2, 0, 1))
        
        # Add batch dimension
        face_img = np.expand_dims(face_img, axis=0)
        
        return face_img
    
    def extract_embedding(self, face_img):
        """Extract 512-dim embedding from face image"""
        
        # Preprocess
        input_data = self.preprocess_face(face_img)
        
        # Run inference
        embedding = self.embedding_model.run(None, {self.input_name: input_data})[0]
        
        # Flatten and normalize
        embedding = embedding.flatten()
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def recognize_face(self, frame):
        """Detect and recognize face in frame
        
        Returns:
            name: Recognized person's name or "Unknown"
            bbox: (x, y, width, height) or None
            confidence: Recognition confidence score
            latency: Processing time in ms
        """
        
        start_time = time.time()
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        results = self.mp_face_detection.process(rgb_frame)
        
        if not results.detections:
            return "No Face", None, 0.0, 0.0
        
        # Get first face bounding box
        detection = results.detections[0]
        bbox_data = detection.location_data.relative_bounding_box
        h, w, _ = frame.shape
        
        # Convert to absolute coordinates
        x = int(bbox_data.xmin * w)
        y = int(bbox_data.ymin * h)
        width = int(bbox_data.width * w)
        height = int(bbox_data.height * h)
        
        # Add padding
        padding = int(max(width, height) * 0.1)
        x = max(0, x - padding)
        y = max(0, y - padding)
        width = min(w - x, width + 2 * padding)
        height = min(h - y, height + 2 * padding)
        
        # Crop face
        face_img = frame[y:y+height, x:x+width]
        
        if face_img.size == 0:
            return "No Face", None, 0.0, 0.0
        
        # Extract embedding
        embedding = self.extract_embedding(face_img)
        
        # Recognize using classifier
        try:
            name = self.classifier.predict([embedding])[0]
            probabilities = self.classifier.predict_proba([embedding])[0]
            confidence = probabilities.max()
            
            # Apply confidence threshold
            if confidence < self.recognition_threshold:
                name = "Unknown"
                
        except Exception as e:
            print(f"Recognition error: {e}")
            name = "Error"
            confidence = 0.0
        
        latency = (time.time() - start_time) * 1000  # Convert to ms
        
        return name, (x, y, width, height), confidence, latency

def main():
    print("\n" + "="*60)
    print("FACE RECOGNITION SYSTEM - LIVE TEST")
    print("="*60 + "\n")
    
    # Initialize system
    system = FaceRecognitionSystem()
    
    # Open camera
    print("📷 Opening camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    print("✅ Camera opened!\n")
    print("="*60)
    print("CONTROLS:")
    print("  • Press 'Q' to quit")
    print("  • Press 'S' to save screenshot")
    print("="*60 + "\n")
    
    frame_count = 0
    total_latency = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Recognize face
        name, bbox, confidence, latency = system.recognize_face(frame)
        
        # Update stats
        frame_count += 1
        total_latency += latency
        avg_latency = total_latency / frame_count
        
        # Draw results
        if bbox:
            x, y, w, h = bbox
            
            # Choose color based on recognition
            if name == "Unknown":
                color = (0, 0, 255)  # Red
            elif name == "No Face":
                color = (128, 128, 128)  # Gray
            else:
                color = (0, 255, 0)  # Green
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Draw name and confidence
            label = f"{name} ({confidence*100:.1f}%)"
            
            # Background for text
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
            )
            cv2.rectangle(frame, (x, y-35), (x+text_width+10, y), color, -1)
            
            # Text
            cv2.putText(frame, label, (x+5, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw stats overlay
        stats_text = [
            f"FPS: {1000/latency:.1f}" if latency > 0 else "FPS: --",
            f"Latency: {latency:.1f}ms",
            f"Avg Latency: {avg_latency:.1f}ms"
        ]
        
        y_offset = 30
        for text in stats_text:
            cv2.putText(frame, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            y_offset += 30
        
        # Display frame
        cv2.imshow('Face Recognition System', frame)
        
        # Console output every 30 frames
        if frame_count % 30 == 0:
            print(f"Frame {frame_count:4d} | {name:15s} | Confidence: {confidence*100:5.1f}% | Latency: {latency:6.1f}ms")
        
        # Key controls
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        elif key == ord('s'):
            filename = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f"📸 Saved screenshot: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print("SESSION SUMMARY")
    print("="*60)
    print(f"  Total frames: {frame_count}")
    print(f"  Average latency: {avg_latency:.1f}ms")
    print(f"  Average FPS: {1000/avg_latency:.1f}" if avg_latency > 0 else "  Average FPS: --")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()