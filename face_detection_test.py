import cv2
import mediapipe as mp

print("Initializing face detection...")

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

print("Opening camera...")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))

if not cap.isOpened():
    print("Error: Could not open camera")
    exit()

print("Camera opened!")
print("Starting face detection... Press 'q' to quit\n")

with mp_face_detection.FaceDetection(
    min_detection_confidence=0.5,
    model_selection=0  # 0 for close-range (< 2m), 1 for full-range
) as face_detection:
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Convert BGR to RGB (MediaPipe uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame for face detection
        results = face_detection.process(rgb_frame)
        
        # Draw detection results
        if results.detections:
            for detection in results.detections:
                # Draw bounding box and landmarks
                mp_drawing.draw_detection(frame, detection)
                
                # Print confidence score
                score = detection.score[0]
                print(f"Face detected! Confidence: {score:.2f}")
        
        # Display frame
        cv2.imshow('Face Detection Test', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Test complete!")