import cv2
import os
from datetime import datetime

def collect_enrollment_photos(name, num_photos=50):
    """Collect photos for face enrollment"""
    
    # Create directory for this user
    data_dir = f"enrollment_data/{name}"
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"\n{'='*50}")
    print(f"ENROLLING USER: {name}")
    print(f"{'='*50}")
    print(f"Target: {num_photos} photos")
    print("INSTRUCTIONS:")
    print("  • Look at different angles (left, right, up, down)")
    print("  • Try different expressions (neutral, smile, serious)")
    print("  • Move closer and farther from camera")
    print("  • Vary lighting if possible")
    print("\nCONTROLS:")
    print("  • Press SPACE BAR to capture a photo")
    print("  • Press Q to finish early")
    print(f"\n{'='*50}\n")
    
    # Open camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return None
    
    count = 0
    last_capture_time = 0
    capture_cooldown = 0.5  # Minimum 0.5s between captures
    
    print("✅ Camera ready! Position yourself and press SPACE to start...\n")
    
    while count < num_photos:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Calculate progress
        progress_percent = int((count / num_photos) * 100)
        progress_bar = '█' * (progress_percent // 5) + '░' * (20 - progress_percent // 5)
        
        # Draw UI overlay
        overlay = frame.copy()
        
        # Semi-transparent background for text
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Progress text
        cv2.putText(frame, f"Enrolling: {name}", 
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Photos: {count}/{num_photos}  [{progress_bar}] {progress_percent}%", 
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 255, 0), 2)
        
        cv2.putText(frame, "Press SPACE to capture | Press Q to quit", 
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (200, 200, 200), 1)
        
        # Show frame
        cv2.imshow('Enrollment', frame)
        
        key = cv2.waitKey(1) & 0xFF
        current_time = cv2.getTickCount() / cv2.getTickFrequency()
        
        # Space bar to capture
        if key == ord(' ') and (current_time - last_capture_time) > capture_cooldown:
            filename = f"{data_dir}/img_{count:03d}_{int(datetime.now().timestamp())}.jpg"
            cv2.imwrite(filename, frame)
            count += 1
            last_capture_time = current_time
            
            print(f"Captured photo {count}/{num_photos} - {filename}")
            
            # Visual feedback - flash green
            feedback = frame.copy()
            cv2.rectangle(feedback, (0, 0), (frame.shape[1], frame.shape[0]), (0, 255, 0), 30)
            cv2.imshow('Enrollment', feedback)
            cv2.waitKey(100)
        
        # Q to quit early
        elif key == ord('q'):
            print(f"\n⚠️  Finished early with {count} photos")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*50}")
    print(f"ENROLLMENT COMPLETE!")
    print(f"{'='*50}")
    print(f"  User: {name}")
    print(f"  Photos captured: {count}")
    print(f"  Saved to: {data_dir}/")
    print(f"{'='*50}\n")
    
    return data_dir

if __name__ == "__main__":
    print("\n" + "="*50)
    print("FACE RECOGNITION - USER ENROLLMENT")
    print("="*50)
    
    name = input("\nEnter your name: ").strip()
    
    if not name:
        print("Error: Name cannot be empty")
        exit()
    
    num_photos = input(f"Number of photos to collect [default: 50]: ").strip()
    num_photos = int(num_photos) if num_photos else 50
    
    data_dir = collect_enrollment_photos(name, num_photos)
    
    if data_dir:
        print("\nYou can now proceed to generate embeddings!")
        print(f"   Run: python3 generate_embeddings.py")