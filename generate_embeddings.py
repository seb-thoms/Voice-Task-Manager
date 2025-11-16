import cv2
import numpy as np
import pickle
import onnxruntime as ort
from pathlib import Path
import mediapipe as mp

print("\n" + "="*60)
print("GENERATING FACE EMBEDDINGS - INSIGHTFACE MobileFaceNet")
print("="*60)

def extract_face_from_image(image_path, face_detection):
    """Detect and crop face from image"""
    
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    # Convert to RGB for MediaPipe
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Detect face
    results = face_detection.process(rgb_img)
    
    if not results.detections:
        return None
    
    # Get first face bounding box
    detection = results.detections[0]
    bbox = detection.location_data.relative_bounding_box
    h, w, _ = img.shape
    
    # Convert relative coordinates to absolute
    x = int(bbox.xmin * w)
    y = int(bbox.ymin * h)
    width = int(bbox.width * w)
    height = int(bbox.height * h)
    
    # Add padding (10%)
    padding = int(max(width, height) * 0.1)
    x = max(0, x - padding)
    y = max(0, y - padding)
    width = min(w - x, width + 2 * padding)
    height = min(h - y, height + 2 * padding)
    
    # Crop face
    face_img = img[y:y+height, x:x+width]
    
    return face_img

def preprocess_face(face_img, target_size=(112, 112)):
    """Preprocess face image for InsightFace"""
    
    # Resize to model input size
    face_img = cv2.resize(face_img, target_size)
    
    # Convert BGR to RGB
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1]
    face_img = face_img.astype(np.float32) / 255.0
    
    # InsightFace normalization: (pixel - 0.5) / 0.5
    # This maps [0, 1] → [-1, 1]
    face_img = (face_img - 0.5) / 0.5
    
    # Transpose to CHW format (channels, height, width)
    face_img = np.transpose(face_img, (2, 0, 1))
    
    # Add batch dimension
    face_img = np.expand_dims(face_img, axis=0)
    
    return face_img

def extract_embedding(face_img, model_session, input_name):
    """Extract 512-dim embedding from face image"""
    
    # Preprocess
    input_data = preprocess_face(face_img)
    
    # Run inference
    embedding = model_session.run(None, {input_name: input_data})[0]
    
    # Flatten to 1D array
    embedding = embedding.flatten()
    
    # L2 normalize (unit length)
    embedding = embedding / np.linalg.norm(embedding)
    
    return embedding

def generate_embeddings_database():
    """Generate embeddings for all enrolled users"""
    
    # Load InsightFace MobileFaceNet model
    model_path = "models/insightface_w600k_mbf.onnx"
    
    if not Path(model_path).exists():
        print(f"\n❌ Error: Model not found at {model_path}")
        print("Please ensure w600k_mbf.onnx is in the models/ folder!")
        return None
    
    print(f"\n📦 Loading InsightFace MobileFaceNet model...")
    session = ort.InferenceSession(model_path)
    
    # Get input/output names
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape
    
    print("   ✅ Model loaded successfully!")
    print(f"   Input: {input_name} {input_shape}")
    print(f"   Output: {output_name} {output_shape}")
    
    # Initialize MediaPipe face detection
    print("\n📦 Initializing face detection...")
    mp_face_detection = mp.solutions.face_detection
    face_detection = mp_face_detection.FaceDetection(
        min_detection_confidence=0.5
    )
    print("   ✅ Face detection ready!")
    
    # Process each user
    data_dir = Path("enrollment_data")
    
    if not data_dir.exists():
        print(f"\n❌ Error: enrollment_data directory not found!")
        print("Please run enroll_user.py first to collect training photos!")
        return None
    
    database = {}
    user_stats = {}
    
    print(f"\n📂 Scanning enrollment data...\n")
    
    user_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if not user_dirs:
        print("❌ Error: No user folders found in enrollment_data/")
        print("Please run enroll_user.py to create enrollment data!")
        return None
    
    for user_dir in user_dirs:
        name = user_dir.name
        print(f"{'='*60}")
        print(f"Processing user: {name}")
        print(f"{'='*60}")
        
        embeddings = []
        image_files = list(user_dir.glob("*.jpg"))
        total_images = len(image_files)
        
        if total_images == 0:
            print(f"  ⚠️  No images found for {name}")
            continue
        
        processed = 0
        skipped = 0
        
        # Process each photo
        for img_path in sorted(image_files):
            # Extract face
            face_img = extract_face_from_image(img_path, face_detection)
            
            if face_img is None or face_img.size == 0:
                print(f"  ⚠️  Skipped {img_path.name} - No face detected")
                skipped += 1
                continue
            
            # Extract embedding
            try:
                embedding = extract_embedding(face_img, session, input_name)
                embeddings.append(embedding)
                processed += 1
                
                if processed % 10 == 0:
                    print(f"  ✅ Processed {processed}/{total_images} images...")
                    
            except Exception as e:
                print(f"  ⚠️  Error processing {img_path.name}: {e}")
                skipped += 1
        
        print(f"\n  ✅ Complete: {processed} embeddings generated")
        if skipped > 0:
            print(f"  ⚠️  Skipped: {skipped} images")
        
        if processed > 0:
            database[name] = np.array(embeddings)
            user_stats[name] = {'processed': processed, 'skipped': skipped}
        else:
            print(f"  ❌ Warning: No embeddings generated for {name}")
    
    face_detection.close()
    
    if not database:
        print("\n❌ Error: No embeddings generated for any user!")
        return None
    
    # Save database
    print(f"\n{'='*60}")
    print("SAVING EMBEDDINGS DATABASE")
    print(f"{'='*60}")
    
    output_path = 'models/face_embeddings.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(database, f)
    
    print(f"\n✅ Saved embeddings to: {output_path}")
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for name, stats in user_stats.items():
        print(f"\n  User: {name}")
        print(f"    Embeddings: {stats['processed']}")
        print(f"    Skipped: {stats['skipped']}")
        print(f"    Embedding shape: {database[name].shape}")
        print(f"    Embedding dimension: {database[name].shape[1]}")
    
    print(f"\n{'='*60}")
    print("✅ EMBEDDING GENERATION COMPLETE!")
    print(f"{'='*60}\n")
    
    return database

if __name__ == "__main__":
    database = generate_embeddings_database()
    
    if database:
        print("\n🎉 Success! You can now train the classifier.")
        print("   Next step: python3 train_classifier.py\n")
    else:
        print("\n❌ Failed to generate embeddings.")
        print("   Please check the error messages above.\n")