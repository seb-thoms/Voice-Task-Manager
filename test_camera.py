import cv2

print("Testing camera with V4L2 backend...")

# Try /dev/video2 with V4L2
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

if cap.isOpened():
    print("✅ Camera opened!")
    
    # Set MJPEG format
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Try to read frames
    for i in range(10):
        ret, frame = cap.read()
        if ret:
            print(f"  Frame {i+1}: {frame.shape}")
        else:
            print(f"  Frame {i+1}: Failed to read")
            break
    
    cap.release()
    print("\n✅ Camera test successful!")
else:
    print("❌ Failed to open camera")