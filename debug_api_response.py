
import requests
import cv2
import numpy as np

def test_gradcam():
    # Create dummy image
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(img, (256, 256), 200, (0, 255, 0), -1)
    cv2.imwrite("test_debug.jpg", img)

    print("Sending request...")
    with open("test_debug.jpg", "rb") as f:
        r = requests.post("http://localhost:8000/predict", files={"file": f})
    
    if r.status_code != 200:
        print(f"Error: {r.status_code}")
        print(r.text)
        return

    data = r.json()
    print("Keys in response:", data.keys())
    
    gc_data = data.get("gradcam_base64")
    if gc_data:
        print(f"Grad-CAM Data Length: {len(gc_data)}")
        print(f"Preview: {gc_data[:50]}...")
    else:
        print("Grad-CAM Data is MISSING/NULL")

if __name__ == "__main__":
    test_gradcam()
