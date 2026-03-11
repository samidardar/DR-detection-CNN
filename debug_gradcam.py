
import torch
import cv2
import numpy as np
import sys
import logging
from src.models.cnn_model import RetinopathyModel
from src.inference.gradcam import GradCAMVisualizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("debug_gradcam")

def debug_main():
    print("DEBUG: Initializing Model...")
    try:
        # Initialize model architecture (EfficientNet-B0 as per logs)
        model = RetinopathyModel(architecture="efficientnet_b0", num_classes=2, pretrained=False)
        model.eval()
        print("DEBUG: Model initialized.")
    except Exception as e:
        print(f"ERROR: Model initialization failed: {e}")
        return

    print("DEBUG: Initializing Grad-CAM...")
    try:
        visualizer = GradCAMVisualizer(model, method="gradcam")
        print(f"DEBUG: Target layer found: {visualizer.cam.target_layers}")
    except Exception as e:
        print(f"ERROR: Grad-CAM initialization failed: {e}")
        # Print model modules to help debug
        print("\nModel Modules:")
        for name, module in model.backbone.named_modules():
            if list(module.children()) == []: # Leaf modules
                pass 
                # print(f"  {name}")
        return

    print("DEBUG: Generating Dummy Image...")
    dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)
    
    print("DEBUG: Attempting Heatmap Generation...")
    try:
        overlay, heatmap, pred, conf = visualizer.generate_heatmap(dummy_img)
        print("DEBUG: SUCCESS! Heatmap generated.")
        print(f"DEBUG: Pred={pred}, Conf={conf}")
    except Exception as e:
        print(f"ERROR: Heatmap generation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_main()
