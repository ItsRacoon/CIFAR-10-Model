import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# CIFAR-10 classes
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Load the trained model
model = load_model("cifar10_cnn_model.h5")

def preprocess_image(img_path):
    # Load with target size slightly bigger
    img = image.load_img(img_path, target_size=(40, 40))  
    
    # Convert to array
    img_array = image.img_to_array(img) / 255.0  
    
    # Center crop to 32x32 (CIFAR-10 size)
    h, w, _ = img_array.shape
    startx = w//2 - (32//2)
    starty = h//2 - (32//2)
    img_array = img_array[starty:starty+32, startx:startx+32, :]
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)  
    
    return img_array

def predict_image(img_path):
    img_array = preprocess_image(img_path)
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions)
    confidence = np.max(predictions) * 100
    return class_names[class_idx], confidence

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    
    img_path = sys.argv[1]
    label, conf = predict_image(img_path)
    print(f"Predicted: {label} ({conf:.2f}%)")
