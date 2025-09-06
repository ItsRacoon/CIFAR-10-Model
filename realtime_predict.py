import cv2
import numpy as np
from tensorflow.keras.models import load_model

# CIFAR-10 classes
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Load your trained model
model = load_model("cifar10_cnn_model.h5")

def preprocess_frame(frame):
    # Resize to 32x32 (CIFAR-10 size)
    img = cv2.resize(frame, (32, 32))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Start webcam
cap = cv2.VideoCapture(0)

print("🎥 Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img_array = preprocess_frame(frame)

    # Predict
    predictions = model.predict(img_array, verbose=0)
    class_idx = np.argmax(predictions)
    confidence = np.max(predictions) * 100
    label = f"{class_names[class_idx]} ({confidence:.1f}%)"

    # Show label on frame
    cv2.putText(frame, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display video
    cv2.imshow("Real-time CIFAR-10 Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
