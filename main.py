# main.py
import tensorflow as tf
from src.model import create_cnn_model, get_callbacks
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def main():
    # Load CIFAR-10
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    print("Train data:", x_train.shape, y_train.shape)
    print("Test data:", x_test.shape, y_test.shape)

    # Build CNN
    model = create_cnn_model()
    model.summary()

    # Train CNN
    history = model.fit(
        x_train, y_train,
        epochs=50,
        batch_size=64,
        validation_data=(x_test, y_test),
        callbacks=get_callbacks()
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"\n✅ Test Accuracy: {test_acc:.4f}")
    print(f"✅ Test Loss: {test_loss:.4f}")

    # Save model
    model.save("cifar10_cnn_model.h5")
    print("Model saved as cifar10_cnn_model.h5")

    # Accuracy & Loss plots
    plt.figure(figsize=(8,5))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

    plt.figure(figsize=(8,5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

    # Confusion matrix
    y_pred = np.argmax(model.predict(x_test), axis=1)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=['airplane','automobile','bird','cat','deer',
                                                  'dog','frog','horse','ship','truck'])
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.show()

    # Misclassified images
    misclassified_idx = np.where(y_pred != y_test.flatten())[0]
    plt.figure(figsize=(10,10))
    for i, idx in enumerate(misclassified_idx[:25]):
        plt.subplot(5,5,i+1)
        plt.imshow(x_test[idx])
        plt.title(f"True: {y_test[idx][0]}, Pred: {y_pred[idx]}")
        plt.axis('off')
    plt.suptitle("Some Misclassified Images")
    plt.show()

if __name__ == "__main__":
    main()
