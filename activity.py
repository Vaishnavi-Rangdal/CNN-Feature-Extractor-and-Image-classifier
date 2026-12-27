
import os
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

os.makedirs("CIFAR10_Results", exist_ok=True)

(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print("Train shape:", train_images.shape)
print("Test shape:", test_images.shape)

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(train_images[i])
    plt.xlabel(class_names[int(train_labels[i][0])])

plt.suptitle("CIFAR-10 Sample Images")
plt.tight_layout()
plt.savefig("CIFAR10_Results/sample_images.png", dpi=300)
plt.show()
plt.close()

train_images = train_images.astype('float32') / 255.0
test_images = test_images.astype('float32') / 255.0

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)

model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),

    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    datagen.flow(train_images, train_labels, batch_size=64),
    steps_per_epoch=len(train_images) // 64,
    epochs=15,
    validation_data=(test_images, test_labels),
    verbose=1
)

test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)

print("\nTest Accuracy: {:.2f}%".format(test_acc * 100))
print("Test Loss: {:.4f}".format(test_loss))

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy Graph')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss Graph')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("CIFAR10_Results/accuracy_loss_graph.png", dpi=300)
plt.show()
plt.close()

y_pred = np.argmax(model.predict(test_images, verbose=0), axis=1)
y_true = test_labels.flatten()

print("\nClassification Report:\n")
print(classification_report(
    y_true, y_pred,
    labels=list(range(10)),
    target_names=class_names,
    zero_division=0
))

cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig("CIFAR10_Results/confusion_matrix.png", dpi=300)
plt.show()
plt.close()

plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(test_images[i])

    pred = class_names[y_pred[i]]
    true = class_names[y_true[i]]
    color = 'green' if pred == true else 'red'

    plt.xlabel(f"Pred: {pred}\nTrue: {true}", color=color)

plt.suptitle("Model Predictions")
plt.tight_layout()
plt.savefig("CIFAR10_Results/predictions.png", dpi=300)
plt.show()
plt.close()

model.save("cifar10_best_cnn.keras")

print("\nModel Saved Successfully!")
print("All Figures Saved Successfully!")
