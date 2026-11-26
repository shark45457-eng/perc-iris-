import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


iris = load_iris()
X = iris.data
y = iris.target
print("Kształt X:", X.shape)
print("Kształt y:", y.shape)
print("Nazwy klas:", iris.target_names)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)
print("Liczba próbek treningowych:", X_train.shape[0])
print("Liczba próbek walidacyjnych:", X_val.shape[0])
print("Liczba próbek testowych:", X_test.shape[0])


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


model = Sequential([
    Dense(16, activation='relu', input_shape=(4,)),
    Dense(3, activation='softmax')
])
model.summary()


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=16,
    validation_data=(X_val_scaled, y_val),
    verbose=1
)


plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Train loss')
plt.plot(history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoka'); plt.ylabel('Loss')
plt.title('Funkcja straty'); plt.legend(); plt.grid(True)
plt.show()


plt.figure(figsize=(7, 4))
plt.plot(history.history['accuracy'], label='Train accuracy')
plt.plot(history.history['val_accuracy'], label='Validation accuracy')
plt.xlabel('Epoka'); plt.ylabel('Accuracy')
plt.title('Dokładność klasyfikacji'); plt.legend(); plt.grid(True)
plt.show()


test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")


y_pred = np.argmax(model.predict(X_test_scaled), axis=1)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))