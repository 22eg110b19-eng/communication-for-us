# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import json

# Load dataset
df = pd.read_csv("landmarks.csv", header=None)

# First column = label, rest = features
X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Save labels to JSON
with open("labels.json", "w") as f:
    json.dump(list(le.classes_), f)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Build model
model = Sequential([
    Dense(128, activation="relu", input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(len(np.unique(y_encoded)), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# Train
model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

# Save model
model.save("model.h5")

print("✅ Training complete! Model saved as model.h5 and labels.json")
