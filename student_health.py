import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

base = os.path.dirname(__file__)
file_path = os.path.join(base, 'student_depression_dataset.csv')

df = pd.read_csv(file_path)

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'Depression' in categorical_cols:
    categorical_cols.remove('Depression')  

le = LabelEncoder()
for col in categorical_cols:
    if df[col].nunique() <= 2: 
        df[col] = le.fit_transform(df[col])
    else: 
        df = pd.get_dummies(df, columns=[col], drop_first=True)

if df['Depression'].dtype == 'object':
    df['Depression'] = le.fit_transform(df['Depression'])

X = df.drop(columns=['Depression'])
y = df['Depression']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')  
])


model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {accuracy*100:.2f}%")

plt.figure(figsize=(12,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Training History')
plt.xlabel('Epochs')
plt.ylabel('Accuracy / Loss')
plt.legend()
plt.show()


model.save(r'student_depression_model.h5')
print("Model saved successfully!")