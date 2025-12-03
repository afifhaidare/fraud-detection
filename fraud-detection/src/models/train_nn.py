"""Train a simple neural network using Keras (stub)."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from src.data.cleaning import basic_cleaning
from src.data.feature_engineering import feature_pipeline

def train_nn(data_path: str, target='is_fraud'):
    df = pd.read_csv(data_path)
    df = basic_cleaning(df)
    df = feature_pipeline(df)
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=20, batch_size=1024, validation_split=0.1, callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])
    model.save('models/neural_network.h5')
    return model
