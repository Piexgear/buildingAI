import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
import os
from sklearn.model_selection import train_test_split

def load_data(data_dir):
    """
    Ladda bilder och deras etiketter från mappstruktur
    """
    images = []
    labels = []
    label_to_index = {}  # För att mappa klassnamn till siffror
    index = 0
    
    # Iterate through each class folder
    for class_name in os.listdir(data_dir):
        # Construct the full path to the class folder
        folder_path = os.path.join(data_dir, class_name)
        
        # Check if the path is a directory (i.e., a class folder)
        if os.path.isdir(folder_path):
            # Add class to label mapping if not exists
            if class_name not in label_to_index:
                label_to_index[class_name] = index
                index += 1
            
            # Load all images from this class folder
            for img_name in os.listdir(folder_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(folder_path, img_name)
                    
                    # Load the image
                    img = cv2.imread(img_path)
                    
                    # Check if image was loaded successfully
                    if img is not None:
                        # Resize the image to a fixed size (e.g., 224x224)
                        img = cv2.resize(img, (224, 224))
                        
                        # Append the image and its corresponding label to the lists
                        images.append(img)
                        labels.append(label_to_index[class_name])  # Use numeric label
    
    # Convert lists to numpy arrays and return
    return np.array(images), np.array(labels)

def create_model(num_classes):
    """
    Skapa en CNN-modell med antal klasser
    """
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),  # Lägg till dropout för att minska overfitting
        layers.Dense(256, activation='relu'),
        layers.Dense(num_classes, activation='softmax')  # Anpassa efter antal klasser
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def predict_image(image_path, model, class_names=['cats', 'dogs']):
    try:
        # Load and preprocess image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Could not load image: {image_path}")
            return None
            
        img = cv2.resize(img, (224, 224))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Make prediction
        predictions = model.predict(img)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        return predicted_class, confidence
    except Exception as e:
        print(f"Error predicting image: {e}")
        return None

# Huvudprogram
if __name__ == "__main__":
    print("Loading dataset...")
    
    # Ladda dataset
    data_dir = "dataset"
    x, y = load_data(data_dir)
    
    print(f"Dataset loaded!")
    print(f"Number of images: {len(x)}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Classes: {np.unique(y)}")
    
    # Skapa klassnamn
    class_names = ['cats', 'dogs']
    
    # Dela upp data
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Skapa och träna modellen
    print("Creating and training model...")
    model = create_model(len(np.unique(y)))
    
    # Träna modellen (detta kan ta ett tag)
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=8,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # Testa modellen
    print("\nTesting the model...")
    
    # Testa med en kattbild (förutsatt du har en)
    try:
        test_cat = os.path.join("dataset", "cats", os.listdir("dataset/cats")[0])
        result = predict_image(test_cat, model, class_names)
        if result:
            predicted_class, confidence = result
            print(f"Test image: {test_cat}")
            print(f"Prediction: {class_names[predicted_class]}")
            print(f"Confidence: {confidence:.2f}")
    except:
        print("No cat images found in dataset")
    
    # Testa med en hundbild (förutsatt du har en)
    try:
        test_dog = os.path.join("dataset", "dogs", os.listdir("dataset/dogs")[0])
        result = predict_image(test_dog, model, class_names)
        if result:
            predicted_class, confidence = result
            print(f"Test image: {test_dog}")
            print(f"Prediction: {class_names[predicted_class]}")
            print(f"Confidence: {confidence:.2f}")
    except:
        print("No dog images found in dataset")
    
    # Spara modellen
    model.save("cat_dog_classifier.h5")
    print("\nModel saved as 'cat_dog_classifier.h5'")
    
    print("\nTesting completed!")
