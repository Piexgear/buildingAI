import numpy as np
import cv2
from tensorflow import keras
import os

def predict_image(image_path, model, class_names=['cats', 'dogs']):
    try:
        # Ladda och förbered bilden
        img = cv2.imread(image_path)
        if img is None:
            print(f"Kunde inte ladda bilden: {image_path}")
            return None
            
        # Ändra storlek till 224x224 (samma som vid träning)
        img = cv2.resize(img, (224, 224))
        img = img.astype('float32') / 255.0  # Normalisera pixelvärden
        img = np.expand_dims(img, axis=0)    # Lägg till batch-dimension
        
        # Gör förutsägelse
        predictions = model.predict(img)
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        
        return predicted_class, confidence
    except Exception as e:
        print(f"Fel vid förutsägelse: {e}")
        return None

# Ladda modellen
print("Laddar modellen...")
model = keras.models.load_model("cat_dog_classifier.h5")

# Testa med en bild
print("Testar modellen...")

# Ändra den här sökvägen till en bild du vill testa:
# test_image_path = "image1.jpg"  # Byt ut detta till din bilds sökväg

# Om du vill testa flera bilder:
test_images = [
    "image1.jpg",
    "image2.jpg",
]

class_names = ['cats', 'dogs']

for image_path in test_images:
    if os.path.exists(image_path):
        result = predict_image(image_path, model, class_names)
        if result:
            predicted_class, confidence = result
            print(f"\nBild: {os.path.basename(image_path)}")
            print(f"Förutsägelse: {class_names[predicted_class]}")
            print(f"Konfidens: {confidence:.2f}")
    else:
        print(f"Bilden hittades inte: {image_path}")

print("\nTest avslutat!")
