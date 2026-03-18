import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

CLASSES = ['Bushes', 'Landing', 'Non-Vegetation Field', 'Summer Forrest', 'Water River']

def classify_image_with_threshold(model_input, image_path, threshold=0.6):
    img = image.load_img(image_path, target_size=(64, 64))
    img_array = image.img_to_array(img)

    img_batch = np.expand_dims(img_array, axis=0)

    if isinstance(model_input, str):
        model = tf.keras.models.load_model(model_input)
    else:
        model = model_input

    predictions = model.predict(img_batch, verbose=0)
    probs = predictions[0] 

    probs_dict = {
        class_name: float(round(prob, 4)) 
        for class_name, prob in zip(CLASSES, probs)
    }

    max_prob = np.max(probs)
    predicted_index = np.argmax(probs)
    
    if max_prob < threshold:
        final_class = "Anthropogenic object"
    else:
        final_class = CLASSES[predicted_index]

    return final_class, probs_dict


model_path = "Lab4\\models\\ResNet50V2_trained.keras"
img_path = "output_tiles_64x64\\tile_0_704.png"

result_class, result_probs = classify_image_with_threshold(model_path, img_path, threshold=0.95)

print(f"Результат: {result_class}")
print(f"Ймовірності: {result_probs}")