import os
import tensorflow as tf
from tensorflow.keras import layers, models

OLD_MODEL_PATH = 'C:\\University\\4_course\\1_semester\\ML\\Lab4\\models\\ResNet50V2_trained.keras' 
NEW_DATA_PATH = 'Lab4\\data\\classes\\DS_Lab4'
NEW_MODEL_PATH = 'C:\\University\\4_course\\1_semester\\ML\\Lab4\\models\\ResNet50V2_trained_on_6.keras'

IMG_SIZE = (64, 64)
BATCH_SIZE = 64
EPOCHS = 10
NEW_NUM_CLASSES = 6 

train_ds = tf.keras.utils.image_dataset_from_directory(
    NEW_DATA_PATH,
    validation_split=0.1,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    NEW_DATA_PATH,
    validation_split=0.1,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

autotune = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
val_ds = val_ds.cache().prefetch(buffer_size=autotune)

print(f"Loading old model from {OLD_MODEL_PATH}...")
old_model = tf.keras.models.load_model(OLD_MODEL_PATH)

base_output = old_model.layers[-2].output

new_output = layers.Dense(NEW_NUM_CLASSES, activation='softmax', name='predictions_6_classes')(base_output)

new_model = models.Model(inputs=old_model.input, outputs=new_output)

for layer in new_model.layers[:-1]:
    layer.trainable = False

new_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

new_model.fit(train_ds, validation_data=val_ds, epochs=3)

new_model.save(NEW_MODEL_PATH)
print(f"New model saved to {NEW_MODEL_PATH}")