import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, models, applications

DATA_PATH = 'Lab4\\data\\classes\\DS_Lab4'
IMG_SIZE = (64, 64)
BATCH_SIZE = 64
EPOCHS = 10 
NUM_CLASSES = 6

MODELS_CONFIG = {

    'ResNet50V2_6': applications.ResNet50V2,
}

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    validation_split=0.1,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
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

for model_name, model_func in MODELS_CONFIG.items():
    print(f"Training {model_name}...")

    base_model = model_func(
        include_top=False,
        weights='imagenet',
        input_shape=IMG_SIZE + (3,)
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = layers.Rescaling(1./255)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs, name=model_name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    log_file = f"{model_name}_metrics.csv"
    csv_logger = tf.keras.callbacks.CSVLogger(log_file, separator=',', append=False)

    model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        callbacks=[csv_logger]
    )

    model.save(f"{model_name}_trained.keras")

    y_pred_list = []
    y_true_list = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_pred_list.extend(np.argmax(preds, axis=1))
        y_true_list.extend(np.argmax(labels.numpy(), axis=1))

    cm = confusion_matrix(y_true_list, y_pred_list)
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(f"{model_name}_confusion_matrix.csv", index=False, header=False)

    print(f"Finished {model_name}.")