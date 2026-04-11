import os
import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(num_classes: int = 5, input_shape=(224, 224, 3)) -> tf.keras.Model:
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    return model


def prepare_data(data_dir: Path, image_size=(224, 224), batch_size=16):
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'val'

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            'Training data directory structure not found.\n'
            'Create a dataset with folders: data/train/<Plastic|Organic|Metal|Paper|Glass> and data/val/<...>'
        )

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
    )
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
    )
    val_data = val_datagen.flow_from_directory(
        val_dir,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,
    )
    return train_data, val_data


def main():
    parser = argparse.ArgumentParser(description='Train waste classification model for Waste Segregation AI')
    parser.add_argument('--data_dir', type=str, default='data', help='Root folder for train and val directories')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--output', type=str, default='waste_model.keras', help='Output model filename')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f'Data directory not found: {data_dir}.\n'
            'Prepare your dataset in the format data/train/<category>/ and data/val/<category>/'
        )

    print('Preparing training data...')
    train_data, val_data = prepare_data(data_dir, batch_size=args.batch_size)

    print('Building the transfer learning model...')
    model = build_model(num_classes=len(train_data.class_indices))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ModelCheckpoint(args.output, monitor='val_loss', save_best_only=True, verbose=1),
    ]

    print('Starting training...')
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    if not Path(args.output).exists():
        model.save(args.output)
        print(f'Model saved to {args.output}')
    else:
        print(f'Model checkpoint already saved to {args.output}')

    print('Training complete. Use the saved model file in app.py for real predictions.')


if __name__ == '__main__':
    main()
