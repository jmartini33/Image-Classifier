# utils/data_loader.py
import tensorflow as tf
import numpy as np
import os

def load_dataset(data_dir, image_size=(64, 64), batch_size=32):
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')

    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='int',
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True
    )

    test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir,
        labels='inferred',
        label_mode='int',
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False
    )

    class_names = train_dataset.class_names

    def process_image(image, label):
        image = tf.image.convert_image_dtype(image, tf.float32) / 255.0
        return image, label

    train_dataset = train_dataset.map(process_image)
    test_dataset = test_dataset.map(process_image)

    train_images, train_labels = zip(*[(img.numpy(), lbl.numpy()) for img, lbl in train_dataset.unbatch()])
    test_images, test_labels = zip(*[(img.numpy(), lbl.numpy()) for img, lbl in test_dataset.unbatch()])

    train_images = np.array(train_images)
    train_labels = np.array(train_labels).reshape(1, -1)
    test_images = np.array(test_images)
    test_labels = np.array(test_labels).reshape(1, -1)

    train_images = train_images.reshape(train_images.shape[0], -1).T
    test_images = test_images.reshape(test_images.shape[0], -1).T

    return train_images, train_labels, test_images, test_labels, class_names, train_images.shape[0], image_size[0], test_images.shape[0]

if __name__ == "__main__":
    data_dir = '../dataset'  # Path to your dataset directory
    train_images, train_labels, test_images, test_labels, class_names, num_features, num_px, _ = load_dataset(data_dir)
    print(f"Classes: {class_names}")
    print(f"Train images shape: {train_images.shape}")
    print(f"Train labels shape: {train_labels.shape}")
    print(f"Test images shape: {test_images.shape}")
    print(f"Test labels shape: {test_labels.shape}")
