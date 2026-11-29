
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


def generate_heatmap(model, image, predicted_class):

    image = tf.convert_to_tensor(
        image, dtype=tf.float32
    )

    layers = model.layers

    last_conv_index = max(
        i for i, layer in enumerate(layers)
        if isinstance(layer, tf.keras.layers.Conv2D)
    )

    # Extract convolution features
    features = image

    for layer in layers[:last_conv_index + 1]:
        features = layer(features, training=False)

    # Explicitly watch convolution features
    with tf.GradientTape() as tape:

        tape.watch(features)

        output = features

        for layer in layers[last_conv_index + 1:]:
            output = layer(output, training=False)

        score = output[:, 0]

        if predicted_class == 0:
            score = 1.0 - score

    gradients = tape.gradient(score, features)

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradient connection failed."
        )

    weights = tf.reduce_mean(
        gradients, axis=(1, 2)
    )

    heatmap = tf.reduce_sum(
        features[0] * weights[0],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    return heatmap.numpy()


def create_overlay(model, processed, predicted_class):

    heatmap = generate_heatmap(
        model,
        processed,
        predicted_class
    )

    if not np.any(heatmap > 0):
        return None

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (64, 64)
    ).numpy().squeeze()

    image = processed[0, :, :, 0]

    fig, ax = plt.subplots(
        figsize=(6, 6),
        facecolor="#142337"
    )

    ax.imshow(image, cmap="gray")

    ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.4,
        vmin=0,
        vmax=1
    )

    ax.set_title(
        "Grad-CAM Activation Map",
        color="white",
        fontsize=14
    )

    ax.axis("off")

    fig.tight_layout()

    return fig
