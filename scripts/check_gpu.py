"""Check the WSL TensorFlow installation with a VOCA-sized convolution."""

import numpy as np
import tensorflow as tf


def main():
    print("TensorFlow", tf.__version__, "NumPy", np.__version__)
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('TensorFlow cannot see a GPU. Source scripts/activate_voca.sh first.')
    tf.config.experimental.set_memory_growth(gpus[0], True)
    print(tf.config.experimental.get_device_details(gpus[0]))
    tf.config.set_soft_device_placement(False)
    tf.random.set_seed(42)
    with tf.device('/GPU:0'):
        audio = tf.random.normal([16, 16, 1, 29])
        kernel = tf.Variable(tf.random.normal([3, 1, 29, 32]))
        with tf.GradientTape() as tape:
            output = tf.nn.conv2d(audio, kernel, strides=[1, 2, 1, 1], padding='SAME')
            loss = tf.reduce_mean(tf.square(output))
        gradient = tape.gradient(loss, kernel)
    if any('GPU:0' not in t.device for t in (output, gradient)):
        raise RuntimeError('Convolution or backpropagation ran on CPU')
    if not np.isfinite(gradient.numpy()).all() or not np.isfinite(loss.numpy()):
        raise ValueError('Non-finite gradient or loss')
    print('PASS: GPU convolution', output.shape, 'gradient', gradient.shape)


if __name__ == '__main__':
    main()
