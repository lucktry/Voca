"""Use the TensorFlow 1 graph API for both training and inference."""

import tensorflow as tf

if not tf.__version__.startswith('1.'):
    tf = tf.compat.v1
    tf.disable_v2_behavior()
