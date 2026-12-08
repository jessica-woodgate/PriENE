"""
TensorFlow frees the eager tensors a run makes. TensorFlow 2.16.2 never freed an eager tensor's Python object (168 bytes, about two per
eager op; its data was freed), so a harvest training run, which makes about 10 a learning step, grew by about 1 MB an episode, and every
harvest sweep run on Isambard 3 ran out of its 4 GB at about episode 4,000 (8 Dec 2026). environment.yml pins 2.18.1, which frees them.
"""
import gc
import tracemalloc

import numpy as np
import tensorflow as tf

TENSORS = 20000


def test_eager_tensors_made_and_dropped_leave_no_memory_behind():
    states = np.random.default_rng(0).random((64, 10)).astype("float32")
    #TensorFlow's own first-use allocations, before measuring
    tf.constant(states)
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for _ in range(TENSORS):
            tf.constant(states)
        gc.collect()
        left = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    #2.16.2 leaves two objects a tf.constant (6.7 MB here); a TensorFlow that frees them leaves next to nothing
    assert left < 1_000_000, f"{TENSORS} eager tensors made and dropped left {left / 1e6:.1f} MB allocated (tensorflow {tf.__version__})"
