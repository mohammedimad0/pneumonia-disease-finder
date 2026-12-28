"""Convert saved_model/ for TensorFlow.js:  python ml/to_browser.py

tensorflowjs still asks for old packages, so install it apart from the rest:
    pip install --no-deps tensorflowjs tensorflow-hub tf_keras && pip install "setuptools<81"
"""
import sys
from unittest.mock import MagicMock

for name in ("tensorflow_decision_forests", "jax", "jax.experimental", "flax"):   # imported by tensorflowjs, not needed here
    sys.modules[name] = MagicMock()
from tensorflowjs.converters import tf_saved_model_conversion_v2 as tfjs

tfjs.convert_tf_saved_model("saved_model", "docs/model", quantization_dtype_map={"float16": "*"},
                            weight_shard_size_bytes=2 * 1024 * 1024)
