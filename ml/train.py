"""Train the classifier on data.npz and export it for the website and the API.

    python ml/train.py                       # downloads ImageNet weights
    python ml/train.py mobilenet_weights.h5  # or use a local copy

Writes model/metrics.json, model/pneumonia.tflite.part1-2 (API) and saved_model/ (converted for the browser).
"""
import json, sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

SIZE = 224
keras.utils.set_random_seed(42)


def build(weights):
    base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights=weights)
    x = keras.Input((SIZE, SIZE, 1), name="xray")                # pixels 0..255, grey
    h = keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
    h = keras.layers.Concatenate()([h, h, h])
    maps = base(h, training=False)                               # keep batch-norm statistics fixed
    h = keras.layers.GlobalAveragePooling2D(name="maps")(maps)
    h = keras.layers.Dropout(0.3)(h)
    out = keras.layers.Dense(1, activation="sigmoid", name="pneumonia")(h)
    return keras.Model(x, out), base


# Small shifts, zooms and lighting changes. No mirroring: the heart belongs on one side.
augment = keras.Sequential([
    keras.layers.RandomTranslation(0.06, 0.06, fill_mode="constant"),
    keras.layers.RandomZoom(0.1, fill_mode="constant"),
    keras.layers.RandomRotation(0.02, fill_mode="constant"),
    keras.layers.RandomContrast(0.3, value_range=(0, 255)),
    keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
])


def batches(x, y, train=False):
    ds = tf.data.Dataset.from_tensor_slices((x[..., None], y.astype("float32")))
    if train:
        ds = ds.shuffle(len(x), seed=42)
    ds = ds.batch(32).map(lambda a, b: (tf.cast(a, tf.float32), b))
    if train:
        ds = ds.map(lambda a, b: (augment(a, training=True), b), tf.data.AUTOTUNE)
    return ds.prefetch(2)


def score(y, p, cut):
    tn, fp, fn, tp = confusion_matrix(y, p >= cut).ravel().tolist()
    return {"images": len(y), "auc": round(float(roc_auc_score(y, p)), 4),
            "accuracy": round((tp + tn) / len(y), 4),
            "sensitivity": round(tp / (tp + fn), 4), "specificity": round(tn / (tn + fp), 4),
            "true_pneumonia": tp, "missed_pneumonia": fn, "true_normal": tn, "false_alarm": fp}


def main(weights="imagenet"):
    d = np.load("data.npz")
    x, y, part = d["x"], d["y"], d["part"]
    sets = {w: (x[part == w], y[part == w]) for w in ("train", "val", "test")}
    train, val = batches(*sets["train"], train=True), batches(*sets["val"])
    ytr = sets["train"][1]
    weight = {0: len(ytr) / 2 / (ytr == 0).sum(), 1: len(ytr) / 2 / (ytr == 1).sum()}

    model, base = build(weights)
    auc = keras.metrics.AUC(name="auc")
    base.trainable = False
    model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=[auc])
    model.fit(train, validation_data=val, epochs=3, class_weight=weight, verbose=2)

    base.trainable = True
    for layer in base.layers[:base.layers.index(base.get_layer("block_11_expand"))]:
        layer.trainable = False
    model.compile(keras.optimizers.Adam(5e-5), "binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    model.fit(train, validation_data=val, epochs=12, class_weight=weight, verbose=2, callbacks=[
        keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=1, verbose=1),
        keras.callbacks.EarlyStopping("val_loss", patience=3, restore_best_weights=True, verbose=1)])
    model.save("pneumonia.keras")

    # The cut-off comes from the validation patients only; the test patients are looked at once.
    pv = model.predict(val, verbose=0).ravel()
    fpr, tpr, cuts = roc_curve(sets["val"][1], pv)
    cut = float(cuts[np.argmax(tpr - fpr)])
    pt = model.predict(batches(*sets["test"]), verbose=0).ravel()
    metrics = {"train_images": len(ytr), "threshold": round(cut, 4), "validation": score(sets["val"][1], pv, cut), "test": score(sets["test"][1], pt, cut)}
    Path("model").mkdir(exist_ok=True)
    Path("model/metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez("test_predictions.npz", p=pt, y=sets["test"][1], name=d["name"][part == "test"])
    print(json.dumps(metrics, indent=2))
    export(model)


def export(model):
    """One pass gives the probability and a 7x7 map of where the evidence was (class activation map)."""
    w, b = model.get_layer("pneumonia").get_weights()
    feats = keras.Model(model.input, model.get_layer("maps").input)

    @tf.function(input_signature=[tf.TensorSpec((1, SIZE, SIZE, 1), tf.float32, name="xray")])
    def run(xray):
        evidence = tf.tensordot(feats(xray, training=False), w[:, 0], 1) + b[0]
        return {"probability": tf.sigmoid(tf.reduce_mean(evidence)), "evidence": evidence[0]}

    holder = tf.Module(); holder.feats = feats; holder.run = run
    tf.saved_model.save(holder, "saved_model", signatures=run)
    conv = tf.lite.TFLiteConverter.from_concrete_functions(
        [convert_variables_to_constants_v2(run.get_concrete_function())])   # without this the weights are left out
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]              # 8-bit weights moved some scores by 0.27; 16-bit by 0.02 at most
    data = conv.convert()
    half = len(data) // 2                                        # two parts: small enough to upload through a browser
    Path("model/pneumonia.tflite.part1").write_bytes(data[:half])
    Path("model/pneumonia.tflite.part2").write_bytes(data[half:])


if __name__ == "__main__":
    main(*sys.argv[1:])
