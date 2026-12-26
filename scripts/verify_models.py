"""Recheck the archived test accuracies locally, without changing any artifacts."""
import numpy as np
import tensorflow as tf

from src.config import CUSTOM_CNN_EYE_PATH, MOBILENETV2_EYE_PATH, YAWN_CNN_PATH
from src.dataset_loader import (
    build_eye_tf_dataset, make_leakage_free_mrl_splits, make_yawn_splits,
    scan_mrl_dataset, scan_yawn_dataset,
)
from src.evaluation import load_evaluation_results
from src.face_detection import FaceDetector
from src.train import _load_face_cropped_yawn_arrays


def verify(path, batches, expected, label):
    model = tf.keras.models.load_model(path, compile=False)
    predict = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    correct = total = 0
    for x, y in batches:
        pred = predict(x).numpy().ravel() >= 0.5
        correct += int(np.sum(pred == np.asarray(y).ravel()))
        total += len(pred)
    accuracy = correct / total
    print(f"{label}: {correct}/{total} = {accuracy:.5f}, saved {expected['accuracy']:.5f}", flush=True)
    return total == expected["num_samples"] and round(accuracy, 5) == expected["accuracy"]


def main():
    results = load_evaluation_results()
    mrl, rgb = scan_mrl_dataset(), scan_yawn_dataset()
    print("Images:", mrl["total_images"], rgb["total_images"], flush=True)
    splits = make_leakage_free_mrl_splits(mrl["records"])
    groups = [set(s[2]) for s in splits.values()]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("Overlapping MRL subjects")
    print("Disjoint MRL groups:", *map(len, groups), flush=True)
    paths, labels, _ = splits["test"]
    eye_paths, eye_labels, _ = zip(*rgb["eye_records"])
    checks = []
    for path in (MOBILENETV2_EYE_PATH, CUSTOM_CNN_EYE_PATH):
        metrics = results[path.stem]
        for label, x, y, expected in (
            ("MRL", paths, labels, metrics),
            ("RGB", list(eye_paths), list(eye_labels), metrics["cross_domain_rgb"]),
        ):
            data = build_eye_tf_dataset(x, y, max_samples=expected["num_samples"], cache=False)
            checks.append(verify(path, data, expected, f"{path.stem} {label}"))
    detector = FaceDetector(auto_download=False)
    try:
        x, y = _load_face_cropped_yawn_arrays(*make_yawn_splits(rgb["yawn_records"])["test"], detector)
    finally:
        detector.close()
    checks.append(verify(YAWN_CNN_PATH, tf.data.Dataset.from_tensor_slices((x, y)).batch(32),
                         results["yawn_cnn"], "Yawn CNN"))
    if not all(checks):
        raise SystemExit("Results differ. Check dataset order, splits, models and preprocessing.")


if __name__ == "__main__":
    main()
