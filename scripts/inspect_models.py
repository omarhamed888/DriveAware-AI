"""Print the layers of the saved classifiers without training or downloading weights."""
import argparse
import os
from math import prod

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from src.config import CUSTOM_CNN_EYE_PATH, MOBILENETV2_EYE_PATH, YAWN_CNN_PATH

WEIGHTS = {"custom": CUSTOM_CNN_EYE_PATH, "mobile": MOBILENETV2_EYE_PATH, "yawn": YAWN_CNN_PATH}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[*WEIGHTS, "all"], nargs="?", default="all")
    parser.add_argument("--layers", action="store_true", help="Expand nested blocks, shapes and trainability.")
    args = parser.parse_args()
    import tensorflow as tf

    for name, path in WEIGHTS.items():
        if args.name not in (name, "all"):
            continue
        model = tf.keras.models.load_model(path, compile=False)
        trainable = sum(prod(w.shape) for w in model.trainable_weights)
        print(f"\n{path.name} | {model.name} | {model.input_shape} -> {model.output_shape}")
        print(f"Parameters {model.count_params():,} | trainable at save time {trainable:,}")
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name:
                print(f"Backbone {layer.name} | {layer.output_shape} | {len(layer.layers)} layers")
                tuned = [part.name for part in layer.layers if part.trainable_weights]
                print("Tuned layers:", ", ".join(tuned))
        if args.layers:
            print(f"{'Layer':<33} {'Operation':<24} {'Output':<22} {'Params':>10}  Update")
            print_layers(model)


def print_layers(model, prefix=""):
    """Use plain text so long model summaries also work in a Windows terminal."""
    for layer in model.layers:
        trainable = "yes" if layer.trainable_weights else "-"
        name = prefix + layer.name
        shape = str(tuple(layer.output.shape))
        print(f"{name:<33} {type(layer).__name__:<24} {shape:<22} {layer.count_params():>10,}  {trainable}")
        if hasattr(layer, "layers"):
            print_layers(layer, prefix + "  ")


if __name__ == "__main__":
    main()
