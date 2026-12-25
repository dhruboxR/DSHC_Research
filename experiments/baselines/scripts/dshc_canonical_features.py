import numpy as np

def canonical_name(name):

    if name.startswith("text__"):
        return name.removeprefix("text__")

    if name == "predicted_non_conformance":
        return "predicted_non_conformance_probability"

    if name.startswith(("parent__", "child__")):

        level, suffix = name.split("__", 1)

        aliases = {
            "mean_entropy": "mean_binary_entropy",
            "maximum_entropy": "maximum_binary_entropy",
            "top2_probability_margin": "top_two_margin",
            "trainable_fraction": "trainable_label_fraction",
            "minimum_predicted_prevalence":
                "minimum_predicted_label_frequency",
            "mean_predicted_prevalence":
                "mean_predicted_label_frequency",
            "maximum_predicted_prevalence":
                "maximum_predicted_label_frequency"
        }

        return f"{level}_{aliases.get(suffix, suffix)}"

    return name


def canonicalize(frame, expected_columns):

    converted = frame.rename(columns=canonical_name).copy()

    if list(converted.columns) != list(expected_columns):
        raise ValueError("Canonical schema mismatch")

    if not converted.columns.is_unique:
        raise ValueError("Duplicate canonical columns")

    if not np.isfinite(converted.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite feature values")

    return converted
