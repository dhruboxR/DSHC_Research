import numpy as np
import pandas as pd


THRESHOLD = 0.5


def binary_entropy(p):

    p = np.asarray(p, dtype=float)

    if not np.isfinite(p).all():
        raise ValueError("Nonfinite probabilities.")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probabilities.")

    result = np.zeros_like(p)

    interior = (p > 0) & (p < 1)
    q = p[interior]

    result[interior] = -(
        q * np.log2(q)
        + (1 - q) * np.log2(1 - q)
    )

    return result


def uncertainty_summary(p, mask):

    active = p[mask]

    output = {
        "maximum_probability": 0.0,
        "mean_confidence": 0.0,
        "minimum_confidence": 0.0,
        "mean_entropy": 0.0,
        "maximum_entropy": 0.0,
        "mean_boundary_distance": 0.0,
        "minimum_boundary_distance": 0.0,
        "top2_probability_margin": 0.0,
        "trainable_fraction": float(mask.mean())
    }

    if active.size == 0:
        return output

    confidence = np.maximum(active, 1 - active)

    entropy = binary_entropy(active)

    distance = np.abs(active - THRESHOLD)

    ordered = np.sort(active)

    margin = (
        ordered[-1] - ordered[-2]
        if len(ordered) >= 2 else 0.0
    )

    output.update({
        "maximum_probability": float(active.max()),
        "mean_confidence": float(confidence.mean()),
        "minimum_confidence": float(confidence.min()),
        "mean_entropy": float(entropy.mean()),
        "maximum_entropy": float(entropy.max()),
        "mean_boundary_distance": float(distance.mean()),
        "minimum_boundary_distance": float(distance.min()),
        "top2_probability_margin": float(margin)
    })

    return output


def prediction_structure(p, prevalence):

    predicted = p >= THRESHOLD

    selected = prevalence[predicted]

    return {
        "predicted_cardinality": int(predicted.sum()),

        "empty_prediction": int(not predicted.any()),

        "minimum_predicted_prevalence": (
            float(selected.min())
            if len(selected) else 0.0
        ),

        "mean_predicted_prevalence": (
            float(selected.mean())
            if len(selected) else 0.0
        ),

        "maximum_predicted_prevalence": (
            float(selected.max())
            if len(selected) else 0.0
        )
    }


def build_features(
    probabilities,
    trainable,
    prevalence,
    linguistic,
    defect_probability,
    target_names,
    linguistic_names,
    parent_count=9
):

    p = np.asarray(probabilities, dtype=float)
    m = np.asarray(trainable)
    v = np.asarray(prevalence, dtype=float)
    x = np.asarray(linguistic, dtype=float)
    d = np.asarray(defect_probability, dtype=float)

    n = p.shape[0]

    if p.shape != (n, 49):
        raise ValueError("Invalid classification dimensions.")

    if m.shape != p.shape or v.shape != p.shape:
        raise ValueError("Invalid support dimensions.")

    if x.shape != (n, 29) or d.shape != (n,):
        raise ValueError("Invalid auxiliary dimensions.")

    if len(target_names) != 49:
        raise ValueError("Invalid target names.")

    if len(linguistic_names) != 29:
        raise ValueError("Invalid linguistic feature names.")

    if not np.isin(m, [0, 1]).all():
        raise ValueError("Nonbinary support mask.")

    m = m.astype(bool)

    for values in [p, v, d]:

        if (
            not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
        ):
            raise ValueError("Invalid probability values.")

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite linguistic features.")

    expected_mask = (v > 0) & (v < 1)

    if not np.array_equal(m, expected_mask):
        raise ValueError("Training-support mask mismatch.")

    if not np.allclose(p[~m], v[~m]):
        raise ValueError("Constant-target fallback mismatch.")

    e01_rows = []
    structure_rows = []

    for i in range(n):

        uncertainty = {}
        structure = {}

        for level, indices in [
            ("parent", slice(0, parent_count)),
            ("child", slice(parent_count, 49))
        ]:

            summary = uncertainty_summary(
                p[i, indices],
                m[i, indices]
            )

            controls = prediction_structure(
                p[i, indices],
                v[i, indices]
            )

            uncertainty.update({
                f"{level}__{key}": value
                for key, value in summary.items()
            })

            structure.update({
                f"{level}__{key}": value
                for key, value in controls.items()
            })

        e01_rows.append(uncertainty)
        structure_rows.append(structure)

    raw_probabilities = pd.DataFrame(
        p,
        columns=[f"prob__{t}" for t in target_names]
    )

    masks = pd.DataFrame(
        m.astype(int),
        columns=[f"trainable__{t}" for t in target_names]
    )

    uncertainty = pd.DataFrame(e01_rows)
    structure = pd.DataFrame(structure_rows)

    linguistic_frame = pd.DataFrame(
        x,
        columns=[f"text__{f}" for f in linguistic_names]
    )

    defect = pd.DataFrame({
        "predicted_non_conformance": d
    })

    e00 = uncertainty[["child__mean_entropy"]].copy()

    e01 = pd.concat(
        [raw_probabilities, masks, uncertainty],
        axis=1
    )

    e02 = pd.concat([e01, structure], axis=1)

    e03 = pd.concat([e02, linguistic_frame], axis=1)

    e04 = pd.concat([e03, defect], axis=1)

    return {
        "E00": e00,
        "E01": e01,
        "E02": e02,
        "E03": e03,
        "E04": e04
    }
