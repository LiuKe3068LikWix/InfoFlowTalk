"""Clip-averaged FD, P-FD, MSE, SID, and rPCC in the original evaluation convention."""

from pathlib import Path
import json

import numpy as np
from scipy import linalg
from sklearn.cluster import KMeans
from tqdm import tqdm

from .motion import load_motion, partner_name


COMPONENTS = {"EXP": slice(0, 50), "JAW": slice(50, 53), "POSE": slice(53, 56)}
SCALES = {
    "FD": (1.0, 1000.0, 100.0), "P-FD": (1.0, 1000.0, 100.0),
    "MSE": (10.0, 1000.0, 100.0), "SID": (1.0, 1.0, 1.0),
    "rPCC": (100.0, 10.0, 10.0),
}


def frechet_distance(first, second):
    mu1, mu2 = np.mean(first, axis=0), np.mean(second, axis=0)
    cov1, cov2 = np.atleast_2d(np.cov(first, rowvar=False)), np.atleast_2d(np.cov(second, rowvar=False))
    covariance_mean, _ = linalg.sqrtm(cov1.dot(cov2), disp=False)
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(cov1.shape[0]) * 1e-6
        covariance_mean = linalg.sqrtm((cov1 + offset).dot(cov2 + offset))
    if np.iscomplexobj(covariance_mean):
        if not np.allclose(np.diagonal(covariance_mean).imag, 0, atol=1e-3):
            raise ValueError("Non-negligible imaginary part in Frechet distance")
        covariance_mean = covariance_mean.real
    difference = mu1 - mu2
    return float(difference.dot(difference) + np.trace(cov1) + np.trace(cov2)
                 - 2 * np.trace(covariance_mean))


def sid(prediction, target, clusters):
    # Preserve the original script's call order: fit prediction, assign GT.
    model = KMeans(n_clusters=clusters, random_state=0, n_init="auto").fit(prediction)
    # sklearn requires the query and fitted centers to have the same dtype.
    labels = model.predict(np.asarray(target, dtype=model.cluster_centers_.dtype))
    frequency = np.bincount(labels, minlength=clusters).astype(np.float64)
    frequency /= frequency.sum()
    entropy = 0
    for probability in frequency:
        entropy += probability * np.log2(probability + 1e-6)
    return float(-entropy)


def correlation(first, second):
    value = np.corrcoef(first.reshape(-1), second.reshape(-1))[0, 1]
    if not np.isfinite(value):
        raise ValueError("rPCC is undefined for constant/non-finite motion")
    return float(value)


def evaluate(prediction_dir, data_dir, names=None):
    prediction_dir, data_dir = Path(prediction_dir), Path(data_dir)
    if names is None:
        names = [path.stem for path in sorted(prediction_dir.glob("*.npy"))]
    if not names:
        raise ValueError("No predictions to evaluate in " + str(prediction_dir))
    per_clip = []
    for name in tqdm(names, desc="Evaluating"):
        prediction = np.load(prediction_dir / (name + ".npy"), allow_pickle=False)
        if prediction.ndim != 2 or prediction.shape[1] != 56 or not np.isfinite(prediction).all():
            raise ValueError("Expected finite [T, 56] prediction: " + name)
        target = load_motion(data_dir / (name + ".npz"))
        partner = load_motion(data_dir / (partner_name(name) + ".npz"))
        frames = min(len(prediction), len(target), len(partner))
        if frames < 40:
            raise ValueError("SID requires at least 40 frames: " + name)
        prediction, target, partner = prediction[:frames], target[:frames], partner[:frames]
        values = {metric: {} for metric in SCALES}
        for component, columns in COMPONENTS.items():
            predicted, expected, observed = prediction[:, columns], target[:, columns], partner[:, columns]
            values["FD"][component] = frechet_distance(predicted, expected)
            values["P-FD"][component] = frechet_distance(
                np.concatenate((observed, expected), axis=1),
                np.concatenate((observed, predicted), axis=1))
            values["MSE"][component] = np.mean((predicted - expected) ** 2)
            values["SID"][component] = sid(predicted, expected, 40 if component == "EXP" else 10)
            values["rPCC"][component] = abs(correlation(expected, observed) - correlation(predicted, observed))
        per_clip.append({"name": name, "frames": frames, "metrics": values})
    raw = {
        metric: {component: float(np.mean([row["metrics"][metric][component] for row in per_clip]))
                 for component in COMPONENTS}
        for metric in SCALES
    }
    scaled = {
        metric: {component: raw[metric][component] * SCALES[metric][index]
                 for index, component in enumerate(COMPONENTS)}
        for metric in SCALES
    }
    serializable_clips = [
        {"name": row["name"], "frames": row["frames"], "metrics": {
            metric: {component: float(value) for component, value in values.items()}
            for metric, values in row["metrics"].items()}}
        for row in per_clip
    ]
    report = {"num_targets": len(per_clip), "raw": raw, "scaled": scaled, "per_clip": serializable_clips}
    with (prediction_dir / "metrics.json").open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("Metric          EXP          JAW         POSE (scaled units)")
    for metric, values in scaled.items():
        print("{:<8} {:12.6f} {:12.6f} {:12.6f}".format(metric, *values.values()))
    print("Evaluated {} target sequences. Saved metrics.json.".format(len(per_clip)))
    return report
