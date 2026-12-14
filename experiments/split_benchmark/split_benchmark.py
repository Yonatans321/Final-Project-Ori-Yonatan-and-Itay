"""Train or apply a binary inverted-split classifier on pose exports."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

BASE_FEATURES = ("leg_opening_deg", "torso_vertical_direction")
KNEE_FEATURE = "minimum_knee_angle_deg"


def read_frames(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            data = json.loads(archive.read("poses.json"))
    else:
        data = json.loads(path.read_bytes())
    frames = data["frames"]
    times = [f["timestamp_s"] for f in frames]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Expected nonempty poses with strictly increasing timestamps.")
    return frames


def angle(left, right):
    lengths = np.linalg.norm(left) * np.linalg.norm(right)
    if not np.isfinite(lengths) or lengths <= 1:
        raise ValueError("Invalid joint geometry")
    return float(np.degrees(np.arccos(np.clip((left @ right) / lengths, -1, 1))))


def features_for(frame, feature_names):
    people = frame["persons"]
    if len(people) != 1:
        return None, "no_detection" if not people else "multiple_detections"
    joints = {j["name"]: j for j in people[0].get("keypoints", [])}
    names = ["L_Shoulder", "R_Shoulder", "L_Hip", "R_Hip", "L_Ankle", "R_Ankle"]
    if KNEE_FEATURE in feature_names:
        names.extend(("L_Knee", "R_Knee"))
    if any(name not in joints or not joints[name].get("inside_image") for name in names):
        return None, "missing_or_outside_joint"
    points = {name: np.array([joints[name]["x"], joints[name]["y"]]) for name in names}
    hip = (points["L_Hip"] + points["R_Hip"]) / 2
    shoulder = (points["L_Shoulder"] + points["R_Shoulder"]) / 2
    torso = shoulder - hip
    torso_length = np.linalg.norm(torso)
    try:
        if not np.isfinite(torso_length) or torso_length <= 1:
            raise ValueError("Invalid torso geometry")
        values = {
            BASE_FEATURES[0]: angle(points["L_Ankle"] - hip, points["R_Ankle"] - hip),
            BASE_FEATURES[1]: float(torso[1] / torso_length),
        }
        if KNEE_FEATURE in feature_names:
            values[KNEE_FEATURE] = min(
                angle(points[s + "_Hip"] - points[s + "_Knee"],
                      points[s + "_Ankle"] - points[s + "_Knee"])
                for s in ("L", "R")
            )
    except ValueError:
        return None, "invalid_geometry"
    return [values[name] for name in feature_names], "ok"


def read_labels(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [(float(r["start_s"]), float(r["end_s"]), int(r["label"])) for r in csv.DictReader(stream)]
    rows.sort()
    if any(not np.isfinite([a, b]).all() or not 0 <= a <= b or label not in (0, 1)
           for a, b, label in rows) or any(right[0] <= left[1] for left, right in zip(rows, rows[1:])):
        raise ValueError("Label windows must have finite, nonoverlapping bounds and binary labels.")
    return rows


def fit(frames, labels, feature_names):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    vectors, targets = [], []
    for frame in frames:
        t = frame["timestamp_s"]
        label = next((value for start, end, value in labels if start <= t <= end), None)
        if label is not None:
            vector, _ = features_for(frame, feature_names)
            if vector is not None:
                vectors.append(vector)
                targets.append(label)
    if set(targets) != {0, 1}:
        raise ValueError("Training requires usable frames in both labeled classes.")
    scaler = StandardScaler()
    model = LogisticRegression(class_weight="balanced", random_state=0).fit(scaler.fit_transform(vectors), targets)
    return {
        "features": list(feature_names),
        "feature_mean": scaler.mean_.tolist(),
        "feature_scale": scaler.scale_.tolist(),
        "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "threshold": 0.5,
        "minimum_span_s": 0.20,
        "training_counts": {str(label): targets.count(label) for label in (0, 1)},
    }


def predict(frames, model):
    names = tuple(model["features"])
    if names not in (BASE_FEATURES, (*BASE_FEATURES, KNEE_FEATURE)):
        raise ValueError("Unsupported feature list.")
    rows, intervals, start, end = [], [], None, None
    for frame in frames:
        vector, status = features_for(frame, names)
        time = frame["timestamp_s"]
        score, label = None, "unknown"
        if vector is not None:
            scaled = (np.array(vector) - model["feature_mean"]) / model["feature_scale"]
            logit = float(scaled @ model["weights"] + model["intercept"])
            score = float(1 / (1 + np.exp(-np.clip(logit, -60, 60))))
            label = "split_candidate" if score >= model["threshold"] else "other"
        if label == "split_candidate":
            if start is None:
                start = time
            end = time + frame["duration_s"]
        elif start is not None:
            intervals.append((start, end))
            start = None
        rows.append((frame["frame_index"], time, score, label, status))
    if start is not None:
        intervals.append((start, end))
    return rows, [(a, b) for a, b in intervals if b - a >= model["minimum_span_s"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path, help="poses.json or the pose notebook results ZIP")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Training CSV with start_s,end_s,label. Omit for frozen prediction.")
    parser.add_argument("--with-knees", action="store_true", help="Include minimum knee angle during training.")
    parser.add_argument("--timeline", type=Path, required=True)
    args = parser.parse_args()
    if args.with_knees and args.labels is None:
        parser.error("--with-knees requires --labels.")
    frames = read_frames(args.poses)
    if args.labels:
        names = (*BASE_FEATURES, KNEE_FEATURE) if args.with_knees else BASE_FEATURES
        model = fit(frames, read_labels(args.labels), names)
        args.model.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    else:
        model = json.loads(args.model.read_text(encoding="utf-8"))
    rows, intervals = predict(frames, model)
    with args.timeline.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame_index", "timestamp_s", "score", "state", "pose_status"))
        writer.writerows(rows)
    print(json.dumps({"frames": len(rows), "scored_frames": sum(row[2] is not None for row in rows),
                      "candidate_intervals_s": intervals, "training_counts": model.get("training_counts")}, indent=2))


if __name__ == "__main__":
    main()
