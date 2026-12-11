"""DualTalk naming and FLAME motion layout shared by inference and evaluation."""

import numpy as np


def partner_name(name):
    for current, other in (("speaker1", "speaker2"), ("speaker2", "speaker1")):
        if name.endswith(current):
            return name[:-len(current)] + other
    raise ValueError("Expected a name ending in speaker1 or speaker2: " + name)


def load_motion(path):
    with np.load(path, allow_pickle=False) as values:
        expression = values["exp"]
        pose = values["pose"]
    if expression.ndim != 2 or expression.shape[1] != 50:
        raise ValueError("Expected exp with shape [T, 50] in " + str(path))
    if pose.ndim != 2 or pose.shape != (len(expression), 6):
        raise ValueError("Expected pose with shape [T, 6] in " + str(path))
    motion = np.concatenate((expression, pose[:, 3:6], pose[:, :3]), axis=1)
    if not np.isfinite(motion).all():
        raise ValueError("Non-finite motion values in " + str(path))
    return motion
