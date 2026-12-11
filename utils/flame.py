"""FLAME 2020 mesh conversion used by the project visualization pipeline.

The model asset is NOT distributed here. Obtain it from the official FLAME
website under its applicable license. Loading its legacy pickle is safe only
for a trusted, author-provided model file. The Chumpy compatibility shim below
does not make pickle loading safe for arbitrary files.
"""

import pickle

import numpy as np
import torch
from scipy.signal import savgol_filter


class ChumpyArrayCompat:
    """Read the plain legacy chumpy.Ch arrays stored in FLAME 2020."""

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __array__(self, dtype=None):
        return np.asarray(self.x, dtype=dtype)


class FlameModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "chumpy.ch" and name == "Ch":
            return ChumpyArrayCompat
        return super().find_class(module, name)


def as_numpy(value, dtype=np.float32):
    if hasattr(value, "todense"):
        value = value.todense()
    return np.asarray(value, dtype=dtype)


def model_value(model, name):
    return model[name] if isinstance(model, dict) else getattr(model, name)


def axis_angle_to_matrix(axis_angle):
    """Rodrigues conversion for [N,3] rotation vectors in radians."""
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / torch.clamp(angle, min=1e-8)
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    skew = torch.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), -1).reshape(-1, 3, 3)
    identity = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)[None]
    return (identity + torch.sin(angle)[..., None] * skew
            + (1.0 - torch.cos(angle))[..., None] * torch.bmm(skew, skew))


def transform_mat(rotation, translation):
    """Pack batched rotations and column offsets into homogeneous matrices."""
    matrix = rotation.new_zeros((*rotation.shape[:-2], 4, 4))
    matrix[..., :3, :3] = rotation
    matrix[..., :3, 3:] = translation
    matrix[..., 3, 3] = 1
    return matrix


def batch_rigid_transform(rotations, joints, parents):
    """Compute skinning transforms [B, J, 4, 4] from local joint rotations."""
    # Each bone follows its parent's orientation. Rotating a joint changes
    # the positions of its descendants but keeps its own pivot fixed.
    rest = joints.unsqueeze(-1)
    orientation = [rotations[:, 0]]
    pivot = [rest[:, 0]]
    for child, parent in enumerate(parents.tolist()[1:], start=1):
        bone = rest[:, child] - rest[:, parent]
        pivot.append(pivot[parent] + orientation[parent] @ bone)
        orientation.append(orientation[parent] @ rotations[:, child])

    # A vertex x attached to joint j moves to pivot_j + R_j (x - rest_j).
    world = torch.stack(orientation, dim=1)
    offset = torch.stack(pivot, dim=1) - world @ rest
    return transform_mat(world, offset)


def prediction_to_flame(motion, smooth=True):
    """Map expression50/jaw3/head3 to FLAME expression and neck3/jaw3.

    As in the project renderer, head motion drives the articulated neck, not
    global/root rotation. The optional display-only filter is a seven-frame
    cubic Savitzky-Golay filter on the neck channels. Saved predictions are
    never changed. Clips shorter than seven frames are not smoothed.
    """
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 2 or motion.shape[1] != 56 or len(motion) == 0:
        raise ValueError("Motion must be a nonempty [T,56] array")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or infinity")
    expression = motion[:, :50].copy()
    pose = np.concatenate((motion[:, 53:56], motion[:, 50:53]), axis=1)
    if smooth and len(pose) >= 7:
        pose[:, :3] = savgol_filter(pose[:, :3], 7, 3, axis=0)
    return expression, pose


class FlameGeometry:
    """Minimal geometry-only FLAME path, without landmarks or texture assets."""

    def __init__(self, model_path, device="cpu"):
        with open(model_path, "rb") as handle:
            model = FlameModelUnpickler(handle, encoding="latin1").load()
        self.device = torch.device(device)
        template = as_numpy(model_value(model, "v_template"))
        faces = as_numpy(model_value(model, "f"), np.int64)
        directions = as_numpy(model_value(model, "shapedirs"))
        pose_dirs = as_numpy(model_value(model, "posedirs"))
        regressor = as_numpy(model_value(model, "J_regressor"))
        weights = as_numpy(model_value(model, "weights"))
        parents = as_numpy(model_value(model, "kintree_table"), np.int64)[0].copy()
        if (template.ndim != 2 or template.shape[1] != 3 or directions.ndim != 3
                or directions.shape[:2] != template.shape or directions.shape[2] < 350
                or len(parents) != 5 or weights.shape != (len(template), 5)
                or regressor.shape != (5, len(template))
                or pose_dirs.shape != (len(template), 3, 36)):
            raise ValueError("Unexpected model layout. Supply the FLAME 2020 generic_model.pkl.")
        if (faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0
                or faces.min() < 0 or faces.max() >= len(template)):
            raise ValueError("Invalid FLAME triangle topology")
        if not all(np.isfinite(array).all()
                   for array in (template, directions, pose_dirs, regressor, weights)):
            raise ValueError("The FLAME model contains non-finite values")
        parents[0] = -1
        if any(parent < 0 or parent >= index for index, parent in enumerate(parents[1:], 1)):
            raise ValueError("Invalid FLAME joint hierarchy")
        self.faces = faces
        self.template = torch.as_tensor(template, device=self.device)
        # Shape 100->300 and expression 50->100 are zero-padded in the original
        # renderer. Using only their active bases gives the same geometry.
        active_dirs = np.concatenate((directions[:, :, :100], directions[:, :, 300:350]), 2)
        self.shape_dirs = torch.as_tensor(active_dirs, device=self.device)
        self.pose_dirs = torch.as_tensor(pose_dirs.reshape(-1, 36).T, device=self.device)
        self.joint_regressor = torch.as_tensor(regressor, device=self.device)
        self.parents = torch.as_tensor(parents, dtype=torch.long, device=self.device)
        self.weights = torch.as_tensor(weights, device=self.device)

    def vertices(self, shape, expression, pose, batch_size=16):
        shape = np.asarray(shape, dtype=np.float32)
        expression = np.asarray(expression, dtype=np.float32)
        pose = np.asarray(pose, dtype=np.float32)
        if (shape.shape != (100,) or expression.ndim != 2 or expression.shape[1] != 50
                or pose.shape != (len(expression), 6) or len(expression) == 0 or batch_size < 1):
            raise ValueError("Expected shape [100], expression [T,50], pose [T,6], batch_size>0")
        if not all(np.isfinite(array).all() for array in (shape, expression, pose)):
            raise ValueError("FLAME parameters contain non-finite values")
        identity = torch.eye(3, dtype=torch.float32, device=self.device)
        outputs = []
        with torch.no_grad():
            for start in range(0, len(expression), batch_size):
                end = min(start + batch_size, len(expression))
                exp = torch.as_tensor(expression[start:end], device=self.device)
                pose_chunk = torch.as_tensor(pose[start:end], device=self.device)
                count = len(exp)
                shape_chunk = torch.as_tensor(shape, device=self.device)[None].expand(count, -1)
                betas = torch.cat((shape_chunk, exp), 1)
                shaped = self.template[None] + torch.einsum("bl,mkl->bmk", betas, self.shape_dirs)
                joints = torch.einsum("bik,ji->bjk", shaped, self.joint_regressor)
                root = identity[None].expand(count, -1, -1)
                rotations = torch.stack((root, axis_angle_to_matrix(pose_chunk[:, :3]),
                                         axis_angle_to_matrix(pose_chunk[:, 3:]), root, root), 1)
                pose_feature = (rotations[:, 1:] - identity).reshape(count, -1)
                posed = shaped + (pose_feature @ self.pose_dirs).reshape(count, -1, 3)
                transforms = batch_rigid_transform(rotations, joints, self.parents)
                vertex_transforms = (self.weights[None] @ transforms.reshape(count, 5, 16))
                vertex_transforms = vertex_transforms.reshape(count, -1, 4, 4)
                homogeneous = torch.cat((posed, torch.ones(count, posed.shape[1], 1,
                                                         device=self.device)), dim=2)
                result = (vertex_transforms @ homogeneous.unsqueeze(-1))[:, :, :3, 0]
                outputs.append(result.cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)


class FlameCanonicalizer:
    """Fix the camera from neutral identity geometry for the entire clip."""

    def __init__(self, reference_vertices):
        mapped = self._axis_map(reference_vertices)
        low = np.percentile(mapped, 1.0, axis=0)
        high = np.percentile(mapped, 99.0, axis=0)
        self.center = (low + high) * 0.5
        self.scale = 0.34 / max(float(high[2] - low[2]), 1e-6)
        self.target_center = np.asarray([0.0, -0.035, 0.035], dtype=np.float32)

    @staticmethod
    def _axis_map(vertices):
        vertices = np.asarray(vertices, dtype=np.float32)
        return np.stack((vertices[:, 0], -vertices[:, 2], vertices[:, 1]), axis=1)

    def __call__(self, vertices):
        return (self._axis_map(vertices) - self.center) * self.scale + self.target_center
