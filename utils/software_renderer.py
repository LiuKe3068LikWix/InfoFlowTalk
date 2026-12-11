"""CPU-only opaque triangle rendering adapted from the project visualization.

Numba accelerates a z-buffer rasterizer. No OpenGL, PyTorch3D, texture assets,
external renderer repositories, or display server are needed.
"""

import numpy as np
from numba import njit


def normalize(vector, axis=-1):
    return vector / np.maximum(np.linalg.norm(vector, axis=axis, keepdims=True), 1e-8)


def vertex_normals(vertices, faces):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    result = np.zeros_like(vertices, dtype=np.float32)
    for corner in range(3):
        np.add.at(result, faces[:, corner], normals)
    return normalize(result).astype(np.float32)


@njit(cache=True)
def rasterize_smooth(points, depth, faces, vertex_light, width, height, background, material):
    image = np.empty((height, width, 3), dtype=np.uint8)
    for channel in range(3):
        image[:, :, channel] = background[channel]
    zbuffer = np.full((height, width), np.float32(1e10), dtype=np.float32)
    for index in range(faces.shape[0]):
        i0, i1, i2 = faces[index, 0], faces[index, 1], faces[index, 2]
        d0, d1, d2 = depth[i0], depth[i1], depth[i2]
        if d0 <= 0.05 or d1 <= 0.05 or d2 <= 0.05:
            continue
        x0, y0 = points[i0, 0], points[i0, 1]
        x1, y1 = points[i1, 0], points[i1, 1]
        x2, y2 = points[i2, 0], points[i2, 1]
        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(width - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(height - 1, int(np.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(area) < 1e-8:
            continue
        inv_area = 1.0 / area
        for py in range(min_y, max_y + 1):
            sy = py + 0.5
            for px in range(min_x, max_x + 1):
                sx = px + 0.5
                w0 = ((y1 - y2) * (sx - x2) + (x2 - x1) * (sy - y2)) * inv_area
                w1 = ((y2 - y0) * (sx - x2) + (x0 - x2) * (sy - y2)) * inv_area
                w2 = 1.0 - w0 - w1
                if w0 < -1e-5 or w1 < -1e-5 or w2 < -1e-5:
                    continue
                pixel_depth = w0 * d0 + w1 * d1 + w2 * d2
                if pixel_depth >= zbuffer[py, px]:
                    continue
                zbuffer[py, px] = pixel_depth
                light = w0 * vertex_light[i0] + w1 * vertex_light[i1] + w2 * vertex_light[i2]
                for channel in range(3):
                    image[py, px, channel] = np.uint8(
                        min(255.0, max(0.0, material[channel] * light)))
    return image


class SoftwareMeshRenderer:
    def __init__(self, faces, width=512, height=768, vertical_fov=42.0):
        self.faces = np.asarray(faces, dtype=np.int64)
        self.width, self.height = int(width), int(height)
        self.focal = 0.5 * self.height / np.tan(np.deg2rad(vertical_fov) * 0.5)
        self.eye = np.asarray([0.0, -0.59, 0.145], dtype=np.float32)
        target = np.asarray([0.0, 0.0, 0.025], dtype=np.float32)
        up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        backward = normalize(self.eye - target)
        right = normalize(np.cross(up, backward))
        self.camera_axes = np.stack((right, np.cross(backward, right), backward), axis=1)
        self.background = np.asarray([255, 255, 255], dtype=np.uint8)
        self.material_rgb = np.asarray([190.0, 190.0, 190.0], dtype=np.float32)
        self.light_directions = normalize(np.asarray([
            [-0.35, -0.80, 0.50], [0.35, -0.80, 0.50], [0.00, -0.95, 0.30],
            [-0.55, -0.65, 0.15], [0.55, -0.65, 0.15],
        ], dtype=np.float32))

    def render(self, vertices):
        vertices = np.asarray(vertices, dtype=np.float32)
        if not np.isfinite(vertices).all():
            raise ValueError("Non-finite vertices cannot be rendered")
        camera = (vertices - self.eye) @ self.camera_axes
        depth = -camera[:, 2]
        x = self.width * 0.5 + self.focal * camera[:, 0] / np.maximum(depth, 1e-6)
        y = self.height * 0.5 - self.focal * camera[:, 1] / np.maximum(depth, 1e-6)
        points = np.stack((x, y), axis=1).astype(np.float32)
        responses = np.abs(vertex_normals(vertices, self.faces) @ self.light_directions.T)
        lighting = np.clip(0.38 + 0.42 * responses.max(1) + 0.20 * responses.mean(1),
                           0.38, 1.0).astype(np.float32)
        return rasterize_smooth(points, depth.astype(np.float32), self.faces, lighting,
                                self.width, self.height, self.background, self.material_rgb)


def verify_visible(frame):
    foreground = float(np.any(frame < 245, axis=2).mean())
    if foreground < 0.03 or float(frame.std()) < 8.0:
        raise RuntimeError("Rendered head is not visible. Check the FLAME model and coefficients.")
