"""Camera which orbits around a fixed target and produces view and projection matrices."""

import numpy as np

_UP = np.array([0.0, 1.0, 0.0], np.float32)


def _projection_matrix(fovy_deg, aspect, near, far):
    """Returns a right-handed perspective matrix with NDC depth in [0,1]."""
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = far / (near - far)
    m[2, 3] = near * far / (near - far)
    m[3, 2] = -1.0
    return m


def _view_matrix(eye, target, up):
    """Returns a right-handed view matrix looking down -z."""
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)

    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = right, true_up, -fwd
    m[0, 3] = -np.dot(right, eye)
    m[1, 3] = -np.dot(true_up, eye)
    m[2, 3] = np.dot(fwd, eye)
    return m


class OrbitCamera:
    """Camera orbiting a target point."""

    def __init__(self, target=(0, 0, 0), distance=20.0, yaw=45.0, pitch=-30.0,
                 fovy=45.0, near=0.1, far=4000.0):
        self.target = np.array(target, np.float32)
        self.distance = float(distance)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.fovy, self.near, self.far = fovy, near, far

    def eye(self):
        cy, sy = np.cos(np.radians(self.yaw)), np.sin(np.radians(self.yaw))
        cp, sp = np.cos(np.radians(self.pitch)), np.sin(np.radians(self.pitch))
        offset = np.array([cp * sy, sp, cp * cy], np.float32)  # target -> eye
        return self.target + offset * self.distance

    def orbit(self, dx, dy):
        self.yaw += dx * 0.3
        self.pitch = float(np.clip(self.pitch + dy * 0.3, -89.0, 89.0))

    def zoom(self, delta):
        self.distance *= 0.9 if delta > 0 else 1.1
        self.distance = max(0.01, self.distance)

    def pan(self, dx, dy):
        eye = self.eye()
        fwd = self.target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, _UP)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        self.target = self.target + (-right * dx + up * dy) * (0.001 * self.distance)

    def view_proj(self, aspect):
        """Returns (view_proj 4x4, eye position) for the given aspect ratio."""
        eye = self.eye()
        vp = _projection_matrix(self.fovy, aspect, self.near, self.far) @ _view_matrix(eye, self.target, _UP)
        return vp, eye
