"""Lightweight temporal smoothing (EMA + constant-velocity 1D Kalman filter).

Implemented with Python stdlib only so the core tracking and occlusion modules
can be tested and reused without heavy numerical dependencies.
"""

from __future__ import annotations

from typing import Optional, Tuple


class ScalarKalmanFilter:
    """Minimal 2-state (position, velocity) Kalman filter for one head-pose angle."""

    def __init__(
        self,
        process_var: float = 2.5,
        measurement_var: float = 12.0,
        velocity_damping: float = 0.85,
    ) -> None:
        self.process_var = process_var
        self.measurement_var = measurement_var
        self.velocity_damping = velocity_damping

        self.initialized = False
        self.pos = 0.0
        self.vel = 0.0
        # 2x2 covariance matrix entries [[p00, p01], [p10, p11]]
        self.p00 = 10.0
        self.p01 = 0.0
        self.p10 = 0.0
        self.p11 = 10.0

    def reset(self) -> None:
        self.initialized = False
        self.pos = 0.0
        self.vel = 0.0
        self.p00 = 10.0
        self.p01 = 0.0
        self.p10 = 0.0
        self.p11 = 10.0

    def predict(self, dt: float) -> float:
        """Advance state by dt seconds (damps velocity to avoid runaway drift during occlusion)."""
        if not self.initialized:
            return 0.0

        dt = max(dt, 1e-3)
        self.pos = self.pos + self.vel * dt
        self.vel = self.vel * self.velocity_damping

        # Covariance prediction: P = F P F^T + Q
        p00 = self.p00 + dt * (self.p10 + self.p01) + dt * dt * self.p11 + self.process_var * dt
        p01 = (self.p01 + dt * self.p11) * self.velocity_damping
        p10 = (self.p10 + dt * self.p11) * self.velocity_damping
        p11 = self.p11 * (self.velocity_damping ** 2) + self.process_var * dt

        self.p00, self.p01, self.p10, self.p11 = p00, p01, p10, p11
        return self.pos

    def update(self, measurement: float, dt: float) -> float:
        """Predict then fuse a new angle measurement."""
        if not self.initialized:
            self.pos = measurement
            self.vel = 0.0
            self.initialized = True
            return self.pos

        self.predict(dt)

        # Innovation
        y = measurement - self.pos
        s = self.p00 + self.measurement_var
        k0 = self.p00 / s
        k1 = self.p10 / s

        self.pos = self.pos + k0 * y
        self.vel = self.vel + k1 * y

        # Covariance update: P = (I - K H) P
        p00 = (1.0 - k0) * self.p00
        p01 = (1.0 - k0) * self.p01
        p10 = self.p10 - k1 * self.p00
        p11 = self.p11 - k1 * self.p01

        self.p00, self.p01, self.p10, self.p11 = p00, p01, p10, p11
        return self.pos


class PoseSmoother:
    """Combines Kalman filtering with optional EMA blending for (yaw, pitch, roll)."""

    def __init__(
        self,
        ema_alpha: float = 0.35,
        process_var: float = 2.5,
        measurement_var: float = 12.0,
        velocity_damping: float = 0.85,
    ) -> None:
        self.ema_alpha = max(0.05, min(1.0, ema_alpha))
        self.filters = (
            ScalarKalmanFilter(process_var, measurement_var, velocity_damping),
            ScalarKalmanFilter(process_var, measurement_var, velocity_damping),
            ScalarKalmanFilter(process_var, measurement_var, velocity_damping),
        )
        self._last_ema: Optional[Tuple[float, float, float]] = None

    def reset(self) -> None:
        for f in self.filters:
            f.reset()
        self._last_ema = None

    def update(self, raw_pose: Tuple[float, float, float], dt: float) -> Tuple[float, float, float]:
        kf_pose = tuple(f.update(val, dt) for f, val in zip(self.filters, raw_pose))
        if self._last_ema is None:
            self._last_ema = kf_pose  # type: ignore[assignment]
            return kf_pose  # type: ignore[return-value]

        a = self.ema_alpha
        smoothed = (
            a * kf_pose[0] + (1.0 - a) * self._last_ema[0],
            a * kf_pose[1] + (1.0 - a) * self._last_ema[1],
            a * kf_pose[2] + (1.0 - a) * self._last_ema[2],
        )
        self._last_ema = smoothed
        return smoothed

    def predict_only(self, dt: float) -> Optional[Tuple[float, float, float]]:
        """Bridge brief occlusions using damped Kalman prediction."""
        if self._last_ema is None:
            return None
        predicted = tuple(f.predict(dt) for f in self.filters)
        self._last_ema = predicted  # type: ignore[assignment]
        return predicted  # type: ignore[return-value]
