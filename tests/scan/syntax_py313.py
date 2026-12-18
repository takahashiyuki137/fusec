"""CUDA-Q loops among Python 3.13 syntax: type parameters with defaults. Not executed by the tests: needs Python 3.13."""
from collections.abc import Callable

import cudaq
import numpy as np

type Rows[T = float] = list[tuple[T, float]]
type Update[**P = [float, float]] = Callable[P, float]

cudaq.set_target("qpp-cpu")


@cudaq.kernel
def pair(theta: float):
    q = cudaq.qvector(2)
    ry(theta, q[0])
    x.ctrl(q[0], q[1])
    mz(q)


@cudaq.kernel
def single(theta: float):
    q = cudaq.qvector(1)
    ry(theta, q[0])


class Study[T = float, S = str]:
    def __init__(self, label: S):
        self.label = label
        self.rows: Rows[T] = []
        self.step: Update = lambda th, z: th + 0.2 * z

    def sweep(self, angles):
        # independent angles, one call each, and the full state fetched in every pass
        for th in angles:
            counts = cudaq.sample(pair, float(th), shots_count=200)  # EXPECT: R1
            state = cudaq.get_state(single, float(th))  # EXPECT: R1 R3 T3
            self.rows.append((float(th), counts.probability("11")))

    def track(self, steps):
        # the next angle comes from the last expectation value
        th = 0.3
        for _ in range(steps):
            z = cudaq.observe(single, cudaq.spin.z(0), th).expectation()  # EXPECT: R1F
            th = self.step(th, z)
        return th


def last[T = float](rows: Rows[T]) -> T:
    return rows[-1][0]


study = Study[float, str]("ry")
study.sweep(np.linspace(0.0, 3.0, 8))
end = study.track(10)

# the same sweep as one call with a list of values: nothing to report
angles = [float(a) for a in np.linspace(0.0, 3.0, 8)]
results = cudaq.sample(pair, angles, shots_count=200)
print(f"{study.label}: {last(study.rows):.2f} {end:.3f} {", ".join(f"{r.probability("11"):.2f}" for r in results)}")
