"""CUDA-Q: the target is set and the state is fetched in every iteration of an independent sweep."""
import cudaq
import numpy as np


@cudaq.kernel
def ansatz(theta: float):
    q = cudaq.qvector(2)
    ry(theta, q[0])
    x.ctrl(q[0], q[1])
    mz(q)


ones = []
for th in np.linspace(0.0, 3.0, 20):
    cudaq.set_target("qpp-cpu")  # EXPECT: R2
    counts = cudaq.sample(ansatz, float(th), shots_count=200)  # EXPECT: R1
    state = cudaq.get_state(ansatz, float(th))  # EXPECT: R1 R3 T3
    ones.append(counts.count("11") / 200)
print(ones[:3])
