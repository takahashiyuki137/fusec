"""Host/device copies inside loops (CuPy and PyTorch). Not executed by the tests: needs a GPU."""
import cupy as cp
import numpy as np
import torch

x = cp.asarray(np.random.rand(1 << 20))
acc = []
for k in range(100):
    y = cp.fft.fft(x) * 2.0
    acc.append(float(cp.abs(y).sum().get()))  # EXPECT: T1
    host = np.random.rand(1024)
    z = cp.asarray(host)  # EXPECT: T2
    x = x + cp.pad(z, (0, x.size - z.size))

dev = torch.device("cuda")
w = torch.randn(1000, 1000, device=dev)
batches = np.random.rand(100, 1000).astype(np.float32)
history = []
for k in range(100):
    v = torch.from_numpy(batches[k]).to(dev)  # EXPECT: T2
    loss = (w @ v).sum()
    history.append(loss.item())  # EXPECT: T1
    w = w - 0.01 * loss
print(acc[-1], history[-1])
