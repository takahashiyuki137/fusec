"""The same computations with the data kept on the device. Nothing to report."""
import cupy as cp
import numpy as np
import torch

x = cp.asarray(np.random.rand(1 << 20))
hosts = cp.asarray(np.random.rand(100, 1024))
acc = cp.zeros(100)
for k in range(100):
    y = cp.fft.fft(x) * 2.0
    acc[k] = cp.abs(y).sum()
    x = x + cp.pad(hosts[k], (0, x.size - 1024))
acc_host = cp.asnumpy(acc)

dev = torch.device("cuda")
w = torch.randn(1000, 1000, device=dev)
batches = torch.from_numpy(np.random.rand(100, 1000).astype(np.float32)).to(dev)
history = torch.zeros(100, device=dev)
for k in range(100):
    loss = (w @ batches[k]).sum()
    history[k] = loss
    w = w - 0.01 * loss
print(acc_host[-1], history.cpu()[-1])
