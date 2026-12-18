"""Copies that happen only now and then, calls that only describe a tensor, and data whose place is not shown."""
import time

import torch

device = torch.device("cuda")
model = torch.nn.Linear(100, 10).to(device)


def train(loader, log_every):
    seen = 0
    for step, (images, target) in enumerate(loader):
        images = images.to(device)  # EXPECT: T2
        target = target.to(device)  # EXPECT: T2
        t0 = time.perf_counter()  # EXPECT: M3
        output = model(images)
        loss = torch.nn.functional.cross_entropy(output, target)
        value = loss.item()  # EXPECT: T1
        seen += images.size(0)
        elapsed = time.perf_counter() - t0
        if step % log_every == 0:
            snapshot = output.cpu()  # EXPECT: T1
            print(step, value, seen, elapsed, snapshot.shape)
