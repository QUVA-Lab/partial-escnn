"""
Benchmark script to measure GPU efficiency of learnable vs fixed equivariance
"""
import torch
import sys
sys.path.insert(0, '/gpfs/work3/1/hpmlprjs/partial_escnn/partial-escnn')

from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group
import time

torch.set_float32_matmul_precision("high")

def benchmark(model, data, labels, name, num_iterations=20):
    """Benchmark forward + backward pass"""
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Get output shape
    out_type = model.out_type
    n_classes = out_type.size
    
    # Warmup
    for _ in range(5):
        output = model(data).tensor
        pred = output.view(data.shape[0], -1, n_classes).mean(dim=1)
        loss = loss_fn(pred, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize()
    start = time.time()
    
    for i in range(num_iterations):
        output = model(data).tensor
        pred = output.view(data.shape[0], -1, n_classes).mean(dim=1)
        loss = loss_fn(pred, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize()
    end = time.time()
    
    avg_time = (end - start) / num_iterations
    print(f"{name}: {avg_time*1000:.2f} ms/iteration")
    return avg_time

if __name__ == "__main__":
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    
    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(4)])] * 32
    )
    out_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(4)])] * 48
    )
    
    BATCH_SIZE = 32
    data = in_type_so2(
        torch.randn(BATCH_SIZE, in_type_so2.size, 28, 28, device="cuda", dtype=torch.float32)
    )
    n_classes = out_type_so2.size
    labels = torch.randint(0, n_classes, (BATCH_SIZE,), device="cuda")
    
    # Test with learnable equivariance
    print("\n=== Learnable Equivariance (L=4) ===")
    model_learnable = R2Conv(
        in_type_so2,
        out_type_so2,
        kernel_size=3,
        learnable_eq=True,
        stride=1,
        padding=1,
        bias=False,
        L=4,
    ).cuda()
    
    time_learnable = benchmark(model_learnable, data, labels, "Learnable")
    
    # Test with fixed equivariance
    print("\n=== Fixed Equivariance ===")
    model_fixed = R2Conv(
        in_type_so2,
        out_type_so2,
        kernel_size=3,
        learnable_eq=False,
        stride=1,
        padding=1,
        bias=False,
    ).cuda()
    
    time_fixed = benchmark(model_fixed, data, labels, "Fixed")
    
    print(f"\n=== Summary ===")
    print(f"Overhead: {(time_learnable / time_fixed - 1) * 100:.1f}%")
    print(f"Learnable: {time_learnable*1000:.2f} ms")
    print(f"Fixed: {time_fixed*1000:.2f} ms")
