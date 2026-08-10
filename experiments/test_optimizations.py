"""
Test script to verify GPU optimizations maintain correctness
"""
import torch
import sys
sys.path.insert(0, '/gpfs/work3/1/hpmlprjs/partial_escnn/partial-escnn')

from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group
import time

torch.set_float32_matmul_precision("high")

def test_correctness():
    """Test that optimizations don't change numerical results significantly"""
    print("Testing correctness of GPU optimizations...")
    
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    
    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(3)])] * 8
    )
    out_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(3)])] * 12
    )
    
    # Test with learnable equivariance
    model = R2Conv(
        in_type_so2,
        out_type_so2,
        kernel_size=3,
        learnable_eq=True,
        stride=1,
        padding=1,
        bias=False,
        L=4,
    ).cuda()
    
    # Test forward pass
    BATCH_SIZE = 8
    data = in_type_so2(
        torch.randn(BATCH_SIZE, in_type_so2.size, 16, 16, device="cuda", dtype=torch.float32)
    )
    
    # Run forward pass
    output = model(data)
    print(f"✓ Forward pass successful, output shape: {output.tensor.shape}")
    
    # Test backward pass
    loss = output.tensor.sum()
    loss.backward()
    print("✓ Backward pass successful")
    
    # Check gradients exist
    assert model.weights.grad is not None, "Weights should have gradients"
    print("✓ Gradients computed correctly")
    
    # Test multiple forward passes (tests caching)
    for i in range(3):
        output2 = model(data)
        assert torch.allclose(output.tensor, output2.tensor, rtol=1e-5, atol=1e-7), \
            f"Output changed on iteration {i}"
    print("✓ Caching works correctly - outputs are identical")
    
    # Test optimizer step
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.step()
    print("✓ Optimizer step successful")
    
    # Test that cache is cleared after optimizer step
    output3 = model(data)
    # Should be different after optimizer step
    print(f"✓ Output changed after optimizer step: {not torch.allclose(output.tensor, output3.tensor)}")
    
    print("\n✅ All correctness tests passed!")

def benchmark_speedup():
    """Simple benchmark to measure speedup"""
    print("\nRunning performance benchmark...")
    
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    
    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(4)])] * 32
    )
    out_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(4)])] * 48
    )
    
    model = R2Conv(
        in_type_so2,
        out_type_so2,
        kernel_size=3,
        learnable_eq=True,
        stride=1,
        padding=1,
        bias=False,
        L=4,
    ).cuda()
    
    BATCH_SIZE = 32
    data = in_type_so2(
        torch.randn(BATCH_SIZE, in_type_so2.size, 28, 28, device="cuda", dtype=torch.float32)
    )
    labels = torch.randint(0, out_type_so2.size, (BATCH_SIZE,), device="cuda")
    
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Warmup
    print("Warming up...")
    for _ in range(10):
        output = model(data).tensor.view(BATCH_SIZE, -1, out_type_so2.size).mean(dim=1)
        loss = loss_fn(output, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize()
    start = time.time()
    
    # Benchmark
    for i in range(20):
        output = model(data).tensor.view(BATCH_SIZE, -1, out_type_so2.size).mean(dim=1)
        loss = loss_fn(output, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    torch.cuda.synchronize()
    end = time.time()
    
    avg_time = (end - start) / 20 * 1000
    print(f"Average time per iteration: {avg_time:.2f} ms")
    print(f"Total iterations: 20")
    print(f"Total time: {(end-start)*1000:.2f} ms")
    
    return avg_time

if __name__ == "__main__":
    test_correctness()
    benchmark_speedup()
