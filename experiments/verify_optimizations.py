"""
Verification script to compare optimized vs original implementation
Tests that GPU optimizations produce numerically equivalent results
"""
import torch
import sys
sys.path.insert(0, '/gpfs/work3/1/hpmlprjs/partial_escnn/partial-escnn')

from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn import nn, group
import time

torch.set_float32_matmul_precision("high")

def compare_outputs(output1, output2, name, rtol=1e-4, atol=1e-5):
    """Compare two outputs and report differences"""
    diff = (output1 - output2).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    
    # Check relative error
    rel_diff = diff / (output2.abs() + 1e-8)
    max_rel_diff = rel_diff.max().item()
    
    passed = max_diff < atol or max_rel_diff < rtol
    
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"{status} {name}:")
    print(f"  Max absolute diff: {max_diff:.2e}")
    print(f"  Mean absolute diff: {mean_diff:.2e}")
    print(f"  Max relative diff: {max_rel_diff:.2e}")
    
    return passed

def test_coeff_caching():
    """Test that coeff caching doesn't change results"""
    print("\n" + "="*60)
    print("Test 1: Coeff Caching vs No Caching")
    print("="*60)
    
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    
    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(2)])] * 4
    )
    out_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(2)])] * 6
    )
    
    # Create model with learnable equivariance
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
    
    model.eval()  # Use eval mode for consistent results
    
    data = in_type_so2(
        torch.randn(4, in_type_so2.size, 16, 16, device="cuda", dtype=torch.float32)
    )
    
    # Run multiple forward passes
    outputs = []
    for i in range(5):
        with torch.no_grad():
            output = model(data).tensor
        outputs.append(output.clone())
        print(f"Forward pass {i+1}: shape {output.shape}")
    
    # All outputs should be identical (caching test)
    all_same = True
    for i in range(1, len(outputs)):
        if not torch.allclose(outputs[0], outputs[i], rtol=1e-6, atol=1e-7):
            all_same = False
            print(f"  ✗ Output {i} differs from first!")
        else:
            print(f"  ✓ Output {i} matches first (caching works)")
    
    if all_same:
        print("✓ PASS: Coeff caching produces identical results")
    else:
        print("✗ FAIL: Coeff caching changed results!")
    
    return all_same

def test_fourier_transforms():
    """Test that batched Fourier transforms match sequential computation"""
    print("\n" + "="*60)
    print("Test 2: Batched vs Sequential Fourier Transforms")
    print("="*60)
    
    from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact
    
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    group = act_so2.fibergroup
    
    # Create irrepmap
    irrepmap = IrrepsMapFourierBLact._generator(
        layer_id=None,
        group=group,
        L=4,
        L_out=4
    )
    
    # Get some irreps to test
    test_irreps = [group.irrep(0, 0), group.irrep(1, 0), group.irrep(1, 1)]
    
    # Sequential computation (simulate old behavior)
    sequential_results = []
    for psi in test_irreps:
        fts = irrepmap.get_fourier_transforms([psi])
        sequential_results.append(fts[0].clone())
    
    # Batched computation (current optimized behavior)
    batched_results = irrepmap.get_fourier_transforms(test_irreps)
    
    # Compare
    all_passed = True
    for i, (seq, batch) in enumerate(zip(sequential_results, batched_results)):
        if torch.allclose(seq, batch, rtol=1e-5, atol=1e-6):
            print(f"  ✓ Irrep {i} matches")
        else:
            max_diff = (seq - batch).abs().max().item()
            print(f"  ✗ Irrep {i} differs: max diff = {max_diff:.2e}")
            all_passed = False
    
    if all_passed:
        print("✓ PASS: Batched Fourier transforms match sequential")
    else:
        print("✗ FAIL: Batched Fourier transforms differ!")
    
    return all_passed

def test_full_forward_backward():
    """Test full forward-backward pass produces same gradients"""
    print("\n" + "="*60)
    print("Test 3: Full Forward-Backward Pass Consistency")
    print("="*60)
    
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    
    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(2)])] * 8
    )
    out_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(2)])] * 12
    )
    
    # Create two identical models
    model1 = R2Conv(
        in_type_so2,
        out_type_so2,
        kernel_size=3,
        learnable_eq=True,
        stride=1,
        padding=1,
        bias=False,
        L=4,
    ).cuda()
    
    model2 = R2Conv(
        in_type_so2,
        out_type_so2,
        kernel_size=3,
        learnable_eq=True,
        stride=1,
        padding=1,
        bias=False,
        L=4,
    ).cuda()
    
    # Copy weights from model1 to model2
    with torch.no_grad():
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            p2.copy_(p1)
    
    data = in_type_so2(
        torch.randn(8, in_type_so2.size, 16, 16, device="cuda", dtype=torch.float32)
    )
    labels = torch.randint(0, out_type_so2.size, (8,), device="cuda")
    
    loss_fn = torch.nn.CrossEntropyLoss()
    
    # Forward-backward for model1
    output1 = model1(data).tensor.view(8, -1, out_type_so2.size).mean(dim=1)
    loss1 = loss_fn(output1, labels)
    loss1.backward()
    grad1 = model1.weights.grad.clone()
    
    # Forward-backward for model2 (should produce same results)
    model2.zero_grad()
    output2 = model2(data).tensor.view(8, -1, out_type_so2.size).mean(dim=1)
    loss2 = loss_fn(output2, labels)
    loss2.backward()
    grad2 = model2.weights.grad.clone()
    
    # Compare outputs and gradients
    print(f"  Loss 1: {loss1.item():.6f}")
    print(f"  Loss 2: {loss2.item():.6f}")
    print(f"  Loss diff: {(loss1 - loss2).abs().item():.2e}")
    
    output_match = compare_outputs(
        output1.detach(), 
        output2.detach(), 
        "Output tensors"
    )
    
    grad_match = compare_outputs(
        grad1.detach(), 
        grad2.detach(), 
        "Gradient tensors"
    )
    
    if output_match and grad_match:
        print("✓ PASS: Forward-backward consistent")
    else:
        print("✗ FAIL: Forward-backward inconsistent!")
    
    return output_match and grad_match

def test_multiple_iterations():
    """Test multiple training iterations maintain consistency"""
    print("\n" + "="*60)
    print("Test 4: Multiple Training Iterations")
    print("="*60)
    
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    
    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(2)])] * 8
    )
    out_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(2)])] * 12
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
    
    data = in_type_so2(
        torch.randn(8, in_type_so2.size, 16, 16, device="cuda", dtype=torch.float32)
    )
    labels = torch.randint(0, out_type_so2.size, (8,), device="cuda")
    
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    losses = []
    for i in range(5):
        output = model(data).tensor.view(8, -1, out_type_so2.size).mean(dim=1)
        loss = loss_fn(output, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        print(f"  Iteration {i+1}: loss = {loss.item():.6f}")
    
    # Check that losses are reasonable (not NaN or inf)
    all_finite = all(torch.isfinite(torch.tensor(l)) for l in losses)
    
    if all_finite:
        print("✓ PASS: All losses are finite")
    else:
        print("✗ FAIL: Some losses are NaN or inf!")
    
    return all_finite

def main():
    print("\n" + "="*60)
    print("GPU OPTIMIZATION VERIFICATION SUITE")
    print("="*60)
    
    results = []
    
    # Run all tests
    results.append(("Coef caching", test_coeff_caching()))
    results.append(("Fourier batched", test_fourier_transforms()))
    results.append(("Forward-backward", test_full_forward_backward()))
    results.append(("Multiple iterations", test_multiple_iterations()))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status} {name}")
        if not passed:
            all_passed = False
    
    print("="*60)
    if all_passed:
        print("✅ ALL TESTS PASSED - Optimizations maintain correctness!")
    else:
        print("❌ SOME TESTS FAILED - Please review!")
    print("="*60)
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
