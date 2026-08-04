import sys
from escnn import nn, group

sys.path.append("..")
from escnn2.r2convolution import R2Conv
from escnn2.r3convolution import R3Conv
from escnn2.linear import Linear
from escnn2 import gspaces
from escnn2.kernels.irreps_mapping import IrrepsMapFourierBLact

import torch
import time

for act_o2 in [gspaces.rot2dOnR2(), gspaces.flipRot2dOnR2()][:1]:
    in_type_o2 = nn.FieldType(act_o2, [irrep for irrep in act_o2.irreps[:3]])
    out_type_o2 = nn.FieldType(act_o2, [irrep for irrep in act_o2.irreps[:3]])

    conv = R2Conv(
        in_type_o2,
        out_type_o2,
        kernel_size=3,
        bias=False,
        learnable_eq=True,
        L=2,
        L_out=4,
    ).to("cuda")

    optimizer = torch.optim.Adam(conv.parameters())
    for i in range(10):
        input_t = in_type_o2(torch.randn(1, in_type_o2.size, 27, 27, device="cuda"))
        optimizer.zero_grad()
        # print("FORWARD")
        torch.compiler.cudagraph_mark_step_begin()
        outs = conv(input_t).tensor
        # print("FORWARD END")
        loss = (outs).mean()
        # loss.backward()
        optimizer.step()


    input_t = in_type_o2(torch.randn(1, in_type_o2.size, 27, 27, device="cuda"))
    start = time.time()
    print("START")
    for i in range(100):
        
        optimizer.zero_grad()
        # print("FORWARD")
        torch.compiler.cudagraph_mark_step_begin()
        outs = conv(input_t).tensor
        # print("FORWARD END")
        loss = (outs).mean()
        # loss.backward()
        optimizer.step()

    print(time.time() - start)
# conv.check_equivariance()


# conv.check_equivariance()
