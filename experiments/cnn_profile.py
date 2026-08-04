import torch
import sys

sys.path.append("..")
from networks import CNN, SteerableCNN, SteerableRPP, RPPBlock
from escnn2.r2convolution import R2Conv
from escnn2 import gspaces
from escnn2.implicit_kernels.implicitconv import ImplicitConv

from escnn import nn, group

torch.set_float32_matmul_precision("high")


if __name__ == "__main__":

    act_so2 = gspaces.rot2dOnR2(N=-1)
    act_so2 = gspaces.flipRot2dOnR2(N=-1)
    # in_type_test = nn.FieldType(act_so2, [act_so2.fibergroup.standard_representation()])
    # out_type_test = nn.FieldType(act_so2, [act_so2.trivial_repr])

    # test = R2Conv(
    #     in_type_test,
    #     out_type_test,
    #     kernel_size=3,
    #     learnable_eq=True,
    #     stride=1,
    #     padding=1,
    #     L=4,
    # )
    # exit()

    in_type_so2 = nn.FieldType(
        act_so2, [group.directsum([act_so2.irreps[i] for i in range(4)])] * 32
    )
    # in_type_so2 = nn.FieldType(
    #     act_so2, [group.directsum([act_so2.irreps[i] for i in range(3)])] * 32
    # )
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
    # model = ImplicitConv(
    #     in_type_so2,
    #     out_type_so2,
    #     kernel_size=3,
    #     kernel_attr_type=None,
    #     n_layers=1,
    #     n_channels=8,
    #     learnable_eq=True,
    #     stride=1,
    #     padding=1,
    #     # bias=False,
    #     L=4,
    # ).cuda()
    # print(model2)
    # exit()

    print(model)
    WAIT, WARMUP, ACTIVE, REPEAT = 10, 10, 3, 1
    prof = torch.profiler.profile(
        schedule=torch.profiler.schedule(
            wait=WAIT, warmup=WARMUP, active=ACTIVE, repeat=REPEAT
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            "/home/larsve/log/implicit_regular"
        ),
        record_shapes=True,
        with_stack=True,
    )
    prof.start()

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()

    in_type = model.in_type

    BATCH_SIZE = 32

    for i in range(100):
        prof.step()

        data = in_type(
            torch.randn(
                BATCH_SIZE, in_type.size, 28, 28, device="cuda", dtype=torch.float32
            )
        )
        labels = torch.randint(0, 48, (BATCH_SIZE,), device="cuda")
        if i >= (WAIT + WARMUP + ACTIVE) * REPEAT:
            break
        torch.compiler.cudagraph_mark_step_begin()
        pred = model(data).tensor.view(BATCH_SIZE, -1, 48)
        pred = torch.mean(pred, dim=1)
        # print(pred.shape)

        # print(pred, pred.dtype)
        # print(labels, labels.dtype)
        # exit()

        loss = loss_fn(pred, labels)
        loss.backward()
        optimizer.step()

    prof.stop()
