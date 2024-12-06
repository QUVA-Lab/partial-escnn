"""
Code snippets included from https://github.com/yanx27/Pointnet_Pointnet2_pytorch
Licensed under MIT. 

MIT License

Copyright (c) 2019 benny

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


import numpy as np
import warnings
import os
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")
# from pytorch3d.transforms import RotateAxisAngle, Rotate, random_rotations
import torch
import escnn
from escnn import gspaces
from escnn import group

from torch.utils.data import ConcatDataset

# from pytorch3d.transforms import RotateAxisAngle, Rotate, random_rotations

import random


def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc


def farthest_point_sample(point, npoint):
    """
    Input:
        xyz: pointcloud data, [N, D]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [npoint, D]
    """
    N, D = point.shape
    xyz = point[:, :3]
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)

    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    point = point[centroids.astype(np.int32)]

    return point


def precompute_rotations(rotate, seed):
    if seed is None:
        rng = np.random
    else:
        rng = np.random.RandomState(seed)
    rotations = []
    for i in range(908):
        if rotate == "z":
            G = group.so2_group()
            rotations.append(G.element(rng.rand() * 2 * np.pi, "radians"))
        elif rotate == "so3":
            G = group.so3_group()
            q = rng.randn(4)
            q /= np.linalg.norm(q)
            rotations.append(G.element(q, "Q"))

    return rotations


class ModelNetDataLoader(Dataset):
    def __init__(
        self,
        root,
        npoint=1024,
        split="train",
        uniform=False,
        normal_channel=True,
        cache_size=15000,
        dataset="modelnet10",
        rotate=None,
        seed=None,
    ):
        self.root = root
        self.npoints = npoint
        self.uniform = uniform

        self.rotate = rotate
        self.split = split

        self.rotations = precompute_rotations(self.rotate, seed)

        self.catfile = os.path.join(self.root, f"{dataset}_shape_names.txt")

        self.cat = [line.rstrip() for line in open(self.catfile)]
        self.classes = dict(zip(self.cat, range(len(self.cat))))
        self.normal_channel = normal_channel

        shape_ids = {}
        shape_ids["train"] = [
            line.rstrip()
            for line in open(os.path.join(self.root, f"{dataset}_train.txt"))
        ]
        shape_ids["test"] = [
            line.rstrip()
            for line in open(os.path.join(self.root, f"{dataset}_test.txt"))
        ]

        assert split == "train" or split == "test"
        shape_names = ["_".join(x.split("_")[0:-1]) for x in shape_ids[split]]
        # list of (shape_name, shape_txt_file_path) tuple
        self.datapath = [
            (
                shape_names[i],
                os.path.join(self.root, shape_names[i], shape_ids[split][i]) + ".txt",
            )
            for i in range(len(shape_ids[split]))
        ]
        print("The size of %s data is %d" % (split, len(self.datapath)))

        self.cache_size = cache_size  # how many data points to cache in memory
        self.cache = {}  # from index to (point_set, cls) tuple

    def __len__(self):
        return len(self.datapath)

    def _get_item(self, index):
        if index in self.cache:
            point_set, cls = self.cache[index]
        else:
            fn = self.datapath[index]
            cls = self.classes[self.datapath[index][0]]
            cls = np.array([cls]).astype(np.int32)
            point_set = np.loadtxt(fn[1], delimiter=",").astype(np.float32)
            if self.uniform:
                point_set = farthest_point_sample(point_set, self.npoints)
            else:
                point_set = point_set[0 : self.npoints, :]

            point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

            if not self.normal_channel:
                point_set = point_set[:, 0:3]

            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls)

        if self.split == "test":
            if self.rotate is not None:
                rotation = self.rotations[index]
                point_set = rotate(
                    torch.tensor(point_set), rotation, self.rotate
                ).numpy()

        if self.split == "train":
            if self.rotate == "z":
                point_set = escnn_rotate_z(torch.tensor(point_set)).numpy()
            elif self.rotate == "so3":
                point_set = escnn_rotate_so3(torch.tensor(point_set)).numpy()

        return point_set, cls

    def __getitem__(self, index):
        return self._get_item(index)


def escnn_rotate_so3(point_set):
    act = gspaces.rot3dOnR3()
    field = escnn.nn.FieldType(act, [act.fibergroup.standard_representation()])
    G = group.so3_group()
    rotation = G.sample()

    point_set[:, :3] = (
        field(point_set[:, :3], point_set[:, :3]).transform(rotation).tensor
    )
    point_set[:, 3:] = (
        field(point_set[:, 3:], point_set[:, 3:]).transform(rotation).tensor
    )

    return point_set


def escnn_rotate_z(point_set):
    act = gspaces.rot2dOnR3()
    field = escnn.nn.FieldType(act, [act.basespace_action])
    G = group.so2_group()
    rotation = G.sample()

    point_set[:, :3] = (
        field(point_set[:, :3], point_set[:, :3]).transform(rotation).tensor
    )
    point_set[:, 3:] = (
        field(point_set[:, 3:], point_set[:, 3:]).transform(rotation).tensor
    )

    return point_set


def rotate(point_set, rotation, rotate):
    if rotate == "z":
        act = gspaces.rot2dOnR3()
        field = escnn.nn.FieldType(act, [act.basespace_action])
        point_set[:, :3] = (
            field(point_set[:, :3], point_set[:, :3]).transform(rotation).tensor
        )
        point_set[:, 3:] = (
            field(point_set[:, 3:], point_set[:, 3:]).transform(rotation).tensor
        )
    elif rotate == "so3":
        act = gspaces.rot3dOnR3()
        field = escnn.nn.FieldType(act, [act.fibergroup.standard_representation()])
        point_set[:, :3] = (
            field(point_set[:, :3], point_set[:, :3]).transform(rotation).tensor
        )
        point_set[:, 3:] = (
            field(point_set[:, 3:], point_set[:, 3:]).transform(rotation).tensor
        )

    return point_set


if __name__ == "__main__":
    import torch
    import wandb

    data = ModelNetDataLoader(
        "modelnet/data/",
        split="test",
        uniform=False,
        normal_channel=True,
        npoint=1024,
        rotate="z",
    )
    DataLoader = torch.utils.data.DataLoader(data, batch_size=12, shuffle=False)

    data_train = ModelNetDataLoader(
        "modelnet/data/",
        split="train",
        uniform=False,
        normal_channel=True,
        npoint=1024,
        rotate="z",
    )
    train_loader = torch.utils.data.DataLoader(data_train, batch_size=12, shuffle=False)
    categories = [
        "bathtub",
        "bed",
        "chair",
        "desk",
        "dresser",
        "monitor",
        "night_stand",
        "sofa",
        "table",
        "toilet",
    ]

    """
    for i, batch in enumerate(DataLoader):
        points, labels = batch

        wandb.init(project='visualize_pc', name = 'escnn - z ', mode = 'online')

        points_z = []
        for i, point in enumerate(points):
            point_z = escnn_rotate_z(point)
            points_z.append(point_z)

        i = random.randint(0, len(labels)-6)
        wandb.log({'pointcloud': [wandb.Object3D(points[i].numpy()), 
                                wandb.Object3D(points[i+1].numpy()),
                                wandb.Object3D(points[i+2].numpy()),
                                wandb.Object3D(points[i+3].numpy()),
                                wandb.Object3D(points[i+4].numpy()),
                                wandb.Object3D(points[i+5].numpy()) ]})

        wandb.log({'pointcloud_z': [wandb.Object3D(points_z[i].numpy()), 
                                    wandb.Object3D(points_z[i+1].numpy()),
                                    wandb.Object3D(points_z[i+2].numpy()),
                                    wandb.Object3D(points_z[i+3].numpy()),
                                    wandb.Object3D(points_z[i+4].numpy()),
                                    wandb.Object3D(points_z[i+5].numpy()) ]})
        print(categories[labels[i][0]])
        print(categories[labels[i+1][0]])
        print(categories[labels[i+2][0]])
        print(categories[labels[i+3][0]])
        print(categories[labels[i+4][0]])
        print(categories[labels[i+5][0]])
            
        break

    """
