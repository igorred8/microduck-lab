"""Bake Momduck's left-right observation and action mirror into an ONNX file."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from microduck_local.robots.momduck_symmetry import (
    momduck_mirror_action,
    momduck_mirror_obs,
)

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
model = onnx.load(str(args.source))
obs_perm = np.asarray(momduck_mirror_obs.perm, dtype=np.int64)
obs_sign = np.asarray(momduck_mirror_obs.sign, dtype=np.float32)
action_perm = np.asarray(momduck_mirror_action.perm, dtype=np.int64)
action_sign = np.asarray(momduck_mirror_action.sign, dtype=np.float32)
initializers = [
    numpy_helper.from_array(obs_perm, "mirror_obs_perm"),
    numpy_helper.from_array(obs_sign, "mirror_obs_sign"),
    numpy_helper.from_array(action_perm, "mirror_action_perm"),
    numpy_helper.from_array(action_sign, "mirror_action_sign"),
]
nodes = [
    helper.make_node("Gather", ["obs", "mirror_obs_perm"], ["obs_permuted"], axis=1),
    helper.make_node("Mul", ["obs_permuted", "mirror_obs_sign"], ["obs_normalized"]),
    helper.make_node("Gather", ["actions_raw", "mirror_action_perm"], ["actions_permuted"], axis=1),
    helper.make_node("Mul", ["actions_permuted", "mirror_action_sign"], ["actions"]),
]
for node in model.graph.node:
    if node.output[0] == "obs":
        node.output[0] = "obs_raw"
    if node.output[0] == "actions":
        node.output[0] = "actions_raw"
    if node.op_type == "Sub":
        node.input[0] = "obs_normalized"
nodes[1].input[0] = "obs_permuted"
original_nodes = list(model.graph.node)
model.graph.ClearField("node")
model.graph.node.extend(nodes[:2] + original_nodes + nodes[2:])
model.graph.initializer.extend(initializers)
model.graph.input[0].name = "obs"
model.graph.output[0].name = "actions"
args.output.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, args.output)
print("wrote", args.output)
