import onnx
import numpy as np
import onnx.numpy_helper
import sys

def decompose_depthtospace(model):
    from onnx import shape_inference
    model = shape_inference.infer_shapes(model)
    shape_map = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.type.tensor_type.HasField('shape'):
            shape_map[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    
    nodes_to_remove, new_nodes, new_inits = [], [], []
    count = 0
    for node in model.graph.node:
        if node.op_type != 'DepthToSpace': continue
        r, mode = 2, 'DCR'
        for a in node.attribute:
            if a.name == 'blocksize': r = a.i
            if a.name == 'mode': mode = a.s.decode()
        
        inp, out = node.input[0], node.output[0]
        in_shape = shape_map.get(inp)
        if not in_shape or any(d <= 0 for d in in_shape): continue
        
        N, rrC, H, W = in_shape; C = rrC // (r*r)
        prefix = f'dts_{count}'
        sh1, sh2 = f'{prefix}_sh1', f'{prefix}_sh2'
        r1, t1 = f'{prefix}_r1', f'{prefix}_t1'
        
        if mode == 'DCR': s1, p = [N, r, r, C, H, W], [0, 3, 4, 1, 5, 2]
        else: s1, p = [N, C, r, r, H, W], [0, 1, 4, 2, 5, 3]
        s2 = [N, C, H*r, W*r]
        
        new_inits += [
            onnx.numpy_helper.from_array(np.array(s1, dtype=np.int64), name=sh1),
            onnx.numpy_helper.from_array(np.array(s2, dtype=np.int64), name=sh2)
        ]
        new_nodes += [
            onnx.helper.make_node('Reshape', [inp, sh1], [r1], name=f'{prefix}_reshape1'),
            onnx.helper.make_node('Transpose', [r1], [t1], perm=p, name=f'{prefix}_transpose'),
            onnx.helper.make_node('Reshape', [t1, sh2], [out], name=f'{prefix}_reshape2')
        ]
        nodes_to_remove.append(node); count += 1
        
    for n in nodes_to_remove: model.graph.node.remove(n)
    model.graph.node.extend(new_nodes); model.graph.initializer.extend(new_inits)
    return model

def fix_onnx(model_path, output_path):
    model = onnx.load(model_path)
    # 1. First try to fix DCR mode in place
    # ... (omitted for brevity, we'll just decompose)
    # 2. Decompose DepthToSpace (most reliable)
    model = decompose_depthtospace(model)
    onnx.save(model, output_path)

if __name__ == "__main__":
    fix_onnx(sys.argv[1], sys.argv[2])
