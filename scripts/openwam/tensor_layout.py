"""Checkpoint matrices are [out,in]; native GEMM stores contiguous [in,out]."""

def checkpoint_weight_to_native(tensor):
    if tensor.ndim == 2:
        return tensor.transpose(0, 1).contiguous()
    return tensor.contiguous()
