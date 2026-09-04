# NVIDIA 10x (Pascal) compatibility

The current release does not support Pascal GPUs (compute capability 6.1),
including the GeForce GTX 1080 Ti.

The runtime dependency is `torch>=2.11,<2.12`, and the resolved PyTorch
2.11.0+cu130 wheel supports only `sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100`,
and `sm_120`. On a GTX 1080 Ti, even the minimal CUDA operation below fails
before FreeToken code or a Triton kernel can run:

```console
$ python -c 'import torch; print(torch.zeros(1, device="cuda"))'
AcceleratorError: CUDA error: no kernel image is available for execution on the device
```

The host used for this check reported a GTX 1080 Ti (`sm_61`), NVIDIA driver
580.173.02, PyTorch 2.11.0+cu130, and Triton 3.6.0. It had no CUDA toolkit
(`nvcc`) installed. The project's FP8 compatibility test compile matrix starts
at `sm_80`; it has no `sm_61` coverage.

Supporting Pascal would require a separately maintained legacy dependency
stack that ships `sm_61` kernels, plus validation of every required PyTorch,
Triton, and optional accelerated-kernel path on Pascal hardware. Relaxing the
PyTorch version constraint alone cannot make the current CUDA wheel execute on
this GPU, so it is not a safe compatibility change.
