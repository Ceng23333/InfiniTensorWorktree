# infinitorch v3 — M0 stub. The real tensor core lands in M1 (one session).
#
# M1 contract (spec G-M1): wrap torch storage via the POD foreign handle only —
#   ForeignTensor{data, nbytes, dtype, device, shape, strides, holder}
# `to_torch()` symmetric from day one; no `owner=`, no `_post_native`,
# no `set_sync_policy` (G-M1-3 scope gate greps for exactly these).
# Holder lifetime: memory service keeps torch tensors alive while any ic view
# exists; use-after-release raises under strict mode (G-M1-4).


def Tensor(*args, **kwargs):
    raise NotImplementedError("infinitorch v3 M0 stub: Tensor core lands in M1 (foreign handles)")


def from_blob(*args, **kwargs):
    raise NotImplementedError("infinitorch v3 M0 stub: from_blob lands in M1")


ForeignTensor = None  # defined in M1
