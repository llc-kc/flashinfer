# SPDX-License-Identifier: Apache-2.0
"""Double-buffered SM120 CAKE expert residency for eager prefill.

Each packed FC1/FC2 tensor has a private device prefix and a virtual tail.
Two physical tails alternate across layers. The caller retains each layer's
pinned host weights, records its initialization event and waits for slot.ready
before compute. Record slot.consumed after the last kernel reading the tail.
Use one pipeline per device, weight shape and local host expert count.
"""

import weakref
from contextlib import ExitStack

import torch


def _cuda(result):
    status, *values = result
    if status != 0:
        raise RuntimeError(f"Hybrid MegaMoE CUDA VMM operation failed: {status}")
    return values[0] if values else None


class _Tail:
    """One physical tail, mapped after a different hot allocation in each layer."""

    def __init__(self, source, count):
        from cuda.bindings import driver as cu

        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = source.device.index
        self.prop = prop
        self.access = cu.CUmemAccessDesc()
        self.access.location = prop.location
        self.access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.page = _cuda(
            cu.cuMemGetAllocationGranularity(
                prop,
                cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        )
        self.size = self.round_up(source[-count:].nbytes)
        self.handle = _cuda(cu.cuMemCreate(self.size, prop, 0))
        weakref.finalize(self, cu.cuMemRelease, self.handle)

    def round_up(self, size):
        return (size + self.page - 1) // self.page * self.page

    def bind(self, source, count):
        from cuda.bindings import driver as cu

        # Align the split, leaving padding only outside CAKE's visible range.
        hot = source[:-count]
        prefix = self.round_up(hot.nbytes)
        size = prefix + self.size
        with ExitStack() as cleanup:
            ptr = _cuda(cu.cuMemAddressReserve(size, 0, 0, 0))
            cleanup.callback(cu.cuMemAddressFree, ptr, size)
            handle = _cuda(cu.cuMemCreate(prefix, self.prop, 0))
            try:
                _cuda(cu.cuMemMap(ptr, prefix, 0, handle, 0))
            finally:
                cu.cuMemRelease(handle)
            cleanup.callback(cu.cuMemUnmap, ptr, prefix)
            tail = int(ptr) + prefix
            _cuda(cu.cuMemMap(tail, self.size, 0, self.handle, 0))
            cleanup.callback(cu.cuMemUnmap, tail, self.size)
            _cuda(cu.cuMemSetAccess(ptr, size, [self.access], 1))
            owner = _MappedArray()
            owner.__cuda_array_interface__ = dict(
                version=3,
                shape=tuple(source.shape),
                typestr="|u1",
                data=(tail - hot.nbytes, False),
                strides=None,
            )
            view = torch.as_tensor(owner, device=source.device)
            if view.data_ptr() != tail - hot.nbytes:
                raise RuntimeError("Expected a zero-copy CUDA array view")
            weakref.finalize(owner, cleanup.pop_all().close)
        view[:-count].copy_(hot)
        return view


class _MappedArray:
    """PyTorch retains the CUDA array owner for the lifetime of its storage."""


class _Slot:
    def __init__(self, weights, count):
        self.tails = tuple(_Tail(t, count) for t in weights)
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.owner = None


class HybridCakePipeline:
    def __init__(self, weights, count):
        if len(weights) != 2 or not 0 < count < len(weights[0]):
            raise ValueError("Expected two packed weights and a nonempty CPU tail")
        if any(
            t.ndim != 3
            or t.dtype != torch.uint8
            or not t.is_cuda
            or not t.is_contiguous()
            or t.device != weights[0].device
            or len(t) != len(weights[0])
            for t in weights
        ):
            raise ValueError("Expected contiguous rank-local CUDA uint8 CAKE weights")
        self.slots = [_Slot(weights, count), _Slot(weights, count)]
        self.stream = torch.cuda.Stream()
        self.layers = {}

    def stage(self, group):
        slot = group.slot
        if slot.owner is group:
            return
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(group.initialized)
            if slot.owner is not None:
                self.stream.wait_event(slot.consumed)
            for dst, src in zip(group.views, group.cold, strict=True):
                dst[-len(src) :].copy_(src, non_blocking=True)
            slot.ready.record()
        slot.owner = group
