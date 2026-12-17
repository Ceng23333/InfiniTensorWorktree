# SPDX-License-Identifier: Apache-2.0
"""M9-TP4 Stage 1: thin ctypes binding for libinfiniccl.so (nccl-shaped C API).

Headers: <QREPO>/build/prefix/include/infiniccl/{comm.h,data_type.h,return_status.h}

Usage:
    ccl = m9ccl.CCL()          # loads lib, infinicclInit(NULL, NULL)
    ccl.comm_init_all(4, [4, 5, 6, 7])
    ccl.allreduce(ptr, ptr, count, m9ccl.DT["bfloat16"], m9ccl.OP["sum"], comm, stream)
    ...
"""
import ctypes
import os
import sys

INFINICCL_LIB = os.environ.get(
    "INFINICCL_LIB",
    "/private/zenghua/worktrees-xstream-20261207/"
    "InfiniTensorWorktree-qwen3-235b/build/prefix/lib/libinfiniccl.so")

UNIQUE_ID_BYTES = 4108

# infinicclDataType_t (data_type.h)
DT = {
    "int8": 0, "char": 0,
    "int16": 1,
    "int32": 2, "int": 2,
    "int64": 3,
    "uint8": 4,
    "uint16": 5,
    "uint32": 6,
    "uint64": 7,
    "half": 8, "float16": 8,
    "bfloat16": 9,
    "float32": 10, "float": 10,
    "float64": 11, "double": 11,
}

# infinicclRedOp_t (comm.h)
OP = {"sum": 0, "prod": 1, "max": 2, "min": 3, "avg": 4}

# infinicclResult_t (return_status.h)
RESULT = {
    0: "infinicclSuccess",
    1: "infinicclUnhandledError",
    2: "infinicclSystemError",
    3: "infinicclInternalError",
    4: "infinicclInvalidArgument",
    5: "infinicclInvalidUsage",
    6: "infinicclRemoteError",
    7: "infinicclInProgress",
    8: "infinicclNotSupported",
}


def str_result(rc):
    return "%d (%s)" % (rc, RESULT.get(rc, "UNKNOWN"))


class UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * UNIQUE_ID_BYTES)]


class CCL:
    def __init__(self, lib_path=None):
        self.lib = ctypes.CDLL(lib_path or INFINICCL_LIB)
        self._setup()
        # infinicclInit(&argc, &argv) — MPI_Init_thread underneath; the
        # MPI backend requires a real argv (NULL,NULL -> NotSupported).
        argc = ctypes.c_int(len(sys.argv))
        argv = (ctypes.c_char_p * len(sys.argv))(
            *[a.encode() for a in sys.argv])
        if not hasattr(self.lib, "infinicclInit"):
            self._inited = False
            return  # HCCL build: no global init symbol at all
        rc = self.lib.infinicclInit(ctypes.byref(argc),
                                    ctypes.cast(argv, ctypes.POINTER(
                                        ctypes.POINTER(ctypes.c_char_p))))
        if rc == 8:  # infinicclNotSupported: the Init impl is ompi-only and
            # the ompi+Mars combination is explicitly unsupported in
            # backend_device_map.h. HCCL (Mars) needs no MPI-style global
            # init — GetUniqueId/CommInitRank are rank-explicit. Skip Init.
            self._inited = False
            self.init_skipped = True
        elif rc != 0:
            raise RuntimeError("infinicclInit: " + str_result(rc))
        else:
            self._inited = True
            self.init_skipped = False

    def finalize(self):
        return self.lib.infinicclFinalize()

    def _setup(self):
        L = self.lib
        self._optional = set()
        U = ctypes.POINTER(UniqueId)
        for name, args, res in [
            ("infinicclInit", [ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p))],
             ctypes.c_int),
            ("infinicclFinalize", [], ctypes.c_int),
            ("infinicclGetRank", [ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
            ("infinicclGetSize", [ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
            ("infinicclGetUniqueId", [U], ctypes.c_int),
            ("infinicclCommInitAll", [ctypes.POINTER(ctypes.c_void_p),
                                      ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
            ("infinicclCommInitRank", [ctypes.POINTER(ctypes.c_void_p),
                                       ctypes.c_int, UniqueId, ctypes.c_int],
             ctypes.c_int),
            ("infinicclCommDestroy", [ctypes.c_void_p], ctypes.c_int),
        ]:
            if not hasattr(L, name):
                self._optional.add(name)  # HCCL build omits MPI-style init
                continue
            f = getattr(L, name)
            f.argtypes, f.restype = args, res
        for name, args in [
            ("infinicclAllReduce", [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p]),
            ("infinicclBroadcast", [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p]),
            ("infinicclBcast", [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]),
            ("infinicclAllGather", [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_size_t, ctypes.c_int,
                                    ctypes.c_void_p, ctypes.c_void_p]),
            ("infinicclReduceScatter", [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_size_t, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_void_p]),
        ]:
            if not hasattr(L, name):
                self._optional.add(name)
                continue
            f = getattr(L, name)
            f.argtypes, f.restype = args, ctypes.c_int

    # --- communicator management ---
    def get_unique_id(self):
        uid = UniqueId()
        rc = self.lib.infinicclGetUniqueId(ctypes.byref(uid))
        if rc != 0:
            raise RuntimeError("GetUniqueId: " + str_result(rc))
        return uid

    def comm_init_all(self, ndev, devlist):
        devlist = (ctypes.c_int * len(devlist))(*devlist)
        comms = (ctypes.c_void_p * ndev)()
        rc = self.lib.infinicclCommInitAll(comms, ndev, devlist)
        return comms, rc

    def comm_init_rank(self, nranks, uid, rank):
        comm = ctypes.c_void_p()
        rc = self.lib.infinicclCommInitRank(ctypes.byref(comm), nranks, uid, rank)
        return comm, rc

    def comm_destroy(self, comm):
        return self.lib.infinicclCommDestroy(comm)

    # --- collectives ---
    def allreduce(self, send, recv, count, dt, op, comm, stream=None):
        return self.lib.infinicclAllReduce(send, recv, count, dt, op, comm, stream)

    def allgather(self, send, recv, count, dt, comm, stream=None):
        return self.lib.infinicclAllGather(send, recv, count, dt, comm, stream)

    def reducescatter(self, send, recv, recvcount, dt, op, comm, stream=None):
        return self.lib.infinicclReduceScatter(send, recv, recvcount, dt, op,
                                               comm, stream)

    def broadcast(self, send, recv, count, dt, root, comm, stream=None):
        return self.lib.infinicclBroadcast(send, recv, count, dt, root, comm,
                                           stream)
