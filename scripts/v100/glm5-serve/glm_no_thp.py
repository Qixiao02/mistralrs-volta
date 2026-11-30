#!/usr/bin/env python3
"""glm_no_thp.py COMMAND [ARG ...]

Turns transparent huge pages off for this process and runs COMMAND in its place; the setting is inherited by every rank
it spawns. On a host whose free memory is fragmented, each huge-page fault of the loader stalls in direct compaction
that fails, and loading the checkpoint slows from minutes to the better part of an hour.
"""
import ctypes
import os
import sys

PR_SET_THP_DISABLE = 41
PR_GET_THP_DISABLE = 42


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: glm_no_thp.py COMMAND [ARG ...]")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0 or libc.prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) != 1:
        sys.exit("glm_no_thp.py: prctl(PR_SET_THP_DISABLE) failed: %s" % os.strerror(ctypes.get_errno()))
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
