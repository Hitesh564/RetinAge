"""Run an AutoMorph script with two run-time adjustments (AutoMorph's files are never edited).

1. **Windows paths.** AutoMorph's M3 code finds files with ``glob.glob(os.path.join(dir, '*.png'))``
   and splits the result on ``'_skeleton/'`` / ``'/'``. On Windows ``os.path.join`` inserts ``\\``, the
   split fails, a bare ``except`` swallows it and every vessel measurement becomes -1. ``glob`` is made
   to return forward slashes (which Windows accepts).

2. **Single-network mode** (env ``AUTOMORPH_SINGLE_MODEL=1``; used on CPU to save time). AutoMorph
   averages ensembles (10 vessel, 8x3 artery/vein, 8 disc networks), each loaded from its own seed
   folder. Here every seed's checkpoint is redirected to the *first* seed's checkpoint, and a repeated
   call of a network with the same weights on the same input returns the stored output instead of
   recomputing. The result is exactly the first ensemble member's prediction at ~1/8-1/10 of the
   compute. (The ensemble "uncertainty" maps become 0 in this mode.)

3. **Disc step in two parts** (env ``AUTOMORPH_DISC_STAGE``). AutoMorph's disc/cup script first runs
   its networks (all cores) and then ``optic_disc_centre`` crops every vessel map around the disc
   and macula (one core, ~3/4 of the step). ``segment`` runs the script without that final call;
   ``centre`` only defines the script's functions and calls ``optic_disc_centre``. The two parts
   together do exactly what the script does; split, the single-core part can run in the background.

Usage (by run_automorph_local; not a pipeline stage)::

    python automorph_posix_launcher.py <script.py> [args...]
"""

import glob
import os
import re
import runpy
import sys
from collections import OrderedDict

_glob = glob.glob


def _posix_glob(*args, **kwargs):
    return [p.replace("\\", "/") for p in _glob(*args, **kwargs)]


# --------------------------------------------------------------------------- single-network mode

FIRST_SEED = {"ALL-SIX": "24", "ALL-AV": "28"}
CACHE_SIZE = 8


def canonical_checkpoint(path: str) -> str:
    """Map every ensemble member's checkpoint path to the first member's."""
    p = str(path).replace("\\", "/")
    for family, seed in FIRST_SEED.items():
        if family in p:
            p = re.sub(r"randomseed_\d+", f"randomseed_{seed}", p)
    return re.sub(r"(wnet_All_three_1024_disc_cup/)\d+", r"\g<1>28", p)


def install_single_model():
    import torch

    ckpt_of: dict[int, str] = {}
    cache: OrderedDict[tuple, object] = OrderedDict()
    _load, _lsd, _call = torch.load, torch.nn.Module.load_state_dict, torch.nn.Module.__call__

    def load(f, *args, **kwargs):
        key = canonical_checkpoint(f) if isinstance(f, str | os.PathLike) else None
        obj = _load(key or f, *args, **kwargs)
        if key:
            ckpt_of[id(obj)] = key
            if isinstance(obj, dict):
                for name, v in obj.items():
                    if isinstance(v, dict):
                        ckpt_of[id(v)] = f"{key}::{name}"
        return obj

    def load_state_dict(self, state_dict, *args, **kwargs):
        key = ckpt_of.get(id(state_dict))
        if key:
            self._automorph_ckpt = key
        return _lsd(self, state_dict, *args, **kwargs)

    def fingerprint(a):
        # By value, not by memory address: the artery/vein main network receives tensors that are
        # re-derived (same values, new storage) for every ensemble member.
        if torch.is_tensor(a):
            f = a.detach().double()
            return (
                "t",
                tuple(a.shape),
                str(a.dtype),
                float(f.sum()),
                float(f.abs().sum()),
                float((f * f).sum()),
            )
        return ("o", id(a))

    def call(self, *args, **kwargs):
        key = getattr(self, "_automorph_ckpt", None)
        if key is None or kwargs:
            return _call(self, *args, **kwargs)
        sig = (key, type(self).__name__, *(fingerprint(a) for a in args))
        if sig in cache:
            cache.move_to_end(sig)
            return cache[sig]
        out = _call(self, *args, **kwargs)
        cache[sig] = out
        # Hits only happen within one data batch (a few networks), and every output is a full-
        # resolution map: keep a handful, or RAM runs out (crashed batch_000 with 0xC0000005).
        while len(cache) > CACHE_SIZE:
            cache.popitem(last=False)
        return out

    torch.load = load
    torch.nn.Module.load_state_dict = load_state_dict
    torch.nn.Module.__call__ = call


DISC_CENTRE_CALL = "    optic_disc_centre(result_path,binary_vessel_path, artery_vein_path)"


def run_disc_stage(script: str, stage: str) -> None:
    if stage == "segment":
        src = open(script, encoding="utf-8").read()
        if src.count(DISC_CENTRE_CALL) != 1:
            raise RuntimeError(f"{script}: expected one optic_disc_centre call to split off")
        code = compile(src.replace(DISC_CENTRE_CALL, "    pass"), script, "exec")
        exec(code, {"__name__": "__main__", "__file__": script})
    elif stage == "centre":
        g = runpy.run_path(script, run_name="automorph_disc_functions")
        data = g["AUTOMORPH_DATA"]  # the script reads it from the environment
        g["optic_disc_centre"](f"{data}/Results/M2/optic_disc_cup/resized/",
                               f"{data}/Results/M2/binary_vessel/", f"{data}/Results/M2/artery_vein/")  # fmt: skip
    else:
        raise ValueError(f"AUTOMORPH_DISC_STAGE must be segment or centre, not {stage!r}")


if __name__ == "__main__":
    glob.glob = _posix_glob
    if os.environ.get("AUTOMORPH_SINGLE_MODEL") == "1":
        install_single_model()
    script, *rest = sys.argv[1:]
    sys.argv = [script, *rest]
    sys.path.insert(0, ".")
    if os.environ.get("AUTOMORPH_DISC_STAGE"):
        run_disc_stage(script, os.environ["AUTOMORPH_DISC_STAGE"])
    else:
        runpy.run_path(script, run_name="__main__")
