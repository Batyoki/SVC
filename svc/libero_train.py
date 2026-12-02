"""Train + evaluate a LIBERO policy under one SVC condition (svc-libero env, GPU node).

    SVC_CONDITION=svc_posterior python -m svc.libero_train benchmark_name=LIBERO_OBJECT seed=0 \
        folder=data/policy_datasets/libero_object/svc_posterior

LIBERO's own trainer (libero/lifelong/main.py) runs unchanged. Two things are swapped in: the evaluation env
is SVCRenderEnv, so rollouts see the condition drawn live by the online estimator, and conditions that add a
state vector get `svc_state` appended to the policy's low-dim inputs (the re-rendered demos carry it too).
"""

from __future__ import annotations

import multiprocessing
import os
import sys

import libero.lifelong.metric as metric
import robomimic.utils.dataset as robomimic_dataset
import robomimic.utils.obs_utils as obs_utils

from svc.data.libero_online import SVCRenderEnv
from svc.utils.paths import BTP_ROOT, DATA_DIR

STATE_CONDITIONS = {"current_in_state", "ec2c"}
LIBERO_MAIN = BTP_ROOT / "third_party" / "LIBERO" / "libero" / "lifelong" / "main.py"


_OBS_GLOBALS = ("OBS_MODALITIES_TO_KEYS", "OBS_KEYS_TO_MODALITIES")


def _picklable_dataset(self):
    """LIBERO spawns DataLoader workers, which pickles the dataset. robomimic keeps its HDF5 file open after
    caching (h5py handles cannot be pickled), and a spawned worker starts with robomimic's global obs-key
    registry unset. Drop the handle (each worker reopens the file lazily) and carry the registry along."""
    state = self.__dict__.copy()
    state["_hdf5_file"] = None
    state["_obs_utils"] = {k: getattr(obs_utils, k) for k in _OBS_GLOBALS}
    return state


def _restore_dataset(self, state):
    for k, v in state.pop("_obs_utils", {}).items():
        if getattr(obs_utils, k) is None:
            setattr(obs_utils, k, v)
    self.__dict__.update(state)


# module level: spawned workers re-import this module (as __mp_main__) but never run main()
robomimic_dataset.SequenceDataset.__getstate__ = _picklable_dataset
robomimic_dataset.SequenceDataset.__setstate__ = _restore_dataset


def main(argv: list[str]) -> None:
    cond = os.environ.setdefault("SVC_CONDITION", "plain")
    os.environ.setdefault("SVC_CALIB", str(DATA_DIR / "calib" / "panda_libero_libero_object.yaml"))
    metric.OffScreenRenderEnv = SVCRenderEnv
    extra = []
    if cond in STATE_CONDITIONS:
        extra += ["data.obs.modality.low_dim=[gripper_states,joint_states,svc_state]",
                  "+data.obs_key_mapping.svc_state=svc_state"]
    sys.argv = [str(LIBERO_MAIN)] + argv + extra
    # imported, not run as a script: this module must stay __main__ so that spawned DataLoader workers
    # re-import it (and the dataset patches above); LIBERO's own script block sets spawn the same way
    multiprocessing.set_start_method("spawn", force=True)
    from libero.lifelong.main import main as libero_main
    libero_main()


if __name__ == "__main__":
    main(sys.argv[1:])
