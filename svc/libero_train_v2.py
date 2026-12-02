"""svc.libero_train with the v2 evaluation env (oracle control conditions, svc/render/conditions_v2.py).

    SVC_CONDITION=oracle_fingers python -m svc.libero_train_v2 benchmark_name=LIBERO_OBJECT seed=0 \
        folder=data/xeval_stage/policy_datasets_v2/libero_object/oracle_fingers ...

Identical to svc.libero_train otherwise (same dataset patches, same spawn start method).
"""

from __future__ import annotations

import multiprocessing
import os
import sys

import libero.lifelong.metric as metric

import svc.libero_train as v1                      # applies the robomimic dataset patches at import
from svc.data.libero_online_v2 import SVCRenderEnvV2
from svc.utils.paths import DATA_DIR


def main(argv: list[str]) -> None:
    cond = os.environ.setdefault("SVC_CONDITION", "plain")
    os.environ.setdefault("SVC_CALIB", str(DATA_DIR / "calib" / "panda_libero_libero_object.yaml"))
    metric.OffScreenRenderEnv = SVCRenderEnvV2
    extra = []
    if cond in v1.STATE_CONDITIONS:
        extra += ["data.obs.modality.low_dim=[gripper_states,joint_states,svc_state]",
                  "+data.obs_key_mapping.svc_state=svc_state"]
    sys.argv = [str(v1.LIBERO_MAIN)] + argv + extra
    multiprocessing.set_start_method("spawn", force=True)
    from libero.lifelong.main import main as libero_main
    libero_main()


if __name__ == "__main__":
    main(sys.argv[1:])
