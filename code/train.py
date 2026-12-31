"""Optional. Train FlyVis networks as in the paper (about one GPU-hour or more per network).

usage: python code/train.py FIRST LAST        e.g. 1004 1007 trains seeds 1004-1007

The published FlyVis settings are used; only the PyTorch and NumPy seeds differ between
networks. Training stops at the first checkpoint after 100,000 iterations. The seeds in the
paper are 1004-1039 and 1044-1087. Needs the Sintel data set, which FlyVis downloads.
The last checkpoint is copied to models/seed<seed>.pt (weights only).
"""
import logging
import sys

import numpy as np
import torch

from common import MODELS

STOP = 100_000


class Finished(Exception):
    pass


def tensors(d):
    return {str(k): tensors(v) if hasattr(v, "keys") else torch.as_tensor(v).detach().cpu().clone() for k, v in d.items()}


def train(seed):
    import flyvis
    from datamate import set_root_context
    from flyvis.solver import MultiTaskSolver
    from flyvis_cli.training.train_single import prepare_config
    from hydra import compose, initialize_config_dir

    torch.manual_seed(seed)
    np.random.seed(seed)
    with initialize_config_dir(flyvis.__path__[0] + "/config", version_base="1.1"):
        args = compose("solver.yaml", overrides=[f"ensemble_and_network_id=0100/{seed - 1000:04d}", "task_name=flow",
                                                 f"description='seed {seed}'", "delete_if_exists=true"])
    config = prepare_config(args)
    with set_root_context(flyvis.results_dir):
        solver = MultiTaskSolver(config=config, delete_if_exists=True)
        solver.config.scheduler.chkpt_every_epoch = max(1, round(5000 / len(solver.task.train_data)))
        save, last = solver.checkpoint, [-1]

        def checkpoint():
            if solver.iteration == last[0]:
                return
            last[0] = solver.iteration
            save()
            print(seed, "iteration", solver.iteration, "validation loss", float(solver.dir.validation.loss[-1]), flush=True)
            if solver.iteration >= STOP:
                raise Finished

        solver.checkpoint = checkpoint
        try:
            solver.train()
        except Finished:
            newest = sorted((solver.dir.path / "chkpts").iterdir())[-1]
            state = torch.load(newest, map_location="cpu", weights_only=False)
            torch.save(tensors({k: state[k] for k in ("network", "decoder")}), MODELS / f"seed{seed}.pt")


if __name__ == "__main__":
    logging.disable(logging.INFO)
    for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        train(s)
