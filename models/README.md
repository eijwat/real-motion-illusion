# Trained networks

`seed1004.pt` to `seed1039.pt` and `seed1044.pt` to `seed1087.pt` are the 80 networks trained for this study. The number is the random seed.

- Each file holds the weights only: `network` (cell and synapse parameters) and `decoder` (the optic-flow decoder). It can be opened with `torch.load(path, weights_only=True)`.
- The wiring and all settings are those of FlyVis 1.2.0 (`training_config.yaml`). Only the seed differs.
- Training stopped after 100,092 iterations. The published FlyVis networks were trained with a schedule of 250,000 iterations.
- `index.csv` lists the group, seed, number of iterations, and final validation loss of each network.

The 50 published networks are not copied here. They are distributed with FlyVis.
