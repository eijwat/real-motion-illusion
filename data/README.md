# Data

## `networks.csv`: one row per network (130 rows)

| Column | Meaning |
|:---|:---|
| `group` | `Published`, `Trained-1`, or `Trained-2` |
| `network` | `pub00`–`pub49` are the FlyVis networks `flow/0000/000`–`049`; `seed1004`… are the networks in `models/` |
| `snake_rotation` | Response to the four-luminance snake, (snake − mirror) / 2, clockwise positive. Its absolute value is the illusion magnitude. Negative means opposite to human perception |
| `control_response` | Response to the static control along the direction of each unit |
| `three_level_rotation` | Stage 1 measure: rotation for the light-gray minus the dark-gray disk, halved |
| `uniformity_speed2`, `mean_direction_speed2` | Components of direction accuracy: uniformity over the field, and the cosine between the mean flow and the true direction |
| `cell_uniformity`, `cell_mean_direction`, `cell_three_level_rotation` | The same quantities estimated from T4 and T5 cells |
| `snake_rotation_20ms`, `accuracy_20ms`, `snake_rotation_5ms`, `accuracy_5ms` | Check of the integration step; accuracy is the mean of speeds 2 and 4 |
| 79 remaining columns | The functional indices |

Names of the 79 indices: `accuracy:X` is direction accuracy, `gain:X` is response gain, and `false_response:X` is the mean size of the decoded flow when nothing moves. `relative_…` is divided by `gain:speed4`. `X` is the condition, defined in `code/make_real_motion.py`. `validation_error` is the final validation loss for our networks. For the published networks it is the rank (0 = best), because their validation loss is on a different scale.

## Other files

- `static_flow.npz`: decoded flow for the four-luminance disks, `flow` (130 networks, 12 disks, 2 components, 721 points). For each starting angle (0°, 20°, 40°) the order is snake, mirror, control; the last three disks are the control shifted by one unit. The vertical component points up.
- `shuffled_disks.csv`: Stage 1 measure for 30 disks with sectors in random order (Trained-1 and Trained-2 networks).
- `lattice.npy`: position of the 721 lattice points (row, column) in pixels from the center.
- `motion_input.npz`: luminance given to the network for two example movies in Figure 2.
