# Real motion and illusory motion in connectome-constrained networks

Data, trained networks, and code for the paper

> Eiji Watanabe. *Connectome-constrained networks that report real motion more accurately show larger illusory motion in static patterns.* (arXiv link to be added)

Archived at Zenodo: [10.5281/zenodo.25818848](https://doi.org/10.5281/zenodo.25818848) (this DOI resolves to the latest version)

**Main result.** We compared 130 networks that share the wiring of the fly visual system ([FlyVis](https://github.com/TuragaLab/flyvis)) and differ only in their training. Networks that report the direction of real motion more accurately also give a larger rotational response to a static snake pattern (rank correlation 0.68). The relation is weaker for a static control pattern (0.23).

![Direction accuracy for real motion and responses to static patterns](figures/figure3.png)

## Contents

| Folder | Contents |
|:---|:---|
| `paper/` | The manuscript (Markdown, Word, PDF) |
| `figures/` | Figures 1–5 and two movies of the real-motion stimuli |
| `data/` | Measurements for all 130 networks; see [`data/README.md`](data/README.md) |
| `models/` | The 80 networks trained for this study; see [`models/README.md`](models/README.md) |
| `results/` | `statistics.txt`, the statistics reported in the paper; `all_indices.csv`, the correlations of all 79 indices (Table S3) |
| `code/` | All code |

## Reproduce the numbers and figures (no FlyVis, about a minute)

```bash
pip install -r requirements.txt
python code/paper_statistics.py      # data/ -> results/
python code/make_figures.py          # data/ -> figures/
```

## Repeat the measurements from the networks

This part needs FlyVis 1.2.0 (Python 3.9–3.12) and the published networks.

```bash
pip install flyvis==1.2.0
flyvis download-pretrained           # the 50 published networks
export FLYVIS_ROOT_DIR=...           # the folder that contains results/flow/0000

python code/make_real_motion.py      # stimuli -> cache/
for m in motion static4 static3 cells timestep; do
    python code/run_networks.py $m   # networks -> cache/   (add --part I N to share the work)
done
python code/build_tables.py          # cache/ -> data/
```

One network needs a few minutes on one CPU core. To test a single network, add `--only seed1004`.

`python code/train.py 1004 1004` trains a network again from its random seed. This needs a GPU and the Sintel data set. Results of a new training run may differ slightly between GPUs.

## Load one of our networks

```python
import sys; sys.path.insert(0, "code")
from common import FlyNetwork, four_level_disks, to_lattice

fly = FlyNetwork()
fly.load("seed1004")                         # or "pub00" ... "pub49"
snake = to_lattice(four_level_disks()[:1])   # (1, 721) luminance values
flow = fly.flow(snake[:, None].repeat(12, 1))   # (1, 12 frames, 2, 721)
```

## Where this study came from

This study grew out of [Perception Conjectures](https://github.com/eijwat/Perception-Conjectures), a project in which a researcher and AI agents (Claude) worked together to find new hypotheses about vision. The project was inspired by [Claude Conjectures](https://www.anthropic.com/conjectures). Its aim was to use a network based on the fly connectome to find hypotheses that nobody has tested yet. Its goal was to generate hypotheses, not to prove them.

The search ended on 30 December 2026 with one hypothesis, listed there as PC-004: *individuals that report the direction of real motion more accurately also show a larger illusion in a static snake pattern.* The present repository contains the evidence for this hypothesis from the connectome-based networks, rewritten as an independent study. Tests in living flies and in humans are left for future work.

The original project is written in Japanese, with a README in English and Japanese. It also records the candidates that were rejected and the order in which the analyses were made.

## License

Code and networks: MIT. Data, figures, and text: CC BY 4.0. FlyVis is a separate project under the MIT license. The networks were trained on rendered scenes from the [MPI Sintel](http://sintel.is.tue.mpg.de) data set, which is not included here.
