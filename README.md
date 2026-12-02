<p align="center">
  <h1 align="center">Procedural Adversarial Learning</h1>
  <p align="center">
    <strong>Jack Nugent</strong>
    ·
    <strong>Jia Deng</strong>
  </p>
  <h4 align="center">
    Princeton University
  </h4>
  <h3 align="center"><a href="https://arxiv.org/abs/2611.06890">arXiv</a></h3>
</p>

This repository contains the code to train and evaluate Simple-PAT and the baselines on the
four PAL-Dojo environments from the paper.

<p align="center">
<img src="assets/teaser.png" width="100%">
</p>

## Getting Started

Requires an NVIDIA GPU (Ampere or newer) with the CUDA toolkit installed. Install the environment
with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/princeton-vl/procedural-adversarial-learning.git
cd procedural-adversarial-learning
uv sync
```

All experiments run through `experiments/run.py`; its docstring lists the commands. For example,
to train Simple-PAT on Normals with seed 0 and then search for its worst case:

```bash
uv run python experiments/run.py all normal adv 0
```

## Citation

```bibtex
@misc{nugent2026proceduraladversariallearning,
      title={Procedural Adversarial Learning}, 
      author={Jack Nugent and Jia Deng},
      year={2026},
      eprint={2611.06890},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.06890}, 
}
```

## License

This code is released under the BSD 3-Clause License (`LICENSE`). It includes code from Infinigen
and procfunc (BSD 3-Clause), garment meshes from the MakeHuman community (CC0), and a pose prior
fit to the CMU Motion Capture Database; see `THIRD_PARTY_NOTICES.md`.
