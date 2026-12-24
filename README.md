# MoGL

**MoGL: A Mixture of Heterogeneous Experts for Collaborative Graph Learning**  
Neural Networks 197 (2026), 108503.

This post-publication reconstruction implements GKAIN, H2GCN, entropy-based
gating, mutual distillation and prediction fusion. Historical experiment
checkpoints and exact benchmark configurations are unavailable. The paper's
reported scores and efficiency numbers have not been reproduced here.

## Quick start

Use Python 3.10+ with PyTorch 2.2+.

```bash
python -m pip install torch numpy scipy
python main.py mogl --check
python main.py mogl --data toy --epochs 10 --save toy.pt
python mogl.py --help
```

The two equivalent entry points are `python main.py mogl` and `python mogl.py`.
The original Mowst scripts remain for historical reference and require separate dependencies.

## Datasets

```bash
python -m pip install torch-geometric ogb
python mogl.py --data flickr --width 256 --depth 3 --device cuda --save flickr.pt
```

Use `ogbn-arxiv`, `ogbn-products` or a fixed-split NPZ path for other graphs.
For Penn94, Pokec and Twitch-Gamer provide preprocessed NPZ files with
`x` [N,F], integer `edge_index` [2,E], zero-based `y` [N] and disjoint
boolean vectors `train_mask`, `val_mask`, `test_mask`. Training uses all
non-training nodes for distillation without consulting their label values in
the loss. Validation accuracy selects the checkpoint. The program reports
test accuracy as a fraction, parameter count, full-batch timings and CUDA peak
allocated bytes. Exact two-hop construction can exceed host memory on large graphs.

## Implementation choices

- Eq. 6 multiplies logits by tau. Use `--temperature divide` for the prose convention.
- Eqs. 7–9 define the objective. Teacher targets are detached unless
  `--joint-targets` is set. Eq. 10 is not required for optimization.
- Depth defaults to 2 following Appendix A. Use `--depth 3` for Section 4.1.2.
- Five intervals and cubic clamped splines yield eight basis functions.
  Tying the central pair to obtain seven is a reconstruction assumption.
  Use `--full-basis` for all eight. See [mogl.py](mogl.py) for details.
