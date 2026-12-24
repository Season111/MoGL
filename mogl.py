"""MoGL | Neural Networks 197, 108503 | paper-based reconstruction.

Independent entry point. Requires torch >= 2.2, numpy and scipy.
Run python mogl.py --check or python mogl.py --data toy --epochs 10.
For Flickr install torch-geometric and use --data flickr --width 256 --depth 3.
For OGB additionally install ogb and pass ogbn-arxiv or ogbn-products.
For any fixed split, including Penn94/Pokec/Twitch, pass a .npz containing
x [N,F], edge_index [2,E], y [N] (zero-based), train_mask, val_mask,
test_mask (boolean vectors). Use the original split and preprocessing.

Reconstructed after publication. No original checkpoints or scores bundled.
Eq. 6 uses multiplication by default. --temperature divide follows Sec. 4.3.
Eq. 8 gives the teacher direction. Targets are detached by default.
Use --joint-targets to differentiate both sides. Eq. 10 is not used.
Appendix depth 2 and main-text depth 3 are selectable. Five equal intervals
with cubic clamped splines naturally yield eight bases. We tie the two central
coefficients (merge their basis functions) for seven free functions as in
Table A.1. --full-basis removes this reconstruction assumption.
All graphs are symmetrized, binary and loop-free. Exact two-hop adjacency
and full-batch states can be expensive. Large datasets require ample RAM.
"""
import argparse
import json
import math
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F


def operators(edges, n, device="cpu"):
    """Return raw sum, normalized one-hop and strict two-hop operators."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected integer edge_index [2,E]")
    a = sp.csr_matrix((np.ones(edges.shape[1], np.float32), tuple(edges)), (n, n))
    a = a.maximum(a.T)
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)
    b = a @ a
    b.setdiag(0)
    b.eliminate_zeros()
    b.data.fill(1)
    b = b - b.multiply(a)

    def tensor(m, normalize=True):
        if normalize:
            d = sp.diags(np.maximum(m.sum(1).A1, 1) ** -0.5)
            m = d @ m @ d
        m = m.tocoo()
        idx = torch.from_numpy(np.stack([m.row, m.col])).long()
        return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data).float(),
                                       (n, n), check_invariants=True).coalesce().to(device)
    return tensor(a, False), tensor(a), tensor(b)


class Spline(nn.Module):
    """Cubic Cox-de Boor recurrence with repeated boundary knots."""
    def __init__(self, inputs, outputs, full=False):
        super().__init__()
        self.register_buffer("knots", torch.linspace(-1, 1, 6).repeat_interleave(
            torch.tensor([4, 1, 1, 1, 1, 4])))
        self.full = full
        self.map = nn.Linear(inputs * (8 if full else 7), outputs)

    def basis(self, z):
        t = self.knots
        u = z.tanh().clamp(max=1 - torch.finfo(z.dtype).eps).unsqueeze(-1)
        b = ((u >= t[:-1]) & (u < t[1:])).to(z.dtype)
        for k in range(1, 4):
            den = (t[k:] - t[:-k]).clamp_min(1e-8)
            left = (u - t[:-k]) / den
            right = (t[k:] - u) / den
            b = left[..., :-1] * b[..., :-1] + right[..., 1:] * b[..., 1:]
        if self.full:
            return b
        return torch.cat((b[..., :3], b[..., 3:5].sum(-1, keepdim=True),
                          b[..., 5:]), -1)

    def forward(self, z):
        return self.map(self.basis(z).flatten(1))


class GKAIN(nn.Module):
    def __init__(self, features, width, depth, classes, dropout, full):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(depth))
        self.layers = nn.ModuleList(Spline(width if i else features, width, full)
                                    for i in range(depth))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width, classes)

    def forward(self, x, a):
        for eps, layer in zip(self.eps, self.layers):
            z = (1 + eps) * x + torch.sparse.mm(a, x)  # Eq. 2
            # Checkpoint the large basis activations on larger graphs.
            if self.training and len(z) > 2048:
                from torch.utils.checkpoint import checkpoint
                x = torch.cat([checkpoint(layer, part, use_reentrant=False)
                               for part in z.split(2048)])
            else:
                x = torch.cat([layer(part) for part in z.split(2048)])
            x = self.dropout(x)
        return self.head(x)


class H2GCN(nn.Module):
    def __init__(self, features, width, depth, classes, dropout):
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.depth = depth
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width * (2 ** (depth + 1) - 1), classes)

    def forward(self, x, one, two):
        states = [F.relu(self.embed(x))]
        for _ in range(self.depth):
            states.append(torch.cat([torch.sparse.mm(a, states[-1])
                                     for a in (one, two)], dim=1))
        return self.head(self.dropout(torch.cat(states, dim=1)))


class MoGL(nn.Module):
    def __init__(self, features, classes, width=32, depth=2, dropout=.5, full=False):
        super().__init__()
        self.local = GKAIN(features, width, depth, classes, dropout, full)
        self.global_expert = H2GCN(features, width, depth, classes, dropout)
        self.gate = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1),
                                  nn.Sigmoid())

    def forward(self, x, graph):
        raw, one, two = graph
        g = self.local(x, raw)
        h = self.global_expert(x, one, two)
        lp = g.log_softmax(-1)
        score = math.log(g.size(1)) + (lp.exp() * lp).sum(-1, keepdim=True)
        return g, h, self.gate(score).squeeze(-1)  # Eqs. 3-4


def predict(g, h, c):
    return torch.lerp(h.softmax(-1), g.softmax(-1), c[:, None])  # Eq. 11


def objective(outputs, y, train, alpha=.5, tau=.7, temperature="multiply",
              joint_targets=False):
    g, h, c = outputs
    if not 0 <= alpha <= 1 or not tau > 0 or temperature not in ("multiply", "divide"):
        raise ValueError("Invalid alpha, tau or temperature mode")
    if train.dtype != torch.bool or not train.any():
        raise ValueError("Expected a nonempty boolean training mask")
    def ce(z):
        return F.cross_entropy(z[train], y[train], reduction="none")
    supervised = (c[train] * ce(g) + (1 - c[train]) * ce(h)).mean()
    if alpha == 1 or train.all():
        return supervised
    scale = tau if temperature == "multiply" else 1 / tau
    lg, lh = [(z[~train] * scale).log_softmax(-1) for z in (g, h)]
    def teach(teacher, student):
        target = teacher if joint_targets else teacher.detach()
        return -(target.exp() * student).sum(-1)
    w = c[~train]
    mutual = (w * teach(lg, lh) + (1 - w) * teach(lh, lg)).mean()
    return alpha * supervised + (1 - alpha) * mutual


def dataset(name):
    if name == "toy":
        ids = np.arange(48)
        return (torch.eye(3)[torch.from_numpy(ids % 3)],
                np.stack((ids, (ids + 3) % len(ids))), torch.from_numpy(ids % 3),
                torch.from_numpy(ids < 24), torch.from_numpy((ids >= 24) & (ids < 36)),
                torch.from_numpy(ids >= 36))
    if name.endswith(".npz"):
        with np.load(name, allow_pickle=False) as d:
            return (torch.from_numpy(d["x"]).float(), d["edge_index"],
                    torch.from_numpy(d["y"]).long().flatten(),
                    *(torch.from_numpy(d[k]).bool() for k in
                      ("train_mask", "val_mask", "test_mask")))
    if name == "flickr":
        from torch_geometric.datasets import Flickr
        d = Flickr(root="data/Flickr")[0]
        return d.x, d.edge_index.numpy(), d.y.flatten(), d.train_mask, d.val_mask, d.test_mask
    if name in ("ogbn-arxiv", "ogbn-products"):
        from ogb.nodeproppred import NodePropPredDataset
        data = NodePropPredDataset(name=name, root="data")
        graph, labels = data[0]
        splits = data.get_idx_split()
        masks = []
        for k in ("train", "valid", "test"):
            mask = torch.zeros(len(labels), dtype=torch.bool)
            mask[splits[k]] = True
            masks.append(mask)
        return (torch.from_numpy(graph["node_feat"]).float(), graph["edge_index"],
                torch.from_numpy(labels).long().flatten(), *masks)
    raise ValueError("Use toy, flickr, ogbn-arxiv, ogbn-products or a split .npz")


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x, edges, y, tr, va, te = dataset(args.data)
    masks = (tr, va, te)
    if (x.ndim != 2 or len(x) != len(y) or
            any(m.shape != y.shape or not m.any() for m in masks) or
            (tr & va | va & te | tr & te).any() or (y[tr | va | te] < 0).any()):
        raise ValueError("Check features, labels and disjoint nonempty splits")
    device = torch.device(args.device)
    graph = operators(edges, len(x), device)
    x, y, tr, va, te = [v.to(device) for v in (x, y, tr, va, te)]
    model = MoGL(x.size(1), int(y.max()) + 1, args.width, args.depth,
                 args.dropout, args.full_basis).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def accuracy(p, mask):
        return (p[mask].argmax(-1) == y[mask]).float().mean().item()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = clock()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(x, graph), y, tr, args.alpha, args.tau,
                         args.temperature, args.joint_targets)
        loss.backward()
        optimizer.step()
        times.append(clock() - start)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        model.eval()
        with torch.no_grad():
            val = accuracy(predict(*model(x, graph)), va)
        if val > best:
            best, selected = val, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - selected >= args.patience:
            break
    model.load_state_dict(state)
    with torch.inference_mode():
        predict(*model(x, graph))
        start = clock()
        for _ in range(5):
            p = predict(*model(x, graph))
        inference = (clock() - start) * 200
    report = dict(config=vars(args), torch_version=str(torch.__version__),
                  best_epoch=selected, val_accuracy=best, test_accuracy=accuracy(p, te),
                  parameters=sum(t.numel() for t in model.parameters()),
                  train_ms_median=1000 * np.median(times[1:] or times),
                  inference_ms_mean=inference,
                  peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                        if device.type == "cuda" else None))
    if args.save:
        torch.save(dict(model=state, report=report), args.save)
    print(json.dumps(report, indent=2))


def check():
    """Deterministic CPU regression tests. Raise on any discrepancy."""
    torch.manual_seed(42)
    close = torch.testing.assert_close
    graph = operators(np.array([[0, 1, 1], [1, 2, 1]]), 4)
    raw, one, two = [m.to_dense() for m in graph]
    close(raw.sum(), torch.tensor(4.))
    close(one[0, 1], torch.tensor(2 ** -.5))
    close(two, torch.tensor([[0., 0, 1, 0], [0., 0, 0, 0],
                             [1., 0, 0, 0], [0., 0, 0, 0]]))
    for full in (True, False):
        b = Spline(1, 2, full).basis(torch.linspace(-15, 15, 100))
        close(b.sum(-1), torch.ones(100))
        assert b.shape[-1] == 7 + full and b.min() >= 0
    x = torch.randn(4, 3)
    model = MoGL(3, 2, 5, 2, 0)
    g, h, c = model(x, graph)
    assert not torch.allclose(g, model.local(x, raw * 0))
    close(predict(g, h, c).sum(1), torch.ones(4))
    close(predict(g, h, c * 0), h.softmax(-1))
    close(predict(g, h, c * 0 + 1), g.softmax(-1))
    tr = torch.tensor([True, True, False, False])
    y = torch.tensor([0, 1, -1, -1])
    out = (g, h, c)
    loss = objective(out, y, tr)
    close(loss, objective(out, y.abs(), tr))
    loss.backward()
    for module in model.children():
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert model.local.eps.grad.abs().sum() > 0
    for mode, scale in (("multiply", .5), ("divide", 2.)):
        for weight in (0, 1):
            a, b = [v.detach().requires_grad_() for v in (g, h)]
            teacher, student = (a, b) if weight else (b, a)
            kd = objective((a, b, torch.full_like(c, weight)), y, tr, 0, .5, mode)
            expected = F.cross_entropy(student[~tr] * scale,
                                       (teacher[~tr] * scale).softmax(-1))
            close(kd, expected)
            kd.backward()
            close(teacher.grad, torch.zeros_like(teacher))
            assert student.grad[~tr].abs().sum() > 0
    print("MoGL checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="toy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save")
    parser.add_argument("--temperature", choices=["multiply", "divide"], default="multiply")
    for flag in ("full-basis", "joint-targets", "check"):
        parser.add_argument("--" + flag, action="store_true")
    for key, default in dict(width=32, depth=2, dropout=.5, epochs=100, seed=2023,
                             alpha=.5, tau=.7, lr=.001, patience=20).items():
        parser.add_argument("--" + key, type=type(default), default=default)
    args = parser.parse_args()
    if min(args.epochs, args.width, args.depth, args.patience) < 1:
        parser.error("epochs, width, depth and patience must be positive")
    if args.check:
        check()
    else:
        run(args)
