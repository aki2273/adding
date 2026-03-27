import argparse
import os
import sys
import types

import numpy as np
import torch
from torch import nn

from data import build_dataloader, build_digitadd_dataset, build_modadd_datasets
from model import SpatialGraphNet
from utils import ensure_dir, get_device, save_json, seed_everything, timestamp
from viz import depth_bin_representations

def _force_tensorboard_no_tensorflow() -> None:
    """
    TensorBoard will import TensorFlow if it is installed, via tensorboard.compat.
    This can cause noisy warnings or version conflicts in PyTorch-only projects.

    TensorBoard supports a stub TensorFlow implementation when `tensorboard.compat.notf`
    is importable. We inject a sentinel module to force the stub and avoid importing TF.
    """
    sys.modules.setdefault("tensorboard.compat.notf", types.ModuleType("tensorboard.compat.notf"))


def _make_summary_writer(log_dir: str, disabled: bool):
    if disabled:
        return None
    try:
        _force_tensorboard_no_tensorflow()
        from torch.utils.tensorboard import SummaryWriter  # noqa: WPS433

        return SummaryWriter(log_dir=log_dir)
    except Exception as exc:
        print(f"TensorBoard disabled (failed to init SummaryWriter): {exc}")
        return None


def evaluate(model: SpatialGraphNet, loader, device):
    ce = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb, zb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            zb = zb.to(device)
            logits, _, _, _ = model(xb, yb)
            loss = ce(logits, zb)
            total_loss += loss.item() * xb.size(0)
            total_correct += (logits.argmax(dim=1) == zb).sum().item()
            total += xb.size(0)
    return total_loss / total, total_correct / total




def _log_embedding(writer, tag: str, pooled, labels, step: int) -> None:
    metadata = [str(int(v)) for v in labels.tolist()]
    writer.add_embedding(
        pooled.detach().cpu(),
        metadata=metadata,
        tag=tag,
        global_step=step,
    )


def _parse_bool(value: str) -> bool:
    value = value.strip().lower()
    if value in {"y", "yes", "true", "1"}:
        return True
    if value in {"n", "no", "false", "0"}:
        return False
    raise ValueError("Expected yes/no")


def _prompt_for_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> argparse.Namespace:
    actions_by_dest = {a.dest: a for a in parser._actions if getattr(a, "dest", None)}

    def prompt_one(dest: str) -> None:
        action = actions_by_dest[dest]
        current = getattr(args, dest)
        if action.help:
            print(f"{dest}: {action.help}")
        prompt = f"{dest}"
        if action.choices:
            prompt += f" {list(action.choices)}"
        prompt += f" [current: {current}]: "
        while True:
            resp = input(prompt).strip()
            if resp == "":
                return
            try:
                if isinstance(action, argparse._StoreTrueAction):
                    value = _parse_bool(resp)
                elif action.type:
                    value = action.type(resp)
                else:
                    value = resp
                if action.choices and value not in action.choices:
                    raise ValueError(f"Choose one of {list(action.choices)}")
                setattr(args, dest, value)
                return
            except Exception as exc:
                print(f"Invalid value: {exc}")

    print("Interactive training config (press Enter to keep current value).")
    # Only ask about task, activation, and batch size - other core params are fixed.
    for dest in [
        "task",
        "activation",
        "batch_size",
    ]:
        prompt_one(dest)

    # Skip regularization, graph updates - use defaults

    # Sensible defaults for logging/viz; ask only if user wants to change them.
    print("\nLogging/visualization (optional):")
    change_viz = input("Change viz/TensorBoard settings? [y/N]: ").strip()
    if change_viz and _parse_bool(change_viz):
        for dest in [
            "viz_every",
            "viz_n",
            "bins",
            "log_every",
            "no_tensorboard",
        ]:
            prompt_one(dest)

    print("\nRun/output (optional):")
    change_misc = input("Change seed/output paths? [y/N]: ").strip()
    if change_misc and _parse_bool(change_misc):
        for dest in ["seed", "outdir", "run_name", "active_gate_thresh"]:
            prompt_one(dest)

    return args


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = get_device(require_cuda=True)

    run_name = args.run_name or f"run_{timestamp()}"
    run_dir = ensure_dir(os.path.join(args.outdir, run_name))
    tb_dir = ensure_dir(os.path.join(run_dir, "tb"))
    # Keep a stable `runs/latest/` directory to avoid TensorBoard/plugin watchers
    # breaking when "latest" changes (symlinks on /mnt/* are often unreliable).
    latest_dir = ensure_dir(os.path.join(args.outdir, "latest"))
    with open(os.path.join(latest_dir, "TARGET_RUN.txt"), "w", encoding="utf-8") as f:
        f.write(run_dir)
    with open(os.path.join(args.outdir, "LATEST_RUN.txt"), "w", encoding="utf-8") as f:
        f.write(run_dir)

    save_json(os.path.join(run_dir, "config.json"), vars(args))

    if args.task == "modadd":
        train_ds, test_ds = build_modadd_datasets(args.p, args.train_frac, args.seed)
        vocab_size = args.p
        output_dim = args.p
    else:
        train_ds = build_digitadd_dataset()
        test_ds = train_ds
        vocab_size = 10
        output_dim = 19

    train_loader = build_dataloader(train_ds, args.batch_size, shuffle=True)
    test_loader = build_dataloader(test_ds, args.batch_size, shuffle=False)

    model = SpatialGraphNet(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.nmax,
        output_dim=output_dim,
        k=args.k,
        cube_size=args.cube_size,
        radius=args.radius,
        activation=args.activation,
    ).to(device)
    model.update_graph()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    ce = nn.CrossEntropyLoss()

    writer = _make_summary_writer(tb_dir, disabled=args.no_tensorboard)

    metrics_path = os.path.join(run_dir, "metrics.csv")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(
            "epoch,train_loss,train_acc,test_loss,test_acc,edge,wire,back,delay,pos_prior,"
            "neuron_cost,active_neurons,active_edges,avg_wire_len,depth_mean,depth_var\n"
        )

    for epoch in range(1, args.epochs + 1):
        if args.graph_every > 0 and epoch % args.graph_every == 0:
            model.update_graph()

        model.train()
        running = 0.0
        running_ce = 0.0
        for xb, yb, zb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            zb = zb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _, _, _ = model(xb, yb)
            ce_loss = ce(logits, zb)

            regs = model.regularizers()
            edge = regs["edge"]
            wire = regs["wire"]
            back = regs["back"]
            neuron_cost = regs["neuron"]
            pos_prior = regs["pos_prior"]
            delay = wire / args.delay_v

            loss = (
                ce_loss
                + args.lambda_edge * edge
                + args.lambda_wire * wire
                + args.lambda_back * back
                + args.lambda_neuron * neuron_cost
                + args.lambda_delay * delay
                + args.lambda_pos * pos_prior
            )

            loss.backward()
            optimizer.step()

            running += loss.item() * xb.size(0)
            running_ce += ce_loss.item() * xb.size(0)

        train_loss = running / len(train_loader.dataset)
        train_ce = running_ce / len(train_loader.dataset)
        _, train_acc = evaluate(model, train_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)

        regs_eval = model.regularizers()
        edge = regs_eval["edge"].item()
        wire = regs_eval["wire"].item()
        back = regs_eval["back"].item()
        neuron_cost = regs_eval["neuron"].item()
        pos_prior = regs_eval["pos_prior"].item()
        delay = wire / args.delay_v

        active_neurons = model.active_neuron_count(args.active_gate_thresh)
        active_edges = model.active_edge_count(args.edge_thresh)
        avg_wire_len = model.average_wire_length(args.edge_thresh)
        depth_mean, depth_var = model.depth_stats()

        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{train_loss:.6f},{train_acc:.4f},{test_loss:.6f},{test_acc:.4f},"
                f"{edge:.4f},{wire:.4f},{back:.4f},{delay:.4f},{pos_prior:.4f},{neuron_cost:.4f},"
                f"{active_neurons},{active_edges},{avg_wire_len:.4f},{depth_mean:.4f},{depth_var:.4f}\n"
            )

        if writer and args.log_every > 0 and epoch % args.log_every == 0:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/test", test_loss, epoch)
            writer.add_scalar("acc/train", train_acc, epoch)
            writer.add_scalar("acc/test", test_acc, epoch)
            writer.add_scalar("regularizers/edge", edge, epoch)
            writer.add_scalar("regularizers/wire", wire, epoch)
            writer.add_scalar("regularizers/back", back, epoch)
            writer.add_scalar("regularizers/delay", delay, epoch)
            writer.add_scalar("regularizers/pos_prior", pos_prior, epoch)
            writer.add_scalar("regularizers/neuron", neuron_cost, epoch)
            writer.add_scalar("graph/active_neurons", active_neurons, epoch)
            writer.add_scalar("graph/active_edges", active_edges, epoch)
            writer.add_scalar("graph/avg_wire_len", avg_wire_len, epoch)
            writer.add_scalar("depth/mean", depth_mean, epoch)
            writer.add_scalar("depth/var", depth_var, epoch)

            gates = model._gates().detach().cpu()
            edge_weights = model.edge_weight_values().detach().cpu()
            writer.add_histogram("gates", gates, epoch)
            writer.add_histogram("edges", edge_weights, epoch)

        print(
            f"epoch {epoch:04d} | train {train_ce:.4f}/{train_acc:.3f} | "
            f"test {test_loss:.4f}/{test_acc:.3f} | edge {edge:.2f} | wire {wire:.2f} | "
            f"back {back:.2f} | neuron {neuron_cost:.2f} | active {active_neurons}"
        )

        if args.prune_every > 0 and epoch % args.prune_every == 0:
            model.prune(gate_thresh=args.prune_gate, edge_thresh=args.edge_thresh)

        if args.viz_every > 0 and epoch % args.viz_every == 0:
            model.eval()
            with torch.no_grad():
                # Train batch for embeddings
                xb, yb, zb = next(iter(train_loader))
                xb = xb[: args.viz_n].to(device)
                yb = yb[: args.viz_n].to(device)
                zb = zb[: args.viz_n]
                _, train_hidden, train_gates, train_positions = model(xb, yb)
                train_labels = zb

                # Test batch for embeddings
                xb, yb, zb = next(iter(test_loader))
                xb = xb[: args.viz_n].to(device)
                yb = yb[: args.viz_n].to(device)
                zb = zb[: args.viz_n]
                _, test_hidden, test_gates, test_positions = model(xb, yb)
                test_labels = zb

                if writer:
                    # Log test embeddings
                    pooled_test = depth_bin_representations(
                        test_hidden, test_gates, test_positions, args.bins, args.cube_size
                    )[1]
                    _log_embedding(
                        writer, "test_embeddings", pooled_test, test_labels, epoch
                    )

                    # Log train embeddings
                    pooled_train = depth_bin_representations(
                        train_hidden, train_gates, train_positions, args.bins, args.cube_size
                    )[1]
                    _log_embedding(
                        writer, "train_embeddings", pooled_train, train_labels, epoch
                    )

                    # Log 3D mesh of neuron positions with enhanced visibility
                    pos = train_positions.detach().cpu()  # (N, 3)
                    g = train_gates.detach().cpu().clamp(0.0, 1.0)  # (N,)
                    n_neurons = pos.shape[0]
                    
                    # Create small octahedra around each point to make them visible
                    # Octahedron has 6 vertices and 8 faces per point
                    point_size = 0.12  # 20% larger than typical 0.1 base
                    offsets = torch.tensor([
                        [point_size, 0, 0], [-point_size, 0, 0],
                        [0, point_size, 0], [0, -point_size, 0],
                        [0, 0, point_size], [0, 0, -point_size],
                    ])  # (6, 3)
                    
                    # Expand positions: each neuron gets 6 vertices
                    verts = pos.unsqueeze(1) + offsets.unsqueeze(0)  # (N, 6, 3)
                    verts = verts.reshape(1, -1, 3)  # (1, N*6, 3)
                    
                    # Octahedron faces (8 triangles per point)
                    base_faces = torch.tensor([
                        [0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2],
                        [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5],
                    ])  # (8, 3)
                    face_offsets = torch.arange(n_neurons).unsqueeze(1).unsqueeze(2) * 6
                    faces = (base_faces.unsqueeze(0) + face_offsets).reshape(1, -1, 3)
                    
                    # Viridis-style colormap: low gate=purple, high gate=yellow-green
                    # Each neuron's 6 vertices share the same color
                    r = (0.27 + 0.73 * g)  # purple→yellow
                    gr = (0.0 + 0.9 * g)   # dark→bright
                    b = (0.53 - 0.23 * g)  # purple→green
                    neuron_colors = torch.stack([r, gr, b], dim=1)  # (N, 3)
                    vert_colors = neuron_colors.unsqueeze(1).expand(-1, 6, -1)  # (N, 6, 3)
                    vert_colors = (vert_colors.reshape(1, -1, 3) * 255).to(torch.uint8)
                    
                    writer.add_mesh("neuron_mesh", verts, colors=vert_colors, faces=faces, global_step=epoch)

    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    if writer:
        writer.close()
    print(f"saved model to {run_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Spatial self-structuring grokking net")
    parser.add_argument(
        "--task",
        choices=["modadd", "digitadd"],
        default="modadd",
        help="Task: modular addition or digit addition sanity check.",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=97,
        help="Prime modulus for modadd (number of classes).",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.2,
        help="Fraction of pairs used for training (modadd only).",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=32,
        help="Embedding dimension for x and y symbols.",
    )
    parser.add_argument(
        "--nmax",
        type=int,
        default=512,
        help="Number of candidate hidden neurons in the substrate.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=8,
        help="k nearest neighbors per hidden node (graph sparsity).",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.0,
        help="Optional radius cutoff for graph edges (0 disables).",
    )
    parser.add_argument(
        "--cube-size",
        type=float,
        default=10.0,
        help="Size of the 3D substrate cube (0..cube-size).",
    )
    parser.add_argument(
        "--activation",
        choices=["tanh", "relu", "gelu"],
        default="tanh",
        help="Hidden activation function.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10000,
        help="Training epochs (grokking often needs long runs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for training and evaluation.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Learning rate for Adam.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="Adam weight decay (helps grokking).",
    )
    parser.add_argument(
        "--lambda-neuron",
        type=float,
        default=1e-2,
        help="Penalty on active neurons (sum of gates).",
    )
    parser.add_argument(
        "--lambda-edge",
        type=float,
        default=1e-4,
        help="L1 edge sparsity penalty on weights.",
    )
    parser.add_argument(
        "--lambda-wire",
        type=float,
        default=1e-3,
        help="Wire length penalty proportional to distance.",
    )
    parser.add_argument(
        "--lambda-back",
        type=float,
        default=1e-3,
        help="Backward-edge penalty for violating depth ordering.",
    )
    parser.add_argument(
        "--lambda-delay",
        type=float,
        default=0.0,
        help="Optional delay penalty proportional to distance / v.",
    )
    parser.add_argument(
        "--lambda-pos",
        type=float,
        default=1e-3,
        help="Position spread prior to prevent neuron clumping under wire penalties.",
    )
    parser.add_argument(
        "--delay-v",
        type=float,
        default=1.0,
        help="Signal velocity for delay cost (larger = smaller delay).",
    )
    parser.add_argument(
        "--graph-every",
        type=int,
        default=5,
        help="Recompute kNN graph every N epochs.",
    )
    parser.add_argument(
        "--prune-every",
        type=int,
        default=0,
        help="Prune gates/edges every N epochs (0 disables).",
    )
    parser.add_argument(
        "--prune-gate",
        type=float,
        default=0.05,
        help="Gate threshold for pruning neurons.",
    )
    parser.add_argument(
        "--edge-thresh",
        type=float,
        default=0.01,
        help="Edge magnitude threshold for pruning and stats.",
    )
    parser.add_argument(
        "--active-gate-thresh",
        type=float,
        default=0.5,
        help="Gate threshold for counting active neurons.",
    )
    parser.add_argument(
        "--viz-every",
        type=int,
        default=50,
        help="Log TensorBoard embeddings/mesh every N epochs (0 disables).",
    )
    parser.add_argument(
        "--viz-n",
        type=int,
        default=256,
        help="Number of samples for visualization batches.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=6,
        help="Number of depth bins for layer-style embeddings.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="TensorBoard scalar/histogram logging frequency.",
    )
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoard logging.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for all settings before training.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Skip interactive prompts and use CLI/defaults.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="runs",
        help="Output directory for runs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional run name (default uses timestamp).",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if not args.non_interactive and (args.interactive or len(sys.argv) == 1):
        args = _prompt_for_args(args, parser)
    train(args)
