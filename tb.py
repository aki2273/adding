import os
import sys
import types


def _disable_dynamic_plugins() -> None:
    """
    Disable TensorBoard entrypoint-based plugins (group: `tensorboard_plugins`).

    Reason: some third-party plugins import TensorFlow directly (e.g.
    `tensorboard_plugin_3d`), which reintroduces TensorFlow/protobuf/CUDA warnings
    and can break in mixed environments. TensorBoard's built-in plugins (including
    the core Meshes plugin) still work.
    """
    try:
        import pkg_resources
    except Exception:
        return

    original_iter = pkg_resources.iter_entry_points

    def iter_entry_points(group, name=None):
        if group == "tensorboard_plugins":
            return []
        return original_iter(group, name=name)

    pkg_resources.iter_entry_points = iter_entry_points


def main() -> int:
    argv = sys.argv[1:]
    allow_dynamic = False
    if "--allow-dynamic-plugins" in argv:
        allow_dynamic = True
        argv = [a for a in argv if a != "--allow-dynamic-plugins"]
        sys.argv = [sys.argv[0], *argv]

    # Force TensorBoard to use its TensorFlow stub API even if TensorFlow is installed.
    sys.modules.setdefault("tensorboard.compat.notf", types.ModuleType("tensorboard.compat.notf"))
    if not allow_dynamic:
        _disable_dynamic_plugins()

    # Some third-party plugins may assume `<logdir>/latest` exists.
    # Create it when the logdir looks like a "runs" root to avoid noisy errors.
    logdir = None
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg.startswith("--logdir="):
            logdir = arg.split("=", 1)[1]
            break
        if arg == "--logdir" and i + 1 < len(argv):
            logdir = argv[i + 1]
            break
    if logdir and os.path.basename(os.path.normpath(logdir)) == "runs":
        latest = os.path.join(logdir, "latest")
        # If `runs/latest` is a broken symlink or file, replace it with a directory.
        if os.path.lexists(latest) and not os.path.isdir(latest):
            try:
                os.unlink(latest)
            except IsADirectoryError:
                pass
        os.makedirs(latest, exist_ok=True)

    from tensorboard import main as tb_main

    return tb_main.run_main()


if __name__ == "__main__":
    raise SystemExit(main())
