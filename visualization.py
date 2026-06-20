import matplotlib
if __name__ == "__main__":
    matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np


def _grid(X):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    return x_min, x_max, y_min, y_max, xx, yy


def _draw(ax, X, y, step, x_min, x_max, y_min, y_max, xx, yy):
    ax.clear()
    w, w0 = step["w"], step["w0"]
    x_range = np.linspace(x_min, x_max, 200)

    # Background shading
    Z = w0 + w[0] * xx + w[1] * yy
    ax.contourf(xx, yy, Z, levels=[Z.min(), 0, Z.max()],
                colors=["#ff9999", "#9999ff"], alpha=0.25)

    # Decision boundary
    if w[1] != 0:
        ax.plot(x_range, -(w0 + w[0] * x_range) / w[1], "g--", lw=1.5)
    elif w[0] != 0:
        ax.axvline(-w0 / w[0], color="g", linestyle="--", lw=1.5)

    # Data points — highlight current sample with thick black edge
    point_colors = ["#3355ff" if label == 1 else "#ff3333" for label in y]
    edges = ["black" if j == step["sample"] else "white" for j in range(len(X))]
    ax.scatter(X[:, 0], X[:, 1], c=point_colors, edgecolors=edges,
               linewidths=2, s=90, zorder=3)

    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)

    status = "misclassified — weights updated" if step["misclassified"] else "correctly classified"
    ax.set_title(
        f"Epoch {step['epoch'] + 1}  ·  Sample {step['sample']}  ·  {status}\n"
        f"w = [{w[0]:.2f}, {w[1]:.2f}]   w₀ = {w0:.2f}"
    )


def plot_step(X, y, history, step_idx):
    """Return a matplotlib Figure for a single training step (Streamlit-ready)."""
    X = np.array(X, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 5))
    _draw(ax, X, y, history[step_idx], *_grid(X))
    return fig


def make_animation(X, y, history, interval=700):
    """Return (fig, FuncAnimation) over the full training history."""
    X = np.array(X, dtype=float)
    bounds = _grid(X)
    fig, ax = plt.subplots(figsize=(6, 5))

    def update(i):
        _draw(ax, X, y, history[i], *bounds)

    anim = animation.FuncAnimation(
        fig, update, frames=len(history), interval=interval, repeat=False
    )
    return fig, anim


if __name__ == "__main__":
    from perceptron import Perceptron, X_default, y_default

    model = Perceptron().fit(X_default, y_default)
    X_arr = np.array(X_default, dtype=float)

    fig, anim = make_animation(X_arr, y_default, model.history)
    print(f"Saving animation ({len(model.history)} frames)...")
    anim.save("outputs/perceptron_training.gif", writer="pillow", fps=2)
    print("Saved to outputs/perceptron_training.gif")
    plt.show()
