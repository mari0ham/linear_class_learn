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


def _draw(ax, X, y, step, x_min, x_max, y_min, y_max, xx, yy, font_size=8):
    ax.clear()
    w, w0 = step["w"], step["w0"]
    x_range = np.linspace(x_min, x_max, 200)

    # Background shading — guard against all-zero weights at step 0
    Z = w0 + w[0] * xx + w[1] * yy
    z_min, z_max = Z.min(), Z.max()
    if z_min < z_max:
        levels = [z_min, 0, z_max] if z_min < 0 < z_max else [z_min, z_max]
        colors = ["#ff9999", "#9999ff"] if len(levels) == 3 else (
            ["#ff9999"] if z_max <= 0 else ["#9999ff"]
        )
        ax.contourf(xx, yy, Z, levels=levels, colors=colors, alpha=0.25)

    # Decision boundary
    if w[1] != 0:
        ax.plot(x_range, -(w0 + w[0] * x_range) / w[1], "g--", lw=1.5)
    elif w[0] != 0:
        ax.axvline(-w0 / w[0], color="g", linestyle="--", lw=1.5)

    # Data points — highlight current sample with thick black edge
    point_colors = ["#3355ff" if label == 1 else "#ff3333" for label in y]
    edges = ["black" if j == step["sample"] else "white" for j in range(len(X))]
    ax.scatter(X[:, 0], X[:, 1], c=point_colors, edgecolors=edges,
               linewidths=2, s=30, zorder=3)

    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=font_size - 2)

    xi = X[step["sample"]]
    yi = y[step["sample"]]
    fmt = lambda v: str(int(v)) if v == int(v) else f"{v:.2f}"
    ax.set_title(
        f"Epoch {step['epoch'] + 1}  ·  Sample {step['sample']}  ·  "
        f"x = [{fmt(xi[0])}, {fmt(xi[1])}]  ·  y = {fmt(yi)}",
        fontsize=font_size, pad=3
    )


def plot_step(X, y, history, step_idx, font_size=8):
    """Return a matplotlib Figure for a single training step (Streamlit-ready)."""
    X = np.array(X, dtype=float)
    bounds = _grid(X)
    fig, ax = plt.subplots(figsize=(3.0, 2.5), dpi=120)
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.08, right=0.97)
    _draw(ax, X, y, history[step_idx], *bounds, font_size=font_size)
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
