import numpy as np
import streamlit as st

from perceptron import Perceptron, X_default, y_default
from visualization import plot_step


def make_random_dataset(n_samples, seed):
    rng = np.random.default_rng(seed)
    w_true = rng.standard_normal(2)
    X = rng.uniform(-5, 5, size=(n_samples, 2))
    y = np.where(X @ w_true >= 0, 1.0, -1.0)
    return X.tolist(), y.tolist()


def n(v):
    """Format a number as int if whole, else 2 decimal places."""
    return str(int(v)) if v == int(v) else f"{v:.2f}"


def show_calculations(X, y, history, step_idx, lr):
    step = history[step_idx]
    xi = np.array(X[step["sample"]], dtype=float)
    yi = float(y[step["sample"]])

    if step_idx > 0:
        w_pre = np.array(history[step_idx - 1]["w"])
        w0_pre = history[step_idx - 1]["w0"]
    else:
        w_pre = np.zeros(2)
        w0_pre = 0.0

    w_post = np.array(step["w"])
    w0_post = step["w0"]

    st.markdown(
        f"**Decision boundary** &nbsp; $w_1 x_1 + w_2 x_2 + w_0 = 0$  \n"
        f"**Classifier** &nbsp; $\\hat{{y}} = \\text{{sign}}(w_1 x_1 + w_2 x_2 + w_0)$  \n"
        f"**Weights** &nbsp; $w = [{n(w_pre[0])},\\ {n(w_pre[1])}]$, $w_0 = {n(w0_pre)}$"
    )

    st.markdown("**Update rule**")
    st.latex(
        r"\begin{cases}"
        r"\text{no update} & \text{if } y(w \cdot x + w_0) > 0 \\"
        r"w_j \leftarrow w_j + \alpha \cdot y \cdot x_j & \text{if } y(w \cdot x + w_0) \leq 0 \\"
        r"w_0 \leftarrow w_0 + \alpha \cdot y &"
        r"\end{cases}"
    )

    dot = w_pre[0] * xi[0] + w_pre[1] * xi[1] + w0_pre
    result = yi * dot
    st.markdown("**Classification check** &nbsp; $y(w \\cdot x + w_0) \\leq 0\\ ?$")
    st.latex(
        rf"{n(yi)} \cdot ({n(w_pre[0])} \cdot {n(xi[0])} + {n(w_pre[1])} \cdot {n(xi[1])} + {n(w0_pre)}) = {n(result)}"
    )

    if step["misclassified"]:
        st.error("Point misclassified — weights updated")
        st.markdown(
            f"$w_1:\\  {n(w_pre[0])} + {n(lr)} \\cdot {n(yi)} \\cdot {n(xi[0])} = {n(w_post[0])}$  \n"
            f"$w_2:\\  {n(w_pre[1])} + {n(lr)} \\cdot {n(yi)} \\cdot {n(xi[1])} = {n(w_post[1])}$  \n"
            f"$w_0:\\  {n(w0_pre)} + {n(lr)} \\cdot {n(yi)} = {n(w0_post)}$"
        )
    else:
        st.success("Point correctly classified — no update")
        st.markdown(
            f"$w_1 = {n(w_pre[0])}$  \n"
            f"$w_2 = {n(w_pre[1])}$  \n"
            f"$w_0 = {n(w0_pre)}$"
        )


# ── Font sizes ────────────────────────────────────────────────────────────────
FONT_SIZE = 17       # px — body text, sidebar, alerts, metrics
PLOT_FONT_SIZE = 7   # pt — matplotlib title and tick labels

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Perceptron Training", layout="wide")
st.markdown(f"""
<style>
    section[data-testid="stSidebar"] {{ font-size: {FONT_SIZE}px; }}
    section[data-testid="stSidebar"] h1 {{ font-size: {FONT_SIZE + 4}px; }}
    .stMarkdown p, .stMarkdown li {{ font-size: {FONT_SIZE}px; }}
    .stAlert p {{ font-size: {FONT_SIZE}px; }}
    [data-testid="stMetricLabel"] {{ font-size: {FONT_SIZE - 1}px; }}
    [data-testid="stMetricValue"] {{ font-size: {FONT_SIZE + 4}px; }}
    h3 {{ font-size: {FONT_SIZE + 3}px !important; margin-bottom: 4px !important; }}
    .stLatex {{ margin-top: 0rem; margin-bottom: 0rem; }}
</style>
""", unsafe_allow_html=True)
st.markdown("### Perceptron — decision boundary training")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Dataset")
    dataset_choice = st.radio("Source", ["Example (fixed)", "Random"])

    X, y = X_default, y_default
    if dataset_choice == "Random":
        n_samples = st.slider("Samples", 6, 30, 10)
        seed = st.number_input("Random seed", value=42, step=1)
        X, y = make_random_dataset(n_samples, int(seed))

    st.header("Training")
    epochs = st.slider("Max epochs", 1, 20, 5)
    lr = st.select_slider("Learning rate", options=[0.1, 0.5, 1.0, 2.0], value=1.0)

    st.divider()
    st.markdown(
        "**About the perceptron**\n\n"
        "The perceptron is a binary linear classifier. "
        "It iterates over training samples one at a time. "
        "For each sample it computes $\\hat{y} = \\text{sign}(w \\cdot x + w_0)$. "
        "If the prediction is wrong, the weight vector is nudged toward the correct side "
        "by adding $y \\cdot x$ to $w$ and $y$ to $w_0$. "
        "Training stops when a full epoch passes with no errors (convergence)."
    )

# ── Train ─────────────────────────────────────────────────────────────────────
@st.cache_data
def train(X, y, epochs, lr):
    model = Perceptron().fit(X, y, epochs=epochs, lr=lr)
    return model.history, model.w.tolist(), float(model.w0)

history, final_w, final_w0 = train(tuple(map(tuple, X)), tuple(y), epochs, lr)

# ── Step slider ───────────────────────────────────────────────────────────────
total_steps = len(history)
step = st.slider("Training step", 0, total_steps - 1, 0)

# ── Main layout: plot | calculations ─────────────────────────────────────────
col_plot, col_info = st.columns([3, 2])

with col_plot:
    fig = plot_step(X, y, history, step, font_size=PLOT_FONT_SIZE)
    st.pyplot(fig, width="content")

with col_info:
    show_calculations(X, y, history, step, lr)
