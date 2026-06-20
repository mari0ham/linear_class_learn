import numpy as np
import streamlit as st

from perceptron import Perceptron, X_default, y_default
from visualization import plot_step


def make_random_dataset(n_samples, seed):
    rng = np.random.default_rng(seed)
    # Random separating hyperplane through the origin
    w_true = rng.standard_normal(2)
    X = rng.uniform(-5, 5, size=(n_samples, 2))
    y = np.where(X @ w_true >= 0, 1.0, -1.0)
    return X.tolist(), y.tolist()


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Perceptron Training", layout="centered")
st.title("Perceptron — decision boundary training")
st.caption(
    "Each step shows one sample evaluation. "
    "Black outline = current sample. "
    "Weights update only on misclassification."
)

# ── Sidebar controls ─────────────────────────────────────────────────────────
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

# ── Train ─────────────────────────────────────────────────────────────────────
# Cache result so the slider doesn't retrain on every move
@st.cache_data
def train(X, y, epochs, lr):
    model = Perceptron().fit(X, y, epochs=epochs, lr=lr)
    return model.history, model.w.tolist(), float(model.w0)

history, final_w, final_w0 = train(tuple(map(tuple, X)), tuple(y), epochs, lr)

# ── Step slider ───────────────────────────────────────────────────────────────
total_steps = len(history)
step = st.slider("Training step", 0, total_steps - 1, 0)

fig = plot_step(X, y, history, step)
st.pyplot(fig, width="stretch")

# ── Summary ───────────────────────────────────────────────────────────────────
updates = sum(1 for s in history if s["misclassified"])
last_epoch = history[-1]["epoch"] + 1
converged = last_epoch < epochs

st.divider()
col1, col2, col3 = st.columns(3)
col1.metric("Epochs run", last_epoch)
col2.metric("Weight updates", updates)
col3.metric("Converged", "yes" if converged else "no")

st.markdown(
    f"**Final weights:** w = [{final_w[0]:.2f}, {final_w[1]:.2f}] &nbsp; w₀ = {final_w0:.2f}"
)
