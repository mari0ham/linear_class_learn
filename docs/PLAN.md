# Project Plan — linear_class_learn

A portfolio project that animates the training process of linear classification algorithms, making the movement of the decision boundary visible step by step.

**Deployment target:** Streamlit Community Cloud → linked from datascienceportfol.io

## Development strategy

Deploy early, iterate often. The goal is to have a live public URL as soon as possible — even if the app is minimal — so the project is real in the portfolio from day one. Streamlit Cloud redeploys automatically on every push to GitHub, so there is no cost to shipping something simple first.

The phases below follow this order deliberately:
- Phases 1–2 happen locally: get the algorithm working and verified
- Phase 3 (visualization) and Phase 4 (Streamlit app) are built together incrementally, not sequentially — a basic plot in the app is enough to deploy
- Phase 5 (deployment) happens as soon as there is something minimal to show, not after Phase 4 is complete
- Phases 3–4 continue to be refined after the app is live

---

## Phase 1 — Project setup
- [x] Repository created
- [x] `.gitignore` configured
- [x] `CLAUDE.md` initialized
- [x] `requirements.txt` added

---

## Phase 2 — Perceptron core
- [x] Generate or load a linearly separable 2D dataset
- [x] Implement the perceptron learning rule (weights + bias update per sample)
- [x] Store the decision boundary state (w, b) after each update
- [x] Verify convergence on a simple toy dataset

---

## Phase 3 — Visualization
- [x] Static plot: data points colored by class, decision boundary line
- [x] Animate the boundary movement across training steps (matplotlib or Plotly)
- [x] Display current epoch, step, and weights on the plot
- [x] Export animation as `.gif` or `.mp4` for the README

---

## Phase 4 — Streamlit app
- [x] `app.py`: dataset controls (n_samples, noise, random seed)
- [x] Training controls (learning rate, max epochs)
- [x] Step-through slider or auto-play animation
- [x] Summary panel: final weights, number of steps to convergence

---

## Phase 5 — Deployment
- [x] `README.md` expanded with project description and live link
- [x] Connect repo to Streamlit Community Cloud
- [x] Confirm public URL works and add live link to `README.md`
- [x] Add project to datascienceportfol.io

---

## Phase 6 — Extensions (future)
- [ ] Logistic regression with gradient descent
- [ ] SVM (hard-margin)
- [ ] Side-by-side comparison of algorithms
- [ ] Non-linearly separable data + show failure modes


## Features

### App layout

The page uses `layout="wide"` with three zones:
- **Left sidebar** (`st.sidebar`): dataset and training controls, plus a brief description of the perceptron below a divider.
- **Main area — left column** (`col_plot`, ratio 3): step slider above, matplotlib plot below.
- **Main area — right column** (`col_info`, ratio 2): calculations panel (see below).
- **Summary row**: three `st.metric` cells (epochs run, weight updates, converged) and the final weights, below a divider.

Font sizes are controlled by two constants at the top of `app.py`:
- `FONT_SIZE` (px) — drives all Streamlit text via an injected `<style>` block.
- `PLOT_FONT_SIZE` (pt) — passed into `plot_step()` and applied to the matplotlib title and tick labels.

---

### Calculations panel (`col_info`)

Implemented in `show_calculations(X, y, history, step_idx, lr)` in `app.py`.

The pre-update weights for the current step are derived as `history[step_idx - 1]` (or zeros for step 0), because `history` stores weights **after** each step.

**Block 1 — static formulas (inline markdown, never change)**

Three lines in a single `st.markdown()` call:
```
Decision boundary   w₁x₁ + w₂x₂ + w₀ = 0
Classifier          ŷ = sign(w₁x₁ + w₂x₂ + w₀)
Weights             w = [w₁, w₂], w₀ = value        ← pre-update values
```

**Block 2 — update rule (always visible `st.latex` block)**

A `\begin{cases}` bracket showing both branches at all times:
```
{ no update                          if y(w·x + w₀) > 0
{ wⱼ ← wⱼ + α·y·xⱼ                 if y(w·x + w₀) ≤ 0
{ w₀ ← w₀ + α·y
```

**Block 3 — classification check**

Label and condition on the same line via inline markdown:
```
Classification check   y(w·x + w₀) ≤ 0 ?
```
Followed by a `st.latex` block showing the full numerical evaluation:
```
y · (w₁·x₁ + w₂·x₂ + w₀) = result
```

**Block 4 — status and applied update (always same height)**

Both branches render identically structured content to prevent layout shift:

- *Misclassified*: `st.error` box + 3-line `st.markdown` with the applied calculations:
  ```
  w₁: old + α·y·x₁ = new
  w₂: old + α·y·x₂ = new
  w₀: old + α·y    = new
  ```
- *Correct*: `st.success` box + 3-line `st.markdown` showing the unchanged values:
  ```
  w₁ = value
  w₂ = value
  w₀ = value
  ```

The three-line structure in both branches is intentional — it keeps the panel height constant as the slider moves, preventing the plot and panel from shifting position.