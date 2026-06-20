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
- [ ] Generate or load a linearly separable 2D dataset
- [ ] Implement the perceptron learning rule (weights + bias update per sample)
- [ ] Store the decision boundary state (w, b) after each update
- [ ] Verify convergence on a simple toy dataset

---

## Phase 3 — Visualization
- [ ] Static plot: data points colored by class, decision boundary line
- [ ] Animate the boundary movement across training steps (matplotlib or Plotly)
- [ ] Display current epoch, step, and weights on the plot
- [ ] Export animation as `.gif` or `.mp4` for the README

---

## Phase 4 — Streamlit app
- [ ] `app.py`: dataset controls (n_samples, noise, random seed)
- [ ] Training controls (learning rate, max epochs)
- [ ] Step-through slider or auto-play animation
- [ ] Summary panel: final weights, number of steps to convergence

---

## Phase 5 — Deployment
- [ ] `README.md` expanded with project description and live link
- [ ] Connect repo to Streamlit Community Cloud
- [ ] Confirm public URL works
- [ ] Add live link to `README.md`
- [ ] Add project to datascienceportfol.io

---

## Phase 6 — Extensions (future)
- [ ] Logistic regression with gradient descent
- [ ] SVM (hard-margin)
- [ ] Side-by-side comparison of algorithms
- [ ] Non-linearly separable data + show failure modes
