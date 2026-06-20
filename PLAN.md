# Project Plan — linear_class_learn

A portfolio project that animates the training process of linear classification algorithms, making the movement of the decision boundary visible step by step.

**Deployment target:** Streamlit Community Cloud → linked from datascienceportfol.io

---

## Phase 1 — Project setup
- [x] Repository created
- [x] `.gitignore` configured
- [x] `CLAUDE.md` initialized
- [ ] `requirements.txt` added
- [ ] `README.md` expanded with project description and live link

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
