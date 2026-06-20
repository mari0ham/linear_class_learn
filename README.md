# linear_class_learn

An interactive visualization of how linear classification algorithms learn — step by step.

**Live app:** _link coming after deployment_

---

## What it shows

The perceptron is one of the simplest linear classifiers. It learns by going through training samples one at a time: if a sample is misclassified, it nudges the decision boundary toward the correct side. This app makes that process visible.

Each step of the slider corresponds to one sample evaluation. The plot shows:
- Blue / red points — the two classes
- Black outline — the sample currently being evaluated
- Green dashed line — the current decision boundary
- Shaded regions — which side of the boundary maps to which class

![Perceptron training animation](outputs/perceptron_training.gif)

## Run locally

```bash
sudo apt install python3-tk        # Linux/WSL only
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
perceptron.py      — learning rule, returns full training history
visualization.py   — plot_step() and make_animation() used by the app
app.py             — Streamlit interface
example/           — original step-through script (matplotlib, key-press navigation)
```
