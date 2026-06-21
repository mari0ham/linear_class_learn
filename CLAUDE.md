# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`linear_class_learn` is a learning tool for visualizing and representing the training of linear classifiers.
This is a learning project for me, I want it to be simple and clear in every step so I can understand what is happening.

Inside `docs/PLAN.md` there is a description of the project development, goals and progress. Check and update this file every time changes are made.

## Setup & Commands

On Linux/WSL, install the Tk system package first:

```bash
sudo apt install python3-tk
```

Then create the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the perceptron example (step through with any key press):

```bash
python example/perceptron_0.py
```

Run the Streamlit app locally:

```bash
streamlit run app.py
```

## Coding standards

- Keep it simple. No over-engineering, no unnecessary defensive code, no extra features.
- Use latest library versions and idiomatic patterns.
- No emojis anywhere.
- When debugging: identify root cause with evidence before applying a fix.