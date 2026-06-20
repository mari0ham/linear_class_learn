# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`linear_class_learn` is a learning tool for visualizing and representing the training of linear classifiers. The project is in its earliest stage — no source files exist yet beyond this file and the README.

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
