import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np

# Perceptron learning algorithm implementation
# Initialize weights and parameters
w = [-3, 3]
w0 = -3
epochs = 1
errors = 0
with_offset = True

#X = [[-1, -1], [1, 0], [-1, 10]]
#y = [1, -1, 1]

#X = [[1, 0], [-1, 10], [-1, -1]]
#y = [-1, 1, 1]

X = [[-4, 2], [-2, 1], [-1, -1], [2, 2], [1, -2]]
y = [1, 1,-1,-1,-1]

# Plot settings
colors = ['blue' if label == 1 else 'red' for label in y]
x_vals, y_vals = zip(*X)
x_min, x_max = min(x_vals) - 1, max(x_vals) + 1
y_min, y_max = min(y_vals) - 1, max(y_vals) + 1
x_range = np.linspace(x_min, x_max, 100)
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
fig, ax = plt.subplots()
edge_colors = ['w' for _ in range(len(X))]


def classify(x,y):
    classifier_output = y*(sum(w[j] * x[j] for j in range(len(w))) + w0)
    classify_str = f"{y}*(({w[0]} * {x[0]}) + ({w[1]} * {x[1]}) + {w0}) = {classifier_output}"
    return classifier_output, classify_str

def plot_decision_boundary():
    ax.clear()
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    if w[1] != 0:
        boundary = -(w0 + w[0] * x_range) / w[1]
        ax.plot(x_range, boundary, 'g--', label='Decision boundary')
    else:
        ax.axvline(-w0 / w[0], color='g', linestyle='--', label='Decision boundary')
    ax.scatter(x_vals, y_vals, c=colors, edgecolors=edge_colors, linewidth=1.5)
    Z = w0 + w[0] * xx + w[1] * yy
    ax.contourf(xx, yy, Z, levels=[Z.min(), 0, Z.max()], colors=['red', 'blue'], alpha=0.15)
    ax.set_title('Perceptron Decision Boundary')
    ax.grid()
    ax.axhline(0, color='black', lw=0.5)
    ax.axvline(0, color='black', lw=0.5)
    ax.set_aspect('equal', adjustable='box')
    plt.draw()
    plt.waitforbuttonpress()


for epoch in range(epochs):
    for i in range(len(X)):
        print(f"X{i} = {X[i]}, y{i} = {y[i]}")
        print(f"Current weights: w = {w}, w0 = {w0}")
        edge_colors = ['k' if j == i else 'w' for j in range(len(X))]
        classifier_output, classify_str = classify(X[i], y[i])
        if classifier_output <= 0:
            print(f"Misclassified: {classify_str}")
            # If misclassified, update weights and bias
            w = [w[j] + y[i] * X[i][j] for j in range(len(w))]
            if with_offset:
                w0 += y[i]
            errors += 1
            print(f"Updated weights: w = {w}, w0 = {w0}")
            print(f"Total errors so far: {errors}\n")
        else:
            print(f"Correctly classified: {classify_str}\n")
        
        plot_decision_boundary()

print(f"Final weights: w = {w}, w0 = {w0} with {errors} total errors.")
plt.show()