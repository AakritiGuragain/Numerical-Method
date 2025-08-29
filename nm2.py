import numpy as np
import matplotlib.pyplot as plt

def cubic_spline_interpolation(x, y):
    n = len(x) - 1
    h = np.diff(x)

    # Step 1: Build the tridiagonal system
    A = np.zeros((n - 1, n - 1))
    rhs = np.zeros(n - 1)

    for i in range(1, n):
        A[i - 1, i - 1] = 2 * (h[i - 1] + h[i])
        if i - 2 >= 0:
            A[i - 1, i - 2] = h[i - 1]
        if i < n - 1:
            A[i - 1, i] = h[i]

        rhs[i - 1] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

    # Step 2: Solve for c (second derivatives)
    c = np.zeros(n + 1)
    if n > 1:
        c[1:n] = np.linalg.solve(A, rhs)

    # Step 3: Solve for coefficients a, b, d
    a = y[:-1]
    b = np.zeros(n)
    d = np.zeros(n)

    for i in range(n):
        b[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (2 * c[i] + c[i + 1]) / 3
        d[i] = (c[i + 1] - c[i]) / (3 * h[i])

    # Step 4: Store spline segments
    splines = []
    for i in range(n):
        splines.append((a[i], b[i], c[i], d[i], x[i]))

    return splines

def evaluate_spline(splines, x_eval):
    for a, b, c, d, xi in splines:
        if xi <= x_eval <= xi + 1e-5 or x_eval < xi:
            continue
        if x_eval < xi + 1e-5:
            dx = x_eval - xi
            return a + b * dx + c * dx**2 + d * dx**3
        if x_eval >= xi and x_eval <= xi + 1.0:
            dx = x_eval - xi
            return a + b * dx + c * dx**2 + d * dx**3
    return None

# Example
x = np.array([0, 1, 2, 3, 4])
y = np.array([0, 0.5, 2, 1.5, 0])

splines = cubic_spline_interpolation(x, y)

# Evaluate and plot
x_test = np.linspace(min(x), max(x), 200)
y_test = [evaluate_spline(splines, val) for val in x_test]

plt.plot(x, y, 'o', label='Data Points')
plt.plot(x_test, y_test, label='Cubic Spline')
plt.legend()
plt.title("Cubic Spline Interpolation")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()
print("Submitted by: Aakriti Guragain")