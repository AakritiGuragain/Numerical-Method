def gauss_seidel(a, b, x0=None, tol=1e-6, max_iterations=100):
    n = len(a)
    x = x0 or [0.0] * n  # Initial guess
    for iteration in range(max_iterations):
        x_old = x.copy()

        print(f"Iteration {iteration + 1}")
        for i in range(n):
            sigma = sum(a[i][j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - sigma) / a[i][i]
            print(f"x[{i}] = {x[i]:.6f}")
        
        # Convergence check
        error = max(abs(x[i] - x_old[i]) for i in range(n))
        print(f"Error = {error:.6e}\n")
        if error < tol:
            break

    return x

# Example: Solve the system
a = [
    [4.0, 1.0, 1.0],
    [1.0, 3.0, 1.0],
    [2.0, 1.0, 5.0]
]

b = [7.0, -8.0, 6.0]

solution = gauss_seidel(a, b)
print("Final Solution:", solution)
print("Submitted by: Aakriti Guragain")
