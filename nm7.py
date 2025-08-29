import numpy as np
from numpy.linalg import solve, norm

def inverse_power_method(A, tol=1e-6, max_iter=1000):
    n = A.shape[0]
    x = np.ones(n)
    x /= norm(x)
    mu_old = 0.0

    for iteration in range(max_iter):
        y = solve(A, x)        # solve A y = x
        mu = norm(y)
        x = y / mu
        
        if abs(1/mu - 1/mu_old) < tol:
            break
        mu_old = mu

    smallest_eig = 1 / mu
    return smallest_eig, x

if __name__ == "__main__":
    # Matrix from Example 27.8 
    A = np.array([[0.422, 0.281, 0.141],
                  [0.281, 0.562, 0.281],
                  [0.141, 0.281, 0.422]])
    
    lambda_min, eigenvec = inverse_power_method(A)
    print(f"Smallest eigenvalue ≈ {lambda_min:.6f}")
    print("Corresponding eigenvector (normalized):")
    print(eigenvec / norm(eigenvec))
print("Submitted by: Aakriti Guragain")