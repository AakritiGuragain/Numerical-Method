import numpy as np

def f(x):
    """Sample function: change as needed"""
    return np.sin(x)  # Example function

def romberg_derivative(f, x, h=1.0, max_level=5):
    """
    Estimates the derivative of f at point x using Romberg method.
    
    Args:
    f         : function to differentiate
    x         : point at which to estimate derivative
    h         : initial step size
    max_level : number of Romberg levels
    
    Returns:
    Romberg estimate of f'(x)
    """
    R = np.zeros((max_level, max_level))
    
    # First column: central difference approximations
    for i in range(max_level):
        h_i = h / (2 ** i)
        R[i, 0] = (f(x + h_i) - f(x - h_i)) / (2 * h_i)
    
    # Fill in Romberg extrapolation table
    for j in range(1, max_level):
        for i in range(j, max_level):
            R[i, j] = R[i, j - 1] + (R[i, j - 1] - R[i - 1, j - 1]) / (4**j - 1)

    return R[max_level - 1, max_level - 1], R  # Return estimate and table

# Sample Example:
x_val = np.pi / 4  # Point to estimate derivative
estimate, table = romberg_derivative(f, x_val)

# Exact derivative of sin(x) at pi/4 is cos(pi/4) = √2/2 ≈ 0.7071
print(f"Estimated derivative at x = {x_val} is: {estimate:.6f}")
print(f"Exact derivative: {np.cos(x_val):.6f}")
print("\nRomberg Table:")
for row in table:
    print("  ".join(f"{val:.6f}" for val in row if val != 0.0))
    print("Submitted by: Aakriti Guragain")