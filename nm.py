import math


# 1. Newton-Raphson Method (Single Variable)


def f(x):
    return x * math.exp(x) - 0.1

def df(x):
    return math.exp(x) + x * math.exp(x)

def newton_raphson_single(x0, tol=1e-5, max_iter=100):
    print("\nNewton-Raphson Method (Single Variable):")
    for i in range(max_iter):
        fx = f(x0)
        dfx = df(x0)
        if dfx == 0:
            print("Zero derivative. No solution found.")
            return None
        x1 = x0 - fx / dfx
        ea = abs((x1 - x0) / x1) * 100
        print(f"Iter {i+1}: x = {x1:.5f}, f(x) = {fx:.5f}, ea = {ea:.2f}%")
        if ea < tol * 100:
            break
        x0 = x1
    return x1


# 2. Newton-Raphson Method (Two Variables)


def f1(x, y):
    return x**2 + y**2 - 4

def f2(x, y):
    return x * y - 1

def newton_raphson_two_var(x0, y0, tol=1e-5, max_iter=100):
    print("\nNewton-Raphson Method (Two Variables):")
    for i in range(max_iter):
        J = [
            [2*x0, 2*y0],
            [y0, x0]
        ]
        F = [
            -f1(x0, y0),
            -f2(x0, y0)
        ]
        # Determinant of Jacobian
        det = J[0][0]*J[1][1] - J[0][1]*J[1][0]
        if det == 0:
            print("Jacobian is singular.")
            return None
        dx = (F[0]*J[1][1] - F[1]*J[0][1]) / det
        dy = (J[0][0]*F[1] - J[1][0]*F[0]) / det
        x1 = x0 + dx
        y1 = y0 + dy
        ea = max(abs(dx / x1), abs(dy / y1)) * 100
        print(f"Iter {i+1}: x = {x1:.5f}, y = {y1:.5f}, ea = {ea:.2f}%")
        if ea < tol * 100:
            break
        x0, y0 = x1, y1
    return x1, y1


# 3. Modified Secant Method


def modified_secant(x0, delta=0.05, tol=1e-5, max_iter=100):
    print("\nModified Secant Method:")
    for i in range(max_iter):
        dx = delta * x0
        fx = f(x0)
        fx_plus_dx = f(x0 + dx)
        if fx_plus_dx - fx == 0:
            print("Zero denominator.")
            return None
        x1 = x0 - (fx * dx) / (fx_plus_dx - fx)
        ea = abs((x1 - x0) / x1) * 100
        print(f"Iter {i+1}: x = {x1:.5f}, f(x) = {fx:.5f}, ea = {ea:.2f}%")
        if ea < tol * 100:
            break
        x0 = x1
    return x1


# Test all methods

if __name__ == "__main__":
    newton_raphson_single(0.5)
    newton_raphson_two_var(1.5, 1.5)
    modified_secant(0.5)
