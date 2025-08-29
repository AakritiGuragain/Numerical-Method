import numpy as np

def rk4_system(f, x0, y0, h, steps):
    """
    f: function returning derivatives [dy1, dy2] at (x, y)
    x0: initial x
    y0: initial [y1, y2]
    h: step size
    steps: number of steps
    """
    x = x0
    y = np.array(y0, dtype=float)
    solution = [(x, *y)]
    
    for i in range(steps):
        k1 = f(x, y)
        k2 = f(x + h/2, y + h*k1/2)
        k3 = f(x + h/2, y + h*k2/2)
        k4 = f(x + h, y + h*k3)
        y = y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
        x = x + h
        solution.append((x, *y))
    
    return np.array(solution)

# Defining f1, f2 from Example 25.10
def f_system(x, y):
    y1, y2 = y
    dy1 = -0.5 * y1
    dy2 = 4 - 0.3*y2 - 0.1*y1
    return np.array([dy1, dy2])

if __name__ == "__main__":
    x0, y0 = 0.0, [4.0, 6.0]
    h = 0.5
    steps = int(2.0 / h)  # for x in [0, 2]
    sol = rk4_system(f_system, x0, y0, h, steps)
    
    print("   x        y1         y2")
    for row in sol:
        print(f"{row[0]:4.1f}    {row[1]:8.6f}    {row[2]:8.6f}")
print("Submitted by: Aakriti Guragain")
