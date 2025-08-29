import random

def f(x):
    return -0.0125 * x**3 + 0.115 * x**2 + 1.18 * x - 6.3

def monte_carlo_dartboard(f, a, b, n):
    # Determine the range of y values by sampling
    samples = 1000
    x_vals = [a + (b - a) * i / samples for i in range(samples + 1)]
    y_vals = [f(x) for x in x_vals]
    y_min = min(0, min(y_vals))
    y_max = max(0, max(y_vals))
    
    count = 0
    for _ in range(n):
        x_rand = random.uniform(a, b)
        y_rand = random.uniform(y_min, y_max)
        fx = f(x_rand)
        
        if (fx >= 0 and 0 <= y_rand <= fx) or (fx < 0 and fx <= y_rand <= 0):
            count += 1

    area_rect = (b - a) * (y_max - y_min)
    integral_estimate = area_rect * (count / n)
    
    return integral_estimate

a = 1.5
b = 15
n = 20000

estimated_integral = monte_carlo_dartboard(f, a, b, n)
print(f"Estimated value of the integral using dartboard Monte Carlo: {estimated_integral:.6f}")
print("Submitted by: Aakriti Guragain")