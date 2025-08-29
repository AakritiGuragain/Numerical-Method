def f(x):
    
    return 0.2 + 25 * x - 200 * x**2 + 675 * x**3 - 900 * x**4 + 400 * x**5

def trapezoidal_rule(a, b, n):
   
    h = (b - a) / n
    result = f(a) + f(b)
    for i in range(1, n):
        result += 2 * f(a + i * h)
    return (h / 2) * result

def simpsons_rule(a, b, n):
    
    if n % 2 != 0:
        raise ValueError("Simpson’s rule requires an even number of segments (n must be even).")
    h = (b - a) / n
    result = f(a) + f(b)

    for i in range(1, n, 2):
        result += 4 * f(a + i * h)
    for i in range(2, n-1, 2):
        result += 2 * f(a + i * h)
        
    return (h / 3) * result

# Test the functions
a = 0.0
b = 0.8
n = 10  # Must be even for Simpson's Rule

print("Multiple-segment Trapezoidal Rule Result:", trapezoidal_rule(a, b, n))
print("Multiple-segment Simpson’s 1/3 Rule Result:", simpsons_rule(a, b, n))

# Actual value from the book
actual = 1.640533

# Error Calculation
trap_result = trapezoidal_rule(a, b, n)
simp_result = simpsons_rule(a, b, n)

trap_error = abs((actual - trap_result) / actual) * 100
simp_error = abs((actual - simp_result) / actual) * 100

print(f"Trapezoidal Error: {trap_error:.4f}%")
print(f"Simpson’s Rule Error: {simp_error:.4f}%")
print("Submitted by: Aakriti Guragain")
