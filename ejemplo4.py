import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

# 1. Datos de la tabla
x_data = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3])
y_data = np.array([0.99750, 0.97763, 0.93847, 0.88120, 0.80752, 0.71962, 0.62009])

def newton_interpolation(x_pts, y_pts):
    """Calcula los coeficientes de diferencias divididas de Newton."""
    n = len(x_pts)
    coef = np.zeros([n, n])
    coef[:,0] = y_pts
    
    for j in range(1, n):
        for i in range(n - j):
            coef[i,j] = (coef[i+1,j-1] - coef[i,j-1]) / (x_pts[i+j] - x_pts[i])
            
    # El polinomio evaluado
    def p(x):
        n = len(x_pts)
        val = coef[0,0]
        for i in range(1, n):
            term = coef[0,i]
            for j in range(i):
                term *= (x - x_pts[j])
            val += term
        return val
    return p

# --- RESOLUCIÓN DE INCISOS ---

# a) i = 0, 1, 2
poly_a = newton_interpolation(x_data[0:3], y_data[0:3])

# b) i = 0, 1, 2, 3, 4
poly_b = newton_interpolation(x_data[0:5], y_data[0:5])

# c) i = 2, 3, 4
poly_c = newton_interpolation(x_data[2:5], y_data[2:5])

# d) i = 4, 5, 6
poly_d = newton_interpolation(x_data[4:7], y_data[4:7])

# Bonus: Spline Cúbico Natural (Ejemplo 5 con datos de la tabla)
spline = CubicSpline(x_data, y_data, bc_type='natural')

# --- GRÁFICA ---

x_range = np.linspace(0.1, 1.3, 200)

plt.figure(figsize=(10, 6))
plt.scatter(x_data, y_data, color='black', label='Datos Originales', zorder=5)

plt.plot(x_range, poly_a(x_range), '--', label='a) i=0,1,2 (Grado 2)', alpha=0.7)
plt.plot(x_range, poly_b(x_range), '-', label='b) i=0,1,2,3,4 (Grado 4)', linewidth=2)
plt.plot(x_range, poly_c(x_range), ':', label='c) i=2,3,4 (Grado 2)')
plt.plot(x_range, poly_d(x_range), '-.', label='d) i=4,5,6 (Grado 2)')

plt.title('Comparación de Polinomios de Interpolación de Newton')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.ylim(0.5, 1.05)
plt.show()