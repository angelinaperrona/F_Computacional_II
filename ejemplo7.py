import numpy as np
import matplotlib.pyplot as plt

# Datos originales
x_data = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3])
y_data = np.array([0.99750, 0.97763, 0.93847, 0.88120, 0.80752, 0.71962, 0.62009])

# Parámetros del Ejemplo 7 (i=3, 4, 5)
x5 = 1.1
h = 0.2
f5 = 0.71962
grad_f5 = -0.08790
grad2_f5 = -0.01422

def g(x_val):
    s = (x_val - x5) / h
    # Polinomio: f5 + s*grad_f5 + [s(s+1)/2]*grad2_f5
    return f5 + s * grad_f5 + (s * (s + 1) / 2) * grad2_f5

# Generar puntos para la curva (enfocado en el rango del ejemplo)
x_plot = np.linspace(0.6, 1.2, 100)
y_plot = g(x_plot)

# Visualización
plt.figure(figsize=(10, 6))
plt.plot(x_plot, y_plot, 'r-', label='Polinomio Newton Atrás (i=3,4,5)', linewidth=2)
plt.scatter(x_data, y_data, color='black', label='Datos de la tabla')
plt.scatter(x_data[3:6], y_data[3:6], color='red', s=100, label='Puntos usados (i=3,4,5)', edgecolors='white')

plt.axvline(x=x5, color='gray', linestyle='--', alpha=0.5, label='Punto de referencia x5')
plt.title('Ejemplo 7: Interpolación de Newton hacia Atrás')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()