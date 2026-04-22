import numpy as np
import matplotlib.pyplot as plt

# 1. Datos de la tabla del Ejemplo 6
x = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3])
y = np.array([0.99750, 0.97763, 0.93847, 0.88120, 0.80752, 0.71962, 0.62009])

def backward_difference_table(y):
    """Genera la matriz de diferencias hacia atrás."""
    n = len(y)
    table = np.zeros((n, n))
    table[:, 0] = y
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            table[i, j] = table[i, j-1] - table[i-1, j-1]
    return table

# Calcular la tabla
diff_table = backward_difference_table(y)

# 2. Configuración de la Gráfica
plt.figure(figsize=(10, 6))

# Graficar los puntos originales
plt.scatter(x, y, color='red', label='Datos (x_i, f_x_i)', zorder=5)

# Graficar la línea de tendencia (Spline para suavidad visual)
from scipy.interpolate import make_interp_spline
x_smooth = np.linspace(x.min(), x.max(), 300)
spl = make_interp_spline(x, y, k=3)
y_smooth = spl(x_smooth)

plt.plot(x_smooth, y_smooth, label='Tendencia de f(x)', color='blue', alpha=0.6)

# Anotaciones de las diferencias de primer orden (pendientes locales)
for i in range(1, len(x)):
    mid_x = (x[i] + x[i-1]) / 2
    plt.annotate(f'∇={diff_table[i,1]:.4f}', (mid_x, (y[i]+y[i-1])/2), 
                 textcoords="offset points", xytext=(0,10), ha='center', fontsize=8)

plt.title('Ejemplo 6: Datos y Diferencias hacia Atrás')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# 3. Mostrar la tabla en consola para verificar con tu imagen
print("Tabla de Diferencias hacia Atrás:")
print("i | x_i | f(x_i) | ∇f | ∇²f | ∇³f")
print("-" * 40)
for i in range(len(x)):
    row = [f"{diff_table[i,j]:.5f}" if diff_table[i,j] != 0 else "   ---  " for j in range(4)]
    print(f"{i} | {x[i]:.1f} | {' | '.join(row)}")