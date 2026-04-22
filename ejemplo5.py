import numpy as np
import matplotlib.pyplot as plt

# 1. Datos del Ejemplo 5 (basado en el 4)
# Puntos utilizados para el polinomio de grado 2: i=0, 1, 2
x_pts = np.array([1, 4, 6])
y_pts = np.log(x_pts)  # f(x) = ln(x)

# 2. Diferencias divididas para el polinomio de grado 2
# f[x0, x1]
f_x0_x1 = (y_pts[1] - y_pts[0]) / (x_pts[1] - x_pts[0])
# f[x1, x2]
f_x1_x2 = (y_pts[2] - y_pts[1]) / (x_pts[2] - x_pts[1])
# f[x0, x1, x2]
f_x0_x1_x2 = (f_x1_x2 - f_x0_x1) / (x_pts[2] - x_pts[0])

# Definición del polinomio P2(x)
def p2(x):
    return y_pts[0] + f_x0_x1*(x - x_pts[0]) + f_x0_x1_x2*(x - x_pts[0])*(x - x_pts[1])

# 3. Preparación de la gráfica
x_range = np.linspace(0.5, 6.5, 500)
y_real = np.log(x_range)
y_approx = p2(x_range)
error_absoluto = np.abs(y_real - y_approx)

# 4. Configuración de la visualización
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Gráfica Superior: Función vs Aproximación
ax1.plot(x_range, y_real, 'k-', label='Real: ln(x)', linewidth=1.5)
ax1.plot(x_range, y_approx, 'r--', label='Aproximación P2(x)')
ax1.scatter(x_pts, y_pts, color='blue', label='Nodos (i=0,1,2)', zorder=5)
ax1.set_title('Interpolación de Newton (Grado 2)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Gráfica Inferior: Magnitud del Error
ax2.plot(x_range, error_absoluto, 'g-', label='Error Absoluto |ln(x) - P2(x)|')
ax2.fill_between(x_range, error_absoluto, color='green', alpha=0.1)

# Resaltar el error en x = 0.2 (extrapolación)
x_eval = 0.2
# Nota: log(0.2) existe, pero el polinomio se calculó con x=1,4,6
# El ejemplo del libro usa x=0.2 sobre una base de x=0.1, 0.3, 0.5. 
# Ajustamos el punto de evaluación según tu tabla:
err_val = np.abs(np.log(x_eval) - p2(x_eval))
ax2.annotate(f'Error en x={x_eval}: {err_val:.2e}', 
             xy=(x_eval, err_val), xytext=(1.5, err_val*1.5),
             arrowprops=dict(facecolor='black', shrink=0.05))

ax2.set_title('Análisis del Error de Interpolación')
ax2.set_xlabel('x')
ax2.set_ylabel('Magnitud del Error')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()