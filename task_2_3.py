import sys
import os
import numpy as np
import matplotlib.pyplot as plt

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

try:
    from task_2_2_3 import matrix_exp_jordan, jordan_block_exp
except (ImportError, ModuleNotFoundError):
    import importlib.util
    spec = importlib.util.spec_from_file_location("m23_2", os.path.join(_DIR, "task 2_23_2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    matrix_exp_jordan = mod.matrix_exp_jordan
    jordan_block_exp = mod.jordan_block_exp

def solve_ode(A, b, T, tau):
    A = np.asarray(A, dtype=complex)
    b = np.asarray(b, dtype=complex).ravel()
    ts = np.arange(0.0, T + tau * 0.5, tau)
    ys = np.array([matrix_exp_jordan(A, t) @ b for t in ts])

    if np.allclose(ys.imag, 0, atol=1e-10):
        ys = ys.real
    return ts, ys

def plot_phase_plane(ts, ys, title="Интегральная кривая на фазовой плоскости"):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(ys[:, 0], ys[:, 1], "b-", lw=1.5, label="y(t)")
    ax.plot(ys[0, 0], ys[0, 1], "go", ms=8, label="t=0")
    ax.plot(ys[-1, 0], ys[-1, 1], "rs", ms=8, label=f"t={ts[-1]:.2f}")
    
    ax.set_xlabel("y1", fontsize=12)
    ax.set_ylabel("y2", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.4)
    ax.set_aspect("equal")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    print("\nВведите матрицу A:")
    A_input = input("A = ")
    A = np.array(eval(A_input))
    
    print("\nВведите вектор начальных условий b:")
    b_input = input("b = ")
    b = np.array(eval(b_input))
    
    T = float(input("\nВведите границу отрезка интегрирования T: "))
    tau = float(input("Введите шаг сетки tau: "))
    
    
    ts, ys = solve_ode(A, b, T, tau)
    
    n = len(b)
    
    print("\nРешение в точках:")
    for i in range(len(ts)):
        print(f"  t = {ts[i]:.3f}: y = {ys[i]}")
    
    if n == 2:
        plot_phase_plane(ts, ys, f"Интегральная кривая для системы n={n}")
    elif n == 3:
        print("\nПостроение 3D траектории...")
        
        x = np.zeros(len(ts))
        y = np.zeros(len(ts))
        z = np.zeros(len(ts))
        
        for i in range(1, len(ts)):
            dt = ts[i] - ts[i-1]
            x[i] = x[i-1] + ys[i-1, 0] * dt
            y[i] = y[i-1] + ys[i-1, 1] * dt
            z[i] = z[i-1] + ys[i-1, 2] * dt
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.plot(x, y, z, 'b-', linewidth=2, label='Траектория')
        ax.scatter([x[0]], [y[0]], [z[0]], c='green', s=100, label='Старт')
        
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.set_zlabel('Z', fontsize=12)
        ax.set_title('Движение частицы в магнитном поле', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    elif n == 6:
        print("\nПостроение траектории с пружиной (n=6)...")

        x = ys[:, 0]
        y_pos = ys[:, 1]
        z = ys[:, 2]
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.plot(x, y_pos, z, 'b-', linewidth=2, label='Траектория')
        ax.scatter([x[0]], [y_pos[0]], [z[0]], c='green', s=100, label='Старт')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Движение частицы на пружине в магнитном поле')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    else:
        print(f"\n  Система размерности n={n} != 2")
    
#uv run python task_2_3.py
