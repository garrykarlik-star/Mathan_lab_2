import numpy as np
from scipy import linalg
import sympy as sp

x_sym = sp.Symbol('x')
f_expr = sp.log(1 + x_sym) 


def compute_matrix_function(A, f_expr, x_sym):
    n = A.shape[0]
    eigenvalues, P = np.linalg.eig(A)
    
    if np.linalg.matrix_rank(P, tol=1e-10) == n:
        f_A = compute_via_diagonalization(A, eigenvalues, P, f_expr, x_sym)
    else:
        f_A = compute_via_jordan(A, f_expr, x_sym)
    
    return f_A

def compute_via_diagonalization(A, eigenvalues, P, f_expr, x_sym):
    n = A.shape[0]
    
    f_eigenvalues = np.array([complex(f_expr.subs(x_sym, lam)) for lam in eigenvalues])
    f_D = np.diag(f_eigenvalues)
    P_inv = np.linalg.inv(P)
    f_A = P @ f_D @ P_inv
    
    if np.all(np.isreal(A)):
        f_A = np.real_if_close(f_A, tol=1000)
    
    return f_A

def compute_via_jordan(A, f_expr, x_sym):
    # Конвертируем float в точные числа для sympy
    A_sympy = sp.Matrix(A).applyfunc(lambda x: sp.nsimplify(x, rational=True))
    P_sympy, J_sympy = A_sympy.jordan_form()
    
    P = np.array(P_sympy, dtype=complex)
    J = np.array(J_sympy, dtype=complex)
    
    f_J = compute_f_of_jordan_matrix(J, f_expr, x_sym)
    
    P_inv = np.linalg.inv(P)
    f_A = P @ f_J @ P_inv
    
    if np.all(np.isreal(A)):
        f_A = np.real_if_close(f_A, tol=1000)
    
    return f_A

def compute_f_of_jordan_matrix(J, f_expr, x_sym):
    n = J.shape[0]
    f_J = np.zeros((n, n), dtype=complex)
    
    i = 0
    while i < n:
        lambda_val = J[i, i]
        block_size = 1
        
        while i + block_size < n and abs(J[i + block_size - 1, i + block_size]) > 1e-10:
            block_size += 1
        
        block = compute_f_of_jordan_block(lambda_val, block_size, f_expr, x_sym)
        f_J[i:i+block_size, i:i+block_size] = block
        
        i += block_size
    
    return f_J

def compute_f_of_jordan_block(lambda_val, size, f_expr, x_sym):
    block = np.zeros((size, size), dtype=complex)
    
    derivatives = []
    current_expr = f_expr
    for k in range(size):
        lambda_val_sym = sp.nsimplify(lambda_val, rational=True)
        val = complex(current_expr.subs(x_sym, lambda_val_sym).evalf(15))
        derivatives.append(val)
        current_expr = sp.diff(current_expr, x_sym)
    
    for i in range(size):
        for j in range(i, size):
            k = j - i
            block[i, j] = derivatives[k] / np.math.factorial(k)
    
    return block

if __name__ == "__main__":
    print("Введите матрицу A:")
    A_input = input("A = ")
    A = np.array(eval(A_input), dtype=float)
    
    print(f"\nМатрица A:\n{A}")
    
    f_A = compute_matrix_function(A, f_expr, x_sym)
    
    print(f"\nf(A) для f(x) = {f_expr}:")
    print(f_A)