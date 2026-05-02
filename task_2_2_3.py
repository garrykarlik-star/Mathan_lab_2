import math
import numpy as np
import sympy as sp

def matrix_rank(M, tol=1e-10):
    _, s, _ = np.linalg.svd(M)
    return np.sum(s > tol)

def null_space(M, tol=1e-10):
    u, s, vh = np.linalg.svd(M)
    rank = np.sum(s > tol)
    return vh[rank:].T.conj()

def matrix_power(M, k):
    if k == 0:
        return np.eye(M.shape[0], dtype=complex)
    result = M.copy()
    for _ in range(k - 1):
        result = result @ M
    return result

def make_jordan_block(lam, size):
    J = np.zeros((size, size), dtype=complex)
    np.fill_diagonal(J, lam)
    if size > 1:
        np.fill_diagonal(J[1:, :-1], 1.0)
    return J

def find_jordan_blocks(A, lam, algebraic_mult, tol=1e-10):
    n = A.shape[0]
    B = A - lam * np.eye(n)
    
    null_dims = [0]
    B_power = np.eye(n, dtype=complex)
    
    for k in range(1, algebraic_mult + 2):
        B_power = B_power @ B
        rank_k = matrix_rank(B_power, tol)
        null_dim = n - rank_k
        null_dims.append(null_dim)
    
    blocks = []
    for k in range(1, algebraic_mult + 1):
        num_blocks_k = 2 * null_dims[k] - null_dims[k-1] - null_dims[k+1]
        blocks.extend([k] * max(0, num_blocks_k))
    
    if sum(blocks) != algebraic_mult:
        blocks = [algebraic_mult]
    
    return blocks

def find_jordan_chain(A, lam, block_size, tol=1e-10):
    n = A.shape[0]
    B = A - lam * np.eye(n)
    
    B_power = matrix_power(B, block_size)
    B_power_prev = matrix_power(B, block_size - 1) if block_size > 1 else np.eye(n, dtype=complex)
    
    null_space_k = null_space(B_power, tol)
    
    v_k = None
    if block_size == 1:
        v_k = null_space_k[:, 0]
    else:
        null_space_prev = null_space(B_power_prev, tol)
        
        for i in range(null_space_k.shape[1]):
            candidate = null_space_k[:, i]
            if block_size > 1:
                residual = np.linalg.norm(B_power_prev @ candidate)
                if residual > tol:
                    v_k = candidate
                    break
        
        if v_k is None:
            v_k = null_space_k[:, 0]
    
    chain = [v_k]
    for _ in range(block_size - 1):
        v_prev = B @ chain[-1]
        if np.linalg.norm(v_prev) > tol:
            v_prev = v_prev / np.linalg.norm(v_prev)
        chain.append(v_prev)
    
    chain = chain[::-1]
    
    return chain

def jordan_decomposition(A, tol=1e-10):
    A = np.asarray(A, dtype=complex)
    n = A.shape[0]
    
    eigenvalues = np.linalg.eigvals(A)
    
    unique_eigenvalues = []
    multiplicities = []
    
    for lam in eigenvalues:
        found = False
        for i, unique_lam in enumerate(unique_eigenvalues):
            if abs(lam - unique_lam) < tol:
                multiplicities[i] += 1
                found = True
                break
        if not found:
            unique_eigenvalues.append(lam)
            multiplicities.append(1)
    
    P_columns = []
    jordan_blocks = []
    
    for lam, mult in zip(unique_eigenvalues, multiplicities):
        blocks_for_lam = find_jordan_blocks(A, lam, mult, tol)
        
        for block_size in blocks_for_lam:
            chain = find_jordan_chain(A, lam, block_size, tol)
            P_columns.extend(chain)
            jordan_blocks.append((lam, block_size))
    
    P = np.column_stack(P_columns)
    J = np.zeros((n, n), dtype=complex)
    
    idx = 0
    for lam, size in jordan_blocks:
        J[idx:idx+size, idx:idx+size] = make_jordan_block(lam, size)
        idx += size
    
    return P, J

def jordan_block_exp(lam, size, t=1.0):
    E = np.zeros((size, size), dtype=complex)
    factor = np.exp(lam * t)
    for col in range(size):
        for row in range(col + 1):
            E[row, col] = factor * (t ** (col - row)) / math.factorial(col - row)
    return E

def matrix_exp_jordan(A, t=1.0):
    A = np.asarray(A, dtype=complex)
    n = A.shape[0]
    
    P, J = jordan_decomposition(A)
    
    expJ = np.zeros((n, n), dtype=complex)
    i = 0
    while i < n:
        lam = J[i, i]
        size = 1
        while (i + size < n
               and np.isclose(J[i + size, i + size], lam, atol=1e-10)
               and np.isclose(J[i + size - 1, i + size], 1.0, atol=1e-10)):
            size += 1
        
        expJ[i:i+size, i:i+size] = jordan_block_exp(lam, size, t)
        i += size
    
    P_inv = np.linalg.inv(P)
    result = P @ expJ @ P_inv
    
    if np.allclose(result.imag, 0, atol=1e-10):
        return result.real
    return result

if __name__ == "__main__":
    A_input = input("A = ")
    A = np.array(eval(A_input))
    B_input = input("B = ")
    B = np.array(eval(B_input))
    
    np.set_printoptions(precision=8, suppress=True, linewidth=150)
    
    exp_AplusB = matrix_exp_jordan(A + B)
    exp_A = matrix_exp_jordan(A)
    exp_B = matrix_exp_jordan(B)
    exp_A_times_exp_B = exp_A @ exp_B
    
    print("exp(A+B) =")
    print(exp_AplusB)
    print()
    print("exp(A) * exp(B) =")
    print(exp_A_times_exp_B)