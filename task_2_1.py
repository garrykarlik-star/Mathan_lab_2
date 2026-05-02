import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

k = sp.symbols("k", positive=True, integer=True)
a_k = (-1)**k/(k**(sp.Rational(2, 3))+sp.sin(sp.pi*k))

A = float(input("Enter A: "))
eps = float(input("Enter epsilon: "))


def compute_terms_numpy(a_k, k_sym, num_terms):
    f = sp.lambdify(k_sym, a_k, modules='numpy')
    k_values = np.arange(1, num_terms + 1)
    return f(k_values)


def check_convergence(a_k, k_sym, eps, max_iter=1000000):
    terms = compute_terms_numpy(a_k, k_sym, max_iter)
    mask = np.abs(terms) < eps
    if np.any(mask):
        K = np.argmax(mask) + 1
        return True, K
    else:
        return False, None


def riemann_rearrangement(a_k, k_sym, A, eps, num_terms):
    terms = compute_terms_numpy(a_k, k_sym, num_terms)

    pos_mask = terms > 0
    neg_mask = terms < 0
    
    positive_indices = (np.where(pos_mask)[0] + 1).tolist()
    negative_indices = (np.where(neg_mask)[0] + 1).tolist()
    
    positive_values = terms[pos_mask]
    negative_values = terms[neg_mask]

    if len(positive_values) == 0 and len(negative_values) == 0:
        return None

    sigma = []
    current_sum = 0.0
    pos_idx = 0
    neg_idx = 0
    n_pos = len(positive_values)
    n_neg = len(negative_values)

    while pos_idx < n_pos and current_sum < A:
        sigma.append(positive_indices[pos_idx])
        current_sum += positive_values[pos_idx]
        pos_idx += 1

    while neg_idx < n_neg and current_sum > A:
        sigma.append(negative_indices[neg_idx])
        current_sum += negative_values[neg_idx]
        neg_idx += 1

    while abs(current_sum - A) >= eps:
        if pos_idx >= n_pos and neg_idx >= n_neg:
            return None

        if current_sum < A:
            if pos_idx < n_pos:
                sigma.append(positive_indices[pos_idx])
                current_sum += positive_values[pos_idx]
                pos_idx += 1
            else:
                sigma.append(negative_indices[neg_idx])
                current_sum += negative_values[neg_idx]
                neg_idx += 1
        else:
            if neg_idx < n_neg:
                sigma.append(negative_indices[neg_idx])
                current_sum += negative_values[neg_idx]
                neg_idx += 1
            else:
                sigma.append(positive_indices[pos_idx])
                current_sum += positive_values[pos_idx]
                pos_idx += 1

    print(f"Sum = {current_sum:.6f}, |S - A| = {abs(current_sum - A):.6f}, n = {len(sigma)}")
    print(f"Permutation: {sigma}")

    return sigma

if __name__ == "__main__":
    is_converged, K = check_convergence(a_k, k, eps)

    if is_converged:
        terms = compute_terms_numpy(a_k, k, K)
        partial_sum = np.sum(terms)
        print(f"Partial sum (k={K}): S = {partial_sum:.6f}")
        sigma = riemann_rearrangement(a_k, k, A, eps, K)
    else:
        print("Series diverges")