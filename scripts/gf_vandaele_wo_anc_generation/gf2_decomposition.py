import numpy as np
from typing import List, Tuple
from collections import Counter
import sys

def build_q_matrix(poly_coeffs):
    """Row i contains x^(m+i) mod p in ascending order of degree."""
    m = len(poly_coeffs) - 1
    if m < 1 or poly_coeffs[-1] != 1:
        raise ValueError("Expected a monic polynomial of positive degree")

    reduction = np.asarray(poly_coeffs[:-1], dtype=int) % 2
    rows = np.zeros((m, m), dtype=int)
    rows[0] = reduction
    for i in range(1, m):
        previous = rows[i - 1]
        rows[i, 1:] = previous[:-1]
        if previous[-1]:
            rows[i] ^= reduction
    return rows

def gf_mult_synt_rec(A: np.matrix, B: np.matrix, C: np.matrix, D: np.matrix, ccz_list: List):
    s = A.shape[0] 
    if s == 1:
        if A.sum() > 0 and B.sum() > 0 and C.sum() > 0:
            ccz_list.append((A[0], B[0], C[0]))
        return 
    
    if s % 2 == 1:
        s += 1
        A = np.concat((A, np.zeros((1, A.shape[1]))))
        B = np.concat((B, np.zeros((1, B.shape[1]))))
        C = np.concat((C, D[:1, :]))
        D = np.concat((D[1:], np.zeros((2, D.shape[1]))))
    mid = s // 2
    AL = A[:mid]
    BL = B[:mid]
    CL = C[:mid]
    DL = D[:mid]
    AR = A[mid:]
    BR = B[mid:]
    CR = C[mid:]
    DR = D[mid:]
    gf_mult_synt_rec((AL + AR) % 2, (BL + BR) % 2, CR.copy(), DL.copy(), ccz_list )
    gf_mult_synt_rec(AR.copy(), BR.copy(), (DL + CR) % 2, (DL + DR) % 2, ccz_list )
    gf_mult_synt_rec(AL.copy(), BL.copy(), (CL + CR) % 2, (DL + CR) % 2, ccz_list )

def gf_mult_synt(p: List[int]):
    D = build_q_matrix(p)
    A = np.eye(len(p) - 1)
    B = np.eye(len(p) - 1)
    C = np.eye(len(p) - 1)
    ccz_list = []
    gf_mult_synt_rec(A, B, C, D, ccz_list)
    return ccz_list

def toffoli_to_parity(ccz_list: List[Tuple]):
    res = [0] * len(ccz_list) * 7
    for i, ccz in enumerate(ccz_list):
        A, B, C = ccz
        if np.all(A == 0):
            raise KeyError()
        
        if np.all(B == 0):

            raise KeyError()
        if np.all(C == 0):

            raise KeyError()

        res[7 * i + 0] = np.concat((A, B, C))
        res[7 * i + 1] = np.concat((A, B, np.zeros_like(A)))
        res[7 * i + 2] = np.concat((A, np.zeros_like(A), C))
        res[7 * i + 3] = np.concat((np.zeros_like(A), B, C))
        res[7 * i + 4] = np.concat((A, np.zeros_like(A), np.zeros_like(A)))
        res[7 * i + 5] = np.concat((np.zeros_like(A), B, np.zeros_like(A)))
        res[7 * i + 6] = np.concat((np.zeros_like(A), np.zeros_like(A), C))
    return res

def keep_odd_frequency_vectors(vectors):
    if not vectors:
        return []
    vector_tuples = [tuple(vector.tolist()) for vector in vectors]
    frequency = Counter(vector_tuples)
    odd_frequency_tuples = [vec_tuple for vec_tuple, count in frequency.items() 
                           if count % 2 == 1]
    
    result = [np.array(vec_tuple, dtype=bool) for vec_tuple in odd_frequency_tuples if np.any(np.array(vec_tuple, dtype=bool))]
    
    return result
    
def mult_gf2(A, B):
    n = A.shape[0]
    res = [0]* n
    for i in range(n):
        res[i] = A[i,:]*B[:,i] % 2
    return np.array(res)


if __name__ == "__main__":
    # Example polynomial p(x) = x^4 + x + 1 for GF(2^4)
    if len(sys.argv) < 2:
        print("Usage: python gf_mult.py <index1> <index2> ...")
        sys.exit(1)
    
    try:
        indices = [int(arg) for arg in sys.argv[1:]]
    except ValueError:
        print("Error: All arguments must be integers")
        sys.exit(1)
    
    # Create polynomial representation
    if indices:
        max_index = max(indices)
        p = [0] * (max_index + 1)
        for index in indices:
            if index <= max_index:
                p[index] = 1
    else:
        print("No indices provided.")
    
    n = len(p)
    print(f"Creating GF(2^{n-1}) multiplication circuit")
    print(f"Polynomial representation: {p}")
    # print(mult_gf2(A, B))
    ccz_list = gf_mult_synt(p)
    par_mat = toffoli_to_parity(ccz_list)
    par_mat = keep_odd_frequency_vectors(par_mat)
    print(len(par_mat))
    name = f"gf2^{n-1}_{"".join(sys.argv[1:])}.npy"
    np.save(f"{name}", np.array(par_mat, dtype=np.bool))
    print(f"Circuit saved to: {name}")

    # print(len())
    