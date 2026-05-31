"""
Subspace analysis utilities for PINN Hessians.

Implements:
  - Top-k eigenvector computation for each loss component
  - Subspace overlap (Grassmann metric) between two sets of eigenvectors
  - Gradient-Hessian overlap (proxy for gradient lying in top subspace)
  - Cross-component overlap matrix (4×4: total/res/bc/ic)
  - Full per-component analysis bundled together

Reference: Gur-Ari et al., "Gradient Descent Happens in a Tiny Subspace" (2018)
"""

import torch
import numpy as np

from src.pyhessian import hessian, hessian_vector_product, group_product

LOSS_COMPS = [None, "res", "bc", "ic"]
LOSS_COMP_NAMES = ["total", "res", "bc", "ic"]


# --------------------------------------------------------------------------- #
#  Core utility functions
# --------------------------------------------------------------------------- #

def _eigvecs_to_matrix(eigenvectors):
    """
    Convert list-of-k (list-of-tensors) to a float64 numpy matrix of shape [p, k].
    eigenvectors[i] is a list of tensors matching model.parameters().
    Uses float64 to avoid overflow/NaN in subsequent matmul operations.
    """
    vecs = []
    for v in eigenvectors:
        flat = torch.cat([vi.detach().float().flatten() for vi in v]).cpu().numpy()
        # Cast to float64 and replace any inf/nan with 0 before stacking
        flat64 = flat.astype(np.float64)
        flat64 = np.where(np.isfinite(flat64), flat64, 0.0)
        vecs.append(flat64)
    return np.stack(vecs, axis=1)  # [p, k], float64


def _renorm_columns(V):
    """Re-normalise columns of V to unit length (guards against near-zero / nan vecs)."""
    norms = np.linalg.norm(V, axis=0, keepdims=True)
    norms = np.where(norms < 1e-20, 1.0, norms)
    result = V / norms
    # Final safety: replace any remaining nan/inf with 0
    return np.where(np.isfinite(result), result, 0.0)


def _orthonormalize_columns(V):
    """
    Replace V with an orthonormal basis for the same column span (QR).
    Required for correct f_top and subspace_overlap: both formulas assume
    orthonormal columns; otherwise ||V^T g||^2 can exceed ||g||^2 and overlap can exceed 1.
    """
    V = np.nan_to_num(V.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n, k = V.shape
    if k == 0:
        return V
    try:
        Q, _ = np.linalg.qr(V, mode='reduced')
        # QR can flip signs; keep first column aligned with original for consistency
        for j in range(min(k, Q.shape[1])):
            if np.dot(Q[:, j], V[:, j]) < 0:
                Q[:, j] = -Q[:, j]
        return np.where(np.isfinite(Q), Q, 0.0).astype(np.float64)
    except Exception:
        return _renorm_columns(V)


def compute_top_eigenvectors(model, predict, loss_func, x, t, k,
                              loss_comp=None, device='cpu'):
    """
    Compute top-k eigenvalues and eigenvectors of the Hessian for one loss component.

    Args:
        loss_comp: None (total), "res", "bc", or "ic"
        k: number of top eigenvectors to compute

    Returns:
        eigenvalues : list[float], length k
        V           : ndarray[p, k], float64, columns are eigenvectors
    """
    model.eval()
    h = hessian(model, predict, loss_func, data=(x, t),
                loss_comp=loss_comp, device=device)
    eigenvalues, eigenvectors, _ = h.eigenvalues(top_n=k)
    V = _orthonormalize_columns(_renorm_columns(_eigvecs_to_matrix(eigenvectors)))
    return eigenvalues, V


def subspace_overlap(V1, V2):
    """
    Grassmann subspace overlap: (1/k) * ||V1^T V2||_F^2  in [0, 1].

    V1, V2 must have orthonormal columns; otherwise the value can exceed 1.
    (E.g. if columns are only normalized but not orthogonal, inner products
    are inflated.) Use _orthonormalize_columns before calling.
    """
    k = min(V1.shape[1], V2.shape[1])
    # Both should be float64; cast just in case
    A = np.nan_to_num(V1[:, :k].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    B = np.nan_to_num(V2[:, :k].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    with np.errstate(all='ignore'):
        inner = A.T @ B  # [k, k]
        inner = np.nan_to_num(inner, nan=0.0, posinf=0.0, neginf=0.0)
        val = float(np.sum(inner ** 2) / k)
    if not np.isfinite(val):
        return float('nan')
    return float(np.clip(val, 0.0, 1.0))


def compute_gradient_hessian_overlap(model, predict, loss_func, x, t,
                                      loss_comp_grad=None,
                                      loss_comp_hess=None,
                                      device='cpu'):
    """
    Compute overlap(g, Hg) = g^T H g / (||g|| * ||Hg||)

    g : gradient of loss_comp_grad (None = total, or "res"/"bc"/"ic")
    H : Hessian of loss_comp_hess  (same options)

    This measures the fraction of the gradient that lies in the top Hessian
    subspace; close to 1 means the gradient is well-aligned with curvature.
    """
    model.eval()
    model.zero_grad()

    outputs = predict(x, t, model)
    loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)

    _select = {None: loss_res + loss_bc + loss_ic,
               "res": loss_res, "bc": loss_bc, "ic": loss_ic}
    loss_g = _select[loss_comp_grad]

    params = [p for p in model.parameters() if p.requires_grad]
    grad_tuple = torch.autograd.grad(loss_g, params,
                                     create_graph=False, allow_unused=True)
    g = [gi.detach() if gi is not None else torch.zeros_like(p)
         for gi, p in zip(grad_tuple, params)]

    h = hessian(model, predict, loss_func, data=(x, t),
                loss_comp=loss_comp_hess, device=device)
    Hg = hessian_vector_product(h.gradsH, h.params, g)

    gTHg   = group_product(g, Hg).item()
    g_norm2  = group_product(g, g).item()
    Hg_norm2 = group_product(Hg, Hg).item()
    denom = (g_norm2 * Hg_norm2) ** 0.5
    return float(gTHg / denom) if denom > 1e-20 else 0.0


# --------------------------------------------------------------------------- #
#  Bundled multi-component analysis
# --------------------------------------------------------------------------- #

def compute_all_components(model, predict, loss_func, x, t, k, device='cpu'):
    """
    Compute top-k eigenvectors for all 4 loss components.

    Returns:
        dict with keys 'total', 'res', 'bc', 'ic', each containing:
            { 'eigenvalues': list[float],  'eigenvectors': ndarray[p, k] }
    """
    result = {}
    for comp, name in zip(LOSS_COMPS, LOSS_COMP_NAMES):
        print(f"  [subspace] computing eigenvectors for loss_comp={name} ...")
        evals, V = compute_top_eigenvectors(
            model, predict, loss_func, x, t, k, comp, device)
        result[name] = {'eigenvalues': evals, 'eigenvectors': V}
    return result


def compute_cross_overlap_matrix(comp_data):
    """
    4×4 subspace overlap matrix between all pairs of loss components.

    comp_data : output of compute_all_components()
    Returns   : ndarray[4, 4]
    """
    mat = np.zeros((4, 4))
    for i, n1 in enumerate(LOSS_COMP_NAMES):
        for j, n2 in enumerate(LOSS_COMP_NAMES):
            mat[i, j] = subspace_overlap(
                comp_data[n1]['eigenvectors'],
                comp_data[n2]['eigenvectors'])
    return mat


def compute_grad_hessian_all(model, predict, loss_func, x, t, device='cpu'):
    """
    Compute self and cross gradient-Hessian overlaps.

    Self  (4): overlap(g_comp, H_comp * g_comp)  for comp in {total,res,bc,ic}
    Cross (3): overlap(g_total, H_comp * g_total) for comp in {res,bc,ic}

    Returns dict with float values.
    """
    result = {}
    # Self overlaps — each loss component's gradient vs its own curvature
    for comp, name in zip(LOSS_COMPS, LOSS_COMP_NAMES):
        val = compute_gradient_hessian_overlap(
            model, predict, loss_func, x, t, comp, comp, device)
        result[f'g_{name}_H_{name}'] = val

    # Cross overlaps — total gradient vs each component's curvature
    for comp, name in zip(LOSS_COMPS, LOSS_COMP_NAMES):
        if name == 'total':
            continue  # same as g_total_H_total already computed
        val = compute_gradient_hessian_overlap(
            model, predict, loss_func, x, t, None, comp, device)
        result[f'g_total_H_{name}'] = val

    return result


def save_component_eigenvectors(comp_data, save_path):
    """Save eigenvectors/eigenvalues for all components to a .npz file."""
    save_dict = {}
    for name, data in comp_data.items():
        save_dict[f'{name}_eigenvalues'] = np.array(data['eigenvalues'])
        save_dict[f'{name}_eigenvectors'] = data['eigenvectors']
    np.savez(save_path, **save_dict)


# --------------------------------------------------------------------------- #
#  f_top: fraction of gradient energy in top-k Hessian subspace
#  Reference: Gur-Ari et al. (2018), Eq. 2
# --------------------------------------------------------------------------- #

def _compute_gradient_flat(model, predict, loss_func, x, t,
                            loss_comp=None, device='cpu'):
    """
    Compute the gradient of a loss component and return as a flat float64 array.

    loss_comp: None (total), "res", "bc", or "ic"
    Returns  : ndarray[p], float64
    """
    model.eval()
    model.zero_grad()
    outputs = predict(x, t, model)
    loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
    _select = {None: loss_res + loss_bc + loss_ic,
               "res": loss_res, "bc": loss_bc, "ic": loss_ic}
    loss = _select[loss_comp]

    params = [p for p in model.parameters() if p.requires_grad]
    grad_tuple = torch.autograd.grad(loss, params,
                                     create_graph=False, allow_unused=True)
    g_flat = np.concatenate([
        (gi.detach().cpu().numpy().flatten() if gi is not None
         else np.zeros(p.numel()))
        for gi, p in zip(grad_tuple, params)
    ]).astype(np.float64)
    model.zero_grad()
    return np.where(np.isfinite(g_flat), g_flat, 0.0)


def compute_ftop(V_topk, g_flat):
    """
    f_top = ||V^T g||^2 / ||g||^2   ∈ [0, 1]

    Measures the fraction of gradient energy that lies within the top-k
    Hessian subspace (Eq. 2, Gur-Ari et al. 2018).

    V_topk must have orthonormal columns; otherwise ||V^T g||^2 can exceed
    ||g||^2 and the result would be incorrectly clipped to 1.0.
    V_topk : ndarray[p, k], float64 — column-orthonormal basis
    g_flat : ndarray[p],    float64 — gradient vector
    """
    V = np.nan_to_num(V_topk.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.nan_to_num(g_flat.astype(np.float64),  nan=0.0, posinf=0.0, neginf=0.0)
    g_norm2 = float(g @ g)
    if g_norm2 < 1e-30:
        return 0.0
    proj = V.T @ g          # [k]
    proj_norm2 = float(proj @ proj)
    val = proj_norm2 / g_norm2
    return float(np.clip(val, 0.0, 1.0))


def compute_ftop_all(comp_data, model, predict, loss_func, x, t, device='cpu'):
    """
    Compute f_top for each loss component (self) and for the total gradient
    projected into each component's Hessian subspace (cross).

    comp_data : output of compute_all_components()

    Returns dict with keys:
        ftop_{name}             : f_top of g_{name} in V_{name}   (self, 4 entries)
        ftop_total_in_{name}    : f_top of g_total  in V_{name}   (cross, for res/bc/ic)
    """
    # Pre-compute all four gradients once
    grads = {}
    for comp, name in zip(LOSS_COMPS, LOSS_COMP_NAMES):
        grads[name] = _compute_gradient_flat(
            model, predict, loss_func, x, t, comp, device)

    result = {}
    # Self f_top
    for name in LOSS_COMP_NAMES:
        V = comp_data[name]['eigenvectors']
        result[f'ftop_{name}'] = compute_ftop(V, grads[name])

    # Cross f_top: total gradient in each component's subspace
    for name in LOSS_COMP_NAMES:
        if name == 'total':
            continue
        V = comp_data[name]['eigenvectors']
        result[f'ftop_total_in_{name}'] = compute_ftop(V, grads['total'])

    return result


# --------------------------------------------------------------------------- #
#  Multi-k subspace overlap
# --------------------------------------------------------------------------- #

def subspace_overlap_multik(V1, V2, k_list):
    """
    Compute subspace overlap for multiple values of k.

    V1, V2  : ndarray[p, K], float64 — columns are (approximately) orthonormal.
              K must be >= max(k_list).
    k_list  : list[int]

    Returns : dict  {k: overlap_value}
    """
    result = {}
    K_max = min(V1.shape[1], V2.shape[1])
    for k in k_list:
        if k > K_max:
            result[k] = np.nan
        else:
            result[k] = subspace_overlap(V1[:, :k], V2[:, :k])
    return result


# --------------------------------------------------------------------------- #
#  Eigenvalue spectrum statistics
# --------------------------------------------------------------------------- #

def eigenvalue_stats(eigenvalues):
    """
    Break eigenvalue spectrum into positive / negative / zero components.

    eigenvalues : list[float] sorted by absolute value (pyhessian convention)

    Returns dict with:
        pos_count, neg_count, zero_count
        pos_max   (largest positive eigenvalue)
        neg_min   (most negative eigenvalue)
        pos_sum, neg_sum
    """
    evals = np.asarray(eigenvalues, dtype=np.float64)
    pos = evals[evals > 1e-10]
    neg = evals[evals < -1e-10]
    return {
        'pos_count': int(len(pos)),
        'neg_count': int(len(neg)),
        'zero_count': int(len(evals) - len(pos) - len(neg)),
        'pos_max':  float(pos.max())  if len(pos) > 0 else 0.0,
        'neg_min':  float(neg.min())  if len(neg) > 0 else 0.0,
        'pos_sum':  float(pos.sum())  if len(pos) > 0 else 0.0,
        'neg_sum':  float(neg.sum())  if len(neg) > 0 else 0.0,
    }
