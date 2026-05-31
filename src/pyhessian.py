'''
Original paper: PyHessian: Neural Networks Through the Lens of the Hessian (https://arxiv.org/abs/1912.07145)
Original authors implementation: https://github.com/amirgholami/PyHessian

Code is adapted to work with PINNs. 
'''

import torch
import numpy as np

### utility functions ###

"""
Compute the inner product of two lists of tensors xs, ys.
"""
def group_product(xs, ys):
  return sum([torch.sum(x * y) for (x, y) in zip(xs, ys)])

"""
Compute the updated list of tensors (params) in the corresponding list of direction tensors (update) with given step size (alpha). 
"""
def group_add(params, update, alpha=1):
  for i, p in enumerate(params):
    p.data.add_(update[i], alpha=alpha)
  return params

"""
Normalize a vector (represented as a list of tensors). . 
"""
def normalization(v):
  s = group_product(v, v)
  s = s ** 0.5
  s = s.cpu().item()
  v = [vi / (s + 1e-6) for vi in v]
  return v

"""
Orthonormalize vector w to a list of vectors (v_list). 
"""
def orthonormalization(w, v_list):
  for v in v_list:
    w = group_add(w, v, alpha=-group_product(w, v))
  return normalization(w)

"""
Compute the HVP where gradsH is the gradient at the current point, params is the corresponding variables, and v is the vector. 
"""
def hessian_vector_product(gradsH, params, v):
  hv = torch.autograd.grad(gradsH, params, grad_outputs=v, only_inputs=True, retain_graph=True)
  return hv

### hessian class ###

class hessian():
  """
  Class for computing spectral density of (L-BFGS) pre-conditioned Hessian. 

  - model: instance of PINN
  - pred_func: prediction function
  - loss_func: loss function
  - data: tuple of spatial and temporal inputs
  - loss_comp: string indicating which component of the loss to use (will use total loss for any value other than "res", "bc", or "ic")
  - device: string indicating which CUDA device to use (where both model and data reside)
  """
  def __init__(self, model, pred_func, loss_func, data, loss_comp=None, device='cuda'):
    self.model = model.eval()
    self.pred_func = pred_func
    self.loss_func = loss_func
    self.x, self.t = data
    self.device = device

    # get model parameters and gradient
    self.model.zero_grad()
    outputs = self.pred_func(self.x, self.t, self.model)
    loss_res, loss_bc, loss_ic = self.loss_func(self.x, self.t, outputs)
    if loss_comp == "res": 
      loss = loss_res + torch.nn.MSELoss()(outputs[0] * 0, torch.zeros_like(outputs[0]))  # second term ensures all model parameters are in the graph
    elif loss_comp == "bc": 
      loss = loss_bc
    elif loss_comp == "ic": 
      loss = loss_ic
    elif loss_comp == "data":
      # H_data == H_bc + H_ic (Hessian is linear in loss).  Combining them
      # into a single backward pass is equivalent and lets us treat 'data'
      # uniformly with the other components.
      loss = loss_bc + loss_ic
    else: 
      loss = loss_res + loss_bc + loss_ic

    grad_tuple = torch.autograd.grad(loss, self.model.parameters(), create_graph=True)
        
    self.params = [param for param in self.model.parameters() if param.requires_grad]
    self.gradsH = [gradient if gradient is not None else 0.0 for gradient in grad_tuple]

  """
  Function for performing spectral density computation. 

  INPUT: 
  - num_iter: number of iterations for Lanczos
  - num_run: number of runs
  OUTPUT: 
  - eigen_list_full: list eigenvalues for each run
  - weight_list_full: list of corresponding densities for each run
  """
  def density(self, num_iter=100, num_run=1):
    eigen_list_full = []
    weight_list_full = []

    for k in range(num_run):
      # generate Rademacher random variables
      v = [2 * torch.randint_like(p, high=2, device=self.device) - 1 for p in self.params]
      v = normalization(v)

      # Lanczos initlization
      v_list = [v]
      w_list = []
      alpha_list = []
      beta_list = []

      # run Lanczos
      for i in range(num_iter):
        self.model.zero_grad()
        w_prime = [torch.zeros(p.size()).to(self.device) for p in self.params]
        if i == 0:
          w_prime = hessian_vector_product(self.gradsH, self.params, v)
          alpha = group_product(w_prime, v)
          alpha_list.append(alpha.cpu().item())
          w = group_add(w_prime, v, alpha=-alpha)
          w_list.append(w)
        else:
          beta = torch.sqrt(group_product(w, w))
          beta_list.append(beta.cpu().item())
          if beta_list[-1] != 0.:
            v = orthonormalization(w, v_list)
            v_list.append(v)
          else:
            w = [torch.randn(p.size()).to(self.device) for p in self.params]
            v = orthonormalization(w, v_list)
            v_list.append(v)
          w_prime = hessian_vector_product(self.gradsH, self.params, v)
          alpha = group_product(w_prime, v)
          alpha_list.append(alpha.cpu().item())
          w_tmp = group_add(w_prime, v, alpha=-alpha)
          w = group_add(w_tmp, v_list[-2], alpha=-beta)

      # piece together tridiagonal matrix
      T = torch.zeros(num_iter, num_iter).to(self.device)
      for i in range(len(alpha_list)):
        T[i, i] = alpha_list[i]
        if i < len(alpha_list) - 1:
          T[i + 1, i] = beta_list[i]
          T[i, i + 1] = beta_list[i]

      eigenvalues, eigenvectors = torch.linalg.eig(T)

      eigen_list = eigenvalues.real
      weight_list = torch.pow(eigenvectors[0,:], 2)
      eigen_list_full.append(list(eigen_list.cpu().numpy()))
      weight_list_full.append(list(weight_list.cpu().numpy()))

    return eigen_list_full, weight_list_full

  """
  Function for finding eigenvalues and eigenvectors using power iteration. 

  INPUT: 
  - max_num_iter: maximum number of iterations for each eigenvalue
  - top_n: number of top n eigenvalues to discover
  OUTPUT: 
  - eigenvalues: eigenvalues
  - eigenvectors: corresponding eigenvectors
  - iter_used: number of iterations until convergence for each eigenvalue
  """
  def eigenvalues(self, max_num_iter=500, tol=1e-3, top_n=1):
    assert top_n >= 1

    device = self.device

    eigenvalues = []
    eigenvectors = []
    iter_used = np.zeros(top_n)

    computed_dim = 0

    while computed_dim < top_n:
        eigenvalue = None
        v = [torch.randn(p.size()).to(device) for p in self.params]  # generate random vector
        v = normalization(v)  # normalize the vector

        for i in range(max_num_iter):
            iter_used[computed_dim] += 1
            v = orthonormalization(v, eigenvectors)
            self.model.zero_grad()

            Hv = hessian_vector_product(self.gradsH, self.params, v)
            tmp_eigenvalue = group_product(Hv, v).cpu().item()

            v = normalization(Hv)

            if eigenvalue == None:
                eigenvalue = tmp_eigenvalue
            else:
                if abs(eigenvalue - tmp_eigenvalue) / (abs(eigenvalue) + 1e-6) < tol:
                    break
                else:
                    eigenvalue = tmp_eigenvalue
        eigenvalues.append(eigenvalue)
        eigenvectors.append(v)
        computed_dim += 1

    return eigenvalues, eigenvectors, iter_used

  def lanczos_with_ritz(self, num_iter=150, num_run=1):
    """
    Run Lanczos algorithm; return SLQ density data AND approximate Ritz eigenpairs.

    The Krylov basis built during Lanczos is reused to compute Ritz vectors at
    essentially zero extra cost (no power-iteration rounds needed).

    Returns
    -------
    eigen_list_full  : list[list[float]], shape (num_run, num_iter) – SLQ eigenvalues
    weight_list_full : list[list[float]], shape (num_run, num_iter) – SLQ weights
    ritz_eigs_full   : list[np.ndarray], shape (num_run, num_iter) – Ritz eigenvalues,
                        sorted descending by value
    ritz_vecs_full   : list[np.ndarray], shape (num_run, num_params, num_iter) –
                        corresponding Ritz vectors (columns), NOT yet orthonormalised
    """
    import numpy as _np

    eigen_list_full, weight_list_full = [], []
    ritz_eigs_full,  ritz_vecs_full   = [], []

    for k in range(num_run):
      # ── initialise random starting vector ───────────────────────────────────
      v = [2 * torch.randint_like(p, high=2, device=self.device) - 1
           for p in self.params]
      v = normalization(v)

      v_list      = [v]
      v_np_list   = [_np.concatenate([vi.detach().cpu().numpy().flatten()
                                      for vi in v])]   # Krylov basis as numpy
      alpha_list, beta_list = [], []
      w = None

      # ── Lanczos iterations ───────────────────────────────────────────────────
      for i in range(num_iter):
        self.model.zero_grad()

        if i == 0:
          w_prime = hessian_vector_product(self.gradsH, self.params, v)
          alpha   = group_product(w_prime, v)
          alpha_list.append(alpha.cpu().item())
          w = group_add(w_prime, v, alpha=-alpha)
        else:
          beta = torch.sqrt(group_product(w, w))
          beta_list.append(beta.cpu().item())
          if beta_list[-1] != 0.:
            v = orthonormalization(w, v_list)
            v_list.append(v)
          else:
            w_rand = [torch.randn(p.size()).to(self.device) for p in self.params]
            v = orthonormalization(w_rand, v_list)
            v_list.append(v)

          # Save numpy copy of the new Lanczos basis vector
          v_np_list.append(_np.concatenate([vi.detach().cpu().numpy().flatten()
                                            for vi in v]))

          w_prime = hessian_vector_product(self.gradsH, self.params, v)
          alpha   = group_product(w_prime, v)
          alpha_list.append(alpha.cpu().item())
          w_tmp = group_add(w_prime, v, alpha=-alpha)
          w     = group_add(w_tmp, v_list[-2], alpha=-beta)

      # ── build tridiagonal T and diagonalise ─────────────────────────────────
      T = torch.zeros(num_iter, num_iter).to(self.device)
      for i in range(len(alpha_list)):
        T[i, i] = alpha_list[i]
        if i < len(alpha_list) - 1:
          T[i + 1, i] = beta_list[i]
          T[i, i + 1] = beta_list[i]

      eigenvalues, eigenvectors = torch.linalg.eig(T)
      eigen_list  = eigenvalues.real
      weight_list = torch.pow(eigenvectors[0, :], 2)

      eigen_list_full.append(list(eigen_list.cpu().numpy()))
      weight_list_full.append(list(weight_list.cpu().numpy()))

      # ── Ritz vectors = V_lanczos @ eigenvectors_of_T ────────────────────────
      # v_np_list has exactly num_iter entries (indices 0 … num_iter-1)
      V_matrix   = _np.stack(v_np_list[:num_iter], axis=1)    # (num_params, num_iter)
      eig_vecs_r = eigenvectors.real.cpu().detach().numpy()   # (num_iter, num_iter)
      ritz_vecs  = V_matrix @ eig_vecs_r                      # (num_params, num_iter)

      # Sort by descending eigenvalue
      eigs     = eigenvalues.real.cpu().numpy()
      sort_idx = _np.argsort(eigs)[::-1].copy()
      ritz_eigs_full.append(eigs[sort_idx])
      ritz_vecs_full.append(ritz_vecs[:, sort_idx])

    return eigen_list_full, weight_list_full, ritz_eigs_full, ritz_vecs_full

  def topk_eigenpairs(self, num_iter=100, top_k=50, num_run=1,
                       reorth='cgs2', final_qr=False):
    """
    Lanczos-based top-K (eigenvalue, eigenvector) extractor.

    This is essentially `density()` with three robustness upgrades:

      1. The Krylov basis V is kept (numpy float64) so we can form Ritz
         vectors  V_K @ U_T  at the end (U_T = eigenvectors of T).

      2. The MGS reorth used by `density()` is replaced (or doubled) by
         CGS-2 (twice classical Gram-Schmidt), which is the textbook
         remedy for loss-of-orthogonality during Lanczos.  Cost is 2× a
         single MGS pass — negligible compared to one HVP.

      3. (optional, off by default) After Ritz vectors are formed, a QR
         decomposition is performed on the top-K columns.  This guarantees
         orthonormality of the *subspace basis* but DESTROYS the per-column
         (λ, v) pairing (each Q-column is a linear combination of the
         original Ritz vectors).  Use only for subspace-overlap work.

    Parameters
    ----------
    num_iter : int   – Krylov subspace size (≈1.5 × top_k recommended;
                        DO NOT exceed ~110 for vanilla Lanczos)
    top_k    : int   – number of (λ, v) pairs to return
    num_run  : int   – # of independent random restarts
    reorth   : str   – 'mgs'  (single MGS, same as density(), cheap)
                       'cgs2' (twice classical GS, robust — recommended)
    final_qr : bool  – if True, QR-orthonormalise top-K Ritz vectors.
                        Use this for SUBSPACE OVERLAP. Do NOT use it if
                        you need individual (λ_i, v_i) pairs that satisfy
                        Hv_i ≈ λ_i v_i.  Default: False.

    Returns
    -------
    eigvals_full : list of np.ndarray, length num_run, each shape (top_k,)
                    descending by eigenvalue
    eigvecs_full : list of np.ndarray, length num_run, each shape (P, top_k)
                    columns are eigenvectors (or orthonormal subspace basis
                    if final_qr=True)
    """
    import numpy as _np  # 本函数里大量 numpy 稠密小矩阵运算，与 torch 解耦

    # Krylov 维 num_iter 必须 ≥ 要截取的 Ritz 对个数 top_k，否则 T 太小无法给出 K 个独立 Ritz 值
    if top_k > num_iter:
      raise ValueError(f'top_k ({top_k}) must be ≤ num_iter ({num_iter})')

    # 每个 num_run 独立重启会各产出一组 (eigvals, eigvecs)，通常 num_run=1
    eigvals_full, eigvecs_full = [], []

    def _reorth(w_t, v_list_t):
      """把当前 Lanczos 向量 w_t 在已有 Krylov 基 v_list_t 上做正交化再单位化。

      - reorth=='mgs'：与 density() 相同，单次修正 Gram–Schmidt（便宜，长跑易失正交）。
      - reorth=='cgs2'：两遍经典 GS + 最后 normalization（CGS-2，数值上更稳，推荐）。
      """
      if reorth == 'mgs':
        return orthonormalization(w_t, v_list_t)
      # CGS-2：第一遍去掉在已有基上的投影；第二遍再减一次残差投影，抑制舍入误差积累
      for _ in range(2):
        # 当前 w 在每个历史基向量上的内积（标量列表）
        coefs = [group_product(w_t, vv) for vv in v_list_t]
        # 从 w 中减去这些分量，使 w 与 v_list_t 中每个向量正交
        for c, vv in zip(coefs, v_list_t):
          w_t = group_add(w_t, vv, alpha=-c)
      # 单位化，得到下一个 Lanczos 方向 v_{i+1}
      return normalization(w_t)

    for k in range(num_run):
      # ── 随机初始向量 v₁：每个参数块独立 Rademacher ±1，与 SLQ / density 惯例一致 ──
      v = [2 * torch.randint_like(p, high=2, device=self.device) - 1
           for p in self.params]
      v = normalization(v)  # 展平后 L2 范数归一为 1（全体参数视作一个大向量）

      # v_list：torch 版 Krylov 基，供 HVP 与 _reorth 使用
      v_list      = [v]
      # v_np_list：同一组基拼成 float64 大向量，列 = 各步 v_i，后面做 V @ U 得 Ritz 向量
      v_np_list   = [_np.concatenate([vi.detach().cpu().numpy().flatten()
                                      for vi in v]).astype(_np.float64)]
      # alpha_i = v_i^T H v_i，beta_i = ||w_i||，存成 Lanczos 三对角 T 的对角/次对角
      alpha_list, beta_list = [], []
      w = None  # 第 0 步用不到 beta；i≥1 时 w 是上一步递推出的未正交化向量

      # ── Lanczos 主循环：共 num_iter 步，每步至少 1 次 HVP ───────────────────
      for i in range(num_iter):
        self.model.zero_grad()  # 防止 autograd 图残留；HVP 内部会再建图

        if i == 0:
          # 第一步：w' = H v₁，α₁ = v₁^T w'，w = w' - α₁ v₁（Lanczos 递推初始化）
          w_prime = hessian_vector_product(self.gradsH, self.params, v)
          alpha   = group_product(w_prime, v)
          alpha_list.append(alpha.cpu().item())
          w = group_add(w_prime, v, alpha=-alpha)
        else:
          # β_{i-1} = ||w_{i-1}||；若 β=0 说明 Krylov 子空间已不变，换随机方向避免除零
          beta = torch.sqrt(group_product(w, w))
          beta_list.append(beta.cpu().item())
          if beta_list[-1] != 0.:
            v = _reorth(w, v_list)  # 把 w 正交化到已有基上，得到新的 v_i
            v_list.append(v)
          else:
            w_rand = [torch.randn(p.size()).to(self.device) for p in self.params]
            v = _reorth(w_rand, v_list)
            v_list.append(v)

          # 把本步的 v_i 追加到 numpy 基矩阵（与 v_list 同步增长）
          v_np_list.append(_np.concatenate([vi.detach().cpu().numpy().flatten()
                                            for vi in v]).astype(_np.float64))

          # α_i = v_i^T H v_i；w' = H v_i - α_i v_i；w = w' - β_{i-1} v_{i-2}（标准三步递推）
          w_prime = hessian_vector_product(self.gradsH, self.params, v)
          alpha   = group_product(w_prime, v)
          alpha_list.append(alpha.cpu().item())
          w_tmp = group_add(w_prime, v, alpha=-alpha)
          w     = group_add(w_tmp, v_list[-2], alpha=-beta)

      # ── 由 α、β 组装对称三对角 T，在 R^L 上精确对角化（L≪P，很便宜）────────
      L = len(alpha_list)  # 应等于 num_iter
      T = _np.zeros((L, L), dtype=_np.float64)
      for i in range(L):
        T[i, i] = alpha_list[i]
        if i < L - 1:
          T[i+1, i] = beta_list[i]  # 下三角
          T[i,   i+1] = beta_list[i]  # 对称上三角
      # eigh 升序；Ritz 值是 T 的特征值，是 H 在 Krylov 子空间上的 Rayleigh–Ritz 近似
      eigs_T, U_T = _np.linalg.eigh(T)            # ascending
      eigs_T = eigs_T[::-1]; U_T = U_T[:, ::-1]   # 改为降序，与「最大特征值在前」约定一致

      # ── Ritz 向量 = Krylov 基矩阵 V_K 乘以 T 的特征向量矩阵 U_T ───────────
      # V_K: (P, L)，每列是一个展平后的 Lanczos 基向量；ritz_vecs[:,j] 对应 Ritz 值 eigs_T[j]
      V_K = _np.stack(v_np_list[:L], axis=1)      # (P, L)
      ritz_vecs = V_K @ U_T                        # (P, L)

      # 只保留前 top_k 个（已按特征值降序），拷贝避免后续被原地修改
      eigvals_top = eigs_T[:top_k].copy()
      eigvecs_top = ritz_vecs[:, :top_k].copy()

      # ── 可选：对 top_k 列做 QR，得到严格标准正交基（用于子空间 overlap / Grassmann）──
      # 注意：QR 后列不再是单个 Ritz 特征向量，(λ_i, 第 i 列) 的逐对 Rayleigh 意义被破坏
      if final_qr:
        Q, _R = _np.linalg.qr(eigvecs_top)        # (P, top_k)，Q 列标准正交
        eigvecs_top = Q

      # 本 run 的结果追加到列表（支持 num_run>1 时多组输出）
      eigvals_full.append(eigvals_top)
      eigvecs_full.append(eigvecs_top)

    return eigvals_full, eigvecs_full

  def trace(self, num_samples=100, tol=1e-3):
    trace_estimates = []
    prev_avg = None

    for i in range(num_samples):
        v = [2 * torch.randint_like(p, high=2, device=self.device) - 1 for p in self.params]
        Hv = hessian_vector_product(self.gradsH, self.params, v)
        trace_i = group_product(v, Hv).cpu().item()
        trace_estimates.append(trace_i)

        current_avg = sum(trace_estimates) / len(trace_estimates)

        if prev_avg is not None:
            rel_change = abs(current_avg - prev_avg) / (abs(prev_avg) + 1e-6)
            if rel_change < tol:
                break

        prev_avg = current_avg

    return current_avg
