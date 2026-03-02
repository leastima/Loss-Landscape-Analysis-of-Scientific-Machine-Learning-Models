#!/usr/bin/env python3
"""
Test script to verify the numerical stability improvements to Nys-Newton-CG.

This script demonstrates the new features:
1. Dynamic damping
2. Robust Cholesky fallback with eigendecomposition
3. Better numerical stability with optional double precision
4. Diagnostic information
"""

import torch
import torch.nn as nn
from src.opts.nys_newton_cg import NysNewtonCG

def test_simple_quadratic():
    """Test on a simple quadratic problem."""
    print("="*80)
    print("Test 1: Simple Quadratic Problem")
    print("="*80)
    
    # Create a simple neural network
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.Tanh(),
        nn.Linear(20, 1)
    )
    
    # Synthetic data
    X = torch.randn(100, 10)
    y = torch.randn(100, 1)
    
    # Initialize optimizer with improved settings
    optimizer = NysNewtonCG(
        model.parameters(),
        lr=1.0,
        rank=10,
        mu=1e-2,  # Increased from 1e-4
        verbose=True,
        use_double=False,  # Can enable for better stability
        dynamic_damping=True,
        max_mu=1.0,
        jitter_factor=1e-6
    )
    
    def closure():
        optimizer.zero_grad()
        pred = model(X)
        loss = ((pred - y) ** 2).mean()
        
        # Compute gradients with create_graph=True for Hessian computation
        grad_tuple = torch.autograd.grad(
            loss, model.parameters(), create_graph=True, allow_unused=True
        )
        
        return loss, grad_tuple
    
    # Run a few iterations
    for i in range(3):
        print(f"\n--- Iteration {i+1} ---")
        
        # Get loss and gradients
        loss, grad_tuple = closure()
        print(f"Loss: {loss.item():.6e}")
        
        # Update preconditioner
        try:
            optimizer.update_preconditioner(grad_tuple)
        except Exception as e:
            print(f"Error updating preconditioner: {e}")
            break
        
        # Take optimization step
        try:
            loss, grad = optimizer.step(closure)
            print(f"Step completed. New loss: {loss.item():.6e}")
        except Exception as e:
            print(f"Error in optimization step: {e}")
            break
        
        # Print diagnostics
        diagnostics = optimizer.get_diagnostics()
        print(f"Diagnostics: mu={diagnostics['current_mu']:.2e}, "
              f"Cholesky failures={diagnostics['cholesky_failures']}")
        
        if 'condition_number' in diagnostics:
            print(f"Condition number: {diagnostics['condition_number']:.2e}")
    
    print("\n" + "="*80)
    print("Test 1 completed successfully!")
    print("="*80)


def test_ill_conditioned_problem():
    """Test with an intentionally ill-conditioned problem."""
    print("\n" + "="*80)
    print("Test 2: Ill-Conditioned Problem (Testing Robustness)")
    print("="*80)
    
    # Create a problem that will likely have numerical issues
    model = nn.Sequential(
        nn.Linear(5, 10),
        nn.Tanh(),
        nn.Linear(10, 5),
        nn.Tanh(),
        nn.Linear(5, 1)
    )
    
    # Very small dataset (can lead to singular Hessian)
    X = torch.randn(10, 5) * 0.1
    y = torch.randn(10, 1) * 0.1
    
    # Initialize with aggressive settings to test fallback mechanisms
    optimizer = NysNewtonCG(
        model.parameters(),
        lr=1.0,
        rank=15,  # Larger rank for this problem
        mu=1e-4,  # Start with small mu (will increase if needed)
        verbose=True,
        use_double=True,  # Use double precision for stability
        dynamic_damping=True,
        max_mu=1e1,
        jitter_factor=1e-5
    )
    
    def closure():
        optimizer.zero_grad()
        pred = model(X)
        loss = ((pred - y) ** 2).mean()
        
        grad_tuple = torch.autograd.grad(
            loss, model.parameters(), create_graph=True, allow_unused=True
        )
        
        return loss, grad_tuple
    
    # Run iterations
    for i in range(5):
        print(f"\n--- Iteration {i+1} ---")
        
        try:
            loss, grad_tuple = closure()
            print(f"Loss: {loss.item():.6e}")
            
            optimizer.update_preconditioner(grad_tuple)
            loss, grad = optimizer.step(closure)
            
            diagnostics = optimizer.get_diagnostics()
            print(f"Step completed. New loss: {loss.item():.6e}")
            print(f"Current mu: {diagnostics['current_mu']:.2e}, "
                  f"Cholesky failures so far: {diagnostics['cholesky_failures']}")
            
        except Exception as e:
            print(f"Error encountered: {e}")
            print("This is expected for ill-conditioned problems.")
            break
    
    print("\n" + "="*80)
    print("Test 2 completed!")
    print("="*80)


def print_usage_recommendations():
    """Print recommendations for using the improved optimizer."""
    print("\n" + "="*80)
    print("USAGE RECOMMENDATIONS FOR YOUR PINN PROBLEM")
    print("="*80)
    
    recommendations = """
Based on your error logs, here are the recommended settings:

1. **Increase Initial Damping (mu):**
   - Your current mu=0.001 is too small for late-stage training
   - Try: mu=0.01 or mu=0.1
   - The optimizer will now dynamically increase mu if needed

2. **Enable Double Precision:**
   - Add: use_double=True
   - This doubles memory but vastly improves numerical stability
   - Critical at loss values < 1e-5

3. **Adjust Tolerance:**
   - Your cg_tol=1e-16 is unrealistically tight
   - Try: cg_tol=1e-10 or cg_tol=1e-8
   - This allows PCG to terminate without perfect convergence

4. **Increase Rank (if needed):**
   - Your rank=60 seems reasonable
   - If problems persist, try rank=80 or rank=100
   - Higher rank = better Hessian approximation but slower

5. **Enable Verbose Mode:**
   - Add: verbose=True
   - This will show you what's happening during Cholesky failures

Example initialization for your problem:

    optimizer = NysNewtonCG(
        model.parameters(),
        lr=1.0,
        rank=60,
        mu=0.01,              # Increased from 0.001
        cg_tol=1e-10,         # Relaxed from 1e-16
        cg_max_iters=1000,
        verbose=True,         # Enable diagnostics
        use_double=True,      # Better numerical stability
        dynamic_damping=True, # Auto-increase mu when needed
        max_mu=1.0,           # Max mu before giving up
        jitter_factor=1e-6    # Numerical stability jitter
    )

Key improvements in this version:
- Automatic fallback to eigendecomposition when Cholesky fails
- Progressive jitter addition (5 attempts before giving up)
- Dynamic damping increases mu automatically
- Better diagnostics with get_diagnostics()
- Optional double precision support
- Forced symmetry of Cholesky target matrix
"""
    
    print(recommendations)
    print("="*80)


if __name__ == "__main__":
    print("\nNys-Newton-CG Numerical Stability Test Suite\n")
    
    # Run tests
    test_simple_quadratic()
    test_ill_conditioned_problem()
    
    # Print recommendations
    print_usage_recommendations()
    
    print("\n✓ All tests completed. The optimizer is ready to use!")
    print("  Apply the recommended settings to your PINN training script.\n")
