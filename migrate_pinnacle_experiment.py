# opt_for_pinns/migrate_pinnacle_experiment.py
"""
Migration helper for running PINNacle-style experiments in opt_for_pinns
"""

import argparse
import torch
import wandb
from src.models import UnifiedPINN, create_pinn_model
from src.train_utils import create_pde_config, create_unified_trainer, train_unified

def migrate_pinnacle_experiment(args):
    """
    Run a PINNacle-style experiment using opt_for_pinns infrastructure
    """
    
    # Create PDE configuration
    pde_params = {
        'beta': args.beta,
    }
    if hasattr(args, 'alpha'):
        pde_params['alpha'] = args.alpha
    if hasattr(args, 'tau'):
        pde_params['tau'] = args.tau
    
    pde_config = create_pde_config(
        pde_name=args.pde,
        pde_params=pde_params,
        loss_name=args.loss
    )
    
    # Create model (PINNacle-style)
    model = create_pinn_model(
        model_type='unified',
        in_dim=2,  # x, t
        hidden_dim=args.num_neurons,
        out_dim=1,
        num_layer=args.num_layers,
        activation='tanh'
    )
    
    # Create optimizer configuration
    optimizer_config = {
        'name': args.opt,
        'params': {
            'lr': args.lr if hasattr(args, 'lr') else 1e-3
        }
    }
    
    # Create trainer
    trainer = create_unified_trainer(
        model=model,
        pde_config=pde_config,
        optimizer_config=optimizer_config,
        device=f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    )
    
    # Run training with wandb
    if args.wandb_project:
        with wandb.init(project=args.wandb_project, config=vars(args)):
            train_unified(
                trainer_dict=trainer,
                n_x=args.num_x,
                n_t=args.num_t,
                n_res=args.num_res,
                num_epochs=args.epochs,
                wandb_project=args.wandb_project,
                save_model_path=args.save_model
            )
    else:
        train_unified(
            trainer_dict=trainer,
            n_x=args.num_x,
            n_t=args.num_t,
            n_res=args.num_res,
            num_epochs=args.epochs,
            save_model_path=args.save_model
        )
    
    return trainer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Migrate PINNacle experiment to opt_for_pinns')
    parser.add_argument('--pde', type=str, default='convection')
    parser.add_argument('--opt', type=str, default='adam_lbfgs')
    parser.add_argument('--beta', type=float, default=40.0)
    parser.add_argument('--alpha', type=float, default=5.0)
    parser.add_argument('--tau', type=float, default=4.0)
    parser.add_argument('--num_neurons', type=int, default=50)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--loss', type=str, default='mse')
    parser.add_argument('--num_x', type=int, default=257)
    parser.add_argument('--num_t', type=int, default=101)
    parser.add_argument('--num_res', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--wandb_project', type=str, default='unified_pinns')
    parser.add_argument('--save_model', type=str, default=None)
    
    args = parser.parse_args()
    trainer = migrate_pinnacle_experiment(args)
    print("Migration experiment completed successfully!")