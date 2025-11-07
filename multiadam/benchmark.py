import argparse
import time
import os
from trainer import Trainer

os.environ["DDEBACKEND"] = "pytorch"

import numpy as np
import torch
import deepxde as dde
from src.model.laaf import DNN_GAAF, DNN_LAAF
from src.optimizer import MultiAdam, LR_Adaptor, LR_Adaptor_NTK, Adam_LBFGS

# from src.pde.burgers import Burgers1D, Burgers2D
# from src.pde.chaotic import GrayScottEquation, KuramotoSivashinskyEquation
# from src.pde.heat import Heat2D_VaryingCoef, Heat2D_Multiscale, Heat2D_ComplexGeometry, Heat2D_LongTime, HeatND
# from src.pde.ns import NS2D_LidDriven, NS2D_BackStep, NS2D_LongTime
# from src.pde.poisson import Poisson2D_Classic, PoissonBoltzmann2D, Poisson3D_ComplexGeometry, Poisson2D_ManyArea, PoissonND
# from src.pde.wave import Wave1D, Wave2D_Heterogeneous, Wave2D_LongTime
# from src.pde.inverse import PoissonInv, HeatInv
from src.pde.convection import Convection1D
from src.pde.reaction_diffusion import ReactionDiffusion1D, Reaction1D, Diffusion1D
from src.utils.args import parse_hidden_layers, parse_loss_weight
from src.utils.callbacks import (
    TesterCallback,
    PlotCallback,
    LossCallback,
    ModelSaveCallback,
    ModelCheckpointCallback,
)
from src.utils.rar import rar_wrapper

# It is recommended not to modify this example file.
# Please copy it as benchmark_xxx.py and make changes according to your own ideas.
# pde_list = \
#     [Burgers1D, Burgers2D] + \
#     [Poisson2D_Classic, PoissonBoltzmann2D, Poisson3D_ComplexGeometry, Poisson2D_ManyArea] + \
#     [Heat2D_VaryingCoef, Heat2D_Multiscale, Heat2D_ComplexGeometry, Heat2D_LongTime] + \
#     [NS2D_LidDriven, NS2D_BackStep, NS2D_LongTime] + \

#     [KuramotoSivashinskyEquation, GrayScottEquation] + \
#     [PoissonND, HeatND]

# Updated PDE list to include reaction-diffusion variants
pde_list = [Convection1D]
# pde_list = [ReactionDiffusion1D]

# pde_list += \
#     [(Burgers2D, {"datapath": "ref/burgers2d_1.dat", "icpath": ("ref/burgers2d_init_u_1.dat", "ref/burgers2d_init_v_1.dat")})] + \
#     [(Burgers2D, {"datapath": "ref/burgers2d_2.dat", "icpath": ("ref/burgers2d_init_u_2.dat", "ref/burgers2d_init_v_2.dat")})] + \
#     [(Burgers2D, {"datapath": "ref/burgers2d_3.dat", "icpath": ("ref/burgers2d_init_u_3.dat", "ref/burgers2d_init_v_3.dat")})] + \
#     [(Burgers2D, {"datapath": "ref/burgers2d_4.dat", "icpath": ("ref/burgers2d_init_u_4.dat", "ref/burgers2d_init_v_4.dat")})] + \
#     [(Poisson2D_Classic, {"scale": 2})] + \
#     [(Poisson2D_Classic, {"scale": 4})] + \
#     [(Poisson2D_Classic, {"scale": 8})] + \
#     [(Poisson2D_Classic, {"scale": 16})] + \
#     [(Heat2D_Multiscale, {"init_coef": (5 * np.pi, np.pi)})] + \
#     [(Heat2D_Multiscale, {"init_coef": (10 * np.pi, np.pi)})] + \
#     [(Heat2D_Multiscale, {"init_coef": (40 * np.pi, np.pi)})] + \
#     [(NS2D_LidDriven, {"datapath": "ref/lid_driven_a2.dat", "a": 2})] + \
#     [(NS2D_LidDriven, {"datapath": "ref/lid_driven_a8.dat", "a": 8})] + \
#     [(NS2D_LidDriven, {"datapath": "ref/lid_driven_a16.dat", "a": 16})] + \
#     [(NS2D_LidDriven, {"datapath": "ref/lid_driven_a32.dat", "a": 32})] + \
#     [(Wave1D, {"a": 2})] + \
#     [(Wave1D, {"a": 6})] + \
#     [(Wave1D, {"a": 8})] + \
#     [(Wave1D, {"a": 10})] + \
#     [(HeatND, {"dim": 4})] + \
#     [(HeatND, {"dim": 6})] + \
#     [(HeatND, {"dim": 8})] + \
#     [(HeatND, {"dim": 10})]

# class LossLandscapeCallback(dde.callbacks.Callback):
#     """Monitor and visualize the loss landscape during training."""

#     def __init__(self, log_every=1000, directions=2, alpha=1e-3):
#         super().__init__()
#         self.log_every = log_every
#         self.directions = directions  # Number of random directions to sample
#         self.alpha = alpha  # Perturbation scale
#         self.loss_history = []
#         self.iteration_history = []
#         self.landscape_data = []

#     def on_epoch_end(self):
#         if self.model.train_state.step % self.log_every != 0:
#             return

#         # Store current parameters
#         original_params = [p.data.clone() for p in self.model.net.parameters()]
#         current_loss = self.model.train_state.loss_train

#         # Record current point
#         self.loss_history.append(current_loss)
#         self.iteration_history.append(self.model.train_state.step)

#         # Generate random directions for visualization
#         if len(self.landscape_data) < 10:  # Limit number of landscape samples
#             landscape_point = {"iteration": self.model.train_state.step, "loss": current_loss, "perturbations": []}

#             # Generate random directions and compute loss values
#             for _ in range(self.directions):
#                 # Generate random perturbation direction
#                 random_dirs = []
#                 for p in self.model.net.parameters():
#                     random_dirs.append(torch.randn_like(p.data) * self.alpha)

#                 # Evaluate loss at perturbed points (positive direction)
#                 for i, (p, d) in enumerate(zip(self.model.net.parameters(), random_dirs)):
#                     p.data.add_(d)

#                 # Use DeepXDE's method to compute losses
#                 _, losses = self.model._outputs_losses(training=True)
#                 pos_loss = torch.sum(losses).item()  # Sum all loss components

#                 # Restore and go negative direction
#                 for i, (p, d, orig) in enumerate(zip(self.model.net.parameters(), random_dirs, original_params)):
#                     p.data.copy_(orig)
#                     p.data.sub_(d)

#                 # Use DeepXDE's method to compute losses
#                 _, losses = self.model.outputs_losses(training=True)
#                 neg_loss = torch.sum(losses).item()  # Sum all loss components

#                 # Restore original params
#                 for i, (p, orig) in enumerate(zip(self.model.net.parameters(), original_params)):
#                     p.data.copy_(orig)

#                 landscape_point["perturbations"].append({
#                     "positive_loss": pos_loss,
#                     "negative_loss": neg_loss
#                 })

#             self.landscape_data.append(landscape_point)

#         # Plot if needed
#         if self.model.train_state.step % (self.log_every * 10) == 0:
#             self._plot_landscape()

#     def _plot_landscape(self):
#         """Plot the loss landscape."""
#         try:
#             import matplotlib.pyplot as plt

#             plt.figure(figsize=(12, 6))

#             # Plot 1: Loss curve
#             plt.subplot(1, 2, 1)
#             plt.semilogy(self.iteration_history, self.loss_history)
#             plt.xlabel('Iteration')
#             plt.ylabel('Loss')
#             plt.title('Training Loss')

#             # Plot 2: Loss landscape samples
#             plt.subplot(1, 2, 2)
#             colors = plt.cm.viridis(np.linspace(0, 1, len(self.landscape_data)))

#             for i, point in enumerate(self.landscape_data):
#                 x = []
#                 y = []
#                 for pert in point["perturbations"]:
#                     x.append(-1)
#                     y.append(pert["negative_loss"])
#                     x.append(1)
#                     y.append(pert["positive_loss"])

#                 plt.plot(x, y, 'o-', color=colors[i],
#                          alpha=0.7, label=f'Iter {point["iteration"]}')

#             plt.xlabel('Perturbation Direction')
#             plt.ylabel('Loss')
#             plt.title('Loss Landscape Samples')
#             plt.legend()

#             plt.tight_layout()
#             save_path = f"loss_landscape_{self.model.train_state.step}.png"
#             plt.savefig(save_path)
#             plt.close()
#             print(f"Saved loss landscape plot to {save_path}")
#         except Exception as e:
#             print(f"Error plotting loss landscape: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PINNBench trainer")
    parser.add_argument("--name", type=str, default="benchmark")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hidden-layers", type=str, default="100*5")
    parser.add_argument("--loss-weight", type=str, default="")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--iter", type=int, default=20000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--plot-every", type=int, default=2000)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--method", type=str, default="multiadam")
    parser.add_argument("--beta", type=float, default=40)
    parser.add_argument("--n_colloc", type=int, default=20000)
    # Reaction-diffusion parameters
    parser.add_argument("--alpha", type=float, default=5.0, help="Growth rate")
    parser.add_argument("--tau", type=float, default=4.0, help="Spreading speed")
    parser.add_argument(
        "--zeta",
        type=float,
        default=None,
        help="Initial sharpness (default: 1/(2*(pi/4)^2))",
    )
    # Legacy parameters for backward compatibility
    parser.add_argument(
        "--nu", type=float, default=1.0, help="Diffusion coefficient (legacy)"
    )
    parser.add_argument(
        "--rho", type=float, default=1.0, help="Reaction coefficient (legacy)"
    )
    parser.add_argument(
        "--model-save-dir",
        type=str,
        default=None,
        help="Custom directory to save trained models",
    )
    parser.add_argument(
        "--data-seed",
        type=int,
        default=42,
        help="Fixed seed for data generation (ensures same training data)",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help="Seed for model initialization (for CKA analysis)",
    )

    command_args = parser.parse_args()

    # Handle seeds properly for CKA analysis
    data_seed = command_args.data_seed  # Fixed seed for data generation
    model_seed = (
        command_args.model_seed
        if command_args.model_seed is not None
        else command_args.seed
    )

    # Set data generation seed first (this affects training data sampling)
    if data_seed is not None:
        dde.config.set_random_seed(data_seed)
        print(f"Data generation seed set to: {data_seed}")

    # Legacy seed handling for backward compatibility
    seed = command_args.seed
    if seed is not None and command_args.model_seed is None:
        dde.config.set_random_seed(seed)
        print(f"Using legacy seed for both data and model: {seed}")

    date_str = time.strftime("%m.%d-%H.%M.%S", time.localtime())
    trainer = Trainer(f"{date_str}-{command_args.name}", command_args.device)

    for pde_config in pde_list:

        def get_model_dde():
            # Set model initialization seed (only affects weights, not data)
            if model_seed is not None:
                torch.manual_seed(model_seed)
                np.random.seed(model_seed)
                print(f"Model initialization seed set to: {model_seed}")

            if isinstance(pde_config, tuple):
                # Add command line arguments to the kwargs
                kwargs = pde_config[1].copy()
                if pde_config[0] == Convection1D:
                    kwargs["beta"] = command_args.beta
                    kwargs["n_colloc"] = command_args.n_colloc
                elif pde_config[0] == ReactionDiffusion1D:
                    kwargs["alpha"] = command_args.alpha
                    kwargs["tau"] = command_args.tau
                    if command_args.zeta is not None:
                        kwargs["zeta"] = command_args.zeta
                    kwargs["n_colloc"] = command_args.n_colloc
                elif pde_config[0] == Reaction1D:
                    kwargs["alpha"] = command_args.alpha
                    if command_args.zeta is not None:
                        kwargs["zeta"] = command_args.zeta
                    kwargs["n_colloc"] = command_args.n_colloc
                elif pde_config[0] == Diffusion1D:
                    kwargs["tau"] = command_args.tau
                    if command_args.zeta is not None:
                        kwargs["zeta"] = command_args.zeta
                    kwargs["n_colloc"] = command_args.n_colloc
                pde = pde_config[0](**kwargs)
            else:
                # For classes without constructor arguments
                if pde_config == Convection1D:
                    pde = pde_config(
                        beta=command_args.beta, n_colloc=command_args.n_colloc
                    )
                elif pde_config == ReactionDiffusion1D:
                    kwargs = {
                        "alpha": command_args.alpha,
                        "tau": command_args.tau,
                        "n_colloc": command_args.n_colloc,
                    }
                    if command_args.zeta is not None:
                        kwargs["zeta"] = command_args.zeta
                    pde = pde_config(**kwargs)
                elif pde_config == Reaction1D:
                    kwargs = {
                        "alpha": command_args.alpha,
                        "n_colloc": command_args.n_colloc,
                    }
                    if command_args.zeta is not None:
                        kwargs["zeta"] = command_args.zeta
                    pde = pde_config(**kwargs)
                elif pde_config == Diffusion1D:
                    kwargs = {
                        "tau": command_args.tau,
                        "n_colloc": command_args.n_colloc,
                    }
                    if command_args.zeta is not None:
                        kwargs["zeta"] = command_args.zeta
                    pde = pde_config(**kwargs)
                else:
                    pde = pde_config()

            # pde.training_points()
            if command_args.method == "gepinn":
                pde.use_gepinn()

            net = dde.nn.FNN(
                [pde.input_dim] + parse_hidden_layers(command_args) + [pde.output_dim],
                "tanh",
                "Glorot normal",
            )
            if command_args.method == "laaf":
                net = DNN_LAAF(
                    len(parse_hidden_layers(command_args)) - 1,
                    parse_hidden_layers(command_args)[0],
                    pde.input_dim,
                    pde.output_dim,
                )
            elif command_args.method == "gaaf":
                net = DNN_GAAF(
                    len(parse_hidden_layers(command_args)) - 1,
                    parse_hidden_layers(command_args)[0],
                    pde.input_dim,
                    pde.output_dim,
                )
            net = net.float()

            # loss_weights = parse_loss_weight(command_args)
            loss_weights = [1.0, 1.0, 1.0]  # PDE, IC, and Periodic BC
            if loss_weights is None:
                loss_weights = np.ones(pde.num_loss)
            else:
                loss_weights = np.array(loss_weights)

            opt = torch.optim.Adam(net.parameters(), command_args.lr)
            if command_args.method == "multiadam":
                opt = MultiAdam(
                    net.parameters(),
                    lr=1e-3,
                    betas=(0.99, 0.99),
                    loss_group_idx=[pde.num_pde],
                )
            elif command_args.method == "lra":
                opt = LR_Adaptor(opt, loss_weights, pde.num_pde)
            elif command_args.method == "ntk":
                opt = LR_Adaptor_NTK(opt, loss_weights, pde)
            elif command_args.method == "lbfgs":
                opt = Adam_LBFGS(
                    net.parameters(),
                    switch_epoch=10000,  # We'll tune this next
                    adam_lr=command_args.lr,  # Use --lr for Adam (e.g., 1e-3)
                    lbfgs_lr=1.0,  # Fixed for L-BFGS
                    lbfgs_max_iter=50,  # Tune as below
                    # Add other params as needed
                )
            model = pde.create_model(net)

            model.compile(opt, loss_weights=loss_weights, metrics=["l2 relative error"])
            if command_args.method == "rar":
                model.train = rar_wrapper(pde, model, {"interval": 1000, "count": 1})
            # the trainer calls model.train(**train_args)
            return model

        def get_model_others():
            model = None
            # create a model object which support .train() method, and param @model_save_path is required
            # create the object based on command_args and return it to be trained
            # schedule the task using trainer.add_task(get_model_other, {training args})
            return model

        # Create callbacks list
        callbacks = [
            TesterCallback(log_every=command_args.log_every),
            PlotCallback(log_every=command_args.plot_every, fast=True),
            LossCallback(verbose=True),
        ]

        # Add model save callback if custom save directory is specified
        if command_args.model_save_dir:
            callbacks.append(
                ModelSaveCallback(
                    save_dir=command_args.model_save_dir,
                    experiment_name=command_args.name,
                    verbose=True,
                )
            )

            # Add checkpoint callback for model similarity analysis
            # Save checkpoints at key epochs: 2000 (LBFGS switch point), 5000, 10000, 15000
            callbacks.append(
                ModelCheckpointCallback(
                    save_dir=command_args.model_save_dir,
                    experiment_name=command_args.name,
                    checkpoint_iterations=[2000, 5000, 10000, 15000, 20000, 25000],
                    verbose=True,
                )
            )

        trainer.add_task(
            get_model_dde,
            {
                "iterations": command_args.iter,
                "display_every": command_args.log_every,
                "callbacks": callbacks,
            },
        )

    trainer.setup(__file__, seed)
    trainer.set_repeat(command_args.repeat)
    trainer.train_all()
    trainer.summary()
