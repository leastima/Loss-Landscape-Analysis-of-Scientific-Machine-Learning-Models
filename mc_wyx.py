# import wandb 
import argparse
import sys
import traceback
import torch
import os
import numpy as np
import math
import copy
import json
import time
from collections import OrderedDict

from src.train_utils import *
from src.models import PINN
from src.curves import *

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def loss_total(loss_res, loss_ic, loss_bc):
    return loss_res + loss_ic + loss_bc

def loss_f(loss_res, loss_ic, loss_bc):
    return loss_res

def loss_u(loss_ref, loss_ic, loss_bc):
    return loss_ic

def loss_b(loss_ref, loss_ic, loss_bc):
    return loss_bc

class SimpleCurveWrapper(torch.nn.Module):
    """
    可微分的贝塞尔曲线包装器，用于在模型参数空间中插值。
    支持梯度反传，训练中间控制点。
    """

    def __init__(self, model1, model2, device, args, num_bends=3):
        super(SimpleCurveWrapper, self).__init__()
        self.device = device
        self.num_bends = num_bends
        self.args = args

        # 保存起点和终点模型
        self.start_model = copy.deepcopy(model1).to(device)
        self.end_model = copy.deepcopy(model2).to(device)
        for p in self.start_model.parameters():
            p.requires_grad = False
        for p in self.end_model.parameters():
            p.requires_grad = False

        # 初始化中间控制模型（可训练）
        self.mid_models = torch.nn.ModuleList()
        for i in range(1, num_bends - 1):
            alpha = i / (num_bends - 1)
            mid_model = PINN(
                in_dim=2,
                hidden_dim=args.num_neurons,
                out_dim=1,
                num_layer=args.num_layers
            ).to(device)
            # 初始化为线性插值
            with torch.no_grad():
                for (name, p1), (_, p2), (_, pmid) in zip(
                    self.start_model.named_parameters(),
                    self.end_model.named_parameters(),
                    mid_model.named_parameters(),
                ):
                    pmid.copy_((1 - alpha) * p1 + alpha * p2)
            self.mid_models.append(mid_model)

        # 创建贝塞尔系数计算器
        self.coeff_layer = Bezier(num_bends, device)

    def forward(self, x, t_data, t_curve):
        """
        修复后的 forward: 保证梯度流回 mid_models
        """
        t_tensor = torch.tensor([t_curve], device=self.device, dtype=torch.float32)
        coeffs_t = self.coeff_layer(t_tensor)  # [num_bends]
        control_models = [self.start_model] + list(self.mid_models) + [self.end_model]

        # 创建临时模型用于 forward
        model_t = PINN(
            in_dim=2, hidden_dim=self.args.num_neurons, out_dim=1, num_layer=self.args.num_layers
        ).to(self.device)

        # 直接用 mid_models 的参数做加权和，不使用 state_dict()
        named_params_interp = {}
        for (name, _), param_tuple in zip(model_t.named_parameters(), zip(*[m.parameters() for m in control_models])):
            param_interp = sum(c * p for c, p in zip(coeffs_t, param_tuple))
            named_params_interp[name] = param_interp

        import torch.nn.utils.stateless as stateless
        model_t_func = lambda x_in, t_in: stateless.functional_call(model_t, named_params_interp, (x_in, t_in))
        y_pred = predict(x, t_data, model_t_func)
        return y_pred

    def get_weights_at_t(self, t_val):
        """
        获取在曲线参数 t 处的模型权重（用于评估），不会影响梯度
        """
        t_tensor = torch.tensor([t_val], device=self.device, dtype=torch.float32)
        coeffs_t = self.coeff_layer(t_tensor)
        control_models = [self.start_model] + list(self.mid_models) + [self.end_model]

        param_names = list(self.start_model.state_dict().keys())
        new_state_dict = OrderedDict()

        for name in param_names:
            param_interp = sum(float(c) * m.state_dict()[name] for c, m in zip(coeffs_t, control_models))
            new_state_dict[name] = param_interp

        return new_state_dict


    def evaluate_curve_loss(self, x, t_data, loss_func, cal_loss, t_samples):
        """
        评估曲线在不同t位置的损失（用于验证训练效果）
        """
        loss_list = []
        for t_val in t_samples:
            try:
                y_pred = self.forward(x, t_data, t_val)
                loss_res, loss_bc, loss_ic = loss_func(x, t_data, y_pred)
                loss = cal_loss(loss_res, loss_ic, loss_bc)
                loss_list.append(loss.item())
            except Exception as e:
                print(f"Error in evaluation at t={t_val}: {e}")
                loss_list.append(np.nan)
        return loss_list

    def train_curve(self, dataset_path, args, num_epochs):
        """ 使用 L-BFGS 优化中间控制点，使曲线在不同 t 下平均 PDE 损失最小 """
        device = self.device
        all_params = []
        for mid_model in self.mid_models:
            all_params.extend(mid_model.parameters())

        seed_epoch = 5
        optimizer = torch.optim.LBFGS(
            all_params,
            lr=1.0,
            max_iter=20,
            history_size=seed_epoch,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe"
        )

        data = torch.load(dataset_path, map_location=device)
        x_range, t_range, loss_func, pde_coefs, _ = get_pde(args.pde, args.pde_params, args.loss)
        x = (data['x_res'], data['x_left'], data['x_upper'], data['x_lower'])
        t_data = (data['t_res'], data['t_left'], data['t_upper'], data['t_lower'])

        last_loss = None
        patience_counter = 0
        patience = 10
        tol = 1e-3

        num_of_sample = 10
        segments = np.linspace(0, 1, num_of_sample + 1)
        for epoch in range(num_epochs):
            def closure():
                optimizer.zero_grad()
                total_loss = torch.tensor(0.0, device=device, requires_grad=True)

                # t_samples = segments
                # t_samples = np.array([
                #     np.random.uniform(segments[i], segments[i + 1])
                #     for i in range(num_of_sample)
                # ])
                set_seed(int(epoch / seed_epoch))
                t_samples = np.array([np.random.uniform(segments[i], segments[i+1]) for i in range(num_of_sample)])

                for t_val in t_samples:
                    try:
                        y_pred = self.forward(x, t_data, t_val)
                        loss_res, loss_bc, loss_ic = loss_func(x, t_data, y_pred)
                        loss = loss_res + loss_bc + loss_ic
                        if not torch.isnan(loss) and not torch.isinf(loss):
                            total_loss = total_loss + loss
                    except Exception as e:
                        print(f"[Closure] Error in forward at t={t_val}: {e}")
                        continue
                total_loss = total_loss / num_of_sample
                total_loss.backward()
                return total_loss

            loss_value = optimizer.step(closure)
            loss_scalar = loss_value.item() if hasattr(loss_value, "item") else float(loss_value)
            # print(f"[Epoch {epoch:04d}] loss_avg_over_t_samples={loss_scalar:.6f}")

            # early stopping
            if last_loss is not None:
                if abs(loss_scalar - last_loss) < tol:
                    patience_counter += 1
                else:
                    patience_counter = 0
                    last_loss = loss_scalar
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
            else:
                last_loss = loss_scalar

        return self


def cal_model(param1, param2, alpha, cal_type):
    if cal_type == 'linear':
        return alpha * param2 + (1 - alpha) * param1
    elif cal_type == 'bezier':
        return param1

# main 函数与原逻辑保持一致，略去重复内容，可直接替换原 main
# 其余逻辑（加载模型、线性插值、Bezier 计算、保存结果）均保持原有日志和注释

def main(cuda_id, n_f, pde, pde_param, hc):
    parser = argparse.ArgumentParser()
    parser.add_argument('--pde', type=str,
                        default=pde, help='PDE type')
    parser.add_argument('--pde_params', nargs='+', type=str,
                        default=pde_param, help='PDE coefficients')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='number of layers of the neural net')
    parser.add_argument('--num_neurons', type=int, default=50,
                        help='number of neurons per layer')
    parser.add_argument('--loss', type=str, default='mse',
                        help='type of loss function')
    parser.add_argument('--num_x', type=int, default=257,
                        help='number of spatial sample points (power of 2 + 1)')
    parser.add_argument('--num_t', type=int, default=101,
                        help='number of temporal sample points')
    parser.add_argument('--num_res', type=int, default=n_f,
                        help='number of sampled residual points')
    parser.add_argument('--epochs', type=int, default=1000,
                        help='number of epochs to run')
    parser.add_argument('--wandb_project', type=str,
                        default='pinns', help='W&B project name')
    parser.add_argument('--device', type=str, default=cuda_id, help='GPU to use')
    parser.add_argument('--save_path', type=str, default = '/jumbo/yaoqingyang/batman/sciml_pinns_1/output/', help='path to save the results of experiments')

    # Extract arguments from parser
    args = parser.parse_args()

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    torch.cuda.set_device(device)
    pde_param = json.loads(args.pde_params)

    model_list = []
    if args.pde == "convection":
        model_folder = os.path.join("/jumbo/yaoqingyang/batman/sciml_pinns_1/output/", f'system_{args.pde}', f"N_f_{args.num_res}", f"beta_{float(pde_param['beta'])}")
        dataset_path = os.path.join("./dataset", f'system_{args.pde}', 
                          f'N_f_{args.num_res}',f'beta_{float(pde_param["beta"])}', 'train.pt') 
    elif args.pde == "wave":
        model_folder = os.path.join("/jumbo/yaoqingyang/batman/sciml_pinns_1/output/", f'system_{args.pde}', f"N_f_{args.num_res}", f"beta_{float(pde_param['beta'])}_c_{float(pde_param['c'])}")
        dataset_path = os.path.join("./dataset", f'system_{args.pde}', 
                          f'N_f_{args.num_res}',f"beta_{float(pde_param['beta'])}_c_{float(pde_param['c'])}", 'train.pt') 
    elif args.pde == "reaction":
        model_folder = os.path.join(args.save_path, f'system_{args.pde}', f"N_f_{args.num_res}", f"rho_{float(pde_param['rho'])}")
        dataset_path = os.path.join("./dataset", f'system_{args.pde}', 
                          f"N_f_{args.num_res}", f"rho_{float(pde_param['rho'])}", 'train.pt') 
    elif args.pde == "reaction_diffusion":
        model_folder = os.path.join(args.save_path, f'system_{args.pde}', f"N_f_{args.num_res}", f"nu_{float(pde_param['nu'])}_rho_{float(pde_param['rho'])}")
        dataset_path = os.path.join("./dataset", f'system_{args.pde}', 
                          f"N_f_{args.num_res}", f"nu_{float(pde_param['nu'])}_rho_{float(pde_param['rho'])}", 'train.pt') 

    # 检查模型文件夹是否存在
    if not os.path.exists(model_folder):
        print(f"Model folder {model_folder} does not exist!")
        return

    # 加载模型
    model_files = [f for f in os.listdir(model_folder) if f.endswith(".pt") and hc in f]
    if len(model_files) == 0:
        print(f"No model files found in {model_folder} with pattern '*{hc}*'")
        return
        
    max_model_num = 10
    for filename in sorted(model_files):  # 加载所有模型
        path = os.path.join(model_folder, filename)
        try:
            model = PINN(in_dim=2, hidden_dim=args.num_neurons, out_dim=1, num_layer=args.num_layers).to(device)
            model.load_state_dict(torch.load(path))
            model.eval()
            model_list.append(model)
            print(f"Loaded model: {filename}")

            if len(model_list) == max_model_num:
                break
        except Exception as e:
            print(f"Error loading model {filename}: {e}")

    if len(model_list) < 2:
        print("Need at least 2 models to compute mode connectivity")
        return

    print(f"Loaded {len(model_list)} models for mode connectivity analysis")

    loss_list = [loss_total]
    result = {}
    
    # 计算线性插值的模式连通性
    for cal_loss in loss_list:
        print(f"Computing linear mode connectivity with loss {cal_loss.__name__}")
        lmc_matrix = {}
        for i in range(len(model_list)):
            for j in range(len(model_list)):
                if j <= i:
                    continue
                    
                # print(f"  Linear interpolation between model {i} and model {j}")
                lmc_matrix[i] = lmc_matrix.get(i, {})
                lmc_matrix[i][j] = {}

                model1 = model_list[i].state_dict()
                model2 = model_list[j].state_dict()
                new_state_dict = OrderedDict()

                num_steps = 11  
                cal_type = 'linear'
                error_list = []
                loss_list_linear = []
                alphas = np.linspace(0, 1, num_steps)
                
                for alpha in alphas:
                    for key in model1.keys():
                        if key in model2:
                            new_state_dict[key] = cal_model(model1[key], model2[key], alpha, cal_type)
                        else:
                            raise ValueError(f"Key '{key}' not found in model2")
                        
                    model = PINN(in_dim=2, hidden_dim=args.num_neurons, out_dim=1, num_layer=args.num_layers).to(device)
                    model.load_state_dict(new_state_dict)
                    model.eval()

                    x_range, t_range, loss_func, pde_coefs, _ = get_pde(args.pde, args.pde_params, args.loss)
                    data = torch.load(dataset_path, map_location=device, weights_only=False)
                    x = (data['x_res'], data['x_left'], data['x_upper'], data['x_lower'])
                    t = (data['t_res'], data['t_left'], data['t_upper'], data['t_lower'])
                    data_params = data['data_params']
                
                    loss_res, loss_bc, loss_ic = loss_func(x, t, predict(x, t, model))
                    loss = cal_loss(loss_res, loss_ic, loss_bc)
                    loss_list_linear.append(loss.item())

                    n_x_test = int((args.num_x - 1) / 2) + 1
                    n_t_test = args.num_t
                    x_test, t_test, data_params_test = get_data(x_range, t_range, n_x_test, 
                                                            n_t_test, random=False, device=device)

                    with torch.no_grad():
                        predictions = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
                    targets = get_ref_solutions(args.pde, pde_coefs, x_test, t_test, data_params_test)
                    test_l2re = l2_relative_error(predictions, targets)
                    error_list.append(test_l2re)

                lmc_matrix[i][j]['loss'] = loss_list_linear
                lmc_matrix[i][j]['error'] = error_list

        mc_linear = np.zeros((len(model_list), len(model_list)))

        for i in range(len(model_list)):
            for j in range(len(model_list)):
                if j <= i:
                    mc_linear[i][j] = 0
                else:
                    if i in lmc_matrix and j in lmc_matrix[i]:
                        loss_list_vals = lmc_matrix[i][j]['loss']
                        L_theta = loss_list_vals[-1]
                        L_theta_prime = loss_list_vals[0]
                        mid_losses = np.array(loss_list_vals)
                        midpoint = 0.5 * (L_theta + L_theta_prime)
                        deviations = np.abs(midpoint - mid_losses)
                        t_star_idx = np.argmax(deviations)
                        L_gamma_t_star = mid_losses[t_star_idx]
                        mc_val = midpoint - L_gamma_t_star
                        mc_linear[i][j] = mc_val

        result["lmc_"+cal_loss.__name__] = mc_linear  # 线性插值使用lmc前缀
        mc_linear_nonan = mc_linear.copy()
        mc_linear_nonan[mc_linear_nonan == 0] = np.nan
        print(f'Linear MC ({cal_loss.__name__}): {np.nanmean(mc_linear_nonan):.6f}')

    # 计算贝塞尔曲线的模式连通性 - 对所有模型对进行计算
    for cal_loss in loss_list:
        # print(f"Computing Bezier mode connectivity with loss {cal_loss.__name__}")
        mc_matrix = {}
        
        total_pairs = len(model_list) * (len(model_list) - 1) // 2
        current_pair = 0
        
        for i in range(len(model_list)):
            for j in range(len(model_list)):
                if j <= i:
                    continue
                    
                current_pair += 1
                print(f"  Training Bezier curve between model {i} and model {j} ({current_pair}/{total_pairs})")
                mc_matrix[i] = mc_matrix.get(i, {})
                mc_matrix[i][j] = {}
                
                try:
                    # 创建贝塞尔曲线包装器并训练
                    curve_wrapper = SimpleCurveWrapper(model_list[i], model_list[j], device, args, num_bends=3)
                    curve_wrapper = curve_wrapper.train_curve(dataset_path, args, num_epochs=50)
                    
                    num_steps = 101
                    error_list_bezier = []
                    loss_list_bezier = []
                    alphas = np.linspace(0, 1, num_steps)
                    # alphas = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
                    
                    for alpha in alphas:
                        # 使用贝塞尔曲线获取参数
                        weights_dict = curve_wrapper.get_weights_at_t(alpha)
                        
                        model = PINN(in_dim=2, hidden_dim=args.num_neurons, out_dim=1, num_layer=args.num_layers).to(device)
                        model.load_state_dict(weights_dict)
                        model.eval()

                        x_range, t_range, loss_func, pde_coefs, _ = get_pde(args.pde, args.pde_params, args.loss)
                        data = torch.load(dataset_path, map_location=device, weights_only=False)
                        x = (data['x_res'], data['x_left'], data['x_upper'], data['x_lower'])
                        t = (data['t_res'], data['t_left'], data['t_upper'], data['t_lower'])
                        data_params = data['data_params']
                    
                        loss_res, loss_bc, loss_ic = loss_func(x, t, predict(x, t, model))
                        loss = cal_loss(loss_res, loss_ic, loss_bc)
                        loss_list_bezier.append(loss.item())

                        n_x_test = int((args.num_x - 1) / 2) + 1
                        n_t_test = args.num_t
                        x_test, t_test, data_params_test = get_data(x_range, t_range, n_x_test, 
                                                                n_t_test, random=False, device=device)

                        with torch.no_grad():
                            predictions = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
                        targets = get_ref_solutions(args.pde, pde_coefs, x_test, t_test, data_params_test)
                        test_l2re = l2_relative_error(predictions, targets)
                        error_list_bezier.append(test_l2re)

                    mc_matrix[i][j]['loss'] = loss_list_bezier
                    mc_matrix[i][j]['error'] = error_list_bezier
                    
                    print(f'  Final Bezier loss list: {[f"{x:.6f}" for x in loss_list_bezier]}')
                    
                except Exception as e:
                    print(f"Error training Bezier curve between model {i} and {j}: {e}")
                    traceback.print_exc()
                    # 如果出错，仍然记录一个空的损失列表
                    mc_matrix[i][j]['loss'] = [np.nan] * num_steps
                    mc_matrix[i][j]['error'] = [np.nan] * num_steps
                    continue

        mc_bezier = np.zeros((len(model_list), len(model_list)))

        for i in range(len(model_list)):
            for j in range(len(model_list)):
                if j <= i:
                    mc_bezier[i][j] = 0
                else:
                    if i in mc_matrix and j in mc_matrix[i]:
                        loss_list_vals = mc_matrix[i][j]['loss']
                        # 检查是否有有效的损失值
                        if all(not np.isnan(x) for x in loss_list_vals):
                            L_theta = loss_list_vals[-1]
                            L_theta_prime = loss_list_vals[0]
                            mid_losses = np.array(loss_list_vals)
                            midpoint = 0.5 * (L_theta + L_theta_prime)
                            deviations = np.abs(midpoint - mid_losses)
                            t_star_idx = np.argmax(deviations)
                            L_gamma_t_star = mid_losses[t_star_idx]
                            mc_val = midpoint - L_gamma_t_star
                            mc_bezier[i][j] = mc_val
                        else:
                            mc_bezier[i][j] = 0
                    else:
                        mc_bezier[i][j] = 0

        result["mc_"+cal_loss.__name__] = mc_bezier  # 贝塞尔曲线使用mc前缀
        mc_bezier_nonan = mc_bezier.copy()
        mc_bezier_nonan[mc_bezier_nonan == 0] = np.nan
        valid_values = mc_bezier_nonan[~np.isnan(mc_bezier_nonan)]
        if len(valid_values) > 0:
            print(f'Bezier MC ({cal_loss.__name__}): {np.nanmean(mc_bezier_nonan):.6f} (based on {len(valid_values)} pairs)')
        else:
            print(f'Bezier MC ({cal_loss.__name__}): No valid pairs computed')

    # 保存结果
    if args.pde == "convection":
        folder = os.path.join(args.save_path, f'system_{args.pde}', f"N_f_{args.num_res}", f"beta_{float(pde_param['beta'])}")
    elif args.pde == "wave":
        folder = os.path.join(args.save_path, f'system_{args.pde}', f"N_f_{args.num_res}", f"beta_{float(pde_param['beta'])}_c_{float(pde_param['c'])}")
    elif args.pde == "reaction":
        folder = os.path.join(args.save_path, f'system_{args.pde}', f"N_f_{args.num_res}", f"rho_{float(pde_param['rho'])}")
    elif args.pde == "reaction_diffusion":
        folder = os.path.join(args.save_path, f'system_{args.pde}', f"N_f_{args.num_res}", f"nu_{float(pde_param['nu'])}_rho_{float(pde_param['rho'])}")

    if not os.path.exists(folder):
        os.makedirs(folder)
    
    output_file = folder + '/mode_connectivity_'+hc+'_new.npy'
    np.save(output_file, result)
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    hc = 'none'
    cuda_id = 5

    # pde = 'convection'
    # beta_list = [5, 10, 20, 30, 50, 70]
    # number_list = [100, 500, 1000, 2000, 5000, 10000, 20000]
    # param_list = []
    # for beta in beta_list:
    #     param = json.dumps({'beta':beta})
    #     param_list.append(param)


    pde = 'reaction_diffusion'
    nu_list = [2]
    number_list = [10, 50, 100, 500, 1000, 2000, 50000, 10000]
    rho_list = [1, 5, 10, 15, 20, 25, 30]
    param_list = []
    for nu in nu_list:
        for rho in rho_list:
            param = json.dumps({'nu':nu, 'rho':rho})
            param_list.append(param)

    # pde = 'reaction'
    # rho_list = [2, 4, 5, 6, 8, 10]
    # number_list = [10, 50, 100, 500, 2000, 5000, 10000]
    # param_list = []
    # for rho in rho_list:
    #     param = json.dumps({'rho':rho})
    #     param_list.append(param)

    # pde = 'wave'
    # c_list = [1, 2, 3, 4, 5, 6]
    # number_list = [100, 500, 1000, 2000, 5000, 10000]
    # param_list = []
    # for c in c_list:
    #     for n_f in number_list:
    #         param = json.dumps({'beta': 2, 'c': c})
    #         param_list.append(param)


    for param in param_list:
        for n_f in number_list:
            print(f"Running for n_f={n_f}, param={param}")
            try:
                start_time = time.time()  # 记录开始时间
                main(cuda_id, n_f, pde, param, hc)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                print(f"Completed for n_f={n_f}, param={param} in {elapsed_time:.2f} seconds.")
            except Exception as e:
                print(f"Error in main: {e}")
                traceback.print_exc()