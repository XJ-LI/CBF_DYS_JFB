import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from utils import DYSProjector, ControlNet
from double_integrator_single import (
    A, B, f, lagrangian, G, position_dimension, barrier_function, 
    evaluate_barriers, gamma, psi1_function, evaluate_psi1, 
    construct_cbf_constraints, sample_initial_condition, rk4_step
)

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=1000)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--hidden_dim", type=int, default=64)
parser.add_argument("--n_blocks", type=int, default=3)
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)

# Settings
T, dt = 10.0, 0.2
num_steps = int(T / dt)
batch_size = 32
alpha_running, alpha_terminal = 1.0, 2e1
weight_decay = 0.0001

p_target = 3 * torch.tensor([1.0, 1.0]).to(device).view(1, 2)
z_target = torch.cat([p_target, torch.zeros(1, 2).to(device)], dim=-1)
z0 = torch.cat([torch.zeros(1, 2), torch.zeros(1, 2)], dim=-1).to(device)
z0_std = 1e-1

obstacle_centers = [
    torch.tensor([0.4, 1.0]).view(1, 2).to(device),
    torch.tensor([2.2, 2.2]).view(1, 2).to(device),
    torch.tensor([2.4, 0.6]).view(1, 2).to(device)
]
obstacle_radius, eps_safe = 0.3, 1e-1

net = ControlNet(input_dim=5, hidden_dim=args.hidden_dim, output_dim=2, n_blocks=args.n_blocks).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=weight_decay)
proj = DYSProjector().to(device)

def u_fn(z, ti):
    return net(z, ti)

# Storage lists
inner_products = []
jfb_deviations = []
ad_deviations = []

print("Starting verification training loop...")
for epoch in range(1, args.epochs + 1):
    optimizer.zero_grad()
    z0_sample = sample_initial_condition(z0, z0_std, batch_size=batch_size)
    
    # --- SINGLE FORWARD PASS (Matches your original trajectory generation perfectly) ---
    z = z0_sample.clone()
    ti = torch.zeros(1, device=device)
    h = dt
    
    # We track step-by-step raw losses to backprop independent steps
    step_losses = []
    
    # Store intermediate controls and steps for AD parallel tracking
    u_nom_list = []
    K_cbf_list = []
    d_cbf_list = []
    current_u_list = []
    
    for i in range(num_steps):
        u_nom = u_fn(z, ti)
        K_cbf, d_cbf = construct_cbf_constraints(z.detach(), obstacle_centers, obstacle_radius, eps_safe)
        psi2_nom = d_cbf - K_cbf @ u_nom.unsqueeze(-1)
        
        if (-psi2_nom).clamp(min=0).max().item() > 0:
            proj.grad_mode = "jfb"  # Dictates forward optimization tracking style
            current_u, _, _ = proj(u_nom, K_cbf, d_cbf, max_iter=1000, tol=5e-3)
        else:
            current_u = u_nom
            
        u_nom_list.append(u_nom)
        K_cbf_list.append(K_cbf)
        d_cbf_list.append(d_cbf)
        current_u_list.append(current_u)
        
        step_loss = h * lagrangian(current_u).mean()
        step_losses.append(alpha_running * step_loss)
        
        z = rk4_step(z, current_u, ti, h, f)
        ti = ti + h
        
    term_loss = alpha_terminal * G(z, p_target)
    step_losses.append(term_loss)
    
    param_list = [p for p in net.parameters() if p.requires_grad]
    
    # --- 1. Compute JFB Backprop Graph Steps ---
    jfb_steps = []
    for loss_comp in step_losses:
        grads = torch.autograd.grad(loss_comp, param_list, retain_graph=True, allow_unused=True)
        flat_grad = torch.cat([g.contiguous().view(-1) if g is not None else torch.zeros_like(p).view(-1) 
                               for g, p in zip(grads, param_list)])
        jfb_steps.append(flat_grad)
    jfb_steps = torch.stack(jfb_steps)
    jfb_total_flat = jfb_steps.sum(dim=0)
    
    # --- 2. Compute AD Backprop Graph Steps (Replaying same paths but with AD tracking) ---
    ad_steps = []
    # Rerun the losses tracking through the explicit AD configuration
    proj.grad_mode = "ad"
    z_ad = z0_sample.clone()
    ti_ad = torch.zeros(1, device=device)
    step_losses_ad = []
    
    for i in range(num_steps):
        u_nom = u_fn(z_ad, ti_ad)
        K_cbf, d_cbf = K_cbf_list[i], d_cbf_list[i]
        psi2_nom = d_cbf - K_cbf @ u_nom.unsqueeze(-1)
        
        if (-psi2_nom).clamp(min=0).max().item() > 0:
            current_u, _, _ = proj(u_nom, K_cbf, d_cbf, max_iter=1000, tol=5e-3)
        else:
            current_u = u_nom
            
        step_loss = h * lagrangian(current_u).mean()
        step_losses_ad.append(alpha_running * step_loss)
        z_ad = rk4_step(z_ad, current_u, ti_ad, h, f)
        ti_ad = ti_ad + h
        
    term_loss_ad = alpha_terminal * G(z_ad, p_target)
    step_losses_ad.append(term_loss_ad)
    
    for loss_comp in step_losses_ad:
        grads = torch.autograd.grad(loss_comp, param_list, retain_graph=True, allow_unused=True)
        flat_grad = torch.cat([g.contiguous().view(-1) if g is not None else torch.zeros_like(p).view(-1) 
                               for g, p in zip(grads, param_list)])
        ad_steps.append(flat_grad)
    ad_steps = torch.stack(ad_steps)
    ad_total_flat = ad_steps.sum(dim=0)

    # --- 3. Normalized Alignment Tracking ---
    # Cosine Similarity for alignment to neutralize exploding scaling issues
    norm_jfb = torch.norm(jfb_total_flat, p=2)
    norm_ad = torch.norm(ad_total_flat, p=2)
    
    if norm_jfb > 0 and norm_ad > 0:
        cos_sim = (torch.dot(jfb_total_flat, ad_total_flat) / (norm_jfb * norm_ad)).item()
    else:
        cos_sim = 0.0
    inner_products.append(cos_sim)
    
    # Assumption 8: Relative trajectory deviation normalized by local mean norm
    jfb_mean = jfb_steps.mean(dim=0)
    jfb_mean_norm = torch.norm(jfb_mean, p=2).item() + 1e-8
    jfb_norms = torch.norm(jfb_steps - jfb_mean, p=2, dim=1)
    jfb_deviations.append((jfb_norms.max().item() / jfb_mean_norm))
    
    ad_mean = ad_steps.mean(dim=0)
    ad_mean_norm = torch.norm(ad_mean, p=2).item() + 1e-8
    ad_norms = torch.norm(ad_steps - ad_mean, p=2, dim=1)
    ad_deviations.append((ad_norms.max().item() / ad_mean_norm))
    
    # --- 4. Backwards Assignment (Inject JFB directly to match baseline run exactly) ---
    idx = 0
    for p in net.parameters():
        numel = p.numel()
        # Direct structural gradient replacement
        p.grad = jfb_total_flat[idx:idx+numel].view_as(p).clone()
        idx += numel
        
    optimizer.step()
    
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Cos Sim (Inner Prod): {cos_sim:+.4f} | Rel JFB Dev: {jfb_deviations[-1]:.4e} | Rel AD Dev: {ad_deviations[-1]:.4e}")
    
    if epoch % 400 == 0:  
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.5
            print("New Learning Rate: ", param_group['lr'])

print("Training finished. Saving calculation values...")

# Save metrics into a compressed format for data verification later
np.savez("verification_metrics.npz", 
         cosine_similarities=np.array(inner_products), 
         jfb_relative_deviations=np.array(jfb_deviations), 
         ad_relative_deviations=np.array(ad_deviations))

print("Generating normalized plots...")

# Figure 1: Normalized Gradient Alignment (Cosine Similarity)
plt.figure(figsize=(6, 4))
plt.plot(inner_products, color='blue', label=r'Cosine Similarity $\frac{\langle \nabla_{JFB}, \nabla_{AD} \rangle}{\|\nabla_{JFB}\| \|\nabla_{AD}\|}$')
plt.axhline(0, color='red', linestyle='--')
plt.ylim(-1.1, 1.1)
plt.title("Figure 1: Normalized Gradient Alignment")
plt.xlabel("Epoch")
plt.ylabel("Alignment Score")
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig("verification_inner_product.png", dpi=300, bbox_inches='tight')
plt.close()

# Figure 2 & 3: Boundedness Verification (Normalized by mean trajectory magnitude)
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(jfb_deviations, color='purple', label=r'$\max_t \|g_t - \bar{g}\| / \|\bar{g}\|$')
plt.title("Figure 2: Normalized JFB Trajectory Deviation Bound")
plt.xlabel("Epoch")
plt.ylabel("Relative Deviation Magnitude")
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(ad_deviations, color='orange', label=r'$\max_t \|g_t - \bar{g}\| / \|\bar{g}\|$')
plt.title("Figure 3: Normalized AD Trajectory Deviation Bound")
plt.xlabel("Epoch")
plt.ylabel("Relative Deviation Magnitude")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("verification_trajectory_bounds.png", dpi=300, bbox_inches='tight')
plt.close()

print("Verification complete. Metrics saved to 'verification_metrics.npz'. Plots generated successfully.")