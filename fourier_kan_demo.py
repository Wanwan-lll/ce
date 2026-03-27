import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import time

class GridIFFTCoarseSearch(nn.Module):
    """
    Stage 1: 粗对准 (Global Coarse via Grid IFFT)
    
    利用OFDM物理性质：IFFT将频域变换到时域，直接得到功率时延谱(PDP)
    选取能量最大的K个峰值作为τ_init
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        
    def interpolate_to_grid(self, H_SS, H_CRS):
        """
        将导频观测插值到全网格 (1200子载波)
        H_SS: (B, 62, 2) -> 中心62个子载波
        H_CRS: (B, 200, 4) -> 每6个子载波一个
        """
        B = H_SS.shape[0]
        device = H_SS.device
        
        # 时域平均
        y_ss = H_SS.mean(dim=-1)    # (B, 62)
        y_crs = H_CRS.mean(dim=-1)  # (B, 200)
        
        # CRS位置: 0, 6, 12, ..., 1194
        crs_indices = torch.arange(0, self.sc, 6, device=device)
        
        # SS位置: 中心 ± 31 (子载波569-630)
        center = self.sc // 2
        ss_start = center - 31
        ss_indices = torch.arange(ss_start, ss_start + 62, device=device)
        
        # 初始化全网格
        H_grid = torch.zeros(B, self.sc, dtype=torch.complex64, device=device)
        
        # 填充CRS
        H_grid[:, crs_indices] = y_crs
        
        # 填充SS（覆盖CRS位置）
        H_grid[:, ss_indices] = y_ss
        
        # 线性插值填充空洞
        # 对于CRS之间的空洞（每6个中有5个空）
        for i in range(5):
            idx = crs_indices[:-1] + i + 1
            idx = idx[idx < self.sc]
            if len(idx) > 0:
                # 线性插值
                w = (i + 1) / 6.0
                H_grid[:, idx] = (1 - w) * y_crs[:, :-1] + w * y_crs[:, 1:]
        
        return H_grid
    
    def forward(self, H_SS, H_CRS, n_paths=12):
        """
        输入: 导频观测
        输出: 粗估计时延 τ_init, 功率时延谱 PDP, 插值网格 H_grid
        """
        B = H_SS.shape[0]
        device = H_SS.device
        
        # 1. 插值到全网格
        H_grid = self.interpolate_to_grid(H_SS, H_CRS)  # (B, 1200)
        
        # 2. 零填充到FFT大小
        H_padded = torch.zeros(B, self.fft_size, dtype=torch.complex64, device=device)
        # 将1200个子载波放到中心位置 (fftshift)
        start = (self.fft_size - self.sc) // 2
        H_padded[:, start:start + self.sc] = H_grid
        
        # 3. IFFT变换到时域 -> 功率时延谱
        h_time = torch.fft.ifft(torch.fft.ifftshift(H_padded, dim=-1), dim=-1)
        
        # 只取CP长度内的有效时延
        h_time = h_time[:, :self.cp_len]  # (B, 144)
        
        # 功率时延谱 (PDP)
        pdp = torch.abs(h_time) ** 2  # (B, 144)
        
        # 4. NMS选取Top-K峰值
        tau_init = torch.zeros(B, n_paths, device=device)
        
        for b in range(B):
            pdp_b = pdp[b].clone()
            selected = []
            
            for _ in range(n_paths):
                max_idx = torch.argmax(pdp_b).item()
                selected.append(max_idx)
                
                # NMS抑制邻域 (±3采样点)
                start_idx = max(0, max_idx - 3)
                end_idx = min(self.cp_len, max_idx + 4)
                pdp_b[start_idx:end_idx] = 0
            
            tau_init[b] = torch.tensor(selected, dtype=torch.float32, device=device)
        
        return tau_init, pdp, H_grid


class FourierKANESPRIT(nn.Module):
    """
    Stage 2: 精对焦 (Local Refinement via Fourier-KAN + ESPRIT)
    
    在τ_init附近构建Fourier-KAN基矩阵Z(τ)，利用旋转不变性修正τ
    在信任域内，ESPRIT是凸的，能快速收敛到物理真值
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        
        # 信任域半径
        self.trust_radius = 2.0
        
        # 细粒度搜索分辨率
        self.fine_step = 0.1
        
    def build_steering_vector(self, tau, pilot_k):
        """
        构建导向矢量（Fourier-KAN基函数）
        a(τ) = [exp(-j2πk₁τ/N), exp(-j2πk₂τ/N), ...]ᵀ
        """
        # tau: (B, K), pilot_k: (N_pilots,)
        # output: (B, N_pilots, K)
        phase = -2j * np.pi * pilot_k.view(1, -1, 1) * tau.unsqueeze(1) / self.fft_size
        return torch.exp(phase)
    
    def esprit_refine(self, y_pilot, tau_init, pilot_k):
        """
        ESPRIT旋转不变性精修
        
        原理：利用相邻子载波之间的相位旋转关系
        Δφ = -2πτΔk/N
        """
        B, K = tau_init.shape
        device = tau_init.device
        N_pilots = len(pilot_k)
        
        tau_refined = tau_init.clone()
        
        # 对每条路径单独精修
        for k in range(K):
            tau_k = tau_init[:, k]  # (B,)
            
            # 1. 构建当前时延的导向矢量
            a_k = self.build_steering_vector(tau_k.unsqueeze(1), pilot_k).squeeze(-1)  # (B, N_pilots)
            
            # 2. 投影得到该路径的分量
            # c_k = (a_k^H @ y) / (a_k^H @ a_k)
            a_k_H = a_k.conj()
            c_k = torch.sum(a_k_H * y_pilot, dim=1) / (torch.sum(torch.abs(a_k) ** 2, dim=1) + 1e-8)
            
            # 3. 残差信号
            y_residual = y_pilot - c_k.unsqueeze(1) * a_k
            
            # 4. ESPRIT相位差估计
            # 选取连续的子载波对，计算相位差
            # 使用加权平均提高鲁棒性
            y_shifted = y_pilot[:, 1:] * y_pilot[:, :-1].conj()
            dk = pilot_k[1:] - pilot_k[:-1]  # 子载波间隔
            
            # 计算每对的时延估计
            phase_diff = torch.angle(y_shifted)  # (B, N-1)
            tau_estimates = -phase_diff / (2 * np.pi * dk.unsqueeze(0) / self.fft_size)
            
            # 加权平均（用信号幅度作为权重）
            weights = torch.abs(y_pilot[:, :-1] * y_pilot[:, 1:])
            weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
            
            tau_avg = torch.sum(weights * tau_estimates, dim=1)  # (B,)
            
            # 处理相位模糊（wrap到信任域内）
            tau_avg = torch.remainder(tau_avg, self.cp_len)
            
            # 5. 在信任域内选择最近的值
            delta = tau_avg - tau_k
            delta = torch.where(delta > self.cp_len / 2, delta - self.cp_len, delta)
            delta = torch.where(delta < -self.cp_len / 2, delta + self.cp_len, delta)
            delta = torch.clamp(delta, -self.trust_radius, self.trust_radius)
            
            tau_refined[:, k] = tau_k + delta
        
        tau_refined = torch.clamp(tau_refined, 0, self.cp_len - 1)
        
        return tau_refined
    
    def grid_search_refine(self, y_pilot, tau_init, pilot_k):
        """
        细粒度网格搜索精修
        在τ_init ± trust_radius范围内搜索最大相关性
        """
        B, K = tau_init.shape
        device = tau_init.device
        
        # 细粒度偏移量
        offsets = torch.arange(-self.trust_radius, self.trust_radius + self.fine_step, 
                               self.fine_step, device=device)
        n_offsets = len(offsets)
        
        tau_refined = torch.zeros_like(tau_init)
        
        for k in range(K):
            tau_k = tau_init[:, k]  # (B,)
            
            # 候选时延
            tau_candidates = tau_k.unsqueeze(1) + offsets.unsqueeze(0)  # (B, n_offsets)
            tau_candidates = torch.clamp(tau_candidates, 0, self.cp_len - 1)
            
            # 构建导向矢量
            A = self.build_steering_vector(tau_candidates, pilot_k)  # (B, N_pilots, n_offsets)
            
            # 计算相关性
            correlation = torch.abs(torch.bmm(y_pilot.conj().unsqueeze(1), A)).squeeze(1)  # (B, n_offsets)
            
            # 选择最大
            best_idx = torch.argmax(correlation, dim=1)
            tau_refined[:, k] = tau_candidates[torch.arange(B, device=device), best_idx]
        
        return tau_refined
    
    def forward(self, tau_init, H_SS, H_CRS, pilot_k, n_iters=2):
        """
        输入: 粗估计τ_init, 原始导频
        输出: 精修后的τ
        """
        B = H_SS.shape[0]
        device = H_SS.device
        
        # 合并导频观测
        y_ss = H_SS.mean(dim=-1)    # (B, 62)
        y_crs = H_CRS.mean(dim=-1)  # (B, 200)
        y_pilot = torch.cat([y_ss, y_crs], dim=1)  # (B, 262)
        
        tau = tau_init.clone()
        
        # 迭代精修
        for _ in range(n_iters):
            # 方法1: 网格搜索
            tau = self.grid_search_refine(y_pilot, tau, pilot_k)
            
            # 方法2: ESPRIT精修（可选，针对主路径）
            # tau = self.esprit_refine(y_pilot, tau, pilot_k)
        
        return tau


class LSAmplitudeEstimator(nn.Module):
    """
    Stage 3: LS幅度估计
    """
    def __init__(self, fft_size=2048):
        super().__init__()
        self.fft_size = fft_size
        
    def forward(self, tau, y_pilot, pilot_k):
        B, K = tau.shape
        device = tau.device
        
        # 构建导向矢量矩阵
        phase = -2j * np.pi * pilot_k.view(1, -1, 1) * tau.unsqueeze(1) / self.fft_size
        A = torch.exp(phase)  # (B, N_pilots, K)
        
        # LS求解
        A_H = A.conj().transpose(-2, -1)
        gram = torch.bmm(A_H, A)
        
        reg = 1e-4 * torch.eye(K, device=device, dtype=gram.dtype).unsqueeze(0)
        
        proj = torch.bmm(A_H, y_pilot.unsqueeze(-1))
        alpha = torch.linalg.solve(gram + reg, proj).squeeze(-1)
        
        return alpha


class PhysicsGuidedChannelEstimator(nn.Module):
    """
    物理驱动的三阶段信道估计器:
    Stage 1: Grid IFFT 粗对准 (利用OFDM物理性质)
    Stage 2: Fourier-KAN + ESPRIT 精对焦 (在信任域内)
    Stage 3: LS 幅度估计
    """
    def __init__(self, fft_size=2048, sc=1200, max_paths=12, cp_len=144):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.max_paths = max_paths
        self.cp_len = cp_len
        
        # 三阶段
        self.coarse_search = GridIFFTCoarseSearch(fft_size, sc, cp_len)
        self.fine_refine = FourierKANESPRIT(fft_size, sc, cp_len)
        self.ls_estimator = LSAmplitudeEstimator(fft_size)
        
        # 导频索引
        self.register_buffer('k_axis', torch.arange(sc, dtype=torch.float32) - sc // 2)
        center = sc // 2
        ss_start = center - 31
        self.register_buffer('ss_indices', torch.arange(ss_start, ss_start + 62))
        self.register_buffer('crs_indices', torch.arange(0, sc, 6))
    
    def forward(self, H_SS, H_CRS, refine_iters=2):
        B = H_SS.shape[0]
        device = H_SS.device
        
        # 导频子载波索引
        pilot_indices = torch.cat([self.ss_indices, self.crs_indices]).long()
        pilot_k = self.k_axis[pilot_indices]
        
        # ========== Stage 1: Grid IFFT 粗对准 ==========
        tau_coarse, pdp, H_grid = self.coarse_search(H_SS, H_CRS, n_paths=self.max_paths)
        
        # ========== Stage 2: Fourier-KAN + ESPRIT 精对焦 ==========
        tau_refined = self.fine_refine(tau_coarse, H_SS, H_CRS, pilot_k, n_iters=refine_iters)
        
        # ========== Stage 3: LS 幅度估计 ==========
        y_ss = H_SS.mean(dim=-1)
        y_crs = H_CRS.mean(dim=-1)
        y_pilot = torch.cat([y_ss, y_crs], dim=1)
        
        alpha = self.ls_estimator(tau_refined, y_pilot, pilot_k)
        
        # ========== 重构 ==========
        phase_full = -2j * np.pi * self.k_axis.view(1, -1, 1) * tau_refined.unsqueeze(1) / self.fft_size
        A_full = torch.exp(phase_full)
        H_recon = torch.bmm(A_full, alpha.unsqueeze(-1)).squeeze(-1)
        H_recon = H_recon.unsqueeze(-1).expand(-1, -1, 14)
        
        return {
            'tau_coarse': tau_coarse,
            'tau': tau_refined,
            'alpha': alpha,
            'H_recon': H_recon,
            'pdp': pdp,
            'H_grid': H_grid
        }


def visualize_results(result, H_GT, data, idx=0, save_path='ce_visualization.png'):
    H_recon_np = result['H_recon'].cpu().numpy()
    tau_coarse_np = result['tau_coarse'].cpu().numpy()
    tau_np = result['tau'].cpu().numpy()
    alpha_np = result['alpha'].cpu().numpy()
    pdp_np = result['pdp'].cpu().numpy()
    
    true_delays = data['Info_Delays'][idx]
    true_gains = data['Info_Gains'][idx]
    snr = data['SNR_Log'][idx]
    
    sc = 1200
    cp_len = 144
    
    # 有效路径筛选
    alpha_abs = np.abs(alpha_np[idx])
    threshold = 0.05 * np.max(alpha_abs)
    active_mask = alpha_abs > threshold
    tau_active = tau_np[idx][active_mask]
    alpha_active = alpha_np[idx][active_mask]
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # 图1: PDP (功率时延谱)
    ax1 = axes[0, 0]
    ax1.plot(pdp_np[idx], 'b-', lw=0.8)
    ax1.scatter(tau_coarse_np[idx].astype(int), pdp_np[idx, tau_coarse_np[idx].astype(int)], 
                c='red', s=50, zorder=5, label='Coarse Peaks')
    # 标记真实时延
    valid_delays = true_delays[true_delays >= 0].astype(int)
    for d in valid_delays:
        if d < cp_len:
            ax1.axvline(x=d, color='green', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Delay (samples)', fontsize=11)
    ax1.set_ylabel('Power', fontsize=11)
    ax1.set_title('Stage 1: IFFT Power Delay Profile', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 图2: 粗估计 vs 精估计
    ax2 = axes[0, 1]
    ax2.scatter(tau_coarse_np[idx], np.ones(len(tau_coarse_np[idx])) * 1, 
                c='blue', s=60, marker='o', label='Coarse (IFFT)')
    ax2.scatter(tau_np[idx], np.ones(len(tau_np[idx])) * 2, 
                c='red', s=60, marker='^', label='Refined (ESPRIT)')
    for i in range(len(tau_coarse_np[idx])):
        ax2.plot([tau_coarse_np[idx, i], tau_np[idx, i]], [1, 2], 'g--', alpha=0.5)
    ax2.set_xlabel('Delay (samples)', fontsize=11)
    ax2.set_yticks([1, 2])
    ax2.set_yticklabels(['Coarse', 'Refined'])
    ax2.set_title('Stage 2: Fourier-KAN + ESPRIT Refinement', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, cp_len])
    
    # 图3: 频域响应
    ax3 = axes[0, 2]
    ax3.plot(np.abs(H_GT[idx, :, 0]), 'b-', lw=1.0, label='Ground Truth')
    ax3.plot(np.abs(H_recon_np[idx, :, 0]), 'r--', lw=1.0, label='Reconstructed')
    mse = np.mean(np.abs(H_recon_np[idx] - H_GT[idx]) ** 2)
    nmse = mse / np.mean(np.abs(H_GT[idx]) ** 2)
    ax3.set_xlabel('Subcarrier', fontsize=11)
    ax3.set_title(f'Reconstruction (NMSE={10*np.log10(nmse):.1f}dB)', fontsize=12)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 图4: CIR对比
    ax4 = axes[1, 0]
    cir_true = np.zeros(cp_len, dtype=complex)
    valid_gains = true_gains[true_delays >= 0]
    for d, g in zip(valid_delays, valid_gains):
        if 0 <= d < cp_len:
            cir_true[int(d)] += g
    
    cir_est = np.zeros(cp_len, dtype=complex)
    for d, g in zip(tau_active, alpha_active):
        d_int = int(np.clip(np.round(d), 0, cp_len - 1))
        cir_est[d_int] += g
    
    ax4.stem(np.arange(cp_len), np.abs(cir_true), linefmt='b-', markerfmt='bo', basefmt='k-', label='True')
    ax4.stem(np.arange(cp_len) + 0.3, np.abs(cir_est), linefmt='r-', markerfmt='r^', basefmt='k-', label='Est')
    ax4.set_xlabel('Delay (samples)', fontsize=11)
    ax4.set_ylabel('Magnitude', fontsize=11)
    ax4.set_title('CIR Comparison', fontsize=12)
    ax4.legend(fontsize=9)
    ax4.set_xlim([0, cp_len])
    ax4.grid(True, alpha=0.3)
    
    # 图5: 时延-幅度
    ax5 = axes[1, 1]
    valid_mask = true_delays >= 0
    ax5.scatter(true_delays[valid_mask], np.abs(true_gains[valid_mask]), 
                c='blue', s=80, marker='o', label=f'True ({np.sum(valid_mask)})')
    ax5.scatter(tau_active, np.abs(alpha_active), 
                c='red', s=60, marker='^', label=f'Est ({len(tau_active)})')
    ax5.set_xlabel('Delay (samples)', fontsize=11)
    ax5.set_ylabel('Amplitude', fontsize=11)
    ax5.set_title(f'Delay-Amplitude (SNR={snr:.1f}dB)', fontsize=12)
    ax5.legend(fontsize=9)
    ax5.set_xlim([0, cp_len])
    ax5.grid(True, alpha=0.3)
    
    # 图6: 幅度估计
    ax6 = axes[1, 2]
    ax6.stem(np.abs(alpha_np[idx]), linefmt='b-', markerfmt='bo', basefmt='k-')
    ax6.axhline(y=threshold, color='r', linestyle='--', label='Threshold')
    ax6.set_xlabel('Path Index', fontsize=11)
    ax6.set_ylabel('|Alpha|', fontsize=11)
    ax6.set_title('Stage 3: LS Amplitude Estimation', fontsize=12)
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n===== 样本 {idx} (SNR={snr:.1f}dB) =====")
    print(f"真实路径数: {np.sum(valid_mask)}, 估计有效路径数: {len(tau_active)}")
    print(f"真实时延: {true_delays[valid_mask]}")
    print(f"粗估计时延(IFFT): {np.sort(tau_coarse_np[idx])}")
    print(f"精估计时延(ESPRIT): {np.sort(tau_np[idx])}")
    print(f"MSE={mse:.4e}, NMSE={10*np.log10(nmse):.1f}dB, EVM={np.sqrt(nmse)*100:.1f}%")


def main():
    from channel_estimation import LTE_CE_DataGenerator_Final
    
    print("=" * 60)
    print("物理驱动信道估计: IFFT粗对准 → Fourier-KAN+ESPRIT精修 → LS")
    print("=" * 60)
    
    # 生成数据
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    data = gen.generate_batch(n_samples=500, snr_range=(5, 25))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    H_SS = torch.tensor(data['H_SS_LS'], dtype=torch.complex64, device=device)
    H_CRS = torch.tensor(data['H_CRS_LS'], dtype=torch.complex64, device=device)
    H_GT = data['H_GT']
    
    print(f"样本数: {len(H_GT)}")
    print(f"SNR范围: [{data['SNR_Log'].min():.1f}, {data['SNR_Log'].max():.1f}] dB")
    
    # 估计器
    estimator = PhysicsGuidedChannelEstimator(max_paths=12).to(device)
    
    print("\n运行三阶段估计...")
    start = time.time()
    
    with torch.no_grad():
        result = estimator(H_SS, H_CRS, refine_iters=2)
    
    elapsed = time.time() - start
    print(f"处理时间: {elapsed:.4f}s ({elapsed/len(H_GT)*1000:.2f}ms/样本)")
    
    # 评估
    H_recon_np = result['H_recon'].cpu().numpy()
    mse_per_sample = np.mean(np.abs(H_recon_np - H_GT)**2, axis=(1, 2))
    power_per_sample = np.mean(np.abs(H_GT)**2, axis=(1, 2))
    nmse_per_sample = mse_per_sample / power_per_sample
    evm_per_sample = np.sqrt(nmse_per_sample) * 100
    
    print(f"\n===== 整体性能 ({len(H_GT)} 样本) =====")
    print(f"平均 MSE: {np.mean(mse_per_sample):.6e}")
    print(f"平均 NMSE: {10*np.log10(np.mean(nmse_per_sample)):.2f} dB")
    print(f"平均 EVM: {np.mean(evm_per_sample):.2f}%")
    print(f"NMSE 范围: [{10*np.log10(np.min(nmse_per_sample)):.1f}, {10*np.log10(np.max(nmse_per_sample)):.1f}] dB")
    
    # 可视化
    print("\n" + "=" * 60)
    visualize_results(result, H_GT, data, idx=0)
    
    return result, data


if __name__ == "__main__":
    result, data = main()
