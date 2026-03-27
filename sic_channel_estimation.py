"""
SIC三阶段信道估计: 强径粗捕获 → 干扰消除 → 弱径精细搜索

Stage 1: 强径粗捕获 (Strong Path Coarse Search)
    - 利用 H_interp 做 IFFT，锁定能量最大的N条"霸主径"
    - 强径数量由IFFT峰值自动决定（基于能量阈值）
    - 这些径被认为是准确的，不再修正

Stage 2: 干扰消除 (SIC)
    - LS估计强径幅度
    - 从原始导频中减去强径信号: H_res = H_obs - H_strong
    - 残差信道中弱径不再被强径旁瓣掩盖

Stage 3: 弱径精细搜索 (Weak Path Refinement)
    - 在残差上利用 Fourier-KAN + 旋转不变性搜索剩余弱径
    - Loss直接用τ来计算
"""

import os
import time
from pathlib import Path

# Windows/Anaconda workaround for duplicate OpenMP runtime initialization.
# Keep this before importing torch/numpy so the process won't abort.
if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _output_file(filename: str) -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return str(OUTPUT_DIR / filename)


class StrongPathIFFTCapture(nn.Module):
    """
    Stage 1: 强径粗捕获
    
    利用IFFT从频域变换到时域，自动检测强径
    强径数量由能量阈值决定，而非固定值
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144, 
                 energy_threshold=0.1, nms_radius=3):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        self.energy_threshold = energy_threshold  # 相对于最大峰值的能量阈值
        self.nms_radius = nms_radius  # NMS抑制半径
        
    def interpolate_to_grid(self, H_SS, H_CRS):
        """
        将导频观测插值到全网格 (1200子载波)
        """
        B = H_SS.shape[0]
        device = H_SS.device
        
        # 时域平均
        y_ss = H_SS.mean(dim=-1)    # (B, 62)
        y_crs = H_CRS.mean(dim=-1)  # (B, 200)
        
        # CRS位置: 0, 6, 12, ..., 1194
        crs_indices = torch.arange(0, self.sc, 6, device=device)
        
        # SS位置: 中心 ± 31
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
        for i in range(5):
            idx = crs_indices[:-1] + i + 1
            idx = idx[idx < self.sc]
            if len(idx) > 0:
                w = (i + 1) / 6.0
                H_grid[:, idx] = (1 - w) * y_crs[:, :-1] + w * y_crs[:, 1:]
        
        return H_grid
    
    def forward(self, H_SS, H_CRS, max_strong_paths=6):
        """
        输入: 导频观测
        输出: 强径时延 τ_strong (由能量阈值决定数量), PDP, H_grid
        
        Returns:
            tau_strong: (B, max_strong_paths) 强径时延，无效位置填-1
            n_strong: (B,) 每个样本检测到的强径数量
            pdp: (B, cp_len) 功率时延谱
            H_grid: (B, sc) 插值后的频域响应
        """
        B = H_SS.shape[0]
        device = H_SS.device
        
        # 1. 插值到全网格
        H_grid = self.interpolate_to_grid(H_SS, H_CRS)  # (B, 1200)
        
        # 2. 零填充到FFT大小
        H_padded = torch.zeros(B, self.fft_size, dtype=torch.complex64, device=device)
        start = (self.fft_size - self.sc) // 2
        H_padded[:, start:start + self.sc] = H_grid
        
        # 3. IFFT变换到时域 -> 功率时延谱
        h_time = torch.fft.ifft(torch.fft.ifftshift(H_padded, dim=-1), dim=-1)
        h_time = h_time[:, :self.cp_len]  # (B, 144)
        
        # 功率时延谱 (PDP)
        pdp = torch.abs(h_time) ** 2  # (B, 144)
        
        # 4. 基于能量阈值的峰值检测
        tau_strong = -torch.ones(B, max_strong_paths, device=device)  # -1表示无效
        n_strong = torch.zeros(B, dtype=torch.long, device=device)
        
        for b in range(B):
            pdp_b = pdp[b].clone()
            max_power = pdp_b.max().item()
            threshold = self.energy_threshold * max_power
            
            selected = []
            for _ in range(max_strong_paths):
                max_idx = torch.argmax(pdp_b).item()
                max_val = pdp_b[max_idx].item()
                
                # 检查是否超过阈值
                if max_val < threshold:
                    break
                
                selected.append(max_idx)
                
                # NMS抑制邻域
                start_idx = max(0, max_idx - self.nms_radius)
                end_idx = min(self.cp_len, max_idx + self.nms_radius + 1)
                pdp_b[start_idx:end_idx] = 0
            
            n_paths = len(selected)
            if n_paths > 0:
                tau_strong[b, :n_paths] = torch.tensor(selected, dtype=torch.float32, device=device)
            n_strong[b] = n_paths
        
        return tau_strong, n_strong, pdp, H_grid


class SICInterferenceCanceller(nn.Module):
    """
    Stage 2: 干扰消除 (Successive Interference Cancellation)
    
    1. 用LS估计强径幅度
    2. 从原始导频中减去强径信号
    3. 输出残差信道 H_res = H_obs - H_strong
    """
    def __init__(self, fft_size=2048, sc=1200):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        
    def ls_amplitude_estimate(self, tau, y_pilot, pilot_k, valid_mask):
        """
        LS估计强径幅度
        
        Args:
            tau: (B, K) 强径时延
            y_pilot: (B, N_pilots) 导频观测
            pilot_k: (N_pilots,) 导频子载波索引
            valid_mask: (B, K) 有效路径掩码
        
        Returns:
            alpha: (B, K) 复幅度估计
        """
        B, K = tau.shape
        device = tau.device
        N_pilots = len(pilot_k)
        
        alpha = torch.zeros(B, K, dtype=torch.complex64, device=device)
        
        for b in range(B):
            mask = valid_mask[b]
            n_valid = mask.sum().item()
            
            if n_valid == 0:
                continue
            
            tau_valid = tau[b, mask]  # (n_valid,)
            
            # 构建导向矢量矩阵 A
            phase = -2j * np.pi * pilot_k.view(-1, 1) * tau_valid.view(1, -1) / self.fft_size
            A = torch.exp(phase)  # (N_pilots, n_valid)
            
            # LS求解: alpha = (A^H A)^{-1} A^H y
            A_H = A.conj().T
            gram = A_H @ A
            reg = 1e-4 * torch.eye(n_valid, device=device, dtype=gram.dtype)
            proj = A_H @ y_pilot[b]
            
            alpha_valid = torch.linalg.solve(gram + reg, proj)
            
            # 填回
            valid_indices = torch.where(mask)[0]
            alpha[b, valid_indices] = alpha_valid
        
        return alpha
    
    def reconstruct_strong_signal(self, tau, alpha, pilot_k, valid_mask):
        """
        重构强径信号
        
        H_strong(k) = Σ α_i * exp(-j2πkτ_i/N)
        """
        B, K = tau.shape
        device = tau.device
        N_pilots = len(pilot_k)
        
        H_strong = torch.zeros(B, N_pilots, dtype=torch.complex64, device=device)
        
        for b in range(B):
            mask = valid_mask[b]
            if mask.sum() == 0:
                continue
            
            tau_valid = tau[b, mask]
            alpha_valid = alpha[b, mask]
            
            # H_strong = A @ alpha
            phase = -2j * np.pi * pilot_k.view(-1, 1) * tau_valid.view(1, -1) / self.fft_size
            A = torch.exp(phase)  # (N_pilots, n_valid)
            H_strong[b] = A @ alpha_valid
        
        return H_strong
    
    def forward(self, tau_strong, n_strong, y_pilot, pilot_k):
        """
        执行SIC干扰消除
        
        Returns:
            y_residual: (B, N_pilots) 残差导频观测
            alpha_strong: (B, K) 强径幅度估计
            H_strong: (B, N_pilots) 强径频域响应
        """
        B, K = tau_strong.shape
        device = tau_strong.device
        
        # 构建有效路径掩码
        valid_mask = tau_strong >= 0  # (B, K)
        
        # 1. LS估计强径幅度
        alpha_strong = self.ls_amplitude_estimate(tau_strong, y_pilot, pilot_k, valid_mask)
        
        # 2. 重构强径信号
        H_strong = self.reconstruct_strong_signal(tau_strong, alpha_strong, pilot_k, valid_mask)
        
        # 3. 计算残差
        y_residual = y_pilot - H_strong
        
        return y_residual, alpha_strong, H_strong


class FourierKANWeakPathRefiner(nn.Module):
    """
    Stage 3: 弱径精细搜索 (Weak Path Refinement)
    
    在残差信道上利用Fourier-KAN网络预测弱径时延
    Loss直接用τ来计算
    
    网络结构:
    - 输入: 残差导频的幅度和相位
    - 输出: K_weak条弱径的时延估计
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144, 
                 n_pilots=262, max_weak_paths=6, hidden_dim=128):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        self.n_pilots = n_pilots
        self.max_weak_paths = max_weak_paths
        
        # Fourier-KAN特征提取
        # 输入: 残差的实部+虚部 或 幅度+相位
        input_dim = n_pilots * 2
        
        # 编码器: 提取残差特征
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # Fourier基函数层 (KAN核心)
        self.n_freqs = 32
        self.fourier_layer = nn.Linear(hidden_dim, self.n_freqs * 2)  # sin + cos
        
        # 时延预测头
        self.tau_head = nn.Sequential(
            nn.Linear(self.n_freqs * 2 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_weak_paths),
            nn.Sigmoid()  # 输出 [0, 1]，后乘 cp_len
        )
        
        # 幅度预测头 (用于筛选有效弱径)
        self.amp_head = nn.Sequential(
            nn.Linear(self.n_freqs * 2 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, max_weak_paths),
            nn.Softplus()  # 非负幅度
        )
    
    def forward(self, y_residual):
        """
        Args:
            y_residual: (B, N_pilots) 残差导频 (复数)
        
        Returns:
            tau_weak: (B, max_weak_paths) 弱径时延估计
            amp_weak: (B, max_weak_paths) 弱径幅度预测
        """
        B = y_residual.shape[0]
        device = y_residual.device
        
        # 特征构造: 实部 + 虚部
        x = torch.cat([y_residual.real, y_residual.imag], dim=-1)  # (B, 2*N_pilots)
        
        # 编码
        h = self.encoder(x)  # (B, hidden_dim)
        
        # Fourier-KAN基函数
        fourier_coef = self.fourier_layer(h)  # (B, n_freqs*2)
        
        # 拼接特征
        features = torch.cat([h, fourier_coef], dim=-1)  # (B, hidden_dim + n_freqs*2)
        
        # 时延预测 (归一化到 [0, cp_len])
        tau_norm = self.tau_head(features)  # (B, max_weak_paths)
        tau_weak = tau_norm * self.cp_len
        
        # 幅度预测
        amp_weak = self.amp_head(features)  # (B, max_weak_paths)
        
        return tau_weak, amp_weak


class GlobalResonanceScanner(nn.Module):
    """
    Stage 4 升级版: 全域共振扫描器
    不再依赖粗搜索的建议，而是对残差进行地毯式搜索
    利用 Fourier-KAN 的相干累积增益 (10logN dB) 捞出最弱径
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144, step=0.1):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        
        # 1. 构建全域超分辨率网格 (覆盖 0 ~ 144)
        # 精度越高，共振越强，但计算量越大。0.1 是个不错的平衡。
        self.scan_grid = torch.arange(0, cp_len, step) 
        self.step = step

    def forward(self, H_resid, weights, pilot_k, n_weak_paths=3):
        """
        H_resid: (B, N) 残差
        weights: (B, N) 贝叶斯权重
        """
        B = H_resid.shape[0]
        device = H_resid.device
        M = len(self.scan_grid)
        
        # 2. 构建全域字典 (Huge Dictionary)
        # D: (N_pilots, M_grid)
        k_vec = pilot_k.view(-1, 1)
        tau_vec = self.scan_grid.to(device).view(1, -1)
        
        # Fourier-KAN 基函数: exp(-j * 2pi * k * tau / N)
        phase = -2j * np.pi * k_vec * tau_vec / self.fft_size
        D = torch.exp(phase) 
        
        # 3. 加权共振计算 (Weighted Resonance)
        # 这一步相当于在做 1440 次匹配滤波 (假设 step=0.1)
        # Score = | (W * r)^H * D |
        
        # 加权残差
        y_weighted = H_resid * weights
        
        # 矩阵乘法并行计算所有网格点的响应
        # (B, N) @ (N, M) -> (B, M)
        resonance_spectrum = torch.abs(torch.matmul(y_weighted.conj().unsqueeze(1), D.unsqueeze(0)).squeeze(1))
        
        # 4. 峰值提取 (Peak Picking from Spectrum)
        tau_weak = -torch.ones(B, n_weak_paths, device=device)
        
        for b in range(B):
            spec = resonance_spectrum[b].clone()
            
            for k in range(n_weak_paths):
                # 找最大共振点
                idx = torch.argmax(spec)
                max_val = spec[idx].item()
                
                # 设置最低阈值，避免检测噪声
                if max_val < spec.mean() + 0.5 * spec.std():
                    break
                    
                tau_weak[b, k] = self.scan_grid[idx].to(device)
                
                # 局部抑制 (防止重复选同一个峰)
                # 抑制半径 = 3个采样点 = 3/step 个网格点
                radius = int(3.0 / self.step) 
                start = max(0, idx - radius)
                end = min(M, idx + radius + 1)
                spec[start:end] = 0
                
        return tau_weak, resonance_spectrum


class BayesianWeightedVarProRefiner(nn.Module):
    """
    Stage 3 & 4: 贝叶斯加权 + 全域共振扫描 (升级版)
    
    核心原理:
    - SIC后残差的最大"污染源"是强径旁瓣泄漏(Leakage)
    - 旁瓣能量通常高于-55dB弱径
    - 贝叶斯逻辑: 高能量点极大概率是强径残留，应被抑制
    - 反直觉: 关注低能量、接近底噪的区域，弱径就躲在那里
    - 全域扫描: 不依赖粗估计，直接在残差上进行地毯式搜索
    
    数学公式:
    贝叶斯权重: W_mask = 1 / (|r_res|^2 + σ_n^2)
    加权共振: argmax_τ |a(τ)^H · (W_mask ⊙ H_res)|  (τ ∈ [0, 144] with 0.1 step)
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144, 
                 nms_radius=3, fine_grid_step=0.5):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        self.nms_radius = nms_radius
        self.fine_grid_step = fine_grid_step
        
        # 使用全域共振扫描器替代原来的VarPro搜索
        self.global_scanner = GlobalResonanceScanner(fft_size, sc, cp_len, step=0.1)
        
    def estimate_noise_variance(self, y_residual):
        """
        估计噪声方差 σ_n^2
        
        方法: 使用残差功率的中位数（鲁棒估计）
        MAD (Median Absolute Deviation) 方法
        """
        power = torch.abs(y_residual) ** 2  # (B, N_pilots)
        
        # 中位数估计（比均值更鲁棒，不受离群点影响）
        sigma_sq = torch.median(power, dim=1).values  # (B,)
        
        # 或使用下四分位数（更保守，弱径更容易被检测）
        # sigma_sq = torch.quantile(power, 0.25, dim=1)
        
        return sigma_sq
    
    def compute_bayesian_weights(self, y_residual, sigma_sq):
        """
        计算贝叶斯权重
        
        W_mask = 1 / (|r_res|^2 + σ_n^2)
        
        物理意义: 自适应白化滤波器/陷波器
        - 高能量点（强径泄漏）→ 低权重
        - 低能量点（弱径所在）→ 高权重
        """
        power = torch.abs(y_residual) ** 2  # (B, N_pilots)
        sigma_sq = sigma_sq.unsqueeze(1)  # (B, 1)
        
        # 贝叶斯权重
        W_mask = 1.0 / (power + sigma_sq + 1e-10)
        
        # 归一化（可选，使权重和为1）
        W_mask = W_mask / (W_mask.sum(dim=1, keepdim=True) + 1e-10)
        
        return W_mask
    
    def weighted_varpro_search(self, y_residual, W_mask, pilot_k, max_weak_paths=6):
        """
        加权VarPro投影搜索
        
        寻找τ使得: argmax_τ |a(τ)^H · (W_mask ⊙ H_res)|
        
        这是加权最小二乘(WLS)搜索，Fourier-KAN共振效应会"吸"出弱径
        """
        B, N_pilots = y_residual.shape
        device = y_residual.device
        
        tau_weak = -torch.ones(B, max_weak_paths, device=device)
        n_weak = torch.zeros(B, dtype=torch.long, device=device)
        correlation_spectrum = torch.zeros(B, self.cp_len, device=device)
        
        # 加权残差
        y_weighted = W_mask * y_residual  # (B, N_pilots)
        
        # 预计算所有候选时延的导向矢量
        tau_candidates = torch.arange(self.cp_len, dtype=torch.float32, device=device)
        
        # 批量计算相关谱
        # a(τ) = exp(-j2πk·τ/N), shape: (N_pilots, cp_len)
        phase = -2j * np.pi * pilot_k.view(-1, 1) * tau_candidates.view(1, -1) / self.fft_size
        A = torch.exp(phase)  # (N_pilots, cp_len)
        
        # 加权相关: |A^H · y_weighted|
        # (B, N_pilots) @ (N_pilots, cp_len) -> (B, cp_len)
        correlation_spectrum = torch.abs(y_weighted @ A.conj())  # (B, cp_len)
        
        # 对每个样本进行峰值检测
        for b in range(B):
            corr_b = correlation_spectrum[b].clone()
            
            # 自适应阈值: 基于相关谱的统计特性
            # 使用 均值 + 2*标准差 作为检测阈值
            mean_corr = corr_b.mean()
            std_corr = corr_b.std()
            threshold = mean_corr + 1.5 * std_corr  # 1.5σ检测
            
            selected = []
            
            for _ in range(max_weak_paths):
                max_idx = torch.argmax(corr_b).item()
                max_val = corr_b[max_idx].item()
                
                if max_val < threshold:
                    break
                
                selected.append(max_idx)
                
                # NMS抑制邻域
                start_idx = max(0, max_idx - self.nms_radius)
                end_idx = min(self.cp_len, max_idx + self.nms_radius + 1)
                corr_b[start_idx:end_idx] = 0
            
            n_paths = len(selected)
            if n_paths > 0:
                tau_weak[b, :n_paths] = torch.tensor(selected, dtype=torch.float32, device=device)
            n_weak[b] = n_paths
        
        return tau_weak, n_weak, correlation_spectrum
    
    def fine_refine_tau(self, tau_coarse, y_residual, W_mask, pilot_k):
        """
        细粒度时延精修
        
        在粗估计τ附近进行亚采样点级别的精细搜索
        """
        B, K = tau_coarse.shape
        device = tau_coarse.device
        
        tau_refined = tau_coarse.clone()
        
        # 在 ±0.5 采样点范围内以 fine_grid_step 步长搜索 (由于已经是0.1精度，进一步细化)
        offsets = torch.arange(-0.5, 0.5 + self.fine_grid_step, self.fine_grid_step, device=device)
        n_offsets = len(offsets)
        
        y_weighted = W_mask * y_residual
        
        for k in range(K):
            # 只精修有效路径
            valid_mask = tau_coarse[:, k] >= 0
            if not valid_mask.any():
                continue
            
            tau_k = tau_coarse[:, k]  # (B,)
            
            # 候选时延
            tau_candidates = tau_k.unsqueeze(1) + offsets.unsqueeze(0)  # (B, n_offsets)
            tau_candidates = torch.clamp(tau_candidates, 0, self.cp_len - 1)
            
            # 构建导向矢量并计算相关
            # phase: (B, N_pilots, n_offsets)
            phase = -2j * np.pi * pilot_k.view(1, -1, 1) * tau_candidates.unsqueeze(1) / self.fft_size
            A = torch.exp(phase)  # (B, N_pilots, n_offsets)
            
            # 加权相关
            correlation = torch.abs(torch.bmm(y_weighted.unsqueeze(1).conj(), A)).squeeze(1)  # (B, n_offsets)
            
            # 选择最大
            best_idx = torch.argmax(correlation, dim=1)
            tau_refined[:, k] = tau_candidates[torch.arange(B, device=device), best_idx]
            
            # 只更新有效位置
            tau_refined[:, k] = torch.where(valid_mask, tau_refined[:, k], tau_coarse[:, k])
        
        return tau_refined
    
    def forward(self, y_residual, pilot_k, max_weak_paths=6, do_fine_refine=True):
        """
        贝叶斯加权 + 全域共振扫描 (升级版)
        
        Args:
            y_residual: (B, N_pilots) 残差信道
            pilot_k: (N_pilots,) 导频子载波索引
            max_weak_paths: 最大弱径数
            do_fine_refine: 是否进行细粒度精修 (对全域扫描结果进行精修)
        
        Returns:
            tau_weak: (B, max_weak_paths) 弱径时延
            n_weak: (B,) 检测到的弱径数
            W_mask: (B, N_pilots) 贝叶斯权重
            correlation_spectrum: (B, cp_len) 加权相关谱 (现在是高分辨率谱)
            sigma_sq: (B,) 噪声方差估计
        """
        B = y_residual.shape[0]
        device = y_residual.device
        
        # Stage 3: 贝叶斯加权
        sigma_sq = self.estimate_noise_variance(y_residual)
        W_mask = self.compute_bayesian_weights(y_residual, sigma_sq)
        
        # Stage 4: 全域共振扫描 (摆脱对粗估计的依赖)
        tau_weak, resonance_spectrum = self.global_scanner(
            y_residual, W_mask, pilot_k, max_weak_paths
        )
        
        # 计算检测到的弱径数量
        n_weak = torch.sum(tau_weak >= 0, dim=1)
        
        # 可选: 细粒度精修 (对全域扫描结果进行精修)
        if do_fine_refine:
            tau_weak = self.fine_refine_tau(tau_weak, y_residual, W_mask, pilot_k)
        
        return tau_weak, n_weak, W_mask, resonance_spectrum, sigma_sq


class ESPRITWeakPathRefiner(nn.Module):
    """
    基于ESPRIT的弱径精修器 (非学习方法，用于对比)
    [已弃用，保留用于对比实验]
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144, 
                 energy_threshold=0.05, nms_radius=3):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        self.energy_threshold = energy_threshold
        self.nms_radius = nms_radius
        
    def forward(self, y_residual, pilot_k, max_weak_paths=6):
        """在残差上检测弱径 (传统方法)"""
        B, N_pilots = y_residual.shape
        device = y_residual.device
        
        tau_weak = -torch.ones(B, max_weak_paths, device=device)
        n_weak = torch.zeros(B, dtype=torch.long, device=device)
        
        for b in range(B):
            y_b = y_residual[b]
            correlations = torch.zeros(self.cp_len, device=device)
            for tau_idx in range(self.cp_len):
                phase = -2j * np.pi * pilot_k * tau_idx / self.fft_size
                a = torch.exp(phase)
                correlations[tau_idx] = torch.abs(torch.sum(a.conj() * y_b))
            
            max_corr = correlations.max().item()
            threshold = self.energy_threshold * max_corr
            corr_copy = correlations.clone()
            selected = []
            
            for _ in range(max_weak_paths):
                max_idx = torch.argmax(corr_copy).item()
                if corr_copy[max_idx] < threshold:
                    break
                selected.append(max_idx)
                start_idx = max(0, max_idx - self.nms_radius)
                end_idx = min(self.cp_len, max_idx + self.nms_radius + 1)
                corr_copy[start_idx:end_idx] = 0
            
            n_paths = len(selected)
            if n_paths > 0:
                tau_weak[b, :n_paths] = torch.tensor(selected, dtype=torch.float32, device=device)
            n_weak[b] = n_paths
        
        return tau_weak, n_weak


class SICChannelEstimator(nn.Module):
    """
    SIC四阶段信道估计器 (升级版)
    
    Stage 1: 强径粗捕获 (IFFT, 不修正)
    Stage 2: 干扰消除 (LS估计 + 残差计算)
    Stage 3: 贝叶斯加权 (抑制强径泄漏，高亮弱径区域)
    Stage 4: 加权VarPro投影搜索 (Fourier-KAN共振效应"吸"出弱径)
    """
    def __init__(self, fft_size=2048, sc=1200, cp_len=144, 
                 max_strong_paths=6, max_weak_paths=6,
                 energy_threshold_strong=0.1,
                 use_bayesian_refiner=True):
        super().__init__()
        self.fft_size = fft_size
        self.sc = sc
        self.cp_len = cp_len
        self.max_strong_paths = max_strong_paths
        self.max_weak_paths = max_weak_paths
        self.use_bayesian_refiner = use_bayesian_refiner
        
        # Stage 1: 强径IFFT捕获
        self.strong_path_capture = StrongPathIFFTCapture(
            fft_size, sc, cp_len, energy_threshold_strong
        )
        
        # Stage 2: SIC干扰消除
        self.sic_canceller = SICInterferenceCanceller(fft_size, sc)
        
        # Stage 3 & 4: 贝叶斯加权 + VarPro投影搜索
        if use_bayesian_refiner:
            self.weak_path_refiner = BayesianWeightedVarProRefiner(
                fft_size, sc, cp_len
            )
        else:
            # 传统方法 (用于对比)
            self.weak_path_refiner = ESPRITWeakPathRefiner(
                fft_size, sc, cp_len, energy_threshold=0.05
            )
        
        # 导频索引 (用于重构)
        self.register_buffer('k_axis', torch.arange(sc, dtype=torch.float32) - sc // 2)
        center = sc // 2
        ss_start = center - 31
        self.register_buffer('ss_indices', torch.arange(ss_start, ss_start + 62))
        self.register_buffer('crs_indices', torch.arange(0, sc, 6))
        
    def get_pilot_indices(self):
        """获取导频子载波索引"""
        pilot_indices = torch.cat([self.ss_indices, self.crs_indices]).long()
        pilot_k = self.k_axis[pilot_indices]
        return pilot_indices, pilot_k
    
    def merge_pilots(self, H_SS, H_CRS):
        """合并SS和CRS导频"""
        y_ss = H_SS.mean(dim=-1)    # (B, 62)
        y_crs = H_CRS.mean(dim=-1)  # (B, 200)
        y_pilot = torch.cat([y_ss, y_crs], dim=1)  # (B, 262)
        return y_pilot
    
    def reconstruct_channel(self, tau_all, alpha_all):
        """重构完整信道响应"""
        B, K = tau_all.shape
        device = tau_all.device
        
        # H(k) = Σ α_i * exp(-j2πkτ_i/N)
        phase = -2j * np.pi * self.k_axis.view(1, -1, 1) * tau_all.unsqueeze(1) / self.fft_size
        A = torch.exp(phase)  # (B, sc, K)
        H_recon = torch.bmm(A, alpha_all.unsqueeze(-1)).squeeze(-1)  # (B, sc)
        H_recon = H_recon.unsqueeze(-1).expand(-1, -1, 14)
        
        return H_recon
    
    def forward(self, H_SS, H_CRS, return_stages=True):
        """
        四阶段SIC信道估计
        
        Returns:
            result: dict containing all intermediate and final results
        """
        B = H_SS.shape[0]
        device = H_SS.device
        
        pilot_indices, pilot_k = self.get_pilot_indices()
        y_pilot = self.merge_pilots(H_SS, H_CRS)
        
        # ========== Stage 1: 强径粗捕获 ==========
        tau_strong, n_strong, pdp, H_grid = self.strong_path_capture(
            H_SS, H_CRS, self.max_strong_paths
        )
        
        # ========== Stage 2: 干扰消除 ==========
        y_residual, alpha_strong, H_strong = self.sic_canceller(
            tau_strong, n_strong, y_pilot, pilot_k
        )
        
        # ========== Stage 3 & 4: 贝叶斯加权 + VarPro搜索 ==========
        if self.use_bayesian_refiner:
            tau_weak, n_weak, W_mask, correlation_spectrum, sigma_sq = self.weak_path_refiner(
                y_residual, pilot_k, self.max_weak_paths
            )
        else:
            tau_weak, n_weak = self.weak_path_refiner(y_residual, pilot_k, self.max_weak_paths)
            W_mask = None
            correlation_spectrum = None
            sigma_sq = None
        
        # LS估计弱径幅度
        alpha_weak = self._ls_estimate_weak(tau_weak, y_residual, pilot_k)
        
        # ========== 合并所有路径 ==========
        tau_all = torch.cat([tau_strong, tau_weak], dim=1)
        alpha_all = torch.cat([alpha_strong, alpha_weak], dim=1)
        
        # ========== 重构 ==========
        H_recon = self.reconstruct_channel(tau_all, alpha_all)
        
        result = {
            'tau_strong': tau_strong,
            'n_strong': n_strong,
            'alpha_strong': alpha_strong,
            'tau_weak': tau_weak,
            'n_weak': n_weak,
            'alpha_weak': alpha_weak,
            'tau_all': tau_all,
            'alpha_all': alpha_all,
            'H_recon': H_recon,
            'y_residual': y_residual,
            'H_strong': H_strong,
            'pdp': pdp,
            'H_grid': H_grid,
            'W_mask': W_mask,
            'correlation_spectrum': correlation_spectrum,
            'sigma_sq': sigma_sq
        }
        
        return result
    
    def _ls_estimate_weak(self, tau_weak, y_residual, pilot_k):
        """LS估计弱径幅度"""
        B, K = tau_weak.shape
        device = tau_weak.device
        N_pilots = len(pilot_k)
        
        alpha_weak = torch.zeros(B, K, dtype=torch.complex64, device=device)
        valid_mask = tau_weak >= 0
        
        for b in range(B):
            mask = valid_mask[b]
            n_valid = mask.sum().item()
            
            if n_valid == 0:
                continue
            
            tau_valid = tau_weak[b, mask]
            
            phase = -2j * np.pi * pilot_k.view(-1, 1) * tau_valid.view(1, -1) / self.fft_size
            A = torch.exp(phase)
            
            A_H = A.conj().T
            gram = A_H @ A
            reg = 1e-4 * torch.eye(n_valid, device=device, dtype=gram.dtype)
            proj = A_H @ y_residual[b]
            
            alpha_valid = torch.linalg.solve(gram + reg, proj)
            
            valid_indices = torch.where(mask)[0]
            alpha_weak[b, valid_indices] = alpha_valid
        
        return alpha_weak


def compute_tau_loss(tau_pred, tau_true, valid_mask_pred=None, valid_mask_true=None):
    """
    计算时延损失
    
    使用Hungarian匹配找到预测和真实时延的最佳对应关系
    Loss = Σ |τ_pred_i - τ_true_matched_i|
    
    简化版: 使用最近邻匹配
    """
    B = tau_pred.shape[0]
    device = tau_pred.device
    
    total_loss = torch.tensor(0.0, device=device)
    
    for b in range(B):
        pred = tau_pred[b]
        true = tau_true[b]
        
        # 有效路径筛选
        if valid_mask_pred is not None:
            pred = pred[valid_mask_pred[b]]
        if valid_mask_true is not None:
            true = true[valid_mask_true[b]]
        else:
            true = true[true >= 0]
        
        if len(pred) == 0 or len(true) == 0:
            continue
        
        # 计算距离矩阵
        dist = torch.abs(pred.view(-1, 1) - true.view(1, -1))  # (n_pred, n_true)
        
        # 贪婪匹配: 每个预测找最近的真值
        min_dist, _ = dist.min(dim=1)
        
        # 损失: 平均最小距离
        total_loss = total_loss + min_dist.mean()
    
    return total_loss / B


class SICTrainer:
    """
    SIC信道估计器训练器
    
    主要训练Stage 3的Fourier-KAN弱径检测器
    Loss直接用τ来计算
    """
    def __init__(self, model, device='cuda', lr=1e-3):
        self.model = model.to(device)
        self.device = device
        
        # 只优化弱径检测器参数
        if model.use_learned_weak_refiner:
            self.optimizer = torch.optim.AdamW(
                model.weak_path_refiner.parameters(), 
                lr=lr, weight_decay=1e-4
            )
        else:
            self.optimizer = None
        
        self.scheduler = None
        if self.optimizer:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=100, eta_min=1e-5
            )
    
    def train_step(self, H_SS, H_CRS, tau_true, gains_true):
        """
        单步训练
        
        Args:
            tau_true: (B, max_paths) 真实时延
            gains_true: (B, max_paths) 真实幅度
        """
        if self.optimizer is None:
            return 0.0
        
        self.model.train()
        self.optimizer.zero_grad()
        
        # 前向传播
        result = self.model(H_SS, H_CRS)
        
        tau_weak = result['tau_weak']  # (B, max_weak_paths)
        
        # 识别弱径真值
        # 弱径 = 真实路径中不在强径估计附近的路径
        tau_strong = result['tau_strong']  # (B, max_strong_paths)
        
        B = tau_true.shape[0]
        tau_weak_true_list = []
        
        for b in range(B):
            true_delays = tau_true[b][tau_true[b] >= 0]
            strong_delays = tau_strong[b][tau_strong[b] >= 0]
            
            # 找出不在强径附近的真实时延 (>3采样点距离)
            weak_mask = torch.ones(len(true_delays), dtype=torch.bool, device=self.device)
            for sd in strong_delays:
                weak_mask &= (torch.abs(true_delays - sd) > 3)
            
            weak_true = true_delays[weak_mask]
            
            # Padding
            padded = -torch.ones(self.model.max_weak_paths, device=self.device)
            if len(weak_true) > 0:
                n = min(len(weak_true), self.model.max_weak_paths)
                padded[:n] = weak_true[:n]
            tau_weak_true_list.append(padded)
        
        tau_weak_true = torch.stack(tau_weak_true_list)
        
        # 计算τ损失
        loss = compute_tau_loss(tau_weak, tau_weak_true)
        
        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.weak_path_refiner.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def train_epoch(self, dataloader, epoch):
        """训练一个epoch"""
        total_loss = 0.0
        n_batches = 0
        
        for batch in dataloader:
            H_SS = batch['H_SS'].to(self.device)
            H_CRS = batch['H_CRS'].to(self.device)
            tau_true = batch['tau'].to(self.device)
            gains_true = batch['gains'].to(self.device)
            
            loss = self.train_step(H_SS, H_CRS, tau_true, gains_true)
            total_loss += loss
            n_batches += 1
        
        if self.scheduler:
            self.scheduler.step()
        
        return total_loss / max(n_batches, 1)
    
    @torch.no_grad()
    def evaluate(self, H_SS, H_CRS, H_GT, tau_true):
        """评估模型性能"""
        self.model.eval()
        
        result = self.model(H_SS, H_CRS)
        H_recon = result['H_recon']
        
        # MSE & NMSE
        H_recon_np = H_recon.cpu().numpy()
        H_GT_np = H_GT if isinstance(H_GT, np.ndarray) else H_GT.cpu().numpy()
        
        mse = np.mean(np.abs(H_recon_np - H_GT_np) ** 2, axis=(1, 2))
        power = np.mean(np.abs(H_GT_np) ** 2, axis=(1, 2))
        nmse = mse / power
        evm = np.sqrt(nmse) * 100
        
        # τ误差
        tau_all = result['tau_all']
        tau_error = compute_tau_loss(tau_all, tau_true.to(self.device))
        
        return {
            'mse': np.mean(mse),
            'nmse_db': 10 * np.log10(np.mean(nmse)),
            'evm': np.mean(evm),
            'tau_error': tau_error.item()
        }


def visualize_sic_results(result, H_GT, data, idx=0, save_path='sic_ce_visualization.png'):
    """可视化SIC四阶段结果 (含贝叶斯加权)"""
    
    H_recon_np = result['H_recon'].cpu().numpy()
    tau_strong_np = result['tau_strong'].cpu().numpy()
    tau_weak_np = result['tau_weak'].cpu().numpy()
    alpha_strong_np = result['alpha_strong'].cpu().numpy()
    alpha_weak_np = result['alpha_weak'].cpu().numpy()
    y_residual_np = result['y_residual'].cpu().numpy()
    pdp_np = result['pdp'].cpu().numpy()
    n_strong = result['n_strong'].cpu().numpy()
    n_weak = result['n_weak'].cpu().numpy() if result['n_weak'] is not None else np.zeros_like(n_strong)
    
    # 贝叶斯加权结果
    W_mask_np = result['W_mask'].cpu().numpy() if result['W_mask'] is not None else None
    corr_spectrum_np = result['correlation_spectrum'].cpu().numpy() if result['correlation_spectrum'] is not None else None
    sigma_sq_np = result['sigma_sq'].cpu().numpy() if result['sigma_sq'] is not None else None
    
    true_delays = data['Info_Delays'][idx]
    true_gains = data['Info_Gains'][idx]
    snr = data['SNR_Log'][idx]
    
    cp_len = 144
    sc = 1200
    
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    
    # === 图1: PDP与强径检测 (Stage 1) ===
    ax1 = axes[0, 0]
    ax1.plot(pdp_np[idx], 'b-', lw=0.8, label='PDP')
    
    strong_mask = tau_strong_np[idx] >= 0
    strong_taus = tau_strong_np[idx][strong_mask].astype(int)
    for i, st in enumerate(strong_taus):
        if st < cp_len:
            ax1.axvline(x=st, color='red', linestyle='-', alpha=0.7, lw=2)
            ax1.scatter([st], [pdp_np[idx, st]], c='red', s=100, zorder=5, 
                       marker='v', label='Strong' if i == 0 else None)
    
    valid_delays = true_delays[true_delays >= 0].astype(int)
    for d in valid_delays:
        if d < cp_len:
            ax1.axvline(x=d, color='green', linestyle='--', alpha=0.4)
    
    ax1.set_xlabel('Delay (samples)', fontsize=11)
    ax1.set_ylabel('Power', fontsize=11)
    ax1.set_title(f'Stage 1: IFFT → {n_strong[idx]} Strong Paths', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # === 图2: 残差信道 (Stage 2) ===
    ax2 = axes[0, 1]
    residual_power = np.abs(y_residual_np[idx]) ** 2
    ax2.semilogy(residual_power, 'b-', lw=0.8, label='|H_res|²')
    if sigma_sq_np is not None:
        ax2.axhline(y=sigma_sq_np[idx], color='r', linestyle='--', label=f'σ²={sigma_sq_np[idx]:.2e}')
    ax2.set_xlabel('Pilot Index', fontsize=11)
    ax2.set_ylabel('Power (log)', fontsize=11)
    ax2.set_title('Stage 2: Residual Channel', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # === 图3: 贝叶斯权重 (Stage 3) ===
    ax3 = axes[0, 2]
    if W_mask_np is not None:
        ax3.plot(W_mask_np[idx], 'purple', lw=0.8)
        ax3.fill_between(np.arange(len(W_mask_np[idx])), W_mask_np[idx], alpha=0.3, color='purple')
        ax3.set_xlabel('Pilot Index', fontsize=11)
        ax3.set_ylabel('Weight', fontsize=11)
        ax3.set_title('Stage 3: Bayesian Weights (High=Weak Path Region)', fontsize=12)
    else:
        ax3.text(0.5, 0.5, 'Bayesian Weights\nNot Available', ha='center', va='center', transform=ax3.transAxes)
    ax3.grid(True, alpha=0.3)
    
    # === 图4: 加权相关谱 (Stage 4) ===
    ax4 = axes[0, 3]
    if corr_spectrum_np is not None:
        ax4.plot(corr_spectrum_np[idx], 'b-', lw=0.8, label='Weighted Corr')
        
        # 标记弱径检测位置
        weak_mask = tau_weak_np[idx] >= 0
        weak_taus = tau_weak_np[idx][weak_mask].astype(int)
        for i, wt in enumerate(weak_taus):
            if wt < cp_len:
                ax4.axvline(x=wt, color='orange', linestyle='-', alpha=0.7, lw=2)
                ax4.scatter([wt], [corr_spectrum_np[idx, wt]], c='orange', s=80, zorder=5, 
                           marker='^', label='Weak' if i == 0 else None)
        
        # 标记真实弱径
        for d in valid_delays:
            if d < cp_len and d not in strong_taus:
                ax4.axvline(x=d, color='green', linestyle='--', alpha=0.4)
        
        ax4.set_xlabel('Delay (samples)', fontsize=11)
        ax4.set_ylabel('Correlation', fontsize=11)
        ax4.set_title(f'Stage 4: VarPro → {n_weak[idx]} Weak Paths', fontsize=12)
        ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # === 图5: 时延-幅度全景 ===
    ax5 = axes[1, 0]
    valid_mask = true_delays >= 0
    ax5.scatter(true_delays[valid_mask], np.abs(true_gains[valid_mask]), 
                c='blue', s=80, marker='o', label=f'True ({np.sum(valid_mask)})', alpha=0.6)
    ax5.scatter(strong_taus, np.abs(alpha_strong_np[idx][strong_mask]), 
                c='red', s=100, marker='v', label=f'Strong ({len(strong_taus)})')
    
    weak_amps = np.abs(alpha_weak_np[idx][weak_mask])
    if len(weak_taus) > 0:
        ax5.scatter(weak_taus, weak_amps, 
                    c='orange', s=80, marker='^', label=f'Weak ({len(weak_taus)})')
    
    ax5.set_xlabel('Delay (samples)', fontsize=11)
    ax5.set_ylabel('Amplitude', fontsize=11)
    ax5.set_title(f'All Paths (SNR={snr:.1f}dB)', fontsize=12)
    ax5.legend(fontsize=9)
    ax5.set_xlim([0, cp_len])
    ax5.grid(True, alpha=0.3)
    
    # === 图6: 频域重构对比 ===
    ax6 = axes[1, 1]
    ax6.plot(np.abs(H_GT[idx, :, 0]), 'b-', lw=1.0, label='Ground Truth')
    ax6.plot(np.abs(H_recon_np[idx, :, 0]), 'r--', lw=1.0, label='SIC Reconstructed')
    
    mse = np.mean(np.abs(H_recon_np[idx] - H_GT[idx]) ** 2)
    nmse = mse / np.mean(np.abs(H_GT[idx]) ** 2)
    ax6.set_xlabel('Subcarrier', fontsize=11)
    ax6.set_title(f'Frequency Response (NMSE={10*np.log10(nmse):.1f}dB)', fontsize=12)
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)
    
    # === 图7: CIR对比 ===
    ax7 = axes[1, 2]
    
    cir_true = np.zeros(cp_len, dtype=complex)
    valid_gains = true_gains[true_delays >= 0]
    for d, g in zip(valid_delays, valid_gains):
        if 0 <= d < cp_len:
            cir_true[int(d)] += g
    
    cir_est = np.zeros(cp_len, dtype=complex)
    tau_all = np.concatenate([tau_strong_np[idx], tau_weak_np[idx]])
    alpha_all = np.concatenate([alpha_strong_np[idx], alpha_weak_np[idx]])
    valid_est = tau_all >= 0
    for d, g in zip(tau_all[valid_est], alpha_all[valid_est]):
        d_int = int(np.clip(np.round(d), 0, cp_len - 1))
        cir_est[d_int] += g
    
    ax7.stem(np.arange(cp_len), np.abs(cir_true), linefmt='b-', markerfmt='bo', 
             basefmt='k-', label='True')
    ax7.stem(np.arange(cp_len) + 0.3, np.abs(cir_est), linefmt='r-', markerfmt='r^', 
             basefmt='k-', label='SIC Est')
    ax7.set_xlabel('Delay (samples)', fontsize=11)
    ax7.set_ylabel('Magnitude', fontsize=11)
    ax7.set_title('CIR Comparison', fontsize=12)
    ax7.legend(fontsize=9)
    ax7.set_xlim([0, cp_len])
    ax7.grid(True, alpha=0.3)
    
    # === 图8: 误差分析 ===
    ax8 = axes[1, 3]
    error_freq = np.abs(H_recon_np[idx, :, 0] - H_GT[idx, :, 0])
    ax8.plot(error_freq, 'r-', lw=0.8)
    ax8.fill_between(np.arange(sc), error_freq, alpha=0.3, color='red')
    ax8.set_xlabel('Subcarrier', fontsize=11)
    ax8.set_ylabel('|Error|', fontsize=11)
    ax8.set_title(f'Error (EVM={np.sqrt(nmse)*100:.1f}%)', fontsize=12)
    ax8.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    # 打印详细信息
    print(f"\n{'='*70}")
    print(f"SIC四阶段信道估计结果 - 样本 {idx} (SNR={snr:.1f}dB)")
    print(f"{'='*70}")
    print(f"真实路径数: {np.sum(valid_mask)}")
    print(f"Stage 1 强径: {n_strong[idx]} 条 @ τ={tau_strong_np[idx][tau_strong_np[idx] >= 0]}")
    print(f"Stage 4 弱径: {n_weak[idx]} 条 @ τ={tau_weak_np[idx][tau_weak_np[idx] >= 0]}")
    print(f"总估计: {n_strong[idx] + n_weak[idx]} 条")
    print(f"\n真实时延: {true_delays[valid_mask]}")
    print(f"\nMSE: {mse:.4e}")
    print(f"NMSE: {10*np.log10(nmse):.2f} dB")
    print(f"EVM: {np.sqrt(nmse)*100:.2f}%")


def train_fourier_kan_weak_refiner():
    """训练Fourier-KAN弱径检测器，使用τ作为损失"""
    from channel_estimation import LTE_CE_DataGenerator_Final
    
    print("=" * 70)
    print("训练Fourier-KAN弱径检测器 (τ Loss)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 生成训练和验证数据
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    
    print("\n生成训练数据...")
    train_data = gen.generate_batch(n_samples=4000, snr_range=(0, 25))
    val_data = gen.generate_batch(n_samples=1000, snr_range=(0, 25))
    
    # 转为Tensor
    train_H_SS = torch.tensor(train_data['H_SS_LS'], dtype=torch.complex64, device=device)
    train_H_CRS = torch.tensor(train_data['H_CRS_LS'], dtype=torch.complex64, device=device)
    train_tau = torch.tensor(train_data['Info_Delays'], dtype=torch.float32, device=device)
    train_gains = torch.tensor(train_data['Info_Gains'], dtype=torch.complex64, device=device)
    train_H_GT = train_data['H_GT']
    
    val_H_SS = torch.tensor(val_data['H_SS_LS'], dtype=torch.complex64, device=device)
    val_H_CRS = torch.tensor(val_data['H_CRS_LS'], dtype=torch.complex64, device=device)
    val_tau = torch.tensor(val_data['Info_Delays'], dtype=torch.float32, device=device)
    val_H_GT = val_data['H_GT']
    
    # 创建可训练的SIC估计器
    estimator = SICChannelEstimator(
        max_strong_paths=6, 
        max_weak_paths=6,
        energy_threshold_strong=0.1,
        use_learned_weak_refiner=True  # 使用Fourier-KAN
    ).to(device)
    
    # 优化器: 只优化弱径检测器
    optimizer = torch.optim.AdamW(
        estimator.weak_path_refiner.parameters(),
        lr=1e-3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
    
    batch_size = 128
    n_epochs = 50
    best_val_nmse = float('inf')
    
    print(f"\n开始训练 ({n_epochs} epochs, batch_size={batch_size})...")
    print("-" * 60)
    
    for epoch in range(n_epochs):
        estimator.train()
        epoch_tau_loss = 0.0
        epoch_recon_loss = 0.0
        n_batches = 0
        
        # 随机打乱
        perm = torch.randperm(len(train_H_SS))
        
        for i in range(0, len(train_H_SS), batch_size):
            idx = perm[i:i+batch_size]
            H_SS_batch = train_H_SS[idx]
            H_CRS_batch = train_H_CRS[idx]
            tau_batch = train_tau[idx]
            gains_batch = train_gains[idx]
            H_GT_batch = train_H_GT[idx.cpu().numpy()]
            
            optimizer.zero_grad()
            
            # 前向传播
            result = estimator(H_SS_batch, H_CRS_batch)
            
            tau_weak = result['tau_weak']
            tau_strong = result['tau_strong']
            H_recon = result['H_recon']
            
            # === 计算弱径真值 ===
            B = tau_batch.shape[0]
            tau_weak_true_list = []
            
            for b in range(B):
                true_delays = tau_batch[b][tau_batch[b] >= 0]
                true_amps = torch.abs(gains_batch[b][tau_batch[b] >= 0])
                strong_delays = tau_strong[b][tau_strong[b] >= 0]
                
                # 弱径 = 不在强径附近(>3采样点) 且 幅度较小的路径
                weak_mask = torch.ones(len(true_delays), dtype=torch.bool, device=device)
                for sd in strong_delays:
                    weak_mask &= (torch.abs(true_delays - sd) > 3)
                
                weak_true = true_delays[weak_mask]
                
                # Padding
                padded = -torch.ones(estimator.max_weak_paths, device=device)
                if len(weak_true) > 0:
                    n = min(len(weak_true), estimator.max_weak_paths)
                    padded[:n] = weak_true[:n]
                tau_weak_true_list.append(padded)
            
            tau_weak_true = torch.stack(tau_weak_true_list)
            
            # === τ Loss: 最近邻匹配 ===
            tau_loss = compute_tau_loss(tau_weak, tau_weak_true)
            
            # === 重构 Loss (辅助) ===
            H_GT_tensor = torch.tensor(H_GT_batch, dtype=torch.complex64, device=device)
            recon_loss = F.mse_loss(H_recon.real, H_GT_tensor.real) + \
                         F.mse_loss(H_recon.imag, H_GT_tensor.imag)
            
            # 总Loss: τ为主，重构为辅
            total_loss = tau_loss + 0.1 * recon_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(estimator.weak_path_refiner.parameters(), 1.0)
            optimizer.step()
            
            epoch_tau_loss += tau_loss.item()
            epoch_recon_loss += recon_loss.item()
            n_batches += 1
        
        scheduler.step()
        
        avg_tau_loss = epoch_tau_loss / n_batches
        avg_recon_loss = epoch_recon_loss / n_batches
        
        # 验证
        estimator.eval()
        with torch.no_grad():
            val_result = estimator(val_H_SS, val_H_CRS)
            val_H_recon = val_result['H_recon'].cpu().numpy()
            val_mse = np.mean(np.abs(val_H_recon - val_H_GT) ** 2, axis=(1, 2))
            val_power = np.mean(np.abs(val_H_GT) ** 2, axis=(1, 2))
            val_nmse = np.mean(val_mse / val_power)
            val_nmse_db = 10 * np.log10(val_nmse)
            val_evm = np.sqrt(val_nmse) * 100
        
        if val_nmse < best_val_nmse:
            best_val_nmse = val_nmse
            best_state = estimator.state_dict()
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d} | τ_Loss: {avg_tau_loss:.4f} | "
                  f"Recon_Loss: {avg_recon_loss:.4f} | "
                  f"Val NMSE: {val_nmse_db:.2f}dB | EVM: {val_evm:.2f}%")
    
    print("-" * 60)
    print(f"训练完成! Best Val NMSE: {10*np.log10(best_val_nmse):.2f} dB")
    
    # 加载最佳模型
    estimator.load_state_dict(best_state)
    
    return estimator, val_data


def main():
    """主函数: 运行SIC四阶段信道估计 (贝叶斯加权版)"""
    from channel_estimation import LTE_CE_DataGenerator_Final
    
    print("=" * 70)
    print("SIC四阶段信道估计: IFFT强径 → SIC消除 → 贝叶斯加权 → VarPro弱径")
    print("=" * 70)
    
    # 生成数据
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    data = gen.generate_batch(n_samples=500, snr_range=(0, 25))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    H_SS = torch.tensor(data['H_SS_LS'], dtype=torch.complex64, device=device)
    H_CRS = torch.tensor(data['H_CRS_LS'], dtype=torch.complex64, device=device)
    H_GT = data['H_GT']
    
    print(f"样本数: {len(H_GT)}")
    print(f"SNR范围: [{data['SNR_Log'].min():.1f}, {data['SNR_Log'].max():.1f}] dB")
    
    # 创建SIC估计器 (使用贝叶斯加权)
    estimator = SICChannelEstimator(
        max_strong_paths=6, 
        max_weak_paths=6,
        energy_threshold_strong=0.1,
        use_bayesian_refiner=True  # 使用贝叶斯加权 + VarPro
    ).to(device)
    
    print("\n运行SIC四阶段估计 (贝叶斯加权)...")
    start = time.time()
    
    with torch.no_grad():
        result = estimator(H_SS, H_CRS)
    
    elapsed = time.time() - start
    print(f"处理时间: {elapsed:.4f}s ({elapsed/len(H_GT)*1000:.2f}ms/样本)")
    
    # 评估
    H_recon_np = result['H_recon'].cpu().numpy()
    mse_per_sample = np.mean(np.abs(H_recon_np - H_GT)**2, axis=(1, 2))
    power_per_sample = np.mean(np.abs(H_GT)**2, axis=(1, 2))
    nmse_per_sample = mse_per_sample / power_per_sample
    evm_per_sample = np.sqrt(nmse_per_sample) * 100
    
    n_strong_np = result['n_strong'].cpu().numpy()
    n_weak_np = result['n_weak'].cpu().numpy()
    
    print(f"\n{'='*70}")
    print(f"整体性能 ({len(H_GT)} 样本)")
    print(f"{'='*70}")
    print(f"强径检测: {np.mean(n_strong_np):.1f} ± {np.std(n_strong_np):.1f} 条/样本")
    print(f"弱径检测: {np.mean(n_weak_np):.1f} ± {np.std(n_weak_np):.1f} 条/样本")
    print(f"平均 MSE: {np.mean(mse_per_sample):.6e}")
    print(f"平均 NMSE: {10*np.log10(np.mean(nmse_per_sample)):.2f} dB")
    print(f"平均 EVM: {np.mean(evm_per_sample):.2f}%")
    print(f"NMSE 范围: [{10*np.log10(np.min(nmse_per_sample)):.1f}, {10*np.log10(np.max(nmse_per_sample)):.1f}] dB")
    
    # 可视化
    print("\n" + "=" * 70)
    visualize_sic_results(result, H_GT, data, idx=0)
    
    return result, data, estimator


def main_with_training():
    """训练并评估Fourier-KAN弱径检测器"""
    # 1. 训练
    estimator, val_data = train_fourier_kan_weak_refiner()
    
    device = next(estimator.parameters()).device
    
    # 2. 测试数据
    from channel_estimation import LTE_CE_DataGenerator_Final
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    test_data = gen.generate_batch(n_samples=500, snr_range=(0, 25))
    
    H_SS = torch.tensor(test_data['H_SS_LS'], dtype=torch.complex64, device=device)
    H_CRS = torch.tensor(test_data['H_CRS_LS'], dtype=torch.complex64, device=device)
    H_GT = test_data['H_GT']
    
    # 3. 评估
    print("\n" + "=" * 70)
    print("Fourier-KAN 弱径检测器测试结果")
    print("=" * 70)
    
    estimator.eval()
    with torch.no_grad():
        result = estimator(H_SS, H_CRS)
    
    H_recon_np = result['H_recon'].cpu().numpy()
    mse_per_sample = np.mean(np.abs(H_recon_np - H_GT) ** 2, axis=(1, 2))
    power_per_sample = np.mean(np.abs(H_GT) ** 2, axis=(1, 2))
    nmse_per_sample = mse_per_sample / power_per_sample
    evm_per_sample = np.sqrt(nmse_per_sample) * 100
    
    n_strong_np = result['n_strong'].cpu().numpy()
    
    print(f"平均检测强径数: {np.mean(n_strong_np):.1f} ± {np.std(n_strong_np):.1f}")
    print(f"平均 MSE: {np.mean(mse_per_sample):.6e}")
    print(f"平均 NMSE: {10*np.log10(np.mean(nmse_per_sample)):.2f} dB")
    print(f"平均 EVM: {np.mean(evm_per_sample):.2f}%")
    
    # 可视化
    visualize_sic_results(result, H_GT, test_data, idx=0, save_path='sic_kan_trained.png')
    
    return estimator, test_data, result


def visualize_sic_at_snr(snr_target, n_candidates=100, save_prefix='sic_snr'):
    """
    在特定SNR下可视化SIC四阶段结果（6子图）
    
    生成n_candidates个样本，选择弱径检测效果最好的那个进行可视化
    """
    from channel_estimation import LTE_CE_DataGenerator_Final
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    data = gen.generate_batch(n_samples=n_candidates, snr_range=(snr_target, snr_target+0.1))
    
    estimator = SICChannelEstimator(
        max_strong_paths=6, max_weak_paths=6,
        energy_threshold_strong=0.1, use_bayesian_refiner=True
    ).to(device)
    
    H_SS = torch.tensor(data['H_SS_LS'], dtype=torch.complex64, device=device)
    H_CRS = torch.tensor(data['H_CRS_LS'], dtype=torch.complex64, device=device)
    H_GT = data['H_GT']
    
    with torch.no_grad():
        result = estimator(H_SS, H_CRS)
    
    # === 选择弱径检测效果最好的样本 ===
    tau_weak_all = result['tau_weak'].cpu().numpy()
    weak_delays_true = data['Weak_Delay']
    
    best_idx = 0
    best_score = float('inf')  # 越小越好（时延误差）
    best_detected = False
    
    for i in range(n_candidates):
        true_weak = weak_delays_true[i]
        est_weak = tau_weak_all[i][tau_weak_all[i] >= 0]
        
        if len(est_weak) > 0:
            min_error = np.min(np.abs(est_weak - true_weak))
            if min_error <= 3:  # 检测成功
                # 分数：检测成功 + 误差越小越好
                score = min_error  # 误差作为分数
                if not best_detected or score < best_score:
                    best_idx = i
                    best_score = score
                    best_detected = True
            elif not best_detected:
                # 如果还没有检测成功的，记录误差最小的
                if min_error < best_score:
                    best_idx = i
                    best_score = min_error
        elif not best_detected and best_score == float('inf'):
            # 没有任何检测结果
            best_idx = i
    
    idx = best_idx
    cp_len = 144
    
    # 提取数据
    pdp = result['pdp'][idx].cpu().numpy()
    corr_spectrum = result['correlation_spectrum'][idx].cpu().numpy()
    tau_strong = result['tau_strong'][idx].cpu().numpy()
    tau_weak = result['tau_weak'][idx].cpu().numpy()
    alpha_strong = result['alpha_strong'][idx].cpu().numpy()
    alpha_weak = result['alpha_weak'][idx].cpu().numpy()
    H_recon = result['H_recon'][idx].cpu().numpy()
    n_strong = result['n_strong'][idx].cpu().numpy()
    n_weak = result['n_weak'][idx].cpu().numpy()
    
    true_delays = data['Info_Delays'][idx]
    true_gains = data['Info_Gains'][idx]
    weak_delay_true = data['Weak_Delay'][idx]
    snr_actual = data['SNR_Log'][idx]
    
    valid_mask = true_delays >= 0
    valid_delays = true_delays[valid_mask].astype(int)
    valid_gains = true_gains[valid_mask]
    
    strong_valid = tau_strong[tau_strong >= 0]
    weak_valid = tau_weak[tau_weak >= 0]
    alpha_strong_valid = alpha_strong[tau_strong >= 0]
    alpha_weak_valid = alpha_weak[tau_weak >= 0]
    
    # 计算NMSE
    mse = np.mean(np.abs(H_recon - H_GT[idx])**2)
    nmse = mse / np.mean(np.abs(H_GT[idx])**2)
    nmse_db = 10 * np.log10(nmse)
    
    # 弱径检测成功?
    weak_detected = False
    if len(weak_valid) > 0:
        min_err = np.min(np.abs(weak_valid - weak_delay_true))
        weak_detected = min_err <= 3
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # === 图1: Stage 1 PDP (强径检测) ===
    ax1 = axes[0, 0]
    ax1.plot(pdp, 'b-', lw=0.8, label='Original PDP')
    for i, st in enumerate(strong_valid.astype(int)):
        if st < cp_len:
            ax1.scatter([st], [pdp[st]], c='red', s=100, marker='v', zorder=5,
                       label=f'Strong Paths ({len(strong_valid)})' if i == 0 else None)
    for d in valid_delays:
        if d < cp_len:
            ax1.axvline(x=d, color='green', linestyle='--', alpha=0.4)
    ax1.set_xlabel('Delay (samples)', fontsize=11)
    ax1.set_ylabel('Power', fontsize=11)
    ax1.set_title('Stage 1: Strong Path Detection (IFFT)', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, cp_len])
    
    # === 图2: Stage 3 残差相关谱 (弱径检测) ===
    ax2 = axes[0, 1]
    ax2.plot(corr_spectrum, 'b-', lw=0.8, label='Residual PDP')
    for i, wt in enumerate(weak_valid.astype(int)):
        if wt < cp_len:
            ax2.scatter([wt], [corr_spectrum[wt]], c='orange', s=100, marker='^', zorder=5,
                       label=f'Weak Paths ({len(weak_valid)})' if i == 0 else None)
    ax2.axvline(x=weak_delay_true, color='green', linestyle='--', lw=2, alpha=0.7, label=f'True Weak t={int(weak_delay_true)}')
    ax2.set_xlabel('Delay (samples)', fontsize=11)
    ax2.set_ylabel('Power', fontsize=11)
    ax2.set_title(f'Stage 3: Weak Path Detection (After SIC) [{"OK" if weak_detected else "MISS"}]', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, cp_len])
    
    # === 图3: 频域重构 ===
    ax3 = axes[0, 2]
    ax3.plot(np.abs(H_GT[idx, :, 0]), 'b-', lw=1.0, label='Ground Truth')
    ax3.plot(np.abs(H_recon[:, 0]), 'r--', lw=1.0, label='Reconstructed')
    ax3.set_xlabel('Subcarrier', fontsize=11)
    ax3.set_ylabel('|H|', fontsize=11)
    ax3.set_title(f'Reconstruction (NMSE={nmse_db:.1f}dB)', fontsize=12)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # === 图4: CIR对比 ===
    ax4 = axes[1, 0]
    cir_true = np.zeros(cp_len, dtype=complex)
    for d, g in zip(valid_delays, valid_gains):
        if 0 <= d < cp_len:
            cir_true[d] += g
    
    cir_est = np.zeros(cp_len, dtype=complex)
    for d, g in zip(strong_valid, alpha_strong_valid):
        d_int = int(np.clip(np.round(d), 0, cp_len-1))
        cir_est[d_int] += g
    for d, g in zip(weak_valid, alpha_weak_valid):
        d_int = int(np.clip(np.round(d), 0, cp_len-1))
        cir_est[d_int] += g
    
    ax4.stem(np.arange(cp_len), np.abs(cir_true), linefmt='b-', markerfmt='bo', basefmt='k-', label='True')
    ax4.stem(np.arange(cp_len)+0.3, np.abs(cir_est), linefmt='r-', markerfmt='r^', basefmt='k-', label='Est')
    ax4.set_xlabel('Delay (samples)', fontsize=11)
    ax4.set_ylabel('Magnitude', fontsize=11)
    ax4.set_title('CIR Comparison', fontsize=12)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim([0, cp_len])
    
    # === 图5: 强弱径分离 ===
    ax5 = axes[1, 1]
    ax5.scatter(valid_delays, np.abs(valid_gains), c='blue', s=80, marker='o', 
                label=f'True ({len(valid_delays)})', alpha=0.7)
    ax5.scatter(strong_valid, np.abs(alpha_strong_valid), c='red', s=100, marker='v',
                label=f'Strong ({len(strong_valid)})')
    if len(weak_valid) > 0:
        ax5.scatter(weak_valid, np.abs(alpha_weak_valid), c='orange', s=80, marker='^',
                    label=f'Weak ({len(weak_valid)})')
    ax5.set_xlabel('Delay (samples)', fontsize=11)
    ax5.set_ylabel('Amplitude', fontsize=11)
    ax5.set_title(f'Strong/Weak Path Separation (SNR={snr_actual:.1f}dB)', fontsize=12)
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim([0, cp_len])
    
    # === 图6: 检测统计 ===
    ax6 = axes[1, 2]
    categories = ['True\nPaths', 'Strong\n(Stage1)', 'Weak\n(Stage3)', 'Total\nDetected']
    counts = [len(valid_delays), len(strong_valid), len(weak_valid), len(strong_valid)+len(weak_valid)]
    colors = ['blue', 'red', 'orange', 'green']
    bars = ax6.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
    for bar, count in zip(bars, counts):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(int(count)), ha='center', va='bottom', fontsize=11)
    ax6.set_ylabel('Count', fontsize=11)
    ax6.set_title('Path Detection Statistics', fontsize=12)
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'SIC Channel Estimation @ SNR={snr_target}dB', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = _output_file(f'{save_prefix}_{snr_target}dB.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path, nmse_db, weak_detected


def evaluate_all_snr_with_visualization():
    """在多个SNR下评估并生成可视化（每个SNR选择最佳样本）"""
    snr_list = [-15, -10, -5, 0, 5, 10, 15, 20, 25, 30]
    n_candidates = 100  # 每个SNR生成100个候选，选最好的可视化
    
    print(f"{'='*70}", flush=True)
    print(f"Multi-SNR Visualization (Best of {n_candidates} samples per SNR)", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'SNR':>6} | {'NMSE(dB)':>10} | {'Weak Det':>10} | {'Save Path'}", flush=True)
    print("-" * 70, flush=True)
    
    for snr in snr_list:
        save_path, nmse_db, weak_detected = visualize_sic_at_snr(snr, n_candidates=n_candidates)
        status = "OK" if weak_detected else "MISS"
        print(f"{snr:>5}dB | {nmse_db:>9.2f} | {status:>10} | {save_path}", flush=True)
    
    print(f"\nDone! Generated {len(snr_list)} visualization images (best samples)", flush=True)


def visualize_fourier_matching_at_snr(snr_target=-15):
    """可视化特定SNR下的傅里叶基匹配情况"""
    from channel_estimation import LTE_CE_DataGenerator_Final
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}, 测试SNR={snr_target}dB", flush=True)
    
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    data = gen.generate_batch(n_samples=10, snr_range=(snr_target, snr_target+0.1))
    
    estimator = SICChannelEstimator(
        max_strong_paths=6, max_weak_paths=6,
        energy_threshold_strong=0.1, use_bayesian_refiner=True
    ).to(device)
    
    H_SS = torch.tensor(data['H_SS_LS'], dtype=torch.complex64, device=device)
    H_CRS = torch.tensor(data['H_CRS_LS'], dtype=torch.complex64, device=device)
    
    with torch.no_grad():
        result = estimator(H_SS, H_CRS)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    cp_len = 144
    
    for idx in range(10):
        ax = axes[idx // 5, idx % 5]
        
        corr_spectrum = result['correlation_spectrum'][idx].cpu().numpy()
        tau_strong = result['tau_strong'][idx].cpu().numpy()
        tau_weak = result['tau_weak'][idx].cpu().numpy()
        
        true_weak = data['Weak_Delay'][idx]
        true_delays = data['Info_Delays'][idx]
        
        # 绘制相关谱
        ax.plot(corr_spectrum, 'b-', lw=0.8, label='Weighted Corr')
        
        # 标记强径检测
        strong_valid = tau_strong[tau_strong >= 0].astype(int)
        for st in strong_valid:
            if st < cp_len:
                ax.axvline(x=st, color='red', linestyle='-', alpha=0.8, lw=2)
        
        # 标记弱径检测
        weak_valid = tau_weak[tau_weak >= 0].astype(int)
        for wt in weak_valid:
            if wt < cp_len:
                ax.axvline(x=wt, color='orange', linestyle='-', alpha=0.8, lw=1.5)
        
        # 标记真实弱径
        ax.axvline(x=true_weak, color='green', linestyle='--', lw=2, label=f'True τ={int(true_weak)}')
        
        # 检测成功?
        if len(weak_valid) > 0:
            min_err = np.min(np.abs(weak_valid - true_weak))
            detected = "OK" if min_err <= 3 else "X"
        else:
            detected = "X"
        
        ax.set_title(f'Sample {idx} [{detected}]', fontsize=10)
        ax.set_xlabel('Delay', fontsize=9)
        ax.set_xlim([0, cp_len])
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)
    
    plt.suptitle(f'Fourier Basis Matching @ SNR={snr_target}dB (Red=Strong, Orange=Weak Est, Green=True Weak)', fontsize=12)
    plt.tight_layout()
    fourier_path = _output_file(f'fourier_matching_snr{snr_target}.png')
    plt.savefig(fourier_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {fourier_path}", flush=True)
    
    # 统计
    detect_count = 0
    for idx in range(10):
        true_weak = data['Weak_Delay'][idx]
        weak_valid = result['tau_weak'][idx].cpu().numpy()
        weak_valid = weak_valid[weak_valid >= 0]
        if len(weak_valid) > 0 and np.min(np.abs(weak_valid - true_weak)) <= 3:
            detect_count += 1
    print(f"弱径检测率 @ {snr_target}dB: {detect_count}/10 = {detect_count*10}%", flush=True)


def evaluate_snr_performance():
    """不同SNR下的性能评估：MSE/NMSE + 弱径检测概率"""
    from channel_estimation import LTE_CE_DataGenerator_Final
    import sys
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}", flush=True)
    
    # SNR测试点 (添加-15dB, -10dB)
    snr_list = [-15, -10, -5, 0, 5, 10, 15, 20, 25, 30]
    n_samples_per_snr = 500
    
    # 创建估计器
    estimator = SICChannelEstimator(
        max_strong_paths=6, 
        max_weak_paths=6,
        energy_threshold_strong=0.1,
        use_bayesian_refiner=True
    ).to(device)
    
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    
    # 存储结果
    results = {
        'snr': [],
        'mse_mean': [], 'mse_std': [],
        'nmse_mean': [], 'nmse_std': [],
        'weak_detect_rate': [],
        'weak_detect_error': []
    }
    
    print(f"\n{'='*70}", flush=True)
    print(f"SNR性能评估 ({n_samples_per_snr} samples/SNR)", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'SNR':>6} | {'MSE':>12} | {'NMSE(dB)':>10} | {'Weak Det%':>10} | {'Tau Err':>10}", flush=True)
    print("-" * 70, flush=True)
    
    for snr in snr_list:
        data = gen.generate_batch(n_samples=n_samples_per_snr, snr_range=(snr, snr+0.1))
        
        H_SS = torch.tensor(data['H_SS_LS'], dtype=torch.complex64, device=device)
        H_CRS = torch.tensor(data['H_CRS_LS'], dtype=torch.complex64, device=device)
        H_GT = data['H_GT']
        weak_delays_true = data['Weak_Delay']
        
        with torch.no_grad():
            result = estimator(H_SS, H_CRS)
        
        H_recon = result['H_recon'].cpu().numpy()
        tau_weak = result['tau_weak'].cpu().numpy()
        
        mse_per_sample = np.mean(np.abs(H_recon - H_GT)**2, axis=(1, 2))
        power_per_sample = np.mean(np.abs(H_GT)**2, axis=(1, 2))
        nmse_per_sample = mse_per_sample / power_per_sample
        
        mse_mean = np.mean(mse_per_sample)
        nmse_mean = 10 * np.log10(np.mean(nmse_per_sample))
        
        detect_count = 0
        detect_errors = []
        
        for i in range(n_samples_per_snr):
            true_weak = weak_delays_true[i]
            est_weak = tau_weak[i][tau_weak[i] >= 0]
            
            if len(est_weak) > 0:
                min_error = np.min(np.abs(est_weak - true_weak))
                if min_error <= 3:
                    detect_count += 1
                    detect_errors.append(min_error)
        
        weak_detect_rate = detect_count / n_samples_per_snr * 100
        weak_error_mean = np.mean(detect_errors) if detect_errors else np.nan
        
        results['snr'].append(snr)
        results['mse_mean'].append(mse_mean)
        results['mse_std'].append(np.std(mse_per_sample))
        results['nmse_mean'].append(nmse_mean)
        results['nmse_std'].append(np.std(10*np.log10(nmse_per_sample)))
        results['weak_detect_rate'].append(weak_detect_rate)
        results['weak_detect_error'].append(weak_error_mean)
        
        print(f"{snr:>5}dB | {mse_mean:>12.4e} | {nmse_mean:>9.2f} | {weak_detect_rate:>9.1f}% | {weak_error_mean:>9.2f}", flush=True)
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    snr_arr = np.array(results['snr'])
    
    ax1 = axes[0]
    ax1.plot(snr_arr, results['nmse_mean'], 'bo-', lw=2, markersize=8)
    ax1.fill_between(snr_arr, 
                     np.array(results['nmse_mean']) - np.array(results['nmse_std']),
                     np.array(results['nmse_mean']) + np.array(results['nmse_std']),
                     alpha=0.2, color='blue')
    ax1.set_xlabel('SNR (dB)', fontsize=12)
    ax1.set_ylabel('NMSE (dB)', fontsize=12)
    ax1.set_title('NMSE vs SNR', fontsize=13)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(snr_arr)
    
    ax2 = axes[1]
    ax2.semilogy(snr_arr, results['mse_mean'], 'ro-', lw=2, markersize=8)
    ax2.set_xlabel('SNR (dB)', fontsize=12)
    ax2.set_ylabel('MSE', fontsize=12)
    ax2.set_title('MSE vs SNR', fontsize=13)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(snr_arr)
    
    ax3 = axes[2]
    ax3.bar(snr_arr, results['weak_detect_rate'], width=3, color='green', alpha=0.7, edgecolor='darkgreen')
    ax3.set_xlabel('SNR (dB)', fontsize=12)
    ax3.set_ylabel('Detection Rate (%)', fontsize=12)
    ax3.set_title('Weak Path Detection Rate vs SNR', fontsize=13)
    ax3.set_ylim([0, 100])
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_xticks(snr_arr)
    
    for i, (x, y) in enumerate(zip(snr_arr, results['weak_detect_rate'])):
        ax3.text(x, y + 2, f'{y:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    perf_path = _output_file('snr_performance.png')
    plt.savefig(perf_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {perf_path}", flush=True)
    
    return results


if __name__ == "__main__":
    # 在每个SNR下生成6子图可视化
    evaluate_all_snr_with_visualization()
