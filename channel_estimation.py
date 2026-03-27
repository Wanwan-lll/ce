import numpy as np

class LTE_CE_DataGenerator_Final:
    def __init__(self, n_rb=100, fft_size=2048, cell_id=0, max_paths=12):
        self.n_rb = n_rb
        self.sc = n_rb * 12
        self.fft_size = fft_size
        self.cp_len = 144
        self.cell_id = cell_id
        self.symbols_per_sf = 14
        self.max_paths = max_paths

    def _generate_single_channel_grid(self):
        """
        重新设计的信道模型:
        - 1条直射径 (LoS): 0dB 参考功率
        - 1条弱径 (目标): -40dB ~ -55dB，需要被检测
        - 2-5条干扰径: -5dB ~ -35dB，构成干扰背景
        """
        # === 1. 直射径 (LoS) ===
        los_delay = 0
        los_power_db = 0  # 参考功率 0dB
        los_amp = np.sqrt(10**(los_power_db / 10))
        los_gain = los_amp * np.exp(1j * np.random.uniform(0, 2*np.pi))
        
        # === 2. 干扰径 (2-5条，功率 > -40dB) ===
        n_interferers = np.random.randint(2, 6)  # 2-5条
        # 时延：避开LoS，分散在CP范围内
        possible_delays = np.arange(5, self.cp_len)
        intf_delays = np.random.choice(possible_delays, n_interferers, replace=False)
        # 功率：-5dB ~ -35dB（比弱径强，但比LoS弱）
        intf_powers_db = np.random.uniform(-35, -5, n_interferers)
        intf_amps = np.sqrt(10**(intf_powers_db / 10))
        intf_gains = intf_amps * np.exp(1j * np.random.uniform(0, 2*np.pi, n_interferers))
        
        # === 3. 弱径 (目标，1条，功率 < -40dB) ===
        # 确保弱径时延与干扰径不重叠
        used_delays = set(intf_delays) | {los_delay}
        available_delays = [d for d in range(3, self.cp_len) if d not in used_delays]
        weak_delay = np.random.choice(available_delays)
        # 功率：-40dB ~ -55dB（最弱）
        weak_power_db = np.random.uniform(-55, -40)
        weak_amp = np.sqrt(10**(weak_power_db / 10))
        weak_gain = weak_amp * np.exp(1j * np.random.uniform(0, 2*np.pi))
        
        # === 4. 合并所有路径 ===
        all_delays = np.concatenate([[los_delay], intf_delays, [weak_delay]])
        all_gains = np.concatenate([[los_gain], intf_gains, [weak_gain]])
        
        # 记录弱径索引（用于评估）
        weak_path_idx = len(all_delays) - 1
        
        # === 5. 计算频域响应 ===
        k_axis = np.arange(self.sc) - self.sc // 2
        phase = np.exp(-1j * 2 * np.pi * all_delays[:, None] * k_axis[None, :] / self.fft_size)
        H_freq_vector = np.sum(all_gains[:, None] * phase, axis=0)
        H_grid = np.tile(H_freq_vector[:, None], (1, self.symbols_per_sf))

        # === 6. Padding 处理 ===
        padded_delays = -1 * np.ones(self.max_paths)
        padded_gains = np.zeros(self.max_paths, dtype=complex)
        
        current_paths = len(all_delays)
        if current_paths <= self.max_paths:
            padded_delays[:current_paths] = all_delays
            padded_gains[:current_paths] = all_gains
        else:
            padded_delays = all_delays[:self.max_paths]
            padded_gains = all_gains[:self.max_paths]

        # 额外信息：标记弱径位置和功率
        weak_info = {
            'weak_delay': weak_delay,
            'weak_power_db': weak_power_db,
            'weak_idx': weak_path_idx,
            'n_interferers': n_interferers
        }

        return H_grid, padded_delays, padded_gains, weak_info

    def get_crs_indices(self, symbol_idx):
        v_shift_base = self.cell_id % 6
        if symbol_idx in [0, 7]:
            v_shift = v_shift_base
        elif symbol_idx in [4, 11]:
            v_shift = (v_shift_base + 3) % 6
        else:
            return None
        indices = np.arange(v_shift, self.sc, 6)
        return indices

    def get_ss_config(self):
        center_sc = self.sc // 2
        block_start = center_sc - 36
        block_end = center_sc + 36
        ss_indices = np.arange(block_start + 5, block_end - 5)
        return ss_indices

    def generate_batch(self, n_samples=1000, snr_range=(0, 30)):
        dataset = {
            'H_GT': [],
            'H_CRS_LS': [],
            'H_SS_LS': [],
            'Info_Delays': [],
            'Info_Gains': [],
            'SNR_Log': [],
            'Weak_Delay': [],      # 弱径时延
            'Weak_Power_dB': [],   # 弱径功率
            'N_Interferers': []    # 干扰径数量
        }
        
        crs_time_indices = [0, 4, 7, 11]
        ss_sc_indices = self.get_ss_config()
        
        for _ in range(n_samples):
            H_gt, delays, gains, weak_info = self._generate_single_channel_grid()
            
            current_snr = np.random.uniform(snr_range[0], snr_range[1])
            sigma_n = np.sqrt(10**(-current_snr / 10) / 2)
            noise = sigma_n * (np.random.randn(*H_gt.shape) + 1j * np.random.randn(*H_gt.shape))
            Y = H_gt + noise
            
            crs_sample = []
            for l in crs_time_indices:
                freq_idx = self.get_crs_indices(l)
                crs_sample.append(Y[freq_idx, l])
            
            h_sss = Y[ss_sc_indices, 5]
            h_pss = Y[ss_sc_indices, 6]
            
            dataset['H_GT'].append(H_gt)
            dataset['H_CRS_LS'].append(np.stack(crs_sample, axis=1))
            dataset['H_SS_LS'].append(np.stack([h_sss, h_pss], axis=1))
            dataset['Info_Delays'].append(delays)
            dataset['Info_Gains'].append(gains)
            dataset['SNR_Log'].append(current_snr)
            dataset['Weak_Delay'].append(weak_info['weak_delay'])
            dataset['Weak_Power_dB'].append(weak_info['weak_power_db'])
            dataset['N_Interferers'].append(weak_info['n_interferers'])

        for key in dataset:
            dataset[key] = np.array(dataset[key])
            
        return dataset


# --- 使用示例 ---
if __name__ == "__main__":
    gen = LTE_CE_DataGenerator_Final(cell_id=0, max_paths=12)
    data_dict = gen.generate_batch(n_samples=5000, snr_range=(-10, 20))

    print(f"H_GT 维度: {data_dict['H_GT'].shape}")
    print(f"H_CRS_LS 维度: {data_dict['H_CRS_LS'].shape}")
    print(f"Info_Delays 示例:\n{data_dict['Info_Delays'][:3]}")
    print(f"SNR 范围: [{data_dict['SNR_Log'].min():.2f}, {data_dict['SNR_Log'].max():.2f}] dB")
    print(f"\n=== 信道模型统计 ===")
    print(f"弱径功率范围: [{data_dict['Weak_Power_dB'].min():.1f}, {data_dict['Weak_Power_dB'].max():.1f}] dB")
    print(f"干扰径数量: {data_dict['N_Interferers'].min()}-{data_dict['N_Interferers'].max()} 条")