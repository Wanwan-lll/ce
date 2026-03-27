## Foundation

考虑一个基于 OFDM 的下行链路系统。假设信道在频域表现为频率选择性衰落，理想情况下，其第 $k$ 个子载波的频率响应 $H[k]$ 可建模为有限个多径分量的叠加：

$$H[k] = \sum_{l=1}^{L_{path}} \alpha_l e^{-j 2\pi k \Delta f \tau_l}$$

其中，$\alpha_l$ 和 $\tau_l$ 分别表示第 $l$ 条路径的复振幅和时延，$L_{path}$ 为多径总数。

在**真实**情况下：考虑多径衰落信道模型，频域响应 $H[k]$ 可表示为 $K$ 条路径的叠加：

$$H[k] = \sum_{i=1}^{K} \alpha_i e^{-j 2\pi k \Delta f \tau_i} \cdot e^{j \phi_{doppler}(k)} + n[k]$$

其中 $\alpha_i$ 为复增益，$\tau_i$ 为时延，$k$ 为子载波索引。我们的目标是从含噪观测 $\mathbf{y}$ 中联合估计参数集 $\Theta = \{ (\alpha_i, \tau_i) \}_{i=1}^K$ 及多普勒频偏 $f_{off}$。

我们的目标是利用稀疏导频观测，估计稀疏参数集 $\{\alpha_l, \tau_l,f_{off}\}_{l=1}^{L_{path}}$，遵循**“时域定位支持集，频域联合解幅度”**的两步法架构。

------

### 第一阶段：时域支持集检测 原本的传统方法
我们只是有这个理论，不按照传统方法来做

**物理动机**：利用 PSS/SSS 信号具有的恒包络零自相关特性，在低信噪比下实现对多径时延的鲁棒检测。

##### 1.1 观测模型

仅考虑同步信号（SS）支路。设 $\mathcal{K}_{SS}$ 为 SS 信号占用的子载波索引集合，$\mathbf{y}_{SS} \in \mathbb{C}^{|\mathcal{K}_{SS}| \times 1}$ 为接收到的频域观测向量，$\mathbf{S}_{SS} = \text{diag}(s_1, \dots, s_{|\mathcal{K}_{SS}|})$ 为已知的发送导频对角阵。接收模型为：

$$\mathbf{y}_{SS} = \mathbf{S}_{SS} \mathbf{h}_{SS, freq} + \mathbf{n}_{SS}$$

##### 1.2 粗时域冲激响应估计

首先进行最小二乘去导频，得到频域信道估计：

$$\hat{\mathbf{h}}_{SS, freq}^{LS} = \mathbf{S}_{SS}^{-1} \mathbf{y}_{SS}$$

接着，利用共轭转置傅里叶变换矩阵 $\mathbf{F}_{SS}^H$ 将其变换至时域，得到时域冲激响应的粗略估计向量 $\mathbf{h}_{proxy}$：

$$\mathbf{h}_{proxy} = \mathbf{F}_{SS}^H \hat{\mathbf{h}}_{SS, freq}^{LS} = \mathbf{F}_{SS}^H \mathbf{S}_{SS}^{-1} \mathbf{y}_{SS}$$

其中 $\mathbf{F}_{SS} \in \mathbb{C}^{|\mathcal{K}_{SS}| \times N_{FFT}}$ 为截断的 DFT 矩阵。

##### 1.3 稀疏支持集提取 

计算能量延迟谱（Power Delay Profile, PDP）：

$$P(\tau) = |h_{proxy}(\tau)|^2, \quad \tau \in [0, T_{CP}]$$

定义多径时延的**支持集（Support Set）** $\Lambda$。通过峰值搜索或CFAR阈值 $\eta$ 筛选显著路径：

$$\Lambda = \{ \hat{\tau}_1, \hat{\tau}_2, \dots, \hat{\tau}_K \} = \{ \tau \mid P(\tau) > \eta \cdot \max_{\tau} P(\tau) \}$$

至此，我们完成了对物理信道稀疏结构 $\Lambda$ 的锁定。

------

### 第二阶段：缩减字典构建与联合幅度求解 

**物理动机**：利用 CRS 的宽带特性（抗频率选择性衰落）和 SS 的中心频带高信噪比特性（抗干扰），在已知位置 $\Lambda$ 的基础上，构建超定方程组精确求解幅度。

##### 2.1 全局字典定义 

定义全尺寸字典矩阵 $\mathbf{\Phi} \in \mathbb{C}^{N_{sub} \times N_{time}}$ 为 DFT 矩阵的部分行。针对双支路，分别定义：

- **CRS 字典** $\mathbf{\Phi}_{CRS}$：包含对应 CRS 子载波索引的傅里叶基向量。
- **SS 字典** $\mathbf{\Phi}_{SS}$：包含对应 SS 子载波索引的傅里叶基向量。

$$\mathbf{\Phi}_{branch} = [ \mathbf{\phi}(\tau_0), \mathbf{\phi}(\tau_1), \dots, \mathbf{\phi}(\tau_{L-1}) ]$$

其中列向量 $\mathbf{\phi}(\tau) = [1, e^{-j2\pi \Delta f \tau}, \dots]^T$。

##### 2.2 字典剪枝

利用第一阶段获得的 $\Lambda$，对全局字典进行列剪枝，仅保留 $\tau \in \Lambda$ 对应的 $K$ 列。构建**缩减字典**：

$$\mathbf{\Phi}_{CRS, \Lambda} = \mathbf{\Phi}_{CRS}[:, \Lambda] \in \mathbb{C}^{N_{CRS} \times K}$$

$$\mathbf{\Phi}_{SS, \Lambda} = \mathbf{\Phi}_{SS}[:, \Lambda] \in \mathbb{C}^{N_{SS} \times K}$$

此时，未知数维度从时域长度 $L$（如 144）急剧降低至路径数 $K$（如 6）。

##### 2.3 加权最小二乘联合优化

**目标**：求解非零路径的复振幅向量 $\mathbf{h}_{\Lambda} = [\alpha_1, \alpha_2, \dots, \alpha_K]^T$。

**融合方程组**：

我们将 CRS 和 PSS 两个支路的观测方程**堆叠（Stacking）\**起来，并引入你的\**干扰置信度 $\mathbf{W}_{SS}$**。

$$\begin{bmatrix} \mathbf{y}_{CRS}^{LS} \\ \sqrt{\lambda} \mathbf{W}_{SS}^{1/2} \mathbf{y}_{SS}^{LS} \end{bmatrix} \approx \begin{bmatrix} \mathbf{\Phi}_{CRS, \Lambda} \\ \sqrt{\lambda} \mathbf{W}_{SS}^{1/2} \mathbf{\Phi}_{SS, \Lambda} \end{bmatrix} \mathbf{h}_{\Lambda}$$

简记为：

$$\tilde{\mathbf{y}} = \tilde{\mathbf{\Phi}} \mathbf{h}_{\Lambda} + \mathbf{n}$$

##### 2.4 闭式解推导

令目标函数关于 $\mathbf{h}_{\Lambda}$ 的共轭梯度为零，得到法方程（Normal Equations）：

$$\left( \mathbf{\Phi}_{CRS, \Lambda}^H \mathbf{\Phi}_{CRS, \Lambda} + \lambda \mathbf{\Phi}_{SS, \Lambda}^H \mathbf{W}_{SS} \mathbf{\Phi}_{SS, \Lambda} \right) \hat{\mathbf{h}}_{\Lambda} = \mathbf{\Phi}_{CRS, \Lambda}^H \mathbf{y}_{CRS}^{LS} + \lambda \mathbf{\Phi}_{SS, \Lambda}^H \mathbf{W}_{SS} \mathbf{y}_{SS}^{LS}$$

由此得到幅度的最优估计值：

$$\hat{\mathbf{h}}_{\Lambda} = \mathbf{A}_{joint}^{-1} \mathbf{p}_{joint}$$

其中：

- **联合自相关矩阵 (Condensation Matrix)**: **频域采样模式在时域的“互相关/混叠矩阵” **$\mathbf{A}_{joint} = \mathbf{\Phi}_{CRS, \Lambda}^H \mathbf{\Phi}_{CRS, \Lambda} + \lambda \mathbf{\Phi}_{SS, \Lambda}^H \mathbf{W}_{SS} \mathbf{\Phi}_{SS, \Lambda} \in \mathbb{C}^{K \times K}$
- **联合投影向量 (Projection Vector)** **时域的“粗观测向量”**: $\mathbf{p}_{joint} = \mathbf{\Phi}_{CRS, \Lambda}^H \mathbf{y}_{CRS}^{LS} + \lambda \mathbf{\Phi}_{SS, \Lambda}^H \mathbf{W}_{SS} \mathbf{y}_{SS}^{LS} \in \mathbb{C}^{K \times 1}$

**$\mathbf{h} = \mathbf{A}^{-1} \mathbf{p}$ 就是在解这个由采样引起的混叠方程。**

------

## Method - 我们自己的method

不同于依赖 IDFT 进行粗检测或依赖 SVD（如 MUSIC/ESPRIT）进行超分辨的传统方法，我们引入 **Fourier-Kolmogorov-Arnold Network (Fourier-KAN)** 作为“神经谱估计器”。相比于现有基线算法，本方法具有以下三个本质优势：

**a) 极佳的物理可解释性 (Physics-Informed)**

- **激活函数的物理意义**：没有使用通常的 ReLU/Sigmoid，而是设计了 `Fourier-KAN`，其激活函数被显式设计为复指数核，它具有十分严谨的物理映射关系。
- **流形约束**：你论证了 Fourier-KAN 的输出矩阵 $Z$ 张成的空间与真实信号的阵列流形 $\mathcal{M}$ 等价 ($Span(Z)=Span(A)$) 。这意味着网络不是在“瞎猜”，而是在黎曼流形上进行搜索 。

**b) 低信噪比下的“子空间交换”**

- SVD 是基于能量（特征值大小）来区分信号和噪声的 。在低信噪比（如 -55dB）下，弱信号的特征值会被淹没在噪声中，导致 SVD 把信号误判为噪声（Subspace Swap） 。
-  Fourier-KAN 方法是基于**结构（Structure）而非能量（Energy）**的 。只要信号符合 Vandermonde 结构（即具有相干性），哪怕能量很小，网络也能通过共振（Resonance）将其锁定 。\

**c) 解决了网格失配问题**

- 传统的 IDFT 方法受限于采样率 $T_s$，存在栅栏效应，无法精确估计非整数时延 。你利用频域导向矢量的旋转不变性，将时延估计转化为连续相位的求解，理论上突破了网格限制，实现了超分辨率 。

具体来说，我们依然遵循着先做时延，再找α

### 1. 时延估计

我们的目的一定是找到最精确的多径时延的**支持集（Support Set）** $\Lambda$，以支持后续方程简化计算，这个时延支撑集永远是我们的核心/

#### 1.1 理论分析

在常规的时域信道估计中，我们将接收到的频域导频 $\mathbf{Y}$ 做 IDFT 变换到时域。

设信道真实的冲激响应为：

$$h(t) = \sum_{k=1}^{K} \alpha_k \delta(t - \tau_k)$$

**1.1.1  离散化与网格失配 (Discretization and Basis Mismatch)**

系统采样率为 $F_s = 1/T_s$。IDFT 操作本质上是在离散的时间网格 $t_n = n T_s$ 上对信号进行观测。

然而，真实的多径时延 $\tau_k$ 是连续物理量，通常不落在整数采样点上：

$$\tau_k = (n_k + \Delta_k) T_s, \quad \text{where } n_k \in \mathbb{Z}, \ \Delta_k \in [-0.5, 0.5]$$

这里 $\Delta_k$ 称为**非网格偏差 (Off-Grid Offset)**。

**1.1.2 能量泄漏与精度壁垒 (Spectral Leakage)**

当我们强行用离散基向量（IDFT列向量）去表示非网格时延 $\tau_k$ 时，会发生吉布斯现象（Gibbs Phenomenon）。

观测到的时域抽头 $\hat{h}[n]$ 不再是一个完美的狄拉克函数，而是一个 $Sinc$ 函数：

$$\hat{h}[n] \approx \alpha_k \cdot \text{sinc}(n - n_k - \Delta_k)$$

- **峰值位置偏移**：由于 $\text{sinc}$ 函数的主瓣宽度限制，简单的峰值搜索（Peak Picking）只能找到整数索引 $n_k$。

- **误差下界**：即使没有噪声，时域方法的估计误差也被限制在采样间隔的一半：

  $$| \hat{\tau}_{time} - \tau_{true} | \le \frac{T_s}{2}$$

  对于 LTE/5G 系统，$T_s \approx 32.5 \text{ns}$。这意味着我们无法分辨 10ns 差别的路径，也无法检测出微小的多普勒累积。

为了突破 $T_s$ 的限制，我们将视角转换回频域。利用傅里叶变换的时移性质：

$$h(t - \tau) \xrightarrow{\mathcal{F}} H(f) e^{-j 2\pi f \tau}$$

**1.1.3 频域导向矢量 (Frequency Steering Vector)**

在第 $m$ 个子载波（频率 $f_m = m \Delta f$）上，第 $k$ 条路径的响应为：

$$H_k[m] = \alpha_k e^{-j 2\pi (m \Delta f) \tau_k}$$

我们将整个频带的观测向量表示为：

$$\mathbf{y} = \sum_{k=1}^{K} \alpha_k \mathbf{a}(\tau_k) + \mathbf{n}$$

其中 $\mathbf{a}(\tau_k)$ 是**频域导向矢量**：

$$\mathbf{a}(\tau_k) = \left[ 1, \ e^{-j 2\pi \Delta f \tau_k}, \ \dots, \ e^{-j 2\pi (M-1) \Delta f \tau_k} \right]^T$$​

与时域离散的 $\delta[n-n_k]$ 函数不同，$\mathbf{a}(\tau_k)$ 中的 $\tau_k$ 出现在**复指数的相位**中。由于复指数函数 $e^{j\theta}$ 在复平面上是处处可微且光滑的，因此 $\mathbf{a}(\tau_k)$ 对 $\tau_k$ 的依赖是**连续的**。

**1.1.4 旋转不变性与连续流形 (Rotational Invariance on Continuous Manifold)**

这里的核心数学突破在于：**$\tau_k$ 出现在复指数的相位中，它是一个连续实数变量 $\tau_k \in \mathbb{R}$。**

为了从叠加信号 $\mathbf{y} = \sum \alpha_k \mathbf{a}(\tau_k) + \mathbf{n}$ 中解算出 $\tau_k$，我们利用导向矢量的**旋转不变性（Rotational Invariance Property, RIP）**。

定义两个选择矩阵（Selection Matrices）：

- $\mathbf{J}_1 = [\mathbf{I}_{M-1} \mid \mathbf{0}]$ （选择前 $M-1$ 个子载波）
- $\mathbf{J}_2 = [\mathbf{0} \mid \mathbf{I}_{M-1}]$ （选择后 $M-1$ 个子载波）

考察 $\mathbf{a}(\tau_k)$ 在这两个子空间中的投影：

- 前子阵：$\mathbf{a}_1(\tau_k) = \mathbf{J}_1 \mathbf{a}(\tau_k) = [1, e^{-j\theta_k}, \dots, e^{-j(M-2)\theta_k}]^T$
- 后子阵：$\mathbf{a}_2(\tau_k) = \mathbf{J}_2 \mathbf{a}(\tau_k) = [e^{-j\theta_k}, e^{-j2\theta_k}, \dots, e^{-j(M-1)\theta_k}]^T$

其中相移因子 $\theta_k = 2\pi \Delta f \tau_k$。

我们发现一个严格的代数恒等式：

$$\mathbf{a}_2(\tau_k) = \mathbf{a}_1(\tau_k) \cdot \underbrace{e^{-j 2\pi \Delta f \tau_k}}_{\phi_k}$$

或者写成算子形式：

$$\mathbf{J}_2 \mathbf{a}(\tau_k) = \mathbf{J}_1 \mathbf{a}(\tau_k) \cdot \phi(\tau_k)$$

- 传统的时域方法依赖于 $y[n] = y[n-1]$ 这种**整数索引平移**，这在非整数时延下不成立（会发生插值误差），在时域 IDFT 方法中，基向量集合是有限且离散的：$$\mathcal{A}_{time} = \{ \mathbf{a}(0), \mathbf{a}(T_s), \mathbf{a}(2T_s), \dots \}$$。
- 而上述频域的旋转关系 $\phi(\tau_k)$，对于**任意非整数、任意微小**的 $\tau_k$ **恒成立且精确**，所有可能的导向矢量构成了一个光滑的**一维流形 (1D Manifold)**：$$\mathcal{M} = \{ \mathbf{a}(\tau) \mid \tau \in \mathbb{R} \} \subset \mathbb{C}^M$$。
- 只要我们能求解出旋转因子 $\phi_k$，我们就能通过解析公式 $\tau_k = \frac{-\arg(\phi_k)}{2\pi \Delta f}$​ 反推时延，其精度仅受限于信噪比，理论上没有“网格限制”。

##### 传统的ESPRIT方法

经典 ESPRIT 的核心思想是将观测数据映射到**信号子空间 (Signal Subspace)**，利用子空间的几何性质求解参数。其标准流程如下：

1. **协方差矩阵构建**：

   利用观测信号向量 $\mathbf{y}$ 构建样本协方差矩阵：

   $$\hat{\mathbf{R}}_{yy} = \frac{1}{L} \sum_{l=1}^{L} \mathbf{y}_l \mathbf{y}_l^H$$

2. **特征分解 (SVD)**：

   对 $\hat{\mathbf{R}}_{yy}$ 进行特征值分解 (EVD) 或奇异值分解 (SVD)：

   $$\hat{\mathbf{R}}_{yy} = \mathbf{U} \mathbf{\Lambda} \mathbf{U}^H = \left[ \mathbf{U}_s \mid \mathbf{U}_n \right] \begin{bmatrix} \mathbf{\Lambda}_s & \mathbf{0} \\ \mathbf{0} & \mathbf{\Lambda}_n \end{bmatrix} \left[ \mathbf{U}_s \mid \mathbf{U}_n \right]^H$$

   其中，$\mathbf{U}_s \in \mathbb{C}^{M \times K}$ 是对应前 $K$ 个最大特征值的特征向量矩阵，张成了**信号子空间**；$\mathbf{U}_n$ 张成了**噪声子空间**。

3. **旋转不变性方程**：

   在理想无噪条件下，信号子空间 $\text{Span}(\mathbf{U}_s)$ 与真实导向矢量空间 $\text{Span}(\mathbf{A})$ 是相同的（即 $\text{Span}(\mathbf{U}_s) = \text{Span}(\mathbf{A})$）。因此，必然存在一个非奇异变换矩阵 $\mathbf{T}$ 使得 $\mathbf{U}_s = \mathbf{A}\mathbf{T}$。

   根据 1.1.4 节推导的 $\mathbf{J}_2 \mathbf{A} = \mathbf{J}_1 \mathbf{A} \mathbf{\Phi}$，我们可以得到关于 $\mathbf{U}_s$ 的旋转方程：

   $$\mathbf{J}_1 \mathbf{U}_s \mathbf{\Psi} \approx \mathbf{J}_2 \mathbf{U}_s$$

   其中 $\mathbf{\Psi} = \mathbf{T}^{-1} \mathbf{\Phi} \mathbf{T}$ 包含了时延信息。通过最小二乘法 (TLS/LS) 求解此方程得到 $\mathbf{\Psi}$，进而通过特征值分解得到 $\tau_k$​。

-----

#### 1.2 FourierKAN

##### 1.2.1 Fourier-KAN 的物理构造原理

Fourier-KAN 的激活函数被设计为**复指数核（Complex Exponential Kernel）**，将其作为**“非线性神经网络物理信号子空间基矩阵生成器”**。

**定义：Fourier 激活层**

网络的第 $l$ 层第 $i$ 个神经元的激活函数 $\phi_{l,i}$ 定义为：

$$\phi(x) = \sum_{k=1}^{G} \left( w_{k}^{cos} \cos(\omega_k x + \theta_k) + j \cdot w_{k}^{sin} \sin(\omega_k x + \theta_k) \right) \approx \beta \cdot e^{-j(\omega x + \varphi)}$$

其中 $\omega$ 是可学习的频率参数。

**输出矩阵 $Z$ 的生成**：

我们将输入设为频域索引向量 $\mathbf{x} = [0, 1, \dots, M-1]^T$。经过 Fourier-KAN 处理后，网络的输出矩阵 $\mathbf{Z} \in \mathbb{C}^{M \times K}$ 的每一列 $\mathbf{z}_k$ 自然具备了 Vandermonde 结构：

$$\mathbf{z}_k \approx [1, e^{-j\omega_k}, e^{-j2\omega_k}, \dots]^T$$

 **物理本质**：这是一个**自适应带通滤波器组**。
 在训练过程中，梯度下降算法驱动参数 $\omega_k$ 在频率轴上滑动。当 $\omega_k$ 与真实信道的多径频率 $2\pi\Delta f \tau_{true}$ **共振（Resonate）**时，Loss 达到最小。此时，神经元“锁定”了该路径。

------

##### 1.2.2 子空间等价性证明

我们需要证明：尽管 $\mathbf{Z}$ 是通过非线性优化得到的，但它张成的空间与真实信号空间、以及（高信噪比下的）SVD 信号子空间是**等价**的。

**命题**：在理想无噪或高信噪比条件下，以下三个空间相等：

$$\text{Span}(\mathbf{U}_s) = \text{Span}(\mathbf{A}) = \text{Span}(\mathbf{Z})$$

**证明过程**：

1. **真实信号空间 $\text{Span}(\mathbf{A})$**：

   由真实导向矢量 $\mathbf{A} = [\mathbf{a}(\tau_1), \dots, \mathbf{a}(\tau_K)]$ 张成。这是我们试图恢复的目标真值。

2. **SVD 子空间 $\text{Span}(\mathbf{U}_s)$**：

   传统 ESPRIT构建频域相关矩阵 $\mathbf{R} = E[\mathbf{y} \mathbf{y}^H]$, 对协方差矩阵做 SVD：$\mathbf{R} = \mathbf{U}_s \mathbf{\Lambda}_s \mathbf{U}_s^H + \sigma^2 \mathbf{I}$。

   根据子空间理论，$\mathbf{U}_s$ 的列向量是 $\mathbf{A}$ 的列向量的**线性组合**。即存在满秩矩阵 $\mathbf{T}_{svd}$ 使得：

   $$\mathbf{U}_s = \mathbf{A} \mathbf{T}_{svd}$$

   因此，$\text{Span}(\mathbf{U}_s) = \text{Span}(\mathbf{A})$。

   *缺陷*：在低信噪比下，噪声特征值可能大于信号特征值，导致 $\mathbf{U}_s$ 混入噪声向量，等价性被破坏。

3. **Fourier-KAN 子空间 $\text{Span}(\mathbf{Z})$**：

   我们定义的 **$\mathbf{Z}$ 是非线性神经网络生成的物理基矩阵**。

   - **结构约束**：由于 Fourier-KAN 的激活函数限制，$\mathbf{Z}$ 的每一列 $\mathbf{z}_k$ 必定属于阵列流形 $\mathcal{A}$。即 $\mathbf{z}_k \in \text{Span}(\mathbf{A})$。这保证了 $\text{Span}(\mathbf{Z}) \subseteq \text{Span}(\mathbf{A})$。
   - **能量覆盖**：Loss 函数 $\min \|\mathbf{y} - \mathbf{Z}\boldsymbol{\alpha}\|^2$ 迫使 $\mathbf{Z}$ 解释观测数据中的主要能量。为了最小化残差，$\mathbf{Z}$ 必须包含所有真实的信号分量。因此 $\text{Span}(\mathbf{A}) \subseteq \text{Span}(\mathbf{Z})$。

   **结论**：$\text{Span}(\mathbf{Z}) = \text{Span}(\mathbf{A})$。

- $\mathbf{U}_s$ 是基于**能量**的基底。
- $\mathbf{Z}$ 是基于**结构**的基底。
- 对于弱信号，SVD 会因为能量小而将其丢弃（归入噪声空间），导致 $\text{Span}(\mathbf{U}_s) \neq \text{Span}(\mathbf{A})$。
- 但 Fourier-KAN 强迫输出必须是波动结构，噪声无法通过 Vandermonde 检验，因此 $\mathbf{Z}$ 依然能顽强地捕获弱信号，保持 $\text{Span}(\mathbf{Z}) = \text{Span}(\mathbf{A})$ 的成立。

------

##### 1.2.3 傅里叶KAN：基于 $\mathbf{Z}$ 的旋转不变性求解

既然证明了 $\text{Span}(\mathbf{Z})$ 就是真正的信号子空间，我们可以直接将 ESPRIT 的核心机制移植到 $\mathbf{Z}$ 上。

由于 $\text{Span}(\mathbf{Z}) = \text{Span}(\mathbf{A})$，必然存在一个非奇异变换矩阵 $\mathbf{T}$，使得：

$$\mathbf{Z} = \mathbf{A} \mathbf{T}$$

利用真实导向矢量 $\mathbf{A}$ 的旋转不变性：

$$\mathbf{J}_1 \mathbf{A} \mathbf{\Phi} = \mathbf{J}_2 \mathbf{A}$$

其中 $\mathbf{\Phi} = \text{diag}(e^{-j2\pi \Delta f \tau_k})$ 是包含待求时延的对角阵。

将 $\mathbf{A} = \mathbf{Z} \mathbf{T}^{-1}$ 代入上式：

$$\mathbf{J}_1 \mathbf{Z} \mathbf{T}^{-1} \mathbf{\Phi} = \mathbf{J}_2 \mathbf{Z} \mathbf{T}^{-1}$$

右乘 $\mathbf{T}$：

$$\mathbf{J}_1 \mathbf{Z} (\mathbf{T}^{-1} \mathbf{\Phi} \mathbf{T}) = \mathbf{J}_2 \mathbf{Z}$$

定义 **旋转算子 $\mathbf{\Psi} \triangleq \mathbf{T}^{-1} \mathbf{\Phi} \mathbf{T}$**：

$$\mathbf{J}_1 \mathbf{Z} \mathbf{\Psi} = \mathbf{J}_2 \mathbf{Z}$$

**求解步骤**：

1. **最小二乘求解 $\mathbf{\Psi}$**：利用 Fourier-KAN 输出的 $\mathbf{Z}$，计算 $\mathbf{\Psi} = (\mathbf{J}_1 \mathbf{Z})^\dagger (\mathbf{J}_2 \mathbf{Z})$。

2. **特征值分解**：对 $\mathbf{\Psi}$ 进行特征分解，**$\mathbf{\Psi}$ 的特征值正是我们要找的旋转因子 $\phi_k$**

   $$\mathbf{\Psi} = \mathbf{T}^{-1} \mathbf{\Phi} \mathbf{T} \implies \text{eig}(\mathbf{\Psi}) = \text{eig}(\mathbf{\Phi})$$

3. **参数反演**：$$\hat{\tau}_k = \frac{-\arg(\lambda_k)}{2\pi \Delta f}$$​


##### 1.2.5 Loss函数的设计

Loss 函数目标非常明确：**强迫神经网络生成的子空间 $\mathbf{Z}(\boldsymbol{\omega})$ 完美地“包裹”住观测信号 $\mathbf{y}$，同时保持基底的物理健康性（正交性、唯一性）。**

我们采用多任务联合优化策略，总 Loss 定义如下：

$$\mathcal{L}_{total} = \mathcal{L}_{proj} + \lambda_1 \mathcal{L}_{orth} + \lambda_2 \mathcal{L}_{freq}$$

下面详细拆解每一项的数学定义和物理动机。

1. 核心项：投影重构损失 ($\mathcal{L}_{proj}$ - Projection Reconstruction Loss)

这是最关键的一项。也就是你之前提到的“物理残差”。

为了让网络专注于寻找正确的**位置 ($\tau/\omega$)** 而不被**幅度 ($\alpha$)** 的波动干扰，我们采用了 **Variable Projection (VarPro)** 的思想，将 $\alpha$ 解析消去。

$$\mathcal{L}_{proj} = \left\| \left( \mathbf{I} - \mathbf{P}_{\mathbf{Z}} \right) \mathbf{y} \right\|_F^2$$

其中 $\mathbf{P}_{\mathbf{Z}}$ 是向 Fourier-KAN 生成的子空间 $\mathbf{Z}$ 的正交投影算子：

$$\mathbf{P}_{\mathbf{Z}} = \mathbf{Z} (\mathbf{Z}^H \mathbf{Z})^{-1} \mathbf{Z}^H$$

- **物理含义**：

  这项 Loss 衡量的是观测信号 $\mathbf{y}$ 到由 $\boldsymbol{\omega}$ 张成的流形平面的**垂直距离**。

  - 网络不需要去猜 $\alpha$ 是多少。网络只需要调整 $\boldsymbol{\omega}$，使得生成的子空间 $\mathbf{Z}$ 尽可能地贴近 $\mathbf{y}$。
  - 一旦 $\mathbf{Z}$ 和 $\mathbf{y}$ 共面（即 $\mathbf{y}$ 可以被 $\mathbf{Z}$ 线性表示），该 Loss 降为 0。

  对于强噪声环境，$\mathbf{y} = \mathbf{y}_{signal} + \mathbf{n}$。

  $\mathcal{L}_{proj}$ 会自动寻找能量最大的结构方向。由于噪声 $\mathbf{n}$ 向任意 $\mathbf{Z}$ 投影的能量都很小（非相干），而弱信号 $\mathbf{y}_{weak}$ 向正确的 $\mathbf{Z}_{true}$ 投影能量是完全保留的。

  **这实际上在参数化的最大似然估计器上最大化输出信噪比 (SNR Maximization)。**

 2. 约束项：近似正交损失 ($\mathcal{L}_{orth}$ - Soft Orthogonality Loss)

Fourier-KAN 可能会发生**“模式坍塌 (Mode Collapse)”**，即两个神经元学习到了同一个频率 $\omega_1 \approx \omega_2$，导致矩阵 $\mathbf{Z}$ 秩亏（Rank Deficient），求逆会爆炸。

我们需要强迫基向量之间互不相关。

$$\mathcal{L}_{orth} = \left\| \mathbf{Z}^H \mathbf{Z} - \mathbf{I} \right\|_F^2$$


- **物理含义**：

  这强迫 Fourier-KAN 找到的各个多径分量在频域是**可区分的（Distinct）**。

  - 它产生了一种**“排斥力”**：如果两个神经元靠得太近，它们的内积 $\mathbf{z}_i^H \mathbf{z}_j$ 会接近 1（而不是 0），Loss 会变大，从而把它们推开。
  - 这对于**超分辨率**至关重要，它防止了多径合并，迫使网络去挖掘那些细微差别的路径。

 3. 边界项：物理范围约束 ($\mathcal{L}_{freq}$ - Physical Boundary Loss)

真实的物理时延 $\tau$ 必须在 CP (Cyclic Prefix) 长度范围内 $[0, T_{cp}]$。如果网络预测出负时延或超长时延，都是非物理的。

$$\mathcal{L}_{freq} = \sum_{k=1}^K \left( \text{ReLU}(-\omega_k) + \text{ReLU}(\omega_k - \omega_{max}) \right)$$

其中 $\omega_{max} = 2\pi \Delta f T_{cp}$。


-----

#### 1.3 引入FourierKAN的优势

用 Fourier-KAN 替代 SVD，本质上是用一个参数化的流形逼近 (Parametric Manifold Approximation) 替代了非参数化的低秩逼近 (Non-parametric Low-Rank Approximation)。

##### 1.3.1 优化目标
-  数学空间与核心基底 (Mathematical Space & Basis)

  - **传统 SVD：欧几里得空间的线性逼近**
  
  SVD 方法旨在寻找观测矩阵 $\mathbf{Y}$ 的最佳低秩逼近。数学上，这等价于在欧几里得空间 $\mathbb{C}^N$ 中寻找一个 $K$ 维线性子空间 $\mathcal{S}_{lin}$，使得 $\mathbf{Y}$ 到该子空间的投影误差最小（Eckart-Young-Mirsky 定理）：
  
  $$\min_{\mathbf{U}_s} \| \mathbf{Y} - \mathbf{U}_s \mathbf{U}_s^H \mathbf{Y} \|_F^2, \quad \text{s.t. } \mathbf{U}_s^H \mathbf{U}_s = \mathbf{I}$$
  
  **核心基底**：**特征向量 (Eigenvectors)** $\mathbf{u}_k$。

  缺陷**：$\mathbf{U}_s$ 的列向量是真实导向矢量 $\mathbf{a}(\tau)$ 的**线性混合**。$\mathbf{u}_k$ 仅仅代表能量最大的方向，没有任何物理含义，也不受 Vandermonde 结构约束。

  - **Fourier-KAN：黎曼流形的几何约束**

  Fourier-KAN 不在整个线性空间中搜索，而是被严格限制在**阵列流形 (Array Manifold)** $\mathcal{M}$ 上：

  $$\mathcal{M} = \{ \mathbf{a}(\tau) \in \mathbb{C}^N \mid \mathbf{a}(\tau)[n] = e^{-j 2\pi n \Delta f \tau}, \tau \in \mathbb{R} \}$$

  这是一个嵌入在 $\mathbb{C}^N$ 中的一维非线性光滑曲线（黎曼流形）。Fourier-KAN 的优化问题是：

  $$\min_{\boldsymbol{\omega}, \boldsymbol{\alpha}} \| \mathbf{y} - \sum_{k=1}^K \alpha_k \mathbf{a}(\tau(\omega_k)) \|^2, \quad \text{s.t. } \mathbf{a}(\cdot) \in \mathcal{M}$$
  
  **核心基底**：**自适应导向矢量 (Adaptive Steering Vectors)** $\mathbf{z}_k$。
  
  优势：$\mathbf{Z}$ 的每一列都强制满足 $e^{-j\omega n}$​ 的物理结构。网络直接在流形曲线上滑动搜索，而非在空间中盲目切割。

##### 1.3.2 抗噪声

- SVD 本质上是一个**能量鉴别器**。它根据特征值 $\lambda_i$ 的大小来划分信号与噪声。

$$\mathbf{R} \approx \sum_{i=1}^K \lambda_i \mathbf{u}_i \mathbf{u}_i^H + \sum_{i=K+1}^N \sigma^2 \mathbf{u}_i \mathbf{u}_i^H$$

**判决逻辑**：$\lambda > \sigma^2$ 的是信号，$\lambda \approx \sigma^2$ 的是噪声。

**弱信号命运**：对于 -55dB 信号，其特征值 $\lambda_{weak} \ll \sigma^2$。SVD 算法会将其特征向量 $\mathbf{u}_{weak}$ 判定为噪声子空间的一部分并丢弃。这就是著名的 **子空间交换 (Subspace Swap)** 现象。



- Fourier-KAN 是一个**结构鉴别器**。它不关心能量大小，只关心数据是否符合 Vandermonde 结构。其 Loss 函数实际上在执行**相干累积 (Coherent Integration)**：

$$\mathcal{L}(\omega) \propto \left| \sum_{n=0}^{N-1} y[n] \cdot e^{j \omega n} \right|^2$$

**信号项**：当 $\omega \approx \omega_{true}$ 时，各项同相叠加，幅度为 $N \cdot \alpha$。

**噪声项**：噪声 $\mathbf{n}$ 与 $e^{j\omega n}$ 不相关，随机相位抵消，幅度增长仅为 $\sqrt{N} \cdot \sigma$。

**共振效应 (Resonance)**：即使信号极弱，只要 $N$​ 足够大，结构匹配产生的共振峰就能从噪声底中凸显出来。Fourier-KAN 利用梯度下降自动锁定这个共振频率。

##### 1.3.3 理论增益

为了量化两者的差距，我们推导处理增益。

SVD 仅仅是对观测空间进行旋转（坐标变换），它**不改变信噪比**。

在特征分解前后，弱信号分量的信噪比依然是原始 SNR。如果原始 SNR 为负（如 -20dB），在特征域依然被噪声淹没。

$$G_{SVD} \approx 0 \text{ dB}$$

Fourier-KAN 通过强制拟合导向矢量，利用了所有 $N$ 个子载波的相干性。

定义输出信噪比 $SNR_{out}$：

$$SNR_{out} = \frac{| \mathbf{a}^H \mathbf{s} |^2}{\mathbb{E}[| \mathbf{a}^H \mathbf{n} |^2]}$$

- 信号功率：$| \sum_{n=0}^{N-1} \alpha e^{-j\theta_n} \cdot e^{j\theta_n} |^2 = |N \alpha|^2 = N^2 |\alpha|^2$
- 噪声功率：$\mathbb{E} [ | \sum_{n=0}^{N-1} n_l e^{j\theta_n} |^2 ] = N \sigma_n^2$

$$SNR_{out} = \frac{N^2 |\alpha|^2}{N \sigma_n^2} = N \cdot \frac{|\alpha|^2}{\sigma_n^2} = N \cdot SNR_{in}$$

转换成分贝：

$$G_{KAN} = 10 \log_{10} N \text{ dB}$$

### 2. 幅度估计

由于 $\tau_k$ 是非网格（Off-grid）的连续值，我们无法使用固定的 IDFT 矩阵列向量。我们必须根据物理信道模型，动态生成频域导向矢量（Frequency Steering Vectors）。

- 对于 CRS 支路，设其有效子载波索引集合为 $\mathcal{I}_{CRS} = \{m_1, m_2, \dots, m_{N_{CRS}}\}$。对于第 $k$ 条路径 $\tau_k$，其对应的频域响应向量 $\mathbf{\phi}_{CRS, k} \in \mathbb{C}^{N_{CRS} \times 1}$ 定义为：

$$\mathbf{\phi}_{CRS, k} = \left[ e^{-j 2\pi (m_1 \Delta f) \tau_k}, \ e^{-j 2\pi (m_2 \Delta f) \tau_k}, \ \dots, \ e^{-j 2\pi (m_{N_{CRS}} \Delta f) \tau_k} \right]^T$$

将所有 $K$ 条路径的向量堆叠，得到 CRS 稀疏字典：

$$\mathbf{\Phi}_{CRS} = \left[ \mathbf{\phi}_{CRS, 1}, \ \mathbf{\phi}_{CRS, 2}, \ \dots, \ \mathbf{\phi}_{CRS, K} \right] \in \mathbb{C}^{N_{CRS} \times K}$$

- 同理，对于 SS 支路，设其子载波索引集合为 $\mathcal{I}_{SS} = \{g_1, g_2, \dots, g_{N_{SS}}\}$。第 $k$ 条路径的响应向量 $\mathbf{\phi}_{SS, k} \in \mathbb{C}^{N_{SS} \times 1}$ 为：

$$\mathbf{\phi}_{SS, k} = \left[ e^{-j 2\pi (g_1 \Delta f) \tau_k}, \ e^{-j 2\pi (g_2 \Delta f) \tau_k}, \ \dots, \ e^{-j 2\pi (g_{N_{SS}} \Delta f) \tau_k} \right]^T$$

构建 SS 稀疏字典：

$$\mathbf{\Phi}_{SS} = \left[ \mathbf{\phi}_{SS, 1}, \ \mathbf{\phi}_{SS, 2}, \ \dots, \ \mathbf{\phi}_{SS, K} \right] \in \mathbb{C}^{N_{SS} \times K}$$

- 压缩自相关矩阵 (Condensed Autocorrelation Matrix)：

$$\mathbf{A}_{CRS}^{(\Lambda)} = \mathbf{\Phi}_{CRS}^H \mathbf{\Phi}_{CRS} \quad (\text{维度：} K \times K)$$​

$$\mathbf{A}_{SS}^{(\Lambda)} = \mathbf{\Phi}_{SS}^H \mathbf{W}_{SS} \mathbf{\Phi}_{SS} \quad (\text{维度：} K \times K)$$​

- 压缩投影向量 (Condensed Projection Vector)：

$$\mathbf{p}_{CRS}^{(\Lambda)} = \mathbf{\Phi}_{CRS}^H \mathbf{y}_{CRS} \quad (\text{维度：} K \times 1)$$
$$\mathbf{p}_{SS}^{(\Lambda)} = \mathbf{\Phi}_{SS}^H \mathbf{W}_{SS} \mathbf{y}_{SS} \quad (\text{维度：} K \times 1)$$​

**求解（Weighted Least Squares）**：

这是一个标准的最小二乘问题，解具有闭式形式：

$$\hat{\mathbf{h}}_{\Lambda} = \left( \mathbf{\Phi}_{CRS, \Lambda}^H \mathbf{\Phi}_{CRS, \Lambda} + \lambda \mathbf{\Phi}_{SS, \Lambda}^H \mathbf{W}_{SS} \mathbf{\Phi}_{SS, \Lambda} \right)^{-1} \left( \mathbf{\Phi}_{CRS, \Lambda}^H \mathbf{y}_{CRS}^{LS} + \lambda \mathbf{\Phi}_{SS, \Lambda}^H \mathbf{W}_{SS} \mathbf{y}_{SS}^{LS} \right)$$​

为了在融合过程中抑制干扰，我们引入干扰置信度矩阵 $\mathbf{W}_{SS} = \text{diag}(w_{1}, \dots, w_{N_{SS}})$。

权重 $w_i$ 的设计基于信号与干扰加噪声比（SINR）的先验估计。根据导频序列的互相关特性，第 $i$ 个子载波的置信度权重建模为：

$$w_{i} \propto \frac{1}{1 + \sum_{n \in \mathcal{N}_{interf}} |\rho_{s_0 s_n}(\tau)|^2 P_n}$$

**1、数值精度**：

幅度 $\alpha_k$ 是一个线性参数。对于线性逆问题，最小二乘法（LS）在高斯白噪声下是**最小方差无偏估计（MVUE）**，也是最大似然估计（MLE）。

相比之下，神经网络本质上是一个函数逼近器，难以输出像矩阵求逆那样精确到浮点数末位的数值解。在 $K$ 维子空间已确定的情况下，解析解是最优的。

**2、计算复杂度**：

- **传统全维估计**：需处理 $L \times L$ 维矩阵（如 $144 \times 144$），计算量大且病态。
- **本方案**：由于利用了 $\Lambda$ 的稀疏性，矩阵求逆的维度降低为 $K \times K$（如 $6 \times 6$）。计算复杂度从 $\mathcal{O}(L^3)$ 骤降至 $\mathcal{O}(K^3)$，极大地降低了运算延迟。

**3、物理去混叠效应 **：

公式中的逆矩阵项 $\left( \mathbf{\Phi}_{CRS}^H \mathbf{\Phi}_{CRS} + \dots \right)^{-1}$ 具有明确的物理含义。

由于 CRS 是梳状采样的（欠采样），直接观测会产生时域混叠（Aliasing）。该逆矩阵实际上执行了**解相关（Decorrelation）**操作，它利用不同路径导向矢量之间的非正交性，将混叠在一起的能量解耦，还原出真实的路径增益。

### 3 在线物理感知微调


在通过 Fourier-KAN 和稀疏字典重构获得初始的时延 $\Lambda$ 和幅度 $\mathbf{h}$ 后，我们进入在线微调阶段。针对无人机通信场景中存在的**多普勒频移（Doppler Shift）**以及**极低信噪比（-55dB）**挑战，提出一种基于 **Bayesian-Gated Residual Flow (BGRF)** 的双循环微调算法，并引入 **Adaptive Motion Gating (AMG)** 机制以实现对静态/动态信道的鲁棒自适应。

#### 3.1 核心数学模型：双循环变量投影 

$$\max_{\boldsymbol{\tau}, \boldsymbol{\alpha}, f_{off}} P(\boldsymbol{\tau}, \boldsymbol{\alpha}, f_{off} | \mathbf{y})$$

为了解决参数间的强耦合问题，我们采用 **变量投影 (Variable Projection, VarPro)** 策略，将优化过程解耦为“内环”与“外环”。

##### 3.1.1 内环：幅度的解析投影 (Inner Loop: Analytical Projection of Amplitude)

基于卡尔曼滤波的幅度动态追踪，在无人机通信中，信道衰落是连续变化的（时间相关性）。为了充分利用历史信息并量化估计的不确定性，我们将内环的“静态投影”升级为 **“卡尔曼滤波动态追踪”**。

这实际上构建了一个 **线性时变（LTV）状态空间模型**，其中 $\boldsymbol{\alpha}$ 是隐状态，$\mathbf{Z}(\boldsymbol{\omega})$ 是时变的观测矩阵。

1. 状态空间建模 (State-Space Modeling)

我们将幅度的演化建模为一阶马尔可夫过程：

- **状态方程 (State Equation)**：

  $$\boldsymbol{\alpha}_{k} = \rho \boldsymbol{\alpha}_{k-1} + \mathbf{q}_k, \quad \mathbf{q}_k \sim \mathcal{CN}(\mathbf{0}, \mathbf{Q})$$

  其中 $\rho \approx 1$ 是遗忘因子（或相关系数），$\mathbf{Q}$ 是过程噪声协方差（建模多普勒引起的幅度快衰落）。

- **观测方程 (Observation Equation)**：

  $$\tilde{\mathbf{y}}_k = \mathbf{Z}(\boldsymbol{\omega}_k) \boldsymbol{\alpha}_k + \mathbf{n}_k, \quad \mathbf{n}_k \sim \mathcal{CN}(\mathbf{0}, \mathbf{R}_k)$$

  其中 $\mathbf{Z}(\boldsymbol{\omega}_k)$ 是由外环 Fourier-KAN 生成的当前子空间基底，$\mathbf{R}_k = \sigma_n^2 \mathbf{W}_{bayes}^{-1}$ 是观测噪声协方差（由贝叶斯掩码的逆决定）。

2. 递归更新步骤 (Recursive Update Steps)

在第 $k$ 次微调迭代中，我们执行以下卡尔曼更新（代替矩阵求逆）：

**Step 1: 状态预测 (Time Update)**

$$\hat{\boldsymbol{\alpha}}_{k|k-1} = \rho \hat{\boldsymbol{\alpha}}_{k-1}$$

$$\mathbf{P}_{k|k-1} = \rho^2 \mathbf{P}_{k-1} + \mathbf{Q}$$

**Step 2: 计算卡尔曼增益 (Kalman Gain)**

$$\mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{Z}_k^H \left( \mathbf{Z}_k \mathbf{P}_{k|k-1} \mathbf{Z}_k^H + \mathbf{R}_k \right)^{-1}$$

*(物理意义：权衡“预测值”和“观测值”的可信度。如果 Fourier-KAN 的基底 $\mathbf{Z}$ 与观测 $\tilde{\mathbf{y}}$ 吻合得好，增益就大)*

**Step 3: 状态修正 (Measurement Update)**

计算**新息 (Innovation)**（也就是残差）：

$$\mathbf{e}_k = \tilde{\mathbf{y}}_k - \mathbf{Z}_k \hat{\boldsymbol{\alpha}}_{k|k-1}$$

更新幅度估计：

$$\hat{\boldsymbol{\alpha}}_k = \hat{\boldsymbol{\alpha}}_{k|k-1} + \mathbf{K}_k \mathbf{e}_k$$

**Step 4: 后验协方差更新 (Uncertainty Update)**

$$\mathbf{P}_k = (\mathbf{I} - \mathbf{K}_k \mathbf{Z}_k) \mathbf{P}_{k|k-1}$$

##### 3.1.2 外环：残差驱动的梯度流 (Outer Loop: Residual-Driven Gradient Flow)

在外环，我们将 $\boldsymbol{\omega}$ 和 $f_{off}$ 的更新建模为一个离散动力系统。残差 $\mathbf{r}_k$ 不再是废弃项，而是驱动状态演化的“燃料”。

**残差计算**：

$$\mathbf{r}_k = \tilde{\mathbf{y}}(f_k) - \mathbf{Z}(\boldsymbol{\omega}_k)\hat{\boldsymbol{\alpha}}_k$$

**贝叶斯门控 (Bayesian Gating)**：

利用残差统计特性生成门控掩码，抑制高能干扰，聚焦有效信号结构：

$$\mathbf{W}_{k+1} = \text{Bayes}(\mathbf{r}_k) \propto \frac{1}{|\mathbf{r}_k|^2 + \sigma_n^2}$$

**梯度流预测**：

利用反馈网络（CliqueNet）从加权残差中提取参数更新方向（自然梯度）：

$$[\Delta \boldsymbol{\omega}_{prop}, \Delta f_{prop}] = \text{Net}_{\mathcal{G}}(\mathbf{r}_k \odot \mathbf{W}_{k+1})$$


#### 3.2 自适应动静门控机制                         

为了防止在静态信道下强行拟合噪声导致 $f_{off}$ 漂移，我们在外环更新前引入基于 **广义似然比检验 (GLRT)** 的动静门控。

##### 3.2.1 变分投影能量函数 (VarPro Energy Function)

定义一个仅依赖于频偏假设 $f$ 的能量函数（即消去 $\boldsymbol{\alpha}$ 后的最小残差能量）：

$$E(f) = \min_{\boldsymbol{\alpha}} \| \tilde{\mathbf{y}}(f) - \mathbf{Z}\boldsymbol{\alpha} \|^2 = \| (\mathbf{I} - \mathbf{P}_{\mathbf{Z}}) \tilde{\mathbf{y}}(f) \|^2$$

其中 $\mathbf{P}_{\mathbf{Z}} = \mathbf{Z}(\mathbf{Z}^H \mathbf{Z})^{-1} \mathbf{Z}^H$ 为正交投影算子。该能量函数衡量了假设频偏为 $f$ 时，信号子空间 $\mathbf{Z}$ 无法解释的剩余能量。

##### 3.2.2 双重假设检验 (Dual Hypothesis Testing)

在每一步迭代中，我们对比两种假设的拟合优度：

- **零速假设 ($H_0$, Static)**：假设目标静止，强制 $f=0$。

  $$E_{static} = \| (\mathbf{I} - \mathbf{P}_{\mathbf{Z}}) \mathbf{y}_{obs} \|^2$$

- **动态假设 ($H_1$, Dynamic)**：假设目标运动，速度为网络建议值 $f_{cand} = f_k + \Delta f_{prop}$。

  $$E_{dynamic} = \| (\mathbf{I} - \mathbf{P}_{\mathbf{Z}}) (\mathbf{y}_{obs} \odot e^{-j2\pi f_{cand} \mathbf{t}}) \|^2$$

##### 3.2.3 门控判决与钳位 (Gating Decision & Clamping)

计算**残差能量增益比 (Residual Energy Gain Ratio)**：

$$Gain = \frac{E_{static} - E_{dynamic}}{E_{static}}$$

- **物理意义**：引入多普勒频移后，模型对观测数据的解释能力提升了百分之多少。对于真信号，该提升是显著的（断崖式下跌）；对于噪声，该提升是微弱的。

**更新逻辑**：

$$\beta = \mathbb{I}(Gain > \gamma_{th})$$

$$f_{k+1} = \beta \cdot f_{cand} + (1 - \beta) \cdot 0$$

---

总体来说，我的算法是将由：

**输入**：观测信号 $\mathbf{y}_{obs}$，初始状态 $\mathbf{x}_0 = \{\boldsymbol{\omega}_0, f_0=0\}$，迭代次数 $K_{iter}$。

**For $k = 0$ to $K_{iter}-1$:**

1. **内环：幅度投影 (Alpha Projection)**

   - 构造去旋信号：$\tilde{\mathbf{y}} = \mathbf{y}_{obs} \odot e^{-j2\pi f_k \mathbf{t}}$
   - 生成基矩阵：$\mathbf{Z} = \text{FourierKAN}(\boldsymbol{\omega}_k)$
   - 解析求解幅度：$\hat{\boldsymbol{\alpha}}_k = (\mathbf{Z}^H \mathbf{W}_k \mathbf{Z})^{-1} \mathbf{Z}^H \mathbf{W}_k \tilde{\mathbf{y}}$

2. **残差分析 (Residual Analysis)**

   - 计算残差：$\mathbf{r}_k = \tilde{\mathbf{y}} - \mathbf{Z} \hat{\boldsymbol{\alpha}}_k$
   - 更新贝叶斯掩码：$\mathbf{W}_{k+1} = \text{Bayes}(\mathbf{r}_k)$

3. **梯度探索 (Gradient Exploration)**

   - 网络建议：$[\Delta \boldsymbol{\omega}, \Delta f] = \text{Net}_{\mathcal{G}}(\mathbf{r}_k \odot \mathbf{W}_{k+1})$
   - 候选频偏：$f_{cand} = f_k + \Delta f$

4. **自适应动静门控 (Adaptive Motion Gating)**

   - 计算静态能量 $E_{static}$ (at $f=0$) 与 动态能量 $E_{dynamic}$ (at $f_{cand}$)。

   - 计算增益 $Gain = (E_{static} - E_{dynamic}) / E_{static}$。

   - **判定**：

     - **If $Gain > \gamma$ (Dynamic)**:

       $f_{k+1} = f_{cand}$

       $\boldsymbol{\omega}_{k+1} = \boldsymbol{\omega}_k + \Delta \boldsymbol{\omega}$

     - **If $Gain \le \gamma$ (Static)**:

       $f_{k+1} = 0$ (强制归零钳位)

       $\boldsymbol{\omega}_{k+1} = \boldsymbol{\omega}_k + 0.1 \cdot \Delta \boldsymbol{\omega}$ (微调时延，减小步长)

**End For**

**输出**：最终估计值 $\hat{\tau}$ (from $\boldsymbol{\omega}$), $\hat{\alpha}$, $\hat{f}_{off}$​。

-----

### 3 实验Demo初步验证

#### 3.1 实验设置



