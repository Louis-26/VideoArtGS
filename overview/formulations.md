# fused point cloud construction

- Input
  - RGB images $\{I_t\}_{t=1}^M$
  - Depth maps $\{D_t\}_{t=1}^M$
  - camera intrinsics $\{K_t\}_{t=1}^M$
  - camera extrinsics $\{E_t\}_{t=1}^M$, so that
  - mask images $\{M_t\}_{t=1}^M$
- Computation
  - back project to camera space
    - $x_{cam}=\frac{u-c_{x,t}}{f_{x,t}}D_t(u,v)$
    - $y_{cam}=\frac{v-c_{y,t}}{f_{y,t}}D_t(u,v)$
    - $z_{cam}=D_t(u,v)$
  - camera to world transformation
    - $x_{world}=E_t^{-1}x_{cam}$
  - finite difference normal estimation
    - $n=\frac{\Delta_x \times \Delta_y}{\lvert \Delta_x \times \Delta_y \rvert _2}$
    - $\Delta_x=X_{u+1,v}-X_{u-1,v}$
    - $\Delta_y=X_{u,v+1}-X_{u,v-1}$
  - multimodal filtering
  - voxel downsampling and outlier removal
    - average point within a small voxel to derive average color $c_i$ for each point
- Output
  - fused point cloud $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$

# motion analysis

- Input
  - 3D tracking trajectory $\{X_i^t\}_{i=1}^P$ where each $X_i={X_{i,t}}_{t=M+1}^T$
- Computation
  - if $\Delta_{max}=\max_t \lVert x_t -\hat{x} \rVert _2 \lt \epsilon_{static}$: $\tau_i=$*static*
  - if distance to the first principal component $\lVert x_t - d \rVert _2 \lt \epsilon_{prismatic}$: $\tau_i=$*prismatic*
    - derive the direction axis $d_i$ as the first principal component of the trajectory
    - derive the origin $o_i=[0,0,0]$
  - if distance to the fitted circle $\lVert x_t - c \rVert _2 - r^2 \lt \epsilon_{revolute}$: $\tau_i=$*revolute*
    - derive the direction axis $d_i$ as the normal vector of the fitted plane
    - derive the origin $o_i$ as the center of the fitted circle
  - otherwise, $\tau_i=$*noise*
- Output
  - with $i \in 1, \cdots, P$
    - trajectory type $\tau_i \in {\textit{Static}, \textit{Prismatic}, \textit{Revolute}, \textit{Noise}}$
    - direction axis $d_i$ and origin $o_i$

# motion clustering

- Input

  - sample number $P$
  - part number $K$
  - 3D tracking trajectory $\{X_i\}_{i=1}^P$ where each $X_i={X_{i,t}}_{t=M+1}^T$
- Computation

  - pick $d_0$ as the basis direction from the first point, align direction by $d_i=d_i\cdot sgn(d_i \cdot d_0)$
  - feature concatenation

    - revolute point: $f_i=[x_i(0), \bar{x}_i, d_i, o_i, \delta\theta_i(t)] \in \mathbb{R}^(T-M+11)$
    - prismatic point: $f_i=[\frac{x_i(0)}{L}, \frac{\bar{x}_i}{L}, d_i,  \delta d_i(t)] \in \mathbb{R}^(T-M+8)$ where L is the average length of the prismatic movement
  - Perform K means clustering for $K$ clusters with the given concatenated features $\{f_i\}_{i=1}^P$, get clusters $\{C_k\}, k=1,\cdots,K$ where $C_k \subseteq {1, \cdots, P}$ and $\bigcup_{i=1}^{K} C_i = {1, \cdots, P}$

    - filter outliers-direction: remove the tracking point where $d_i \cdot d_{center} < \cos(\theta_{thres})$ where $d_i$ and $d_{center}$ are both unit vector
    - filter outliers-origin: remove the tracking point outside of 3 standard deviations per cluster
  - extract physical parameters

    - static base: $c_1=\frac{1}{|C_1|}\sum_{i \in C_1} x_i(0), s_1=\max \lVert x_i -c_1 \rVert, d_1=(0,0,0), o_1=(0,0,0)$
    - movable parts($k=2,\cdots,K$)
      - $\bar{f}_k=\frac{1}{|C_k|}\sum_{i \in C_k} f_i=[f_{x_0}, f_{\bar{x}}, f_{d}, f_{o}, f_{\delta}]$
      - prismatic part:  $c_k=\frac{1}{|C_k|}\sum_{i \in C_k} x_i(0), s_k= 0.2\cdot\max_{i \in C_k} \lVert x_i -c_k \rVert, d_k=\frac{1}{|C_k|}\sum_{i \in C_k} d_i, o_k=(0,0,0)$
      - revolute part: $c_k=\frac{1}{|C_k|}\sum_{i \in C_k} x_i(0), s_k= 0.2\cdot\max_{i \in C_k} \lVert x_i -c_k \rVert, d_k=\frac{1}{|C_k|}\sum_{i \in C_k} d_i, o_k=\tilde{o}_k-(\tilde{o}_k\cdot d_k)d_k$ where $\tilde{o}_k=\frac{1}{|C_k|}\sum_{i \in C_k} o_i$
- Output

  - joint infos as a json file
    - articulation type $\{\tau_k\}_{k=1}^K$
    - partial radial extent $\{s_k\}_{k=1}^K$
    - articulation axis prior $\{d_k\}_{k=1}^K$
    - articulation origin prior $\{o_k\}_{k=1}^K$
    - part center prior $\{c_k\}_{k=1}^K$
  - pseudo labels for each Gaussian primitive $\{l_i\}_{i=1}^P$ with $l_i \in \{0, \cdots, K-1\}$

# part radial extent computation

- Input
  - part center $\{c_k\}_{k=1}^K$
  - 3D point cloud $\big\{\{X_i^t\}_{i=1}^P\big\}_{t=M+1}^T$
- Computation
  - for each part $k$, compute the radial extent $s_k$ as the maximum distance from the part center $c_k$ to the points $x_i$ belonging to that part:
    - for movable parts: $s_k = 0.2\max_{i \in \text{part } k} \lVert x_i - c_k \rVert _2$, $k=2, \cdots, K$
    - for static parts: $s_k = \max_{i \in \text{part } k} \lVert x_i - c_k \rVert _2$, $k=1$
- Output
  - part radial extent $\{s_k\}_{k=1}^K$

# 3D Gaussian Splatting

- Input:
  - **First M static** multiview monocular video frames $\{I_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W \times 3}$
  - Corresponding monocular depth maps $\{D_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W}$
  - 3D initial fused point cloud $\mathcal{P} \in \mathbb{R}^{N_{init} \times 3}$ with **first M static** video frames
  - Camera poses(GT for `sapien`, VGGT estimate for `realscan`) $\{P_t\}_{t=1}^M$, (extrinsic matrix $ E = P^{-1} \in \mathbb{R}^{4 \times 4}$) for each selected frame
  - Camera intrinsics(GT for `sapien`, VGGT estimate for `realscan`) $K \in \mathbb{R}^{3 \times 3}$
- Output
  - Canonical 3D Gaussian primitives $\mathcal{G} = \{g_i\}_{i=1}^N$
    - $\mu \in \mathbb{R}^{3}$
    - rotation quaternion $q \in \mathbb{R}^{4}$
    - scale $s \in \mathbb{R}^{3}$
    - opacity $\alpha \in [0, 1]$
    - Spherical Harmonics feature $h \in \mathbb{R}^{48}$

# Gaussian Rendering

- Input
  - 3D Gaussian primitives $\mathcal{G} = \{G_i\}_{i=1}^N$
  - camera extrinsics $\{E_t\}_{t=1}^T \in \mathbb{R}^{T \times 4 \times 4}$($E = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$)
  - camera intrinsics $\{K_t\}_{t=1}^T \in \mathbb{R}^{T \times 3 \times 3}$($K= \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$)
- Computation
  - $E \tilde{X}=0 \Rightarrow C_{cam}=-R^{\top}t$, world coordinate for the camera
  - $d_{view}=C_{cam}-\mu$ where $\mu$ is the position vector of the Gaussian primitive, and $v=\frac{d_{view}}{\lVert d_{view}\rVert}$
  - compute C=clamp
  - compute $X_{cam}=R\mu+t$ as the camera coordinate of the Gaussian primitive
  - compute $X_{img}=\begin{bmatrix} x' \\ y' \\ z' \end{bmatrix}=KX_{cam}=\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}\begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix} = \begin{bmatrix} f_xX_c+c_xZ_c \\ f_yY_c+c_yZ_c \\ Z_c \end{bmatrix}$ as the image coordinate of the Gaussian primitive
  - $\begin{cases} u_0=\frac{x'}{z'} \\ v_0=\frac{y'}{z'} \end{cases}$
  - $\Sigma = R_{gs} S S^{\top} R_{gs}^{\top}$ as the 3D Gaussian Primitive covariance matrix, where $R_{gs}=Rot(q)$
  - $\mu'=\phi(X_c,Y_c,Z_c)=\begin{bmatrix} u_0 \\ v_0 \end{bmatrix}$
  - $J=\begin{bmatrix} \frac{\partial u_0}{\partial X_c} & \frac{\partial u_0}{\partial Y_c} & \frac{\partial u_0}{\partial Z_c} \\ \frac{\partial v_0}{\partial X_c} & \frac{\partial v_0}{\partial Y_c} & \frac{\partial v_0}{\partial Z_c} \end{bmatrix}=\begin{bmatrix} \frac{f_x}{Z_c} & 0 & -\frac{f_xX_c}{Z_c^2} \\ 0 & \frac{f_y}{Z_c}  & -\frac{f_yY_c}{Z_c^2} \end{bmatrix}$
  - compute $\Sigma'=JR\Sigma R^{\top}J^{\top}+0.3 I$
  - derive maximum eigenvalue $\lambda_{max}$, and $r_{max}=3\sqrt{\lambda_{max}}$, only consider $[u_0 \pm r_{max}]$ and $[v_0 \pm r_{max}]$
  - sort gaussian primitives by $Z_c$ in ascending order, and render the Gaussian primitives from front to back
  - $\delta u=u-u_{0,i}$, $\delta v=v-v_{0,i}$, $\Rightarrow G_i(u,v)=\exp(-\frac{1}{2}\begin{bmatrix} \delta u & \delta v \end{bmatrix} \Sigma'^{-1} (\delta u, \delta v)^T)$
  - opacity $\alpha_i(u,v)=G_i(u,v) \cdot \alpha_{i,base} \in [0,1]$
  - $\begin{cases} I(v,u)=\sum\limits_{i=1}^N C_i\alpha_i(u,v)\cdot\prod_{j=1}^{i-1} (1-\alpha_j(u,v)) \\ D(v,u)=\sum\limits_{i=1}^M Z_{c,i}\alpha_i(u,v)\cdot\prod_{j=1}^{i-1} (1-\alpha_j(u,v)) \end{cases}$
- Output
  - rendered RGB image $\{I_t\} \in \mathbb{R}^{H \times W \times 3}$
  - rendered depth image $\{D_t\} \in \mathbb{R}^{H \times W}$

# Gumbel-Softmax

- Input
  - logits $z_i \in \mathbb{R}^{K}$ for each Gaussian primitive $i=1,...,N$
  - annealing temperature $\tau$
- Computation
  - sample $g_i$ from Gumbel distribution: $g_i=-\log(-\log(u_i))$, where $u_i \sim \text{Uniform}(0,1)$ with $g_i, u_i \in \mathbb{R}^{K}$
  - compute $y_i=\text{softmax}((z_i+g_i)/\tau)$
  - $k^*=\arg\max_{k} y_{i,k}$ and $y_{i,hard}=one_hot(k^*) \in \{0,1\}^K$
- Output
  - part assignment probability $m_i \in \mathbb{R}^{K}$ for each Gaussian primitive $i=1,...,N$

# quaternion computation

- Input

  - articulation type $\tau_k$
  - motion state $\theta_k(t)$
- Computation
  - $t_0=[0,o_k]$
  - if $\tau_k$ is static: $q_{k,r}^t = [1, 0, 0, 0]$, $q_{k,d}^t = [0, 0, 0, 0]$
  - if $\tau_k$ is prismatic: $q_{k,r}^t = [1, 0, 0, 0]$, $q_{k,d}^t = \frac{1}{2}[0, d_k\theta_k(t)]$
  - if $\tau_k$ is revolute: $q_{k,r}^t = [cos(\theta_k(t)/2), sin(\theta_k(t)/2) d_k]$, $q_{k,d}^t = \frac{1}{2}(t_0 \otimes q_{k,r}^t-q_{k,r}^t \otimes t_0)$
- Output

  - real quaternion $q_{k,r}^t$, $t=1,\ldots,T$
  - dual quaternion $q_{k,d}^t$, $t=1,\ldots,T$

# rotation or translation computation with quaternion

- Input

  - 3D point $x_i \in \mathbb{R}^3$
  - articulation origin $o_k \in \mathbb{R}^3$
  - articulation axis $d_k \in \mathbb{R}^3$
  - motion state $\theta_k$
- Computation
  - real quaternion $q_{k,r}^t=[\cos(\frac{\theta_k}{2}),\sin(\frac{\theta_k}{2})d_k]^\top \in \mathbb{R}^4$
  - dual quaternion $q_{k,d}^t=\frac{1}{2}(t_0 \otimes q_{k,r}^t-q_{k,r}^t \otimes t_0)$
  - get $\hat{q_k}=q_{k,r}^t + \epsilon q_{k,d}^t$ where $\epsilon$ is the dual unit
  - $t_0=2(q_{k,d}^t \otimes (q_{k,r}^t)^*)=[0,t]$
- Output

  - rotated point $x_i=q_{k,r} \otimes x_i \otimes q_{k,r}^*+t$

# quaternion to rotation matrix

- Input
  - unit quaternion $q=[w,x,y,z]^\top \in \mathbb{R}^4$
- Computation
  - $R = \begin{bmatrix} 1-2y^2-2z^2 & 2xy-2wz & 2xz+2wy \\ 2xy+2wz & 1-2x^2-2z^2 & 2yz-2wx \\ 2xz-2wy & 2yz+2wx & 1-2x^2-2y^2 \end{bmatrix}$
- Output
  - rotation matrix $R \in \mathbb{R}^{3 \times 3}$

# Dual Quaternion Linear Blending (DQLB)

- Input

  - 3D Gaussian mean vectors $\mu \in \mathbb{R}^{N \times 3}$
  - part assignment probabilities $m \in \mathbb{R}^{N \times K}$
  - $q_r \in \mathbb{R}^{K \times 4}$
  - $q_d \in \mathbb{R}^{K \times 4}$
- Output

  - variation of 3D Gaussian mean vectors $\delta_\mu \in \mathbb{R}^{N \times 3}$
  - variation of 3D Gaussian rotation vectors $\delta_r \in \mathbb{R}^{N \times 4}$

# segmentation module forward

- Input, with $i=1,\ldots,N$, $k=2,\ldots,K$
  - 3D Gaussian positions $X^c=\{\mu_i\}$
  - part centers $\{c_k\}$
  - part radial extents $\{\lambda_k\}$
  - part quaternion rotations $\{v_k\}$
- Computation
  - $F_{i,motion}=H_{static}(X^c_i) \in \mathbb{R}^{24}$
  - $z_{i,0}=\text{MLP}_{static}([X_i^c,F_{i,motion}])$
  - $V_k=R(v_k) \in \mathbb{R}^{3 \times 3}$
  - $u_{i,k}=\frac{V_k(\mu_i-c_k)}{\lambda_k} \in \mathbb{R}^{3} \Rightarrow u_i=[u_{i,2},\ldots,u_{i,K}] \in \mathbb{R}^{2(K-1)}$
  - $dist_{i,k}=\lVert u_{i,k} \rVert _2^2 \in \mathbb{R} \Rightarrow dist_i=[dist_{i,2},\ldots,dist_{i,K}] \in \mathbb{R}^{K-1}$
  - $[\delta_{i}^s,\delta_{i}^b]=\text{MLP}_{dynamic}([X_i^c,F_{i,dynamic},u_i,dist_i]) \in \mathbb{R}^{2(K-1)}$
  - $\tilde{z}_i=-dist_i \odot \exp(\frac{1}{2}\delta_{i}^s)+\frac{1}{2}\delta_i^b \in \mathbb{R}^{K-1}$(in paper, $\tilde{z}_{i,k}=-dist_{i,k}+\Delta_{i,k} \rightarrow \Delta_{i,k}=-dist_i \odot (\exp(\frac{1}{2}\delta_{i}^s)-1)+\frac{1}{2}\delta_i^b$)
  - $z_i=[z_{i,0},\tilde{z_i}] \in \mathbb{R}^{K}$
  - $m_i=\text{Gumbel-Softmax}_{\tau}(z_i) \in \mathbb{R}^{K}$

# articulation module forward

- Input, with $k=2,\cdots,K$
  - articulation axes $\{d_k\} \in \mathbb{R}^3$
  - articulation origins $\{o_k\} \in \mathbb{R}^3$
- Computation
  - $\gamma(t)=[t, \sin(\pi t), \cos(\pi t), \ldots, \sin(2^9\pi t), \cos(2^9\pi t)] \in \mathbb{R}^{21}$
  - $\theta_k^t=\text{MLP}^{time model}_{k}(\gamma(t))$
  - $t_0=[0, o_k]$
  - if revolute
    - $q_{k,r}=[\cos(\frac{\theta_k}{2}),\sin(\frac{\theta_k}{2})d_k]$
    - $q_{k,d}=\frac{1}{2}(t_0 \otimes q_{k,r}-q_{k,r} \otimes t_0)$
  - if prismatic
    - $q_{k,r}=[1, 0, 0, 0]$
    - $q_{k,d}=\frac{1}{2}[0, d_k\theta_k(t)]$

# part articulation transformer forward
## step 1: Input Preprocessing  
- Input
  - position $\{x_i\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 3}$
  - normal vector $\{n_i\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 3}$
  - partField features $\{f_i\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 448}$
  - normalized slot indices $\{s_m\}_{m=0}^{{P_{max}}-1}$, $s_m=\frac{m}{P_{max}}$ 

- Hyperparameters
  - number of points $N_p$(training default: 2048, inference default: 65536)
  - position embedding dimension $d$(default: 64)
  - hidden dimension $d_{hidden}$(default: 768)
  - max part slots $P_{max}$(default: 16)


- Computation
  - positional embedding
    - position embedding $e_i^{pos}=\gamma(x_i) \in \mathbb{R}^{3d}$, $\tilde{e}_i^{pos}=[e_i^{pos},x_i]$
    - normal vector embedding $e_i^{norm}=\gamma(n_i) \in \mathbb{R}^{3d}$, $\tilde{e}_i^{norm}=[e_i^{norm},n_i]$
    - part queries $e_{m}^{id}=\gamma(s_m) \in \mathbb{R}^{d}$
  - encoding forward 
    - $h_{i}^{pos}=\text{MLP}_{pos}(\tilde{e}_i^{pos}) \in \mathbb{R}^{d_{hidden}}$
    - $h_{i}^{norm}=\text{MLP}_{norm}(\tilde{e}_i^{norm}) \in \mathbb{R}^{d_{hidden}}$
    - $h_i^{feat}=W_{feat} \cdot f_i +b_{feat} \in \mathbb{R}^{d_{hidden}}$
    - $q_m^{(0)}=\text{MLP}_{q}(e_{m}^{id}) \in \mathbb{R}^{d_{hidden}}$
  - encoded features sum up
    - $X_i^{(0)}=h_{i}^{pos}+h_{i}^{norm}+h_i^{feat} \in \mathbb{R}^{d_{hidden}}$
- Output
  - Encoded summed features $X^{(0)}=\begin{bmatrix}(X_1^{(0)})^{\top} \\ (X_2^{(0)})^{\top} \\ \vdots \\ (X_{N_p}^{(0)})^{\top}\end{bmatrix} \in \mathbb{R}^{N_p \times d_{hidden}}$ 
  - Part queries $Q^{(0)}=\begin{bmatrix}(q_0^{(0)})^{\top} \\ (q_1^{(0)})^{\top} \\ \vdots \\ (q_{P_{max}-1}^{(0)})^{\top}\end{bmatrix} $ 


## step 2: encoder forward
- Input
  - Encoded summed features $X^{(0)} \in \mathbb{R}^{N_p \times d_{hidden}}$ 
  - Part queries $Q^{(0)} \in \mathbb{R}^{P_{max} \times d_{hidden}}$

- Hyperparameters
  - block number $L$(default: 6)  
  - number of attention heads $H$(default: 12)
  - per-head dimension $d_h$(default: 64)



- Computation
  - for each block $l=1,\ldots,L$:
    - $\hat{Q}=LN_1(Q^{(l-1)}) \in \mathbb{R}^{P_{max} \times d_{hidden}}$, $Q_1=\hat{Q}+\text{Attention}_{l,1}(\hat{Q}, \hat{Q})$
    - $Q_2=Q_1+\text{Attention}_{l,2}(LN_2(Q_1), X^{(l-1)}) \in \mathbb{R}^{P_{max} \times d_{hidden}}$
    - $X_3=X^{(l-1)}+\text{Attention}_{l,3}(LN_3(X^{(l-1)}), Q_2) \in \mathbb{R}^{N_p \times d_{hidden}}$
    - $X^{(l)}=X_3+\text{MLP}_{l,x}(LN_x(X_3)) \in \mathbb{R}^{N_p \times d_{hidden}}$
    - $Q^{(l)}=Q_2+\text{MLP}_{l,q}(LN_q(Q_2)) \in \mathbb{R}^{P_{max} \times d_{hidden}}$
- Output
  - refined point tokens $X^{(L)} \in \mathbb{R}^{N_p \times d_{hidden}}$
  - refined part query tokens $Q^{(L)} \in \mathbb{R}^{P_{max} \times d_{hidden}}$

## step 3: decoder forward
- Input
  - refined point tokens $X^{(L)} \in \mathbb{R}^{N_p \times d_{hidden}}$
  - refined part query tokens $Q^{(L)} \in \mathbb{R}^{P_{max} \times d_{hidden}}$
  
- Hyperparameters
  - confidence threshold $\epsilon_{conf}$
- Computation
  - $z_{i,m}^{mask}=\text{MLP}([X_i^{(L)}, q_m^{(L)}])$, with $i=1,\ldots,N_p$, $m=1,\ldots,P_{max}$, so that $Z^{mask}=\{z_{i,m}^{mask}\} \in \mathbb{R}^{N_p \times P_{max}}$
  - part ids $\hat{y}_i=\arg\max\limits_{m} z_{i,m}^{mask}$
  - for all part $m \in \{1,2,\ldots,P_{max}\}$, if it never appears in $\hat{y}_i$, then set the whole column $m$ into $\begin{bmatrix} -\infty \\ \ldots \\ -\infty \end{bmatrix}$
  - compute $P_{i}=\text{softmax}(z_{i}^{mask}) \in \mathbb{R}^{P_{max}}$
  - confidence level $conf_m=\exp(\frac{1}{|S_m|}\sum\limits_{i \in S_m} \log P_{i,m})$
  - while there exists one $m$ with $conf_m < \epsilon_{conf}$, remove this whole column to $\begin{bmatrix} -\infty \\ \vdots \\ -\infty \end{bmatrix}$, and recompute $\{\hat{y}_i\}_{i=1}^{N_p}$, $P_{i}$ and $conf_m$
  
- Output
  - part ids $\{\hat{y}_i\}_{i=1}^{N_p}$
  - part assignment probability $P \in \mathbb{R}^{N_p \times P_{max}}$



## step 4: articulation parameter computation
- Input
  - refined token $X^{(L)} \in \mathbb{R}^{N_p \times d_{hidden}}$
  - refined part query tokens $Q^{(L)} \in \mathbb{R}^{P_{max} \times d_{hidden}}$
  - predicted part IDs $\{\hat{y}_i\}_{i=1}^{N_p}$
  - part assignment probability $P \in \mathbb{R}^{N_p \times P_{max}}$
- Computation
 - motion type: $z_m^{cls}=\text{MLP}_{cls}(q_m^{(L)}) \in \mathbb{R}^4$
  - prismatic motion decoder: $(\tilde{d}_m^{pris},r_m^{pris})=\text{MLP}_{pris}(q_m^{(L)}) \in \mathbb{R}^5$, $d_m^{pris}=\frac{\tilde{d}_m^{pris}}{\lVert \tilde{d}_m^{pris} \rVert _2}$
  - revolute motion decoder: $(\tilde{d}_m^{rev},r_m^{rev})=\text{MLP}_{rev}(q_m^{(L)}) \in \mathbb{R}^5$, $d_m^{rev}=\frac{\tilde{d}_m^{rev}}{\lVert \tilde{d}_m^{rev} \rVert _2}$
  - Plucker axis computation: $c_i=\text{MLP}_{pt}([X_i^{(L)}, q_{\hat{y}_i}^{(L)}])$, $o_m=median_{i: \hat{y}_i = m} (c_i)$, $m_m=d_m^{rev} \times o_m$, $p_m^{rev}=[d_m^{rev}, m_m]$
  - part hierarchy decoder: hierarchy matrix $A \in \mathbb{R}^{P_{max} \times P_{max}}$, with $A_{m,n}=\text{MLP}_{hier}(q_m^{(L)}, q_n^{(L)})$

- Output
  - motion class $\{\hat{c}_m\}$
  - prismatic axis and range, $\{d_m^{pris}, r_m^{pris}\}$
  - revolute Plücker parameters and origin, $\{p_m^{rev}, r_m^{rev}\}$
  - part hierarchy matrix $A \in \mathbb{R}^{P_{max} \times P_{max}}$


# GaussArt Transformer(GaussArtTrans) forward
## step 1
- Input
  - Gaussian primitives p $\{\mu_i, s_i,\sigma_i\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 3}$
  - normal vector $\{n_i\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 3}$
  - partField features $\{f_i\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 448}$
  - [optional] depth features $\{f_{i}^{depth}\}_{i=1}^{N_p} \in \mathbb{R}^{{N_p} \times 128}$
  - [optional] tracking features $f_{tracking}$
  - normalized slot indices $\{s_m\}_{m=0}^{{P_{max}}-1}$, $s_m=\frac{m}{P_{max}}$ 

- Ablation
  - w/o `VGGT depth` features
  - w/o `TAPIP3D` tracking features
  - w/o both `VGGT depth` and `TAPIP3D` tracking features

## step 2-3
stay the same as part articulation transformer forward step 2-3, 

## step 4
- Output
  - Segmentation priors
    - part number $K$
    - part centers $\{c_m\}_{m=1}^{P_{max}}$
    - part radial extents $\{\lambda_m\}_{m=1}^{P_{max}}$
    - part assignment probability $P \in \mathbb{R}^{N_p \times P_{max}}$
  - Articulation priors 
    - motion type $\{\tau_m\}_{m=1}^{P_{max}}$
    - direction axes $\{d_m\}_{m=1}^{P_{max}}$
    - origins $\{o_m\}_{m=1}^{P_{max}}$



# positional embedding
- Input
  - position $x \in \mathbb{R}$
  - embedding dimension $d$(default: 64)
- Computation
  - $\omega_k =\exp(-\frac{\ln(10000)\cdot k}{32})$, with $k=0,1,\ldots,31$
- Output
  - positional embedding $\gamma(x)=[\sin(\omega_0 x), \cos(\omega_0 x), \ldots, \sin(\omega_{31} x), \cos(\omega_{31} x)] \in \mathbb{R}^{d}$


# attention mechanism
$\text{Attn}(X_Q, X_{KV})$ 
- Input
  - Query Sequence token: $X_Q \in \mathbb{R}^{n_q \times d_{hidden}}$
  - Key-Value Sequence token: $X_{KV} \in \mathbb{R}^{n_k \times d_{hidden}}$
- Hyperparameters
  - transformer block number $L$(default: 6)
  - hidden dimension $d_{hidden}$(default: 768)
  - number of attention heads $H$(default: 12)
  - attention head dimension $d_h=\frac{d_{hidden}}{H}$(default: 64)
  - layer norm (default: rmsnorm)
- Parameters
  - Query weight matrices $W_j^Q \in \mathbb{R}^{d_{hidden} \times d_h}$
  - Key weight matrices $W_j^K \in \mathbb{R}^{d_{hidden} \times d_h}$
  - Value weight matrices $W_j^V \in \mathbb{R}^{d_{hidden} \times d_h}$
  - Output weight matrices $W^O \in \mathbb{R}^{d_{hidden} \times d_{hidden}}$

- Computation
  - for j in 1,...,H:
    - $Q_j=X_{Q}W_j^Q$, $K_j=X_{KV}W_j^K$, $V_j=X_{KV}W_j^V$
    - $\tilde{Q}_j=\text{RMSNorm}(Q_j)$
    - $\tilde{K}_j=\text{RMSNorm}(K_j)$
    - $O_j=\text{softmax}(\frac{\tilde{Q}_j\tilde{K}_j^{\top}}{\sqrt{d_h}})V_j$
  - $O_{attn}=Concat(O_1, O_2, \ldots, O_H)W^O$
- Output
  - attention output $O_{attn}$

# root mean square normalization(RMS norm)
- Input
  - input feature $x \in \mathbb{R}^{d}$
- Hyperparameters
  - threshold $\epsilon$
- Parameters
  - learnable weight $\eta \in \mathbb{R}^{d}$
- Computation
  - $rms(x)=\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}$
  - $\hat{x}=\frac{x}{rms(x)}$
  - $y=\eta \odot \hat{x}$
- Output
  - normalized feature $y \in \mathbb{R}^{d}$