# 3D Gaussian Splatting
- $\mathcal{L}_{rgb}=(1-\lambda_{SSIM})\mathcal{L}_1+\lambda_{SSIM}\mathcal{L}_{D-SSIM}$
  - $\mathcal{L}_1(\hat{I}_t, I_t)=\frac{1}{N_{valid}}\sum\limits_{i=1}^{N}M_{t}|\hat{I}_i-I_i|$
  - $\mathcal{L}_{D-SSIM}(\hat{I}_t, I_t)=1-SSIM(\hat{I}_t, I_t)$
- $L_{depth}=\frac{1}{|V|}\sum\limits_{p \in V} \log(1 + |\hat{D}_t(p) - D_t(p)|)$

# segmentation
- $\mathcal{L}_{reg}=0.1 MSE(\bar{c_k},c_k)$, with $\bar{c}_k=\frac{\sum\limits_{i=1}^N m_{ik}\sigma_i\mu_i^c}{\sum\limits_{i=1}^N m_{ik}\sigma_i+\epsilon}$

# 3D tracking 
- $\mathcal{L}_{c2o}=\frac{1}{|\mathcal{B}_{valid}|}\sum\limits_{(i,t) \in \mathcal{B}_{valid}} V_{i,t} \lVert X_{i,t} - F(X_{i,0},t) \rVert$
- $\mathcal{L}_{o2o}=\frac{1}{|\mathcal{B}_{valid}|}\sum\limits_{(i,t_0, t_1) \in \mathcal{B}} V_{i,t_0}V_{i,t_1} \lVert X_{i,t_1} - F(F^{-1}(X_{i,t_0},t_0),t_1) \rVert$


