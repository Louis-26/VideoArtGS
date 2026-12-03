# VideoArtGS pipeline
1. Derive depth maps and camera intrinsics/extrinsics from *VGGT* from monocular multiview RGB images
- Input 
  - sapien/realscan RGB images $\{I_t\}_{t=1}^T$ 
- Output  
   - depth maps $\{D_t\}_{t=1}^T$
   - camera intrinsics, $\{K_t\}_{t=1}^T$ 
   - camera extrinsics, $\{E_t\}_{t=1}^T$ 

2. Design systematic prompt, and put RGB images $\{I_t\}$ into *GPT-4o*, 
- Input 
  - systematic prompt $T_{sys}$
  - RGB images $\{I_t\}_{t=1}^T$
- Output
  - part number $K$ 
  - joint type $\tau_k$ with $k=2,\cdots,K$ 

3. Derive binary masks $\{M_t\}_{t=1}^T$ from *SAM2* with RGB images and annotations(bounding box or points)
- Input  
  - $\{I_t\}_{t=1}^T$
  - image bounding box $b=[x_1, y_1, x_2, y_2] \in \mathbb{R}^4$ 
- Output
  - binary masks $\{M_t\}_{t=1}^T$ 

4. compute 3D tracking trajectories from *TAPIP3D*
- Input 
  - $\{I_t\}_{t=M+1}^T$
  - sample number $P$
- Output
  - $\{X_t\}_{t=M+1}^T \in \mathbb{R}^{(T-M) \times P \times 3}$, with $X_t=\{X_{i,t}\}_{i=1}^P \in \mathbb{R}^{P \times 3}$  

5. [Construct fused point cloud](./formulations.md#fused-point-cloud-construction) $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$ from first M static multiview frames, depth maps, camera intrinsics and extrinsics, and mask images
- Input 
  - RGB images $\{I_t\}_{t=1}^M$
  - Depth maps $\{D_t\}_{t=1}^M$
  - camera intrinsics $\{K_t\}_{t=1}^M$ 
  - camera extrinsics $\{E_t\}_{t=1}^M$ 
  - mask images $\{M_t\}_{t=1}^M$
- Output
  - $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$

6. Construct [**canonical 3DGS**](./formulations.md#3d-gaussian-splatting)
- Input 
  - **First M static** multiview monocular video frames $\{I_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W \times 3}$
  - Corresponding monocular depth maps $\{D_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W}$ 
  - 3D initial fused point cloud $\mathcal{P} \in \mathbb{R}^{N_{init} \times 3}$ with **first M static** video frames 
  - Camera extrinsics(GT for `sapien`, VGGT estimate for `realscan`) $\{E_t\}_{t=1}^M$, (extrinsic matrix $ E = P^{-1} \in \mathbb{R}^{4 \times 4}$) for each selected frame 
  - Camera intrinsics(GT for `sapien`, VGGT estimate for `realscan`) $K \in \mathbb{R}^{3 \times 3}$
- Output: N Gaussian primitives $\mathcal{G}=\{G_i^c\}_{i=1}^N$, and each Gaussian primitive $\mathcal{G}^c_i$ has the following parameters $\Theta=\{\theta_i\}_{i=1}^N$ where $\theta_i=\{\mu_i, r_i, s_i, \sigma_i, h_i\}$($\Theta=\{\mathcal{M},\mathcal{R},\mathcal{S},\sigma,\mathcal{H}\}$):
   - mean coordinate $\mu_i^c \in \mathbb{R}^3$
   - quaternion rotation $r_i^c \in \mathbb{R}^4$
   - scale vector $s_i^c \in \mathbb{R}^{3}$
   - opacity $\sigma_i^c \in \mathbb{R}$
   - spherical harmonics coefficients $h_i^c \in \mathbb{R}^{48}$

7. Based on 3D tracking information, conduct [motion analysis](./formulations.md#motion-analysis) and [motion clustering](./formulations.md#motion-clustering). Meanwhile, [compute part radial extent](./formulations.md#part-radial-extent) 
- Input
  - $X \in \mathbb{R}^{(T-M)\times P \times 3}$
- Output 
  - the priors of articulation parameters $\Psi$
    - articulation axis $\{d_k\} \in \mathbb{R}^3$
    - articulation origin $\{o_k\} \in \mathbb{R}^3$   
  - the priors of segmentation parameters $\Phi$
    - part center $\{c_k\} \in \mathbb{R}^3$
    - part radial extent $\{\lambda_k\} \in \mathbb{R}$ 


8. **Segmentation module computation**
- Input
  - segmentation module $S_{\Phi}$ with parameters $\Phi$:
    - part center $\{c_k\} \in \mathbb{R}^3$  
    - part radial extent $\{\lambda_k\} \in \mathbb{R}$  
    - quaternion rotation $v_k \in \mathbb{R}^4$ for each part $k=2,...,K$

- Computation
  - [segmentation module forward](./formulations.md#segmentation-module-forward)  

- Output 
  - the per-Gaussian part assignment probabilitiy vector $m=\{m_i\}_{i=1}^N$, with $m_i=[m_{i,1},\cdots, m_{i,K}]$  


9. **Articulation module computation**
For time $t=1,...,T$, compute joint states $\theta_t$ from the [time model](./model.md#time-model) of Articulation Module
refine articulation axis $\{d_k\}$ and articulation origin $\{o_k\}$ 
- Input
  - articulation axis $\{d_k\} \in \mathbb{R}^3$
  - articulation origin $\{o_k\} \in \mathbb{R}^3$
- Computation
  - [articulation module forward](./formulations.md#articulation-module-forward)
- Output
  - joint states $\theta_t$
  - dual quaternion $q_k=q_{k,r}+\epsilon q_{k,d}$ for each movable part $k=2,\cdots,K$ with [direct computation](./formulations.md#quaternion-computation)


10.  Perform **Dual Quaternion Linear Blending (DQLB)**
- Input
   - per-Gaussian part assignment probabilitiy vector $m=\{m_i\}_{i=1}^N$, and $m_i=[m_{i,0},\cdots, m_{i,K-1}] \in \mathbb{R}^K$
- Output
   - $q_{g,i}^t=\sum\limits_{k=1}^K m_{i,k}q_k^t$ for all Gaussian primitives $i=1,\cdots,N$
   - normalized dual quaternion $\hat{q}_{g,i}^t=\frac{q_{g,i}^t}{||q_{g,i}^t||}$

11. Update the Gaussian primitive parameters $\Theta^t$ with $t=1,\cdots,T$
- Input 
  - normalized dual quaternion $\hat{q}_{g,i}^t$ for all Gaussian primitives $i=1,\cdots,N$
- Computation
  - [Derive rotation matrix](./formulations.md#quaternion-to-rotation-matrix) and get rotation matrix $R_i^t$
  - $\tilde{t}_i=[0,t_i]=2(\hat{q}_{g,i,d} \otimes \hat{q}_{g,i,r}^*)$ 
- Output
  - updated position of gaussian primitive $\mu_i^t=R_i^t \cdot \mu_i^c + t_i$
  - updated rotation quaternion of gaussian primitive $r_i^t=\hat{q}_{i,r}^t \otimes r_i^c$
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
    - position $\mu_i^t$
    - rotation $r_i^t$
    - scale $s_i^c$
    - opacity $\sigma_i^c$ 
    - spherical harmonics coefficients $h_i^c$

12.  Jointly optimize all parameters 
- Input
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
  - camera intrinsics $\{K_t\}_{t=1}^T$ 
  - camera extrinsics $\{E_t\}_{t=1}^T$
- Computation
  - Jointly optimize the following parameters
    - $\Theta_i^t$, with $i=1,\cdots,N$, $t=1,\cdots,T$ 
      - $\mu_i^t$ 
      - $r_i^t$
      - $s_i^c$
      - $\sigma_i^c$
      - $h_i^c$
    - $\Phi$, with $k=1,\cdots,K$
      - $c_k$
      - $\lambda_k$
      - $v_k$
      - parameters for **two** Progressive Band Hash Grid
      - parameters for **two** fully-connected MLP
    - $\Psi$, with $k=2,\cdots,K$
      - $d_k$
      - $o_k$
      - parameters for **K-1** time model MLP
- loss function 
  - $\mathcal{L}=\mathcal{L}_{rgb}+\mathcal{L}_{depth}+\mathcal{L}_{reg}+\lambda_{c2o}\mathcal{L}_{c2o}$ 
    - $\mathcal{L}_{rgb}=(1-\lambda_{SSIM})\mathcal{L}_1(\hat{I}_t, I_t)+\lambda_{SSIM}\mathcal{L}_{D-SSIM}(\hat{I}_t, I_t)$
    - $\mathcal{L}_{depth}=\frac{1}{\lVert V \rVert} \sum\limits_{t=1}^T log(1+\lVert \hat{D}_t - D_t \rVert)$ where $V$ is the set of all valid depth pixels
    - $\mathcal{L}_{reg}=0.1 MSE(\bar{c_k},c_k)$
    - $\mathcal{L}_{c2o}=\frac{1}{\lVert B \rVert} M_{i,t}\lVert X_{i,t} -F(X_{i,0},t) \rVert ^2$
- Output
  - updated canonical Gaussian Primitives $\{\mathcal{G}^c\}$
  - updated deformed Gaussian Primitives $\{\mathcal{G}^t\}_{t=1}^T$

## step 13
Render the Gaussian images with camerea extrinsics and intrinsics by [Gaussian Rendering](./formulations.md#gaussian-rendering) to derive estimated RGB images and depth maps, and compute evaluation metrics
- Input
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
  - camera intrinsics $\{K_t\}_{t=1}^T$ 
  - camera extrinsics $\{E_t\}_{t=1}^T$
- Computation
  - Render the Gaussian images for all camera Extrinsics $\{E_t\}_{t=1}^T$ by [Gaussian Rendering](./formulations.md#gaussian-rendering)
- Output
  - predicted images $\{\hat{I_t}\}$
  - predicted depth maps $\{\hat{D_t}\}$
  - evaluation metrics
    - chamfer distance loss for whole, static and dynamic parts
    - articulation error mean+std
    - joint state error mean+std


## step 14
Combine all rendered images and map back to the video
- Input
  - predicted images $\{\hat{I_t}\}$
  - predicted depth maps $\{\hat{D_t}\}$
- Output
  - predicted RGB video $\hat{\mathcal{I}}$
  - predicted depth video $\hat{\mathcal{D}}$ 
 

## step 15
Map from 3D Gaussian Primitives into urdf files
- Input
  - Canonical Gaussian Primitives $\{\mathcal{G}^c\}$
  - Segmentation Module $S_{\Phi}$
  - Articulation Module $\Psi$
- Output
  - part meshes
  - joint states per frame
  - generated urdf file

# ArtTrans pipeline
## step 1