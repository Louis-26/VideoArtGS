# VideoArtGS pipeline
## step 1: *VGGT* preprocessing to extract depth maps and camera intrinsics/extrinsics
Derive depth maps and camera intrinsics/extrinsics from *VGGT* from monocular multiview RGB images
- Input 
  - sapien/realscan RGB images $\{I_t\}_{t=1}^T$ 
- Output  
   - depth maps $\{D_t\}_{t=1}^T$
   - camera intrinsics, $\{K_t\}_{t=1}^T$ 
   - camera extrinsics, $\{E_t\}_{t=1}^T$ 

## step 2: *GPT-4o* inference for part number and articulation type
- Input 
  - systematic prompt $p_{sys}$
  - RGB images $\{I_t\}_{t=1}^T$
- Output
  - part number $K$ 
  - joint type $\tau_k$ with $k=2,\cdots,K$ 

## step 3: *SAM* preprocessing for  binary masks
Derive binary masks $\{M_t\}_{t=1}^T$ from *SAM2* with RGB images and annotations(bounding box or points)
- Input  
  - $\{I_t\}_{t=1}^T$
  - image bounding box $b=[x_1, y_1, x_2, y_2] \in \mathbb{R}^4$ 
- Output
  - binary masks $\{M_t\}_{t=1}^T$ 

## step 4: *TAPIP3D* preperocessing for tracking trajectories extraction
compute 3D tracking trajectories from *TAPIP3D*
- Input 
  - $\{I_t\}_{t=M+1}^T$
  - sample number $P$
- Output
  - $\{X_t\}_{t=M+1}^T \in \mathbb{R}^{(T-M) \times P \times 3}$, with $X_t=\{X_{i,t}\}_{i=1}^P \in \mathbb{R}^{P \times 3}$  

## step 5: fused point cloud construction
[Construct fused point cloud](./formulations.md#fused-point-  cloud-construction) $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$ from first M static multiview frames, depth maps, camera intrinsics and extrinsics, and mask images
- Input 
  - RGB images $\{I_t\}_{t=1}^M$
  - Depth maps $\{D_t\}_{t=1}^M$
  - camera intrinsics $\{K_t\}_{t=1}^M$ 
  - camera extrinsics $\{E_t\}_{t=1}^M$ 
  - mask images $\{M_t\}_{t=1}^M$
- Output
  - $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$

## step 6: canonical 3D Gaussian Splatting
Construct [**canonical 3DGS**](./formulations.md#3d-gaussian-splatting)
- Input 
  - **First M static** multiview monocular video frames $\{I_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W \times 3}$
  - Corresponding monocular depth maps $\{D_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W}$ 
  - 3D initial fused point cloud $\mathcal{P}_{cano} \in \mathbb{R}^{N_{init} \times 3}$ with **first M static** video frames 
  - Camera extrinsics(GT for `sapien`, VGGT estimate for `realscan`) $\{E_t\}_{t=1}^M$, (extrinsic matrix $ E = P^{-1} \in \mathbb{R}^{4 \times 4}$) for each selected frame 
  - Camera intrinsics(GT for `sapien`, VGGT estimate for `realscan`) $K \in \mathbb{R}^{3 \times 3}$
- Output: N Gaussian primitives $\mathcal{G}=\{G_i^c\}_{i=1}^N$, and each Gaussian primitive $\mathcal{G}^c_i$ has the following parameters $\Theta=\{\theta_i\}_{i=1}^N$ where $\theta_i=\{\mu_i, r_i, s_i, \sigma_i, h_i\}$($\Theta=\{\mathcal{M},\mathcal{R},\mathcal{S},\sigma,\mathcal{H}\}$):
   - mean coordinate $\mu_i^c \in \mathbb{R}^3$
   - quaternion rotation $r_i^c \in \mathbb{R}^4$
   - scale vector $s_i^c \in \mathbb{R}^{3}$
   - opacity $\sigma_i^c \in \mathbb{R}$
   - spherical harmonics coefficients $h_i^c \in \mathbb{R}^{48}$


## step 7: motion analysis and clustering
Based on 3D tracking information, conduct [motion analysis](./formulations.md#motion-analysis) and [motion clustering](./formulations.md#motion-clustering). Meanwhile, [compute part radial extent](./formulations.md#part-radial-extent) 
- Input
  - $X \in \mathbb{R}^{(T-M)\times P \times 3}$
- Output 
  - the priors of articulation parameters $\Psi$
    - articulation axis $\{d_k\} \in \mathbb{R}^3$
    - articulation origin $\{o_k\} \in \mathbb{R}^3$   
  - the priors of segmentation parameters $\Phi$
    - part center $\{c_k\} \in \mathbb{R}^3$
    - part radial extent $\{\lambda_k\} \in \mathbb{R}^3$ 

## step 8: segmentation/articulation parameters prior injection
**Segmentation module computation**
- Input
  - segmentation module $S_{\Phi}$ with parameters $\Phi$:
    - part center $\{c_k\} \in \mathbb{R}^3$  
    - part radial extent $\{\lambda_k\} \in \mathbb{R}^3$  
    - quaternion rotation $v_k \in \mathbb{R}^4$ for each part $k=2,...,K$

- Computation
  - [segmentation module forward](./formulations.md#segmentation-module-forward)  

- Output 
  - the per-Gaussian part assignment probabilitiy vector $m=\{m_i\}_{i=1}^N$, with $m_i=[m_{i,1},\cdots, m_{i,K}]$  

## step 9: joint states and quaternion computation
**Articulation module computation**
For time $t=1,...,T$, compute joint states $\theta_t$ from the [time model](./model.md#time-model) of Articulation Module
refine articulation axis $\{d_k\}$ and articulation origin $\{o_k\}$ 
- Input
  - time index t, $t=1,...,T$
  - articulation axis $\{d_k\} \in \mathbb{R}^3$
  - articulation origin $\{o_k\} \in \mathbb{R}^3$
- Computation
  - [articulation module forward](./formulations.md#articulation-module-forward)
- Output
  - joint states $\theta_t$
  - dual quaternion $q_k=q_{k,r}+\epsilon q_{k,d}$ for each movable part $k=2,\cdots,K$ with [direct computation](./formulations.md#quaternion-computation)

## step 10: dual quaternion linear blending for each gaussian
Perform **Dual Quaternion Linear Blending (DQLB)**
- Input
   - per-Gaussian part assignment probabilitiy vector $m=\{m_i\}_{i=1}^N$, and $m_i=[m_{i,1},\cdots, m_{i,K}] \in \mathbb{R}^K$
- Output
   - $q_{g,i}^t=\sum\limits_{k=1}^K m_{i,k}q_k^t$ for all Gaussian primitives $i=1,\cdots,N$
   - normalized dual quaternion $\tilde{q}_{g,i}^t=\frac{q_{g,i}^t}{||q_{g,i}^t||}$

## step 11: quaternion computation forward upon each gaussian primitive
Update the Gaussian primitive parameters $\Theta^t$ with $t=1,\cdots,T$
- Input 
  - normalized dual quaternion $\tilde{q}_{g,i}^t$ for all Gaussian primitives $i=1,\cdots,N$
- Computation
  - [Derive rotation matrix](./formulations.md#quaternion-to-rotation-matrix) and get rotation matrix $R_i^t$
  - $\tilde{t}_i=[0,t_i]=2(\tilde{q}_{g,i,d} \otimes \tilde{q}_{g,i,r}^*)$ 
- Output
  - updated position of gaussian primitive $\mu_i^t=R_i^t \cdot \mu_i^c + t_i$
  - updated rotation quaternion of gaussian primitive $r_i^t=\tilde{q}_{g,i,r}^t \otimes r_i^c$
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
    - position $\mu_i^t$
    - rotation $r_i^t$
    - scale $s_i^c$
    - opacity $\sigma_i^c$ 
    - spherical harmonics coefficients $h_i^c$

## step 12: joint optimization of all parameters
Jointly optimize all parameters 
- Input
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
  - camera intrinsics $\{K_t\}_{t=1}^T$ 
  - camera extrinsics $\{E_t\}_{t=1}^T$
- Computation
  - Jointly optimize the following parameters
    - $\Theta_i^c$, with $i=1,\cdots,N$,
      - $\mu_i^c$ 
      - $r_i^c$
      - $s_i^c$
      - $\sigma_i^c$
      - $h_i^c$
    - $\Phi$, with $k=1,\cdots,K$
      - $c_k$
      - $\lambda_k$
      - $v_k$
      - parameters for **two** Progressive Band Hash Grid($H_{static}$ and $H_{dynamic}$)
        - 
      - parameters for **two** fully-connected MLP($MLP_{static}$ and $MLP_{dynamic}$)
    - $\Psi$, with $k=2,\cdots,K$
      - $d_k$
      - $o_k$
      - parameters for **K-1** time model MLP
- loss function 
  - $\mathcal{L}=\mathcal{L}_{rgb}+\mathcal{L}_{depth}+\mathcal{L}_{reg}+\lambda_{c2o}\mathcal{L}_{c2o}$ 
    - $\mathcal{L}_{rgb}=(1-\lambda_{SSIM})\mathcal{L}_1(\hat{I}_t, I_t)+\lambda_{SSIM}\mathcal{L}_{D-SSIM}(\hat{I}_t, I_t)$
    - $\mathcal{L}_{depth}=\frac{1}{|V|} \sum\limits_{p \in V} \log(1+ |\hat{D}_t(p) - D_t(p)|)$ where $V$ is the set of all valid depth pixels
    - $\mathcal{L}_{reg}=0.1 MSE(\bar{c_k},c_k)$
    - $\mathcal{L}_{c2o}=\frac{1}{|\mathcal{B_{valid}}|} \sum\limits_{(i,t) \in B_{valid}}V_{i,t}\lVert X_{i,t} -F(X_{i,0},t) \rVert _2$
- Output
  - updated canonical Gaussian Primitives $\{\mathcal{G}^c\}$
  - updated deformed Gaussian Primitives $\{\mathcal{G}^t\}_{t=1}^T$
  - updated $S_\Phi$
  - updated $\Psi$

## step 13: render and evaluation 
Render the Gaussian images with camera extrinsics and intrinsics by [Gaussian Rendering](./formulations.md#gaussian-rendering) to derive estimated RGB images and depth maps, and compute evaluation metrics
- Input
  - Canonical Gaussian primitive $\mathcal{G}^c$
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
  - camera intrinsics $\{K_t\}_{t=1}^T$ 
  - camera extrinsics $\{E_t\}_{t=1}^T$
  - Segmentation Module $S_\Phi$, Articulation Module $\Psi$
- Computation
  - Render the Gaussian images for all camera Extrinsics $\{E_t\}_{t=1}^T$ by [Gaussian Rendering](./formulations.md#gaussian-rendering)
  - per-part TSDF mesh extraction, joint parameter export, and evaluation metrics computation
- Output
  - predicted images $\{\hat{I_t}\}$
  - predicted depth maps $\{\hat{D_t}\}$
  - meshes for each part and combined meshes for all parts
  - consolidated joint states(joint_value.npy)
  - articulation parameters(joint_info.json)
  - evaluation metrics
    - chamfer distance loss for whole, static and dynamic parts
    - articulation error mean+std
    - joint state error mean+std


## step 14: video/gif recosnstruction
Combine all rendered images and map back to the video
- Input
  - predicted images $\{\hat{I_t}\}$
  - predicted depth maps $\{\hat{D_t}\}$
- Output
  - predicted RGB video $\hat{\mathcal{I}}$
  - predicted depth video $\hat{\mathcal{D}}$ 


## step 15: Assemble part meshes and joint parameters into URDF/GLB files
- Input
  - part meshes
  - articulation parameters(joint_info.json)
  - joint states per frame(joint_value.npy)
- Output
  - part glb files
  - generated urdf file(SCENE_NAME.urdf,SCENE_NAME_glb.urdf)


# ArtTrans pipeline
## step 1: *VGGT* preprocessing to extract depth maps and camera intrinsics/extrinsics
Derive depth maps and camera intrinsics/extrinsics from *VGGT* from monocular multiview RGB images
- Input 
  - sapien/realscan RGB images $\{I_t\}_{t=1}^T$ 
- Output  
   - depth maps $\{D_t\}_{t=1}^T$
   - camera intrinsics, $\{K_t\}_{t=1}^T$ 
   - camera extrinsics, $\{E_t\}_{t=1}^T$ 

## step 2: *GPT-4o* inference for part number and articulation type
- Input 
  - systematic prompt $p_{sys}$
  - RGB images $\{I_t\}_{t=1}^T$
- Output
  - part number $K$ 
  - joint type $\tau_k$ with $k=2,\cdots,K$ 

## step 3: *SAM* preprocessing for  binary masks
Derive binary masks $\{M_t\}_{t=1}^T$ from *SAM2* with RGB images and annotations(bounding box or points)
- Input  
  - $\{I_t\}_{t=1}^T$
  - image bounding box $b=[x_1, y_1, x_2, y_2] \in \mathbb{R}^4$ 
- Output
  - binary masks $\{M_t\}_{t=1}^T$ 

## step 4: *TAPIP3D* preperocessing for tracking trajectories extraction
compute 3D tracking trajectories from *TAPIP3D*
- Input 
  - $\{I_t\}_{t=M+1}^T$
  - sample number $P$
- Output
  - $\{X_t\}_{t=M+1}^T \in \mathbb{R}^{(T-M) \times P \times 3}$, with $X_t=\{X_{i,t}\}_{i=1}^P \in \mathbb{R}^{P \times 3}$  

## step 5: fused point cloud construction
[Construct fused point cloud](./formulations.md#fused-point-  cloud-construction) $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$ from first M static multiview frames, depth maps, camera intrinsics and extrinsics, and mask images
- Input 
  - RGB images $\{I_t\}_{t=1}^M$
  - Depth maps $\{D_t\}_{t=1}^M$
  - camera intrinsics $\{K_t\}_{t=1}^M$ 
  - camera extrinsics $\{E_t\}_{t=1}^M$ 
  - mask images $\{M_t\}_{t=1}^M$
- Output
  - $\mathcal{P}_{cano}={(x_i,c_i,n_i)}_{i=1}^{N_{init}}$

## step 6: canonical 3D Gaussian Splatting
Construct [**canonical 3DGS**](./formulations.md#3d-gaussian-splatting)
- Input 
  - **First M static** multiview monocular video frames $\{I_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W \times 3}$
  - Corresponding monocular depth maps $\{D_t\}_{t=1}^M \in \mathbb{R}^{M \times H \times W}$ 
  - 3D initial fused point cloud $\mathcal{P}_{cano} \in \mathbb{R}^{N_{init} \times 3}$ with **first M static** video frames 
  - Camera extrinsics(GT for `sapien`, VGGT estimate for `realscan`) $\{E_t\}_{t=1}^M$, (extrinsic matrix $ E = P^{-1} \in \mathbb{R}^{4 \times 4}$) for each selected frame 
  - Camera intrinsics(GT for `sapien`, VGGT estimate for `realscan`) $K \in \mathbb{R}^{3 \times 3}$
- Output: N Gaussian primitives $\mathcal{G}=\{G_i^c\}_{i=1}^N$, and each Gaussian primitive $\mathcal{G}^c_i$ has the following parameters $\Theta=\{\theta_i\}_{i=1}^N$ where $\theta_i=\{\mu_i, r_i, s_i, \sigma_i, h_i\}$($\Theta=\{\mathcal{M},\mathcal{R},\mathcal{S},\sigma,\mathcal{H}\}$):
   - mean coordinate $\mu_i^c \in \mathbb{R}^3$
   - quaternion rotation $r_i^c \in \mathbb{R}^4$
   - scale vector $s_i^c \in \mathbb{R}^{3}$
   - opacity $\sigma_i^c \in \mathbb{R}$
   - spherical harmonics coefficients $h_i^c \in \mathbb{R}^{48}$

## step 7: part articulation transformer training
base model: trained part articulation transformer from [link](https://huggingface.co/rayli/Particulate/blob/main/model.pt)
- Input

- Output


## step 8: part articulation transformer inference
Derive segmentationarticulation parameters 
- Input
  - $X \in \mathbb{R}^{(T-M)\times P \times 3}$
  - normal vectors $n_i \in \mathbb{R}^3$ for each point $i$
  - PartField feature(from PartField)
  - Depth features(from VGGT extraction)
  - Tracking features(from TAPIP3D)
- Output 
  - the priors of articulation parameters $\Psi$
    - motion type $\{\tau_k\} \in \mathbb{R}^4$
    - articulation axis $\{d_k\} \in \mathbb{R}^3$
    - articulation origin $\{o_k\} \in \mathbb{R}^3$   
  - the priors of segmentation parameters $\Phi$
    - part center $\{c_k\} \in \mathbb{R}^3$
    - part radial extent $\{\lambda_k\} \in \mathbb{R}^3$ 

## step 9: segmentation/articulation parameters prior injection
**Segmentation module computation**
- Input
  - segmentation module $S_{\Phi}$ with parameters $\Phi$:
    - part center $\{c_k\} \in \mathbb{R}^3$  
    - part radial extent $\{\lambda_k\} \in \mathbb{R}^3$  
    - quaternion rotation $v_k \in \mathbb{R}^4$ for each part $k=2,...,K$

- Computation
  - [segmentation module forward](./formulations.md#segmentation-module-forward)  

- Output 
  - the per-Gaussian part assignment probabilitiy vector $m=\{m_i\}_{i=1}^N$, with $m_i=[m_{i,1},\cdots, m_{i,K}]$  

## step 10: joint states and quaternion computation
**Articulation module computation**
For time $t=1,...,T$, compute joint states $\theta_t$ from the [time model](./model.md#time-model) of Articulation Module
refine articulation axis $\{d_k\}$ and articulation origin $\{o_k\}$ 
- Input
  - time index t, $t=1,...,T$
  - articulation axis $\{d_k\} \in \mathbb{R}^3$
  - articulation origin $\{o_k\} \in \mathbb{R}^3$
- Computation
  - [articulation module forward](./formulations.md#articulation-module-forward)
- Output
  - joint states $\theta_t$
  - dual quaternion $q_k=q_{k,r}+\epsilon q_{k,d}$ for each movable part $k=2,\cdots,K$ with [direct computation](./formulations.md#quaternion-computation)

## step 11: dual quaternion linear blending for each gaussian
Perform **Dual Quaternion Linear Blending (DQLB)**
- Input
   - per-Gaussian part assignment probabilitiy vector $m=\{m_i\}_{i=1}^N$, and $m_i=[m_{i,1},\cdots, m_{i,K}] \in \mathbb{R}^K$
- Output
   - $q_{g,i}^t=\sum\limits_{k=1}^K m_{i,k}q_k^t$ for all Gaussian primitives $i=1,\cdots,N$
   - normalized dual quaternion $\tilde{q}_{g,i}^t=\frac{q_{g,i}^t}{||q_{g,i}^t||}$

## step 12: quaternion computation forward upon each gaussian primitive
Update the Gaussian primitive parameters $\Theta^t$ with $t=1,\cdots,T$
- Input 
  - normalized dual quaternion $\tilde{q}_{g,i}^t$ for all Gaussian primitives $i=1,\cdots,N$
- Computation
  - [Derive rotation matrix](./formulations.md#quaternion-to-rotation-matrix) and get rotation matrix $R_i^t$
  - $\tilde{t}_i=[0,t_i]=2(\tilde{q}_{g,i,d} \otimes \tilde{q}_{g,i,r}^*)$ 
- Output
  - updated position of gaussian primitive $\mu_i^t=R_i^t \cdot \mu_i^c + t_i$
  - updated rotation quaternion of gaussian primitive $r_i^t=\tilde{q}_{g,i,r}^t \otimes r_i^c$
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
    - position $\mu_i^t$
    - rotation $r_i^t$
    - scale $s_i^c$
    - opacity $\sigma_i^c$ 
    - spherical harmonics coefficients $h_i^c$

## step 13: joint optimization of all parameters
Jointly optimize all parameters 
- Input
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
  - camera intrinsics $\{K_t\}_{t=1}^T$ 
  - camera extrinsics $\{E_t\}_{t=1}^T$
- Computation
  - Jointly optimize the following parameters
    - $\Theta_i^c$, with $i=1,\cdots,N$,
      - $\mu_i^c$ 
      - $r_i^c$
      - $s_i^c$
      - $\sigma_i^c$
      - $h_i^c$
    - $\Phi$, with $k=1,\cdots,K$
      - $c_k$
      - $\lambda_k$
      - $v_k$
      - parameters for **two** Progressive Band Hash Grid($H_{static}$ and $H_{dynamic}$)
        - 
      - parameters for **two** fully-connected MLP($MLP_{static}$ and $MLP_{dynamic}$)
    - $\Psi$, with $k=2,\cdots,K$
      - $d_k$
      - $o_k$
      - parameters for **K-1** time model MLP
- loss function 
  - $\mathcal{L}=\mathcal{L}_{rgb}+\mathcal{L}_{depth}+\mathcal{L}_{reg}+\lambda_{c2o}\mathcal{L}_{c2o}$ 
    - $\mathcal{L}_{rgb}=(1-\lambda_{SSIM})\mathcal{L}_1(\hat{I}_t, I_t)+\lambda_{SSIM}\mathcal{L}_{D-SSIM}(\hat{I}_t, I_t)$
    - $\mathcal{L}_{depth}=\frac{1}{|V|} \sum\limits_{p \in V} \log(1+ |\hat{D}_t(p) - D_t(p)|)$ where $V$ is the set of all valid depth pixels
    - $\mathcal{L}_{reg}=0.1 MSE(\bar{c_k},c_k)$
    - $\mathcal{L}_{c2o}=\frac{1}{|\mathcal{B_{valid}}|} \sum\limits_{(i,t) \in B_{valid}}V_{i,t}\lVert X_{i,t} -F(X_{i,0},t) \rVert _2$
- Output
  - updated canonical Gaussian Primitives $\{\mathcal{G}^c\}$
  - updated deformed Gaussian Primitives $\{\mathcal{G}^t\}_{t=1}^T$
  - updated $S_\Phi$
  - updated $\Psi$

## step 14: render and evaluation 
Render the Gaussian images with camera extrinsics and intrinsics by [Gaussian Rendering](./formulations.md#gaussian-rendering) to derive estimated RGB images and depth maps, and compute evaluation metrics
- Input
  - Canonical Gaussian primitive $\mathcal{G}^c$
  - deformed Gaussian primitive $\mathcal{G}^t=\{G_i^t\}_{i=1}^N$ with updated parameters $\Theta^t$
  - camera intrinsics $\{K_t\}_{t=1}^T$ 
  - camera extrinsics $\{E_t\}_{t=1}^T$
  - Segmentation Module $S_\Phi$, Articulation Module $\Psi$
- Computation
  - Render the Gaussian images for all camera Extrinsics $\{E_t\}_{t=1}^T$ by [Gaussian Rendering](./formulations.md#gaussian-rendering)
  - per-part TSDF mesh extraction, joint parameter export, and evaluation metrics computation
- Output
  - predicted images $\{\hat{I_t}\}$
  - predicted depth maps $\{\hat{D_t}\}$
  - meshes for each part and combined meshes for all parts
  - consolidated joint states(joint_value.npy)
  - articulation parameters(joint_info.json)
  - evaluation metrics
    - chamfer distance loss for whole, static and dynamic parts
    - articulation error mean+std
    - joint state error mean+std


## step 15: video/gif recosnstruction
Combine all rendered images and map back to the video
- Input
  - predicted images $\{\hat{I_t}\}$
  - predicted depth maps $\{\hat{D_t}\}$
- Output
  - predicted RGB video $\hat{\mathcal{I}}$
  - predicted depth video $\hat{\mathcal{D}}$ 


## step 16: Assemble part meshes and joint parameters into URDF/GLB files
- Input
  - part meshes
  - articulation parameters(joint_info.json)
  - joint states per frame(joint_value.npy)
- Output
  - part glb files
  - generated urdf file(SCENE_NAME.urdf,SCENE_NAME_glb.urdf)
