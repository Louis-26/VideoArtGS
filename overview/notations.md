# Notations

- $T$: number of frames extracted in a video(total number of frames for the given object)
- $M$: number of canonical static multiview frames
- $N_{init}$: number of points in the initial fused point cloud
- $N$: number of Gaussian Primitives
- $i$: gaussian primitive index
- $t$: frame index, or time index with different ranges

## Dataset
- $T_{sys}$: systematic prompt for GPT-4o
- $I_t$: RGB image at time $t$
- $D_t$: depth image at time $t$
- $K_t$: camera intrinsic matrix at time $t$
- $E_t$: camera extrinsic matrix at time $t$
- $M_t$: binary mask image at time $t$
- $b$: bounding box $b=[x_1, y_1, x_2, y_2] \in \mathbb{R}^4$ 

## Upstream Models
- $P$: number of tracking points in TAPIP3D output
- $X_t$: 3D tracking point set at time $t$ 
- $V_t$: Visibility mask at time $t$
- $\mathcal{P}_{cano}$: canonical fused point cloud for canonical 3D Gaussian Primitive construction


## Segmentation Module 
- $K$: part number

## Articulation Module
- $J$: number of joints, and we have $J=K-1$

## formulations
- $\gamma(\cdot)$: positional embedding function

        