# Environment setup pipeline

If packed environment exists
```bash
# change to the actual path
mkdir -p /research/cvl-ylu174/Anaconda3/envs/videoartgs
tar -xzf ~/research/VideoArtGS/videoartgs.tar.gz -C /research/cvl-ylu174/Anaconda3/envs/videoartgs
source /research/cvl-ylu174/Anaconda3/envs/videoartgs/bin/activate   
conda-unpack
```


# step 1: create environment
```bash
cd $(git rev-parse --show-toplevel)
# bash ./install.sh
conda create -n videoartgs python=3.10 -y

conda activate videoartgs
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 "xformers>=0.0.27" --index-url https://download.pytorch.org/whl/cu124
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
pip install -r requirements.txt
pip install "protobuf<5" diffusers yacs ninja nvitop

# additional tools
pip install "setuptools<70" wheel
conda install git -y
conda install -c conda-forge ffmpeg -y
conda install -c conda-forge pv -y

# continue
pip install git+https://github.com/facebookresearch/pytorch3d.git@stable --no-build-isolation
# if not working, use
MAX_JOBS=4 pip install "git+ssh://git@github.com/facebookresearch/pytorch3d.git" --no-build-isolation -v

pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch --no-build-isolation
# if not working, change TCNN_CUDA_ARCHITECTURES with actual CUDA version, make sure nvcc is enabled
TCNN_CUDA_ARCHITECTURES=90 MAX_JOBS=8 python -m pip install "git+ssh://git@github.com/NVlabs/tiny-cuda-nn.git#subdirectory=bindings/torch" --no-build-isolation -v

# build pointnet_lib for nearest farthest point sampling
cd utils/pointnet_lib
python setup.py install
cd ../..

# compile pointops2
cd third_party/TAPIP3D/third_party/pointops2
LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH python setup.py install
cd ../../../..

cd $(git rev-parse --show-toplevel)
git clone https://github.com/nv-tlabs/PartField.git third_party/PartField
rm -rf third_party/PartField/.git

# notice: use gcc>10, cuda 12.5
# gslpat
pip install git+https://github.com/nerfstudio-project/gsplat.git --no-build-isolation
# if not working, use
MAX_JOBS=4 python -m pip install \
  --no-cache-dir \
  --no-build-isolation \
  "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3"

# simple-knn
pip install git+https://gitlab.inria.fr/bkerbl/simple-knn.git --no-build-isolation

# if not working, use
MAX_JOBS=4 pip install git+ssh://git@https://gitlab.inria.fr/bkerbl/simple-knn.git --no-build-isolation

# tool preprocessing
pip install openai
```
Meanwhile, set up the external hardware environment
```bash
which nvcc && nvcc --version # ensure nvcc is enabled
echo "export CUDA_HOME=$CONDA_PREFIX" >> ~/.bashrc   
echo "export TCNN_CUDA_ARCHITECTURES=90" >> ~/.bashrc # use the actual CUDA architecture based on hardware devices
source ~/.bashrc
```

# step 2: data preparation
```bash
cd $(git rev-parse --show-toplevel)
pip install -U "huggingface_hub[cli]"
if [[ ":$PATH:" != *":$CONDA_PREFIX/bin:"* ]]; then
    export PATH="$CONDA_PREFIX/bin:$PATH"
fi
## download the dataset
hf download YuLiu/VideoArtGS-Data --repo-type dataset --local-dir ./data 

## reconstruct the dataset folder
cd "$(git rev-parse --show-toplevel)/data"
unzip -q VideoArtGS-20.zip
unzip -q realscan.zip
unzip -q v2a.zip

mkdir -p videoartgs
mv realscan videoartgs/
mv VideoArtGS-20 videoartgs/sapien
mkdir sapien
mv *_joint_*_bg_view_* sapien/

cd "$(git rev-parse --show-toplevel)/data"
rm -rf *.zip && rm -rf sapien/
mkdir -p v2a/sapien && mv v2a/*_joint_*_bg_view_* v2a/sapien/

### alternatively
cd "$(git rev-parse --show-toplevel)/SLURM_execution/SLURM_script"
sbatch data_prepare.sh
```

# middle step: preprocess the script
```bash
cd "$(git rev-parse --show-toplevel)/data/videoartgs/realscan"
ls -1 | sed "s/.*/'&'/" | paste -sd " " | sed 's/,/, /g'
# do the similar for other subset
```

download PAT model checkpoint
```bash
cd "$(git rev-parse --show-toplevel)"
mkdir -p particulate/model_ckpt
wget -O particulate/model_ckpt/model_objaverse.pt \
    https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/main/model_objaverse.ckpt

wget -O particulate/model_ckpt/pat_model.pt \
    https://huggingface.co/rayli/Particulate/resolve/main/model.pt
```

Download particulate and Partfield repository
```bash
cd "$(git rev-parse --show-toplevel)"
git clone https://github.com/nv-tlabs/PartField.git && cd PartField && rm -rf .git
git clone https://github.com/RuiningLi/particulate.git && cd particulate && rm -rf .git
```


# step 3: train
select 
- 1 for `videoartgs_sapien` dataset
- 2 for `videoartgs_realscan` dataset
- 3 for `v2a_sapien` dataset
swap the following `1` with `2` or `3` to select the dataset
```bash
cd "$(git rev-parse --show-toplevel)"
echo "Running init_cano.sh"
bash scripts/init_cano.sh 1
echo "Running init_deform.sh"  
bash scripts/init_deform.sh 1
echo "Running train.sh"
bash scripts/train.sh 1
```
alternatively, use SLURM script to run the training
```bash
cd "$(git rev-parse --show-toplevel)/SLURM_execution/SLURM_script"
sbatch train.sh 1
```

## notice
Do the following switch before running the scripts for `scripts/init_cano.sh`, `scripts/init_deform.sh`, and `scripts/train.sh`:
- VideoArtGS-20: select `videoartgs` dataset, and comment `v2a` part
- Video2Articulation-S: select `v2a` dataset, and comment `videoartgs` part


# step 4: render and evaluate
```bash
cd "$(git rev-parse --show-toplevel)"
echo "Running render.sh"
bash scripts/render.sh 1
echo "Running eval.sh"
bash scripts/eval.sh 1
```
alternatively, use SLURM script to run the training
```bash
cd "$(git rev-parse --show-toplevel)/SLURM_execution/SLURM_script"
JOB1_ID=$(sbatch --parsable render.sh 1)
sbatch --parsable --dependency=afterok:$JOB1_ID eval.sh 1
```

# step 5: visualization
## download checkpoints for TAPIP3D
```bash
cd "$(git rev-parse --show-toplevel)"
mkdir -p third_party/TAPIP3D/checkpoints
cd third_party/TAPIP3D/checkpoints
wget https://huggingface.co/zbww/tapip3d/resolve/main/tapip3d_final.pth
```


```bash
cd $(git rev-parse --show-toplevel)

mkdir -p logs
for d in data/videoartgs/realscan/*/; do
    obj=$(basename "$d")
    if [[ -f "$d/filtered_vis.npz" ]]; then
        echo "[skip] $obj already done"
        continue
    fi
    echo "=== $obj ===" | tee -a logs/extract_realscan.log
    python data_tools/extract_tapip3d_track.py \
        --data_dir ./data/videoartgs/realscan \
        --video_name "$obj" \
        --reprocess 2>&1 | tee -a logs/extract_realscan.log
done
```

alternatively, use SLURM script to run the visualization
```bash
cd "$(git rev-parse --show-toplevel)/SLURM_execution/SLURM_script"
sbatch visualization.sh
```
## then get the visualization results
```bash
cd "$(git rev-parse --show-toplevel)/vis_utils"
python vis_init.py
jupyter nbconvert --to notebook --execute --inplace vis_videoartgs.ipynb
```

# step 6: export URDF and USD files
```bash
cd "$(git rev-parse --show-toplevel)"
# export URDF files
python vis_utils/json2urdf.py \
    --dataset videoartgs \
    --input_dir outputs \
    --output_dir outputs/urdf \
    --subset sapien \
    --model_name final \
    --scenes all
```

install blender and render glb files
```bash
wget https://download.blender.org/release/Blender3.6/blender-3.6.5-linux-x64.tar.xz
mkdir -p blender && tar -xvf blender-3.6.5-linux-x64.tar.xz -C blender --strip-components=1 && rm -rf blender-3.6.5-linux-x64.tar.xz
cd "$(git rev-parse --show-toplevel)"

# export glb files
../blender/blender -b -P vis_utils/ply2glb.py \
    --dataset videoartgs \
    --input_dir outputs \
    --output_dir outputs/glb \
    --subset sapien \
    --model_name final \
    --scenes all 

# alternatively, because of potential OOM
cd "$(git rev-parse --show-toplevel)/SLURM_execution/SLURM_script"
sbatch export_glb.sh
```

## step 7: visualize 3D reconstructed mesh/ply/urdf
```bash
python vis_utils/web_viewer.py --port 8763
```