import os
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
import argparse

def export_urdf(input_dir, output_dir, scene):
    meta_info = json.load(open(os.path.join(input_dir, 'joint_info.json')))
    urdf = f'<?xml version="1.0"?>\n<robot name="{scene}">\n'
    urdf += '\t<link name="base"/>\n'
    for i, item in enumerate(meta_info):
        item["visuals"][0] = item["visuals"][0]
        link_name = f'link_{i}'
        urdf += f'\t<link name="{link_name}">\n'
        if item['parent'] != -1:
            joint_limit = item['jointData']['limit']
            urdf += f'\t\t<visual>\n'
            urdf += f'\t\t\t<origin xyz="{-item["jointData"]["axis"]["origin"][0]} {-item["jointData"]["axis"]["origin"][1]} {-item["jointData"]["axis"]["origin"][2]}"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</visual>\n'
            urdf += f'\t\t<collision>\n'
            urdf += f'\t\t\t<origin xyz="{-item["jointData"]["axis"]["origin"][0]} {-item["jointData"]["axis"]["origin"][1]} {-item["jointData"]["axis"]["origin"][2]}"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</collision>\n'
            urdf += f'\t</link>\n'
            joint_type = 'revolute' if item["joint"] == 'hinge' else 'prismatic'
            urdf += f'\t<joint name="{item["name"]}" type="{joint_type}" >\n'
            urdf += f'\t\t<origin xyz="{item["jointData"]["axis"]["origin"][0]} {item["jointData"]["axis"]["origin"][1]} {item["jointData"]["axis"]["origin"][2]}" rpy="0 0 0"/>\n'
            urdf += f'\t\t<axis xyz="{item["jointData"]["axis"]["direction"][0]} {item["jointData"]["axis"]["direction"][1]} {item["jointData"]["axis"]["direction"][2]}"/>\n'
            urdf += f'\t\t<parent link="link_{item["parent"]}"/>\n'
            urdf += f'\t\t<child link="{link_name}"/>\n'
            urdf += f'\t\t<limit lower="{joint_limit["lower"]}" upper="{joint_limit["upper"]}"/>\n'
            urdf += f'\t</joint>\n'
        else:
            urdf += f'\t\t<visual>\n'
            urdf += f'\t\t\t<origin xyz="0 0 0"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</visual>\n'
            urdf += f'\t\t<collision>\n'
            urdf += f'\t\t\t<origin xyz="0 0 0"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</collision>\n'
            urdf += f'\t</link>\n'
            urdf += f'\t<joint name="joint_{i}" type="fixed" >\n'
            urdf += f'\t\t<origin rpy="1.570796326794897 0 -1.570796326794897" xyz="0 0 0"/>\n'
            urdf += f'\t\t<parent link="base"/>\n'
            urdf += f'\t\t<child link="{link_name}"/>\n'
            urdf += f'\t</joint>\n'
    urdf += '</robot>'
    with open(os.path.join(output_dir, f'{scene}.urdf'), 'w') as f:
        f.write(urdf)


def export_urdf_glb(input_dir, output_dir, scene):
    meta_info = json.load(open(os.path.join(input_dir, 'joint_info.json')))
    urdf = f'<?xml version="1.0"?>\n<robot name="{scene}">\n'
    urdf += '\t<link name="base"/>\n'
    rot = R.from_euler('xyz', [-90, 0, 0], degrees=True).as_matrix()
    for i, item in enumerate(meta_info):
        link_name = f'link_{i}'
        urdf += f'\t<link name="{link_name}">\n'
        if item['parent'] != -1:
            joint_limit = item['jointData']['limit']
            origin = np.array(item["jointData"]["axis"]["origin"])
            origin = rot @ origin
            origin = origin.tolist()
            direction = np.array(item["jointData"]["axis"]["direction"])
            direction = rot @ direction
            direction = direction.tolist()
            urdf += f'\t\t<visual>\n'
            urdf += f'\t\t\t<origin xyz="{-origin[0]} {-origin[1]} {-origin[2]}"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</visual>\n'
            urdf += f'\t\t<collision>\n'
            urdf += f'\t\t\t<origin xyz="{-origin[0]} {-origin[1]} {-origin[2]}"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</collision>\n'
            urdf += f'\t</link>\n'
            joint_type = 'revolute' if item["joint"] == 'hinge' else 'prismatic'
            urdf += f'\t<joint name="{item["name"]}" type="{joint_type}" >\n'
            urdf += f'\t\t<origin xyz="{origin[0]} {origin[1]} {origin[2]}" rpy="0 0 0"/>\n'
            urdf += f'\t\t<axis xyz="{direction[0]} {direction[1]} {direction[2]}"/>\n'
            urdf += f'\t\t<parent link="link_{item["parent"]}"/>\n'
            urdf += f'\t\t<child link="{link_name}"/>\n'
            urdf += f'\t\t<limit lower="{joint_limit["lower"]}" upper="{joint_limit["upper"]}"/>\n'
            urdf += f'\t</joint>\n'
        else:
            urdf += f'\t\t<visual>\n'
            urdf += f'\t\t\t<origin xyz="0 0 0"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</visual>\n'
            urdf += f'\t\t<collision>\n'
            urdf += f'\t\t\t<origin xyz="0 0 0"/>\n'
            urdf += f'\t\t\t<geometry>\n'
            urdf += f'\t\t\t\t<mesh filename="{item["visuals"][0]}" />\n'
            urdf += f'\t\t\t</geometry>\n'
            urdf += f'\t\t</collision>\n'
            urdf += f'\t</link>\n'
            urdf += f'\t<joint name="joint_{i}" type="fixed" >\n'
            urdf += f'\t\t<origin rpy="1.570796326794897 0 -1.570796326794897" xyz="0 0 0"/>\n'
            urdf += f'\t\t<parent link="base"/>\n'
            urdf += f'\t\t<child link="{link_name}"/>\n'
            urdf += f'\t</joint>\n'
    urdf += '</robot>'
    urdf = urdf.replace('.ply', '.glb')
    with open(os.path.join(output_dir, f'{scene}_glb.urdf'), 'w') as f:
        f.write(urdf)


if __name__=="__main__":
    # initialize the parser
    parser = argparse.ArgumentParser("URDF conversion parser")
    
    # add arguments
    parser.add_argument("--dataset", type=str, default="videoartgs", help="Dataset name")
    parser.add_argument("--input_dir", type=str, default="outputs", help="Input directory for reconstructed scenes")
    parser.add_argument("--output_dir", type=str, default="outputs/urdf", help="Output directory for URDF files")
    parser.add_argument("--subset", type=str, default="sapien", help="Subset of the dataset")
    parser.add_argument("--model_name", type=str, default="final", help="Model name to use for URDF conversion")
    parser.add_argument("--scenes", type=str, default="all", help="List of scenes to process (optional)")
    args = parser.parse_args()

    # initialize the parameters
    dataset = args.dataset
    input_root_dir = args.input_dir
    output_dir = args.output_dir
    subset = args.subset
    model_name = args.model_name
    scenes = args.scenes

    if scenes == "all":
        scenes = [s for s in os.listdir(f'{input_root_dir}/{dataset}/{subset}') if os.path.isdir(os.path.join(f'{input_root_dir}/{dataset}/{subset}', s))]
    else:
        scenes = scenes.strip().split(',')


    for s in tqdm(scenes):
        output_scene = os.path.join(output_dir, subset, s)
        os.makedirs(output_scene, exist_ok=True)
        input_dir = f'outputs/{dataset}/{subset}/{s}/{model_name}/train/ours_20000'
        os.system(f'cp -r {input_dir}/meshes {output_scene}/')
        os.system(f'cp {input_dir}/joint_info.json {output_scene}/')
        os.system(f'cp {input_dir}/joint_value.npy {output_scene}/')
        export_urdf(output_scene, output_scene, s)
        export_urdf_glb(output_scene, output_scene, s)

   