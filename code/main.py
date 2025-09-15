"""Main execution script for exaSPIM cell registration pipeline.

This script demonstrates the usage of the aind_exaspim_register_cells package
for transforming cell skeletons from image space to CCF space.
"""

import ast
import json
import logging
import os
import shutil
from glob import glob 
from pathlib import Path
from typing import Union

import ants
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from allensdk.core import swc
from allensdk.core.swc import Compartment, Morphology
# from aind_morphology_utils.utils import read_swc
from mpl_toolkits.mplot3d import Axes3D

from aind_exaspim_register_cells import ImageVisualizer, RegistrationPipeline

def read_swc_offset(swc_path: Union[str, os.PathLike]) -> Union[None, np.ndarray]:
    """
    Read the offset from an SWC file.

    Parameters
    ----------
    swc_path : str or pathlib.Path
        The path to the SWC file to be read.

    Returns
    -------
    numpy.ndarray
        The offset from the SWC file as a NumPy array with shape (3,), or None if not found.
    """
    with open(swc_path, "r") as file:
        for line in file:
            if line.startswith("# OFFSET"):
                return np.array([float(x) for x in line.split()[2:5]])
    return None


def read_swc(swc_path: Union[str, os.PathLike], add_offset: bool = True) -> Morphology:
    """
    Reference: https://github.com/AllenNeuralDynamics/aind-morphology-utils/tree/main
    Read an SWC file and return its content as a Morphology object.
    Optionally add the offset from the file header to the node coordinates,
    if it exists.

    Parameters
    ----------
    swc_path : str or pathlib.Path
        The path to the SWC file to be read.
    add_offset : bool, optional
        If True, the offset from the SWC file header will be added to the
        node coordinates. Default is True.

    Returns
    -------
    Morphology
        The Morphology object represented by the SWC file.
    """
    morph = swc.read_swc(swc_path)

    if add_offset:
        offset = read_swc_offset(swc_path)
        if offset is not None:
            for node in morph.compartment_list:
                node['x'] += offset[0]
                node['y'] += offset[1]
                node['z'] += offset[2]

    return morph

# Example usage (replace with argparse or config as needed):
if __name__ == "__main__":
    #----------------- 754611 --------------------#
    dataset_id = "754611"
    output_dir = f"/results/{dataset_id}"
    swc_dir = f"/data/{dataset_id}-cells-raw/{dataset_id}"
    transform_dir = f"/data/reg_{dataset_id}_to_ccf_25um_v1.2"
    acquisition_file = f"{transform_dir}/acquisition_{dataset_id}.json"
    brain_path = f"{transform_dir}/{dataset_id}_10um_loaded_zarr_img.nii.gz"
    resampled_brain_path = f"{transform_dir}/{dataset_id}_10um_resampled_zarr_img.nii.gz"
    brain_to_exaspim_transform_path = [
        os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_0GenericAffine.mat"),
        os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_1InverseWarp.nii.gz")
    ]

    exaspim_to_ccf_transform_path = [
        os.path.abspath("/data/reg_exaspim_template_to_ccf_25um_v1.2/0GenericAffine.mat"),
        os.path.abspath("/data/reg_exaspim_template_to_ccf_25um_v1.2/1InverseWarp.nii.gz"),
    ]
    manual_transform_path = []
    
    #----------------- 721828 --------------------#
    
    # dataset_id = "721828"
    # output_dir = f"/results/{dataset_id}"
    # swc_dir = f"/data/{dataset_id}-cells-raw/{dataset_id}"
    # transform_dir = f"/data/reg_{dataset_id}_to_ccf_25um-affine"
    # acquisition_file = f"{transform_dir}/acquisition_{dataset_id}.json"
    # brain_path = f"/data/reg_721828_to_ccf_25um_affine_1/{dataset_id}_10um_loaded_zarr_img.nii.gz"
    # resampled_brain_path = f"{transform_dir}/{dataset_id}_10um_resampled_zarr_img.nii.gz"

    # brain_to_exaspim_transform_path = [
    #     os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_0GenericAffine.mat"),
    # ]
    # exaspim_to_ccf_transform_path = []
    # manual_transform_path = [
    #     os.path.abspath("/data/721828_displacement_field/Displacement_Field_Thalamus_721828.nrrd")]
    
    #-------------------------------------#

    # dataset_id = "648434"
    # output_dir = f"/results/{dataset_id}"
    # swc_dir = f"/data/{dataset_id}_subset"
    # transform_dir = f"/data/reg_{dataset_id}_to_ccf_10um"
    # acquisition_file = f"/data/acquisition_648434.json"
    # brain_path = f"/data/648434_10um_loaded_zarr_img.nii.gz"
    # resampled_brain_path = f"{transform_dir}/{dataset_id}_resampled_zarr_img.nii.gz"

    # brain_to_exaspim_transform_path = [
    #     os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_0GenericAffine.mat"),
    #     os.path.abspath(f"{transform_dir}/{dataset_id}_to_exaSPIM_SyN_1InverseWarp.nii.gz")
    # ]

    # exaspim_to_ccf_transform_path = [
    #     os.path.abspath("/data/reg_exaspim_template_to_ccf_withGradMap_25um_v1.0/0GenericAffine.mat"),
    #     os.path.abspath("/data/reg_exaspim_template_to_ccf_withGradMap_25um_v1.0/1InverseWarp.nii.gz"),
    # ]
    # manual_transform_path = ['/data/displacement_field_648434/Displacement Field 648434.nrrd']


    #-------------------------------------#    
    
    ccf_path = os.path.abspath('/data/allen_mouse_ccf/average_template/average_template_10.nii.gz')
    exaspim_template_path = os.path.abspath("/data/exaspim_template_7subjects_nomask_10um_round6_template_only/fixed_median.nii.gz")
    transform_res = [10.0, 10.0, 10.0]
    ccf_ch_level = 2
    
    pipeline = RegistrationPipeline(
        dataset_id=dataset_id,
        output_dir=output_dir,
        acquisition_file=acquisition_file,
        brain_path=brain_path,
        resampled_brain_path=resampled_brain_path,
        brain_to_exaspim_transform_path=brain_to_exaspim_transform_path,
        exaspim_to_ccf_transform_path=exaspim_to_ccf_transform_path,
        ccf_path=ccf_path,
        exaspim_template_path=exaspim_template_path,
        transform_res=transform_res,
        level=ccf_ch_level,
        manual_transform_path=manual_transform_path
    )
    ccf, ants_exaspim, brain_img, resampled_img = pipeline.load_images()
    all_swcs = list(sorted(glob(os.path.join(swc_dir, '**', '*.swc'), recursive=True)))
    print(f"Found {len(all_swcs)} SWC files.")
    print(all_swcs)

    for i, swc_file in enumerate(all_swcs):
        file_name = os.path.basename(swc_file).replace(".swc", "")
        print(f"Processing SWC file: {swc_file}")
        morph = read_swc(swc_file, add_offset=True)
        coords = np.array([[c['x'], c['y'], c['z']] for c in morph.compartment_list])
        resampled_cells = pipeline.preprocess_coords(coords, brain_img.numpy(), resampled_img.numpy(), file_name)
        idx_pts, ants_pts_ccf = pipeline.apply_transforms_to_points(resampled_cells, resampled_img, ants_exaspim, ccf, file_name)
    
        # Create a boolean mask for points within the bounds
        image_shape = ccf.shape
        # in_bounds_mask = (
        #     (idx_pts[:, 0] >= 0) & (idx_pts[:, 0] < image_shape[0]) &  # x
        #     (idx_pts[:, 1] >= 0) & (idx_pts[:, 1] < image_shape[1]) &  # y
        #     (idx_pts[:, 2] >= 0) & (idx_pts[:, 2] < image_shape[2])    # z
        # )
        # # indices of in-bound points
        # in_bound_indices = np.where(in_bounds_mask)[0]
        # # Apply the mask to filter out-of-bound points
        # idx_pts_filtered = idx_pts[in_bound_indices]
        # morph_filtered = [morph.compartment_list[i] for i in in_bound_indices]
        
        # keep all aligned cells
        new_compartments = []
        for index, node in enumerate(morph.compartment_list):
            c = Compartment(**node)
            c["x"] = idx_pts[index][0] * transform_res[0]
            c["y"] = idx_pts[index][1] * transform_res[1]
            c["z"] = idx_pts[index][2] * transform_res[2]
            new_compartments.append(c)
            
        aligned_morph = Morphology(new_compartments)
        transformed_path = os.path.join(pipeline.aligned_dir, f"aligned_{file_name}.swc")
        os.makedirs(os.path.dirname(transformed_path), exist_ok=True)
        aligned_morph.save(transformed_path)
        
        # ImageVisualizer.soma_overlay_volumn(idx_pts, ccf.numpy(), title=f"{file_name}_in_ccf_space", figpath=f"{output_dir}/{file_name}_in_ccf_space")
        # ImageVisualizer.soma_overlay_volumn(idx_pts_filtered, ccf.numpy(), title=f"{file_name}_in_ccf_space_filtered", figpath=f"{output_dir}/{file_name}_in_ccf_space_filtered")
