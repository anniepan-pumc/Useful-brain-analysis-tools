import os
from pathlib import Path
import argparse
import nibabel as nib
import json
import numpy as np
import pandas as pd
from utils import set_env

FREESURFER_HOME = '/Applications/freesurfer/8.0.0-beta'

def get_label_df(label_file=f'{FREESURFER_HOME}/FreeSurferColorLUT.txt'):
    '''
    Get the label dataframe from the label file
    '''
    # FreeSurferColorLUT.txt 格式: Label Name R G B A
    try:
        label_df = pd.read_csv(label_file, 
                              sep=r'\s+',  # 使用正则表达式匹配任意空白字符
                              comment='#',  # 跳过注释行
                              header=None,  # 没有表头
                              names=['Label', 'Name', 'R', 'G', 'B', 'A'],  # 定义列名
                              usecols=[0, 1, 2, 3, 4, 5],  # 只读取前6列
                              on_bad_lines='skip')  # 跳过有问题的行
    except TypeError:
        # 旧版本pandas不支持on_bad_lines参数
        label_df = pd.read_csv(label_file, 
                              sep=r'\s+',
                              comment='#',
                              header=None,
                              names=['Label', 'Name', 'R', 'G', 'B', 'A'],
                              usecols=[0, 1, 2, 3, 4, 5],
                              error_bad_lines=False,
                              warn_bad_lines=False)
    return label_df

def get_mask_file(subj_path,mask_file_suffix='_T2Flair_wmh_seg.nii.gz'):
    '''
    Get the WMH mask from the source path
    '''
    subj_path = Path(subj_path)
    mask_files = list(subj_path.rglob('*'+mask_file_suffix))
    if len(mask_files) == 0:
        raise FileNotFoundError(f"No mask file found with suffix '{mask_file_suffix}' in {subj_path}")
    return mask_files[0]

def get_altas(subj_path,altas_file_suffix='wmparc.mgz'):
    '''
    Get the atlas from the source path
    '''
    subj_path = Path(subj_path)
    altas_files = list(subj_path.rglob('*'+altas_file_suffix))
    if len(altas_files) == 0:
        return None
    
    altas_file = altas_files[0]
    new_altas_file = str(altas_file).replace('.mgz', '.nii.gz')
    
    # 只有当输出文件不存在时才执行转换
    if not Path(new_altas_file).exists():
        print(f"Converting atlas file: {altas_file} -> {new_altas_file}")
        os.system(f"mri_convert {altas_file} {new_altas_file}")
    else:
        print(f"Atlas file already exists: {new_altas_file}")
    return new_altas_file

def transform_mask_to_atlas(mask, atlas):
    '''
    Transform the WMH mask to the atlas
    '''
    mask_str = str(mask)
    mask_in_atlas = mask_str.replace('.nii.gz', '_to_atlas.nii.gz')
    mask_in_atlas_mat = mask_str.replace('.nii.gz', '_to_atlas.mat')
    if not Path(mask_in_atlas).exists():
        print(f"Transforming {mask} to {atlas}")
        # if mask space is not the same as atlas space, use flirt to transform
        if mask.header.get_qform() != atlas.header.get_qform():
            os.system(f"flirt -in {mask} -ref {atlas} -out {mask_in_atlas} -omat {mask_in_atlas_mat} -usesqform")
        else:
            os.system(f"fslmaths {mask} -in {atlas} -bin {mask_in_atlas}")
    else:
        print(f"Mask in atlas already exists: {mask_in_atlas}")
    return mask_in_atlas

def compute_mask_volume(mask):
    '''
    Compute the mask real volume from the mask and the voxel size
    '''
    # Get voxel size in mm (from header or affine)
    voxel_sizes = mask.header.get_zooms()[:3]  # typically (x_size, y_size, z_size)
    voxel_volume_mm3 = np.prod(voxel_sizes)
    mask_num_voxels = np.sum(mask.get_fdata()>0)
    mask_volume = mask_num_voxels * voxel_volume_mm3
    return mask_num_voxels, mask_volume

def compute_mask_in_altas(mask_file, atlas_file):
    '''
    Compute the mask volume in the atlas
    '''
    mask_in_atlas = transform_mask_to_atlas(mask_file, atlas_file)
    atlas_img = nib.load(atlas_file)
    atlas_data = atlas_img.get_fdata()

    mask_img = nib.load(mask_in_atlas)
    mask_data = mask_img.get_fdata() > 0

    voxel_vol = np.prod(atlas_img.header.get_zooms()[:3])

    regions = np.unique(atlas_data)
    regions = regions[regions != 0]

    label_df = get_label_df(f'{FREESURFER_HOME}/FreeSurferColorLUT.txt')
    results = {}
    for label in regions:
        mask_region = atlas_data == label
        mask_region = np.logical_and(mask_region, mask_data)
        count = np.sum(mask_region)
        volume_mm3 = count * voxel_vol
        label_name = str(label_df.loc[label_df['Label'] == label, 'Name'].values[0])
        results[label_name] = volume_mm3
    return results


def compute_mask_volume_from_path(src_path, mask_file_suffix='_T2Flair_wmh_seg.nii.gz', altas_file_suffix='wmparc.mgz'):
    '''
    Compute the mask volume from the source path
    '''
    mask_data_list = []
    for subj_path in src_path.iterdir():
        if subj_path.is_dir():
            pid = subj_path.name
            for study_round in subj_path.iterdir():
                if study_round.is_dir() and study_round.name.startswith('V'):
                    try:
                        print(f"\n处理: {pid}/{study_round.name}")
                        atlas_file = get_altas(study_round, altas_file_suffix)
                        if atlas_file is None:
                            print('No atlas file found, skip compute mask ROI volume in atlas')
                        mask_file = get_mask_file(study_round, mask_file_suffix)
                        mask = nib.load(mask_file)
                        mask_num_voxels, mask_volume = compute_mask_volume(mask)
                        if atlas_file is not None:
                            mask_data_in_atlas = compute_mask_in_altas(mask_file, atlas_file)
                        else:
                            mask_data_in_atlas = {}
                        data_dict = {'pid': pid, 'study_round': study_round.name, 'mask_num_voxels_orig': mask_num_voxels, 'mask_volume_orig_in_mm3': mask_volume}
                        data_dict.update(mask_data_in_atlas)
                        mask_data_list.append(data_dict)
                        print(f"✓ 成功处理: {pid}/{study_round.name}")
                    except FileNotFoundError as e:
                        print(f"⚠ 跳过 {pid}/{study_round.name}: {e}")
                        continue
                    except Exception as e:
                        print(f"✗ 错误 {pid}/{study_round.name}: {e}")
                        continue
    mask_data_df = pd.DataFrame(mask_data_list)
    return mask_data_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_path', type=str, default='/Users/panxingqi/Documents/PycharmProjects/Utils4MedImage/Data/PACD/PACD-validate')
    parser.add_argument('--mask_file_suffix', type=str, default='_T2Flair_wmh_seg.nii.gz')
    parser.add_argument('--altas_file_suffix', type=str, default='wmparc.mgz')
    parser.add_argument('--output_path', type=str, default='.')
    args = parser.parse_args() 

    set_env(args.src_path)
    print(f"开始处理数据，源路径: {args.src_path}")
    mask_data_df = compute_mask_volume_from_path(Path(args.src_path), args.mask_file_suffix)
    output_file = f'{args.output_path}/mask_data_df.csv'
    mask_data_df.to_csv(output_file, index=False)
    print(f"\n完成！结果已保存到: {output_file}")
    print(f"共处理 {len(mask_data_df)} 个样本")
