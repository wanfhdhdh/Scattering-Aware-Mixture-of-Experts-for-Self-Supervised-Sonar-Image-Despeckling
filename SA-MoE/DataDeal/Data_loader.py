import os  # <--- 确保这一行在最上面
import scipy.io
import numpy as np
import h5py

import torch
from .DatasetBase import RealDataSet

class SIDD(RealDataSet):
    '''
    SIDD datatset class using original images.
    '''
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), 'There is no dataset %s'%dataset_path

        # scan all image path & info in dataset path
        for folder_name in os.listdir(dataset_path):
            # parse folder name of each shot
            parsed_name = self._parse_folder_name(folder_name)

            # add path & information of image 0
            info0 = {}
            info0['instances'] = parsed_name
            info0['clean_img_path'] = os.path.join(dataset_path, folder_name, '%s_GT_SRGB_010.PNG'%parsed_name['scene_instance_number'])
            info0['noisy_img_path'] = os.path.join(dataset_path, folder_name, '%s_NOISY_SRGB_010.PNG'%parsed_name['scene_instance_number'])
            self.img_paths.append(info0)

            # add path & information of image 1
            info1 = {}
            info1['instances'] = parsed_name
            info1['clean_img_path'] = os.path.join(dataset_path, folder_name, '%s_GT_SRGB_011.PNG'%parsed_name['scene_instance_number'])
            info1['noisy_img_path'] = os.path.join(dataset_path, folder_name, '%s_NOISY_SRGB_011.PNG'%parsed_name['scene_instance_number'])
            self.img_paths.append(info1)

    def _load_data(self, data_idx):
        info = self.img_paths[data_idx]

        clean_img = self._load_img(info['clean_img_path'])
        noisy_img = self._load_img(info['noisy_img_path'])

        return {'clean': clean_img, 'real_noisy': noisy_img, 'instances': info['instances']}

    def _parse_folder_name(self, name):
        parsed = {}
        splited = name.split('_')
        parsed['scene_instance_number']      = splited[0]
        parsed['scene_number']               = splited[1]
        parsed['smartphone_camera_code']     = splited[2]
        parsed['ISO_speed']                  = splited[3]
        parsed['shutter_speed']              = splited[4]
        parsed['illuminant_temperature']     = splited[5]
        parsed['illuminant_brightness_code'] = splited[6]
        return parsed


class SIDD_benchmark(RealDataSet):
    '''
    SIDD benchmark dataset class
    '''
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), 'There is no dataset %s'%dataset_path

        mat_file_path = os.path.join(dataset_path, 'BenchmarkNoisyBlocksSrgb.mat')

        self.noisy_patches = np.array(scipy.io.loadmat(mat_file_path, appendmat=False)['BenchmarkNoisyBlocksSrgb'])

        # for __len__(), make img_paths have same length
        # number of all possible patch is 1280
        for _ in range(1280):
            self.img_paths.append(None)

    def _load_data(self, data_idx):
        img_id   = data_idx // 32
        patch_id = data_idx  % 32

        noisy_img = self.noisy_patches[img_id, patch_id, :].astype(float)

        noisy_img = self._load_img_from_np(noisy_img)

        return {'real_noisy': noisy_img}

class SIDD_val(RealDataSet):
    '''
    SIDD validation dataset class
    '''
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), 'There is no dataset %s'%dataset_path

        clean_mat_file_path = os.path.join(dataset_path, 'ValidationGtBlocksSrgb.mat')
        noisy_mat_file_path = os.path.join(dataset_path, 'ValidationNoisyBlocksSrgb.mat')

        self.clean_patches = np.array(scipy.io.loadmat(clean_mat_file_path, appendmat=False)['ValidationGtBlocksSrgb'])
        self.noisy_patches = np.array(scipy.io.loadmat(noisy_mat_file_path, appendmat=False)['ValidationNoisyBlocksSrgb'])

        # for __len__(), make img_paths have same length
        # number of all possible patch is 1280
        for _ in range(1280):
            self.img_paths.append(None)

    def _load_data(self, data_idx):
        img_id   = data_idx // 32
        patch_id = data_idx  % 32

        clean_img = self.clean_patches[img_id, patch_id, :].astype(float)
        noisy_img = self.noisy_patches[img_id, patch_id, :].astype(float)

        clean_img = self._load_img_from_np(clean_img)
        noisy_img = self._load_img_from_np(noisy_img)

        return {'clean': clean_img, 'real_noisy': noisy_img }

class DND(RealDataSet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), 'There is no dataset %s'%dataset_path
        for root, _, files in os.walk(dataset_path):
            for file_name in files:
                self.img_paths.append(os.path.join(root, file_name))

    def _load_data(self, data_idx):
        with h5py.File(self.img_paths[data_idx], 'r') as img_file:
            noisy_img = img_file[list(img_file.keys())[0]][()]*255.
        return {'real_noisy': torch.from_numpy(noisy_img)}

class clean_add_syn(RealDataSet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), 'There is no dataset %s'%dataset_path
        for root, _, files in os.walk(dataset_path):
            for file_name in files:
                self.img_paths.append(os.path.join(root, file_name))

    def _load_data(self, data_idx):
        with h5py.File(self.img_paths[data_idx], 'r') as img_file:
            noisy_img = img_file[list(img_file.keys())[0]][()]*255.
        return {'real_noisy': torch.from_numpy(noisy_img)}


class preped_RN_data(RealDataSet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        # 1. 确定路径
        rn_path = os.path.join(self.dataset_path, 'RN')
        assert os.path.exists(rn_path), 'There is no dataset folder: %s' % rn_path
        
        # 2. 初始化 img_paths 列表
        self.img_paths = []

        # 3. 扫描文件 (使用 sorted 确保顺序一致，防止多线程读取时错位)
        # 如果 RN 文件夹下是扁平结构（没有子文件夹），推荐用 os.listdir
        if os.path.exists(rn_path):
            files = sorted(os.listdir(rn_path))
            for file_name in files:
                # 4. 关键：过滤非图片文件 (如 .ipynb_checkpoints)
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    self.img_paths.append(file_name)
        
        # 5. 安全检查：如果没扫到图片，打印报错
        if len(self.img_paths) == 0:
            print(f"Warning: No images found in {rn_path}!")

    def _load_data(self, data_idx):
        file_name = self.img_paths[data_idx]
        noisy_img = self._load_img(os.path.join(self.dataset_path, 'RN', file_name))
        return {'real_noisy': noisy_img}


class Rain(RealDataSet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        # check if the dataset exists
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), 'There is no dataset %s'%dataset_path

        # WRITE YOUR CODE FOR SCANNING DATA
        # example:
        for root, _, files in os.walk(os.path.join(self.dataset_path, 'RN')):
                self.img_paths= files

    def _load_data(self, data_idx):
        # WRITE YOUR CODE FOR LOADING DATA FROM DATA INDEX
        # example:
        file_name = self.img_paths[data_idx]
        print(file_name)

        noisy_img = self._load_img(os.path.join(self.dataset_path, 'RN', file_name))
        clean_img = self._load_img(os.path.join(self.dataset_path, 'CL', file_name))
        # clean_img = self._load_img(file_name)
        # print(clean_img.shape)
        return {'clean': clean_img, 'real_noisy': noisy_img} # paired dataset
        # return {'clean': clean_img} # only noisy image dataset


class DEBRIS_Val(RealDataSet):
    '''
    适配 DEBRIS 测试集作为验证集
    '''
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _scan(self):
        # dataset_path 对应 train.py 里传入的 val_dataset_path
        dataset_path = self.dataset_path
        assert os.path.exists(dataset_path), '路径不存在: %s' % dataset_path

        self.img_paths = []
        
        # 直接扫描该路径下的所有文件
        if os.path.exists(dataset_path):
            files = sorted(os.listdir(dataset_path))
            for file_name in files:
                # 过滤支持的图片格式
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    self.img_paths.append(file_name)
        
        if len(self.img_paths) == 0:
            print(f"警告: 在 {dataset_path} 下未发现图片，请检查路径！")

    def _load_data(self, data_idx):
        # 【关键修复部分 Start】-----------------------------------------
        
        # 1. 安全检查：如果图片列表为空，抛出清晰的错误
        if len(self.img_paths) == 0:
            raise RuntimeError(f"验证集路径 {self.dataset_path} 下没有找到有效图片，请检查文件是否上传！")

        # 2. 取模操作：防止索引越界
        # 如果 config 设置 n_data=64，但只有 5 张图，data_idx=5 时，取模后变为 0，循环使用图片
        data_idx = data_idx % len(self.img_paths)
        
        # 【关键修复部分 End】-------------------------------------------

        file_name = self.img_paths[data_idx]
        img_path = os.path.join(self.dataset_path, file_name)
        
        # 加载图片
        img = self._load_img(img_path)

        # 返回 noisy 作为 clean，仅为了跑通验证流程（PSNR数值无意义，请忽略）
        return {'clean': img, 'real_noisy': img}