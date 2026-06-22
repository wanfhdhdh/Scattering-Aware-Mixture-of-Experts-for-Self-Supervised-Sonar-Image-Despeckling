import os
import argparse
import cv2
import numpy as np

import torch
import torch.nn.functional as F  # <--- 添加这一行
import torch.autograd as autograd
from torch.utils.data import DataLoader

from util.generator import np2tensor, tensor2np
from util.config_parse import ConfigParser
from util.file_manager import FileManager
from util.logger import Logger
from util.model_need_tools import set_denoiser,test_dataloader_process, crop_test, self_ensemble, set_status

from DataDeal.dnd_submission.bundle_submissions import bundle_submissions_srgb
from DataDeal.dnd_submission.dnd_denoise import denoise_srgb
from DataDeal.dnd_submission.pytorch_wrapper import pytorch_denoiser
from DataDeal.Data_loader import SIDD, SIDD_benchmark, SIDD_val, DND, preped_RN_data




def test_img(denoiser, image_path, save_dir='./'):
    '''
    Inference a single image.
    '''
    # load image
    print(image_path)
    noisy = np2tensor(cv2.imread(image_path))
    noisy = noisy.unsqueeze(0).float()

    # to device
    if cfg['gpu'] == 'cpu':
        noisy = noisy.cpu()
    else:
        noisy = noisy.cuda()

    denoised = denoiser(noisy)
    # post-process
    denoised += test_cfg['add_con']
    if test_cfg['floor']: denoised = torch.floor(denoised)

    # save image
    denoised = tensor2np(denoised)
    denoised = denoised.squeeze(0)

    name = image_path.split('/')[-1].split('.')[0]
    cv2.imwrite(os.path.join(save_dir, name + '_DN.png'), denoised)
    # print message
    print('saved : %s' % (os.path.join(save_dir, name + '_DN.png')))

def test_dir(denoiser, direc, save_dir):
    '''
    Inference all images in the directory.
    '''
    # 定义合法的图片后缀名
    valid_exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
    
    for f in os.listdir(direc):
        # 获取文件后缀并转为小写
        ext = os.path.splitext(f)[-1].lower()
        
        # 只有当后缀是合法的图片格式时，才进行处理
        if ext in valid_exts:
            test_img(denoiser, os.path.join(direc, f), save_dir)
        else:
            # 遇到隐藏文件夹或非图片文件，直接跳过并打印提示
            print(f"跳过非图片文件/文件夹: {f}")

def test_DND(img_save_path, file_manager):
    '''
    Benchmarking DND dataset.
    '''
    # make directories for .mat & image saving
    file_manager.make_dir(img_save_path)
    file_manager.make_dir(img_save_path + '/mat')
    if test_cfg['save_image']: file_manager.make_dir(img_save_path + '/img')

    def wrap_denoiser(Inoisy, nlf, idx, kidx):
        noisy = 255 * torch.from_numpy(Inoisy)

        # to device
        if cfg['gpu'] == 'cpu':
            noisy = noisy.cpu()
        else:
            noisy = noisy.cuda()

        noisy = autograd.Variable(noisy)

        # processing
        noisy = noisy.permute(2,0,1)

        noisy = noisy.view(1,noisy.shape[0], noisy.shape[1], noisy.shape[2])

        denoised = denoiser(noisy)

        denoised += test_cfg['add_con']
        if test_cfg['floor']: denoised = torch.floor(denoised)

        denoised = denoised[0,...].cpu().numpy()
        denoised = np.transpose(denoised, [1,2,0])

        # image save
        if test_cfg['save_image'] and False:
            file_manager.save_img_numpy(img_save_path+'/img', '%02d_%02d_N'%(idx, kidx),  255*Inoisy)
            file_manager.save_img_numpy(img_save_path+'/img', '%02d_%02d_DN'%(idx, kidx), denoised)

        return denoised / 255
    DND_infor_path = cfg['data_root_dir'] + '/DND/dnd_2017'
    denoise_srgb(wrap_denoiser, DND_infor_path, file_manager.get_dir(img_save_path+'/mat'))

    bundle_submissions_srgb(file_manager.get_dir(img_save_path+'/mat'))

@torch.no_grad()
def test():
    ''' initialization test setting '''
    # initialization
    # forward
    img_save_path = 'img/test_%s' % (cfg['test']['dataset'])
    # -- [ TEST Images ] -- #
    if cfg['test_dir'] is not None:
        test_dir(denoiser, cfg['test_dir'], cfg['save_folder'])

    # -- [ TEST DND Benchmark ] -- #
    elif test_cfg['dataset'] == 'DND_benchmark':
        file_manager = FileManager(output_folder)

        test_DND(img_save_path, file_manager)
    # -- [ Test Normal Dataset ] -- #
    else:
        file_manager = FileManager(output_folder)

        if test_cfg['dataset'] == 'SIDD_benchmark':
            test_args = test_cfg['dataset_args']
            dataset_path = os.path.join(cfg['data_root_dir'], 'SIDD')
            test_dataset = SIDD_benchmark(**test_args, dataset_path=dataset_path)

        elif test_cfg['dataset'] == 'SIDD_val':
            test_args = test_cfg['dataset_args']
            dataset_path = os.path.join(cfg['data_root_dir'], 'SIDD')
            test_dataset = SIDD_val(**test_args, dataset_path=dataset_path)
        else:
            test_args = test_cfg['dataset_args']
            dataset_path = os.path.join(cfg['data_root_dir'], test_cfg['dataset'])
            test_dataset = preped_RN_data(**test_args, dataset_path=dataset_path)
        dataloader = {}
        dataloader['dataset'] = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=cfg['thread'],
                                           pin_memory=False)
        test_dataloader = dataloader

        psnr, ssim = test_dataloader_process(   denoiser=denoiser,
                                                file_manager=file_manager,
                                                cfg=cfg,
                                                dataloader    = test_dataloader['dataset'],
                                                add_con       = 0.  if not 'add_con' in test_cfg else test_cfg['add_con'],
                                                floor         = False if not 'floor' in test_cfg else test_cfg['floor'],
                                                img_save_path = img_save_path,
                                                img_save      = test_cfg['save_image'],
                                                logger=logger,
                                                status=status)

        # print out result as filename
        if psnr is not None and ssim is not None:
            with open(os.path.join(file_manager.get_dir(img_save_path), '_psnr-%.2f_ssim-%.3f.result'%(psnr, ssim)), 'w') as f:
                f.write('PSNR: %f\nSSIM: %f'%(psnr, ssim))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('-c', '--config', default='config/SIDD',  type=str)
    args.add_argument('-e', '--ckpt_epoch',   default=0,     type=int)
    args.add_argument('-g', '--gpu',          default='0',  type=str)
    args.add_argument(      '--save_folder', default='output/SIDD_test_out', type=str)
    args.add_argument(      '--pretrained',   default='./ckpt/MMBSN_SIDD_o_a45.pth',  type=str)
    args.add_argument(      '--thread',       default=4,     type=int)
    args.add_argument(      '--self_en',      action='store_true')
    args.add_argument(      '--test_dir',     default='./dataset/test_data',  type=str)
    args.add_argument('-rd', '--data_root_dir',
                      default='./dataset', type=str)

    args = args.parse_args()

    assert args.config is not None, 'config file path is needed'

    cfg = ConfigParser(args)

    # device setting
    if cfg['gpu'] == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg['gpu']

    test_cfg = cfg['test']
    ckpt_cfg = cfg['checkpoint']
    status_len = 13
    output_folder = cfg['save_folder']
    if not os.path.isdir(output_folder):
        os.makedirs(output_folder)

    print(cfg['pretrained'])
    logger = Logger()
    logger.highlight(logger.get_start_msg())
    status = set_status('test')
    denoiser = set_denoiser(checkpoint_path=cfg['pretrained'], cfg=cfg)
    
    # ================= 修改开始 =================
    # 获取原始模型（防止被覆盖）
    raw_model = denoiser 
    crop_size = cfg['test'].get('crop', None) # 获取配置文件中的 crop 值

    def adaptive_denoiser(input_tensor):
        """
        自适应去噪函数：
        1. 如果图片小于 crop_size，则进行填充(Pad) -> 推理 -> 裁剪。
        2. 如果图片大于 crop_size，则使用 crop_test 分块推理。
        """
        b, c, h, w = input_tensor.shape
        
        # 情况A：开启了裁剪，且图片尺寸小于设定的裁剪值
        if crop_size is not None and (h < crop_size or w < crop_size):
            # 计算需要填充多少像素
            pad_h = max(0, crop_size - h)
            pad_w = max(0, crop_size - w)
            
            # 使用反射填充（reflect）避免边缘伪影
            # F.pad 参数顺序是 (左, 右, 上, 下)
            input_padded = F.pad(input_tensor, (0, pad_w, 0, pad_h), mode='replicate') 
            
            # 直接使用原始模型推理（因为填充后已经满足尺寸要求，且肯定能塞进显存）
            with torch.no_grad():
                output_padded = raw_model(input_padded)
            
            # 把填充的部分切掉，变回原来的大小
            return output_padded[:, :, :h, :w]

        # 情况B：开启了裁剪，且图片够大
        elif crop_size is not None:
            # 使用原来的 crop_test 逻辑
            return crop_test(raw_model, input_tensor, size=crop_size)
            
        # 情况C：没开启裁剪，直接跑
        else:
            return raw_model(input_tensor)

    # 将 denoiser 指向我们写好的这个智能函数
    if cfg['self_en']:
        # 如果开启自集成，逻辑稍微复杂点，但通常 crop 和 self_en 不一起用
        denoiser = lambda *input_data: self_ensemble(raw_model, *input_data)
    else:
        denoiser = adaptive_denoiser
    # ================= 修改结束 =================

    test()