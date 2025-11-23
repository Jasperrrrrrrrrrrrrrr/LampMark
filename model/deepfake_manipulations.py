import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
import os
import argparse
from argparse import Namespace
import random

# SimSwap utilities.
from .SimSwap.models.models import create_model
from .SimSwap.options.test_options import TestOptions

# InfoSwap utilities.
#from .infoswap.modules.encoder128 import Backbone128
#from .infoswap.modules.iib import IIB
#from .infoswap.modules.aii_generator import AII512
#from .infoswap.modules.decoder512 import UnetDecoder512
#from .infoswap.preprocess.mtcnn import MTCNN

# UniFace utilities.
#from UniFace.generate_swap import Model as UniFace

# StyleMask utilities.
from .stylemask.libs.models.StyleGAN2.model import Generator as StyleGAN2Generator
from .stylemask.libs.models.mask_predictor import MaskPredictor
from .stylemask.libs.utilities.utils import generate_image, generate_new_stylespace
from .stylemask.libs.utilities.stylespace_utils import decoder
from .stylemask.libs.configs.config_models import stylegan2_ffhq_1024
from .stylemask.libs.utilities.utils_inference import invert_image
from .stylemask.libs.models.inversion.psp import pSp
import face_alignment

# StarGAN utilities.
from .stargan.core.solver import Solver

# HyperReenact utilities.
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/HyperReenact')
from .HyperReenact.libs.face_models.landmarks_estimation import LandmarksEstimation
from .HyperReenact.libs.models.pose_encoder import DECAEncoder
from .HyperReenact.libs.models.appearance_encoder import ArcFaceEncoder
from .HyperReenact.libs.models.encoders.psp_encoders import Encoder4Editing
from .HyperReenact.libs.models.hypernetwork_reenact import Hypernetwork_reenact
from .HyperReenact.libs.configs.config_models import model_arguments
from .HyperReenact.libs.utilities.image_utils import preprocess_image, image_to_tensor

import sys

# sys.path.insert(0, './SimSwap')
# sys.path.insert(0, './stargan')
# sys.path.insert(0, './stylemask')


class SimSwapModel(nn.Module):

    def __init__(self, img_size=128, mode='test'):
        super(SimSwapModel, self).__init__()
        opt = TestOptions().parse()
        self.img_size = img_size
        if self.img_size == 128:
            opt.crop_size = 224
            opt.image_size = 224
            opt.netG = 'global'
        else:
            opt.crop_size = 224
            opt.image_size = 224
            opt.netG = 'global'  # '550000'
        self.sim_swap = create_model(opt)
        self.sim_swap.eval()
        self.arcface_norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.mode = mode

    def one_step_swap(self, source, target, device):
        """ Single directional face-swap from source to target. """
        source = self.arcface_norm(source)
        # (112, 112) required by SimSwap.
        source_downsample = F.interpolate(source, size=(112, 112))
        latent_source = self.sim_swap.netArc(source_downsample)
        latent_source = latent_source.detach().to('cpu')
        latent_source = latent_source / np.linalg.norm(latent_source, axis=1, keepdims=True)
        latent_source = latent_source.to(device)

        # The swapped face has facial id of source but attributes of from target.
        swapped_face = self.sim_swap(source, target, latent_source, latent_source, True)
        return swapped_face

    def forward(self, img_wm_device):
        """ When trained on a batch along with ID-Mark, faces are to be swapped within the batch.
            Source ace at index i + 1 is swapped onto the target face at index i.
        """
        img_wm = img_wm_device[0]
        img = img_wm_device[1]
        device = img_wm_device[2]

        if self.img_size == 128:
            resize = transforms.Resize((224, 224))
        else:
            resize = transforms.Resize((224, 224))
        resize_back = transforms.Resize((self.img_size, self.img_size))
        img_wm = resize(img_wm)
        img = resize(img)

        img_source = torch.roll(img, 1, 0)

        swapped_face_wm = self.one_step_swap(img_source, img_wm, device)
        swapped_face = self.one_step_swap(img_source, img, device)
        swapped_face = resize_back(swapped_face)
        swapped_face_wm = resize_back(swapped_face_wm)

        if self.mode != 'train':
            return swapped_face_wm
        else:
            return swapped_face_wm, swapped_face


class InfoSwapModel(nn.Module):
    def __init__(self, device):
        super(InfoSwapModel, self).__init__()
        self.mtcnn = MTCNN()
        self.transform = transforms.Compose([
            transforms.Resize((512, 512), interpolation=2),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.device = device

        """ Prepare Models: """
        root = './model/infoswap/checkpoints_512/w_kernel_smooth'

        pathG = 'ckpt_ks_G.pth'
        pathE = 'ckpt_ks_E.pth'
        pathI = 'ckpt_ks_I.pth'

        self.encoder = Backbone128(50, 0.6, 'ir_se').eval().to(self.device)
        state_dict = torch.load('./model/infoswap/modules/model_128_ir_se50.pth', map_location=self.device)
        self.encoder.load_state_dict(state_dict, strict=True)
        self.G = AII512().eval().to(self.device)
        self.decoder = UnetDecoder512().eval().to(self.device)

        # Define Information Bottlenecks:
        self.N = 10
        _ = self.encoder(torch.rand(1, 3, 128, 128).to(device), cache_feats=True)
        _readout_feats = self.encoder.features[:(self.N + 1)]  # one layer deeper than the z_attrs needed
        in_c = sum(map(lambda f: f.shape[-3], _readout_feats))
        out_c_list = [_readout_feats[i].shape[-3] for i in range(self.N)]

        self.iib = IIB(in_c, out_c_list, device, smooth=True, kernel_size=1)
        self.iib = self.iib.eval()

        self.G.load_state_dict(torch.load(os.path.join(root, pathG), map_location=self.device), strict=True)
        print("Successfully load G!")
        self.decoder.load_state_dict(torch.load(os.path.join(root, pathE), map_location=self.device), strict=True)
        print("Successfully load Decoder!")
        # 3) load IIB:
        self.iib.load_state_dict(torch.load(os.path.join(root, pathI), map_location=self.device), strict=True)
        print("Successfully load IIB!")

        self.param_dict = []
        for i in range(self.N + 1):
            state = torch.load(f'./model/infoswap/modules/weights128/readout_layer{i}.pth', map_location=self.device)
            n_samples = state['n_samples'].float()
            std = torch.sqrt(state['s'] / (n_samples - 1)).to(self.device)
            neuron_nonzero = state['neuron_nonzero'].float()
            active_neurons = (neuron_nonzero / n_samples) > 0.01
            self.param_dict.append([state['m'].to(self.device), std, active_neurons])

    def one_step_swap(self, source, target):
        B = 16
        source = self.transform(source)
        target = self.transform(target)
        source_id = self.encoder(
            F.interpolate(torch.cat((source, target), dim=0)[:, :, 37:475, 37:475], size=[128, 128], mode='bilinear',
                          align_corners=True), cache_feats=True)
        min_std = torch.tensor(0.01).to(self.device)
        readout_feats = [(self.encoder.features[i] - self.param_dict[i][0]) / torch.max(self.param_dict[i][1], min_std)
                         for i in range(self.N + 1)]
        X_id_restrict = torch.zeros_like(source_id).to(self.device)  # [2*B, 512]
        Xt_feats, X_lambda = [], []
        Xt_lambda = []
        Rs_params, Rt_params = [], []
        for i in range(self.N):
            R = self.encoder.features[i]  # [2*B, Cr, Hr, Wr]
            Z, lambda_, _ = getattr(self.iib, f'iba_{i}')(R, readout_feats, m_r=self.param_dict[i][0],
                                                          std_r=self.param_dict[i][1],
                                                          active_neurons=self.param_dict[i][2], )
            X_id_restrict += self.encoder.restrict_forward(Z, i)

            Rs, Rt = R[:B], R[B:]
            lambda_s, lambda_t = lambda_[:B], lambda_[B:]

            m_s = torch.mean(Rs, dim=0)  # [C, H, W]
            std_s = torch.mean(Rs, dim=0)
            Rs_params.append([m_s, std_s])

            eps_s = torch.randn(size=Rt.shape).to(Rt.device) * std_s + m_s
            feat_t = Rt * (1. - lambda_t) + lambda_t * eps_s

            Xt_feats.append(feat_t)  # only related with lambda
            Xt_lambda.append(lambda_t)

        X_id_restrict /= float(self.N)
        Xs_id = X_id_restrict[:B]
        Xt_feats[0] = target
        Xt_attr, Xt_attr_lamb = self.decoder(Xt_feats, lambs=Xt_lambda, use_lambda=True)

        Y = self.G(Xs_id, Xt_attr, Xt_attr_lamb)
        return Y

    def forward(self, img_wm_device):
        img_wm = img_wm_device[0]
        img = img_wm_device[1]

        img_size = img_wm.shape[-1]
        resize_back = transforms.Resize((img_size, img_size))
        img_source = torch.roll(img, 1, 0)

        swapped_face_wm = self.one_step_swap(img_source, img_wm)
        swapped_face_wm = resize_back(swapped_face_wm)

        return swapped_face_wm


class UniFaceModel(nn.Module):
    def __init__(self, device):
        super(UniFaceModel, self).__init__()
        parser = argparse.ArgumentParser()

        parser.add_argument(
            "--mixing_type",
            type=str,
            default='examples'
        )
        parser.add_argument("--inter", type=str, default='pair')
        parser.add_argument("--ckpt", type=str, default='session/swap/checkpoints/500000.pt')
        parser.add_argument("--test_path", type=str, default='examples/img/')
        parser.add_argument("--test_txt_path", type=str, default='examples/pair_swap.txt')
        parser.add_argument("--batch", type=int, default=1)
        parser.add_argument("--num_workers", type=int, default=1)
        parser.add_argument("--save_image_dir", type=str, default="expr")

        args = parser.parse_args()

        ckpt = torch.load('./drive/MyDrive/500000.pt')
        train_args = ckpt["train_args"]
        for key in vars(train_args):
            if not (key in vars(args)):
                setattr(args, key, getattr(train_args, key))
        self.swap_model = UniFace(args).half().to(device)
        self.swap_model.g_ema.load_state_dict(ckpt["g_ema"])
        self.swap_model.e_ema.load_state_dict(ckpt["e_ema"])
        self.swap_model.eval()

    def forward(self, img_wm_device):
        img_wm = img_wm_device[0]
        img = img_wm_device[1]

        img_size = img_wm.shape[-1]
        resize_back = transforms.Resize((img_size, img_size))
        img_source = torch.roll(img, 1, 0)

        _, _, swapped_img_wm = self.swap_model(
            [img_wm.type(torch.cuda.HalfTensor), img_source.type(torch.cuda.HalfTensor)]
        )
        swapped_face_wm = self.one_step_swap(img_source, img_wm)
        swapped_face_wm = resize_back(swapped_face_wm)
        return swapped_face_wm


class StyleMaskModel(nn.Module):
    """
    StyleMaskModel - 基于StyleGAN2风格空间解耦的人脸表情重定向模型
    
    该类实现了基于论文《StyleMask: Disentangling the Style Space of StyleGAN2 for Neural Face Reenactment》的人脸重定向技术。
    它通过解耦StyleGAN2的风格空间，能够将源人脸的表情迁移到目标人脸上，同时保留目标人脸的身份信息。
    
    主要功能：
    - 加载预训练的StyleGAN2生成器和掩码预测网络
    - 使用e4e编码器将真实图像逆向映射到StyleGAN2的潜在空间
    - 通过掩码预测网络生成风格空间的掩码，用于控制表情迁移的程度
    - 实现高质量的人脸表情重定向效果
    """
    
    def __init__(self, img_size, device, mode='test'):
        """
        初始化StyleMask模型
        
        参数：
        - img_size: 输出图像的尺寸
        - device: 运行设备（如'cuda'或'cpu'）
        - mode: 运行模式，可选'train'(训练)或'test'(测试)
        """
        super(StyleMaskModel, self).__init__()
        self.img_size = img_size  # 保存输出图像尺寸
        self.mode = mode  # 保存运行模式
        self.device = device  # 保存运行设备

        # 设置随机种子以确保结果可复现
        seed = 0
        random.seed(seed)

        # 掩码预测网络的路径
        self.masknet_path = './model/stylemask/pretrained_models/mask_network_1024.pt'
        # StyleGAN2生成器参数
        self.image_resolution = 1024  # 生成器内部处理的图像分辨率
        self.resize_image = True  # 是否调整图像大小
        self.input_is_latent = True  # 输入是否为潜在向量

        # 创建人脸图像池，用于调整最终输出的尺寸
        self.face_pool = torch.nn.AdaptiveAvgPool2d((self.img_size, self.img_size))
        
        # 从配置中获取StyleGAN2参数
        self.generator_path = stylegan2_ffhq_1024['gan_weights']  # 生成器权重路径
        self.channel_multiplier = stylegan2_ffhq_1024['channel_multiplier']  # 通道乘数
        self.split_sections = stylegan2_ffhq_1024['split_sections']  # 风格空间分割部分
        self.stylespace_dim = stylegan2_ffhq_1024['stylespace_dim']  # 风格空间维度

        # 加载StyleGAN2生成器
        print('----- Load generator from {} -----'.format(self.generator_path))
        self.G = StyleGAN2Generator(self.image_resolution, 512, 8, channel_multiplier=self.channel_multiplier)
        self.G.load_state_dict(torch.load(self.generator_path)['g_ema'], strict=True)
        self.G.to(self.device).eval()
        
        # 设置截断参数，用于生成更稳定的图像
        self.truncation = 0.7
        self.trunc = self.G.mean_latent(4096).detach().clone()  # 计算潜在空间的均值向量

        # 加载掩码预测网络
        print('----- Load mask network from {} -----'.format(self.masknet_path))
        ckpt = torch.load(self.masknet_path, map_location=torch.device('cpu'))
        self.num_layers_control = ckpt['num_layers_control']  # 可控制的层数
        self.mask_net = nn.ModuleDict({})  # 创建模块字典存储各层的掩码预测网络
        
        # 为每一层创建掩码预测网络
        for layer_idx in range(self.num_layers_control):
            network_name_str = 'network_{:02d}'.format(layer_idx)

            # 每层的网络信息
            stylespace_dim_layer = self.split_sections[layer_idx]
            input_dim = stylespace_dim_layer
            output_dim = stylespace_dim_layer
            inner_dim = stylespace_dim_layer

            # 创建掩码预测器网络
            network_module = MaskPredictor(input_dim, output_dim, inner_dim=inner_dim)
            self.mask_net.update({network_name_str: network_module})
        
        # 加载预训练的掩码网络权重
        self.mask_net.load_state_dict(ckpt['mask_net'])
        self.mask_net.to(self.device).eval()

        # 初始化人脸对齐工具
        self.fa = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, device='cuda')
        
        ### 加载图像逆向映射模型，用于将真实图像映射到StyleGAN2潜在空间 ###
        self.encoder_path = stylegan2_ffhq_1024['e4e_inversion_model']
        print('----- Load e4e encoder from {} -----'.format(self.encoder_path))
        ckpt = torch.load(self.encoder_path, map_location='cpu')
        opts = ckpt['opts']
        opts['output_size'] = self.image_resolution
        opts['checkpoint_path'] = self.encoder_path
        opts['device'] = self.device
        opts['channel_multiplier'] = self.channel_multiplier
        # opts['dataset'] = self.dataset
        opts = Namespace(**opts)
        self.encoder = pSp(opts, self.device)  # 创建e4e编码器
        self.encoder.to(self.device).eval()

    def reenact_pair(self, source_code, target_code):
        """
        执行人脸表情重定向，将源人脸的表情迁移到目标人脸上
        
        参数：
        - source_code: 源人脸的潜在代码（控制表情）
        - target_code: 目标人脸的潜在代码（控制身份）
        
        返回：
        - source_img: 源人脸图像
        - target_img: 目标人脸图像
        - reenacted_img: 重定向后的人脸图像（目标人脸身份+源人脸表情）
        """
        with torch.no_grad():  # 不计算梯度，节省内存
            # 获取源人脸的风格空间表示
            source_img, style_source, w_source, noise_source = generate_image(self.G, source_code, self.truncation,
                                                                              self.trunc, self.image_resolution,
                                                                              self.split_sections,
                                                                              input_is_latent=self.input_is_latent,
                                                                              return_latents=True,
                                                                              resize_image=self.resize_image)

            # 获取目标人脸的风格空间表示
            target_img, style_target, w_target, noise_target = generate_image(self.G, target_code, self.truncation,
                                                                              self.trunc, self.image_resolution,
                                                                              self.split_sections,
                                                                              input_is_latent=self.input_is_latent,
                                                                              return_latents=True,
                                                                              resize_image=self.resize_image)
            
            # 生成每层的掩码，用于控制风格空间中哪些部分需要迁移
            masks_per_layer = []
            for layer_idx in range(self.num_layers_control):
                network_name_str = 'network_{:02d}'.format(layer_idx)
                style_source_idx = style_source[layer_idx]  # 源人脸当前层的风格向量
                style_target_idx = style_target[layer_idx]  # 目标人脸当前层的风格向量
                styles = style_source_idx - style_target_idx  # 计算风格差异
                mask_idx = self.mask_net[network_name_str](styles)  # 预测掩码
                masks_per_layer.append(mask_idx)

            # 连接所有层的掩码和风格向量
            mask = torch.cat(masks_per_layer, dim=1)
            style_source = torch.cat(style_source, dim=1)
            style_target = torch.cat(style_target, dim=1)

            # 生成新的风格空间表示，结合源和目标的风格，根据掩码控制迁移程度
            new_style_space = generate_new_stylespace(style_source, style_target, mask,
                                                      num_layers_control=self.num_layers_control)
            # 将新的风格空间分割回原始的层结构
            new_style_space = list(
                torch.split(tensor=new_style_space, split_size_or_sections=self.split_sections, dim=1))
            # 使用解码器生成重定向后的图像
            reenacted_img = decoder(self.G, new_style_space, w_source, noise_source, resize_image=self.resize_image)

        return source_img, target_img, reenacted_img

    def forward(self, img_wm_device):
        """
        模型前向传播函数
        
        参数：
        - img_wm_device: 包含水印图像、原始图像和设备信息的元组
        
        返回：
        - 在'test'模式下：返回水印图像经过表情重定向后的结果
        - 在'train'模式下：返回水印图像和原始图像经过表情重定向后的结果
        """
        img_wm = img_wm_device[0].to(self.device)  # 水印图像
        img = img_wm_device[1].to(self.device)  # 原始图像

        # 循环移动图像批次，用于创建源图像（将下一张图像作为当前图像的源）
        img_source = torch.roll(img, 1, 0)

        # 确保截断向量在正确的设备上
        self.trunc = self.trunc.to(img_wm.device)

        # 将源图像和目标图像逆向映射到潜在空间
        inv_image, source_code = invert_image(img_source, self.encoder, self.G, self.truncation, self.trunc)
        inv_image, target_code = invert_image(img_wm, self.encoder, self.G, self.truncation, self.trunc)
        
        # 执行表情重定向
        source_img, target_img, reenacted_img_wm = self.reenact_pair(target_code, source_code)

        # 根据模式返回不同的结果
        if self.mode != 'train':
            return reenacted_img_wm
        else:
            # 训练模式下还需要对原始图像进行表情重定向
            inv_image, target_code = invert_image(img, self.encoder, self.G, self.truncation, self.trunc)
            source_img, target_img, reenacted_img = self.reenact_pair(target_code, source_code)
            return reenacted_img_wm, reenacted_img


class HyperReenactModel(nn.Module):
    """
    HyperReenactModel - 基于超网络的人脸表情重定向模型
    
    该类实现了基于论文的人脸重定向技术，通过超网络将源人脸的身份特征与目标人脸的姿态特征结合，
    生成保持源身份同时拥有目标表情的重定向人脸图像。
    
    主要功能：
    - 加载预训练的姿态编码器(DECA)和外观编码器(ArcFace)
    - 使用e4e编码器将真实图像逆向映射到StyleGAN2的潜在空间
    - 通过超网络生成权重增量，控制StyleGAN2生成器重定向人脸表情
    - 实现高质量的人脸表情重定向效果
    """
    
    def __init__(self, img_size, device, mode='test'):
        """
        初始化HyperReenact模型
        
        参数：
        - img_size: 输出图像的尺寸
        - device: 运行设备（如'cuda'或'cpu'）
        - mode: 运行模式，可选'train'(训练)或'test'(测试)
        """
        super(HyperReenactModel, self).__init__()
        self.img_size = img_size  # 保存输出图像尺寸
        self.mode = mode  # 保存运行模式
        self.device = device  # 保存运行设备
        
        # 设置随机种子以确保结果可复现
        seed = 0
        random.seed(seed)
        
        # 设置模型路径
        hyperreenact_root = './model/HyperReenact'
        self.model_path = os.path.join(hyperreenact_root, 'pretrained_models/hypernetwork.pt')
        
        # 从配置中获取参数
        self.image_resolution = model_arguments['image_resolution']
        self.deca_layer = model_arguments['deca_layer']
        self.arcface_layer = model_arguments['arcface_layer']
        
        # 加载辅助模型
        self.load_auxiliary_models()
        
        # 加载主模型
        self.load_models()
        
        # 创建图像池，用于调整最终输出的尺寸
        self.face_pool = torch.nn.AdaptiveAvgPool2d((self.img_size, self.img_size))
    
    def load_auxiliary_models(self):
        """
        加载辅助模型，包括人脸关键点检测器、姿态编码器、外观编码器和e4e编码器
        """
        # 加载人脸关键点检测器
        sfd_detector_path = os.path.join('./model/HyperReenact', model_arguments['sfd_detector_path'])
        self.landmarks_est = LandmarksEstimation(type='2D', path_to_detector=sfd_detector_path)
        
        ################ 姿态编码器 ################
        print('********* 加载姿态编码器 *********')
        pose_encoder_path = os.path.join('./model/HyperReenact', model_arguments['pose_encoder_path'])
        self.pose_encoder = DECAEncoder(layer=self.deca_layer).to(self.device)
        ckpt = torch.load(pose_encoder_path, map_location='cpu')
        self.pose_encoder.load_state_dict(ckpt['E_flame'])
        self.pose_encoder.eval()
        
        ############# 外观编码器 #############
        print('********* 加载外观编码器 *********')
        app_encoder_path = os.path.join('./model/HyperReenact', model_arguments['app_encoder_path'])
        self.appearance_encoder = ArcFaceEncoder(num_layer=self.arcface_layer).to(self.device)
        ckpt = torch.load(app_encoder_path, map_location='cpu')
        d_filt = {'facenet.{}'.format(k): v for k, v in ckpt.items()}
        self.appearance_encoder.load_state_dict(d_filt)
        self.appearance_encoder.eval()
        
        ############# e4e编码器 #############
        print('********* 加载Encoder4Editing *********')
        e4e_path = os.path.join('./model/HyperReenact', model_arguments['e4e_path'])
        self.encoder = Encoder4Editing(50, 'ir_se', self.image_resolution).to(self.device)
        ckpt = torch.load(e4e_path)
        self.encoder.load_state_dict(ckpt['e'])
        self.encoder.eval()
    
    def load_models(self):
        """
        加载HyperReenact主模型
        """
        print('********* 加载HyperReenact模型 *********')
        opts = {}
        opts['root_path'] = './model/HyperReenact'
        opts['device'] = self.device
        opts['deca_layer'] = self.deca_layer
        opts['arcface_layer'] = self.arcface_layer
        opts['checkpoint_path'] = self.model_path
        opts['output_size'] = self.image_resolution
        opts['channel_multiplier'] = model_arguments['channel_multiplier']
        opts['layers_to_tune'] = model_arguments['layers_to_tune']
        opts['mode'] = model_arguments['mode']
        opts['stylegan_weights'] = os.path.join('./model/HyperReenact', model_arguments['generator_weights'])
        opts['n_hypernet_outputs'] = 20  # 256图像分辨率
        
        opts = Namespace(**opts)
        self.net = Hypernetwork_reenact(opts).to(self.device)
        self.net.eval()
        
        # 设置截断参数
        self.truncation = 0.7
        self.trunc = self.net.decoder.mean_latent(4096).detach().clone()
    
    def get_identity_embeddings(self, image):
        """
        获取图像的身份嵌入向量
        
        参数：
        - image: 输入图像张量
        
        返回：
        - id_hat: 身份嵌入向量
        - f_app: 外观特征图
        """
        with torch.no_grad():
            # 获取关键点，使用get_landmarks_from_batch方法处理批次图像
            landmarks = self.landmarks_est.get_landmarks_from_batch(image)
            id_hat, f_app = self.appearance_encoder(image, landmarks)
            return id_hat, f_app
    
    def get_pose_embeddings(self, image):
        """
        获取图像的姿态嵌入向量
        
        参数：
        - image: 输入图像张量
        
        返回：
        - pose_hat: 姿态嵌入向量
        - f_pose: 姿态特征图
        """
        with torch.no_grad():
            # 预处理图像用于姿态编码器
            image_pose = image.clone()
            image_prepro = torch.zeros(image_pose.shape[0], 3, 224, 224).to(self.device)
            for k in range(image_pose.shape[0]):
                # 归一化到[0,1]范围
                image_pose[k].clamp_(-1, 1)
                image_pose[k] = (image_pose[k] + 1) / 2.0
                # 转换为DECA格式
                image_prepro[k] = F.interpolate(image_pose[k].unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=True).squeeze(0)
            
            pose_hat, f_pose = self.pose_encoder(image_prepro)
            return pose_hat, f_pose
    
    def reenact_pair(self, source_img, target_img):
        """
        执行人脸表情重定向，将源人脸的身份与目标人脸的姿态结合
        
        参数：
        - source_img: 源人脸图像（控制身份）
        - target_img: 目标人脸图像（控制姿态）
        
        返回：
        - reenacted_img: 重定向后的人脸图像（源人脸身份+目标人脸姿态）
        """
        with torch.no_grad():
            # 获取源图像的身份嵌入
            _, f_app = self.get_identity_embeddings(source_img)
            # 获取目标图像的姿态嵌入
            _, f_pose = self.get_pose_embeddings(target_img)
            
            # 将源图像编码到潜在空间
            source_code = self.encoder(source_img)
            
            # 执行重定向，设置return_latents=False只返回图像
            reenacted_image = self.net.forward(
                f_pose=f_pose,
                f_app=f_app,
                codes=source_code,
                truncation=self.truncation,
                trunc=self.trunc,
                return_latents=False
            )
            
            # 调整输出尺寸
            if self.image_resolution != self.img_size:
                reenacted_image = self.face_pool(reenacted_image)
            
            return reenacted_image
    
    def forward(self, img_wm_device):
        """
        模型前向传播函数
        
        参数：
        - img_wm_device: 包含水印图像、原始图像和设备信息的元组
        
        返回：
        - 在'test'模式下：返回水印图像经过表情重定向后的结果
        - 在'train'模式下：返回水印图像和原始图像经过表情重定向后的结果
        """
        img_wm = img_wm_device[0].to(self.device)  # 水印图像
        img = img_wm_device[1].to(self.device)  # 原始图像
        
        # 循环移动图像批次，用于创建源图像（将下一张图像作为当前图像的源）
        img_source = torch.roll(img, 1, 0)
        
        # 确保图像尺寸正确
        if img_wm.shape[-1] != self.image_resolution:
            img_wm = F.interpolate(img_wm, size=(self.image_resolution, self.image_resolution), mode='bilinear', align_corners=True)
        if img_source.shape[-1] != self.image_resolution:
            img_source = F.interpolate(img_source, size=(self.image_resolution, self.image_resolution), mode='bilinear', align_corners=True)
        
        # 执行表情重定向（源身份+目标姿态）
        reenacted_img_wm = self.reenact_pair(img_source, img_wm)
        
        # 根据模式返回不同的结果
        if self.mode != 'train':
            return reenacted_img_wm
        else:
            # 训练模式下还需要对原始图像进行表情重定向
            if img.shape[-1] != self.image_resolution:
                img = F.interpolate(img, size=(self.image_resolution, self.image_resolution), mode='bilinear', align_corners=True)
            reenacted_img = self.reenact_pair(img_source, img)
            return reenacted_img_wm, reenacted_img


class StarGanModel(nn.Module):
    """
    StarGAN模型封装类，用于实现人脸表情重定向(Face Reenactment)功能
    
    主要功能：
    - 加载预训练的StarGAN模型
    - 实现人脸表情迁移/重定向
    - 支持训练和测试两种模式
    """
    
    def __init__(self, img_size, mode='test'):
        """
        初始化StarGAN模型
        
        参数：
        - img_size: 输出图像尺寸
        - mode: 运行模式，可选'train'(训练)或'test'(测试)
        """
        super(StarGanModel, self).__init__()
        self.img_size = img_size  # 保存输出图像尺寸
        self.mode = mode  # 保存运行模式
        
        # 创建命令行参数解析器
        parser = argparse.ArgumentParser()
        # 获取模型配置参数
        self.args = self.get_args(parser)
        
        # 设置随机种子以保证结果可复现
        torch.manual_seed(self.args.seed)
        
        # 初始化Solver类（StarGAN的训练/测试管理器）
        self.solver = Solver(self.args)
        # 获取StarGAN生成器模型
        # 获取包含所有必要组件的指数移动平均网络集合
        # 这样可以访问style_encoder和generator等多个组件
        self.star_gan = self.solver.nets_ema
        
        # 创建图像缩放变换器：上采样到256x256（模型输入尺寸）
        self.resize_up = transforms.Resize((256, 256))
        # 创建图像缩放变换器：下采样回指定尺寸（模型输出尺寸）
        self.resize_down = transforms.Resize((self.img_size, self.img_size))

    def get_args(self, parser):
        """
        配置模型的超参数和路径
        
        参数：
        - parser: ArgumentParser实例
        
        返回：
        - 解析后的参数对象
        """
        # 模型架构参数
        parser.add_argument('--img_size', type=int, default=256,
                            help='Image resolution')
        parser.add_argument('--num_domains', type=int, default=2,
                            help='Number of domains')
        parser.add_argument('--latent_dim', type=int, default=16,
                            help='Latent vector dimension')
        parser.add_argument('--hidden_dim', type=int, default=512,
                            help='Hidden dimension of mapping network')
        parser.add_argument('--style_dim', type=int, default=64,
                            help='Style code dimension')

        # 损失函数权重参数
        parser.add_argument('--lambda_reg', type=float, default=1,
                            help='Weight for R1 regularization')
        parser.add_argument('--lambda_cyc', type=float, default=1,
                            help='Weight for cyclic consistency loss')
        parser.add_argument('--lambda_sty', type=float, default=1,
                            help='Weight for style reconstruction loss')
        parser.add_argument('--lambda_ds', type=float, default=1,
                            help='Weight for diversity sensitive loss')
        parser.add_argument('--ds_iter', type=int, default=100000,
                            help='Number of iterations to optimize diversity sensitive loss')
        parser.add_argument('--w_hpf', type=float, default=1,
                            help='weight for high-pass filtering')
        parser.add_argument('--resume_iter', type=int, default=100000,
                            help='Iterations to resume training/testing')
        
        # 杂项参数
        parser.add_argument('--mode', type=str, default='sample',
                            choices=['train', 'sample', 'eval', 'align'],
                            help='This argument is used in solver')
        parser.add_argument('--num_workers', type=int, default=4,
                            help='Number of workers used in DataLoader')
        parser.add_argument('--seed', type=int, default=777,
                            help='Seed for random number generator')
        
        # 模型检查点和资源路径
        parser.add_argument('--checkpoint_dir', type=str, default='./model/stargan/expr/checkpoints/celeba_hq',
                            help='Directory for saving network checkpoints')
        parser.add_argument('--wing_path', type=str, default='./model/stargan/expr/checkpoints/wing.ckpt')
        parser.add_argument('--lm_path', type=str, default='./model/stargan/expr/checkpoints/celeba_lm_mean.npz')

        # 训练步骤参数
        parser.add_argument('--print_every', type=int, default=10)
        parser.add_argument('--sample_every', type=int, default=5000)
        parser.add_argument('--save_every', type=int, default=10000)
        parser.add_argument('--eval_every', type=int, default=50000)

        # 解析参数并返回
        args = parser.parse_args()
        return args

    def reenactment(self, source, target, ref):
        """
        执行人脸表情重定向操作
        
        参数：
        - source: 源图像（将应用新表情的图像）
        - target: 目标图像（提供表情信息的图像）
        - ref: 领域引用，控制表情迁移的方向
        
        返回：
        - 重定向后的图像
        """
        # 如果启用了高通滤波，则生成热图掩码
        masks = self.star_gan.fan.get_heatmap(source) if self.args.w_hpf > 0 else None
        
        # 从目标图像中提取风格编码（表情特征）
        s_ref = self.star_gan.style_encoder(target, ref)
        
        # 使用生成器将源图像的表情转换为目标风格
        x_fake = self.star_gan.generator(source, s_ref, masks=masks)
        
        return x_fake

    def forward(self, img_wm_device):
        """
        模型前向传播函数，执行人脸表情重定向的主要逻辑
        
        参数：
        - img_wm_device: 包含水印图像和原始图像的元组
        
        返回：
        - 在测试模式下：重定向后的水印图像
        - 在训练模式下：重定向后的水印图像和原始图像
        """
        # 从输入中提取水印图像和原始图像
        img_wm = img_wm_device[0]  # 带水印的图像
        img = img_wm_device[1]     # 原始图像

        # 将输入图像上采样到模型需要的尺寸
        img_wm = self.resize_up(img_wm)
        img = self.resize_up(img)

        # 创建源图像批次：通过循环移位，使每个图像的源成为上一个图像
        # 这样可以创建连续的表情转换效果
        img_source = torch.roll(img, 1, 0)

        # 获取批处理大小
        N = img_wm.shape[0]
        
        # 随机生成表情参考向量（0或1）
        ref = torch.randint(2, size=(N,), dtype=torch.int)
        
        # 对带水印的图像执行表情重定向
        reenact_img_wm = self.reenactment(img_source, img_wm, ref)
        
        # 根据模式返回不同结果
        if self.mode == 'train':
            # 训练模式下，同时返回水印图像和原始图像的重定向结果
            # 用于训练水印的鲁棒性
            reenact_img = self.reenactment(img_source, img, ref)
            return self.resize_down(reenact_img_wm), self.resize_down(reenact_img)
        else:
            # 测试模式下，只返回水印图像的重定向结果
            return self.resize_down(reenact_img_wm)
