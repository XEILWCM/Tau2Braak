import sys
sys.dont_write_bytecode = True
import torch
import torch.nn as nn
from models.baselines.diffseg.shared import EXTERNAL
BTCV = str(EXTERNAL / 'Diff-UNet' / 'BTCV')
if BTCV not in sys.path:
    sys.path.insert(0, BTCV)
from guided_diffusion.gaussian_diffusion import LossType, ModelMeanType, ModelVarType, get_named_beta_schedule
from guided_diffusion.resample import UniformSampler
from guided_diffusion.respace import SpacedDiffusion, space_timesteps
from light_training.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from unet.basic_unet import BasicUNetEncoder
from unet.basic_unet_denose import BasicUNetDe
N_TARGETS = 9
FEATURES = [64, 64, 128, 256, 512, 64]
PATCH = (96, 96, 96)

class DiffUNet(nn.Module):

    def __init__(self, n_targets=N_TARGETS):
        super().__init__()
        self.n_targets = n_targets
        self.embed_model = BasicUNetEncoder(3, 1, 2, FEATURES)
        self.model = BasicUNetDe(3, n_targets + 1, n_targets, FEATURES, act=('LeakyReLU', {'negative_slope': 0.1, 'inplace': False}))
        betas = get_named_beta_schedule('linear', 1000)
        self.diffusion = SpacedDiffusion(use_timesteps=space_timesteps(1000, [1000]), betas=betas, model_mean_type=ModelMeanType.START_X, model_var_type=ModelVarType.FIXED_LARGE, loss_type=LossType.MSE)
        self.sample_diffusion = SpacedDiffusion(use_timesteps=space_timesteps(1000, [10]), betas=betas, model_mean_type=ModelMeanType.START_X, model_var_type=ModelVarType.FIXED_LARGE, loss_type=LossType.MSE)
        self.sampler = UniformSampler(1000)

    def forward(self, image=None, x=None, pred_type=None, step=None, fuse_steps=True):
        if pred_type == 'q_sample':
            noise = torch.randn_like(x).to(x.device)
            t, weight = self.sampler.sample(x.shape[0], x.device)
            return (self.diffusion.q_sample(x, t, noise=noise), t, noise)
        elif pred_type == 'denoise':
            embeddings = self.embed_model(image)
            return self.model(x, t=step, image=image, embeddings=embeddings)
        elif pred_type == 'ddim_sample':
            embeddings = self.embed_model(image)
            shape = (1, self.n_targets, *image.shape[2:])
            sample_out = self.sample_diffusion.ddim_sample_loop(self.model, shape, model_kwargs={'image': image, 'embeddings': embeddings})
            if not fuse_steps:
                return sample_out['pred_xstart']
            sample_return = torch.zeros(shape)
            for sample in sample_out['all_samples']:
                sample_return += sample.cpu()
            return sample_return.to(image.device)

def convert_labels(labels, n_targets=N_TARGETS):
    return torch.cat([labels == i for i in range(1, n_targets + 1)], dim=1)

def decode(out):
    best, idx = out.max(dim=0)
    return torch.where(best > 0, idx + 1, torch.zeros_like(idx)).to(torch.uint8)
