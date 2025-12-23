import os
import cv2
import torch
import argparse
import matplotlib
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from tqdm import tqdm
from dataset import EvalTestDataset
from models import ADAE, DepthAnythingV2
from torchvision.transforms import Compose
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from dataset.transform import Resize, NormalizeImage, PrepareForNet

class Initalizer:
    def __init__(self, args):
        args = self.setup_ddp(args)
        args.size_raw = self.get_rawsize(args)

        self.args = args
        self.model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
        }
        self.test_dataset = ConcatDataset([EvalTestDataset(args.data_root, mode=args.test_mode, seq_name=seq_name, input_size=518) for seq_name in os.listdir(args.data_root)]) if args.img_path is None else None

    def setup_ddp(self, args):
        args.rank = int(os.environ["RANK"])
        args.local_rank = int(os.environ["LOCAL_RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl", device_id=args.local_rank)
        torch.cuda.set_device(args.local_rank)
        return args
    
    def get_rawsize(self, args):
        ele_path = os.path.join(args.data_root, os.listdir(args.data_root)[0], "image")
        return cv2.imread(os.path.join(ele_path, os.listdir(ele_path)[0])).shape[:2]

    def remove_module_prefix(self, state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace('module.', '') if k.startswith('module.') else k
            new_state_dict[new_key] = v
        return new_state_dict
    
    def __call__(self):
        os.makedirs(self.args.save_dir, exist_ok=True)
        test_sampler = DistributedSampler(self.test_dataset, num_replicas=self.args.world_size, rank=self.args.rank, shuffle=False) if self.args.img_path is None else None
        test_loader = DataLoader(self.test_dataset, batch_size=self.args.batch_size, sampler=test_sampler, num_workers=self.args.num_workers, pin_memory=True, drop_last=False) if self.args.img_path is None else None

        if self.args.test_mode == "adae":
            model = ADAE(**self.model_configs[self.args.encoder], max_depth=self.args.max_depth, rank=self.args.local_rank)
            model.load_state_dict(self.remove_module_prefix(torch.load(self.args.checkpoint, map_location="cpu")["model_state_dict"]))
        else:
            model = DepthAnythingV2(**self.model_configs[self.args.encoder], max_depth=self.args.max_depth)
            if self.args.checkpoint is None:
                self.args.checkpoint = f"models/depth_anything_v2/pretrained_weights/depth_anything_v2_{self.args.encoder}.pth"
                model_state_dict = torch.load(self.args.checkpoint, map_location="cpu")
            else:
                model_state_dict = self.remove_module_prefix(torch.load(self.args.checkpoint, map_location="cpu")["model_state_dict"])
            model.load_state_dict(model_state_dict)

        model = model.to(self.args.local_rank)
        model = DDP(model, device_ids=[self.args.local_rank], output_device=self.args.local_rank)
        model.eval()

        cmap = matplotlib.colormaps.get_cmap('Spectral_r')

        return test_loader, model, cmap

@torch.no_grad()
def multi_test(args, test_loader, model, cmap):
    for samples in tqdm(test_loader, desc="Testing", disable=(args.rank != 0)):
        images = samples['image'].to(args.device)
        if args.test_mode == "adae":
            events = samples['event'].to(args.device)
        seq_names = samples['seq_name']
        data_names = samples['data_name']
        
        outputs = model(images, events) if args.test_mode == "adae" else model(images)

        depths = F.interpolate(outputs[:, None], (args.size_raw[0], args.size_raw[1]), mode="bilinear", align_corners=True)
        for i, depth in enumerate(depths):
            save_path = os.path.join(args.save_dir, args.test_mode, os.path.basename(args.checkpoint).split(".")[0], seq_names[i])

            depth = depth.squeeze().cpu().numpy()

            if args.save_npy:
                save_path_npy = os.path.join(save_path, "npy")
                os.makedirs(save_path_npy, exist_ok=True)
                np.save(os.path.join(save_path_npy, data_names[i].split('.')[0] + '.npy'), depth)

            depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            depth = cv2.cvtColor((cmap(depth)[:, :, :3] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

            save_path_vis = os.path.join(save_path, "vis")
            os.makedirs(save_path_vis, exist_ok=True)
            cv2.imwrite(os.path.join(save_path_vis, data_names[i]), depth)

@torch.no_grad()
def single_test(args, model, cmap):
    transform = Compose([
        Resize(
            width=args.input_size,
            height=args.input_size,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method='lower_bound',
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    
    image = cv2.imread(args.img_path)
    size_raw = image.shape[:2]
    if args.test_mode == "adae":
        event = np.load(args.event_path) if args.event_path is not None else np.zeros((size_raw[0], size_raw[1], 5))
        if event.shape[-1] != 5:
            event = event.transpose(1, 2, 0)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
    if args.test_mode == "adae" and args.event_path is not None: event = (event - np.min(event)) / (np.max(event) - np.min(event))

    if args.test_mode == "adae":
        sample = transform({'image': image, 'event': event})
        image = torch.from_numpy(sample['image']).unsqueeze(0).to(args.device)
        event = torch.from_numpy(sample['event']).unsqueeze(0).to(args.device)
    else:
        sample = transform({'image': image})
        image = torch.from_numpy(sample['image']).unsqueeze(0).to(args.device)

    output = model(image, event) if args.test_mode == "adae" else model(image)

    depth = F.interpolate(output[:, None], (size_raw[0], size_raw[1]), mode="bilinear", align_corners=True)
    depth = depth.squeeze().cpu().numpy()

    save_path = os.path.join(args.save_dir, args.test_mode)
    
    if args.save_npy:
        save_path_npy = os.path.join(save_path, os.path.basename(args.checkpoint).split(".")[0], "npy")
        os.makedirs(save_path_npy, exist_ok=True)
        np.save(os.path.join(save_path_npy, os.path.basename(args.img_path).split('.')[0] + '.npy'), depth)

    depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    depth = cv2.cvtColor((cmap(depth)[:, :, :3] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    save_path_vis = os.path.join(save_path, os.path.basename(args.checkpoint).split(".")[0], "vis")
    os.makedirs(save_path_vis, exist_ok=True)
    cv2.imwrite(os.path.join(save_path_vis, os.path.basename(args.img_path)), depth)

def main(args):
    test_loader, model, cmap = Initalizer(args)()
    if args.img_path is None:
        multi_test(args, test_loader, model, cmap)
    else:
        single_test(args, model, cmap)
    dist.destroy_process_group()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test ADAE model")
    parser.add_argument("--test_mode",      type=str,   default="adae",                 help="Test mode"                        )
    parser.add_argument("--device",         type=str,   default="cuda",                 help="Device to use"                    )
    parser.add_argument("--data_root",      type=str,   default="data/DSEC/val",        help="Data root directory"              )
    parser.add_argument("--batch_size",     type=int,   default=24,                     help="Batch size"                       )
    parser.add_argument("--num_workers",    type=int,   default=16,                     help="Number of workers for data loader")
    parser.add_argument("--encoder",        type=str,   default="vitl",                 help="Encoder type"                     )
    parser.add_argument("--save_dir",       type=str,   default="results/DSEC/multi",   help="Save directory"                   )
    parser.add_argument("--checkpoint",     type=str,   default=None,                   help="Model weights to load"            )
    parser.add_argument("--img_path",       type=str,   default=None,                   help="Single image path"                )
    parser.add_argument("--event_path",     type=str,   default=None,                   help="Single event path"                )
    parser.add_argument("--input_size",     type=int,   default=518,                    help="Input size"                       )
    parser.add_argument("--max_depth",      type=float, default=None,                   help="Maximum depth"                    )
    parser.add_argument("--save_npy",                   action='store_true',            help="Save depth as npy"                )
    main(parser.parse_args())