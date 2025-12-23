import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision.transforms import Compose
from .transform import Resize, NormalizeImage, PrepareForNet

class ADAEDataset(Dataset):
    def __init__(self, data_dir, mode="train", seq_name=None, input_size=518, USE_DEPTHGT=False):
        self.mode = mode
        if mode == "pretrain": mode = "train"

        self.image_dir = os.path.join(data_dir, mode, seq_name, "image")
        self.event_dir = os.path.join(data_dir, mode, seq_name, "event")
        self.depth_dir = os.path.join(data_dir, mode, seq_name, "depthgt" if USE_DEPTHGT else "depth")

        if self.mode == "train":
            self.masks_dir = os.path.join(data_dir, mode, seq_name, "masks")
            self.maskt_future_dir = os.path.join(data_dir, mode, seq_name, "maskt_future")
            self.maskt_history_dir = os.path.join(data_dir, mode, seq_name, "maskt_history")

        self.data_names = sorted(os.listdir(self.image_dir), key=lambda x: int(x.split('.')[0]))

        self.transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=True,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet()
        ])

    def __len__(self):
        return len(self.data_names)
    
    def __getitem__(self, idx):
        data_name = self.data_names[idx]
        image_path = os.path.join(self.image_dir, data_name)
        event_path = os.path.join(self.event_dir, data_name.replace('.png', '.npy'))
        depth_path = os.path.join(self.depth_dir, data_name.replace('.png', '.npy'))
        image = cv2.imread(image_path)
        event = np.load(event_path)
        depth = np.load(depth_path)

        if self.mode == "train":
            masks_path = os.path.join(self.masks_dir, data_name.replace('.png', '.npy'))
            maskt_future_path = os.path.join(self.maskt_future_dir, data_name.replace('.png', '.npy'))
            maskt_history_path = os.path.join(self.maskt_history_dir, data_name.replace('.png', '.npy'))
            masks = np.load(masks_path).astype(np.float32)
            maskt_future = np.load(maskt_future_path).astype(np.float32)
            maskt_history = np.load(maskt_history_path).astype(np.float32)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        event = cv2.normalize(event, None, 0, 1, cv2.NORM_MINMAX)
        if self.mode == "train":
            sample = self.transform({'image': image, 'event': event, 'depth': depth, 'masks': masks, 'maskt_future': maskt_future, 'maskt_history': maskt_history})
            sample['image'] = torch.from_numpy(sample['image'])
            sample['event'] = torch.from_numpy(sample['event'])
            sample['depth'] = torch.from_numpy(sample['depth'])
            sample['masks'] = torch.from_numpy(sample['masks'])
            sample['maskt_future'] = torch.from_numpy(sample['maskt_future'])
            sample['maskt_history'] = torch.from_numpy(sample['maskt_history'])
        else:
            sample = self.transform({'image': image, 'event': event, 'depth': depth})
            sample['image'] = torch.from_numpy(sample['image'])
            sample['event'] = torch.from_numpy(sample['event'])
            sample['depth'] = torch.from_numpy(sample['depth'])
        
        return sample

# 写evaluation时再加depthgt
class EvalTestDataset(Dataset):
    def __init__(self, data_dir, mode="adae", seq_name=None, input_size=518, USE_DEPTHGT=False):
        self.mode = mode
        self.seq_name = seq_name

        self.image_dir = os.path.join(data_dir, seq_name, "image")
        if mode == "adae": self.event_dir = os.path.join(data_dir, seq_name, "event")

        self.data_names = sorted(os.listdir(self.image_dir), key=lambda x: int(x.split('.')[0]))

        self.transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=True,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
    
    def __len__(self):
        return len(self.data_names)
    
    def __getitem__(self, idx):
        data_name = self.data_names[idx]
        image_path = os.path.join(self.image_dir, data_name)
        if self.mode == "adae": event_path = os.path.join(self.event_dir, data_name.replace('.png', '.npy'))

        image = cv2.imread(image_path)
        if self.mode == "adae":
            event = np.load(event_path)
            if event.shape[-1] != 5: event = event.transpose(1, 2, 0)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        if self.mode == "adae": event = (event - np.min(event)) / (np.max(event) - np.min(event))

        sample = {"image": image, "event": event} if self.mode == "adae" else {"image": image}
        sample = self.transform(sample)

        sample['image'] = torch.from_numpy(sample['image'])
        if self.mode == "adae": sample['event'] = torch.from_numpy(sample['event'])

        sample['seq_name'] = self.seq_name
        sample['data_name'] = data_name

        return sample