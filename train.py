import os
import time
import torch
import random
import argparse
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist

from tqdm import tqdm
from datetime import datetime
from dataset import ADAEDataset
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn.parallel import DistributedDataParallel as DDP
from models import ADAE, LabelLoss, SpatialLoss, TemporalLoss, Metrics

class Initalizer:
    def __init__(self, args):
        self.setup_torch()
        args = self.setup_ddp(args)
        self.seed_everything(args.seed)
        if not args.USE_DEPTHGT: args.max_depth = None

        self.args = args
        self.model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
        }

        self.train_dataset = ConcatDataset([ADAEDataset(args.data_root, mode=args.train_mode, seq_name=seq_name, input_size=518, USE_DEPTHGT=args.USE_DEPTHGT) for seq_name in os.listdir(os.path.join(args.data_root, "train"))])
        self.val_dataset = ConcatDataset([ADAEDataset(args.data_root, mode="val", seq_name=seq_name, input_size=518, USE_DEPTHGT=args.USE_DEPTHGT) for seq_name in os.listdir(os.path.join(args.data_root, "val"))])

    def setup_torch(self):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
            
    def setup_ddp(self, args):
        args.rank = int(os.environ["RANK"])
        args.local_rank = int(os.environ["LOCAL_RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl", device_id=args.local_rank)
        torch.cuda.set_device(args.local_rank)
        return args
    
    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def test_runtime(self, model, dummy_size=[518, 742]):
        model.eval()
        with torch.no_grad():
            dummy_image = torch.randn(1, 3, dummy_size[0], dummy_size[1]).to(self.args.local_rank)
            dummy_event = torch.randn(1, 5, dummy_size[0], dummy_size[1]).to(self.args.local_rank)
            for _ in range(50): model(dummy_image, dummy_event)
            torch.cuda.synchronize()
            start = time.time()
            for _ in range(200): model(dummy_image, dummy_event)
            torch.cuda.synchronize()
            end = time.time()
            print(f"Runtime: {(end - start) * 1000 / 200}ms")
        model.train()
    
    def freeze_params(self, model):
        for param in model.pretrained.parameters(): param.requires_grad = False
        for param in model.adapter.parameters():    param.requires_grad = False if self.args.train_mode == "pretrain" else True
        for param in model.depth_head.parameters(): param.requires_grad = False
        trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
        if self.args.rank == 0:
            print(f"Event encoder parameters: {sum(p.numel() for p in model.ev_encoder.parameters()) / 1e6}M")
            print(f"Event projector parameters: {sum(p.numel() for p in model.adjust_ev.parameters()) / 1e6}M")
            print(f"Adapter parameters: {sum(p.numel() for p in model.adapter.parameters()) / 1e6}M")
            print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params) / 1e6}M")
        return trainable_params
    
    def clean_state_dict(self, state_dict, model):
        model_dict = model.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace('module.', '') if k.startswith('module.') else k
            if new_key not in model_dict: continue
            if model_dict[new_key].shape != v.shape: continue
            new_state_dict[new_key] = v
        return new_state_dict
    
    def __call__(self):
        if self.args.rank == 0:
            os.makedirs(self.args.save_dir, exist_ok=True)
            if self.args.log_name is None: self.args.log_name = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer = SummaryWriter(log_dir=os.path.join(self.args.log_dir, self.args.log_name))
        else:
            writer = None

        train_sampler = DistributedSampler(self.train_dataset, num_replicas=self.args.world_size, rank=self.args.rank, shuffle=True)
        val_sampler = DistributedSampler(self.val_dataset, num_replicas=self.args.world_size, rank=self.args.rank, shuffle=False)
        train_loader = DataLoader(self.train_dataset, batch_size=self.args.batch_size, sampler=train_sampler, num_workers=self.args.num_workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(self.val_dataset, batch_size=self.args.batch_size, sampler=val_sampler, num_workers=self.args.num_workers, pin_memory=True)

        start_epoch = 0
        val_acc_max = 0.0
        model = ADAE(**self.model_configs[self.args.encoder], max_depth=self.args.max_depth, rank=self.args.local_rank)

        if self.args.checkpoint is None:
            model.load_state_dict(torch.load(f"models/depth_anything_v2/pretrained_weights/depth_anything_v2_{self.args.encoder}.pth", map_location="cpu"), strict=False)
        else:
            state = torch.load(self.args.checkpoint, map_location="cpu")
            model.load_state_dict(self.clean_state_dict(state["model_state_dict"], model), strict=False)
            if self.args.RESUME:
                start_epoch = state["epoch"] + 1
                val_acc_max = state["val_acc_max"]
        
        model = model.to(self.args.local_rank)
        if self.args.rank == 0: self.test_runtime(model)
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        trainable_params = self.freeze_params(model)
        for p in trainable_params: p.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
        model = DDP(model, device_ids=[self.args.local_rank], output_device=self.args.local_rank, find_unused_parameters=True)

        optimizer = optim.AdamW(trainable_params, lr=self.args.lr, weight_decay=0.05)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.args.num_epochs, eta_min=1e-6)
        if self.args.checkpoint is not None and self.args.RESUME: 
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])

        LossDict = {
            "LabelLoss": LabelLoss(self.args).to(self.args.local_rank),
            "SpatialLoss": SpatialLoss().to(self.args.local_rank),
            "TemporalLoss": TemporalLoss().to(self.args.local_rank)
        }

        metrics = Metrics()

        return writer, train_loader, val_loader, train_sampler, model, optimizer, scheduler, trainable_params, start_epoch, val_acc_max, LossDict, metrics

def reduce_mean(tensor, nprocs):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= nprocs
    return rt

def val(args, epoch, writer, model, val_loader, LabelLoss):
    model.eval()
    
    metrics = Metrics()
    with torch.no_grad():
        for samples in tqdm(val_loader, desc="Validating", disable=(dist.get_rank() != 0)):
            images = samples['image'].to(args.local_rank)
            events = samples['event'].to(args.local_rank)
            depths = samples['depth'].to(args.local_rank)

            outputs = model(images, events) if args.train_mode == "train" else model(images, events, isPretrain=True)

            loss_label = LabelLoss(outputs, depths)
            metrics(outputs, depths)

    local_metrics = metrics.get_mean()
    global_metrics = {}
    for k, v in local_metrics.items():
        val_tensor = torch.tensor(v).to(args.local_rank)
        val_tensor = reduce_mean(val_tensor, args.world_size)
        global_metrics[k] = val_tensor.item()

    if dist.get_rank() == 0:
        writer.add_scalar("Val_Loss/LabelLoss", loss_label.detach(), epoch)
        writer.add_scalar("Val_Metrics/DeltaAcc1", global_metrics["delta_acc1"], epoch)
        writer.add_scalar("Val_Metrics/DeltaAcc2", global_metrics["delta_acc2"], epoch)
        writer.add_scalar("Val_Metrics/DeltaAcc3", global_metrics["delta_acc3"], epoch)
        writer.add_scalar("Val_Metrics/AbsRelError", global_metrics["absrel_error"], epoch)
        writer.add_scalar("Val_Metrics/GradError", global_metrics["grad_error"], epoch)
        writer.add_image("Val/Event", make_grid(events[0].unsqueeze(1), nrow=events[0].shape[0], normalize=True), global_step=epoch)
        writer.add_image("Val/Image", make_grid(images[0], nrow=1, normalize=True), global_step=epoch)
        writer.add_image("Val/Depth", make_grid(depths[0], nrow=1, normalize=True), global_step=epoch)
        writer.add_image("Val/Result", make_grid(outputs[0], nrow=1, normalize=True), global_step=epoch)

    return global_metrics

def main(args):
    writer, train_loader, val_loader, train_sampler, model, optimizer, scheduler, trainable_params, start_epoch, val_acc_max, LossDict, metrics = Initalizer(args)()

    for epoch in range(start_epoch, args.num_epochs):
        train_sampler.set_epoch(epoch)
        model.train()

        for batch_idx, samples in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} Training", disable=(args.rank != 0))):
            images = samples['image'].to(args.local_rank)
            events = samples['event'].to(args.local_rank)
            depths = samples['depth'].to(args.local_rank)

            if args.train_mode == "train":
                maskss = samples['masks'].to(args.local_rank)
                maskts_future = samples['maskt_future'].to(args.local_rank)
                maskts_history = samples['maskt_history'].to(args.local_rank)

            optimizer.zero_grad()

            if args.train_mode == "train":
                outputs, outputs_ev, loss_spatial, loss_temporal = model(images, events, maskss, maskts_future, maskts_history, LossDict["SpatialLoss"], LossDict["TemporalLoss"], isPretrain=False)
                loss_spatial = torch.mean(loss_spatial) * 0.2
                loss_temporal = torch.mean(loss_temporal) * 0.1
                loss = loss_spatial + loss_temporal
            else:
                outputs_ev, loss_pretrain = model(images, events, isPretrain=True)
                loss_pretrain = torch.mean(loss_pretrain)
                loss = loss_pretrain
            
            loss_label = LossDict["LabelLoss"](outputs, depths) if args.train_mode == "train" else torch.tensor(0.0).to(args.local_rank)
            loss_label_ev = LossDict["LabelLoss"](outputs_ev, depths)
            loss += (loss_label + loss_label_ev)

            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            
            if args.rank == 0 and (batch_idx % args.log_every_batch == 0):
                global_step = epoch * len(train_loader) + batch_idx
                writer.add_scalar("Train_LR/LR", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("Train_Loss/AllLoss", loss.detach(), global_step)
                writer.add_scalar("Train_Loss/LabelLoss_ev", loss_label_ev.detach(), global_step)
                if args.train_mode == "train":
                    writer.add_scalar("Train_Loss/LabelLoss", loss_label.detach(), global_step)
                    writer.add_scalar("Train_Loss/SpatialLoss", loss_spatial.detach(), global_step)
                    writer.add_scalar("Train_Loss/TemporalLoss", loss_temporal.detach(), global_step)
                    writer.add_scalar("Train_Metrics/DeltaAcc", metrics.delta_acc1(outputs, depths).detach(), global_step)
                    writer.add_scalar("Train_Metrics/AbsRelError", metrics.absrel_error(outputs, depths).detach(), global_step)
                    writer.add_scalar("Train_Metrics/GradError", metrics.grad_error(outputs, depths).detach(), global_step)
                else:
                    writer.add_scalar("Train_Loss/PretrainLoss", loss_pretrain.detach(), global_step)
                    writer.add_scalar("Train_Metrics/DeltaAcc", metrics.delta_acc1(outputs_ev, depths).detach(), global_step)
                    writer.add_scalar("Train_Metrics/AbsRelError", metrics.absrel_error(outputs_ev, depths).detach(), global_step)
                    writer.add_scalar("Train_Metrics/GradError", metrics.grad_error(outputs_ev, depths).detach(), global_step)

                writer.add_image("Train/Event", make_grid(events[0].unsqueeze(1), nrow=events[0].shape[0], normalize=True), global_step=global_step)
                writer.add_image("Train/Image", make_grid(images[0], nrow=1, normalize=True), global_step=global_step)
                writer.add_image("Train/Depth", make_grid(depths[0], nrow=1, normalize=True), global_step=global_step)
                writer.add_image("Train/Result_ev", make_grid(outputs_ev[0], nrow=1, normalize=True), global_step=global_step)
                if args.train_mode == "train":
                    writer.add_image("Train/Result", make_grid(outputs[0], nrow=1, normalize=True), global_step=global_step)
                    writer.add_image("Train/Masks", make_grid(maskss[0], nrow=1, normalize=True), global_step=global_step)
                    writer.add_image("Train/MasktFuture", make_grid(maskts_future[0], nrow=1, normalize=True), global_step=global_step)
                    writer.add_image("Train/MasktHistory", make_grid(maskts_history[0], nrow=1, normalize=True), global_step=global_step)
        
        val_metrics = val(args, epoch, writer, model, val_loader, LossDict["LabelLoss"])

        scheduler.step()

        if args.rank == 0:
            print(f"Val Metrics: DeltaAcc1-{val_metrics['delta_acc1']:.4f}, DeltaAcc2-{val_metrics['delta_acc2']:.4f}, DeltaAcc3-{val_metrics['delta_acc3']:.4f}, AbsRelError-{val_metrics['absrel_error']:.4f}, GradError-{val_metrics['grad_error']:.4f}\n")

            if val_metrics["delta_acc1"] >= val_acc_max:
                val_acc_max = val_metrics["delta_acc1"]
                torch.save({
                    "model_state_dict": model.module.state_dict()
                }, os.path.join(args.save_dir, "best_model.pth"))

            if epoch % args.save_every_epoch == 0:
                torch.save({
                    "epoch": epoch,
                    "val_acc_max": val_acc_max,
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }, os.path.join(args.save_dir, f"ADAE_{epoch}.pth"))
        
        dist.barrier()

    if args.rank == 0:
        writer.close()
        print("Training Finished!")

    dist.destroy_process_group()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train ADAE model")
    parser.add_argument("--train_mode",         type=str,   default="train",                help="Train mode (pretrain / train)"    )
    parser.add_argument("--seed",               type=int,   default=42,                     help="Random seed"                      )
    parser.add_argument("--data_root",          type=str,   default="data/DSEC",            help="Data root directory"              )
    parser.add_argument("--batch_size",         type=int,   default=6,                      help="Batch size"                       )
    parser.add_argument("--num_workers",        type=int,   default=20,                     help="Number of workers for data loader")
    parser.add_argument("--num_epochs",         type=int,   default=100,                    help="Number of epochs"                 )
    parser.add_argument("--lr",                 type=float, default=1e-4,                   help="Learning rate"                    )
    parser.add_argument("--encoder",            type=str,   default="vitl",                 help="Encoder type"                     )
    parser.add_argument("--save_dir",           type=str,   default="checkpoints/ADAE",     help="Save directory"                   )
    parser.add_argument("--save_every_epoch",   type=int,   default=1,                      help="Save every epoch"                 )
    parser.add_argument("--checkpoint",         type=str,   default=None,                   help="Ckpt or pretrained model"         )
    parser.add_argument("--RESUME",                         action="store_true",            help="Recover from checkpoint"          )
    parser.add_argument("--log_dir",            type=str,   default="logs",                 help="Log directory"                    )
    parser.add_argument("--log_name",           type=str,   default="ADAE",                 help="Log name"                         )
    parser.add_argument("--log_every_batch",    type=int,   default=40,                     help="Log every batch"                  )
    parser.add_argument("--min_depth",          type=float, default=0.001,                  help="Minimum depth"                    )
    parser.add_argument("--max_depth",          type=float, default=None,                   help="Maximum depth"                    )
    parser.add_argument("--USE_DEPTHGT",                    action="store_true",            help="Use depthgt from sensors"         )
    main(parser.parse_args())