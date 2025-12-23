import os
import cv2
import torch
import argparse
import numpy as np
from tqdm import tqdm
from models import Metrics
from functools import partial
from multiprocessing import Pool, cpu_count

def get_exposure_mask(img, low_thresh=25, high_thresh=230):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.logical_or(gray < low_thresh, gray > high_thresh)

def process_one_sequence(seq_name, args):
    cv2.setNumThreads(0)
    torch.set_num_threads(1)

    metrics_nmlight = Metrics()
    metrics_exlight = Metrics()
    metrics_global = Metrics()
    
    npy_root = os.path.join(args.results_root, seq_name, "npy")
    npy_names = os.listdir(npy_root)
    for npy_name in npy_names:
        npy_path = os.path.join(npy_root, npy_name)
        pred = torch.from_numpy(np.load(npy_path)).unsqueeze(0)

        gt_path = os.path.join(args.gts_root, seq_name, "depth", npy_name)
        gt = torch.from_numpy(np.load(gt_path)).unsqueeze(0)

        img_path = os.path.join(args.gts_root, seq_name, "image", npy_name.replace(".npy", ".png"))
        mask = torch.from_numpy(get_exposure_mask(cv2.imread(img_path))).unsqueeze(0)
        
        masknm = ~mask & (pred > 1e-3) & (gt > 1e-3)
        mask = mask & (pred > 1e-3) & (gt > 1e-3)

        metrics_nmlight(pred, gt, masknm)
        metrics_exlight(pred, gt, mask)
        metrics_global(pred, gt)

    nm_mean = metrics_nmlight.get_mean()
    ex_mean = metrics_exlight.get_mean()
    gl_mean = metrics_global.get_mean()

    with open(os.path.join(args.results_root, seq_name, "metrics_nmlight.txt"), "w") as txt_file:
        for key, value in nm_mean.items(): txt_file.write(f"{key}: {value:.4f}\n")

    with open(os.path.join(args.results_root, seq_name, "metrics_exlight.txt"), "w") as txt_file:
        for key, value in ex_mean.items(): txt_file.write(f"{key}: {value:.4f}\n")
    
    with open(os.path.join(args.results_root, seq_name, "metrics_global.txt"), "w") as txt_file:
        for key, value in gl_mean.items(): txt_file.write(f"{key}: {value:.4f}\n")

    return nm_mean, ex_mean, gl_mean

def main(args):
    metrics_nmlight_all = Metrics().metrics_dict
    metrics_exlight_all = Metrics().metrics_dict
    metrics_global_all = Metrics().metrics_dict

    seq_names = [s for s in os.listdir(args.results_root) if '.' not in s]
    func = partial(process_one_sequence, args=args)
    with Pool(processes=max(1, cpu_count() - 2)) as pool:
        results = list(tqdm(pool.imap(func, seq_names), total=len(seq_names), desc="Total Progress"))

    for res in results:
        if res is None: continue
        nm_mean, ex_mean, gl_mean = res
        for key, value in nm_mean.items(): metrics_nmlight_all[key].append(value)
        for key, value in ex_mean.items(): metrics_exlight_all[key].append(value)
        for key, value in gl_mean.items(): metrics_global_all[key].append(value)

    with open(os.path.join(args.results_root, "metrics_nmlight_all.txt"), "w") as txt_file:
        for key, value in metrics_nmlight_all.items(): txt_file.write(f"{key}: {np.mean(np.array(value)):.4f}\n")

    with open(os.path.join(args.results_root, "metrics_exlight_all.txt"), "w") as txt_file:
        for key, value in metrics_exlight_all.items(): txt_file.write(f"{key}: {np.mean(np.array(value)):.4f}\n")

    with open(os.path.join(args.results_root, "metrics_global_all.txt"), "w") as txt_file:
        for key, value in metrics_global_all.items(): txt_file.write(f"{key}: {np.mean(np.array(value)):.4f}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate ADAE model")
    parser.add_argument("--gts_root",       type=str,   default="data/DSEC/val",    help="Root directory of the gts"    )
    parser.add_argument("--results_root",   type=str,   default=None,               help="Root directory of the results")
    main(parser.parse_args())