# TRAIN
OMP_NUM_THREADS=1 \
torchrun    --nproc_per_node=6  train.py \
            --train_mode        train \
            --data_root         /path/to/data_root \
            --checkpoint        /path/to/checkpoint \
            --batch_size        4 \
            --save_dir          /path/to/save_dir \
            --log_dir           /path/to/log_dir \
            --log_name          log_name 

# RESUME
# OMP_NUM_THREADS=1 \
# torchrun    --nproc_per_node=6  train.py \
#             --train_mode        train \
#             --data_root         /path/to/data_root \
#             --batch_size        4 \
#             --save_dir          /path/to/save_dir \
#             --log_dir           /path/to/log_dir \
#             --log_name          log_name \
#             --checkpoint        /path/to/checkpoint \
#             --RESUME