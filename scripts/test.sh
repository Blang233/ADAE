# TEST_Multi
OMP_NUM_THREADS=1 \
torchrun    --nproc_per_node=6  test.py \
            --test_mode         adae \
            --data_root         /path/to/data_root \
            --checkpoint        /path/to/checkpoint \
            --batch_size        34 \
            --save_dir          /path/to/save_dir \
            --save_npy

# TEST_Single
# OMP_NUM_THREADS=1 \
# torchrun    --nproc_per_node=1  test.py \
#             --test_mode         adae \
#             --img_path          /path/to/img_path \
#             --event_path        /path/to/event_path \
#             --checkpoint        /path/to/checkpoint \
#             --save_dir          /path/to/save_dir \
#             --save_npy