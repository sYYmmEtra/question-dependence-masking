# Copy to env.sh, set the paths, then run `source env.sh` in every new shell.
export QD_WORK=/path/to/a/large/disk
export QD_MODEL_DIR=$QD_WORK/models/Qwen3.5-0.8B-Base   # base model
export QD_CONFIG=$PWD/configs/qwen35_0.8b_4090_teacher.yaml
export QD_TMP=$QD_WORK/tmp                              # merged models, deleted after each evaluation
export HF_HUB_OFFLINE=1                                 # models are loaded from local directories
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$QD_WORK/cache/triton
# flash-linear-attention compiles a small module with Triton on first use and needs a C compiler. Without a system gcc:
# export CC=$CONDA_PREFIX/bin/gcc
# If Triton cannot find libcuda.so, link it to the installed libcuda.so.1 in some directory and point to that directory:
# export TRITON_LIBCUDA_PATH=/path/to/that/directory
