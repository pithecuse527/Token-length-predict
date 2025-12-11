export VLLM_MAX_NUM_SEQS=24
export VLLM_GPU_MEMORY_UTILIZATION=0.75
export PYTORCH_ALLOC_CONF=expandable_segments:True

# You may need to adjust batch size and tensor parallel size based on your GPU memory capacity.
# For example, if you have 40GB GPU memory, you can use batch size 32 and tensor parallel size 2.
# If you have 80GB GPU memory, you can use batch size 64 and tensor parallel size 4.

# Run all configured inference jobs sequentially via the Python pipeline helper.
python scripts/run_inference_pipeline.py \
  --gpus_per_job 2 \
  --batch_size 64 \
