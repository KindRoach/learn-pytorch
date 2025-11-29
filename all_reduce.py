import time
import torch
import torch.distributed as dist


def main():
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()

    tensor = torch.arange(rank * 4, rank * 4 + 4, dtype=torch.float32)
    time.sleep(0.1 * rank)  # Ensure print order
    print(f"Rank {rank} before all_reduce: {tensor}")

    dist.all_reduce(tensor)
    time.sleep(0.1 * rank)  # Ensure print order
    print(f"Rank {rank} after all_reduce: {tensor}")

    dist.destroy_process_group()


# run with cmd: torchrun --nproc_per_node=4 all_reduce.py
if __name__ == "__main__":
    main()
