import os
import psutil

def resource_metrics():
    import torch
    return {'rss_mb': psutil.Process(os.getpid()).memory_info().rss / 2**20,
            'peak_cuda_mb': torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None}
