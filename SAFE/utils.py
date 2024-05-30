import torch
import random
import os
import numpy as np
from py3nvml.py3nvml import *

'''
Random settings
'''
def random_setting(seed = 1):
    # random seed setting
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def copy_model_and_grads(source_model, target_model):

    for source_param, target_param in zip(source_model.parameters(), target_model.parameters()):
        target_param.data.copy_(source_param.data)
        if source_param.grad is not None:
            
            if target_param.grad is None:
                target_param.grad = torch.clone(source_param.grad)
            else:
                target_param.grad.data.copy_(source_param.grad.data)
                
    return target_model