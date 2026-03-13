import os
import random
import numpy as np
import torch


def setSeeds(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    #torch.set_num_threads(6)
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    # When running on the CuDNN backend, two further options must be set
    # is not possible
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = False