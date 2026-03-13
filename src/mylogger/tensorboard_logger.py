from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from typing import Any
from numbers import Number

class TensorboardLogger():
    def __init__(self, logging_path: Path):
        """
            Args:
                logging_path (Path): path to logging file
        """
        self._logger: SummaryWriter = SummaryWriter(log_dir=logging_path)
        self._logging_path: Path = logging_path
        
    def log(self, tag: str, value: Number, global_step: int|None = None):
        """
            Log a scalar value to tensorboard summary writer
            
            Args:
                tag (str): Data identifier
                value (Number): Value to save
                global_step (int | None): Global step value to record
        """
        if not isinstance(tag, str):
            raise TypeError("Type of tag='{}' has to be str, but it is '{}'".format(tag, type(tag)))
        if not isinstance(value, Number):
            raise TypeError("Type of value='{}' has to be Number, but it is '{}'".format(value, type(value)))
        
        self._logger.add_scalar(tag, value, global_step)