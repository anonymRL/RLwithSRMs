import os
import sys
from pathlib import Path
from numbers import Number

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from mylogger.wandb_logger import WAndBLogger
from mylogger.tensorboard_logger import TensorboardLogger
from config import setting


class _Logger():
    def __init__(self):
        self._wandb_logger = None
        if setting.LOGGER_WITH_WANDB:
            self._wandb_logger = WAndBLogger()
        self._tensorboard_logger = None

    def activate_tensorboard_logger(self, logger_path: Path) -> bool:
        """
            Activate a separate tensorboard logger to log for local usage

            Args:
                logger_path (Path): file path to tensorboar event file

            Returns:
                bool: returns True if logger activation was successfull. Returns False if logger is already activated.
        """
        if not isinstance(logger_path, Path):
            raise TypeError("logger_path must have type Path, but it has type={}".format(type(logger_path)))

        if self._tensorboard_logger is not None:
            return False

        self._tensorboard_logger = TensorboardLogger(logging_path=logger_path)

        return True

    def log(self, tag: str, value: Number, step: int = None):
        """
            Log a scalar value
            
            Args:
                tag (str): Data identifier
                value (Number): Value to save
                global_step (int | None): Global step value to record
        """
        if not isinstance(tag, str):
            raise TypeError("Type of tag='{}' has to be str, but it is '{}'".format(tag, type(tag)))
        if not isinstance(value, Number):
            raise TypeError("Type of value='{}' has to be Number, but it is '{}'".format(value, type(value)))
        
        if self._wandb_logger is not None:
            self._wandb_logger.log(tag, value, step)

        if self._tensorboard_logger is not None:
            self._tensorboard_logger.log(tag, value, step)


logger: _Logger = _Logger()





