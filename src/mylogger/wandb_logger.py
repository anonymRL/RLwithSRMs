import wandb
import os
import sys
import time
from typing import Any
from numbers import Number

directory_path = os.path.dirname(os.path.abspath(__file__))

while os.path.basename(directory_path) != "src":
    directory_path = os.path.dirname(directory_path)
if directory_path not in sys.path:
    sys.path.append(directory_path)

# project imports
from config import setting

class WAndBLogger():
    def __init__(self):
        self._logger = None
        self._init_logger()
        self._tags_defined = set()

    def _init_logger(self):
        if self._logger is not None:
            raise ValueError("Logger is already initialized.")
        
        wandb.login()
        self._logger = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=setting.LOGGER_WANDB_ENTITY_NAME,
            # Set the wandb project where this run will be logged.
            project=setting.LOGGER_WANDB_PROJECT_NAME
        )


    def log(self, tag: str, value: Number, step: int = None):
        """
            Log a scalar value to tensorboard summary writer
            
            Args:
                tag (str): Data identifier
                value (Number): Value to save
                step (int | None): step value to record
        """
        if not isinstance(tag, str):
            raise TypeError("Type of tag='{}' has to be str, but it is '{}'".format(tag, type(tag)))
        if not isinstance(value, Number):
            raise TypeError("Type of value='{}' has to be Number, but it is '{}'".format(value, type(value)))
        try:
            # log to wandb
            if step is None:
                self._logger.log({tag : value})
            else:
                # use for each tag own step counter
                # necessary because you can only log against one gloabl step, otherwise.
                step_metric_name = f"{tag}_step"

                # define metric and step counter if not already defined
                if tag not in self._tags_defined:
                    self._logger.define_metric(step_metric_name, hidden=True)
                    self._logger.define_metric(tag, step_metric=step_metric_name)
                    self._logger.log({})
                self._logger.log({tag : value, step_metric_name : step})
        except Exception as e:
            print("WAndBLogger: Exception during logging to wandb")
