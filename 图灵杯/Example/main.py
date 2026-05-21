from pathlib import Path

import pandas as pd
from utils import *


########Your Model
_BaseModel = MyModel


class MyModel:
    def __init__(self):
        self.target_name_list = get_target_name("./data")
        self.target_index = 0
        self.model_cache = {}

    def predict(self, input_frame):
        if self.target_index >= len(self.target_name_list):
            raise IndexError("Target list is exhausted.")
        target_name = self.target_name_list[self.target_index]
        self.target_index += 1
        target_path = Path(target_name)
        data_dir = Path("./data") if str(target_path.parent) == "." else Path("./data") / target_path.parent
        model_key = str(data_dir)
        if model_key not in self.model_cache:
            self.model_cache[model_key] = _BaseModel(data_dir)
        return self.model_cache[model_key].predict(input_frame, target_path.name)


def do_test():
    target_name_list = get_target_name("./data")
    ensure_dir("./output")

    ########Load Your Model
    model = MyModel()
    for target_name in target_name_list:
        ##########Load Test Data
        input_frame = pd.read_csv("./data/" + target_name)

        ##########Your Predict
        pre_frame = model.predict(input_frame)

        ##########Save Your Data
        output_path = Path("./output") / target_name
        ensure_dir(output_path.parent)
        out_frame = pd.concat([input_frame["Time"], pre_frame], axis=1, ignore_index=True)
        columns = ["Time", "Predict"]
        out_frame.columns = columns
        out_frame.to_csv(output_path, index=False)

        print("Predict", target_name)


if __name__ == "__main__":
    do_test()
