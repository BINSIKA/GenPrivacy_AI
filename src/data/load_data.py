from __future__ import annotations
import os
import urllib.request
import zipfile
from path import Path

import pandas as pd
import numpy as np

ADULT_COLUMN = ["age","workclass","fnlwgt","education","education_num","martial_status","occupation","relationship","race","sex","capital_gain","capital_loss","hours_per_week","native_country","income"]
_ADULT_FILE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
_ADULT_ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data.zip"

def _download(url: str, timeout:int =60) ->bytes:
    req = urllib.request.Request(url, headers ={'Uaer-Agent':"GenPrivacy-AI/0.1"})
    