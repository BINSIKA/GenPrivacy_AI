from __future__ import annotations
from email.mime import text
import os
import urllib.request
import zipfile
import io
import pandas as pd
import numpy as np
from path import Path


ADULT_COLUMN = ["age","workclass","fnlwgt","education","education_num","martial_status","occupation","relationship","race","sex","capital_gain","capital_loss","hours_per_week","native_country","income"]
_ADULT_FILE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
_ADULT_ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data.zip"

def _download(url:str,timeout: int=60) ->bytes:
    req =urllib.request.Request(url,
                                header={"User-Agent":"GenPrivacy_AI/0.1"})
    with urllib.request.urlopen(url,timeout = timeout ) as resp:
        return resp.read()

def _load_adult_data(raw_dir: str|Path = "data/raw") ->pd.DataFrame:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(Parents =True,exist_ok = True)
    cache = raw_dir /"adult.csv"
    if cache.exists():
        return pd.read_csv("adult.csv")
    try:
        text = _download(_ADULT_FILE_URL).decode("utf-8")
    except Exception:
        zf = zipfile.Zipfile(io.BytesIO(_download(_ADULT_ZIP_URL)))
        text = zf.read("adult.data").decode("utf-8")

df = pd.read_csv(io.StringIO(text), header= None, names = ADULT_COLUMN,skipinitalspace =True, na_values = "?")
for col in df.select_dtypes(include= "object").columns:
    df[col] = df[col].str.strip()
    df["income"] = df["income"].str.rstrip(".")
    df.to_csv(cache, index = False)
    return df



    
                 

    







    
    
