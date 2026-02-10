import pandas as pd

from datasets import load_dataset                                                                                                                       
train = pd.read_csv("train.csv")                                                                                                                        
  print(train.head())                                                                                                                                     
  print(train.columns) 