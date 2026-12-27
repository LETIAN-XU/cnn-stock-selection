"""Synthetic rendering and one optimization step. No prices are downloaded."""
import torch
import numpy as np
import pandas as pd
from cnn_kline_pipeline_v1 import prepare_features, _draw_chart
from train_close_exec_i40r5_cnn_v1 import I40CNN, image_tensor

rng = np.random.default_rng(42)
torch.manual_seed(42)
torch.set_num_threads(2)
days = pd.bdate_range("2020-01-01", periods=140)
inputs = []
for i in range(3):
    close = 100*np.exp(rng.normal(0,.012,len(days)).cumsum())
    opening = close*rng.uniform(.99,1.01,len(days))
    volume = rng.integers(1000,5000,len(days))
    bars = pd.DataFrame(dict(date=days,open=opening,close=close,
        high=np.maximum(close,opening)*1.01,low=np.minimum(close,opening)*.99,
        volume=volume,amount=volume*close))
    features = prepare_features(bars, str(i), days)
    image = _draw_chart(features,len(features)-1,40,320)
    inputs.append(image_tensor(image.convert('RGB')))
model = I40CNN(3,False,.5,.25,pool_size=2)
opt = torch.optim.Adam(model.parameters(),lr=.0001)
loss = torch.nn.functional.cross_entropy(model(torch.stack(inputs)),torch.arange(3))
assert torch.isfinite(loss)
loss.backward()
opt.step()
print('Synthetic batch loss:',loss.item())
