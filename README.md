# CNN 量化选股｜从 K 线图到截面评分

研究如何将连续 40 个交易日的价量信息编码为图像，并用卷积网络学习股票相对收益分组。原实验面向沪深 300 股票池，预测期为 5 个交易日。

## 离线演示

```bash
python -m pip install -r requirements.txt
python demo.py
```

固定随机种子生成三条合成价格路径，渲染 320 × 320 的 RGB 图像，用原训练器的四层卷积模型完成一次前向、反向传播和参数更新。示例标签仅用于测试维度，损失值没有投资含义。

## 研究代码

- [图像生成](cnn_kline_pipeline_v1.py) 包括均线、MACD 和带容量限制的图像缓存。
- [训练入口](train_close_exec_i40r5_cnn_v1.py) 支持分类与截面百分位回归，可比较池化尺寸、Dropout 和学习率。运行 `python train_close_exec_i40r5_cnn_v1.py --help` 查看配置。
- 使用自己的数据时，传入 gzip 压缩的 CSV 样本清单和图片目录。分类至少需要 ts_code、signal_date、split、label_variant，回归需要 target_return。默认训练与验证标记为 train 和 confirmation。图片路径示例为 SYMBOL/2020/SYMBOL_20200102_I40R5.png。

应依据历史成分股建池，仅使用信号日已知行情生成图片，剔除跨越训练和验证边界的标签。仓库不分发历史图像、模型权重或交易记录，未宣称独立样本外收益。
