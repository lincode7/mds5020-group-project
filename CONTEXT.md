# Sentiment Pipeline

MDS5020 小组项目 Subtask 1：对一条财经新闻判断情感（正或负）并给出概率，以容器镜像的形式交付。这份文件只是术语表。

## Language

**Sentiment Image**:
本项目的交付物：可独立运行的容器镜像，只提供 `/predict_sentiment` 一个端点。
_Avoid_: 镜像、the image

**Shared Image**:
课程最终要求的那一份组级镜像，同时提供 `/predict_sentiment` 和 `/predict_topic`。
_Avoid_: 组镜像、final image

**Pipeline**:
把一条 News Text 映射成一个情感标签和一个概率的已训练对象，由预处理、特征提取、分类器、概率校准四段组成；标签是校准后概率较大的那一类。
_Avoid_: model、算法

**Artifact**:
训练完成后落盘的那份 Pipeline，Sentiment Image 启动时加载的即是它。
_Avoid_: model file、权重

**News Text**:
API 请求里 `news_text` 字段的一条待判断文本；训练数据里对应的列叫 `news_title`。
_Avoid_: title、正文、样本

**Predicted-sentiment Probability**:
响应里的 `probability`，指被预测出的那个情感的概率，不是“正面”的概率。
_Avoid_: confidence、score

**CV Score**:
对整个 Pipeline 在训练数据上做分层 5 折交叉验证得到的、折级加权 F1 的均值，是需要提交的数字。
_Avoid_: validation score、准确率

**Holdout**:
助教掌握、用来评分的隐藏测试集。
_Avoid_: test set

**Replay Set**:
本地压测时按顺序回放的 2,000 条训练文本，用来估计 Prediction Time。
_Avoid_: test set、验证集

**Prediction Time**:
对 Holdout 里的条目逐条顺序请求所花的总墙钟时间，不含容器启动。
_Avoid_: latency、推理时间

**Closeness**:
CV Score 与 Holdout 加权 F1 之差的绝对值，越小越好。
_Avoid_: gap、估计误差
