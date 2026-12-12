# 锁定配置与 CV 分数口径

Type: grilling
Mode: HITL
Status: resolved
Claimed by: 主会话（2026-12-12）
Blocked by: 02

## Question

对着「模型对比实验」的对照表，定下最终上线的 Pipeline，以及提交的 CV Score 按什么口径算。

## 要定的事

1. 预处理集合。
2. 分词与特征：是否用 jieba；word 与字符 n-gram 的范围和组合方式。
3. 分类器与正则参数。
4. Predicted-sentiment Probability 怎么来。题目只要求它是被预测类别的概率、落在 [0, 1] 且与标签一致，不评校准。
5. 类别加权与判决阈值。
6. 15 条冲突标签（30 行）、17 组同标签重复（34 行）：训练和 CV 时留还是去。
7. CV Score 口径：固定种子的单次分层 5 折，还是多个种子取平均；在同一个 CV 上挑配置带来的乐观偏差怎么处理；最终提交哪个数。
8. 中英文两组的表现差异是否大到需要处理，还是留在地图的 Not yet specified。
9. 词干或词形还原若在对照表里带来提升，是否接受把 NLTK 打进镜像。WordNet 词形还原还要带上 WordNet 语料，要判断它算不算外部资源。
10. 是否用 FPB 官方文件给英文行打来源标记。只用于分组诊断，不进训练。

## 注意

- 这是 HITL 票。先调用 Skill 工具加载 `grilling` 和 `domain-modeling`，和用户一起定，不要替用户回答。
- F1 优先，速度只设门槛；门槛见地图 Destination。
- 若地图 Not yet specified 里的“已知未知”有了新信息，在这里并入。

## 输入

「模型对比实验」已结，证据都在 [那张票的 Answer](02-model-bakeoff.md)，末尾「给「锁定配置与 CV 分数口径」的输入」一节逐项对应上面十项。原始数字在 `Subtask1-sentiment_analysis/experiments/results/`：`tables.md` 是汇总表，`finalist_seeds.csv` 是逐种子的 CV Score，`diagnostics.json` 是错误分布和学习曲线。

和用户定之前先读的三件事：

- 前 8 名在 5 个种子下分不出高低，怎么选取决于简单和便宜，不取决于 CV Score。
- 两个结构性代价：jieba 的词典常驻约 61 MB，给 LinearSVC 配概率会让每个请求多做 6 次文本转换。
- 第 9 项多了一个事实：词干提取的收益来自留出折里没见过的词，把映射表打进 Artifact 保不住，要用就得让词干器本身进镜像。

## Answer

锁定的 Pipeline：基础清洗、删数字、Porter 词干提取、jieba 分词之后，取 jieba 词 1–2 gram 与 `char_wb` 2–5 gram 的 TF-IDF 并集，喂给 `LinearSVC(C=1)`，外面套 `CalibratedClassifierCV(method="sigmoid", ensemble=False)`，标签取概率较大的那一类。CV Score 按这个带校准的整个对象算：种子 42 的单次分层 5 折是 **84.64**。

它就是对照表里的 `drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1`，只去掉了「LinearSVC 直接给标签」这一步。实现照 [`text.py`](../../../Subtask1-sentiment_analysis/experiments/bakeoff/text.py) 和 [`space.py`](../../../Subtask1-sentiment_analysis/experiments/bakeoff/space.py) 里的同款配置。

### 十项逐一的结论

| 项 | 定下来的做法 | 依据 |
|---|---|---|
| 1 预处理 | 基础清洗、删数字、Porter 词干提取；不删停用词；保留小写 | 删数字在词特征臂上 +0.94、并集臂上约 +0.5；Porter 在并集上 +0.21 ± 0.25；清洗只碰到 50 行以内；删停用词降 1.0–1.1，关小写降 0.4–0.75 |
| 2 分词与特征 | jieba 分词；词 1–2 gram（`token_pattern` 放宽为 `(?u)\b\w+\b`）与 `char_wb` 2–5 gram（`min_df=2`）取并集 | 不用 jieba 的最好成绩是 84.03，中文行只有 87.55；只用词特征比并集低 0.14 ± 0.15；只用字符特征低 0.77 |
| 3 分类器 | LinearSVC C=1 | C 在 0.3–10 是平台；同一臂上 LogisticRegression 是 84.34、SGD 是 84.20 |
| 4 概率 | `CalibratedClassifierCV(method="sigmoid", ensemble=False)`，内层划分是种子 42 的分层 5 折；标签取概率较大的那一类 | 每个请求只转换一次文本，Artifact 体积不变；见下面「概率的代价」 |
| 5 类别加权与阈值 | 都不用：不加权，阈值不另调 | 校准后的标签已经替代了类别加权，见下面「校准与类别加权」；四个候选在嵌套评估下调阈值都是负的 |
| 6 重复与冲突 | 全留，训练和 CV 都用 6,466 行 | 去掉同标签重复最多降 0.27；再去掉冲突文本只动 −0.07 到 +0.11 |
| 7 CV Score 口径 | 单次分层 5 折，`shuffle=True, random_state=42`，交叉验证的是带校准的整个对象；提交的数是镜像内 `train.py` 产出 Artifact 的那次运行写出的 CV Score | 题目原话定了单次 5 折，见下；挑选配置带来的乐观不超过 0.3 左右，写进 README，不做嵌套 CV |
| 8 中英文差异 | 不处理 | 中文行 90.11、英文行 82.54；按语言分别训练或设阈值都没有增益 |
| 9 NLTK | nltk 3.9.4 进镜像，只用 Porter，不带语料 | 去掉词干提取低 0.21 ± 0.25；代价见下面「NLTK 进镜像的代价」 |
| 10 FPB 来源标记 | 不做，移出地图 | 标记结果改变不了 Pipeline 的任何一项 |

表里标了「±」的数字是部署形态（带校准）下 5 个种子的配对结果，出自本票；其余出自「模型对比实验」，那里 LinearSVC 直接给标签。

### 三个对照表里没有的事实

- **题目对 CV Score 有原话**：「the mean of the fold-level weighted F1-score from stratified 5-fold cross-validation on the training data」。是单次分层 5 折，没有规定种子，也没有要求重复或嵌套。
- **LinearSVC 配概率不必付 6 倍转换。** 对照表量的是 `CalibratedClassifierCV` 的默认模式，它每折留一份 Pipeline 再求平均。`ensemble=False` 改用交叉验证的预测拟合一个 sigmoid，只留全部数据上训练的那一份，每个请求转换一次文本。
- **校准后的标签替代了类别加权。** 对照表里并集臂不加权、词特征臂加权，是因为 LinearSVC 的标签直接取间隔的正负。标签改由校准概率决定后，判决点跟着 sigmoid 走，再加权就重复了。

### 实测

都在宿主机上、对照实验的锁定版本里量的，数字在 [`results/probability_check.json`](../../../Subtask1-sentiment_analysis/experiments/results/probability_check.json)。

**CV Score。** 五个配置都是部署形态，各跑 5 个种子，与锁定配置逐一配对：

| 配置 | 种子 42 | 5 个种子 | 相对锁定配置 |
|---|---|---|---|
| **并集，不加权（锁定）** | **84.64** | **84.58 ± 0.36** | |
| 并集，类别加权 | 84.42 | 84.48 ± 0.32 | −0.10 ± 0.14，赢 2 个种子 |
| 只用词特征，不加权 | 84.47 | 84.44 ± 0.28 | −0.14 ± 0.15，赢 1 个种子 |
| 只用词特征，类别加权 | 84.47 | 84.29 ± 0.25 | −0.29 ± 0.15，赢 0 个种子 |
| 并集，不做词干提取 | 84.30 | 84.37 ± 0.25 | −0.21 ± 0.25，赢 1 个种子 |

**校准与类别加权。** 校准对 CV Score 的影响分臂看：

- 并集臂上，不加权的 LinearSVC 直接给标签是 84.44 ± 0.32，套上校准是 84.58 ± 0.36。
- 只用词特征时，不加权的 LinearSVC 只有 83.99 ± 0.21，套上校准 84.44 ± 0.28，与「加权、不校准」的 84.44 ± 0.23 持平；加权之后再套校准反而降到 84.29。
- 种子 42 的留出预测里，校准后的标签与 LinearSVC 直接给的标签有 25–36 行不同。
- 校准不评分，但概率是有信息的：留出预测的对数损失 0.36，直接对 LinearSVC 的间隔做 sigmoid 是 0.47。被预测类别的概率最小 0.50、中位 0.90，所以标签与概率不会不一致。

**概率的代价。** 负载 15–18%，Replay Set 的 2,000 条逐条请求，每条取 5 遍里最快的一遍：

| 应答方式 | p50 ms | p99 ms | 2,000 条 ms | 每行 CPU ms | Artifact MB | 留存的 Pipeline |
|---|---|---|---|---|---|---|
| LinearSVC 直接给标签 | 0.70 | 1.05 | 2,070 | 1.000 | 2.78 | 1 |
| `ensemble=False`（锁定） | 0.94 | 1.29 | 2,671 | 1.297 | 2.78 | 1 |
| `CalibratedClassifierCV` 默认模式 | 4.97 | 7.26 | 13,010 | 6.297 | 11.89 | 5 |

- 带校准的应答每个请求只转换一次文本，比直接给标签每行多约 0.3 ms。三次运行量到 0.3 到 0.6 ms，多在哪一层没有查。
- 对照表里「给 LinearSVC 配概率 p99 到 8.43 ms」是默认模式的数，离 10 ms 门槛太近；`ensemble=False` 远在门槛之内。

**重训一致。** 两个全新的解释器各训练一次：产出的 Artifact 逐字节相同（SHA-256 一致），Replay Set 2,000 条的标签全部相同，概率最大差 0。这是宿主机上的结论，镜像内要到「构建独立情感镜像并在本地验证」再验。

**全新解释器里的常驻内存与首个请求。** 导入后 127 MB，加载 Artifact 后 150 MB，预热后 229 MB。首个英文请求 229.7 ms（NLTK 的导入），首个中文请求 387.2 ms（jieba 的词典）。两处都要在启动时预热。

**NLTK 进镜像的代价。** nltk 3.9.4 连同它带进来的 regex、click、tqdm 装好后约 8 MB，常驻内存多约 18 MB（对照表量的），再加上上面那处导入。

### 两个要带进下一张票的坑

- **CV Score 要按带校准的对象算。** 直接报 LinearSVC 的数，在锁定配置上恰好差不多（84.63 对 84.64），在别的配置上会错到半个点。`train.py` 的外层 5 折里，每一折训练的都是完整的带校准对象。
- **服务每个请求只调一次 `predict_proba`。** 标签取概率较大的那一类。先调 `predict` 再调 `predict_proba` 会让文本转换两次。

### 给「构建独立情感镜像并在本地验证」的输入

- 锁定配置：`drop_porter, jieba + word 1-2 gram + char_wb 2-5 gram, LinearSVC C=1`，不加权，其余参数默认。预处理步骤的顺序照 `text.py`：清洗、删数字、Porter、jieba；Porter 只作用于 `[A-Za-z]+`。
- `requirements.txt` 把 nltk 3.9.4 及其依赖（regex、click、tqdm）一并锁版本。regex 是带编译扩展的包。
- 实验里的词干缓存没有上限（`lru_cache(maxsize=None)`）。服务在内存上限下长期运行，给它设一个。
- 宿主机参照数字（容器内要重新量）：上面「实测」的三节。
- README 要写三件事：配置是在同一批折上从 779 个里挑的，前 8 名的 5 种子均值在 84.31–84.65 之间；锁定配置自己的 5 种子分布是 84.58 ± 0.36；英文负类最弱，F1 0.73–0.75。
- 契约测试加一条：`probability` 是被预测类别的概率，恒不小于 0.5。

### 复跑与文件

都在 `Subtask1-sentiment_analysis/experiments/`。

- 复跑：`python -I -X utf8 experiments/check_probability.py --data training_news-sentiment.xlsx --out experiments/results`，用同一条 `uv run` 命令起环境。机器空闲时几分钟。
- 本票新增的代码：[`check_probability.py`](../../../Subtask1-sentiment_analysis/experiments/check_probability.py)（脚本）和 [`bakeoff/calibration.py`](../../../Subtask1-sentiment_analysis/experiments/bakeoff/calibration.py)（带校准的 Pipeline 与它的 CV；并行的工作进程按模块名引用它）。
- 结果：`results/probability_check.json`。脚本顺手留下的 Artifact 在 `results/artifacts/calibrated.pkl`，可以喂给 `memory_probe.py`。
