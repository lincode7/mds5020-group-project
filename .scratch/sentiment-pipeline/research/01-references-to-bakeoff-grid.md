# 参考文献调研：对比实验网格的依据与参照

调研日期 2026-12-12，对应票 [01-references-to-bakeoff-grid](../issues/01-references-to-bakeoff-grid.md)。只读调研：没有训练，没有往项目里装东西。除本笔记、那张票和地图里的一行，没有改任何文件；提取的文本、下载的文件和脚本都放在系统临时目录，用完已删。

## 来源与约定

| 代号 | 文献 | 本笔记里的页码 |
|---|---|---|
| P1 | Wahba, Madhavji, Steinbacher, *A Comparison of SVM against Pre-trained Language Models (PLMs) for Text Classification Tasks* | PDF 第 1–10 页 |
| P2 | Mishev et al., *Evaluation of Sentiment Analysis in Finance: From Lexicons to Transformers* | 第 1–23 页；作者代码 <https://github.com/f-data/finSENT>（P2 第 11 页脚注 4） |
| P3 | Shin, Lee, Choi, *Lexicon Integrated CNN Models with Attention for Sentiment Analysis* | 第 149–158 页（PDF 页码 = 页码 − 148） |
| P4 | Mullen & Collier, *Sentiment analysis using support vector machines with diverse information sources* | 第 412–418 页（PDF 页码 = 页码 − 411） |
| P5 | Loughran & McDonald, *When is a Liability not a Liability? Textual Analysis, Dictionaries, and 10-Ks* | 稿件第 1–46 页 |
| FPB 论文 | Malo et al., *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts*, arXiv:1307.5336v2 | PDF 第 1–15 页 |
| FiQA 论文 | Macedo Maia et al., *WWW'18 Open Challenge: Financial Opinion Mining and Question Answering*, doi:10.1145/3184558.3192301 | 第 1941–1942 页 |
| FinBERT 论文 | Araci, *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*, arXiv:1908.10063（P2 的参考文献 [61]） | PDF 第 1–12 页 |

五篇之外的论文和数据集只在第二、三节出现，逐条标了出处；scikit-learn 和 NLTK 的文档在第一节也会引到。标「我的推算」的，是由这些出处的事实做的算术或判断，不是文献结论。

## 一、可落地的配置

### 1.1 各论文实际用了什么

| 论文 | 任务与数据 | 预处理 | 特征 | 分类器与参数 | 有无消融 |
|---|---|---|---|---|---|
| P1 | 主题分类（BBC、20NG、Consumer Complaints、IT 工单），不是情感（第 3–4 页） | 去缺失值；去数字和特殊字符；小写；分词；词形还原；TF-IDF（第 5–6 页）。工具和增益都没报告 | TF-IDF 词元 1–3 gram（第 6 页） | scikit-learn `LinearSVC`，C 未报告（第 5 页） | 无。正文说试过不同 N-gram，只报了 trigram |
| P2 | 二分类；FPB 加 SemEval-2017 Task 5，去掉 neutral，下采样到正负各 1,093，分层 80/20，验证集 438 句（第 10 页） | 论文：分词、去停用词、词干提取、命名实体换成 `<CMPY>`、`<CITY>` 这类占位（第 10 页）。代码见下 | TF-IDF。正文公式是 tf = log(1+freq)、idf = log(N/df)（第 3 页式 3–4） | `SVC(kernel='rbf', C=c)`，c 从 0.0025 到 1000 共 9 档（代码），最优 C=1（第 17 页 Table 4） | 无 |
| P3 | 推特（SemEval'16 Task 4）和影评（SST）；词典嵌入加 CNN | 所有语料用同一个分词器 NLP4J（第 153 页） | word2vec 加词典嵌入 | CNN | 有，比的是词典的三种并入方式（第 154 页 Table 4） |
| P4 | Epinions 影评 1,380 篇，二分类，3 折和 10 折 CV（第 415 页） | Conexor FDG 解析器做词性标注和词形还原（第 415 页脚注 2）；标点保留为 token；特征值按文本长度归一（第 415 页） | 布尔 unigram、词形还原后的 unigram，可拼接实数值的词典特征 | TinySVM，线性核，全部默认参数（第 416 页） | 有，unigram 对 lemmas |
| P5 | 10-K 文本的语气度量，不是分类基准 | 不涉及 | 词表计数，以及 tf.idf 加权后的计数（第 9–10 页） | 不涉及 | 有，比例计数对 tf.idf 加权 |

P2 的正文和作者代码有出入，落到网格里要以代码为准：

- 预处理（notebook [`finsent_tfidf.ipynb`](https://github.com/f-data/finSENT/blob/master/statistical-methods/finsent_tfidf.ipynb) 第 2 个 cell）：先用 `re.sub('[^a-zA-Z]', ' ', s)` 把数字和标点换成空格，再小写、按空白切分、`PorterStemmer`、去掉 NLTK 英文停用词。正文第 10 页还写了命名实体替换，这个 notebook 里没有。
- TF-IDF（同一 notebook 第 19 个 cell）：`TfidfVectorizer()` 一个参数都没改，也就是 unigram、原始词频、小写（默认值见 [scikit-learn 1.6 文档](https://scikit-learn.org/1.6/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)）。正文第 3 页却把 tf 定义成 log(1+freq)。
- 分类器：这个 notebook 里没有在 TF-IDF 上跑线性核的 SVM，只 import 了 `LinearSVC`。
- 1–3 gram 只在第 15 个 cell 里配随机森林试过，论文没有报告结果。
- 指标（[`evaluation.py`](https://github.com/f-data/finSENT/blob/master/evaluation/evaluation.py)）：`f1_score(y_true, y_pred)`，默认 `average='binary'`（[文档](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.f1_score.html)），是正类这一类的 F1。
- NLTK 的英文停用词表（[stopwords.zip](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/stopwords.zip)）里有 not、no、nor，也有 up、down。照 P2 的做法，否定词和方向词会一起被删掉。

### 1.2 逐项判断

**小写。** P1 和 P2 都做了（P1 第 5–6 页，P2 代码），都没有对照。按票 02 的阶梯保留这一级。

**数字。** P1 去掉数字（第 5 页），P2 的代码把非字母全删。两篇都没有消融，文献给不出该删还是该留。FPB 论文里有两个相关事实：只有数字、没有方向词的句子算 neutral，「profit was 10 million」是 neutral，「profit increased dramatically from last year」才是 positive（第 4 页）；错误分析里「Inability to detect changes in numbers」占错误的 4.3%，「Inability to understand magnitude and value of items」占 5.3%（第 14 页 Table 6），也就是数字对一小部分句子有用。保留、归一化成占位、删除三臂都测，不预设。

**停用词。** 只有 P2 删了，没有对照。反向的证据在 P5：正面词经常被否定，负面新闻常用正面词来写，比如「did not benefit」（第 5 页）；它给简单否定下的定义是六个词（no, not, none, neither, never, nobody）出现在正面词之前三个词以内（第 12 页）。默认不删停用词；要测删除，就保留否定词。

**词干或词形还原。** P1 做了词形还原，没说工具，也没有对照（第 5–6 页）。P2 正文说 stemming（第 10 页），notebook 用 `PorterStemmer`，仓库的 [`preprocess.py`](https://github.com/f-data/finSENT/blob/master/preprocess/preprocess.py) 却用 `WordNetLemmatizer().lemmatize(word, 'v')`，三处不一致。唯一有对照的是 P4：词形还原后的 unigram 比原 unigram 高，Epinions 上 3 折 82.8% → 84.1%，10 折 83.5% → 85.7%（第 416 页 Figure 2）；Pitchfork 上平均 79.75% → 84%（第 417 页）。但那是长影评、布尔特征、解析器级的词形还原，不能直接搬到中位 65 字符的新闻上。P5 持保留态度：词干提取会把意思不同的词并在一起，odd 和 odds、bitter 和 bitters，所以它改成人工列屈折形式（第 44–45 页脚注 15）。按票 02 保留「不做、词干、词形还原」，放在阶梯最后一级单独看。依赖要留意：NLTK 不在地图锁定的版本里，`WordNetLemmatizer` 还要下载 wordnet 语料（`preprocess.py` 里就调用了 `nltk.download('wordnet')`），算不算外部资源由票 03 定。

**词元 n-gram。** P1 用 1–3 gram，特征数从 1.6 万到 8.4 万涨到 320 万到 610 万，扩大 24 到 199 倍（第 4 页 Table 1）；它只报了 trigram 的成绩，没有和 unigram 比。P2 成绩最好的统计特征配置是默认的 unigram TF-IDF（第 17 页 Table 4）。P5 指出 increase、decrease 这类词的极性取决于后面接的是 revenues 还是 costs（第 12 页），这种信息在 bigram 里。(1,1) 和 (1,2) 做主臂；(1,3) 只留一臂看上界。

**字符 n-gram。** 五篇都没有用字符 n-gram 做分类特征，P2 只在介绍 FastText 子词时提到（第 4 页）。这一轴没有文献依据，按票 02 的既有安排保留，中文不分词时靠它兜底。

**tf 与 idf 选项。** P2 的公式是 log 词频，代码是原始词频，这个分歧没有现成答案。P5 用的是 log 词频加 idf（第 9–10 页式 1），理由是 Zipf 律：一个词出现的频次高 10 倍，信息量多半不会高 10 倍（第 18 页）。在它的回归里，tf.idf 加权让一个噪声很大的词表变得可用（第 19–20 页、第 24–25 页）。`sublinear_tf` 开和关各一臂；`use_idf` 关掉一臂作对照；`min_df` 取 1 和 2，这一项没有文献依据。

**分类器与正则。** 五篇里出现的是线性 SVM：P1 的 `LinearSVC`（C 未报告）、P4 的 TinySVM 线性核、FPB 论文的 LIBSVM。后两篇都用默认参数：P4 说偏离默认的线性核和默认参数得不到稳定收益（第 416 页），FPB 论文说没有为任何指标做调优（第 10 页）。P2 给核 SVM 扫的 C 跨 0.0025 到 1000（代码），最优是 1（第 17 页）。所以正则的锚点是默认值：`LinearSVC` 和 `LogisticRegression` 的 C 默认 1.0，`SGDClassifier` 的 alpha 默认 0.0001，`ComplementNB` 的 alpha 默认 1.0（[LinearSVC](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html)、[LogisticRegression](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html)、[SGDClassifier](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.SGDClassifier.html)、[ComplementNB](https://scikit-learn.org/1.6/modules/generated/sklearn.naive_bayes.ComplementNB.html)）。LogisticRegression、SGD、朴素贝叶斯在五篇里没有对照实验；P2 只在第 2 页转述别人的结果，说 SVM 比 Decision Tree 和 Naïve Bayes 准。

**类别加权。** 两篇都没有做有无加权的对照。P1 遇到严重不均衡时保持原分布，不用采样（第 4 页）；P2 把正类下采样到和负类一样多（第 10 页）。按票 02 保留 `class_weight="balanced"` 的开关。

**多组特征怎么合并。** P4 把 unigram 或 lemmas 和实数值特征直接拼进同一个向量：加有信息的特征略有帮助，unigram 83.2% 对 82.8%（3 折）、85.1% 对 83.5%（10 折）；加没信息的特征没有变化（第 416 页 Figure 2）。它最好的做法是把两个 SVM 的决策距离再喂给一个 SVM，得到 84.6% 和 86.0%（第 416 页）。P3 在 CNN 上比较了词典的三种并入方式，S16 上相差 1.8 个点（第 154 页 Table 4）。两篇加的都是词典特征，不在我们的范围内。对 word 和 char 的并集，文献只支持一点：直接拼接就够。

**特征选择。** P1 只是猜测大数据集上做特征选择还有提升空间（第 6 页），没有做。不进网格。

## 二、性能参照

### 2.1 五篇之内报告的成绩

| 出处 | 数据与评测 | 特征 | 模型 | 成绩 |
|---|---|---|---|---|
| P2 第 17 页 Table 4 | FPB 加 SemEval-2017 Task 5 的非 neutral 句，平衡，单次划分，验证集 438 句 | Count vectorizer | SVC，rbf 核，C=100 | Acc 0.811，F1 0.803，MCC 0.623 |
| P2 第 17 页 Table 4 | 同上 | TF-IDF，默认 unigram | SVC，rbf 核，C=1 | Acc 0.833，F1 0.836，MCC 0.667 |
| P2 第 17 页 Table 4 | 同上 | TF-IDF | XGBoost；64 单元全连接层 | Acc 0.785 和 0.826，MCC 0.572 和 0.653 |
| P2 第 13 页 Table 2 | 同上，按特征类型对分类器取平均 | TF-IDF；词向量 GloVe 等 | 各分类器平均 | Acc 0.815；0.778 到 0.796 |
| P2 第 13 页 Table 2 | 同上 | BERT 类模型 | 微调 | Acc 0.887 到 0.947 |
| P1 第 7 页 Table 2 | BBC、20NG、Consumer Complaints、IT 工单，主题分类 | TF-IDF 1–3 gram，词形还原 | `LinearSVC` | 文中称「accuracy (F1-score)」：0.98、0.93、0.82、0.79 |
| P4 第 416 页 Figure 2 | Epinions 影评 1,380 篇 | 布尔 unigram；lemmas | 线性 SVM，默认参数 | Acc 82.8% 和 84.1%（3 折），83.5% 和 85.7%（10 折） |
| P3 第 154 页 Table 4 | 推特 SemEval'16 | word2vec 加词典嵌入 | CNN | 正负两类 F1 的平均 61.6 到 63.8 |

P2 第 10 页 Table 1 给出的 FPB 分布（neutral 2,879、positive 1,363、negative 604）和官方 50Agree 文件的行数完全一致。但同一页写的是「4,845 句」，正文说下采样到正负各 1,093，Table 1 的负类合计却只有 1,055。这些数字看量级就好。

### 2.2 五篇之外的一手数字

| 出处 | 数据与评测 | 模型 | 成绩 |
|---|---|---|---|
| FPB 论文第 12–13 页 Table 4–5 | FPB 三分类，10 折 CV | LPS：词典实体序列特征加 LIBSVM | 100% 一致档各类 Acc 0.869、0.828、0.951；50% 以上档 0.786、0.735、0.933 |
| FinBERT 论文第 7 页 Table 2 | FPB 三分类，10 折 CV | ULMFit；FinBERT | Acc 0.83 和 0.86，macro F1 0.79 和 0.84 |
| FiQA 论文第 1942 页 Table 4–5 | FiQA Task 1 | 参赛系统的情感打分 | 只报 MSE 和 R²（0.10 到 0.31，−1.67 到 0.46），没有分类指标 |
| FinBERT 论文第 8 页 Table 3 | FiQA，10 折 CV | FinBERT 回归 | MSE 0.07，R² 0.55 |

### 2.3 怎么用来校验对比实验的数字（我的推算）

- 下限：全部预测为正类时 Acc 是 4,175 / 6,466 = 0.646，weighted F1 约 0.51。任何配置都应远高于 0.51。
- 最接近的参照是 0.81 到 0.83：英文短句、平衡二分类、unigram 的 BoW 或 TF-IDF。它来自 438 句的单次划分，二项标准误约 0.018，95% 区间约 ±3.5 个点。P2 各统计特征配置的 Acc 一共只跨 0.785 到 0.833，不到 5 个点，在这个规模的验证集上分不出高下。
- 口径不同：P2 的 F1 是正类的 binary F1，数据正负 1:1；我们是 65 比 35 上的 weighted F1。只能比量级，不能比大小。
- 我们每折约 1,293 行，Acc 在 0.85 附近时单折标准误约 1 个点，五折均值约 0.45 个点。配置之间小于半个点的差分不出高低，决赛候选值得换种子复跑。P3 的做法是固定种子之外再做 10 个种子的分组分析，因为随机种子能让 CNN 的结果差 1% 以上（第 155 页）；线性模型没有文献数字。
- 含中文的 27% 没有任何参照。明显低于 0.80 先查管线，高于 0.95 先查泄漏，这两条是我的判断。

### 2.4 未找到

- FiQA 上 BoW 或 TF-IDF 加线性模型的成绩。五篇都没有 FiQA；FiQA 官方论文只有回归指标。
- FPB 二分类（去掉 neutral）上线性核 SVM 加 TF-IDF 的成绩。P2 用的是 rbf 核。
- 任何论文对 C、`min_df`、`sublinear_tf`、字符 n-gram 的消融。

## 三、数据来源线索

### 3.1 三条样例都逐字出自 Financial PhraseBank

官方发布是 Hugging Face 上的 [`takala/financial_phrasebank`](https://huggingface.co/datasets/takala/financial_phrasebank) 里的 `data/FinancialPhraseBank-v1.0.zip`（sha256 以 `0e1a06c4900fdae4` 开头，包内 README 写 version 1.0，署名 Malo、Sinha、Takala、Korhonen、Wallenius）。huggingface.co 直连不通，文件是经 hf-mirror.com 取的，哈希与仓库记录一致。

| 样例 | FPB 里的标签 | 出现在哪些文件（行号） |
|---|---|---|
| Fiskars has a strong portfolio of international brands , … | positive | 75Agree 第 607 行、66Agree 第 742 行、50Agree 第 841 行；不在 AllAgree |
| According to Scanfil , demand for telecommunications network products … | negative | 75Agree 第 3211 行、66Agree 第 3945 行、50Agree 第 4554 行；不在 AllAgree |
| Operating profit totalled EUR 83.0 mn , up from EUR 23.5 mn year-on-year . | positive | AllAgree 第 241 行、75Agree 第 301 行、66Agree 第 336 行、50Agree 第 359 行 |

连标点前的空格都一样，是直接从 FPB 的文件里取的句子。

### 3.2 全量重叠：英文行由三块拼成

做法：把训练集 `news_title` 的空白归一（连续空白压成一个、去首尾），和 FPB 四个文件里 `@` 前面的句子做精确匹配。用 Python 只读训练集，脚本放在系统临时目录。

| 来源 | 行数 | 占不含中文的行 | 标签 +1 和 −1 |
|---|---|---|---|
| FPB，逐字匹配 | 1,557 | 33.1% | 1,077 和 480 |
| FiQA-SA，逐字匹配 | 324 | 6.9% | 217 和 107 |
| 未找到来源 | 2,819 | 60.0% | 1,788 和 1,031 |
| 合计（不含中文的行） | 4,700 | 100% | 3,082 和 1,618 |

- FPB 这 1,557 行的标签和 FPB 的 positive、negative 一一对应，没有一行匹配到 neutral。课程数据取的是 FPB 的非 neutral 部分。
- FPB 50Agree 文件里非 neutral 的不同句子共 1,966 条（positive 1,362，negative 604），其中 408 条不在训练集里。它们在不在隐藏测试集里，无从得知。
- FiQA 的 324 行多是保留大小写的通讯社式标题，例如「METALS-Zinc surges 12 pct after Glencore cuts output, fuelling metals rally」。
- 未找到来源的 2,819 行以小写的新闻标题为主。不含 FPB 的 3,143 行里，2,322 行以小写字母开头，371 行带马来西亚林吉特或新加坡元的金额写法，例如「pricing, asset quality and cost-cutting the keys in mbsb-muamalat merger talks」。
- FiQA 的 324 行里，300 行与副本的标签一致，14 行我们的标签是副本里同一文本几个答案中的一个，10 行对不上或副本标的是 neutral。

FPB 的行按标注一致度分档：

| 一致度 | 行数 | 标签 +1 和 −1 |
|---|---|---|
| 100% | 657 | 426 和 231 |
| 75% 以上 | 342 | 252 和 90 |
| 66% 以上 | 306 | 229 和 77 |
| 50% 以上 | 252 | 170 和 82 |

### 3.3 Financial PhraseBank 的标注方式与已知噪声

出处是 FPB 论文和官方数据卡。

- 语料：OMX Helsinki 全部上市公司的英文新闻，用爬虫从 LexisNexis 下载；随机取 1 万篇文章，只留含词典实体的句子得到 53,400 句，再随机抽约 5,000 句（第 9 页）。三条样例里的 Fiskars、Scanfil 和「EUR … mn」正是这个来源的样子。
- 标注口径：站在投资人角度，判断这条消息可能对股价产生正面、负面还是中性影响；与金融无关的情绪一律算 neutral；每句孤立判断，不靠对公司的先验知识（第 9 页）。
- 流程：16 人标注，3 名研究者加 13 名 Aalto 商学院的硕士生；每句由 5 到 8 人标，多数票定标签（第 9–10 页）。
- 一致性：150 句的研究里，两两一致率总体 74.9%，正对负 98.7%，负对中 94.2%，正对中只有 75.2%（第 9–10 页 Table 2）。作者说正和中之间的分歧多出在两可的句子上，弱一致档里正类更多，模型在正类上的表现也随之下降（第 10–11 页）。
- 官方数据卡的「Discussion of Biases」写明：所有标注者来自同一所机构，一致率要带着这一点理解。
- 错误分析（第 14 页 Table 6）：「Need for more context」占错误的 43.0%，「Inability to recognize significance of events」占 26.7%。

### 3.4 FiQA

- FiQA 论文第 1941 页：Task 1 是 aspect 级的情感，每个文本给出目标实体和一个 −1 到 1 的连续打分；标题 529 条（训练 436，测试 93），microblog 774 条（训练 675，测试 99）。标注人数和流程这篇两页的论文没有写。
- FinBERT 论文第 6 页：用的是 Task 1 的 1,174 条标题和推文，目标是连续分数，评测是 MSE 和 R²。
- 比对用的副本是 [`ChanceFocus/flare-fiqasa`](https://huggingface.co/datasets/ChanceFocus/flare-fiqasa)（train 750、valid 188、test 235，标签 positive、negative、neutral）。它是 FLARE 论文整理的版本，不是 FiQA 官方发布，这一条只算线索。

### 3.5 对解读 CV Score 的含义

- FPB 来源的 33% 英文行，标签是多数票。其中 252 行来自最低一致度档（50% 到 65%），占全部训练行的 3.9%。这部分噪声改不了，具体的错误率公开材料推不出来。好的一面是 neutral 被去掉了，剩下的正负之分恰是一致率最高的那条边界。
- 15 条带着相反标签的文本多半来自 FiQA 的打分方式，不是标错。FiQA 是按目标公司打分，同一条标题对不同公司可以一正一负；15 条里有 11 条能在 FiQA-SA 副本里找到，其中有的在副本里就同时挂着 positive 和 negative。它们共 30 行，占 0.46%；同一条文本的两个标签最多对一个，也就是最多 15 行、约 0.23% 的 CV 误差，去重与否影响很小。
- 完全重复比地图 Notes 写的多。Notes 说「另有 2 行完全重复」；按原字符串精确比较，同文本同标签的重复有 17 组共 34 行，全部是含中文的行。加上 15 条冲突标签，6,466 行去重后是 6,434 个不同文本。这一条供票 03 第 6 项参考。
- 数字掩码后模板相同的 FPB 行只有 16 行（1.0%），FPB 部分没有成规模的模板泄漏，按普通随机折做 CV 不会被它抬高。
- 剩下 60% 的英文行来源不明，标注方式无从判断。CV 分数是三种来源混合后的平均；隐藏集若按同一批数据抽样，构成应当相近，这一点没有依据，只是推测。
- 不在训练集里的 408 条 FPB 非 neutral 句子是一个未知数：它们若进了隐藏集，属于同分布。

### 3.6 没查到的

- 2,819 行英文标题的来源。检索摘要里出现过 SEntFiN 1.0 和 `TheFinAI/en-fiqa-absa`，都没有打开原文核对，不作为依据。
- 课程数据怎么拼出来的：neutral 是怎么去掉的，FiQA 的连续分数怎么变成 ±1。
- FiQA 的标注人数与流程。
- 含中文的 1,766 行的来源。票里没问，没有查。

## 对对比实验网格的建议

| 轴 | 进网格的取值 | 依据 |
|---|---|---|
| 锚点基线 | 小写，不做词干，`TfidfVectorizer()` 默认的 unigram，`LinearSVC(C=1)` | P2 第 17 页；P4 第 416 页 |
| `sublinear_tf` | False 和 True | P2 公式与代码不一致；P5 第 9–10、18 页 |
| 词元 n-gram | (1,1) 和 (1,2) 做主臂；(1,3) 一臂，配 `min_df=2` | P1 第 4、6 页；P5 第 12 页 |
| 字符 n-gram | `char_wb` (2,4) 和 (2,5)，`min_df=2` | 无文献依据，票 02 既有安排 |
| 并集 | word (1,2) 加 char (2,5)，横向拼接 | P4 第 416 页 |
| 预处理 | 票 02 的阶梯照旧；另加「删数字」和「删停用词但保留否定词」两臂 | P1 第 5–6 页；P2 代码；P5 第 5、12 页 |
| 分类器 | LinearSVC 和 LogisticRegression：C 取 0.1、0.3、1、3、10。SGD（`log_loss`）：alpha 取 1e-6、1e-5、1e-4、1e-3。ComplementNB：alpha 取 0.1、0.3、1 | P4 第 416 页；P2 代码；默认值见 scikit-learn 文档 |
| 类别加权 | 无和 `balanced`，只在决赛候选上测 | P1 第 4 页；P2 第 10 页；两篇都没有对照 |
| 中文 | jieba 分词后的 word n-gram，对比只用字符 n-gram | 无文献依据，五篇全是英文 |
| 评测协议 | 种子 42 为主，决赛候选再加 2 到 3 个种子；分中英文组报告 | P3 第 155 页；见 2.3 |

几点补充，属于库的行为或我的建议，不是文献结论：

- scikit-learn 的 `token_pattern` 默认是 `r"(?u)\b\w\w+\b"`，只收两个字符以上的 token。jieba 切出的单字（涨、跌、股）会被丢掉，不分词的中文则整句成一个 token。word 臂上中文要配 jieba 并放宽 `token_pattern`，否则这一臂对中文没有意义。
- `LinearSVC` 没有 `predict_proba`，LogisticRegression、SGD、ComplementNB 有。这关系到票 03 第 4 项的概率输出来自哪里。
- 不必进网格：命名实体占位（P2 提了但没对照，还要 NER 模型）、词典特征（P3、P4、P5，地图已划在范围外）、rbf 核（P2，不是线性模型）、hybrid stacking（P4）。
- 算力紧的话分两段：先在锚点基线上走预处理阶梯和特征轴，再在最好的特征上扫分类器和正则。
- 想按来源看分组分数，可以用 FPB 官方文件做精确匹配来打标记，只用于诊断。这会把外部数据文件带进实验目录，做不做由票 03 定。
