# 参考文献调研：对比实验网格的依据与参照

Type: research
Mode: AFK
Status: resolved
Claimed by: 调研子代理（绘图会话派出，2026-12-12）

## Question

课程指定的五篇参考文献，对一个「TF-IDF / n-gram + 线性分类器」在短财经新闻上的情感二分类设计，能给出哪些可以直接落到对比实验网格里的结论？分三问：

1. **可落地的配置**。预处理（词形还原或词干提取、停用词、数字处理）、特征（uni/bi-gram、字符 n-gram、多组特征怎么合并）、分类器与正则参数范围——各论文实际用了什么，哪些值得进网格。
2. **性能参照**。可比设置下报告的成绩范围，尤其是 Financial PhraseBank、FiQA 这类数据上 BoW 或 TF-IDF 加线性 SVM 的加权 F1 或准确率，用来校验「模型对比实验」测出来的数字是否合理。
3. **数据来源线索**。我们的英文样本是否出自这些论文用到的公开数据集？这些数据集的标注方式和已知噪声，对解读 CV Score 有什么含义？只要证据与判断，不要求定论。样例：
   - “Fiskars has a strong portfolio of international brands , which include Fiskars , Iittala , Gerber , Silva and Buster .”
   - “According to Scanfil , demand for telecommunications network products has fluctuated significantly in the third quarter of 2006 , and the situation is expected to remain unstable for the rest of the year .”
   - “Operating profit totalled EUR 83.0 mn , up from EUR 23.5 mn year-on-year .”

## 约束

- 一手来源优先：`References/` 下的五篇论文；第 3 问可以查数据集的官方论文或官方仓库。查不到就写“未找到”。
- 结论写进 `research/01-references-to-bakeoff-grid.md`，逐条标出处（页码或 URL）。
- 数据背景见地图 Notes：6,466 行，约 73% 不含中文、27% 含中文，文本很短，正负比约 65 : 35。

## Answer

调研笔记在 [../research/01-references-to-bakeoff-grid.md](../research/01-references-to-bakeoff-grid.md)，逐条带出处。要点：

- **性能参照**：五篇里只有 Mishev et al. 在金融情感数据上给了 TF-IDF 的成绩。默认 unigram TF-IDF 加 rbf 核 SVC，在 438 句的平衡验证集上 Acc 0.833、binary F1 0.836、MCC 0.667。五篇里没有线性核 SVM 在 TF-IDF 上的成绩。全预测正类的 weighted F1 约 0.51，是下限。
- **能照搬的配置**只有三点：小写、线性 SVM 用默认正则（以 C=1 为锚）、默认的 unigram TF-IDF。C、`min_df`、`sublinear_tf`、字符 n-gram、中文分词在五篇里都没有消融，只能靠网格实测。
- **Mishev et al. 的正文和代码对不上**：公式写的是 log 词频，代码用的是默认的原始词频；代码还按 NLTK 停用词表删掉了 not、no、nor、up、down。Loughran-McDonald 指出正面词常被否定，所以默认不删停用词，要删就保留否定词。`sublinear_tf` 开和关都进网格。
- **词元 n-gram**：Wahba et al. 的 1–3 gram 让特征数涨 24 到 199 倍，却没有和 unigram 比；Mishev et al. 最好的统计配置是 unigram。(1,1) 和 (1,2) 做主臂，(1,3) 只留一臂看上界。
- **词形还原**只有 Mullen & Collier 有对照，长影评上分别涨 1.3 到 2.2 个点和约 4 个点；Loughran-McDonald 提醒词干提取会把意思不同的词并在一起。NLTK 不在锁定版本里，WordNet 词形还原还要下载语料。
- **数据来源**：三条样例都逐字出自 Financial PhraseBank v1.0。不含中文的 4,700 行里，1,557 行（33%）是 FPB 的非 neutral 句子，标签全部一致，其中 252 行来自最低一致度档；324 行（7%）逐字出自 FiQA-SA；其余 2,819 行（60%）来源未找到。FPB 的非 neutral 句子另有 408 条不在训练集里。
- **冲突标签**多半来自 FiQA 按目标公司打分的方式：15 条里有 11 条能在 FiQA-SA 副本里找到，同一条标题在副本里就同时有正有负。它们共 30 行，对 CV 影响很小。
- **与地图 Notes 不符**：同文本同标签的完全重复有 17 组共 34 行，全是中文行，Notes 写的是「2 行」。去重后是 6,434 个不同文本。留给票 03 第 6 项。
- **没查到**：FiQA 上 BoW 或 TF-IDF 加线性模型的成绩；FPB 二分类上线性核 SVM 的成绩；其余 60% 英文行的来源；FiQA 的标注人数与流程。

## Comments

- 2026-12-12，绘图会话复核：用独立脚本重算，复现了 17 组同标签重复（34 行，全为中文行）和 15 组冲突标签（30 行，全为英文行）；重新下载 FPB 官方包（sha256 前缀一致）比对，复现了 1,557 行逐字匹配、标签全部一致，以及各一致度档的 657 / 342 / 306 / 252。FiQA 部分没有复核。
