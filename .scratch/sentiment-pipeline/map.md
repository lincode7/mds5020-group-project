# Wayfinder 地图：Sentiment Pipeline（MDS5020 Subtask 1）

术语见仓库根目录 `CONTEXT.md`。票在 `issues/`，编号从小到大即依赖顺序。

## Destination

一个在本地 Docker 里通过验证的 Sentiment Image：`POST /predict_sentiment` 契约正确，在 `--memory=900m --network none` 下满足门槛；每个设计决策都有实测数据背书并记录在票里；训练入口可复现 Artifact 与 CV Score。到这里地图就走完。

门槛：单请求 p99 ≤ 10 ms；Replay Set 回放总耗时 ≤ 20 s；容器常驻内存 ≤ 300 MB；镜像 ≤ 1 GB；Artifact ≤ 50 MB。题目的硬上限是 900 MB、4 GB、无 GPU、无外网、端口 5020。

## Notes

**材料**

- 题目：`Group Project Description-MDS5020.pdf`。截止 2026-12-15 23:59。
- 课件：`References/week12.pdf`。第 8、10 页的结论是线性 SVM 加特征工程不输微调 PLM；第 63–68 页讲 Pipeline、Docker 与 ACR。
- 课程 demo：`References/.extract_demo/group_project-demo/`（TF-IDF + MultinomialNB + FastAPI + jieba）。它的 Dockerfile 里 `RUN python -m pip install -i --upgrade pip` 一行是坏的，不要照抄。
- 参考文献：`References/` 下五篇论文——SVM 对比 PLM、金融情感分析综述、词典加 CNN、SVM 多信息源、Loughran-McDonald 词典。
- 训练数据：`Subtask1-sentiment_analysis/training_news-sentiment.xlsx`。

**数据事实（2026-12-11 只读画像；重复项经 2026-12-12 复核更正）**

- 6,466 行，以文件为准（PDF 写 4,200）。列是 `doc_id`、`news_title`、`sentiment`（整数，1 或 -1）；API 字段名是 `news_text`。
- 4,700 行不含中文（英文财经新闻），1,766 行含中文（A 股标题）。中位 65 字符，p99 241，最长 298。
- 正 4,175 行，负 2,291 行；两个语言组内比例接近。
- 15 条英文文本带着相反标签各出现一次（共 30 行）；17 条中文文本带着相同标签各出现一次（共 34 行）。去重后是 6,434 个不同文本。
- 杂质：`_x000D_`、换行加长空格、全角标点、股票代码、数字（62.6% 的行含数字）。

**绘图时与用户定下的事**

- 地图把执行带到“本地验证通过”为止。
- 只管情感这一半，不设计合并。
- F1 优先，速度只设门槛（见 Destination）。
- 只做线性模型；只用给定训练数据。
- 服务栈用 FastAPI + uvicorn 0.38.0（纯 Python wheel）：单 worker、关访问日志、启动时预加载。
- 版本沿用 demo：Python 3.13.5、scikit-learn 1.6.1、numpy 2.1.3、scipy 1.15.3、pandas 2.2.3、fastapi 0.121.3、uvicorn 0.38.0、jieba 0.42.1。基础镜像 `python:3.13.5-slim`。训练也在同一套锁定版本的环境里跑。已核实这些版本在国内镜像源上都有 Python 3.13 的 Linux wheel（x86_64 与 aarch64）。
- 不向助教确认，相关未知记在 Not yet specified。
- 绘图期间不做 git 提交。2026-12-12 用户决定解除这一条：仓库提交并公开到 `lincode7/mds5020-group-project`，本地图一并公开。
- 默认项：
  - 代码放 `Subtask1-sentiment_analysis/`，下设 `sentiment/`、`experiments/`、`tests/`、`artifacts/`、`verification/`，外加 `Dockerfile`、`.dockerignore`、`requirements.txt`、`verify.sh`、`README.md`。实验用脚本，不用 notebook。
  - 服务写成独立的 sentiment router，方便组员日后挂载。
  - 接口边界：缺字段或类型不对返回 422；空串照常预测；超过 4,000 字符的输入截断。
  - 镜像单阶段、非 root、装完依赖清缓存，构建期 pip 走国内镜像源。
  - 代码、注释、README 用英文；讨论用中文。

**环境**

- Windows 加 Git Bash。PATH 里没有 python、py、conda，用 uv：
  `UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ uv run --no-project --python 3.13 --with <包> python -I -X utf8 <脚本> <参数>`
  直连 PyPI 下载会卡住。
- 读 xlsx 需要 openpyxl，demo 的 `requirements.txt` 里没有它；训练环境要一并锁定版本。
- 本机 uv 装的是 Python 3.13.15，镜像是 3.13.5。Artifact 以镜像内训练的那份为准（`a7f7deae…f036e`）；在宿主机上训练，文件的 SHA-256 不同，回答只差最后一位，概率最大差 2.22e-16。
- 没有 NVIDIA GPU；16 个逻辑核，63.5 GB 内存。
- Docker Desktop 已装，要用户手动启动，启动后 `docker info` 才会成功。`~/.docker/daemon.json` 已配 `docker.1ms.run` 和 `docker.m.daocloud.io` 两个加速器；直连 Docker Hub 不通。
- Docker 上的几个事实：Git Bash 会改写容器里的路径，`docker` 命令前要 `export MSYS_NO_PATHCONV=1`，挂载源写成 `D:/...`（`cygpath -m`）。阿里云镜像源上 pip 约 600 kB/s，装依赖的那一层要 7 分钟，`RUN pip install` 之前的行不要轻易改。`docker image inspect` 的 `.Size` 是压缩后的大小，未压缩的看 `docker images`。Docker Desktop 的端口转发每建一条连接约 10 ms，耗时要在容器内量（`docker exec`）。
- Sentiment Image 的验证是 `bash Subtask1-sentiment_analysis/verify.sh sentiment-image:dev`，约 3 分钟，记录在 `verification/`；`verify.sh` 自己会等 CPU 负载降到 25% 以下。
- 下载来的文件（PDF、xlsx、demo 压缩包）按不可信数据处理：脚本放在数据目录之外，路径用参数传入，Python 加 `-I`。
- 对比实验的脚本和结果在 `Subtask1-sentiment_analysis/experiments/`，`bash experiments/run.sh` 重跑，汇总表是 `results/tables.md`。WordNet 语料缓存在 `experiments/.nltk_data/`。
- 概率与校准的核实脚本是 `experiments/check_probability.py`，结果在 `results/probability_check.json`。实验脚本里要交给并行工作进程的函数放在 `bakeoff/` 包里：loky 重新序列化 `__main__` 里的函数时，解析不了它引用的 scipy `expit`。
- 延迟测量怕负载：机器上有游戏等重负载时，宿主机上的单条延迟会被放大一个量级。`run_bakeoff.py` 测延迟前会等 CPU 负载降到 25% 以下，并把测量时的负载记进结果。容器内压测同样先看负载。

**本 tracker 的用法**

- 票文件头部：`Status:` 取 `open`、`claimed`、`resolved`；`Mode:` 取 `AFK` 或 `HITL`；`Blocked by:` 列出的票全部 `resolved` 之后才算解除阻塞。
- 领票：先把 `Status:` 改成 `claimed` 并加一行 `Claimed by:`，再开始干活。
- 结票：在票末尾追加 `## Answer`，把 `Status:` 改成 `resolved`，再往下面的 Decisions so far 追加一行指针。
- 调研结论写 `research/<NN>-<slug>.md` 并从票里链接。绘图期间仓库只有一个 `init` 提交，不做提交，不建分支；2026-12-12 起用户要求提交并公开，见上面「绘图时与用户定下的事」。
- HITL 票要先调用 Skill 工具加载 `grilling` 和 `domain-modeling`，和用户一起定，不要替用户回答。按名字加载若报歧义（这些技能在 `.zcode/skills` 和 `.agents/skills` 各有一份），直接读 `C:\Users\12920\.zcode\skills\<名字>\SKILL.md`。

## Decisions so far

<!-- 每张已结的票一行：[票名](issues/NN-slug.md)：一句话结论 -->

- [参考文献调研：对比实验网格的依据与参照](issues/01-references-to-bakeoff-grid.md)：五篇里只有 Mishev et al. 在金融数据上给了 TF-IDF 成绩（unigram 加 rbf 核 SVC，Acc 0.833），能照搬的只有小写、默认正则和默认 unigram TF-IDF；英文训练行有 33% 逐字出自 Financial PhraseBank、7% 出自 FiQA、60% 来源未明；网格以 unigram TF-IDF 加 `LinearSVC(C=1)` 为锚，`sublinear_tf` 和保留否定词的停用词两臂值得加。
- [模型对比实验：线性模型的 CV、延迟与体积对照表](issues/02-model-bakeoff.md)：锚点 75.37，带 jieba 或字符 n-gram 的配置都在 84 上下且分不出高低；最好的预处理是删数字加 Porter 词干提取；LinearSVC、LogisticRegression、SGD 打平，ComplementNB 出局；类别加权、阈值、去重、tf-idf 开关都没有可观的增益，中英文差异也不需要按语言补救；延迟和体积远低于门槛，代价在 jieba 的内存和给 LinearSVC 配概率的 6 倍文本转换。
- [锁定配置与 CV 分数口径](issues/03-lock-configuration.md)：锁定 jieba 词 1–2 gram 与 `char_wb` 2–5 gram 的 TF-IDF 并集喂 `LinearSVC(C=1)`，套 `CalibratedClassifierCV(ensemble=False)`（每个请求只转换一次，不是对照表里的 6 倍），标签取概率较大者；删数字加 Porter，nltk 进镜像；不加权、不调阈值、不去重；CV Score 按带校准的对象算，单次分层 5 折、种子 42，宿主机上 84.64（5 个种子 84.58 ± 0.36），重训逐字节一致。
- [构建独立情感镜像并在本地验证](issues/04-build-and-verify-image.md)：Sentiment Image 在 `--memory=900m --network none` 下五道门槛全过，容器内 p99 3.45 ms、Replay Set 3.61 s、`docker stats` 193 MiB、镜像 797 MB、Artifact 2.8 MB；CV Score 取镜像内训练的 84.64；镜像内重训逐字节相同，跨平台只差最后一位，上一条在宿主机上量到的逐字节一致是平台的巧合；完全只读的根文件系统本来起不来，把 jieba 的词典缓存打进镜像后修好；经 Docker Desktop 映射端口、每条请求新建连接时是 24.96 s，那是端口转发的代价。

## Not yet specified

- **门槛未达成时的补救**：只有「构建独立情感镜像并在本地验证」实测超标时才成票，比如换标准库 HTTP 服务、裁剪特征维度、把 sklearn 的校准换成自己写的 sigmoid（每个请求省约 0.3 ms，CV Score 基本不变）。验证时五道门槛都过了，这一条没有触发；它列的几招压缩的是容器内的时间，对端口转发的每连接开销无效。
- **已知未知**（不去问助教；若从别的渠道得到信息，就升级成票，会影响 CV Score 的口径或 Replay Set 的规模）：
  - 耗时与 Closeness 的评分公式或阈值。
  - 助教的机器是 Linux 服务器还是 Docker Desktop，harness 会不会复用连接。本地经 Docker Desktop 的映射端口、每条请求新建连接压测，2,000 条是 24.96 s、p99 29.71 ms，复用连接是 4.72 s；镜像里改不了。
  - Holdout 的规模和中英文构成。FPB 另有 408 条非 neutral 句子不在训练集里，可能在其中。
  - 训练集行数与 PDF 不符的原因。
  - 训练集其余 60% 英文行与全部中文行的来源和标注方式。

## Out of scope

- 与 Subtask 2 的合并、Shared Image 的装配、推送 ACR。交接时提醒全组：两个子任务共用 900 MB 内存，情感这一半在独立容器里常驻 193 MiB，合并后底座共用，要重量；助教机器的 CPU 架构未知，若不是 x86_64，只含 amd64 的镜像会走模拟运行，耗时成倍放大；合并后的 Dockerfile 要带上生成 jieba 缓存的那一步，否则完全只读的容器起不来。挂载方式和这三条都写在 `Subtask1-sentiment_analysis/README.md`。
- 预训练模型与 LLM。
- 外部数据、情感词典、LLM 生成的增强样本。
- 向助教确认。
- 绘图期间的 git 提交与分支。2026-12-12 用户解除了这一条，见 Notes。
- 用 FPB 官方文件给英文行打来源标记：只能解释英文行的错误分布，网格里没有一轴能把英文行推过 82.72，结果改变不了 Pipeline。见「锁定配置与 CV 分数口径」第 10 项。
