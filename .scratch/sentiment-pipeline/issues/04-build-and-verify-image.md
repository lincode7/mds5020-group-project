# 构建独立情感镜像并在本地验证

Type: task
Mode: AFK（需用户先启动 Docker Desktop）
Status: resolved
Claimed by: 主会话（2026-12-12）
Blocked by: 03

## Question

按「锁定配置与 CV 分数口径」定下的 Pipeline 把 Sentiment Image 做出来，并按题目的评测方式在本地验证它确实达标：契约、资源、耗时、复现四项都要有实测记录。

## 人工前置

- 启动 Docker Desktop，直到 `docker info` 成功。由用户操作。

## 要做的事

- 训练入口：`sentiment/train.py`，固定种子，输出 Artifact 和 `cv_results.json`（折级分数、均值、配置、版本）。
- 服务：`sentiment/serve.py`，独立的 sentiment router，`POST /predict_sentiment`。lifespan 里预加载完再监听；单 worker；无访问日志；限制 BLAS 线程数。
- 镜像：`Dockerfile`（`python:3.13.5-slim`、pip 走国内镜像源、非 root、清缓存）、`.dockerignore`、锁定版本的 `requirements.txt`。
- 压测脚本：`sentiment/harness.py`，模拟助教的做法——逐条顺序 POST，计时不含容器启动。
- 测试：契约（字段、类型、UTF-8、422、空串、超长截断）；API 结果与进程内 Pipeline 的预测一致；重训后预测一致。
- `README.md`：构建、运行、测试、复现的命令。

## Answer 应记录（对照地图 Destination 的门槛）

- 契约测试结果。
- 容器内（`--memory=900m --network none`）回放 2,000 条：p99 与总耗时；首个请求的延迟与稳态是否一致。
- 容器常驻内存（`docker stats`）与镜像体积。
- 重训复现的结果。
- 未达标的项：写清楚差多少，并在地图的 Not yet specified 里升级成补救票。

## 输入

「模型对比实验」在宿主机上量过的东西，见 [那张票的 Answer](02-model-bakeoff.md) 末尾两节。容器内要重新量的，以及做镜像时要处理的：

- Replay Set 已经定了：`Subtask1-sentiment_analysis/experiments/results/replay_indices.json`，种子 2026 抽的 2,000 行，压测脚本直接复用。
- 懒加载要在 lifespan 里预热：jieba 的词典第一次遇到中文才加载（宿主机上约 310 ms），用了 Porter 的话 NLTK 要到第一个英文请求才导入（约 150 ms）。
- 内存要实测：宿主机上 jieba 常驻约 61 MB，NLTK 再多约 18 MB，容器内的基线和 `docker stats` 的口径都还没量。
- jieba 0.42.1 首次初始化会往临时目录写缓存，并在 Python 3.13 上打 `SyntaxWarning`，只读的文件系统下怎么表现还没验证。
- 压测前先看机器负载，见地图 Notes 的环境一节。
- 锁定的 Pipeline、宿主机上的参照数字和两个实现上的坑，见 [「锁定配置与 CV 分数口径」的 Answer](03-lock-configuration.md) 末尾三节。

## Answer

Sentiment Image 做成了，Destination 的五道门槛全部通过，地图到此走完。镜像在本机是 `sentiment-image:dev`（`2f1e4c5eeb33`）。记录都在 `Subtask1-sentiment_analysis/verification/`，由 `bash verify.sh sentiment-image:dev` 一次跑出。下面的数字取自 2026-12-12 在这个镜像上跑的那一遍，测时宿主机 CPU 负载 16%。

| 门槛 | 实测 |
|---|---|
| 单请求 p99 ≤ 10 ms | 3.45 ms（一条连接复用），3.38 ms（每条请求新建连接） |
| Replay Set 2,000 条 ≤ 20 s | 3.61 s，3.79 s |
| 容器常驻内存 ≤ 300 MB | `docker stats` 请求前 191 MiB，回放后 193 MiB |
| 镜像 ≤ 1 GB | 797 MB 未压缩；推送体积约 190 MB |
| Artifact ≤ 50 MB | 2,777,456 字节 |

耗时都是在 `--memory=900m --network none` 的容器里、从容器内（`docker exec`）量的。这是最接近助教 harness 的量法：逐条顺序 POST，计时从启动后的第一个请求到最后一个响应。

**CV Score** 取镜像内训练写出的 0.8463558164093543（84.64），五折是 84.86、84.63、84.60、84.13、84.95，与「锁定配置与 CV 分数口径」在宿主机上的数逐位相同。提交的就是它。`artifacts/cv_results.json` 里有折级分数、配置、版本和训练数据的 SHA-256。

### 契约

`tests/test_api.py` 的 9 个测试在容器内通过，从宿主机经映射端口跑也通过。压测时 2,000 条回答逐条核对了状态码、`Content-Type`、字段、类型和取值范围。

- 正常请求 200，`application/json`，只有 `sentiment`（整数，1 或 -1）和 `probability` 两个键。Replay Set 上 689 条判负、1,311 条判正，`probability` 最小 0.5005、最大 0.9987，恒不小于 0.5。
- 422：缺字段、字段类型不对（数字、布尔、null、数组、对象）、JSON 写坏、空请求体、请求体是数组。
- 空串、纯空白、纯数字照常预测，得到的是先验：sentiment 1，probability 0.6205。
- 超过 4,000 字符截断：后面的尾巴不影响回答，第 4,001 个字符也不影响。
- UTF-8：中文、重音字母、全角字母和数字、emoji 发过去，回答与进程内 Pipeline 逐位相同。
- API 与进程内 Pipeline：Replay Set 2,000 条里标签不同的 0 行，概率最大差 0。
- 服务只有这一个端点：`/docs`、`/openapi.json`、`/health` 都是 404。
- 题目没有规定的两处边界：`Content-Type` 不是 JSON 的请求体返回 422，题目要求的是 `application/json`；非法的 UTF-8 字节返回 400。

### 耗时

- **首个请求与稳态基本一致。** 首个请求 4.69 ms，稳态 p50 1.68 ms，多出约 3 ms，只发生一次。多在哪里没有查；量级上不值得为它加预热。
- **harness 是否复用连接，在容器内不要紧。** 每条请求新建连接 p50 1.75 ms，复用连接 1.68 ms，容器内的回环上建连约 0.1 ms。
- **时间的去向。** Pipeline 自己逐条预测 p50 0.98 ms、p99 1.19 ms，2,000 条 2.26 s；HTTP 栈（uvicorn、Starlette、pydantic）每个请求约 0.6 ms，占三分之一。
- **Holdout 再大也够。** 全部 6,466 行训练数据回放是 11.76 s（复用连接）、12.35 s（新建连接），测时负载 39%。
- 启动到开始监听约 2 s。

### 内存与体积

- `docker stats` 191 → 193 MiB。cgroup 的 `memory.current` 204 MiB，回放期间的峰值也是 204 MiB；服务进程 RSS 252 MiB。回放两遍全部 6,466 行之后是 196.5 MiB，没有随请求数增长。
- 镜像 797 MB：基础镜像 184 MB，依赖约 458 MB，其余是代码、Artifact 和 jieba 的词典缓存（12 MB）。
- `docker image inspect` 的 `.Size` 在这台机器上报的是压缩后的大小，189,745,506 字节；未压缩的要看 `docker images`。

### 复现

- 两个全新的容器各训练一次：两份 Artifact 的 SHA-256 相同（`a7f7deae…f036e`），与镜像里带着的那份也相同，Replay Set 上标签和概率逐位相同，两次的 CV Score 相同。
- **做到这一点改了一处。** `train.py` 保存前清掉拟合好的向量机的 `_stop_words_id`。它是 scikit-learn 缓存的 `id(self.stop_words)`，没有停用词时就是 `None` 的内存地址，Linux 上每个进程都不同，也是两次训练在字节上唯一的不同。
- **「重训逐字节一致」要说准。** 「锁定配置与 CV 分数口径」在 Windows 宿主机上量到的逐字节相同是平台的巧合，换到 Linux 上就不成立。跨平台也不成立：在宿主机（Python 3.13.15）上训练，文件的 SHA-256 不同，Replay Set 上标签全部相同，概率最大差 2.22e-16。
- **BLAS 线程数不是复现的条件。** 不限线程、12 个 BLAS 线程训练，Artifact 的字节相同。

### 六个设计选择，各自的实测

| 选择 | 实测 |
|---|---|
| 端点用 `async def`，不放进线程池 | 同一个镜像换 `serve.py`，各两轮、每轮取 5 遍里最好的：async 3.53、3.58 s，线程池 4.02、4.06 s。每条请求省约 0.3 ms |
| 保留 `response_model` | 去掉它是 3.58、3.54 s，保留是 3.53、3.58 s，分不出差别。留着，它替契约把关 |
| BLAS 线程设为 1 | 服务时 1 个与 12 个线程：Pipeline 逐条预测 2.26 对 2.38 s，进程 RSS 237 对 236 MiB。单行预测用不到 BLAS，这个设置对延迟和内存都没有可测的影响，只是把配置固定下来 |
| 词干缓存上限 32,768 | 训练集里不同的拉丁词 10,010 个，Replay Set 用到 5,111 个。缓存全部装满时 RSS 多 7 MiB（227 → 234 MiB）。对比实验里的缓存没有上限 |
| jieba 的词典缓存打进镜像，分词器用模块自己的实例 | 见下一节 |
| 输入截断在 4,000 字符 | 进程内单条：英文 0.98 ms，中文 1.04 ms。最坏是一个 4,000 字符的“单词”，3.70 ms，最大 6.68 ms |

### 只读文件系统：一个起不来的坑，已修

- **修之前**：`--read-only` 加一个可写的 `/tmp` 能跑；整个根文件系统只读、没有可写目录时，服务起不来。原因不是写缓存失败，那个 jieba 自己会接住；是 jieba 算缓存路径时调用 `tempfile.gettempdir()`，没有可写的临时目录它直接抛 `FileNotFoundError`，启动失败。
- **修法**：Dockerfile 在构建时把 jieba 的词典缓存生成到 `/app/.cache`，`sentiment/text.py` 优先从那里读，读不到就退回 jieba 的默认行为。分词器用模块自己的 `Tokenizer` 实例，不动 jieba 的全局状态。
- **修之后**：完全只读的容器 1.9 s 开始监听，照常回答。分词结果与 jieba 默认的分词器在 Replay Set 的 574 条中文行上全部相同；新代码的预处理在全部 6,466 行上与对比实验的 `text.py` 输出相同。
- **代价**：镜像大 12 MB（785 → 797 MB）。启动时间没有变快，加载是 0.57–0.73 s 对 0.58–0.65 s，这个改动的理由只有只读这一条。
- `SyntaxWarning` 在镜像里不出现，pip 装包时已经把 jieba 编译成 `.pyc`。

### 门槛之外的一个发现，会影响成绩

从宿主机经 Docker Desktop 映射的端口压测，同一批 2,000 条：

| | 复用连接 | 每条请求新建连接 |
|---|---|---|
| 总耗时 | 4.72 s | 24.96 s |
| p50 / p99 | 2.19 / 4.57 ms | 14.25 / 29.71 ms |

三遍都是这个量级，新建连接是 24.21、22.87、24.96 s。多出来的时间在 Docker Desktop 的端口转发上，每建一条连接约 10 ms，镜像里改不了。题目只说顺序发请求，没说 harness 会不会复用连接，也没说在什么系统上跑。已记入地图的 Not yet specified。那里「门槛未达成时的补救」列的几招压缩的是容器内的部分，对这一项无效，所以没有升级成票。

### 给组员的交接

- 挂载方式是 `from sentiment.serve import lifespan, router`，README 里有示例。`sentiment/` 和 `artifacts/` 要并排放。
- 另一个镜像的 Dockerfile 要带上三样。三个 BLAS 环境变量；生成 jieba 缓存的那一步，不带也能跑，只是完全只读的容器起不来；单 worker、关访问日志。
- 情感这一半在独立容器里常驻 193 MiB。与主题合并成一个进程后，Python、numpy、FastAPI 这些底座是共用的，增量会小于这个数，合并后要重量。
- `verify.sh` 换个镜像名，就能对 Shared Image 重跑情感这一半的检查。

### 复跑与文件

都在 `Subtask1-sentiment_analysis/`。

- 构建、训练、运行、测试、复现的命令在 `README.md`。
- 全部验证：`bash verify.sh sentiment-image:dev`，机器空闲时约 3 分钟，结果写进 `verification/`。
- 新增的代码：`sentiment/` 下的 `text.py`、`pipeline.py`、`train.py`、`serve.py`、`harness.py`，`tests/test_api.py`，`Dockerfile`，`.dockerignore`，`verify.sh`。`requirements.txt` 是完整的锁，29 个包，含传递依赖。
- Replay Set 的文本在 `tests/replay_set.json`，随镜像走；行号仍是 `experiments/results/replay_indices.json`。
- 一次性测量脚本收在 [`.scratch/sentiment-pipeline/measurements/`](../measurements/)，设计选择那张表和复现那几条的数字出自它们。
