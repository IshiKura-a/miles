# Generative Retriever RL

以下单机历史 recipe 为八卡（每卡至少 80GB）、`2e-6` constant LR，
总计 1,000 个 rollout，每个 rollout 对应一次 optimizer step、处理 1,024 query × 64 sample。
存档 run `261015-104046-gr-lr2e6`
以每 query 16 sample 完成训练，最终 checkpoint 为 `iter_0001000`。

## 环境

Miles 使用仓库内 `.venv` 和 `uv.lock` 管理完整 Python 环境。
Miles、Megatron-LM 和 SGLang 均从锁定源码安装：

```bash
cd /home/aiscuser/miles
SGLANG_BUILD_RUST_EXTS=none uv sync --extra generative-retriever
uv run python -m examples.experimental.generative_retriever.runtime.prepare_uv_cuda
uv lock --check
uv sync --extra generative-retriever --check
uv run ruff check examples/experimental/generative_retriever
uv run pyright examples/experimental/generative_retriever/{eval,index,model,reward,runtime,services} examples/experimental/generative_retriever/{run_eval,run_grpo}.py
```

Megatron-LM 锁定 commit `fd15ee20a4f03b03680529baf4b8f7eeed64df1d`，
SGLang 锁定 commit `7f79d11d948aa37b49821475e075369bb0e801f3`；
CUDA 环境使用 Torch 2.13.0+cu130、Transformers 5.12.1。

MI300X 双机（ROCm 10.0.0、Torch `2.11.0+rocm10.0.0`、AITER `acf8fdf93`）使用仓库内的
[prepare_rocm_env.py](../../examples/experimental/generative_retriever/runtime/prepare_rocm_env.py)
与锁定依赖清单
[requirements-rocm.freeze.txt](../../examples/experimental/generative_retriever/runtime/requirements-rocm.freeze.txt)
一键构建 `.venv`、生成 `.venv/activate-rocm.sh` 并同步到所有节点：

```bash
cd /home/aiscuser/miles
python3 -m examples.experimental.generative_retriever.runtime.prepare_rocm_env \
  --hosts node-0,node-1 --slm-root /home/aiscuser/SLMGR_dev/SLMv3
```

## 实验定义

给定 query，训练 GR 生成 doc ID，使其对应的 keyword 高相关，
并提供冻结原始 GR baseline 的合格 keyword 集合之外的增量。

- GR 输出为四段 RQ semantic doc ID。
- Baseline 使用原始 Stage5 checkpoint，训练期间不更新。
- 训练默认学习率为 `2e-6`，使用 constant schedule。
- **Group Size 对齐协议**：
  - **训练阶段**：Rollout（constrained `beam_sample` 无放回采样）与冻结 Baseline（确定性 constrained top-$K$ beam）的 group size **永远保持一致**（默认 `DEFAULT_TRAIN_GROUP_SIZE = 512`）。
  - **离线评测阶段**：Policy 与冻结 Baseline 的确定性 constrained top-$K$ beam group size **永远保持一致**（默认 `DEFAULT_EVAL_GROUP_SIZE = 64`，支持最高 `512`）。
- 使用 SLMGR_dev 的 constrained decoder（`infer_mode=2`）与统一列式 ID 映射。
- Baseline 比较集合按 PM（≥ 0.58）与 SM（≥ 0.82）分别构建 $B_{\text{PM}}(q)$ 和
  $B_{\text{SM}}(q)$；两侧 unique 分别按候选文本是否属于对应集合判定。

### SLMv3 外部源码 patch

`SLMv3/model.py` 所需兼容补丁保存在 Miles 的
[slmv3-transformers-cache.patch](../../examples/experimental/generative_retriever/runtime/patches/slmv3-transformers-cache.patch)，
基于 SLMGR_dev commit `afb5096219af0b64a72feb09b009726fcb513dea`。

在未修改的 SLMGR_dev checkout 上应用（路径按实际 checkout 设置）：

```bash
MILES_ROOT=/path/to/miles
SLMGR_ROOT=/path/to/SLMGR_dev
PATCH="$MILES_ROOT/examples/experimental/generative_retriever/runtime/patches/slmv3-transformers-cache.patch"
git -C "$SLMGR_ROOT" apply --check "$PATCH"
git -C "$SLMGR_ROOT" apply "$PATCH"
```

Miles 的 `--slm-root` 仍指向该 checkout 下的 `SLMv3` 目录。

### SGLang 补丁（embedding 取消响应与空闲 watchdog 刷新）

训练完成目标 query 数后会中止多余的推理请求。锁定的 SGLang commit
`7f79d11d948aa37b49821475e075369bb0e801f3` 对取消的 embedding
请求返回无 `embedding` 字段的结果，但 OpenAI 层仍按成功结果读取该字段，
产生 `KeyError` 和误导性的内部 500。
[sglang-embedding-abort.patch](../../examples/experimental/generative_retriever/runtime/patches/sglang-embedding-abort.patch)
仅在返回结果的 `finish_reason` 是 `abort` 时给出明确的 503；
同时 [sglang-watchdog-idle.patch](../../examples/experimental/generative_retriever/runtime/patches/sglang-watchdog-idle.patch)
在调度器空闲分支刷新 `watchdog_last_time`，防止训练期间空闲唤醒触发误杀。
[prepare_rocm_env.py](../../examples/experimental/generative_retriever/runtime/prepare_rocm_env.py)
会自动幂等应用两份补丁；手工应用方式如下：

```bash
MILES_ROOT=/home/aiscuser/miles
SGLANG_ROOT="$MILES_ROOT/.venv/src/sglang"
for PATCH in \
  "$MILES_ROOT/examples/experimental/generative_retriever/runtime/patches/sglang-embedding-abort.patch" \
  "$MILES_ROOT/examples/experimental/generative_retriever/runtime/patches/sglang-watchdog-idle.patch"; do
  git -C "$SGLANG_ROOT" apply --check "$PATCH"
  git -C "$SGLANG_ROOT" apply "$PATCH"
done
```

此补丁仅影响后续新启动的 SGLang 服务，已在运行的旧服务需先退出。

## 模型与数据

Cosmos 路径以运行时环境变量 `$cosmos_data_path` 为前缀。

| 用途 | 路径 |
| --- | --- |
| Relevance model | `$cosmos_data_path/local/User/yugao/share/qualitymodel/GCQC/GV2.1/ForArcher/Large/` |
| Relevance source snapshot | `$cosmos_data_path/local/User/yugao/share/qualitymodel/GCQC/GV2.1/Student/GPT5_0806/PF_E3.5-2/Multi_Cup/code/` |
| 原始 GR checkpoint | `$cosmos_data_path/local/Users/tianchiyang/Checkpoints/ASI_RQ/SLMv3-202511-4x256-stage5/epoch1-part24/checkpoint-30553/` |
| Qwen encoder | `$cosmos_data_path/local/Users/tianchiyang/LLM/Qwen/Qwen3-4B/` |
| NA + INTL 统一列式索引（SLMGRv3Part25） | `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/slmgrv3_part25_na_intl_20261028_20261029/` |
| NA SStream 源表（2026-10-28） | `$cosmos_data_path/shares/bingads.data.selection/data/User/tianchiyang/OnlineServing/SLMGR/FlightTable/SLMGRv3Part25/Keyword_NATAPart.2026-10-28.ss` |
| INTL SStream 源表（2026-10-29） | `$cosmos_data_path/shares/bingads.data.selection/data/User/tianchiyang/OnlineServing/SLMGR/FlightTable/SLMGRv3Part25/Keyword_INTLTAPart.2026-10-29.ss` |
| 当前训练/推理 ID-text 映射（Global index 1 TAListing） | `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/globalindex1_latest_ta_listing_20261019/asiindex_mapping.ta_listing.tsv` |
| 旧 run / 存档评测使用的 NA 映射 | `$cosmos_data_path/shares/bingads.data.selection/data/User/tianchiyang/OnlineServing/UniASI/PublishTables/asiv3index5selmarketna/RawData/asiindex_mapping20261005022223.tsv` |
| 训练数据 | `$cosmos_data_path/local/Users/tianchiyang/Data/MZLog/TA_PA_UnifiedData_202604to202605_Weekly/TAKeyword/train_15M.queryfeat.2026-04-01/Part0.json` |
| TAKeyword 验证集 | `$cosmos_data_path/local/Users/tianchiyang/Data/MZLog/TA_PA_UnifiedData_202411to202511/TAKeyword/valid_100K.queryfeat/Part0` |
| Stage5 RQVAE 重建的 SID-keyword 索引 | `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/demand_10m_stage5_rqvae_20261019/sid_keyword.tsv` |

映射第一列为四段 positional ID，第二列为 keyword 文本。一个 ID 可对应多个文本。
映射中的 ID 等于 decoder token ID 减 2；local RQ code 各位置落在 `[0,255]`。
新索引使用 `TAKeyword/demand_10M.queryfeat/Part0` 的全部 10,000,000 条记录和
冻结 Stage5 的文档编码器/RQVAE；对完全相同的 SID-keyword 对去重后有
9,201,813 对、5,439,670 个 SID。生成与 baseline constrained 推理/文本查询
均已验证；该 TAKeyword 索引与当前 Global TAListing 映射分别保存。
Global index 1 的 `asiindex_mapping.latest.tsv` 按第 9 列
`SALLTAListing` 过滤，保留原 9 列中的 238,836,331 / 267,009,981 行；
子集文件的行数与 SHA-256 已验证，是当前训练、baseline constrained 解码、
reward 映射和后续离线评测共同使用的 ID-text 映射。

### 统一 `(market, docid, keyword)` 列式索引与动态映射协议

由 [build_sstream_index.py](../../examples/experimental/generative_retriever/index/build_sstream_index.py)
直接解析 `SLMGRv3Part25` 下同周期对齐的
`Keyword_NATAPart.2026-10-28.ss`（`353,163,790` 行，2 列 `docid, Keyword`）与
`Keyword_INTLTAPart.2026-10-29.ss`（`132,601,263` 行，3 列 `Market, docid, Keyword`），
合计 `485,765,053` 原始行：

1. **Keyword 原文精确匹配与 Market 并集**：
   - 对 `keyword` 按原始字节严格 exact match 去重（不做 `strip()` 或大小写折叠），
     共得到 `265,127,714` 个唯一 `keyword`（仅 NA `175,014,980` 个、仅 INTL
     `86,594,168` 个、NA 与 INTL 共有 `3,518,566` 个）。
   - 因为 keyword 编码器（`TA-Keyword`）输入仅含 `keyword` 文本、不含 `market`，
     后续更新 `docid2keyword` 时同一 `keyword` 映射到唯一 `docid`；因此将可投放
     market 集合定义为 `keyword` 自身的静态属性（汇总该 `keyword` 在 NA 与 INTL
     所有出现行中的 market 并集），避免同一 `keyword` 因不同召回 `docid` 而只允许部分 market。
2. **静态词表与动态映射解耦存储**：
   - **静态词表 `keywords.parquet`**（`6.83 GB`，训练期间保持不变）：
     `(keyword_id: uint32, keyword: large_binary, in_na: bool, markets: large_string)`，
     其中 `keyword_id` 为连续整数 `0 .. N_kw - 1`，`markets` 为去重排序后的逗号分隔
     market 集合（如 `"NA,DE-AT,DE-CH,DE-DE"`）。
   - **动态映射表 `docid_keywords.parquet` 与 CSR 数组**（`2.63 GB` Parquet +
     `docid_unique.u32.npy`、`docid_offsets.i64.npy`、`docid_kw_ids.u32.npy`）：
     将四段 positional ID `(c0, c1, c2, c3)` 无损打包为单个 `uint32`：
     `docid_u32 = (c0 << 24) | ((c1 - 256) << 16) | ((c2 - 512) << 8) | (c3 - 768)`，
     按 `(docid_u32, keyword_id)` 排序去重后保存全部 `483,649,422` 对映射
     （覆盖 `88,527,153` 个唯一 `docid`）。
   - 训练期若 `docid2keyword` 发生变化，直接在 `mapping_service` 内存中更新
     `docid_u32 <-> keyword_id` 的 CSR 数组，无需从磁盘重读；需要持久化快照时只需写出
     `docid_keywords.parquet` 与 CSR `.npy` 文件，静态 `keywords.parquet` 通过符号链接复用。

```bash
uv run --env-file .env python -m examples.experimental.generative_retriever.index.build_sstream_index \
  --na-ss "$cosmos_data_path/shares/bingads.data.selection/data/User/tianchiyang/OnlineServing/SLMGR/FlightTable/SLMGRv3Part25/Keyword_NATAPart.2026-10-28.ss" \
  --intl-ss "$cosmos_data_path/shares/bingads.data.selection/data/User/tianchiyang/OnlineServing/SLMGR/FlightTable/SLMGRv3Part25/Keyword_INTLTAPart.2026-10-29.ss" \
  --output "$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/slmgrv3_part25_na_intl_20261028_20261029"
```

3. **同源 `SALLTAListing` 统一列式索引与增量预编译扩展**：
   - 由 [build_ta_listing_unified_index.py](../../examples/experimental/generative_retriever/index/build_ta_listing_unified_index.py) 在原 `slmgrv3_part25_na_intl_20261028_20261029`（`265,127,714` 词，`88,527,153` 个唯一 `docid`）基础上，合并同日同源 `asiv3globalindex2` 快照 `asiindex_mapping20261028170500.tsv` 的全部 `171,014,945` 行 `SALLTAListing` 边：原 `0 .. 265,127,713` 词条与 `markets` 原样保留，新增 `17,306,205` 个唯一 `SALLTAListing` 词按序追加至 `265,127,714 .. 282,433,918`（`markets="ALL"` 对齐线上 `JIMUnified` 全市场放行语义，分市场活跃供给由 `KeywordEcpmStore` 的 `v == 0 -> eta = 0.0` 控制），得到统一索引 `slmgrv3_part25_ta_listing_20261028_20261029`（共 `282,433,919` 词、`101,578,542` 个唯一 `docid` [含 `13,051,389` 个新增 `0-KW` 直出 `Listing` 桶]、`593,334,392` 对唯一映射）。
   - 由 [precompile_keyword_features.py](../../examples/experimental/generative_retriever/index/precompile_keyword_features.py) 的 `extend` 子命令校验前缀一致性后仅对新增 `17,306,205` 词做 8 卡增量 `GCQCv2.1 Large` `bf16` 编码并完成全范围等价性抽检；同步由 [build_keyword_ecpm_index.py](../../examples/experimental/generative_retriever/index/build_keyword_ecpm_index.py) 构建配套 16 市场 `eCPM` 表 `keyword_ecpm_ta_listing_16mkt_20261107_20261206`。

## Reward

| 评分头 | 输出索引 | 阈值 |
| --- | --- | --- |
| PM | 1 | 0.58 |
| SM | 2 | 0.82 |

Baseline 比较集合（训练期 $K = 512$，评测期默认 $K = 64$，始终与同阶段被测模型一致）：

```text
I_K(q) = frozen_original_GR_constrained_topK_doc_ids(q)
B_PM(q) = {k | k 对应 I_K(q) 中的某个 ID，s_PM(q,k) >= 0.58}
B_SM(q) = {k | k 对应 I_K(q) 中的某个 ID，s_SM(q,k) >= 0.82}
U_PM(q,k) = 1[k not in B_PM(q)]
U_SM(q,k) = 1[k not in B_SM(q)]
```

### 统一 relevance、分头 unique 权重与同 Query 词频折减

```text
P = 1[s_PM >= 0.58]
S = 1[s_SM >= 0.82]
W_PM = clip(s_PM / 0.58, 0, 1)
W_SM = clip(s_SM / 0.82, 0, 1)
Q = (W_PM + W_SM) / 2
c_q(k) = max(1, count_of_rollout_docids_under_q_containing_k)
pm_unique_bonus = (UNIQUE_WEIGHT * 0.5 / c_q(k)) * U_PM * P * Q
sm_unique_bonus = (UNIQUE_WEIGHT * 0.5 / c_q(k)) * U_SM * S * Q
unique_bonus = pm_unique_bonus + sm_unique_bonus
```

- `UNIQUE_WEIGHT = 2.0`：PM / SM unique bonus 分别在该头过阈值且 keyword 不属于对应
  baseline 集合时生效，乘跨头连续质量因子 `Q`，并按该词在同一 query 的 rollout group
  中出现的 doc ID 频次 $c_q(k)$ 做 $1/c_q(k)$ 折减（抑制多个 doc ID 映射到同一热门词的重复刷分）。
- 单头 bonus 最大为 `1.0`，总 `unique_bonus` 最大为 `2.0`，两种 reward mode 的单 keyword 范围均为 `[0,4]`。
- 实现在 [relevance_reward.py](../../examples/experimental/generative_retriever/reward/relevance_reward.py)。

### `discrete_relevance_unique`

```text
p_ref_PM(q) = sum_{g,k} (P / c_q(k)) / sum_{g,k} (1 / c_q(k))
p_ref_SM(q) = sum_{g,k} (S / c_q(k)) / sum_{g,k} (1 / c_q(k))
u_1(q, k)   = 0.5 * Q * (U_PM * P + U_SM * S)
u_ref(q)    = sum_{g,k} (u_1 / c_q(k)) / sum_{g,k} (1 / c_q(k))
discrete_base     = (P - p_ref_PM(q)) + (S - p_ref_SM(q))
centered_unique   = w * (u_1(q, k) - u_ref(q))
R_discrete        = discrete_base + centered_unique
```

- 默认训练模式（实现于 [gpu_batch_scorer.py](../../examples/experimental/generative_retriever/reward/gpu_batch_scorer.py)）；相关性水位 `p_ref_PM(q), p_ref_SM(q)` 与增量新词水位 `u_ref(q)` 均为当前 Rollout 512 桶去重唯一词池 $\mathcal{K}_{512}(q)$ 上的等权算术平均（无需外部参考模型的输出全集分母，仅需外部已知好词集 $B_{\text{PM}}(q), B_{\text{SM}}(q)$）；默认 `--unique-anneal-mode off`（不加 unique bonus，$w = 0.0$；如需启用增量奖励，支持切换 `none`、`cosine`、`linear` 并由 `--unique-weight-start` 指定初始权重，默认 `0.5`）；`--reward-mode` 可切换。
- **线上真实 Retrieve 增量掩码索引（`--online-retrieve-index`，实现于 [online_retrieve_store.py](../../examples/experimental/generative_retriever/reward/online_retrieve_store.py)）**：传入预构建的 128-bit 键控只读 `mmap` CSR 目录（`gr-online-retrieve-csr-v1`，存储每个 `(query, market)` 线上真实多路召回词集与 `SLMGRv3Part25` 的 `uint32` 词 ID 交集 $R_{\text{online}}(q, m) \cap \mathcal{V}_{\text{SLMGR}}$）时，仅对命中该索引的训练样本以线上真实召回集判定 $U_{\text{PM}}, U_{\text{SM}}$ 并施加 `centered_unique` 奖励，对未包含线上检索日志的混合训练样本直接置 `unit_ub = 0.0`（等价于 $w_{\text{row}} = 0$，不回退 `Stage5` 伪造增量），同时保持 `Stage5` 基线的 `base_p_pm / base_p_sm / base_mean_len` 供 `base_ratchet` 与 `sat_base` 使用。
- **三头等权 `EEM + PM + SM` 与商业价值 `eCPM` 主奖励调制（`--enable-eem-head`、`--keyword-ecpm-index`，实现于 [keyword_ecpm_store.py](../../examples/experimental/generative_retriever/reward/keyword_ecpm_store.py) 与 [build_keyword_ecpm_index.py](../../examples/experimental/generative_retriever/index/build_keyword_ecpm_index.py)）**：
  - 开启 `--enable-eem-head` 时，零额外算力接入 `GCQCv2.1 Large` 第 0 头 `EEM`（默认 `--eem-threshold 0.99`），与 `PM (0.58)`、`SM (0.82)` 按 `1 : 1 : 1` 等权求和。
  - 传入 `--keyword-ecpm-index`（`gr-keyword-ecpm-dense-v1`，覆盖 16 个主力商业市场：20 个 `Bid` 分位桶经验先验、$\alpha = 100$ 贝叶斯平滑、零曝光活跃可投词 `0.85` 折、`[p1, p99]` 截断及无量纲对数 $v(k, m) = \log(1 + \widehat{\text{eCPM}}_{\text{win}} / \text{med}_m)$）时，以 `Stage5` 基线合格词可投中位数 $v_{\text{ref}}(q, m)$ 构造有界乘子 $\eta(q, k, m)$（无曝光无活跃广告死词置 `0.0`，未覆盖小语种市场回退中性 `1.0`，可投词 `clip(v / v_ref, 0.3, 1.3)`），仅乘在过阈值指示项内部 $\tilde{I}_h = \eta \cdot I_h$，并同步更新三头 `base_ratchet` 水位 $p_{\text{ref}, h}^{(v)}$ 与空桶惩罚 $-\sum_h p_{\text{ref}, h}^{(v)}$。

### `continuous_relevance_unique`

```text
continuous_base = (W_PM - p_ref_PM(q)) + (W_SM - p_ref_SM(q))
R_continuous    = continuous_base + centered_unique
```

- 阈值以下的 relevance 提供连续 shaping signal；训练中作为 shadow metric 汇报。

### Doc ID reward、4 层因果前缀树 Credit Assignment 与耦合 `doc2k` 更新

- **Doc ID `docid2keyword` 市场过滤（`--market-filter`，不传时关闭）**：
  对齐线上 `docid2keyword` 查表阶段的 Market 过滤行为，传入 `--market-filter` 时按每条 Query 的 `market` 对桶 $d$ 展开词集过滤为 $K_m(d)$（北美 locale 匹配 `in_na == True`；任意包含 `ALL` 或 `<LANG>-ALL` 通配码（如 `EN-ALL`、`ZH-ALL`）的 keyword **不看语言前缀，匹配全部 market**；其余精确匹配 `markets` 集合；省略 `--market-filter` 时关闭过滤）：
  - 当 $|K_m(d)| \ge 1$ 时，水位线 $\bar{g}_{\text{PM}}(q), \bar{g}_{\text{SM}}(q), \bar{u}_1(q)$、组内词频 $c_q(k)$ 与桶大小分母 $\sqrt{|K_m(d)|}$ 均在过滤后的本市场词集上计算；
  - 当 $|K_m(d)| = 0$（整桶词均被 `market` 过滤清空）时，赋予与 1-词零分死桶等价的负奖励 $R_{\text{docid}}(q, d) = -\big(\bar{g}_{\text{PM}}(q) + \bar{g}_{\text{SM}}(q) + w \cdot \bar{u}_1(q)\big) = -\bar{s}(q)$，避免空桶得 `0.0` 分免死。
- **Doc ID Reward（纯几何平均分母）**：
  对同一个 doc ID $d$ 对应的去重 keyword 集合 $K_m(d)$（未传 `--market-filter` 时为全集 $K(d)$）按组内词频折减求和后除以纯几何平均分母 $\sqrt{\max(|K_m(d)|, 1)}$：
  `R_docid(q, d) = sum_{k in K_m(d)} (R_keyword(q, k) / c_q(k)) / sqrt(max(|K_m(d)|, 1))`（若 $|K_m(d)| = 0$ 则为 $-\bar{s}(q)$）。
- **轨迹优势构造（`--advantage-mode {pos_mean_quota,pos_mean,causal_tree}`，默认 `pos_mean_quota`）**（[rollout_metrics.py](../../examples/experimental/generative_retriever/reward/rollout_metrics.py)）：
  - **`pos_mean_quota`（默认主线，配合默认 `--step-temperatures 1.0`）**：移除跨层前缀光环（4 个 RQ token 共享纯叶子优势），以组内正奖励均值 $\mu_+(q) = \mathbb{E}[R \mid R > 0]$ 为门槛划分真胜者集合 $W(q)$（自然胜者数 $M_+(q) = |W(q)|$），对正优势乘以零超参自适应胜者配额阻尼 $\operatorname{clip}(1 - M_+(q)\,\pi_{\text{old}}(d),\, 0,\, 1)$ 后执行采样内严格零和平衡与单位 RMS 归一化（详见 [generative-retriever-ablation-study.md](./generative-retriever-ablation-study.md) §1.4；无裁剪单变量对照为 `--advantage-mode pos_mean`）。
  - **`causal_tree`（历史前缀树模式）**：在同一 query 的 rollout group 内对 512 个候选 doc ID 的原始 reward 按 4 层 RQ 前缀树自底向上聚合子树 `top-k` 均值（`TREE_CREDIT_TOP_K = (8, 4, 2)`，分别对应 depth 1 / 2 / 3），按层赋予因果后缀算术平均回报（depth 0..2 分别为 `(v0+v1+v2+r)/4`、`(v1+v2+r)/3`、`(v2+r)/2`，第 4 层叶子 token 严格仅使用叶子自身 `r`，配合 `--eps-clip-c 3.0` Dual-Clip PPO 防负优势长尾梯度尖峰）。
- **耦合 `doc2k` 在线动态映射更新（全局 `(10, 32)` 投票同步）**：
  每个 rollout step 期间，各 GPU 上的 SGLang 引擎在进程内打分后将本步候选投票追加写入本地 `/tmp/gr_doc2k_local_gpu{local_gpu}.delta.bin`；权重更新时，FSDP learner 通过 `GRStage5Policy._sync_global_doc2k_votes` 汇总全集群投票并写出 `/tmp/gr_doc2k_global_gpu{local_gpu}.pkl`，供同卡 SGLang 引擎在下一次 rollout 前就地更新内存中的 `ResidentMapping`（同一 rollout 内映射不变）：
  1. **Tail-to-Head 相关性制导同子树共投注入**：按策略真实对数概率排序划分头部（`pos_mean` / `pos_mean_quota` 下取当前 query 自然胜者数 $M_+(q)$，`causal_tree` 下回退至 `DOC2K_HEAD_RANK_CUTOFF = 64`）与尾部，将尾部同时满足 `PM >= 0.58 and SM >= 0.82` 且双头 Unique 的好词，优先路由至已命中 `PM > 0`、共享 L3 `(c0,c1,c2)` 或 L2 `(c0,c1)` 前缀且词数 `< 10`（第一梯队）或 `< 32`（第二梯队）的头部 doc ID，全集群累计被至少 `DOC2K_ADD_MIN_QUERIES = 10` 个不同 query 验证通过后注入（每 query 最多投票 `DOC2K_MAX_ADDS_PER_QUERY = 8` 个，单 doc ID 词数上限 `DOCID_MAX_KEYWORDS = 150`）；
  2. **大桶冗余死词裁剪（`DOC2K_PRUNE_FLOOR = 32` 下界与 `degree > 1` 保护）**：对词数 `> DOC2K_PRUNE_FLOOR = 32` 的肥桶 doc ID，每当全集群累计被至少 `DOC2K_PRUNE_MIN_QUERIES = 32` 个不同 query 召回时，裁剪该窗口内 0 次过 PM 阈值且非孤儿（`degree > 1`）的冗余边，且每桶至少保留 `32` 个词。
  同时，Baseline 始终查询初始静态映射（`use_initial=True`），保证 $B(q)$ 参照系固定不变。保存 checkpoint 时（默认 `save_interval=5`），`save_doc2k_mapping` 先在本地 `/tmp` 暂存映射快照（`overlay.parquet` 与基础索引符号链接），再异步同步至 `$cosmos_data_path` 下的 `checkpoints/iter_XXXXXXX/mapping/`。通过结构化参数 `--doc2k-mode {disabled,relevance_guided}` 切换静态索引（**当前默认 `disabled`，训练期不更新 lookup 映射**）或相关性制导动态索引模式。

GRPO launcher 以 `--reward-mode` 指定训练模式，HTTP reward 请求用 `reward_mode`；
默认 `discrete_relevance_unique`。W&B 汇报 PM/SM 原始分数、pass、threshold
weight、`relevance_quality`、`unique_keyword_rate`、`unique_eligible_rate`、
`unique_quality`、`unique_bonus` 和两种模式的 base / total。

## 官方生成与评分链路

```text
query
  → SLMGR_dev 原始 GR + constrained beam search
  → doc ID
  → 固定官方映射中的 keyword 文本
  → 官方 relevance model
  → 归一化 PM/SM + unique bonus
```

Baseline 与候选均对 ID 映射出的不同 keyword 逐项评分；训练按 `B_PM(q)`、`B_SM(q)`
分别判断两侧 unique。Baseline 由 [model_loading.py](../../examples/experimental/generative_retriever/model/model_loading.py)
加载原始 checkpoint，按当前映射的 ID 前缀约束执行 top-64 beam search。

Relevance 使用原源码快照中的 `MultiCupGraphenePipeline`：

- 从 relevance model 的 `SOURCE_CHECKPOINT.txt` 和 `$cosmos_data_path`
  解析 `Multi_Cup/code/`。
- 源码快照 commit 为 `a57cb597de0891c1e0a2612d12366188b96aa0cc`。
- 文本输入前缀为 `Search query: `、`Document: `；两侧 max length 为 24。
- Query、keyword tower 各输出 `[B,2,128]`，cross scorer 输出 `[B,4]`。
HTTP reward hook 对每个 sample 返回一个 doc ID 的平均 keyword reward。

### Rollout 配置（全卡 Colocated 进程内推理 + Baseline + 映射 + 打分）

- [constrained_decode.py](../../examples/experimental/generative_retriever/model/constrained_decode.py)
  使用当前映射的 ID 前缀约束（`SortedU32Constraint`）。训练阶段 Baseline 为确定性 top-512 beam，训练 rollout 为
  constrained 512-beam Kool et al. Stochastic Beam Search 无放回采样（`decoding_mode="beam_sample"`，默认 `--step-temperatures 1.0` 全层无偏采样，每 query 返回 512 个互不重复的有效 doc ID 及 4 个 decoder token logprob）。
- 每张 GPU 运行 1 个 SGLang 引擎（`--rollout-num-gpus-per-engine 1 --sglang-dp-size 1`），托管 [gr_policy.py](../../examples/experimental/generative_retriever/sglang_models/gr_policy.py) 中的 `GRQwen3ForDocIDGeneration`：
  - 进程内同时驻留可训练 Policy（Qwen3-4B + `docEnc2decoder` + `decoder` + `lm_head`）、冻结 Baseline（top-512 beam，带 32,768 条 LRU 缓存）、本地 `/tmp` 零拷贝 Arrow `mmap` `ResidentMapping`、以及同卡 `RelevanceScorer`（含节点级 `/dev/shm` 共享 keyword 向量表 `gr_kw_shm_v1_*` 与进程内 L1 score cache）和向量化 4 层前缀树 credit assignment。
  - Rollout 客户端 [sglang_encode_generate.py](../../examples/experimental/generative_retriever/model/sglang_encode_generate.py) 自动从 SGLang router `/workers` 发现全部引擎直连地址，通过 `aiohttp` $O(1)$ round-robin 并发请求 `/v1/embeddings`（`encoding_format="base64"`），单次返回 `512 × 10 + 40 = 5160` 个 `float32`（每条 beam 的 4 个 token、4 个 logprob、credited reward、raw reward 及 40 项汇总/缓存指标），通过 `--rollout-max-in-flight-groups` 控制在途 query group 窗口（单机 `512`、多机 `512n`）。
- 单机 8 卡全部 colocated（`sglang-server-concurrency=8192`，`mem-fraction-static=0.15`）。

### 训练规模（单机 8 卡）

- `n_samples_per_prompt=512`（Rollout 与 Baseline 统一使用该 group size）。
- 每轮处理 `2048000 / 512 = 4000` 个 query，即 `rollout_batch_size=4000`。
- Prompt dataset 为 2026-04-01 的 `Part0.json`，包含 15,000,000 条记录；
  在 run 目录通过 `.jsonl` 符号链接接入，按固定 seed shuffle。
- `3,750` 个 rollout 各消费 `4,000` 条记录，恰好覆盖全部 `15,000,000` 条记录（1.0 epoch）；
  源数据中的 query 文本可重复。
- 已完成的 batch 清理多余推理请求时，取消响应不会使训练中断；
  SGLang 对被取消的 embedding 请求返回明确的 503。
  在 batch 尚未完成时，现有 rollout 仍会记录失败 group 并另取 query
  补足；这不等同于对原始数据精确遍历，须单独处理，不能宣称已修复。
- `global_batch_size=2048000`，每次 rollout 恰好形成一个 training step。
- Learner 与 SGLang 全卡共置（`--colocate --no-offload-train --no-offload-rollout`），按连续整组对齐切分 DP shard，固定 `micro_batch_size=5120`（即每个 microbatch 含 10 个完整 query × 512 个连续 sample），`GRStage5Policy` 在前向中对连续 512 个相同 prompt 自动去重，使 Qwen3-4B 每个 microbatch 仅编码 10 条唯一 query；**Qwen3-4B 编码器与解码头联合训练**并通过 `--weight-sync-include-prefixes encoder_list.0.model.encoder.model. docEnc2decoder. decoder. lm_head.` 同步权重。
- 默认每 `save_interval=5` 个 training step 保存 checkpoint，最终 step 也保存（先写入本地 `/tmp` 再异步同步至 FUSE）；包括 model、optimizer、LR scheduler、RNG、rollout 数据位置及 `checkpoints/iter_XXXXXXX/mapping/` 动态映射快照。
- 执行 `train.py`（配合 `--use-rollout-logprobs --skip-actor-forward-only`），使用 rollout logprob 作为 behavior-policy denominator。
  FSDP 跳过额外的 actor 无梯度 logprob 前向；反向训练的前向仍计算
  policy loss 和梯度。此模式不再输出该额外前向生成的 `rollout/log_probs`
  与 `rollout/entropy` 指标。
- 输出根目录为 `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/`。
  `--resume` 使用原 `--run-id` 的最新完整 checkpoint 恢复；
  `--num-rollout` 指总 rollout 数。

```bash
uv run --env-file .env python -m examples.experimental.generative_retriever.run_grpo \
  --run-id <run_id> --market-filter

uv run --env-file .env python -m examples.experimental.generative_retriever.run_grpo \
  --run-id <existing_run_id> --market-filter --resume
```

### 64-sample 单步容量

从旧 run 的 `iter_0001000` 和旧映射分别运行一次完整的 1,024 query × 64 sample
（`global_batch_size=65536`），baseline 同时使用 top-64；两次均完成
`iter_0001001`。每卡已有约 12 GiB 常驻显存。仅改变 learner 的
`max_tokens_per_gpu`：

| token 上限 | microbatch 数 | 训练期间 GPU 0 / 1 峰值显存（含常驻，MiB） | learner `train` | `log_probs` | `actor_train` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 33,024 | 33 | 28,461 / 27,441 | 597.9 s | 284.4 s | 283.3 s |
| 65,536 | 17 | 36,079 / 35,061 | 605.9 s | 282.8 s | 291.5 s |

65,536 能跑通，但该单步未缩短 learner 耗时，GPU 0 / 1 训练峰值分别增加
7,618 / 7,620 MiB；当前保留 33,024。逐卡采样、完整日志和状态保存在
`$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/261015-104046-gr-lr2e6/eval/gr64_microbatch_benchmark_20261019/{33024,65536}/`。

### 训练日志

- W&B 图表按指标选择 `train/step`、`rollout/step` 或 `eval/step` 作为横轴。
  全局 `Step` 计数每次日志写入。
- 每个 query group 汇报 reward std、range、unique reward count、
  top-1/top-2 gap 和 zero-std group 比例；GRPO 同时汇报 advantage
  absolute mean/max。

### GPU 分配（单机 8 卡）

当前单机 recipe 使用 8 卡，角色如下（全 8 卡 `GPU 0-7` 并行承载常驻 Relevance Reward Workers，端口 `30490..30497`）：

| 物理 GPU | 角色 | 数量 |
| --- | --- | --- |
| 0-1 | learner / train（与 reward worker 0-1 共卡） | 2 |
| 2-3 | train rollout inference（与 reward worker 2-3 共卡） | 2 |
| 4-5 | frozen baseline constrained beam（与 reward worker 4-5 共卡） | 2 |
| 0-7 | relevance reward workers（全 8 卡，端口 `30490..30497`） | 8 |

Launcher 设置各服务的 GPU visibility；离线评测与训练使用不同的
生成和评分端口。

### 常驻 ID-text 服务

[mapping_service.py](../../examples/experimental/generative_retriever/services/mapping_service.py)
加载上述统一列式索引目录（`keywords.parquet` + `docid_keywords.parquet` / CSR `.npy`），启动后常驻内存提供服务：

```bash
# 加载统一列式索引目录（约 30s 启动）
uv run python -m examples.experimental.generative_retriever.services.mapping_service \
  --mapping "$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/slmgrv3_part25_na_intl_20261028_20261029" \
  --host 127.0.0.1 --port 30488
```

- `POST /lookup` 返回 ID 对应的去重 keyword 列表；支持 `use_initial=True` 查询只读初始静态映射（供 Baseline `/prepare` 使用），并支持可选 `market` 参数按离散 `keyword_id` 过滤。
- `POST /update_delta` 与 `POST /update` 在内存中基于离散 `keyword_id: uint32`（`_overlay_kw_ids`）增量更新动态映射（单 doc ID 最多保留 `DOCID_MAX_KEYWORDS = 150` 个词），训练期间无需从磁盘重新读取；`POST /save` 将 `_overlay_kw_ids` 与初始 CSR 合并写出为新的 `docid_keywords.parquet` 与 `.u32.npy` 快照。
- 客户端 [lookup_service](../../examples/experimental/generative_retriever/index/id_text_mapping.py)
  按最多 4,096 个不同 ID 分批请求；服务地址 `http://127.0.0.1:30488`。

### 常驻 baseline 服务

[baseline_service.py](../../examples/experimental/generative_retriever/services/baseline_service.py)
在 GPU 4-5 各加载一份冻结原始 GR，使用初始静态映射前缀树执行确定性 constrained top-$K$ beam（训练期默认 `--docids-per-query 512`，与 rollout `n_samples_per_prompt` 一致）。

```bash
CUDA_VISIBLE_DEVICES=4,5 uv run python -m \
  examples.experimental.generative_retriever.services.baseline_service \
  --checkpoint /path/to/stage5 \
  --qwen-model /path/to/qwen \
  --slm-root /path/to/SLMv3 \
  --id-mapping "$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/slmgrv3_part25_na_intl_20261028_20261029" \
  --docids-per-query 512 \
  --port 30487
```

- `POST /generate` 每次最多 512 个 query，每个 query 返回 `docids_per_query` 个不同有效 ID
  及四段 token logprob；完整 query group 缓存在 8,192 条 LRU 中。

### 常驻 reward 服务与二级缓存（Per-Node 8 卡显存直连共享：L1 Score Cache + L2 $q$/$k$ GPU Embedding Tables）

[reward_service.py](../../examples/experimental/generative_retriever/services/reward_service.py)
是单节点多 GPU 显存直连服务（`--devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7`，端口 `30490` / 多机 `31583`）。
单机在单个进程内统一调度本机全部 8 张 GPU（`cuda:0..7`），多机在**全部 `2n` 台节点（含服务节点 `2k` 与 learner 节点 `2k+1`）**上各运行 1 个管理本机 8 张 GPU 的进程（全集群共 `16n` 张 GPU 并行承载 Reward），由 [reward_router_service.py](../../examples/experimental/generative_retriever/services/reward_router_service.py) 按 `q-hash` 将同一 query 的 `/prepare` 和 `/score` 路由到同一节点，并采用 **节点级二级缓存 + 8 个独立 GPU 子进程 `k-hash` 显存共享架构**：

1. **一级缓存（L1 Score Cache，`--score-cache-size`）**：
   - 节点内全局共享一份 `(q, k) -> (pm_score, sm_score)` 缓存（容量 `8,388,608` 对）。
   - 同一个 query 在 `/prepare`（Baseline 512 个 doc ID 打分）与 `/score`（Rollout 512 个 doc ID 打分）之间重叠的 `(q, k)` 对、同一 query 跨多个 `/score` 批次的重复词、以及数据集中的重复高频 query 直接在 L1 命中返回，零 GPU 计算。
2. **二级缓存（L2 Per-Node 8 卡共享 GPU 显存表，`--query-cache-size` + `--keyword-cache-size`）**：
   - 仅当 `(q, k)` 在 L1 未命中时触发，全部常驻在各 GPU HBM 显存预分配的 `bfloat16` `[capacity, 2, 128]` 张量表（[GpuEmbeddingTable](../../examples/experimental/generative_retriever/reward/relevance_model.py)）中，由 8 个独立 `spawn` GPU 子进程直连调度 `cuda:0..7`，零 Python GIL 竞争、零跨进程 HTTP RPC、零主机 `mmap`：
     - **`query_features`（`--query-cache-size`）**：按 `xxhash64(q) % 8` 分片常驻在对应 GPU 显存及主进程内存缓存中（每条仅 `512 Bytes`），Baseline `/prepare` 编码一次 $q$ 后，后续 Rollout `/score` 直接 $O(1)$ 复用 `q_emb`；
     - **`keyword_features`（`--keyword-cache-size`）**：按 `xxhash64(k) % 8`（`k-hash`）在节点内 8 张 GPU 显存间全局分片（每卡最高 `16,777,216` 条仅占 `8.0 GiB` HBM，单节点 8 卡合并不重复常驻 **`1.34 亿`条** 唯一 keyword 向量）。同一节点内任何 keyword 最多只编码一次，8 张 GPU 子进程并行执行查表/编码与 `cross_model(q_emb, k_emb)` 打分，多机之间节点级独立闭环、零跨机打分网络通信。

### 两机 16 GPU 与多机 `2n × 8` GPU Colocated GRPO 配置

[run_grpo_multinode_async.py](../../examples/experimental/generative_retriever/run_grpo_multinode_async.py)
是 Git 仓库内的多机入口，按节点对（每对 2 台 8 卡节点 = 16 卡，共 `n` 对 = `2n` 台、`16n` 卡）全卡 colocated 运行：

- **全卡 Colocated 架构**：集群内全部 `16n` 张 GPU 同时承载 SGLang Rollout 引擎（每卡 1 个实例，进程内含 Policy、Frozen Baseline、零拷贝 Arrow `ResidentMapping`、同卡 `RelevanceScorer` 及节点内 `/dev/shm` 共享 keyword 向量表）与 FSDP Learner（节点内 8 卡 FSDP 分片、跨 `2n` 台节点 HSDP 副本 `--dp-replicate-size 2n`）。
- **单步吞吐与 Batch 规模**：每对节点（16 卡）每步处理 **`16,000` query × `512` sample**，因此 `n` 对节点每步处理 **`16,000n` query × `512` sample**（两机 16 卡为 `16,000` query/step，`global_batch_size = 8,192,000n`；八机 64 卡 `n=4` 为 `64,000` query/step，`global_batch_size = 32,768,000`；同时在途 query group 上限 `rollout_max_in_flight_groups = 512n`，`sglang_server_concurrency = 16,384n`，`micro_batch_size = 5,120`）。
- **1500 万条数据 Epoch 步数与多轮回绕**：单轮（1 Epoch）步数为 **`937 // n`**：
  - `n=1`（两机 16 卡）：**`937` 步/Epoch**（消费 `14,992,000` 条）；
  - `n=2`（四机 32 卡）：**`468` 步/Epoch**（消费 `14,976,000` 条）；
  - `n=3`（六机 48 卡）：**`312` 步/Epoch**（消费 `14,976,000` 条）；
  - `n=4`（八机 64 卡）：**`234` 步/Epoch**（`234 × 64,000 = 14,976,000` 条，占全量 99.84%）。
  支持 `--epochs <E>`（默认 `1`，总步数 `(937 // n) * E`，如八机 64 卡 `--epochs 3` 为 `702` 步）或 `--num-rollout` 显式指定任意正整数步数；跨 Epoch 边界时 `GRRolloutDataSource` 按 `seed + epoch_id` 自动重排洗牌，`save / load` 按 `divmod(position, len(dataset))` 精确保存与恢复 `(epoch_id, sample_offset)` 游标，且 `unique_weight` 退火自动跨越完整 `num_rollout` 总步数。
  此精确遍历前提是每轮无请求或 group 失败；否则现有 rollout 会
  跳过失败 group 并补取 query，不能将运行结果视为精确遍历。
  旧 run `261021-114423-121` 在早期 rollout 已跳过失败 group，即使其
  `iter_0000040` checkpoint 完整，也不能用它证明精确遍历 1500 万条。
- **动态映射同步与 Checkpoint**：每步权重更新时通过 NCCL 汇总全集群 `doc2k` 投票并更新各卡映射；每 `save_interval=5` 步及最终步在本地 `/tmp` 暂存 checkpoint 与 `checkpoints/iter_XXXXXXX/mapping/overlay.parquet`（含基础索引自动修复符号链接），并在后台异步同步至 `$cosmos_data_path`。

先在首个节点检查各节点共享的 Cosmos 路径、ROCm 环境及免密 SSH。
所有节点必须部署同一 Miles commit，且运行工作树干净；入口启动前检查
commit 和工作树状态，另行验证外部 SGLang 补丁、SLMv3 模型源码与
Stage5/Qwen 索引。不一致就拒绝启动，不会覆盖其他节点的工作树。
入口在各节点本地 `/tmp` 预先准备模型、映射索引及 SGLang bundle（含 `keywords_only.arrow`），
避免多机训练期间高频读取 AzureML FUSE 挂载。
W&B 必须提供 `WANDB_API_KEY`；入口与单机 launcher
使用相同的 `miles-run_grpo` project 和 run-id group，密钥不写入 run manifest。
`.env` 只用于导入运行环境，不传给服务进程；建议仅允许文件所有者读取：

Ray 的自动 `uv run` 环境继承在 worker 的打包目录中会再次寻找 `.env`；
该文件不随源码打包。多机入口在本进程内关闭此自动重放，使用节点上已有
`.venv`。W&B 密钥只随训练 driver 的进程环境和 SSH 标准输入到达各节点的
Ray 进程，不写入共享文件、命令行或 Ray 会记录的 runtime-env 配置；不需要
将 `.env` 或密钥文件复制到其他节点。

```bash
cd /home/aiscuser/miles
chmod 600 .env
source .venv/activate-rocm.sh

# 不启动服务或 GPU 任务：核对固定输入、1500 万行、训练参数与 W&B 开关。
uv run --no-sync --env-file .env python -m \
  examples.experimental.generative_retriever.run_grpo_multinode_async \
  --hosts node-0,node-1 --run-id <run_id> --market-filter --dry-run

# 两机 16 卡（n=1）：16000 query/step × 937 step = 14,992,000 条。
uv run --no-sync --env-file .env python -m \
  examples.experimental.generative_retriever.run_grpo_multinode_async \
  --hosts node-0,node-1 --run-id <run_id> --market-filter

# 同一配置的断点续跑，--num-rollout 始终表示总步骤数。
uv run --no-sync --env-file .env python -m \
  examples.experimental.generative_retriever.run_grpo_multinode_async \
  --hosts node-0,node-1 --run-id <run_id> --market-filter --resume

# 八机 64 卡（n=4）：64000 query/step × 234 step = 14,976,000 条。
uv run --no-sync --env-file .env python -m \
  examples.experimental.generative_retriever.run_grpo_multinode_async \
  --hosts node-0,node-1,node-2,node-3,node-4,node-5,node-6,node-7 --run-id <another_run_id> --market-filter
```

入口只在 Ray 端口（`16380`）未占用时建立本次运行所需的 Ray 集群，不终止别的任务；
启动时先并行检查所有节点的源码、模型索引及依赖，
全部通过后才并行分发本机 manifest 和准备本地 SGLang bundle。run 目录保存不可变的
`manifest-<配置摘要>.json`，供 `--resume` 核对配置；各节点会验证该记录的内容一致。
旧 run 的 `manifest.json` 仍可用于恢复。运行日志保存在各节点 `/tmp/gr_logs_<run_id>/`，
checkpoint 和 manifest 记录位于 `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/<run_id>/`。
成功条件为 `latest_checkpointed_iteration.txt` 等于目标 step 数。

## 离线 good-count eval 与训练资源隔离

### 固定评测集

- **历史验证评测集（`valid_100k_10k`）**：
  - 数据源：`$cosmos_data_path/local/Users/tianchiyang/Data/MZLog/`
    `TA_PA_UnifiedData_202411to202511/TAKeyword/valid_100K.queryfeat/Part0`。
  - 从非空 `query` 字段中的 99,812 个 distinct 文本按 RecordIO 源顺序与固定 seed
    `20261019` 做 reservoir 抽样，抽取 **10,000** 个 query，统一入库于
    `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/eval_sets/valid_100k_10k/`
    （`queries.jsonl` SHA-256 为 `d36822a89c715a73281af87118bfde972516f3183f99ef6646a82585cf1ce732`；
    早期单机存档评测曾使用同一 seed 抽取的 1,000-query 子集，SHA-256 为
    `ebfb9943bfb58ab0e354dafbfd00fc17729c500d4810231e90d680697185dc1a`）。
- **线上同源评测集（`prod_rl_train_test_20261121_v1_10k`）**：
  - 数据源：`$cosmos_data_path/local/User/xinyu2/rsi_for_ads/prod_rl_train_test_20261121_v1/test_query_keywords_plain.tsv`（`4,205,877` 行 RFC-4180 TSV，列为 `query, keyword, market`）。
  - 按首次出现顺序提取全部 **10,000** 条去重非空 `query`（`en-us` `9,309` 条、`en-ca` `535` 条、`fr-ca` `144` 条、其余市场 `12` 条），入库于
    `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/eval_sets/prod_rl_train_test_20261121_v1_10k/`
    （`queries.jsonl` SHA-256 为 `20a74c207093d2896f148b036bf4bbfeedefb05904764d5f7a45115be65d537d`）。
- **分层留出评测集（`prod1204`）**：
  - 按分层抽样的 **10,000** 条去重非空 `query`（含 `S1` 至 `S6` 分层标记），入库于
    `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/eval_sets/prod1204/`
    （`queries.jsonl` SHA-256 为 `b2781e7a8771b1432bc9d5e27a64a2c3327483a63f84ff3d1884b194fc1c59d8`）。
- Frozen baseline 与 policy checkpoint 均使用同一映射、同一 Qwen3-4B 编码器与确定性 constrained
  top-$K$ beam（默认 `--docids-per-query 64`，最高支持 `512`，且同一次评测中 Policy 与 Baseline 的 `docids_per_query` 必须严格一致）；映射展开后按 keyword 原文精确匹配、
  大小写敏感去重。
- 评测目录结构默认为
  `$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/<run_id>/eval/<dataset_tag>_top<K>_step<step>/`，
  包含 `queries.jsonl`、`evaluation.json`、`policy-head-step<step>.pt`、`policy.jsonl` 与 `summary.json`。
  `eval_cache/` 下的 Baseline 缓存直接由 `evaluation.json` 的 `(source, manifest_sha256)` 与 `(docids_per_query, mapping_version)` 纯字符串映射出唯一文件名，避免 FUSE 大文件扫描或不同评测集串用覆盖。

### 评测公式与指标协议

仓库内提供一键式八卡离线评测入口
[run_eval.py](../../examples/experimental/generative_retriever/run_eval.py)
与底层评测模块
[good_count_eval.py](../../examples/experimental/generative_retriever/eval/good_count_eval.py)，
复用 [good_count_service.py](../../examples/experimental/generative_retriever/services/good_count_service.py)
和训练 reward 相同的 [RelevanceScorer](../../examples/experimental/generative_retriever/reward/relevance_model.py)。

给定 query $q$，记 baseline 与 policy 的 top-64 ID 映射去重后的 keyword 集合分别为
$K_B(q)$ 与 $K_P(q)$，对任意集合 $K \in \{K_B(q), K_P(q)\}$ 及口径
$m \in \{\text{PM}, \text{SM}, \text{PM}\cup\text{SM}\}$ 定义过阈值合格子集：

```text
G_PM(K, q) = {k in K | s_PM(q,k) >= 0.58}
G_SM(K, q) = {k in K | s_SM(q,k) >= 0.82}
G_PM_or_SM(K, q) = G_PM(K, q) U G_SM(K, q)

B_m(q) = G_m(K_B(q), q)
P_m(q) = G_m(K_P(q), q)
U_m(q) = P_m(q) - B_m(q)
good_count_m(q) = |U_m(q)|
```

对每个口径 $m \in \{\text{PM}, \text{SM}, \text{PM}\cup\text{SM}\}$ 分别统计两类指标：

1. **Overall Generation Quality（`overall_quality`）**（分别对 $S \in \{B, P\}$ 计算）：
   - `good_density`：$\mathbb{E}_q[|S_m(q)|]$
   - `query_good_rate`：$\mathbb{P}_q(|S_m(q)| > 0)$
   - `keyword_good_rate`：$\mathbb{E}_q[|S_m(q)| / |K_S(q)|]$
2. **Policy Unique Gain（`unique_gain`）**（相对于对应 baseline 合格集合 $B_m(q)$ 及全部输出集合 $K_B(q)$ 的增量）：
   - `unique_keywords_per_query`：$\mathbb{E}_q[|K_P(q) \setminus K_B(q)|]$
   - `unique_keyword_rate`：$\mathbb{E}_q[|K_P(q) \setminus K_B(q)| / |K_P(q)|]$
   - `unique_good_density`：$\mathbb{E}_q[|U_m(q)|]$（即 $\text{mean}(\text{good\_count}_m)$）
   - `unique_query_good_rate`：$\mathbb{P}_q(|U_m(q)| > 0)$
   - `unique_keyword_good_rate`：$\mathbb{E}_q[|U_m(q)| / |K_P(q)|]$
   - `unique_only_keyword_good_rate`：$\mathbb{E}_q[|P_m(q) \setminus K_B(q)| / |K_P(q) \setminus K_B(q)|]$

### 评测接口

评分服务每次同时返回两侧过阈值集合及逐 `(query, keyword)` 的 PM/SM 原始分数。
Baseline 和 policy JSONL 各保存一次该 query 下去重 keyword 的分数、
mapping 版本和 relevance 模型路径；policy 同时保存 PM/SM 的 good count。
评测输出保存两头的原始分数与各自 good count；`--score-head` 选择顶层
`good_count` 分位统计的主口径。`summary.json`（可通过 `--summary-output` 直接写出）
同时汇报：

- 顶层 `good_count` 统计：total、zero fraction、mean、median、p10、p90、p95、p99、max，
  `empty_keyword_queries`（`market_filter` 下 64 个 DocID 展开词全被滤空的 query 数），
  以及 `pm_good_density`、`pm_good_rate`、`sm_good_density`、`sm_good_rate`、
  `baseline_keywords_per_query`、`policy_keywords_per_query`；
- `overall_quality` 与 `unique_gain`（含 `pm`、`sm`、`pm_or_sm` 三种口径）；
- `run_eval.py` 与 `good_count_eval.py` 通过 `--market-filter` 开启市场过滤（开启时输出目录与 `eval_cache/baseline_*_mkt_*.jsonl` 自动带 `_mkt` 后缀与未过滤缓存隔离；不传 `--market-filter` 时关闭过滤）。

#### PM / SM 业务口径与评测解读共识

- **线上收益主驱动为 PM**：经验上线上 Flight 的核心收益主要来自 **PM**（Phrase Match，`score[1] >= 0.58`），**SM**（Smart Match，`score[2] >= 0.82`）单独很难转化为线上 gain；离线评测与 DSAT 归因应以 **PM** 为主口径，不单独因 SM 回落而反向压制 PM。
- **线上选型优先级（RPM 优先 + NA 高权重）**：选型决策优先保证 **RPM**，再看 DSAT（RPM 偏低时 DSAT 控制无意义）；**NA** 虽仅占总流量约 `30%`，但经验上贡献约 **`60%` 的 RPM**，因此在权衡 NA 纯度/收益与 INTL 覆盖时需充分考虑 NA 的高商业权重。
- **GCQC PM / SM 的方向不对称性**：
  - **PM（Phrase Match）** 语义为“Query 蕴含 Keyword”，因此天然允许并偏爱比 Query 更泛的上位词（`kw ⊊ q`，如 `bellefontaine movie theater -> movie theater`、`red crock pot ... -> all kitchen products`），但会严格拒杀比 Query 更具体/带额外修饰或竞品的词（`q ⊊ kw`）；
  - **SM（Smart Match）** 反而放行下位具体词、渠道词与竞品替代词（如 `all kind of cereal -> kelloggs cereal cheerios`、`suresmile -> invisalign`），但因 `0.82` 阈值对过度丢实体/丢地域的上位大词给低分。
- **泛化词（`PM↑ / SM↓`）不自动视为 bad pattern / DSAT**：这类更泛化的 PM 合格词虽从点击（CTR）角度较难，但往往具备更深的广告主竞价覆盖、可能对 **CPC** 与竞价充分度有正向帮助（在 800 条线上 AQP 成对数据中，剔除 market-filter 失血与 L3 坍缩后，`PM Good Rate >= +5pt & SM Good Rate <= -10pt` 切片的线上 `Kw 228.1 -> 328.9`、`Listing 300.9 -> 364.7`、`Campaign 160.6 -> 188.6`、`IG1 0.733 -> 0.746` 均为正向）。后续 DSAT 挖掘应聚焦于真正的业务受损模式（跨市场过滤失血、`MKT PM` 暴跌/归零、GCQC OOD 盲区垃圾桶、以及双头语义跑偏），而非将 `PM↑ / SM↓` 直接归类为 bad pattern。
- **GCQC 打分器 OOD 假阳盲区与评测监控约定**：实测 `GCQC/GV2.1/ForArcher/Large` 对 OOD / 生僻实体 / 单词 / 含数字短 query 存在跨类目假阳盲区，会驱动长程 RL 发生“打地鼠式”定向 Reward Hacking（无过滤时钻入 `L1=226` 日语时尚，开启 `--market-filter` 封堵后同一批 query 迁移至带 `ZH-ALL` 的 `L1=92` 中文电子元器件）。该现象根因在打分器本身而非 `market-filter` 规则；离线验收应同步监控跨 query Top 高频单 DocID 异常暴涨，并将挖掘出的 OOD 假阳反馈给 GCQC 作为 Hard Negatives。
- **正式 Flight 评测对齐与 FUSE 注意事项**：
  - 正式选型评测以 `--market-filter` 为线上真实口径，并补充 `--docids-per-query 128` 对齐线上 beam 规模（避免仅看 `beam=64` 低估 NA 尾段边际质量与兜底能力）；
  - AzureML FUSE 客户端存在单节点陈旧内容缓存风险（曾出现单节点读出过期的 `latest_checkpointed_iteration.txt`），正式续训与离线评测建议显式指定 `--step`（或跨节点校验）。

Mapping 查询按最多 4,096 个不同 ID 分批；baseline 服务缓存 query 生成结果。

- [model_loading.py](../../examples/experimental/generative_retriever/model/model_loading.py)
  中的 `export_policy_head_checkpoint` 读取 FSDP DCP checkpoint（`checkpoints/iter_XXXXXXX/model`）
  中训练更新的 Qwen3-4B 编码器与解码头张量（`encoder_list.0.model.encoder.model.`、`docEnc2decoder.`、`decoder.`、`lm_head.`），
  快速导出 `policy-head-step<step>.pt` 供 `baseline_service.py --policy-checkpoint` 加载（同时向后兼容仅含解码头的旧版导出文件）。
- 如需交付完整 `SLMv3` 标准目录格式（双分片 `pytorch_model-00001/00002-of-00002.bin` + 索引/配置 + `qwen_config/`，默认输出至 `<run_dir>/exported/checkpoint-<step>`，供线上服务、`SLMv3/run_mt.py`、`transfer_to_onnx_slm_and_rqvae.py` 或零仓库依赖脚本 [standalone_slmv3_infer.py](../../examples/experimental/generative_retriever/model/standalone_slmv3_infer.py) 直接加载），使用 [export_slmv3_checkpoint.py](../../examples/experimental/generative_retriever/model/export_slmv3_checkpoint.py)（内部调用 `export_slmv3_checkpoint`，在合入全部 442 个训后 `Qwen3-4B` 与解码头张量的同时自动同步 `encoder_list.0.model.encoder.lm_head.weight`、`docid_embedding.weight` 与 `glue.embeds` 三个共享绑定权重）：
  ```bash
  uv run --env-file .env python -m examples.experimental.generative_retriever.model.export_slmv3_checkpoint \
    --run-id <run_id> --step <step>
  ```
- 相关研究与诊断文档已按主题分门别类归档于 `docs/ads/`：
  - [generative-retriever-index-and-oracle.md](./generative-retriever-index-and-oracle.md)：静态索引 `part25` 桶容量/市场分布、5 类桶型储量、10,000-Query `Oracle_R / Oracle_Metric` 上界与 4 层树掉出诊断；
  - [generative-retriever-system-optimization.md](./generative-retriever-system-optimization.md)：`S0`–`S4` 无损吞吐加速、HBM3 词缓存与自产自销架构验收报告；
  - [generative-retriever-ablation-study.md](./generative-retriever-ablation-study.md)：RL 算法机制消融、15M 全量演进与 `~150` 步策略熵坍缩（Mode Collapse）分析；
  - [generative-retriever-eval-benchmark.md](./generative-retriever-eval-benchmark.md)：核心四指标（`PM / SM` 的 `Good Rate` 与 `Good Density`）均值及下分位数红线对照。
- 离线 generator 使用 `--docids-per-query 64`（默认在 GPU 0–3 上并行），
  评分服务默认在全 8 卡 GPU 0–7 上以 `--batch-size 8192` 运行，评测客户端默认
  `--batch-size 1024`；当前批评分与下一批生成流水线并行，且支持从已完成 query 断点续跑。
- 也可通过 [good_count_router_service.py](../../examples/experimental/generative_retriever/services/good_count_router_service.py)
  将同一 query 固定路由到多个隔离单 GPU 进程。离线评测与八卡训练分时运行。

```bash
# 一键运行单机八卡 10,000-query top-64 离线评测（未指定 --step 时自动读取 latest_checkpointed_iteration.txt）
uv run --env-file .env python -m examples.experimental.generative_retriever.run_eval \
  --run-id <run_id> --step <step> --market-filter

# 或在已启动本地服务（30488 / 30587 / 30588 / 30689）时单独调用底层评测 CLI：
EVAL_ROOT="$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/<run_id>/eval/<eval_id>"

uv run python -m examples.experimental.generative_retriever.eval.good_count_eval \
  --mode baseline --docids-per-query 64 --batch-size 1024 --market-filter \
  --manifest "$EVAL_ROOT/queries.jsonl" --output "$EVAL_ROOT/baseline.jsonl" \
  --generate-url http://127.0.0.1:30587/generate \
  --score-url http://127.0.0.1:30689/score

uv run python -m examples.experimental.generative_retriever.eval.good_count_eval \
  --mode policy --docids-per-query 64 --batch-size 1024 --score-head pm --market-filter \
  --manifest "$EVAL_ROOT/queries.jsonl" \
  --baseline-results "$EVAL_ROOT/baseline.jsonl" \
  --output "$EVAL_ROOT/policy.jsonl" \
  --summary-output "$EVAL_ROOT/summary.json" \
  --generate-url http://127.0.0.1:30588/generate \
  --score-url http://127.0.0.1:30689/score
```
