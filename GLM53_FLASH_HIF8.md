# GLM-5.3-Flash 在 Ascend 950 上的 W4A4C8 适配与验收

两个仓库使用同名本地分支 `codex/glm53-flash-w4a4c8-hif8`。SGLang 基于 upstream/main 的 `0d07f7bc31`，sgl-kernel-npu 基于 origin/main 的 `9e3d998c`。已在 Ascend 950DT 和 CANN 9.2.0 上通过三个算子数值测试。TP8 单机混部开启 NEXTN 后，服务已完成图捕获，curl 请求 `2+2` 返回 `4`。任务精度另以完整评测结果为准。

## 适配范围

- 权重与激活沿用 ModelSlim 按层分发的 W4A4 逻辑，包括现有的 `W4A4_MXFP4` Linear 和 MoE。保留权重中声明的混合精度和 BF16 层。W4A4 MXFP4 MoE 设置正的 `swiglu_limit` 时，拆开第一阶段矩阵乘与激活，复用 `NPUSwigluWithLimit` 裁剪 gate 和 up，随后由下投影对浮点激活做 MXFP4 动态量化。KDA 和卷积状态不使用 HiF8。
- 仅在 Ascend 950 的 KPool DSA 上显式启用 `--kv-cache-dtype hif8`。要求 BF16 计算、512 维 latent、RoPE 维度 0。首版关闭 PCP、DCP、稀疏 KV offload、FIA NZ 和自定义 INT8 indexer。
- 检查每个 DSA 层的 `self_attn.quant_type` 为 `QK_HIF8_PER_TENSOR`，并加载 `self_attn.fa_q.scale`、`self_attn.fa_k.scale`。允许单值或所有元素完全相同的向量，各 TP rank 使用同一标量。缺失、非正、非有限或非均匀 scale 均报错。实测权重有 12 组 Q/K 标定，含第 45 层 MTP。
- Q 完成吸收投影、K 完成归一化后，用 BF16 倒数 scale 量化。KV 以 uint8 保存 HiFloat8 原始字节，每层每 token 512 字节。算子接收原始 FP32 descale。KPool 索引缓存独立使用 E4M3 和 FP32 scale。
- 新增 `sgl_kernel_npu.operators.attention.quant_sparse_flash_mla` 和配套的 `quant_sparse_flash_mla_metadata`，两个入口均固定 `quant_mode=1`。沿用已有注册机制和按当前可用核数计算 metadata 长度的逻辑。保留原有 `kv_quant_sparse_flash_attention`、DSV4 及 GPU 执行路径。
- 沿用 KPool 的逻辑 token 索引和物理页表。每层单独排序，负数放末尾，避免改写共享 TopK。GLM 没有可学习的 sink，使用极小 FP32 logit 消除虚拟 token 对 softmax 的影响。用单 key 输出等于对应 latent 的测试验证这一点。

## Metadata 生命周期与 MTP

1. Eager 下每次 forward 创建独立的状态。首个 DSA 层根据 Q 累计长度、KV 长度和有效 TopK 数生成分核信息。同一 forward 内，KPool 满池数量和因果尾部决定每行有效数，后续层即使选择不同 token 也可以复用。几何形状变化或回到起始层时重新生成。此复用依赖每层相同的有效数，若以后启用按层动态剪枝，需要重新计算。
2. ACL Graph 按后端和捕获 batch 桶预分配 plan、Q 偏移、实际 Q 长度、TopK 长度和 sinks。将生成算子和 plan 写入一起录入图。回放只复用地址，每次都依据当次输入重算内容。TND 偏移覆盖物理行，`seqused_q` 表示实际行数，补齐行的 TopK 长度与输出置零。
3. NEXTN 的 target verify 和 draft extend v2 每请求有 N 个物理 Q，draft decode 每步一个。复用已有 KPool 的有效 KV 长度计算。target、draft 各步和图桶独立持有状态。草稿模型默认跟随主模型，BF16 投影也可单独加载 FA scale。若 MTP 层没有 HiF8 标定，在下方命令追加 `--speculative-draft-kv-cache-dtype bf16`，保留主模型的 C8 和 MTP。

## 上机准备

**首要适配和验收环境为 CANN 9.2.0 + Ascend 950PR/950DT（arch 3510）。** 9.3 仅保留兼容配置。[CANN 9.2.0 发布说明](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/softwareinst/releasenote/9.2.0/release-notes_en.md) 已列出两项算子。[9.2 接口文档](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_quant_sparse_flash_mla.md) 说明了 HiFloat8 per-tensor 和分页稀疏输入。本次真机验证用已有 wheel 的独立副本加载分支 Python 入口。该 wheel 缺少两项算子，走 9.2.0 SDK 自带的配套实现，metadata 长度为 1024。以下整包重编路径仍需单独验收。

本分支将两项算子从同一份 ops-transformer 源码（`525196cfc19a1592d307bb8e8822f67085aafac5`）打包。主算子需要 AI Core，metadata 需要 AICPU，请使用包含 HCC 交叉编译器的完整开发工具包。文档中的 metadata 示例长度为 1024，锁定源码按有效核数对齐到 1024 的倍数。不要把系统安装的算子与 wheel 内部的 metadata 混用。

使用匹配的 Linux、PyTorch 和 torch_npu。下面的 `--cann-version` 只用于离线查看构建计划。正式构建读取实际激活的 SDK，先检查版本，避免误用指向其他版本的默认路径。

在 sgl-kernel-npu 分支根目录执行

```bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 setup.py --arch-version 3510 --plan --cann-version 9.2.0 --third-party ops_transformer
python3 -m pytest -q tests/python/sgl_kernel_npu/test_quant_sparse_flash_mla_cpu.py
python3 - <<'PY'
import sys
sys.path.insert(0, "python/sgl_kernel_npu")
from build_tools.third_party import detect_cann_version, resolve_plan
sdk = detect_cann_version()
if sdk != "9.2.0":
    raise SystemExit(f"Expected CANN 9.2.0, found {sdk}. Source the 9.2.0 set_env.sh first.")
pair = {"quant_sparse_flash_mla", "quant_sparse_flash_mla_metadata"}
if not any(pair <= set(item["ops"]) and item["has_aicpu"] and item["python_bindings"]
           for item in resolve_plan(sdk, "3510") if item["name"] == "sgl_ops_transformer"):
    raise SystemExit("Missing HiF8 operator pair in the 9.2.0 arch35 profile")
print("CANN 9.2.0 arch35 HiF8 build plan OK")
PY
python3 setup.py --arch-version 3510
python3 -m pip install --force-reinstall --no-deps output/sgl_kernel_npu-*.whl
python3 -m pytest -q -rs tests/python/operators/attention/test_quant_sparse_flash_mla.py
```

三个数值用例都应执行通过，覆盖单 token、4 token 验证和 64 行物理页配合非对齐 TopK 尾部。若出现 skip，先检查设备类型、torch_npu 和 wheel。再进入 SGLang 分支根目录，在已经安装 SGLang Ascend 依赖的环境中设置已授权的本地权重目录 `MODEL_PATH`。

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
unset TORCH_TRANSFER_TO_NPU  # Let SGLang initialize torch_npu after device discovery.
export ASCEND_USE_FIA=1 HCCL_BUFFSIZE=256
export TORCHINDUCTOR_NPU_BACKEND=ascendc
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False

python3 -m pytest -q test/registered/unit/npu/attention/test_npu_hif8_sparse_mla.py

base=(--model-path "$MODEL_PATH" --quantization modelslim --attention-backend ascend
      --dtype bfloat16 --reasoning-parser glm45
      --device npu --tp-size 8 --trust-remote-code --mem-fraction-static 0.83
      --chunked-prefill-size 8192 --max-prefill-tokens 8192 --page-size 64
      --max-running-requests 16 --mamba-track-interval 512
      --host 127.0.0.1 --port 8810)
mtp=(--speculative-draft-model-path "$MODEL_PATH" --speculative-algorithm NEXTN
     --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
python3 -m sglang.launch_server "${base[@]}" --kv-cache-dtype hif8 "${mtp[@]}"
```

## 功能与精度验收顺序

每次只启动一个服务，沿用上面的 base 和 mtp 数组。端到端精度需要实测，CPU 测试仅覆盖控制流、缓存字节和参考数学，不能模拟 HiFloat8 舍入。

1. 使用同一 W4A4 权重，先去掉 mtp 数组，分别以 `--kv-cache-dtype bf16 --disable-cuda-graph` 和 `--kv-cache-dtype hif8 --disable-cuda-graph` 启动，固定输入 token 和 temperature=0。对比同一前缀的逐 token logprob、平均负对数似然与任务集分数。BF16 基线的 KPool indexer 也可能与 HiF8 路径不同，定位偏差时再固定 TopK 比较单层输出。
2. 用 1 token、跨页、KPool 尾部、长于 TopK 和超过 8192 token 的分块输入，检查没有 NaN、Inf、错页、乱码或重复。交替使用批量 1、2、7、8 和不同前缀长度，覆盖前缀命中与图补齐。
3. 开启 ACL Graph 后重放同一组请求，比较 HiF8 eager 与图模式输出。通过 profiler 检查同一 forward 同一结构只运行一次 metadata，跨 batch 重新执行。
4. 开启上述 NEXTN，验证 target verify、draft decode、draft extend v2。检查有效接受长度、输出及任务得分，与未启用 MTP 的同一 HiF8 主模型比较。若出现首个明显偏差，依次检查 scale 方向、TopK 逻辑位置、物理页表、有效长度、sink 和 draft 层号。

可在另一个终端发送基础请求

```bash
curl -fsS http://127.0.0.1:8810/generate -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16},"return_logprob":true,"logprob_start_len":0}'
```
