# Deepseek v3.1

## 模型特点

decoder-only Transformer，纯稀疏 MoE：

- 总参数量 **671B**，每个 token 只激活 **37B**（约 5.5%）；
- **61 层**，隐藏维度 **7168**；
- 两层核心设计均为 DeepSeek 自有技术：
  1. **MLA**（Multi-head Latent Attention，多头潜在注意力）——压缩 KV 缓存；
  2. **DeepSeekMoE**——共享专家 + 大量细粒度路由专家，配合**无辅助损失的负载均衡**；
- 另有 **MTP**（Multi-Token Prediction）模块作为训练目标，推理时可复用做投机解码；
- 原生 **FP8** 权重发行，训练前向/反向均使用 FP8（E4M3 混合精度）。

## 关键超参数

| 维度 | 数值 |
|---|---|
| 总参数 / 激活参数 | 671B / 37B |
| 层数 | 61 |
| 隐藏维度 | 7168 |
| 注意力头数 / head_dim | 128 / 128 |
| `q_lora_rank` | 1536 |
| `kv_lora_rank` | 512 |
| `qk_nope_head_dim` | 128 |
| `qk_rope_head_dim` | 64 |
| `v_head_dim` | 128 |
| 路由专家 / 共享专家 | 256 / 1 |
| 每 token 选专家 | top-8 |
| 专家中间维度 / 共享专家中间维度 | 2048 / 3072 |
| 分组数 `n_group` | 8 |
| 路由算法 | noaux_tc（无辅助损失 + bias 均衡） |
| MTP 层数 | 1 |
| 词表 / 上下文 | ~129K / 163840（128K） |
| 发行精度 | 原生 FP8（E4M3） |

## 整体类结构

DeepSeek-V3.1 在 vLLM 里走的是**原生 vLLM 模型类**（不是 transformers 类），从注册入口到最底层 kernel 是一条链：

```text
DeepseekV3ForCausalLM                              ← 注册入口 (deepseek_v2.py, 空子类)
└─ DeepseekV2ForCausalLM(nn.Module, SupportsPP,
     DeepseekV2MixtureOfExperts, SupportsLoRA,
     SupportsEagle, SupportsEagle3)                       
   ├─ self.model = DeepseekV2Model                       
   │   ├─ embed_tokens = VocabParallelEmbedding(129280, 7168)
   │   ├─ layers = 61 × DeepseekV2DecoderLayer           
   │   │    每层:
   │   │    ├─ input_layernorm  = RMSNorm(7168)
   │   │    ├─ self_attn = DeepseekV2MLAAttention           ← MLA!
   │   │    │     ├─ Q 低秩:   q_a_proj → q_a_layernorm → q_b_proj
   │   │    │     ├─ KV 低秩:  kv_a_proj_with_mqa → kv_a_layernorm → kv_b_proj
   │   │    │     └─ attn = MLAAttention 层 → mla/ 后端 kernel
   │   │    ├─ post_attention_layernorm = RMSNorm(7168)
   │   │    └─ mlp
   │   │         ├─ is_moe_layer → DeepseekV2MoE          
   │   │         │     ├─ gate（路由器，含 e_score_correction_bias）
   │   │         │     ├─ shared_experts = 1 × DeepseekV2MLP
   │   │         │     └─ experts = FusedMoE(256 个专家, top-8)
   │   │         └─ （非 MoE 层）→ DeepseekV2MLP（dense）
   │   └─ norm = RMSNorm(7168)
   ├─ lm_head = ParallelLMHead(129280)                      （仅 PP 末段）
   ├─ logits_processor = LogitsProcessor(vocab_size)
   └─ set_moe_parameters()：收集全部 MoE 层，复用 mixin 方法
```

关键点解读：

1. **`DeepseekV3ForCausalLM` 是个空子类（`pass`）**—— 存在的意义只是注册表做架构名映射：`"DeepseekV3ForCausalLM" → deepseek_v2.DeepseekV3ForCausalLM`。真正决定"V3.1 长什么样"的是 **config 内容 + vLLM 开关**，不是继承树：
   - `model_type="deepseek_v3"`、MLA 维度非 0 → 注意力选 `DeepseekV2MLAAttention`；
   - `first_k_dense_replace=0`、`moe_layer_freq=1` → **61 层全为 MoE 层**；
   - 若 `use_mla` 关闭，则回退到普通 `DeepseekV2Attention`（显式算完整 K/V 的通用路径）；
2. **主干是 `DeepseekV2Model`**——，V2/V3/V3.1/R1 共用同一个模型骨架类：embed → 61 层（`make_layers`，支持 PP 分段）→ 末层 norm，并处理共享专家融合、EP 冗余专家等；
3. **每层 = 双 RMSNorm + MLA 注意力 + MoE/MLP**（`DeepseekV2DecoderLayer`）；
4. **mixin 接口**：`SupportsPP`（流水线并行）、`SupportsLoRA`、`SupportsEagle`（投机解码），以及 `DeepseekV2MixtureOfExperts`提供 `set_moe_parameters`/`extract_moe_parameters` 等 MoE 元数据工具；
5. **MTP 不在这条继承链上**：投机解码走注册名 `EagleDeepSeekMTPModel` → `deepseek_eagle.py` 的 `EagleDeepseekV3ForCausalLM`，套在 DeepSeek-V3 主干外做多 token 草稿。

## MLA

