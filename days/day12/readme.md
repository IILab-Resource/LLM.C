# 第 12 天 · 一次完整的前向传播

> **一句话目标**：今天**不讲新零件**。前面 6 天所有零件都齐了，今天要搞清楚的是**顺序**——
> `float* forward(Transformer*, int token, int pos)` 这一个函数里，
> 每一步在解决什么问题、为什么**必须**是这个顺序。
> 要能用真实权重跑出 `Once upon a time, there was`、用 `-r 0` 拆掉残差看它退化、
> 用 OpenMP 实测 3 倍加速。


**★ 本天验收（能默写就算过关）**：

```text
  ① forward 的 13 步流程图
  ② RunState 的 13 个字段（其中 k/v 是 cache 内部指针，不能 free）
  ③ 每层 5 步投影 × 6 层 + 最后 1 步 = 31 次（matmul() 实际被调 43 次）
  ④ 一次 forward ≈ 15,187,968 次乘加 ≈ 3.04e7 FLOPs
  ⑤ KV cache = 3,538,944 字节 ≈ 3.38 MB（占 RunState 总内存的 96.1%）
```

---

## 一、为什么要学这个 

今天按五步走：**① 是什么 → ② 为什么需要 → ③ 为什么是这种形式 → ④ 用 C 手写 → ⑤ 在整体流程里的位置**。
今天最特别的地方是：**①②③④ 涉及的零件前六天全都写过一遍了**。
所以今天真正要回答的是一个新问题——

> **为什么是**这个**顺序，而不是别的顺序？**

### 1.1 ★ 今天必须能当场回答的三个问题

先把这三问摆在最前面。上课第一件事就是随机抽人回答，答不上来不许往下走。

---

**① 为什么 `RMSNorm` 放在注意力**之前**？**

> 因为不归一化的话，数值会**指数级爆炸**。

```text
  两个 288 维向量做点积，每项 ~0.1，累加 288 项  →  每层放大约 1.7 倍
      6 层：  1.7^6  ≈ 24 倍
      32 层： 1.7^32 ≈ 2.4e7 倍

  而 post-norm（归一化放在残差**之后**）结构里，每层的输入量级随深度指数增长，
  子模块里的 softmax / exp 立刻饱和。原论文堆到 22 层就到极限了。
  pre-norm 让子模块永远看到 RMS=1 的输入，而残差主干 x 保留原始量级——
  当前模型已经稳定到 405 层。
```

---

**② 为什么残差连接必须在每个子模块**之后**？**

> 它是**梯度高速公路**。关掉它（`-r 0`），输出**不是乱码**，
> 而是**退化成复读机**——因为 6 层算的东西全被丢弃了。

```text
  关掉残差后：x 在整个 6 层循环里一次都没被改过
      → 最后送进 wcls 的那个 x 永远等于「第一个 prompt token 的嵌入向量」
      → logits 每一步都相同 → 每一步都抽到同一个 token
      → 实测输出："Once upon a time could could"
```

这比"输出乱码"说明的问题**更精确**：6 层的信息全丢了，
模型退化成了一张"输入第一个词 → 永远输出同一个词"的查找表。

数学上（`x_out = x_in + f(x_in)`）：

```text
  dL/dx_in = dL/dx_out * (1 + f'(x_in))
                       ↑
                 这个 1 就是直达通路，和层数无关，永不衰减

  没有残差时：dL/dx_in = dL/dx_out * f'(x_in)     每层只保留 90% 的梯度
      32 层 → 0.034     只剩 3.4%
```

---

**③ 为什么最后的 288 → 32000 那一步独占 60.7% 的算力？**

> 因为它是**整个模型里最大的那一个矩阵**：`288 × 32000 = 9,216,000` 个权重，
> **比 6 层 Transformer 主体加起来还多**。

```text
      步骤                     乘加次数/层        6 层合计
      ----------------------   --------------   -------------
      ② wq/wk/wv/wo             各 82944        各 497664   （4 个矩阵）
      ⑧⑩ w1/w3/w2               各 221184       各 1327104  （3 个矩阵）
      ----------------------   --------------   -------------
      6 层 Transformer 主体                          5971968
      ⑬ wcls (dim→vocab)                            9216000   ← 最贵的一步
      ===========================================================================
      一次 forward 总计                             15187968

      ★ wcls 一步就占了总计算量的 60.7%！
        6 层 Transformer 加起来才占 39.3%。
```

**对优化的含义**：加速 LLM 推理，**最后那个词表投影才是最大的单点**。
这就是"词表裁剪"（只算 32000 里的常用 3200 个）能带来接近 10 倍加速的原因。
**优化永远要打在占比最大的那一块上。**

---

### 1.2 ① 是什么：一个 token 到 32000 个分数，中间经过什么

```text
  一个 token（比如 471）
    │
    ▼ 查表：token id → 288 个数字
   x = [0.1, -0.3, 0.8, ... ]            ← Day 8 切出来的那张 (32000, 288) 的表
    │
    ▼ ══════════ 第 1 层 ══════════════════ 第 6 层 ══════════
    │
    │  ① RMSNorm      x → xb            为什么放在最前面？数值稳定
    │  ② 三个矩阵乘    xb → q / k / v     为什么必须是三个？三种角色不同
    │  ③ RoPE         旋转 q 和 k         为什么只旋 q 和 k，不旋 v
    │  ④ 注意力       q·k→softmax→·v      让这个词看到其他词
    │  ⑤ 矩阵乘       → wo 输出           把 6 个头拼回 288 维再投影
    │  ⑥ 残差连接     x += (④⑤的结果)     为什么必须把注意力"叠"回去
    │
    │  ⑦ RMSNorm      x → xb            第二次归一化，喂给前馈网络
    │  ⑧ 两个矩阵乘    xb → hb / hb2      升维 288 → 768
    │  ⑨ SwiGLU       hb = silu(hb)·hb2  门控，真正的"思考"
    │  ⑩ 矩阵乘       → 降维 768 → 288
    │  ⑪ 残差连接     x += (⑧⑨⑩的结果)   第二次残差
    │                                                          │
    ▼                                                          │
   x  被 6 层反复加工后的最终状态 ◄─────────────────────────────┘
    │
    ▼ RMSNorm 最后一次归一化
    ▼ 一次矩阵乘：288 维 → 32000 维（词表大小）
  logits[32000]  ← 32000 个候选词各得一个分数
```

**每一步都要能回答四个问题**：读哪个权重？写哪个缓冲区？改变量是多少？
这一步防住了什么问题？（这四个问题就是今天的课堂练习。）

### 1.3 ② 为什么需要：前面 11 天全是零件，今天才第一次通电

```text
  Day 8   给你 12 个指针（权重）
  Day 9   给你 32000 个词和它们的 id
  Day 10  给你 4 个数学零件
  Day 11  给你注意力的全部细节
                              ↓
  Day 12  把它们接成一个「输入 token，输出 32000 个分数」的黑盒
```

### 1.4 ③ 为什么是这个顺序：三句话

```text
  ① 归一化在子模块【之前】      —— 让子模块永远看到 RMS=1 的输入
  ② 残差在子模块【之后】        —— 让梯度有一条永不衰减的直达通路
  ③ RoPE 在打分【之前】         —— 位置信息是通过 q·k 传递的，打分之后就来不及了
```

### 1.5 ④ 用 C 手写：一个函数，13 步

```c
  float *forward(Transformer *transformer, int token, int pos)

  · 手写 RunState（13 个字段）与 malloc_run_state / free_run_state
  · 独立写出全部 13 步
  · 用 -d <int> 分级调试（0 关 / 1 关键节点 / 2 每层 / 3 每层每头）
  · 用 -r 0 关掉残差连接
  · 用 OpenMP 并行化 matmul 和多头注意力
```

### 1.6 ⑤ 在整体流程里的位置

```text
  提示词 ──► Day 9 encode ──► token 序列
                                    │
                                    ▼
        ┌───────────────────────────────────────────┐
        │  ★ 今天：Day 12 —— forward()               │
        │  这是 Day 14 那个"会写故事的东西"          │
        │  唯一的发动机                            │
        └───────────────────────────────────────────┘
                                    │
                                    ▼   32000 个 logits
        ┌───────────────────────────────────────────┐
        │  Day 13：采样 → 一个 token                  │
        │  Day 14：循环 + 解码 + 打印 → 一段故事      │
        └───────────────────────────────────────────┘
```

---
## 二、必备知识速查

### 2.1 forward 的 13 步（背下来）

```text
      token ──► [Embedding 查表] ──► x(dim)
         │
         └─► for l in 0..5  (每一层)  ─────────────────────────────
               │  ① rms_att_weight : x → xb        (注意力前归一化)
               │  ② 三个 matmul    : xb → q / k / v
               │  ③ RoPE           : 旋转 q 和 k
               │  ④ 多头注意力     : q·k → softmax → ·v → xb
               │  ⑤ wo matmul      : xb → xb2
               │  ⑥ 残差连接       : x += xb2
               │  ⑦ rms_ffn_weight : x → xb        (FFN 前归一化)
               │  ⑧ w1/w3 matmul   : xb → hb / hb2
               │  ⑨ SwiGLU         : hb = silu(hb)·hb2
               │  ⑩ w2 matmul      : hb → xb
               │  ⑪ 残差连接       : x += xb
         │                                                          │
         └─► [rms_final_weight] ──► x ──► [wcls matmul] ──► logits(32000)

         ◄─ 每一步都回答：读哪个权重？写哪个缓冲区？改变量是多少？
```

### 2.2 13 步速查表

| 步 | 读 | 写 | 乘加次数（stories15M） |
|---|---|---|---|
| 0 Embedding | `token_embedding_table[token*dim ...]` | `s->x` | memcpy 1152 字节 |
| ① rms_att | `rms_att_weight + l*dim`, `s->x` | `s->xb` | 2×288 |
| ② q/k/v | `wq + l*dim*dim`, `wk/wv + l*dim*kv_dim`, `s->xb` | `s->q`, `s->k`, `s->v` | 248,832 |
| ③ RoPE | `s->q`, `s->k` | `s->q`, `s->k` | 144 次旋转 |
| ④ 多头注意力 | `s->q + h*48`, `key_cache`, `value_cache` | `s->att + h*seq_len`, `s->xb + h*48` | `n_heads*(pos+1)*48*2` |
| ⑤ wo | `wo + l*dim*dim`, `s->xb` | `s->xb2` | 82,944 |
| ⑥ 残差 | `s->xb2` | `s->x` | 288 次加法 |
| ⑦ rms_ffn | `rms_ffn_weight + l*dim`, `s->x` | `s->xb` | 2×288 |
| ⑧ w1/w3 | `w1/w3 + l*dim*hidden_dim`, `s->xb` | `s->hb`, `s->hb2` | 442,368 |
| ⑨ SwiGLU | `s->hb`, `s->hb2` | `s->hb` | 768 次 expf |
| ⑩ w2 | `w2 + l*dim*hidden_dim`, `s->hb` | `s->xb` | 221,184 |
| ⑪ 残差 | `s->xb` | `s->x` | 288 次加法 |
| 12 最终 rms | `rms_final_weight`, `s->x` | `s->x`（**原地**） | 2×288 |
| 13 wcls | `wcls`, `s->x` | `s->logits` | **9,216,000** |

### 2.3 RunState 的 13 个字段

```text
  A 类：滚动缓冲区（每次 forward 覆盖，写完就扔）
      ① x        (dim,) = (288,)         残差主干（信息高速公路）
      ② xb       (dim,) = (288,)         分支工作区，被注意力覆盖
      ③ xb2      (dim,) = (288,)         避免 wo matmul 的别名问题
      ④ hb       (hidden_dim,) = (768,)  FFN 隐藏 A（SwiGLU 的门）
      ⑤ hb2      (hidden_dim,) = (768,)  FFN 隐藏 B（SwiGLU 的内容）
      ⑥ q        (dim,) = (288,)         查询
      ⑦ k        0 字节  ★ 指向 key_cache 内部，不能 free
      ⑧ v        0 字节  ★ 指向 value_cache 内部，不能 free
      ⑨ att      (n_heads, seq_len) = (6, 256)   每头只用前 pos+1
      ⑩ logits   (vocab_size,) = (32000,)  ★ forward 的返回值

  B 类：持久缓存（跨 forward 累积，推理加速的关键）
      ⑪ key_cache    (n_layers, seq_len, kv_dim) = (6, 256, 288)   1.69 MB
      ⑫ value_cache  (n_layers, seq_len, kv_dim) = (6, 256, 288)   1.69 MB
```

**★ 内存账本**：

```text
  滚动缓冲区合计     144,896 字节  (141.5 KB)
  KV cache 合计   3,538,944 字节  (3.38 MB)
  RunState 总计   3,683,840 字节  (3.51 MB)

  ★ KV cache 占 96.1%，其他 12 个加起来才 3.9%。
    7B 模型（seq=4096, kv_dim=1024）上：KV cache 1.00 GB，其他 0.77 MB
    KV cache 是其他部分的 1332 倍！
```

### 2.4 三个派生量

```text
  head_size = dim / n_heads                = 288/6 = 48
  kv_dim    = dim * n_kv_heads / n_heads   = 288*6/6 = 288
  kv_mul    = n_heads / n_kv_heads         = 6/6 = 1     ← GQA 没生效
```

### 2.5 残差连接的两个公式

```text
  前向：  x_out = x_in + f(x_in)      累加（+=）
  反向：  dL/dx_in = dL/dx_out * (1 + f'(x_in))
                                 ↑
                           这个 1 就是「梯度高速公路」

  如果是覆盖：x_out = f(x_in)
  反向：  dL/dx_in = dL/dx_out * f'(x_in)      没有那个 1
```

### 2.6 OpenMP 的两个关键点

```c
  /* 只能并外层 i（输出维度），因为它没有循环携带依赖 */
  int i;
  #pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
      float val = 0.0f;
      for (int j = 0; j < n; j++) val += w[i*n + j] * x[j];
      xout[i] = val;
  }
```

| 循环 | 能否并行 | 原因 |
|---|---|---|
| 外层 `i`（输出维） | **能** | `xout[i]` 只依赖 `w` 的第 `i` 行和整个 `x`，彼此无关 |
| 内层 `j`（输入维） | 能但**不该** | 累加器 `val` 是循环携带依赖（需 `reduction`），但每次迭代只有 1 乘 1 加，线程调度开销远大于收益 |

### 2.7 命令行参数

```text
  ./day12                                   默认：加载 stories15M，跑 "Once upon a time"
  ./day12 data/stories15M.bin "Lily ran" -n 5      换个提示词
  ./day12 data/stories15M.bin "Once upon a time" -d 3   每层每头的注意力权重
  ./day12 data/stories15M.bin "Once upon a time" -r 0    关掉残差
  ./day12 data/stories15M.bin "Once upon a time" -z data/tokenizer.bin

  -n <int>   forward 多少个 token（默认 3）
  -d <int>   调试详细度 0/1/2/3（默认 1）
  -r <int>   残差开关 1=正常 0=关闭（默认 1）
  -z <path>  分词器路径
```

---

## 三、核心概念详解

### 3.1 步骤 0：Embedding 查表

```c
  float *content_row = w->token_embedding_table + (size_t)token * dim;
  memcpy(x, content_row, (size_t)dim * sizeof(float));
```

**★ 为什么必须 `memcpy` 而不是"让 `x` 指向那一行"**？两个原因：

1. `mmap` 出来的内存是 `PROT_READ`（只读），直接往里写会 `SIGSEGV`。
2. 第 ⑥⑪ 步的 `x[i] += xb2[i]` 会往 `x` 里写，`x` 必须是可写的私有内存。

这 1152 字节的拷贝在整个 `forward` 里微不足道（占比 < 0.01%）。

### 3.2 步骤 ①~⑦：注意力子模块与 pre-norm 结构

**为什么一层有两次 `rmsnorm`**：一次在注意力前（①），一次在 FFN 前（⑦）。这叫 **pre-norm** 结构——归一化在子模块**之前**。

```text
  post-norm（2017 年 Transformer 原论文）：
      x_{l+1} = LN(x_l + F(x_l))
                        ↑ 归一化在残差之后

  pre-norm（现在所有 LLM 都用）：
      x_{l+1} = x_l + F(LN(x_l))
                        ↑ 归一化在子模块之前
```

**★ 为什么现在全都用 pre-norm**：`post-norm` 里归一化在残差累加**之后**，所以每一层的输入量级随深度指数增长，`F` 里的 `softmax`/`exp` 立刻饱和。原论文堆到 22 层就到极限了。`pre-norm` 让 `F` 永远看到 `RMS=1` 的输入，而残差主干 `x` 一直保留原始量级——当前模型已经稳定到 405 层（Llama-3.1 405B）。

**全模型 `rmsnorm` 共 13 次**：6 层 × 2 + 最后 1 = 13。

### 3.3 步骤 ②：三个投影与"写入即缓存"

```c
  int loff = (int)(l * (unsigned long long)p->seq_len * (unsigned long long)kv_dim);
  s->k = s->key_cache + loff + (size_t)pos * kv_dim;
  s->v = s->value_cache + loff + (size_t)pos * kv_dim;

  matmul(s->q, s->xb, w->wq + l * dim * dim,     dim, dim);
  matmul(s->k, s->xb, w->wk + l * dim * kv_dim,  dim, kv_dim);
  matmul(s->v, s->xb, w->wv + l * dim * kv_dim,  dim, kv_dim);
```

**★ 全篇最优雅的写法**：`matmul` 的输出指针就是 cache 里的那个位置，**写入即缓存**，不需要"算完再拷一份"这个额外步骤。

**★ 循环变量为什么用 `unsigned long long l`**：下面的 `loff = l * seq_len * kv_dim` 如果用 `int`，在 110B 模型上会溢出（`40 * 4096 * 4096` 虽然还行，但更大的模型就危险了）。`int` 溢出是**未定义行为**，gcc 可能直接优化掉整段代码。

**★ `+ l*dim*dim` 这样的偏移**：`wq` 是 `(n_layers, dim, dim)` 的三维数组拍平，第 `l` 层的起点就是 `l*dim*dim`。同一个模式在所有权重上都成立（Day 8 讲过）。

### 3.4 步骤 ③：RoPE 为什么要逐个头调用

```c
  for (int h = 0; h < p->n_heads; h++) {
      rope(s->q + h * head_size, head_size, pos, 1);   /* is_q = 1 */
  }
  for (int h = 0; h < p->n_kv_heads; h++) {
      rope(s->k + h * head_size, head_size, pos, 0);   /* is_q = 0 */
  }
```

**★ 为什么不能一次对整个 288 维调用**：RoPE 里的 `head_dim = i % head_size`，每个头内部要从 0 重新编号。如果一次调用，`i` 会一路数到 286，头 0 的尾维（第 46 维）和头 1 的头维（第 0 维）会被当成**同一个二元组**去旋转。

**★ 必须在打分之前旋完**：位置信息是通过 `q·k` 传递的。打分之后再旋就来不及了。

**★ 绝不旋 `v`**：`v` 不参与打分，把位置信息泄漏到输出内容里是错误的归纳偏置。

### 3.5 步骤 ④：多头注意力的三重循环

```c
  for (int t = 0; t <= pos; t++) {
      float *k = s->key_cache + loff + (size_t)t * kv_dim
                     + (h / kv_mul) * head_size;    // ★ 不能用 s->k（它指向 pos）
      float score = 0.0f;
      for (int i = 0; i < head_size; i++) score += q[i] * k[i];
      score /= sqrtf((float)head_size);
      att[t] = score;
  }
  softmax(att, pos + 1);          // ★ 长度是 pos+1，不是 seq_len
  float *xb = s->xb + h * head_size;
  memset(xb, 0, (size_t)head_size * sizeof(float));   // ★ 必须清零
  for (int t = 0; t <= pos; t++) {
      float *v = s->value_cache + loff + (size_t)t * kv_dim
                       + (h / kv_mul) * head_size;
      float a = att[t];
      for (int i = 0; i < head_size; i++) xb[i] += a * v[i];
  }
```

**三个必踩的坑**（详见第七节）：

| 坑 | 写错的样子 | 后果 |
|---|---|---|
| 1 | `(kv_mul / h) * head_size` | `h=0` 时 `SIGFPE`；`h>kv_mul` 时 GQA 静默失效 |
| 2 | `softmax(att, seq_len)` | 混入上次 forward 的脏数据，权重全错，**不崩溃** |
| 3 | 漏掉 `memset` | `+=` 累加了脏数据，输出整体偏移 |

### 3.6 步骤 ⑤：`xb2` 为什么必须单独开一块

```c
  matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);
  //      ^^^^   ^^^^      ↑ 输入
  //      输出          输入
```

**别名问题**：`s->xb` 是这次 `matmul` 的**输入**。如果让 `wo` 的输出也写进 `s->xb`，就成了"原地矩阵乘法"：

```c
  /* ✗ 危险：xout 和 x 是同一个指针 */
  matmul(s->xb, s->xb, w->wo, dim, dim);

  /* 朴素 matmul 的内层循环会读到已经被改掉的 s->xb[j] */
  for (int j = 0; j < n; j++) val += w[i*n + j] * x[j];
  /*                                        ↑ x[j] 可能已经是第 i-1 行算出来的值 */
```

很多 BLAS 库能优化这种写法（把整行读进寄存器/临时缓冲再写），但我们的朴素 `matmul` 不行。**这就是 `RunState` 里要单独开一个 `xb2` 的唯一原因。**

### 3.7 步骤 ⑥⑪：残差连接——梯度高速公路

**前向**：

```c
  for (int i = 0; i < dim; i++) {
      x[i] += s->xb2[i];      // ★ 累加，不是覆盖
  }
```

**6 层的主干演化**（Demo 的类比）：

```text
  有残差：  x = 嵌入
            x = x + 注意力输出   <- 主干一直在，只加东西
            x = x + FFN 输出
            ...
            x = x + FFN 输出
            → 6 层之后 x 里同时有：原始 token 信息 + 6 层的注意力 + 6 层的 FFN

  无残差：  x = 嵌入
            x = 注意力输出       <- 主干被整个换掉！
            x = FFN 输出
            ...
            → 6 层之后 x 只剩第 6 层的 FFN 输出，前面 5 层全蒸发
```

**反向传播的推导**（设 `x_out = x_in + f(x_in)`）：

```text
  dL/dx_in = dL/dx_out * d(x_in + f(x_in))/dx_in
           = dL/dx_out * (1 + f'(x_in))
                      ↑
                这个 1 就是直达通路，**和层数无关，永不衰减**
```

**梯度衰减的数值**（每层反向只保留 90% 的梯度）：

| 层数 | 梯度大小 | 说明 |
|---|---|---|
| 1 | 0.900000 | |
| 2 | 0.810000 | |
| 4 | 0.656100 | |
| **6** | **0.531441** | stories15M 的层数 |
| 10 | 0.348678 | |
| 22 | 0.098477 | 2017 年 Transformer 原论文的极限 |
| **32** | **0.034337** | Llama-2 7B 的层数，只剩 3.4% |

**★ 加上残差直达通路后，梯度是 1.0，一行都不衰减。** 2015 年 ResNet 提出残差连接、2017 年 Transformer 采用它，本质上都在解决同一个问题：**深层网络的梯度够不到底层**。

### 3.8 步骤 ⑧⑨⑩：FFN 与 SwiGLU

```c
  matmul(s->hb,  s->xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
  matmul(s->hb2, s->xb, w->w3 + l * dim * hidden_dim, dim, hidden_dim);

  for (int i = 0; i < hidden_dim; i++) {
      float val = s->hb[i];
      val *= (1.0f / (1.0f + expf(-val)));   // silu(x) = x·σ(x)
      val *= s->hb2[i];                        // 门控
      s->hb[i] = val;
  }

  matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);
```

对应 PyTorch 的 `self.w2(F.silu(self.w1(x)) * self.w3(x))`。

**★ 三个必须想清楚的地方**：

**① `w1`/`w3`/`w2` 的形状怎么记**

```text
  matmul(xout, x, w, n, d) 里 w 的形状是 (d, n) = (输出维, 输入维)
  所以只看 matmul 的最后两个参数就能定形状：

      w1: matmul(hb,  xb, w1, n=dim=288,        d=hidden_dim=768)
          → w1 形状 (768, 288)，行宽 288
      w3: matmul(hb2, xb, w3, n=dim=288,        d=hidden_dim=768)
          → w3 形状 (768, 288)，行宽 288     ★ 和 w1 完全一样
      w2: matmul(xb,  hb, w2, n=hidden_dim=768, d=dim=288)
          → w2 形状 (288, 768)，行宽 768     ★ 和上面两个不一样

  记忆口诀：升维的矩阵 (w1/w3) 读 dim 写 hidden_dim，
            降维的矩阵 (w2)   读 hidden_dim 写 dim
```

**★ 注意**：`w1` 和 `w3` 的元素个数完全一样（`dim*hidden_dim`），所以 Day 8 的 `ptr += ...` 推进量也一样，**写错顺序也不报错**；但形状语义不同，交换 `w1`/`w3` 会让模型输出完全乱掉且不崩溃。

**② `silu` 只作用在 `w1(x)` 上**

```c
  /* ✓ 正确 */
  val  = s->hb[i];                        // w1(x)
  val *= 1.0f / (1.0f + expf(-val));      // silu
  val *= s->hb2[i];                       // 门控

  /* ✗ 错误写法 1：silu 作用在乘积上 */
  val = s->hb[i] * s->hb2[i];
  val *= 1.0f / (1.0f + expf(-val));

  /* ✗ 错误写法 2：两边都过 silu */
  s->hb[i]  = silu(s->hb[i]);
  s->hb2[i] = silu(s->hb2[i]);
```

**语义**：`w1` 决定"门开多大（含方向）"，`w3` 决定"通过什么内容"。

**③ 这是全 `forward` 唯一有 `expf` 的非 matmul 步骤**

`expf` 比一次乘加贵 10~20 倍，所以 FFN 的实际耗时比"442,368 次乘加"看起来要长。

**★ 参数量视角**：`w1 + w2 + w3 = 6 × 288 × 768 × 3 = 3,981,312` 个 float，占整个模型的 **26%**。是仅次于嵌入表（60.6%）的第二大块。

### 3.9 步骤 12：最终 rmsnorm（原地操作）

```c
  rmsnorm(x, x, w->rms_final_weight, dim);
  //       ^  ^     x 和 o 是同一个指针！
```

**★ 为什么原地是安全的**：`rmsnorm` 分两趟——第一趟只用 `x` 算完 `ss`，第二趟才逐元素写 `o[j]`，而 `o[j] = weight[j] * (ss * x[j])` 读的是**同一个下标**的 `x[j]`。每个元素只依赖自己，不会互相污染。

**★ 但"RMS = 1"这句话有前提**：`rmsnorm` 的公式是 `o[j] = weight[j] * (ss * x[j])`，`weight[j]` 是**可学习的缩放系数**。只有 `weight` 全是 1 时 RMS 才正好是 1。实测 `stories15M` 上最终 RMS 是 **7.1** 左右（`weight` 被训练调大了）。

### 3.10 步骤 13：`wcls` 与权重共享

```c
  matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
  //                                          ^ 32000
```

`wcls` 的形状是 `(288, 32000)`，**288 × 32000 = 9,216,000 次乘加，是整次 `forward` 最贵的一步**（占总计算量的 60.7%）。

**★ 权重共享**：`stories15M` 的 `vocab_size` 存的是 `+32000`（正数），所以 `wcls` 就是 `token_embedding_table` 的**同一个地址**：

```c
  w->wcls = shared_weights ? w->token_embedding_table : ptr;
  //                ↑ vocab_size > 0 时为 1，省下 36MB 磁盘
```

### 3.11 `malloc_run_state`：为什么用 `calloc`

```c
  /* 用 calloc 而不是 malloc，让 valgrind 也能满意 */
  s->x   = calloc((size_t)p->dim, sizeof(float));
  ...
  s->key_cache = calloc((size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim, sizeof(float));
  //                                                                          ^^^^^ ^^^^^ ^^^^^
  //                                                ★ 必须写成 (size_t) 强制转换
```

**三个理由**（按重要性排）：

1. **避免读到脏数据**：`s->att` 有 `6×256 = 1536` 个 float，但每轮只用前 `pos+1` 个。`malloc` 不清零的话，位置 `pos+1..255` 里是**上一次 forward 的权重**。调试时你会看到诡异的数字，而且极难联想到"是脏数据"。
2. **valgrind 友好**：`calloc` 把"我打算当 0 用"的意图写进代码，而且内核给的是**已经清零的页**（大块内存天然是 0），几乎不花时间。
3. **让"忘了初始化"型 bug 可见**：调试时看到 0（明显不对）比看到随机数（很难猜）好定位。

**★ `calloc` 的致命陷阱**：`calloc(n, size)` 里如果 `n*size` 溢出，会返回 `NULL` **并**报错；而 `malloc` 溢出则返回一个指向"小块内存"的指针——直接堆溢出。所以**永远不要自己写 `nmemb * size` 让 `calloc` 算**，要写就把乘积先算出来（用 `(size_t)` 显式转换）。

### 3.12 `s->k` / `s->v`：全篇最特殊的两个字段

```c
  /* malloc_run_state 里： */
  s->q = calloc((size_t)p->dim, sizeof(float));
  s->k = ...   ← 没有这一行！
  s->v = ...   ← 也没有！

  /* forward 里： */
  s->k = s->key_cache + loff + (size_t)pos * kv_dim;
  s->v = s->value_cache + loff + (size_t)pos * kv_dim;

  /* free_run_state 里： */
  free(s->q);
  free(s->k);   ← 也没有这一行！！
  free(s->v);   ← 也没有！！
```

**三个必须记住的后果**：

1. `malloc_run_state` **没有**给 `k`/`v` 分配内存——它们的所有权属于 `key_cache`/`value_cache`。
2. `free_run_state` **绝对不能** `free(s->k)`：free 一个 cache 内部指针是**未定义行为**，glibc 会检测到并 `abort`：
   ```text
   free(): invalid pointer
   Aborted (core dumped)
   ```
3. 如果真的给它们也 `calloc` 一块，`forward` 每次都会**覆盖这个指针**，那块 `calloc` 出来的内存立刻变成**内存泄漏**（没人再持有指针，也没人 `free`，valgrind 报 `definitely lost`）。

**★ 判断标准**：一个字段是不是"拥有内存"，看它的值是不是 `malloc`/`calloc` 返回的。`s->k` 是 `key_cache + 某个偏移`，它是"借用"。

### 3.13 OpenMP：只能并外层

```c
  int i;
  #ifdef _OPENMP
      #pragma omp parallel for private(i)
  #endif
  for (i = 0; i < d; i++) {
      float val = 0.0f;
      for (int j = 0; j < n; j++) val += w[i * n + j] * x[j];
      xout[i] = val;
  }
```

**★ 三个必须用 `#ifdef _OPENMP` 包起来的理由**：

1. 没有 `-fopenmp` 时 `_OPENMP` 宏未定义，`#pragma omp ...` 会被 GCC 当成**未知 pragma 忽略**（只警告）。教学代码必须做到"零警告"（风格规范第一节的验收标准）。
2. 我们还想在运行时打印"当前未启用 OpenMP，请用 `-fopenmp` 重新编译"的提示。
3. 保证**不加 `-fopenmp` 也能编译运行**——这是硬性要求。

**★ 哪些循环加了 OpenMP**：

| 函数 | 并行化？ | 原因 |
|---|---|---|
| `matmul` | **是** | `d = 288` 或 `32000`，内层 288 次乘加，任务粒度足够大，占 90%+ 运行时间 |
| 多头注意力 | **是** | `n_heads = 6` 个独立任务，勉强够（8 线程时有 2 个闲着） |
| `rmsnorm` | 否 | 循环只有 288 次（约 300 纳秒），barrier 开销在微秒级 |
| `softmax` | 否 | 同上 |
| `RoPE` | 否 | 循环 24 次 |
| `SwiGLU` | 否 | 循环 768 次，但**内含 `expf`**（贵 10~20 倍），任务粒度更不均匀 |

**★ 这是"OpenMP 不是万能药"的第一个具体例子**：并行化的收益必须大于同步成本，否则是负优化。

### 3.14 实测加速比

**实测（4 次运行的范围，机器有 20 个逻辑核）**：

| 线程数 | 总耗时 (ms) | 每步 (ms) | tok/s | 加速比 |
|---|---|---|---|---|
| 1 | 47.7 ~ 58.5 | 9.55 ~ 11.70 | 85.5 ~ 104.7 | 1.00x |
| 2 | 26.7 ~ 30.6 | 5.33 ~ 6.12 | 163.5 ~ 187.5 | **1.67 ~ 2.13x** |
| 4 | 17.7 ~ 21.1 | 3.54 ~ 4.23 | 237.7 ~ 282.4 | **2.31 ~ 3.30x** |
| 8 | 12.1 ~ 15.5 | 2.41 ~ 3.10 | 322.8 ~ 414.3 | **3.08 ~ 4.85x** |

**串行版（不带 `-fopenmp`）**：

```text
  串行：68.453 ms / 5 步 = 13.6906 ms/步 = 73.0 tok/s
```

**★ 怎么读这张表**：

- 加速比**明显小于**线程数（4 线程只有 ~2.5x，8 线程只有 ~3.9x），原因有三：① `matmul` 的内层循环是**访存受限**不是计算受限，多线程同时抢内存带宽；② 每个线程有独立的 L1/L2 cache，多线程让 cache 命中率下降；③ 每轮有 `barrier` 同步开销。
- **收益递减**：1→2 拿到 ~1.9x，2→4 只拿到 ~1.4x，4→8 更少。**前两次加速总是最好的。**
- **Amdahl 定律**：加速比上限 = `1 / (串行部分占比 + 并行部分占比/核数)`。我们的"串行部分"就是 `rmsnorm`/`softmax`/`RoPE`/`SwiGLU` 这些没并行的小循环，它们占比不大但把上限压住了。

**★ 怎么判断"是不是超订了"**（看加速比而不是线程数）：

```text
  加速比 < 线程数      正常（同步开销 + 内存带宽争抢）
  加速比 > 线程数      说明吃到了超线程的收益（物理核 < 逻辑核）
  加速比明显小于上一次  已经过载，该停
```

**★ 注意**：本机有 20 个逻辑核，所以 8 线程仍在加速区间内。**在 4 核机器上跑同样的程序，8 线程那一行会明显比 4 线程慢**——这就是为什么教学程序不应该把"某次实测的加速比"写死，必须让学员自己跑、自己看。

**★ 计时的三条纪律**（Day 12 的实验设计要点）：

1. 用 `clock_gettime(CLOCK_MONOTONIC)`（纳秒分辨率），不用 `clock()`（微秒级，测毫秒操作会得到 0）。`CLOCK_MONOTONIC` 还是**单调钟**，不受系统时间调整影响。
2. **计时器只包住 `forward` 循环**，`printf` 全部在外面。`printf` 要几十微秒，比被测代码本身还慢。
3. **先预热再正式测**。第一次跑有缺页中断、cache 冷，测出来会偏慢。测速前还要 `memset` 清空 KV cache，否则 `pos` 一直涨，注意力部分越来越慢。

---

## 四、代码精读（`day12_forward.c` 逐段讲解）

### 4.1 第 1 段：13 步全景图（本文件的核心注释）

```c
  Config            *p = &transformer->config;        /* 超参数 */
  TransformerWeights *w = &transformer->weights;      /* 权重 */
  RunState          *s = &transformer->state;         /* 工作内存 */
  float             *x = s->x;                       /* 残差主干 */
```

**把三层结构的指针"拉平"**，下面就不用写 `t->state.state` 了。5 个派生量（`dim`/`hidden_dim`/`head_size`/`kv_dim`/`kv_mul`）决定了一切循环边界。

### 4.2 第 3 段：`RunState` 的注释占 200 行

这是本文件最值得读的一段。每个字段都说明了：**shape、为什么存在、谁写它、谁读它、占多少内存**。

**★ 三个字段的注释里藏着整份代码最重要的三个"不"**：

```c
  float *k;       /* shape (kv_dim,) = (288,)   ★★★ 全场最特殊的字段 ★★★
                   *   它是**指针指向 cache 内部**，不是独立缓冲区！ */
  float *v;       /* 和 k 完全对称，同样不能 free */
  float *att;     /* 每个头**只用前 pos+1 个元素**！后面的 pos+1..seq_len-1
                   *   是上一次 forward 调用留下的**脏数据**。 */
```

### 4.3 第 6 段：`matmul` 的教学插桩

```c
  #ifdef _OPENMP
      #pragma omp parallel for private(i)
  #endif
  for (i = 0; i < d; i++) { ... }

  /* ★ 教学插桩：统计 matmul 次数与 FLOPs。
   *   这两行是 Day 12 为了"算力感"专门加的插桩，Day 14 会保留。 */
  g_matmul_calls += 1;
  g_flops += 2L * (long long)n * (long long)d;
```

**★ 为什么循环变量 `i` 提到循环外**：OpenMP 要求它对每个线程 `private`，声明在 `for` 里面在某些编译器下会产生警告。

### 4.4 第 7 段：`forward()` 的调试开关

```c
  static int g_debug = 0;      /* 0 关 / 1 关键节点 / 2 每层 / 3 每层每头 */
```

**★ 为什么用全局变量而不是参数**：`forward()` 的签名要保持 `(Transformer*, int, int)` 这个形状，
不加 `debug` 参数——而调试等级只有 `main()` 知道，所以只能通过全局变量传。
**这是"为了接口一致性牺牲一点整洁"的典型取舍。**

**分级打印的内容**：

| 等级 | 打印什么 |
|---|---|
| `>= 1` | 步骤 0 的 embedding 前 8 维、步骤 12 的最终 rmsnorm、**logits 的 top-10 及概率** |
| `>= 2` | 每层的 ①rms_att ②q/k/v ③RoPE ⑤wo ⑥残差 ⑦rms_ffn ⑧w1/w3 ⑨SwiGLU ⑩w2 ⑪残差 |
| `>= 3` | **每层每头的注意力权重热力图**（10 档字符） |

**★ 调试打印不能放在计时循环里**：`printf` 要几十微秒，一次 `forward` 只有几百微秒，会把测量结果彻底污染。`demo_openmp` 里因此在计时前 `g_debug = 0`，结束后恢复。

### 4.5 第 8 段：`print_topk` 为什么不用 `qsort`

```c
  /* 手写的 top-k：O(k*n) 扫描，不用 qsort。
   * ★ 为什么不用排序？n = 32000，k = 10。
   *   qsort 要排 32000 个元素（O(n log n) ≈ 45 万次比较，每次比较还要
   *   交换 8 字节），而我们只需要前 10 个 —— O(10 × 32000) = 32 万次
   *   简单比较，**不写内存**，实测比 qsort 快好几倍。 */
```

这就是"**top-k 不等于排序**"这个常识的第一次实践。Day 13 的 `sample_topp` 会用同样的思路。

**★ `print_topk` 会 `memcpy` 一份 `logits` 再 `softmax`**——因为 `softmax` 是原地修改的，直接改会毁掉 `forward` 刚算出来的结果。（Day 13 的 `sample()` 就**故意**原地改写，那里不需要保留原值。）

### 4.6 第 11 段：手写 argparse

```c
  int positional = 0;   /* 已读了几个位置参数 */
  for (int i = 1; i < argc; i++) {
      const char *arg = argv[i];
      char opt = (arg[0] == '-' && arg[1] != '\0') ? arg[1] : '\0';
      ...
      /* 先检查这个字母认不认识，再去找它的值。
       * ★ 顺序反了的话 `./day12 -x` 会报"参数 -x 后面缺值"，
       *   而真实原因是"根本没有 -x 这个选项"，错误信息会把人带偏。 */
      if (opt != 'n' && opt != 'd' && opt != 'r' && opt != 'z' ...) { ... }
```

三种形态都支持：`-d 3`（分开）、`-d3`（黏着）、`x.bin "hi"`（位置参数）。

**★ `val` 在同一个 `argv` 里还是在下一个**：

```c
  if (arg[2] != '\0') {
      val = &arg[2];        /* -d3 */
  } else if (i + 1 < argc) {
      val = argv[++i];      /* -d 3 */
  } else {
      printf("参数 -%c 后面缺值。\n", opt);
  }
```

### 4.7 演示 3：残差实验的 `static` 陷阱

```c
  /* ★ 数组要放在函数开头而不是块里：如果在两个块里各写一次
   *   `static float saved[32000]`，它们指的是**同一块内存**（static 变量
   *   只有一份），A 存的结果会被 B 覆盖，对比就完全失去意义。
   *   这类"两个 static 变量其实是同一个"的 bug 极难发现 ——
   *   编译通过、运行不报错、只是结果不对。 */
  static float logit_a[32000];
  static float logit_b[32000];
```

**实测对比**：

```text
  ---------------- A：带残差（正常）----------------
  最后一个 token 的 logits：NaN=0, Inf=0, RMS=9.16516, min=-12.221, max=18.360
    排名 token             logit       概率
    1      29892          18.35974   96.593070%   ","
    2      727            14.97888    3.285927%   " there"
    3      297            11.36684    0.088710%   " in"
    4      263            10.01749    0.023012%   " a"
    5      1023            7.99323    0.003040%   " two"

  ---------------- B：关掉残差（-r 0）----------------
  最后一个 token 的 logits：NaN=0, Inf=0, RMS=2.32164, min=-8.901, max=11.469
    1      2030           11.46940   16.667834%   " old"
    2      1033           11.08972   11.402150%   " could"
    3      8825           10.66258    7.438466%   " chance"
    4      4802            9.83730    3.258883%   " big"
    5      6548            9.70043    2.842006%   " grow"
```

**★ 重要说明**：在 `stories15M` 上关掉残差**不会出 NaN**（只有 6 层、`dim` 只有 288，数值上还没炸），但输出已经完全变了。7B（32 层、`dim=4096`）上关掉残差，100% 会出 NaN。所以程序用 `scan_special()` 主动检测并在下面报告：

```c
  void scan_special(const float *x, int n, int *n_nan, int *n_inf)
  {
      for (int i = 0; i < n; i++) {
          if (x[i] != x[i]) (*n_nan)++;              /* NaN != NaN 恒成立 */
          else if (x[i] > 3.0e38f || x[i] < -3.0e38f) (*n_inf)++;
      }
  }
```

**★ 为什么要主动检测**：关掉残差之后输出真的会出 NaN，而且**不崩溃**（`printf("%.6f", NaN)` 只是打印 `"nan"`）。不主动检测的话，"模型输出乱码"和"模型算出 NaN"在终端上看起来差不多，但原因完全不同。

### 4.8 演示 4 的 `-d 3` 输出样例（第 0 层，`token=931` = `"time"`，`pos=5`）

```text
  [第 0 层]
    ① rms_att 后 xb 前 8 维 = [  0.13862,  -0.70152,   0.48052,   0.02129,  -0.40969,   0.03246,   0.16849,   1.38133]
    ② q 前 8 维 = [  0.95252,   0.49994,   0.52214,   0.47340,  -0.57556,  -1.25505,  -1.48076,  -0.35625]
    ② k 前 8 维 = [  0.46180,   0.64185,   1.48521,   1.23391,  -0.82217,  -1.86656,  -0.68955,  -0.30268]
        <- 直接在 key_cache 里，offset = loff(0) + pos(5)*kv_dim(288) = 1440
    ③ RoPE 后 q 前 4 维 = [+0.74960, -0.77159]（头 0 内部，二元组被旋转）
    ④ 注意力权重（6 头 × 6 个有效位置）：
          0  1  2  3  4  5
        头0 +   ..   最关注 t=0 (0.5556, KV 头 0)
        头1 -. ...   最关注 t=0 (0.3971, KV 头 1)
        头2 *        最关注 t=0 (0.6390, KV 头 2)
        头3  -  ::   最关注 t=1 (0.3909, KV 头 3)
        头4 .  -.:   最关注 t=3 (0.3748, KV 头 4)
        头5 :: :..   最关注 t=1 (0.2163, KV 头 5)
    ⑤ wo 后 xb2 前 8 维 = [  0.03966,  -0.00881,  -0.01273,   0.01873,   0.02997,   0.03486,   0.00710,  -0.01445]
    ⑥ 残差后 x 前 8 维 = [  0.04450,  -0.03332,   0.00237,   0.01959,   0.01179,   0.03608,   0.01362,   0.02616]   (x += xb2)
    ⑦ rms_ffn 后 xb 前 8 维 = [  1.33308,  -0.95469,   0.06932,   0.58176,   0.32556,   0.99652,   0.38214,   0.72453]
    ⑧ w1 后 hb 前 6 维  = [ -0.34729,   0.15592,  -0.08527,   0.01650,  -0.52362,  -0.11276]
    ⑧ w3 后 hb2 前 6 维 = [  0.10815,   0.28828,  -0.17616,   0.18973,   0.11042,   0.60096]
    ⑨ SwiGLU 后 hb 前 6 维 = [ -0.01555,   0.02422,   0.00719,   0.00158,  -0.02151,  -0.03197]
    ⑩ w2 后 xb 前 8 维 = [  0.08111,  -0.13554,   0.01672,   0.03970,   0.03755,   0.02198,   0.00569,  -0.07180]
    ⑪ 残差后 x 前 8 维 = [  0.12560,  -0.16886,   0.01908,   0.05929,   0.04934,   0.05806,   0.01931,  -0.04564]
```

**★ 观察 1**：`s->k` 的偏移 `loff(0) + pos(5)*kv_dim(288) = 1440`——直接印出来了，这就是"写入即缓存"的证据。

**★ 观察 2**：残差累加前后的对比。步骤 ⑤ 的 `xb2` 前 8 维是 `0.0397, -0.0088, ...`，步骤 ⑥ 的 `x` 前 8 维是 `0.0445, -0.0333, ...`。差值正好是 `xb2`——因为第 0 步的 `x` 是 embedding，量级只有 0.01~0.04。

**★ 观察 3**：步骤 ⑦ 的 `rms_ffn` 输出量级是 `1.33, -0.95, ...`（RMS 约 1），而步骤 ⑥ 之后的 `x` 只有 `0.04` 量级。**归一化把量级拉大了 20 倍**——这就是"归一化让子模块看到稳定输入"的具体体现。

---
 
**验证命令**：

```bash
cd LLM.C
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o /tmp/d12 days/day12_forward.c -lm
gcc -O3 -std=c11 -fopenmp -o /tmp/d12omp days/day12_forward.c -lm

/tmp/d12 data/stories15M.bin "Once upon a time" -n 3 -d 1   # 关键节点 + top-10
/tmp/d12 data/stories15M.bin "Once upon a time" -n 2 -d 3   # 每层每头的注意力
/tmp/d12 data/stories15M.bin "Once upon a time" -n 2 -r 0   # 关残差
OMP_NUM_THREADS=4 /tmp/d12omp data/stories15M.bin "Once upon a time" -n 3
```

**关键验收数字**：

```text
  逻辑投影步骤 = 6 * 5 + 1 = 31 次
  matmul() 调用 = 6 * 7 + 1 = 43 次
  一次 forward 乘加 = 15,187,968 次，FLOPs = 3.0376e+07
  KV cache = 6*256*288*4*2 = 3,538,944 字节 = 3.38 MB
  RunState 总计 = 3,683,840 字节 = 3.51 MB（KV cache 占 96.1%）
  串行吞吐 ≈ 73 tok/s；4 线程 ≈ 240~280 tok/s（约 2.3~3.3x，随机器负载波动）
  生成结果："Once upon a time, there was"
```

**真实 top-10（最后一步，`token=was` 之前）**：

```text
    排名 token             logit       概率        原文
    --------------------------------------------------
    1      471            12.91864   98.973000%  " was"
    2      892             8.13585    0.828663%  " were"
    3      10600           6.57122    0.173327%  " lived"
    4      2462            1.85578    0.001552%  " day"
    5      2217            1.43474    0.001019%  " little"
    6      6575            1.21364    0.000817%  " sun"
    7      1472            0.92747    0.000613%  " long"
    8      1023            0.79569    0.000538%  " two"
    9      2748            0.52889    0.000412%  " had"
    10     7091            0.52126    0.000409%  " in"
  概率总和校验：1.00000000
```

**★ 注意 top-1 概率 98.97%**——模型对 `" was"` 极其确定。这解释了为什么贪心采样会复读：一旦某个局部最优形成，概率就压倒性地集中在那里。

---
 
 

##  常见错误

### 1. `free(s->k)` / `free(s->v)`（**最致命，一行就崩**）

**症状**：`free(): invalid pointer` + `Aborted (core dumped)`。

```c
  /* ✗ 灾难 */
  free(s->k);
  free(s->v);

  /* ✓ 正确 */
  free(s->key_cache);
  free(s->value_cache);
```

**检查**：`RunState` 里凡是"指针指向另一个缓冲区内部"的成员，都不能在 `free_run_state` 里出现。`s->k`/`s->v` 是仅有的两个。

### 2. 给 `s->k` / `s->v` 也 `calloc`

**症状**：程序能跑，但 valgrind 报 `definitely lost`，而且每层泄漏一次。

```c
  /* ✗ forward 每次进层都会覆盖这个指针，这块内存立刻泄漏 */
  s->k = calloc((size_t)kv_dim, sizeof(float));
  s->v = calloc((size_t)kv_dim, sizeof(float));
```

**检查**：`malloc_run_state` 里 `calloc` 的次数应该是 **10 次**（`x`/`xb`/`xb2`/`hb`/`hb2`/`q`/`key_cache`/`value_cache`/`att`/`logits`），不是 12 次。13 个字段里只有 10 块内存，因为 `k`/`v` 是"借用"cache 的指针。

### 3. `woff` matmul 输出到 `xb`（别名问题）

**症状**：不崩溃，但 `wo` 的结果完全错。

```c
  /* ✗ 危险：xb 既是输入又是输出 */
  matmul(s->xb, s->xb, w->wo + l*dim*dim, dim, dim);

  /* ✓ 正确：输出到 xb2 */
  matmul(s->xb2, s->xb, w->wo + l*dim*dim, dim, dim);
```

**检查**：数一数 `RunState` 里 `dim` 大小的缓冲区有几个（`x`/`xb`/`xb2`/`q` 四个）。少一个就说明你复用了。

### 4. `softmax(att, seq_len)`（`pos+1` 写错）

**症状**：不崩溃，权重全错，输出变乱码。

**检查**：`att` 的实际大小是 `(n_heads, seq_len)`，但只用前 `pos+1` 个。写成 `seq_len` 会混入上次 `forward` 的脏数据。

### 5. `(kv_mul / h)` 方向反了

**症状**：`h=0` 时 `SIGFPE`；`h>kv_mul` 时 GQA 静默失效。

**检查**：打印 `h=0..n_heads-1` 的完整映射表。

### 6. `calloc` 的乘法溢出

**症状**：小模型正常，110B 模型上段错误或结果全错。

```c
  /* ✗ n_layers * seq_len * kv_dim 可能在 int 里溢出 */
  s->key_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));

  /* ✓ 每个因子都强转 */
  s->key_cache = calloc((size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim, sizeof(float));
```

**★ 推算**：110B 模型 `40 层 × 131072 位置 × 4096 维 = 2.1e10`，远超 `INT_MAX`（2.1e9）。`int` 溢出是**未定义行为**，gcc 可能直接优化掉整段代码。

### 7. RoPE 一次对整个 `dim` 调用

**症状**：不崩溃，但位置编码错乱（头 0 的尾维和头 1 的头维被当成同一对旋转）。

```c
  /* ✗ */
  rope(s->q, dim, pos, 1);
  /* ✓ 逐个头 */
  for (int h = 0; h < p->n_heads; h++) rope(s->q + h*head_size, head_size, pos, 1);
```

### 8. SwiGLU 里 `silu` 作用错了对象

**症状**：结果错但不崩溃。

```c
  /* ✗ */
  val = s->hb[i] * s->hb2[i];
  val *= 1.0f / (1.0f + expf(-val));

  /* ✓ silu 只作用在 w1(x) 上 */
  val  = s->hb[i];
  val *= 1.0f / (1.0f + expf(-val));
  val *= s->hb2[i];
```

**检查**：门控的含义是"`w1` 决定多强（含方向），`w3` 决定内容"。

### 9. 调试打印放在计时循环里

**症状**：测出来的 `tok/s` 慢得离谱，加速比全部消失。

```c
  /* ✗ printf 混在计时里 */
  for (pos...) { t0 = now(); forward(t, tok, pos); t1 = now(); printf("..."); }
  /* ✓ 打印全部在外面 */
  t0 = now();
  for (pos...) forward(t, tok, pos);
  t1 = now();
```

**★ 记住**：计时器只包住被测代码。

### 10. 忘了预热

**症状**：`OMP_NUM_THREADS=1` 的基准值偏慢，导致所有加速比都虚高。

**检查**：正式计时前先跑一遍完整循环（缺页中断 + cache 冷），并且 `memset` 清空 KV cache 保证每次计算量一样。

---
 
