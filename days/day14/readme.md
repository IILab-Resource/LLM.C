# 第 14 天 · 组装成一个会写故事的东西

> **一句话目标**：把 Day 8~13 学的 41 个函数合并成**一份**能发布、能验收、能被别人读懂的 15M 大模型推理程序，并让它生成一段通顺的英文小故事。

 
---

## 一、为什么要学这个 

今天按五步走：**① 是什么 → ② 为什么需要 → ③ 为什么是这种形式 → ④ 用 C 手写 → ⑤ 在整体流程里的位置**。

**今天最特别的地方：五步里的"零件"部分全是空的——今天没有新零件。**
今天只有一件事要做：**把前 6 天的东西变成一个活的东西。**

### 1.1 ② 为什么需要：13 份程序，没有一个是"活的"

Day 8 到 Day 13，你每天面对的是一份**只做一件事**的程序：

```text
  day08_load_weights.c  →  打印权重指针，然后什么也不干
  day09_tokenizer.c     →  文本 ⇄ token，然后什么也不干
  day10_layer_parts.c   →  4 个零件各自演示，然后什么也不干
  day11_attention.c     →  打印注意力矩阵，然后什么也不干
  day12_forward.c       →  一次 forward 输出 top-10，然后什么也不干
  day13_sampler.c       →  采样实验台，然后什么也不干
                              ↓
  day14_inference.c     →  ★ 什么都干
```

学员这时候的状态是：**每一块都懂，但没有一个东西是"活的"**。
你没法回答"到底怎么把一个词变成一句话"，因为中间那段胶水从来没写过。

今天上午第一件事，就是把所有胶水写出来。写完你会发现一件事：

> **把 6 份"什么也不干"的程序拼成"什么都干"的程序，新增的代码不到 200 行。**

剩下的全是这 6 天已经写过的东西，只是第一次在同一份文件里见面。

### 1.2 ① 是什么：一句话就能说清的数据流

```text
  加载模型 → 建词表 → 建采样器 → 提示词编码成 token
     └─► 循环 { 前向传播 → 从分布里挑一个 → 还原成字符打印 }
          └─► 报 tok/s → 逐块还内存 → 打印结业清单
```

`main()` 里就是按这四行顺序写的。§3.1 会把每一个框展开成完整的数据流图。

### 1.3 ③ 为什么是这种形式：8 个分区，按"开机后干了什么"排

这个文件不按"第几天学的"排，而按**运行时用到的顺序**排成 8 个分区：

```text
  第 1 部分  声明"有哪些零件"（3 个结构体，0 行可执行代码）
  第 2 部分  让 60MB 的参数进入内存，并给每个张量起名字
  第 3 部分  五个数值积木：归一化、概率、矩阵乘、门控、旋转
  第 4 部分  一次前向传播的全部：工作内存 + 6 层循环
  第 5 部分  让计算机读懂一句英语：词表的加载、编码、解码
  第 6 部分  从概率分布里挑出一个词
  第 7 部分  把上面 6 部分串成一个循环，并逐字打印出来
  第 8 部分  开机：解析参数、决定跑哪个模式、收尾时打结业清单
```

为什么这样排？因为读一个程序最自然的顺序是"它开机后都干了什么"，
而不是"我是第几天学的"。你从上往下读，每读到一个函数，
它的依赖一定已经在上面了（`read_checkpoint` 需要 `Config`，
`forward` 需要 `RunState` 和 `rmsnorm`）。详见 §2.1。

### 1.4 ④ 用 C 手写：把胶水补上

```c
  · 8 个部分，约 2800 行
  · 逐个函数问一句"这个函数是哪一天学的？"
  · 手写命令行参数解析（有值参数 / 无值参数两种形态）
  · 6 个教学开关：-T 自检 / -w 权重统计 / -d 分级调试 /
                    -l top-k / -r 残差开关 / -u 强制 GQA
  · 结尾打印一份 checkoff 式的"结业清单"
```

### 1.5 ⑤ 在整体流程里的位置：这是 14 天的终点

```text
  Day 8   ─┐
  Day 9   ─┤
  Day 10  ─┤
  Day 11  ─┼──►  ★ Day 14：程序会自己写故事了  ◄── 结业
  Day 12  ─┤
  Day 13  ─┘
```

跑完之后屏幕上出现的那段英文，就是这 14 天的全部产出。

### 1.6  优化、改造、验收

**为什么必须测性能？**"能跑"和"跑得动"是两个完全不同的工程问题。

```text
  stories15M（15M 参数，58MB）  单线程 -O2  →   73.5 tok/s   ✓ 能用
  stories15M                    单线程 -O0  →   18.0 tok/s   ✗ 难受
  stories15M                    4 线程 -Ofast → 458.2 tok/s   ✓ 顺手
  Llama-2 7B（6.7B 参数，13GB） 单线程 -O2  →  约 0.6 tok/s   ✗ 等半年
  Llama-2 7B                    多线程 + 量化  →   30+ tok/s   ✓ 能聊天
```

从"能跑"到"能用"，差的不是一个数量级，而是**六个数量级**。
今天下午的优化 checklist 就是为这件事准备的（§3.5）。

 

---
## 二、必备知识速查

### 2.1 八个部分的整合地图

`days/day14_inference.c` 按**依赖顺序**分成 8 个部分，不是按天数排的：

| 部分 | 主题 | 来源天 | 函数（括号内为行数） | 行数 |
|---|---|---|---|---|
| 部分 | 站点（这一部分在解决什么问题） | 包含的函数（括号内为行数） | 行数 |
|---|---|---|---|
| 1 | 声明"有哪些零件"：三个结构体，0 行可执行代码 | `Config`、`TransformerWeights`、`Transformer` | 114 |
| 2 | 让 60MB 的参数进入内存，并给每个张量起名字 | `memory_map_weights`、`read_checkpoint`、`build_transformer`、`free_transformer`、`print_weight_stats` ★ | 354 |
| 3 | 五个数值积木：归一化、概率、矩阵乘、门控、旋转 | `rmsnorm`、`softmax`、`matmul`、`silu`、`rope` | 208 |
| 4 | 一次前向传播的全部：工作内存 + 6 层循环 | `RunState`、`malloc_run_state`、`free_run_state`、`attention_entropy` ★、`forward` | 476 |
| 5 | 让计算机读懂一句英语：词表的加载、编码、解码 | `Tokenizer`、`build_tokenizer`、`free_tokenizer`、`compare_tokens`、`str_lookup`、`encode`、`decode`、`safe_printf`、`self_test_tokenizer` ★ | 503 |
| 6 | 从概率分布里挑出一个词 | `ProbIndex`、`Sampler`、`sample_argmax`、`random_u32`、`random_f32`、`sample_mult`、`sample_topp`、`sample_topk` ★、`build_sampler`、`free_sampler`、`sample` | 342 |
| 7 | 把上面 6 部分串成一个循环，并逐字打印出来 | `time_in_ms`、`read_stdin`、`generate`、`chat` | 279 |
| 8 | 开机：解析参数、决定跑哪个模式、收尾时打结业清单 | `usage`、`main` + 结业清单 | 375 |
| — | 文件头（学习目标 + 分区地图） | — | 119 |
| | **合计** | **41 个函数，8 个教学新增** | **2794** |

★ = Day 14 结业改造点新增的函数。

> **★ 为什么按"站点"排，而不是按"学习顺序"排？**
>
> 读一个程序最自然的顺序是**"它开机后都干了什么"**，不是"我是第几天学的"。
> 所以这 8 个部分按**运行时用到的顺序**排：
>
> ```text
>   main() 的四行，对应第 2 / 5 / 6 / 7 部分
>
>   build_transformer(path)          →  第 2 部分（+ 第 1 部分声明的 Config）
>   build_tokenizer(path, vocab)     →  第 5 部分
>   build_sampler(vocab, T, p, seed) →  第 6 部分
>   generate(t, tk, s, prompt, steps)→  第 7 部分
>                                        └─► 循环体里调第 4 部分的 forward()
>                                             ├─► 第 6 部分的 sample()
>                                             └─► 第 5 部分的 decode()
>                                                （数值运算全在第 3 部分）
>   free_xxx()                       →  第 2 / 5 / 6 部分
> ```
>
> 你从上往下读，每读到一个函数，它的依赖一定已经在上面了。
> 等程序跑起来了，再回头对照 Day 8~13 的讲义，每一段都会突然变得眼熟。

### 2.2 关键常量（今天必须能默写）

```
stories15M.bin = 60,816,028 字节
  ├─ Config   = 7 个 int = 28 字节
  └─ 权重     = 15,204,000 个 float × 4 字节 = 60,816,000 字节
       ├─ 有效模型参数 = 15,191,712 个 float（占 99.92%）
       │    └─ 其中 token_embedding_table = 32000 × 288 = 9,216,000（占 60.6%）
       │    └─ wcls 与它同址（权重共享），不额外占空间
       └─ 废弃的 RoPE 遗留区 = 2 × 256 × 48 / 2 = 12,288 个 float = 49,152 字节

超参数：dim=288  hidden_dim=768  n_layers=6  n_heads=6  n_kv_heads=6
        vocab_size=32000  seq_len=256
派生：  head_size=48   kv_dim=288   kv_mul=1

KV cache = 6 × 256 × 288 × 4 字节 × 2 = 3,538,944 字节 ≈ 3.4 MB
每次 forward = 6 层 × 7 次 matmul + 1 次分类 = 43 次 matmul
               = 15,187,968 MACs ≈ 30.38 MFLOPs
```

### 2.3 命令行速查（`-h` 的精简版）

```bash
# ★ 结业验收（一定要背下来）
./day14 data/stories15M.bin -z data/tokenizer.bin \
      -i "Once upon a time" -n 100 -t 1.0 -p 0.9

# 基础参数
-t <float>  温度        [0,+inf)  默认 1.0。0 = 贪心（会复读）
-p <float>  top-p 阈值   [0,1]     默认 0.9。0 或 1 = 关闭
-s <int>    随机种子               默认 time(NULL)
-n <int>    生成步数               默认 256。0 或 > seq_len 时取 seq_len
-i <string> 提示词
-z <string> 分词器路径             默认 data/tokenizer.bin
-m <string> 模式 generate|chat     默认 generate
-y <string> chat 的 system prompt

# Day 14 新增（结业改造点）
-d <0..3>   调试详细度：0=关 1=关键节点 2=每层 3=每层每头
-l <int>    top-k 采样，0 = 关闭
-w          打印 12 个权重张量的 mean/std/min/max
-r <0|1>    残差连接开关，默认 1
-u <int>    覆盖 n_kv_heads，强制触发 GQA
-T          分词器自检（等价 --selftest）
-h          帮助

# 编译
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day14 days/day14_inference.c -lm
gcc -O3 -std=c11 -fopenmp -Wall -Wextra -o day14 days/day14_inference.c -lm
OMP_NUM_THREADS=4 ./day14 ...
```

### 2.4 术语（沿用全课统一表）

| 中文 | 符号 | 本文件里的位置 |
|---|---|---|
| 嵌入表 | `token_embedding_table` | 第 1 部分 |
| 偏移量游标 | `ptr += n` | 第 2 部分 `memory_map_weights` |
| 键值缓存 | `key_cache` / `value_cache` | 第 4 部分 |
| 多查询分组 | GQA，`kv_mul` | 第 4 部分 `forward` |
| 旋转位置编码 | RoPE，`rope()` | 第 3 部分 |
| 残差连接 | `x[i] += branch[i]` | 第 4 部分 |
| 核采样 | `sample_topp` | 第 6 部分 |
| 权重统计 | `print_weight_stats` | 第 2 部分 |
| 注意力熵 | `attention_entropy` | 第 4 部分 |

---

## 三、核心概念详解

### 3.1 完整数据流图：从 `main` 到输出一句话

```
$ ./day14 data/stories15M.bin -z data/tokenizer.bin -i "Once upon a time" -n 100
     │
     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  argv 解析（手写 argparse，第 8 部分）                                     │
│    -t 1.0  -p 0.9  -s 42  -n 100  -i "Once upon a time"                   │
│    校验：rng_seed==0 → time(NULL)；temperature<0 → 0；topp 越界 → 0.9     │
└───────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  ①  build_transformer(path)                    第 2 部分                    │
│      ├─ read_checkpoint()                                                  │
│      │    ├─ fopen + fread(config, 28B)      → dim=288 L=6 H=6 ...         │
│      │    ├─ fseek(END) + ftell              → file_size = 60,816,028      │
│      │    ├─ fclose                           （关的是 FILE*，不是 fd）      │
│      │    ├─ open(path, O_RDONLY)             → fd = 3                     │
│      │    ├─ mmap(60.8MB, PROT_READ, MAP_PRIVATE) → data                  │
│      │    └─ memory_map_weights(data+7)  ★ 游标 ptr 从头走到尾             │
│      │         token_embedding_table ← ptr; ptr += 32000×288               │
│      │         rms_att_weight        ← ptr; ptr += 6×288                  │
│      │         wq / wk / wv / wo     ← ptr; ptr += 6×288×288 （各一次）   │
│      │         rms_ffn_weight        ← ptr; ptr += 6×288                  │
│      │         w1 / w2 / w3         ← ptr; ptr += 6×288×768 （各一次）    │
│      │         rms_final_weight      ← ptr; ptr += 288                    │
│      │         ptr += 256×48/2 ×2         ← 跳过废弃的 RoPE 遗留区        │
│      │         wcls = token_embedding_table ← 共享，不占空间              │
│      └─ malloc_run_state()                   第 4 部分                    │
│           x xb xb2 (288) / hb hb2 (768) / q (288) / att (6×256)           │
│           logits (32000) / key_cache value_cache (6×256×288)               │
└───────────────────────────────────────────────────────────────────────────┘
     │                                    ← 此刻内存里躺着 60MB 只读权重 + 3.4MB 缓冲区
     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  ②  build_tokenizer(path, vocab_size=32000)         第 5 部分             │
│      fopen + fread(max_token_length=27)                                    │
│      循环 32000 次： fread(score) fread(len) fread(bytes) → 各自 malloc    │
│      sorted_vocab 先留空（懒加载，第一次 encode 时才 malloc + qsort）      │
└───────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  ③  build_sampler(vocab_size, T, topp, seed)         第 6 部分             │
│      probindex = malloc(32000 × 8) = 256 KB                                │
│      rng_state = seed（0 → time(NULL)，因为 xorshift 全零状态是死点）      │
│      topk = 0（默认关闭，用 -l 打开）                                      │
└───────────────────────────────────────────────────────────────────────────┘
     │
     ▼  如果带了 -w，在这里先打印 12 个张量的 mean/std/min/max，然后继续
┌───────────────────────────────────────────────────────────────────────────┐
│  ④  generate(t, tk, s, prompt, steps=100)            第 7 部分             │
│      encode(prompt, bos=1, eos=0) → prompt_tokens = [1,278,1722,3186]（4个）│
│      start = 0                                          ← 计时器还没启动   │
│      while (pos < 100):                                 ★ 主循环 ★        │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │  a) forward(t, token, pos)                         第 4 部分         │ │
│  │       ① memcpy(x, embedding_table + token×288, 1152B)                │ │
│  │       for l in 0..5:                                                   │ │
│  │         ② rmsnorm(xb, x, rms_att_weight+l×288, 288)                   │ │
│  │         ③④⑤ matmul: q = wq·xb / k = wk·xb / v = wv·xb              │ │
│  │            （k、v 直接写进 key_cache / value_cache 的第 pos 格）        │ │
│  │         ⑥ rope(q, 6头) + rope(k, 6头)                                 │ │
│  │         ⑦ for h in 0..5:  att[h][0..pos] = softmax(q_h·k_h/√48)       │ │
│  │                           xb_h = Σ_t att[t]·v_h[t]                     │ │
│  │         ⑧ matmul(xb2, xb, wo)      ⑨ x += xb2   ← 残差 1              │ │
│  │         ⑩ rmsnorm(xb, x, rms_ffn_weight+l×288)                       │ │
│  │         ⑪⑫ matmul: hb=w1·xb, hb2=w3·xb                                │ │
│  │         ⑬ hb = silu(hb) ⊙ hb2            （SwiGLU 门控）             │ │
│  │         ⑭ matmul(xb, hb, w2)            ⑮ x += xb   ← 残差 2        │ │
│  │       ⑯ rmsnorm(x, x, rms_final_weight, 288)                          │ │
│  │       ⑰ matmul(logits, x, wcls, 288, 32000)                           │ │
│  │       （43 次 matmul，约 30.38 MFLOPs）                                 │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│  b) if (pos < 3)  next = prompt_tokens[pos+1]   ← 前 3 步在"喂提示词"    │
│     else          next = sample(s, logits)     ← 第 6 部分               │
│                    logits /= 1.0  →  softmax → coin = random_f32(state)   │
│                    if (topk>0)  sample_topk    ← -l 改造点 ①              │
│                    else if (0<p<1) sample_topp  ← 默认路径                │
│                    else         sample_mult                                │
│  c) pos++                                                                │
│  d) if (next == 1) break                    ← BOS 分隔序列，提前停        │
│  e) decode + safe_printf  →  stdout + fflush（流式逐字输出）              │
│  f) if (start == 0) start = time_in_ms()     ← ★ 计时器在这一步才启动   │
│                                                                             │
│  循环结束：printf("\n")，报告 (pos-1)/(end-start)×1000 = tok/s             │
└───────────────────────────────────────────────────────────────────────────┘
     │    chat 模式走 chat()：同样的 a~f，但外面多一层 user_turn 轮次管理，
     │    并且用 [INST] <<SYS>>...<</SYS>> 模板渲染提示
     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│  ⑤  资源回收（第 8 部分，顺序：逆序释放）                                  │
│      free_sampler(&sampler)      → free(probindex)                        │
│      free_tokenizer(&tk)         → 32000 次 free + 3 次 free              │
│      free_transformer(&t)        → munmap(data, 60,816,028)               │
│                                    close(fd)                              │
│                                    free_run_state → 11 次 free            │
└───────────────────────────────────────────────────────────────────────────┘
     │
     ▼
★ 结业清单：模型✓ 分词器✓ 前向✓ 采样✓ 生成✓ + tok/s + 参数量 + matmul 次数
```

**一句话总结这张图**：

> `main` 只做三件事——**把 60MB 权重映射进来、把 32000 条词表读进来、把采样策略打包**，
> 然后进入一个 `while` 循环，循环体里只有一句话：
> **forward → sample → decode → print**，重复 100 次。

### 3.2 资源生命周期：为什么回收顺序不能乱

```
 时刻      谁持有什么                        谁负责还
 ─────────────────────────────────────────────────────────────────────
 build_transformer
   ├─ FILE*  (fopen 出来的)      → fclose，在 read_checkpoint 里当场就关
   ├─ fd    (open 出来的)        → close，在 free_transformer 里
   ├─ data  (mmap 出来的 58MB)   → munmap，在 free_transformer 里
   └─ RunState 的 11 块堆内存   → free_run_state，在 free_transformer 里

 build_tokenizer
   ├─ vocab[32000] 个 char*      → 32000 次 free
   ├─ vocab_scores (128KB)       → 1 次 free
   └─ sorted_vocab (256KB)       → 1 次 free（只在 encode 之后才非 NULL）

 build_sampler
   └─ probindex (256KB)          → 1 次 free

 generate / chat
   └─ prompt_tokens              → 1 次 free（函数内部）
```

三个大块（transformer / tokenizer / sampler）**互相不引用**：

```
     Transformer ──┐
                   ├──  谁也不引用谁
     Tokenizer   ──┤
                   ├──  所以理论上释放顺序任意
     Sampler     ──┘
```

那为什么还要"逆序释放"？因为**将来你会加依赖**。
比如你想让 Sampler 记下"这是哪个模型的采样器"，就会多一条 `sampler → transformer` 的边。
逆序释放（后建的先拆）在这种情况下才是安全的。养成习惯不需要理由。

> **两个最常见的泄漏**（课程里 Day 4 用 valgrind 抓过）：
> ① `free(t->k)` —— `k` 是指向 `key_cache` 中间的指针，
>    对 calloc 块的**中间位置** free，glibc 直接 `abort: free(): invalid pointer`。
> ② `munmap(t->data, 别的长度)` —— 长度必须和 mmap 时**一字不差**，否则是未定义行为。
>
> `free_transformer` 里我们还把 `t->data = NULL`、`t->fd = -1`，
> 这样 double free 会被 `if (t->data != NULL)` 挡住。

### 3.3 ★ 结业感言：14 天，你造出了一个会写故事的东西

```text
  从 Day 1 的第一个 int main(void)
       到今天这个能读懂英文、预测下一个词、
          并且把预测一个字一个字写出来的程序，

  全部是你这 14 天一行一行敲出来的。
```

回头看一眼这 14 天：

```text
  Day 1   你学会了 gcc 的四步，知道 .c 是怎么变成可执行文件的
  Day 2   你知道为什么必须有"一串数字"这个东西
  Day 3   你知道 900 行的程序一定拆得开
  Day 4   你知道怎么让函数修改它外面的数据
  Day 5   你亲手读出了模型文件头的 7 个 int
  Day 6   你知道神经元只会做加权求和
  Day 7   你自己推出了"一层神经元就是一个矩阵"
  Day 8   你把 60MB 裸字节变成了 12 个有名字的矩阵
  Day 9   你写了一个 BPE 分词器，数字一位不差
  Day 10  你知道一层里除了注意力还需要什么
  Day 11  你让词与词互相看见了
  Day 12  你知道了一次前向传播的顺序为什么必须是这个顺序
  Day 13  你把 32000 个分数变成了一个字
  Day 14  你把所有零件串成了一个会写故事的东西   ← 今天
```

**今天下午剩下的时间，不是用来学新东西的。**
它用来回答一个问题："我接下来能做什么？"

#### 接下来你可以做很多事，每一件你现在都有能力做

```text
  · 换一个更大的模型
      模型文件结构完全一样，改文件名就行。
      Config 里 7 个 int 全变了，memory_map_weights 的所有偏移自动跟着变——
      一个数字都不用改。这正是整合版最大的回报。

  · 改一种采样策略
      top-k 已经在 -l 里实现了。
      还有 repetition penalty（最近 window 个 token 减分）、
      beam search（保留多条候选句）、min_length（禁止过早 EOS）
      ——练习题 3/4/5 已经把接口给你留好了。

  · 把它写成一个可以反复调用的库
      把 generate 拆成 API：load_model / encode / forward / sample / decode
      各自独立成函数，state 由调用方持有。
      然后你就能把它当成一个玩具组件，塞进任何你自己的程序里。

  · 去读 7B 的模型文件
      只是 seq_len 和 dim 变大，代码一行都不用改。
      （当然 CPU 上会慢到约 0.6 tok/s——那是内存带宽的问题，不是代码的问题。）

  · 甚至从头训练一个自己的模型
      需要 PyTorch，但前向传播的每一步你都已经懂了。
      反向传播就是"把 forward 的每一步反过来求导"，
      而残差连接为什么必须在子模块之后，你已经能从头讲出来了。
```

> **★ 这五条为什么你现在真的能做到？**
> 因为它们用的全是前 13 天教过的东西，没有一条需要新知识。
> 换句话说：**这门课不是"入门第一课"，它是真的能带你走完一段路的。**
### 3.4 一次 forward 的 43 次矩阵乘（自己数，不要背）

课程计划 Day 12 那一节写的是"每层 5 次 matmul + 1 次输出，共 `6×5+1 = 31` 次"。
**这个数字是错的**，请以代码为准：

```
每层（7 次）：
  ① wq  (288, 288)   Q 投影
  ② wk  (288, 288)   K 投影
  ③ wv  (288, 288)   V 投影
  ④ wo  (288, 288)   多头输出投影
  ⑤ w1  (768, 288)   FFN 升维（门）
  ⑥ w3  (768, 288)   FFN 升维（内容）
  ⑦ w2  (288, 768)   FFN 降维
  小计 MACs = 4×288² + 3×288×768 = 331,776 + 663,552 = 995,328

层外（1 次）：
  ⑧ wcls (32000, 288)  分类器
  = 9,216,000 MACs

合计 = 6 × 995,328 + 9,216,000 = 15,187,968 MACs
      × 2 FLOPs = 30.38 MFLOPs / token
```

> **为什么课程计划会写错？** 因为它在写"形状是 dim×dim 的 matmul"时，
> 数成了 4 个（wq/wo + 忘了 wk/wv），或者把 FFN 三个算成了 1 个。
> **★ 亲手数一遍的价值就在这里**——你数了一遍，发现连课程计划上的数字都是错的。
>
> 这也提醒我们：**任何"流程图上的数字"都要自己动手数一遍。**

### 3.5 性能优化 checklist（今天下午 1.5 小时）

先跑基线，再逐项加：

```bash
# 基线（-O2 单线程）
gcc -O2 -std=c11 -o bench days/day14_inference.c -lm
./bench data/stories15M.bin -z data/tokenizer.bin -i Once -n 300 -s 42
```

#### （1）编译优化等级

| 优化等级 | 实测 tok/s | 相对 -O0 | 说明 |
|---|---|---|---|
| `-O0` | **18.0** | 1.0× | 不优化。教学调试用，能看清每一步汇编 |
| `-O2` | **73.5** | 4.1× | 日常开发默认。循环展开、向量化、寄存器分配 |
| `-O3` | **87.8** | 4.9× | 在 -O2 上再开循环展开 / 更激进的向量化 |
| `-Ofast` | **147.5** | 8.2× | = `-O3 -ffast-math`。允许改变浮点语义、假设无 NaN/Inf |
| `-O3 -march=native` | **87.6** | 4.9× | 让 gcc 用你这颗 CPU 的 AVX/AVX2。实测**本模型没有收益** |
| `-O3 -ffast-math` | **147.1** | 8.2× | 与 `-Ofast` 等价（`-Ofast` = `-O3 -ffast-math -fallow-store-data-races`） |

> **★ 关于 `-Ofast` 的实测结论（本机，固定种子 `-s 42`）**：
> `-O2 / -O3 / -Ofast / -march=native` 四种编译下，
> `-n 60` 的输出**逐字节完全相同**（md5 相同）。
> 原因是 `matmul` 的内层循环只有 288 次累加，没有长链，
> gcc 的重关联优化没有改变结果。
> **但这不是保证**：`matmul` 的 `d` 变成 4096（7B 模型）时累加链更长，
> `-Ofast` 就可能改变最后一个 bit 的结果。
> 所以：**用 `-Ofast` 跑 benchmark，用 `-O2` 跑验收**。

> **★ 关于 `-march=native` 为什么没收益**：
> `matmul` 内层循环是 `val += w[i*n+j] * x[j]`，这是一个**点积**，
> gcc 能自动向量化成 `fmadd`（FMA），前提是 CPU 支持 FMA。
> `-march=native` 做的事是"允许用 AVX-512 寄存器"，
> 但循环的瓶颈不是寄存器宽度，是**内存带宽**——
> 一次 `matmul(768, 288)` 要读 288×768×4 = 884KB 权重，
> 远超 L2（一级缓存通常 1~2MB，但共享 L3 也就几 MB）。
> 带宽打满之后，再快的指令也用不上。
>
> **结论：`-march=native` 优化的是"算得多快"，而大模型的瓶颈是"权重搬多快"。**

#### （2）OpenMP 多线程

编译要加 `-fopenmp`，运行用 `OMP_NUM_THREADS` 控制线程数：

```bash
gcc -O3 -std=c11 -fopenmp -o bench days/day14_inference.c -lm
OMP_NUM_THREADS=4 ./bench data/stories15M.bin -z data/tokenizer.bin -i Once -n 300
```

| 线程数 | 实测 tok/s（`-O3`） | 相对单线程 | 相对加速 |
|---|---|---|---|
| 1 | **87.8** | 1.00× | 1.00× |
| 2 | **162.0** | 1.85× | 0.92× |
| 4 | **276.0** | 3.14× | 0.79× |
| 8 | **329.0** | 3.75× | 0.47× |
| 16 | **137.0** | 1.56× | 0.10× ✗ 倒退 |

- `-O3 -fopenmp` + 4 线程 + `-Ofast`：**458.2 tok/s**（本机最高）

> **★ 三条必须记住的结论**
> ① **线程数超过 4 之后收益急剧衰减**，8 线程只有 3.75 倍。
>    原因：模型的 58MB 权重在 4 个核上已经能把内存带宽吃满。
> ② **线程数太多反而更慢**（16 线程 = 1.56 倍，20 线程 = 0.54 倍）。
>    原因：每个线程都要 `matmul` 自己的输出行，
>    但它们要读的 `w` 是**同一块共享内存**——线程越多，同一块 cache line
>    被越多次请求，缓存颠簸（cache thrashing）越严重。
> ③ **输出对线程数不敏感**：我们实测 `OMP_NUM_THREADS=1/2/4/8` 下，
>    `-n 100 -s 42` 的故事正文 **md5 完全相同**。
>    因为 `matmul` 是按**输出维度 d** 分工的，每个线程算自己那些行的完整点积，
>    **没有跨线程的浮点归约**，所以结果逐位相同。
>    这也是为什么"多线程不破坏可复现性"——这一点 OpenMP 和手写 pthread 都成立。

#### （3）循环变量 `private`（最容易写错的一行）

```c
int i;
#pragma omp parallel for private(i)      /* ★ 必须 private */
for (i = 0; i < d; i++) {
    float val = 0.0f;
    for (int j = 0; j < n; j++) val += w[i * n + j] * x[j];
    xout[i] = val;
}
```

> **★ 漏掉 `private(i)` 会发生什么？**
> OpenMP 默认把循环变量当 **shared**：所有线程共用同一个 `i`。
> 于是线程 0 把 `i` 改成 500 时，线程 1 也看到 500——
> 结果不是"算错几个数"，而是**几万个线程在抢同一个变量**，
> 表现为：结果完全随机、而且**比串行还慢 10 倍以上**（内存屏障疯狂刷新）。
>
> **判断方法**：把 `-fopenmp` 去掉再编译一次，输出必须一字不变。
> 如果变了，说明你的并行写冲突了。

#### （4）cache 局部性（比优化等级更值钱）

```
matmul(768, 288) 每次要读 288 × 768 × 4 = 884,792 字节的权重
                    ↑ 一块 864 KB 的数据，比大多数 CPU 的 L2 都大

为什么快：权重布局是 (out, in) = (d, n) 行优先，固定 i 时 w[i*n+j] 的 j 连续
        → 顺序访问 → 硬件预取器能提前搬数据。Day 7 实测换 (in, out) 慢 2.14 倍。

为什么不能更快：884KB 每生成 1 个 token 就要读一遍，300 步 = 265MB 的内存流量。
        就算 CPU 侧再优化也躲不开这个数字 —— 这也是多线程到 4 个就饱和的原因。

给 7B 的推论：单 token 要读 13GB / 42 次 matmul ≈ 310MB。
        这就是为什么「一次生成只前向一个新 token」这么关键 ——
        KV cache 让历史 token 不必重算，13GB 权重**每个 token 只读一遍**。
```

#### （5）其余 6 个尝试过 / 值得试的

| 优化 | 预期收益 | 本课程现状 |
|---|---|---|
| 手写 `restrict` 提示 | 0~5% | 未加。语义是「这几个指针不重叠」 |
| 把 `expf` 换成查表 | 3~5% | 未加。会引入插值误差 |
| 手写线程池替 OpenMP | 20~50%（小 matmul 时更明显） | **练习题 6** |
| KV cache 量化（int8） | 上下文长度 ×2~4 | 见 §9 |
| Flash Attention | 长上下文快 2~10 倍 | 见 §9 |
| GGUF 格式 + int4 权重 | 显存 4~8× | 见 §9 |

## 四、代码精读（`day14_inference.c` 逐段讲解）

### 4.1 第 2 部分 · `memory_map_weights`：全文件最关键的 20 行

```c
float *ptr = data + 7;                  /* 跳过 28 字节的 Config */
w->token_embedding_table = ptr;         /* 截一个！给它起个语义名字 */
ptr += 32000 * 288;                     /* 走 9,216,000 步 */
```

> **教学点**：`ptr` 是**游标**，不是数组。每个 `w->xxx = ptr` 就是在"起名字"，
> 每个 `ptr += n` 就是在"跳过已经起过名的部分"。
>
> 这和 Day 7 学的 `w[i*n+j]` 是**同一个思想的两个尺度**：
> ```
> w[i*n+j] = 在"一层矩阵"内部按二维索引定位
> ptr += n = 在"整个文件"内部按块偏移定位
> ```
>
> **debug 技巧**：把 12 个 `w->xxx` 都打印成 `(地址 - data)`，
> 你会得到一串整齐的偏移量，加起来正好等于 15,204,000。
> Day 8 的 `demo_memory_layout` 就是干这个的。

### 4.2 第 4 部分 · `forward`：130 行，7 次 matmul，43 次点积累加

三层循环，从外到内：

```
for l in 0..5            ← 6 层，串行（每层依赖上一层的结果）
  ├ matmul ×3            ← 投影：q / k / v
  ├ for h in 0..5        ← 6 个头，**这个循环被 OpenMP 并行**
  │   └ for t in 0..pos  ← 当前位置能看到的全部历史（含自己）
  ├ matmul ×1            ← wo
  ├ matmul ×3            ← w1 / w3 / w2
```

> **★ 为什么只有注意力那个循环并行，其余全部串行？**
> 因为层与层之间有**严格的数据依赖**：第 1 层要用第 0 层的输出。
> 而 6 个注意力头之间**完全独立**——每个头有自己的 q、自己的 att 切片
> `s->att + h*seq_len`、自己的输出切片 `s->xb + h*head_size`。
>
> 这也解释了为什么并行度上不去：可并行的只有 6 个头。
> Llama-2 7B 有 32 个头，并行度好一些，但依然是每头 128 维，
> 权重读取的带宽瓶颈没变（见 §3.5）。

**GQA 在 forward 里的唯一一行**：

```c
float *k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                                                     ^^^^^^^^^^^^
/*  h = 0,1,2 → k_vhead 0        （kv_mul = 3 时）
 *  h = 3,4,5 → k_vhead 1
 *  ★ 整除是关键：多个 Q 头共享同一份 K/V，这就是 GQA 省显存的全部机制 */
```

### 4.3 第 6 部分 · `sample`：决策树只有三层

```
temperature == 0 ?
├── 是 → sample_argmax(logits)           贪心。不除温度、不 softmax、不用随机数
└── 否 → logits /= T  →  softmax(logits)
          ↓
          coin = random_f32(&rng_state)  ← 唯一的随机来源
          ↓
        topk > 0 且 topk < vocab_size ?
        ├── 是 → sample_topk            ← Day 14 改造点 ①（-l）
        └── 否 → topp ∈ (0,1) ?
                ├── 是 → sample_topp    ← 默认路径
                └── 否 → sample_mult    ← 全分布多项抽样
```

> **★ 为什么 `T == 0` 时可以完全不除温度？**
> 因为 `argmax(softmax(x/T)) == argmax(x)` 对任意 `T > 0` 都成立——
> softmax 是**严格单调递增**变换，谁大谁小不会翻转。
> 这是 Day 13 讲过的关键事实，`sample` 里能省掉一整趟 32000 次除法。
>
> **★ `-l` 和 `-p` 是串联还是互斥？**
> 串联。`topk` 先把候选砍到 k 个，`topp` 再在这 k 个里按累计概率精修。
> 两个一起给：`./day14 ... -l 40 -p 0.9` = "先留 40 个，再留概率最大的那批"。

### 4.4 第 8 部分 · 手写 argparse：无值开关的坑

最省事的 argparse 长这样：

```c
for (int i = 2; i < argc; i+=2) {      /* ★ 每次跳过两个：开关 + 值 */
    if (argv[i][0] != '-') error_usage();
    if (strlen(argv[i]) != 2) error_usage();
    ...
}
```

> **★ 这个"每次 +2"假设了"每个开关都带一个值"。**
> 本文件加了 `-w`（打印权重统计）和 `-T`（自检）两个**无值开关**，
> 它就会把 `-w` 后面的参数吃掉当值。所以必须改成"逐个决定要不要吃下一个"：
> ```c
> for (int i = 2; i < argc; i++) {
>     if (strcmp(a, "-T") == 0) { selftest = 1; continue; }   /* 不吃下一个 */
>     if (strcmp(a, "-w") == 0) { wstats = 1; continue; }    /* 不吃下一个 */
>     ...
>     const char *v = argv[i + 1];   /* 有值开关才吃 */
>     switch (a[1]) { ... }
>     i++;                            /* ★ 手动吃掉这个值 */
> }
> ```
>
> **参数校验的三条原则**：
> ```
> rng_seed == 0  → time(NULL)    因为 xorshift 全零状态是死点
> temperature<0  → 0             而不是报错退出
> topp 越界      → 0.9           静默回落到推荐值
> steps <= 0 或 > seq_len → seq_len   因为超过 seq_len 会写爆 KV cache
> ```
> **原则：非法输入回落到安全默认值，绝不崩溃。** 崩溃是最差的用户体验。

---
 

##  常见错误

### 1. `-i "Once upon a time" -n 100` 只生成了 95 个 token

```
症状：清单里写「推进 100 步 = 提示词 5 + 生成 95」，你以为是 bug。
根因：steps 里有一部分是**用来喂提示词**的。
      prompt 编码成 5 个 token（[1, 278, 1722, 3186] 之类），
      前 4 步在 forward 它们，第 5 步才开始采样。
修法：这是**正确行为**。"推进步数" ≠ "生成 token 数"。
      想生成 100 个新 token，用 -n 105。
检查：跑 `./day14 ... -d 1 2>&1 | grep 推进`，确认数字对得上。
```

### 2. `-n 3` 但提示词有 4 个 token，程序只吐出提示词本身

```
症状：`-i "Lily is" -n 3` 输出 "Lily is" 一个新词都没有。
根因：while (pos < 3) 循环 3 次，3 次全在"喂提示词"阶段，
      pos=0,1,2 时 pos < num_prompt_tokens-1 = 3 恒成立。
      第 3 次 forward 的输出被丢弃（循环结束），一个都没打印。
      ★ 我们只加了一行 stderr 提醒，**故意不裁剪提示词**——
        裁剪会改变模型输入，输出就不是你输入的那句话续写的了。
修法：调大 -n，或者把提示词缩短。
检查：看到那行「提醒——提示词占 4 个 token 而步数只有 3」就知道原因了。
```

### 3. 权重统计表最后一行是空的 / 段错误

```
症状：`./day14 ... -w` 输出的表格只有 12 行，第 13 行是乱码或直接段错误。
根因：数组开了 `tab[13]` 却只填了 12 个权重，
      循环 `for (k = 0; k < 13; k++)` 读到第 13 个时是**未初始化的栈垃圾指针**。
      → 这个 bug 在 Day 14 的开发中**真的发生过**，
        是用 `-fsanitize=address` 抓出来的（见 §八 验收点 10）。
修法：数组大小和循环上界必须**数两遍**。
      TransformerWeights 里正好 12 个 float*，所以 tab[12] / k < 12。
检查：`grep -c 'tab\[k\]' file` 和 `grep 'k < ' file` 对一下。
```

### 4. 结尾清单里读到的是**已经释放**的结构体

```
症状：valgrind / ASan 报 use-after-free，指在 main 末尾那几行 printf。
根因：free_transformer(&t) 之后又去读 t.config / t.file_size。
修法（本文件已经处理）：
      (a) Transformer 是**栈变量**，free_transformer 只动了 t->data / t->fd / t->state，
          t->config 是 POD 值（7 个 int），仍然有效，可以安全读；
      (b) 但 t->state 已经是 NULL，绝不能再解引用。
      (c) tokenizer 在 free_tokenizer 之后 max_token_length 仍然有效
          （它是 Tokenizer 结构体里的 POD 字段），但 t->vocab 已经是 NULL。
      绝不要写 `tokenizer.vocab[0]` 这样的访问。
检查：ASan 跑一遍，退出码必须是 0。
```

### 5. OpenMP 版和串行版输出不一样

```
症状：`OMP_NUM_THREADS=4` 的输出和 `OMP_NUM_THREADS=1` 的有细微差别。
根因（按可能性排序）：
      ① 忘了 `private(i)` —— 循环变量被当成 shared，多个线程抢同一个 i。
         表现：结果完全随机（不是"细微差别"）。
      ② 在同一个 parallel 区域里做了浮点归约（比如先算部分和再合并），
         合并顺序会随线程调度变化 → 结果的最后几个 bit 会跳。
      ③ 用了 `#pragma omp parallel for` 但某个循环里写了
         `break` / `return` / `goto` —— OpenMP 允许，但语义不同。
修法：按输出维度 d 分工（不是按输入切分再归约），
      这样每个输出元素由唯一一个线程算完，没有归约。
      本文件的 matmul 正是这样做的，实测 1/2/4/8 线程 md5 完全相同。
检查：跑 `for t in 1 2 4 8; do OMP_NUM_THREADS=$t ./d ... | head -2 | md5sum; done`
      四行必须一样。
```

### 6. `-Ofast` 编译后输出变了 / 出现 nan

```
症状：换 `-Ofast` 之后故事变短了，或者出现 nan。
根因：-ffast-math 假设"没有 NaN 和 Inf"。
      如果你的代码里有 `x / 0`、`sqrtf(负数)`、`inf - inf` 之类的运算，
      -ffast-math 会把它们优化成任何东西。
修法：验收一律用 -O2。需要性能时先用 -O3（不含 -ffast-math）。
      实测 -O3 = 87.8 tok/s，-Ofast = 147.5 tok/s，
      只差 1.7 倍，不值得为它放弃正确性。
检查：`./d ... -s 42` 两次输出 md5 相同 = 复现正常。
```

### 7. `-h` 打印了帮助但退出码是 1

```
症状：`./day14 --help; echo $?` 得到 1。
根因：如果 `error_usage()` 最后是 exit(EXIT_FAILURE)，
      它会同时被"参数错了"和"想看帮助"两种情况调用。
      我们把两条路径分开了：-h → return 0（正常退出），参数错 → return 1。
修法：这是设计上的一处取舍。同一个 exit 调用两种情况时，
      在 shell 脚本里 `if ./day14 -h; then ...` 会误判成"失败了"。
检查：`./day14 -h > /dev/null; echo $?` 应该输出 0。
```

### 8. 表格列对不齐

```
症状：-w 的表头和内容错位。
根因：printf 的 %-10s 是按**字节数**补空格的。
      一个汉字 UTF-8 占 3 字节，但只显示 2 列 → 必然错位。
修法：表头一律用 ASCII（tensor / shape / elements / mean / std / min / max），
      中文说明放到表格外面。本课程所有文件都遵守这条。
检查：把所有 %-Ns 的字符串列出来，数汉字个数（中文列数 = 汉字数 × 2）。
```

---
 
