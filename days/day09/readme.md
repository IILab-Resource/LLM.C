# 第 9 天 · 让计算机读懂一句英语

> **一句话目标**：计算机只会处理整数，所以"文字"必须先变成一串整数——
> 而且要变得**刚刚好**（太碎则序列太长，太粗则无法泛化）。
> 今天手写一个 BPE 分词器，把 `"I believe the meaning of life is"`
> 变成 `{1, 306, 4658, 278, 6593, 310, 2834, 338}`。
> 这组期望值来自 Llama-2 官方分词器的已知答案，**数字必须一位不差**。


---

## 一、为什么要学这个

今天按五步走：**① 是什么 → ② 为什么需要 → ③ 为什么是这种形式 → ④ 用 C 手写 → ⑤ 在整体流程里的位置**。

### 1.1 ① 是什么：模型的第一个运算只认整数

你敲了一句话：

```text
  "I believe the meaning of life is"
```

它在你眼里是 32 个字符。但模型拿到文本后的第一个动作是：

```c
  float *content_row = w->token_embedding_table + (size_t)token * dim;
  memcpy(x, content_row, (size_t)dim * sizeof(float));
```

这是一次**按整数下标查表**。`w->token_embedding_table[9038]` 是 `" Once"` 这个词的
288 维向量，而 `'O'` 这个字符对它来说根本不存在。

```text
  文本（人类）                 分词器                 整数（机器）
  ┌────────────────────────┐              ┌──────────────────┐
  │ "Once upon a time..."  │  encode()   │ 1, 9038, 2501,   │
  │                        │  ─────────► │ 263, 931, ...    │
  │ 35 个字符              │              │ 15 个 token      │
  └────────────────────────┘              └──────────────────┘
                                         │
                                         ▼  按整数下标查表
                                    288 维浮点向量
```

**在"文本"和"查表"之间，必须有一个翻译官。** 分词器就是它。

### 1.2 ② 为什么需要：而且必须"分得刚刚好"

翻译官有了，但下一个问题更难：**切多细？** 两个极端都会失败。

```text
  【方案一】一个字符一个整数（字符级）
      unbelievable → u n b e l i e v a b l e = 12 个 token
      ✓ 优点：词表极小（256 个），任何文本都能编码
      ✗ 缺点：序列太长。一篇 5000 字的英文要 30000 个 token，
              而模型最多只吃 256 个（seq_len）。而且"理解"
              这件事被摊到了 12 个 token 上，模型要自己学会拼。

  【方案二】一整句一个整数
      "I believe the meaning of life is" → 1 个 token
      ✓ 优点：序列极短
      ✗ 缺点：完全没法泛化。词表里根本没有你这句话，
              换个句子就查不到。而且模型永远学不到"词"的概念。
```

所以必须取中间：

```text
  【方案三】BPE（今天要手写的）
      " I"  " believe"  " the"  " meaning"  " of"  " life"  " is"
       306     4658      278      6593      310     2834     338

      ✓ 常用词一个 token → 序列短
      ✓ 没见过的词能拆成字节 → 不丢信息
      ✗ 不保证切得"语义最优"（" Lily" 会被切成 " L" + "ily"）
         ——这是可接受的取舍，详见 §3.8
```

一句话总结这一节的动机：**分词器的质量直接决定了模型看到的世界有多大。**
切得太碎，模型的记忆被 token 预算吃光；切得太粗，模型什么都不认识。

### 1.3 ③ 为什么是这种形式：BPE 的三条设计

BPE（Byte Pair Encoding）只有一句话：

> **从最小的单位出发，反复合并"训练时最常一起出现"的相邻对。**

从这句话自然长出三个设计，每一个都在解决一个具体问题：

| 设计 | 解决了什么 | 详见 |
|---|---|---|
| **特殊 token**（BOS=1 / EOS=2） | 模型怎么知道"句子从哪开始、该在哪停" | §3.1 |
| **byte fallback**（单字节 token，`id = 字节值 + 3`） | 词表里没有的字符怎么办 | §3.6 |
| **`qsort` + `bsearch` 二分查表** | 每轮合并要查几千次表，怎么快 | §2.4 |

**byte fallback 这条尤其重要**。用户输入一个 emoji 🙂，词表里没有，怎么办？

```text
  方案 A（错误）：跳过
      模型收到一个空句子 → 输出完全跑偏 → 用户一脸茫然

  方案 B（今天要手写的做法）：byte fallback
      🙂 = UTF-8 的 4 个字节 F0 9F 99 82
      拆成 4 个单字节 token：243, 162, 156, 133
      ★ 信息一个字节都不丢，代价只是 token 数变多
```

**"拆而不丢"这四个字是 BPE 最重要的设计。** 代价被限制在"多几个 token"，
而"跳过"的代价是整个句子消失。

### 1.4 ④ 用 C 手写：从 256 个字节到 32000 条词表

```text
  要做的事：写一个函数，把一段文本变成一串 token id。

  为什么必须用二分查表：encode() 每检查一对相邻 token 就要查一次表，
                        一句话要查几千次。线性扫 32000 条 vs 二分 15 次，
                        差 2000 倍。

  为什么必须自己写 UTF-8 解析：我们要按"字符"而不是按"字节"切，
                        才能在词表里查到"中"这个整字。判据只有一个位运算：
                        (*c & 0xC0) != 0x80。
```

### 1.5 ⑤ 在整体流程里的位置

```text
  "Once upon a time"  ──encode──►  {1, 9038, 2501, 263, 931}
                                          │
                                          ▼  查 Day 8 切出来的嵌入表
                                     288 维向量 → 送进 Day 12 的 forward()
                                          │
                                          ▼
                                     32000 个 logits → Day 13 采样
                                          │
                                          ▼
                                     token id ──decode──► " Once upon a"
```

有了 token id，剩下的路就通了：
**"一个整数 → 288 个数字"这一步 Day 8 已经准备好了。**

顺带解释一个后面一定会遇到的困惑：Day 8 你看到
`wcls == token_embedding_table`（同一个地址）。为什么输出层能用输入层的权重？

- 嵌入表第 `i` 行 = 词 `i` 的**向量表示**（用于"理解"这个词）
- `wcls` 第 `i` 行 = **输出词 `i` 的打分**（用于"预测"这个词）

小模型（15M / 7B）参数紧张，强行共享省下 36 MB / 800 MB。
这就是 Day 8 那个"负 `vocab_size` 暗号"的价值所在。

---

## 二、必备知识速查

### 2.1 词表结构（Llama-2，32000 条）

```text
  id 0        = <unk>              未知 / 占位
  id 1        = <s>                BOS，句子开头标记
  id 2        = </s>               EOS，句子结尾标记
  id 3   ~258 = <0x00> ~ <0xFF>    256 个单字节 token ★
  id 259 ~    = 正常词元（" the"、" believe"、...）

  ★ id = 字节值 + 3，这就是 byte fallback 的基础
```

**实测数据**（`data/tokenizer.bin`）：

| 项目 | 值 |
|---|---|
| vocab_size | 32000 |
| max_token_length | 27 字节 |
| 文件大小 | 433,869 字节 |
| score 范围 | 0.0（特殊/字节 token）~ -1000000000.0（空白 token） |
| 最长的词元 | id 23409，内容 `административ`，27 字节 |

### 2.2 `tokenizer.bin` 的二进制格式

```text
  字节偏移      内容
  ──────────────────────────────────────────────────────────────
  0  .. 3       max_token_length (unsigned int, 4 字节) = 27
  4  .. 7       [0] score   (float, 4 字节) = 0.0
  8  .. 11      [0] len     (int,   4 字节) = 5
  12 .. 16      [0] bytes   (5 字节) = "<unk>"
  17 .. 20      [1] score = 0.0
  21 .. 24      [1] len   = 5
  25 .. 29      [1] bytes = "\n<s>\n"     ← 注意 <s> 的字节串带换行！
  ...           重复 32000 组
  ──────────────────────────────────────────────────────────────

  ★ 每条记录是【变长】的（由 len 决定）
  ★ 所以没法用 mmap 一把端上来（Day 8 的零拷贝在这里失效）
    只能用 fread 逐条读，每条 malloc 一小块
  ★ 词表大小没存在文件里（原作者注释：i should have written the vocab_size
    into the tokenizer file... sigh），必须由调用方从 Config 传入
```

### 2.3 UTF-8 编码规则

```text
  首字节二进制   码点范围          后续字节   例子
  ──────────────────────────────────────────────────────
  0xxxxxxx       U+0000~U+007F     0 个       "I"  = 0x49
  110xxxxx       U+0080~U+07FF     1 个       "é"  = 0xC3 0xA9
  1110xxxx       U+0800~U+FFFF     2 个       "中" = 0xE4 0xB8 0xAD
  11110xxx       U+10000~          3 个       "🙂" = 0xF0 0x9F 0x99 0x82

  ★ 唯一需要记住的：【所有后续字节都是 10xxxxxx】

  判断式：
      (*c & 0xC0) != 0x80    →  这个字节不是后续字节（新字符开头）
      (*c & 0xC0) == 0x80    →  后续字节，继续收集

  推导：
      0xC0 = 11000000  取首字节最高 2 位
      0x80 = 10000000  正好是"后续字节"的前缀
      两者不等 → "不是后续字节"
```

### 2.4 `qsort` / `bsearch` / 比较器

```c
  int compare(const void *a, const void *b) {
      return strcmp(((const TokenIndex*)a)->str, ((const TokenIndex*)b)->str);
  }
                                    ↑ 强制转换回具体类型

  qsort(sorted, n, sizeof(TokenIndex), compare);       ← 排序
  TokenIndex *res = bsearch(&key, sorted, n, sizeof(TokenIndex), compare);
                                                            ↑ 查找

  ★ bsearch 要求数组【已经按同一个比较器排好序】
    排序用 cmp_a、查找用 cmp_b → 未定义行为，可能查到错的结果
```

**复杂度对比**：

```text
  n = 32000（Llama-2 词表）
      线性扫：最坏 32000 次 strcmp，平均 16000 次
      二分  ：log2(32000) ≈ 14.97 → 15 次，无论数据怎么排

  encode() 每处理一个字符查一次表，每检查一对相邻 token 再查一次。
  Day 14 生成 150 个 token 要跑 6 层 forward，
  这里省下的就是【秒级】的时间差。
```

### 2.5 `TokenIndex`：为什么要多一层

```text
  词表是按【顺序】存的：vocab[0], vocab[1], ... vocab[31999]
  但我们想按【字符串】查找。

  排序会打乱顺序，所以查找结果必须能反查出"原始编号"：

      typedef struct {
          char *str;   /* 指向 vocab[i]，只记地址不复制 */
          int   id;    /* ★ 它在词表里的原始编号 */
      } TokenIndex;

  str_lookup 返回的是 res->id，不是下标。
  这就是这层间接存在的全部理由。
```

### 2.6 score 的含义

```text
  ★ score 不是"频次"，而是【负的合并序号】！

      vocab.bin 里存的是：  " the"    score = -19
                            " of"     score = -51
                            " I"      score = -47
                            " believe" score = -4399
                            " meaning" score = -6334
                            " "       score = -1000000000

  越负 = 越晚被合并 = 在训练语料里出现得【越少】。
  编码时的规则是：【优先合并 score 最大的】（也就是最接近 0、最先学会的）。

  好处：编码结果在不同分词版本之间保持稳定（早学的规则优先）。

  ★ 最重要的推论：所有真实 score 都是【负数】。
    所以 best_score 的初值必须是 -1e10f，不能是 0.0f。
    写成 0.0f 的话，编码循环第一轮就退出了（详见第 3.5 节）。
```

---

## 三、核心概念详解

### 3.1 三个特殊 token：BOS=1 / EOS=2 / <unk>=0

它们占了词表最前面的三个位置，所以后面 256 个单字节 token 从 `id = 3` 开始排
——这就是 §3.6 里"字节值 + 3"里那个 3 的来源。

| id | 名字 | 内容 | 为什么需要它 |
|---|---|---|---|
| 0 | `<unk>` | `"<unk>"` | 占位符。理论上永远不该出现，但词表里必须给它留一个位置 |
| 1 | `<s>` (BOS) | `0x0A < s > 0x0A` 五个字节 | **句首标记**。告诉模型"序列从这儿开始" |
| 2 | `</s>` (EOS) | 同上，带一个尾部换行 | **句尾标记**。模型靠它知道"该停了" |

**BOS 为什么必需**：`forward(token, pos)` 里 `pos` 是"这是第几个 token"。
训练时模型见到的每一篇文章，第一个 token 都是 BOS（`pos = 0` 恒定对应 BOS）。
推理时如果不补 BOS，第一个真实单词就会被当成 BOS，位置编码整个错位——
而且模型失去了"这是一句话的开头"这个信息。

**EOS 为什么必需**：它是模型能学会的"停机信号"。
训练语料里每篇文章结尾都插了 EOS，模型于是学会了"我该停了"。
所以生成循环里必须检查：

```c
  if (next == 2) break;   /* EOS：模型自己说完了 */
```

（Day 12/14 的 `generate()` 还会额外在 `next == 1` 时停——那是 BOS，
在推理时意味着模型想重新开一句。两个条件都要显式写出来，不能指望"反正会停"。）

**★ 注意 BOS 的真实内容**：`"<s>"` 这几个字符只是**给人看的记号**。
词表里存的是真正的五个字节 `0x0A 0x3C 0x73 0x3E 0x0A`（前后各一个换行），
所以如果你直接 `printf` 打印一个 BOS token，屏幕上会出现一个换行 + `<s>` + 一个换行。
这在 §3.8 的往返案例里会实际看到。

### 3.2 BPE 原理：从最小的单位开始反复合并

BPE（Byte Pair Encoding）的思想只有一句话：

> **从最小的单位开始，反复合并最常一起出现的相邻对。**

**用 "low lower lowest" 举例**（`□` 代表空格）：

```text
  ---- 第 0 轮：全部拆成单字符（18 个 token）--------------------------------
      [l][□][o][w][□][l][o][w][e][r][□][l][o][w][e][s][t][□]

      统计相邻对出现次数：
          l+□ = 2    □+l = 2    w+□ = 2    l+o = 2
          o+w = 2    w+e = 1    r+□ = 1    s+t = 1 ...

      ★ 并列最高的是 2 次。训练时按语料顺序决定选谁，
        这里假设选中的是 "l"+"o" → "lo"

  ---- 第 1 轮：合并 l+o → lo -------------------------------------------------
      [l][□][o][w][□][lo][w][e][r][□][lo][w][e][s][t][□]
       18 → 17 个 token

  ---- 第 2 轮：合并 □+lo → □lo ---------------------------------------------
      [l][□lo][w][□lo][w][e][r][□lo][w][e][s][t][□]
       17 → 15 个 token

  ---- 第 3 轮：合并 lo+w → low ----------------------------------------------
      [l][□lo][w][□lo][w][e][r][□lo][w][e][s][t][□]
              └... 继续，w+e → we ...

  每合并一轮，token 数就少一点；直到没有任何相邻对在词表里。
  这就是 encode() 里那个 while(1) 循环干的事。

  ★ 训练 vs 推理的差别：
      训练时按【频次】选要合并的 pair（要统计整个语料，慢）
      推理时按【score】选（训练阶段算好的固定表，快）
      效果等价，但推理快得多。
```

### 3.3 `dummy_prefix`：Llama-2 强制在前面加一个空格

```text
  Llama-2 的词表里收录的是"词 + 前导空格"的形态（SentencePiece 风格）：

      " the"   id=278      而不是 "the"
      " of"    id=310
      " I"     id=306      ← 大写 I 前面也带空格

  ★ 实证：两个形态**都在词表里**，但 score 差得很远：

      词表里查 "the"  → id 1552, score -1293.0    （合并得晚）
      词表里查 " the" → id  278, score   -19.0    （合并得早）

      合并循环选的是 score 最高的（最接近 0 的），所以它必然选 " the"。

  ★ 那 dummy_prefix 到底起什么作用？

      如果用户输入 "the meaning"，不加前缀的话：
          词表里有 "the"(1552) 也有 " the"(278)，但合并循环
          看到的是 " the"，会走 dummy_prefix 分支得到 278。

      真正的关键场景是【黏连】：
          输入 "inthe"（没有空格）
          不加前缀 → 查 "in" → "the"，勉强能用
          输入句首的 "the" → dummy_prefix 让它变成 " the"

      而且 dummy_prefix 的那个空格（id 29871）是 SentencePiece
      专门保留的独立条目，score = -1e9（永不参与合并）。

  ★ decode() 时的对应处理：

      if (prev_token == 1 && piece[0] == ' ') piece++;

      如果上一个 token 是 BOS(1)，就跳过本 token 的前导空格，
      否则输出会变成 " I believe"（多个前导空格）。

      ★ 注意 piece++ 是移动【指针】而不是改【内容】——
        vocab[] 里的字符串是共享的，改内容会污染词表。
```

**实测的 dummy_prefix token**：

```text
  str_lookup(" ") = 29871  →  [" "]  score -1000000000.0

  ★ 注意这个 id 是 29871，不是 259~298 那一段。
    259~298 是单字节 token 的相邻区域，但空格本身是独立条目。
```

### 3.4 UTF-8 手工解析

**逐字节验证**（`days/day09_tokenizer.c` 演示 3 的真实输出）：

```text
  I  (ASCII)  共 1 字节
    第0字节 0x49 = 01001001   & 0xC0 = 0x40  0xxxxxxx → ASCII 字符，清空缓冲

  é (2字节)  共 2 字节
    第0字节 0xC3 = 11000011   & 0xC0 = 0xC0  110xxxxx → 新字符首字节，清空缓冲
    第1字节 0xA9 = 10101001   & 0xC0 = 0x80  10xxxxxx → 后续字节，接着收集

  中 (3字节)  共 3 字节
    第0字节 0xE4 = 11100100   & 0xC0 = 0xC0  → 新字符首字节
    第1字节 0xB8 = 10111000   & 0xC0 = 0x80  → 后续字节
    第2字节 0xAD = 10101101   & 0xC0 = 0x80  → 后续字节

  🙂 (4字节)  共 4 字节
    第0字节 0xF0 = 11110000   & 0xC0 = 0xC0  → 新字符首字节
    第1字节 0x9F = 10011111   & 0xC0 = 0x80  → 后续字节
    第2字节 0x99 = 10011001   & 0xC0 = 0x80  → 后续字节
    第3字节 0x82 = 10000010   & 0xC0 = 0x80  → 后续字节

  ★ ASCII 字符的 & 0xC0 结果是 0x00，不等于 0x80，
    所以每遇到一个 ASCII 都会重置缓冲——这正是我们要的：
    一个字母 = 一个字节 = 一次查表。
```

**为什么要手工解析而不用 `wchar_t` / `mbstowcs`**：那样更简单，但本课程的硬性要求是"零依赖、跨平台、Windows 也能编"（风格规范 §1）。手工解析只有十几行，还顺便让我们看清了字节到底长什么样。

**`str_len < 4` 这个保护**：遇到损坏的 UTF-8（比如一个孤立的 `0x80` 开头）时，`str_buffer` 会一直涨，越过 `malloc` 分配的边界 → **堆缓冲区溢出**。这不是理论问题，是真实存在的攻击面。

### 3.5 `encode()` 的贪心合并循环

```text
  每一轮做同一件事：

      ① 遍历所有相邻对 (tokens[i], tokens[i+1])
      ② 把它们的字符串拼起来（sprintf "%s%s"）
      ③ 查这个拼接串在词表里有没有
      ④ 记录 score 最高（最接近 0）的那一对
      ⑤ 没有可合并的就退出；否则把它俩换成 best_id，
         后面的元素整体【左移一位】（长度 -1）

  ASCII 图（合并 tokens[3] 和 tokens[4]）：

      合并前: [0][1][2][ 3 ][ 4 ][5][6]
      合并后: [0][1][2][ ★ ][5][6]        长度 7 → 6
                                       ↑ best_idx = 3
      搬运代码（数组左移）：
          tokens[best_idx] = best_id;
          for (i = best_idx + 1; i < n_tokens - 1; i++)
              tokens[i] = tokens[i + 1];
          n_tokens--;
```

**真实运行轨迹**（`encode("the")` 在真实词表上的完整过程）：

```text
  第 1 步：dummy_prefix + 逐字符查表

      dummy_prefix：str_lookup(" ") = 29871  →  [" "]  score -1000000000.0
      字符 't' → str_lookup("t") = 29873  ["t"]  score -29614.0
      字符 'h' → str_lookup("h") = 29882  ["h"]  score -29623.0
      字符 'e' → str_lookup("e") = 29872  ["e"]  score -29613.0

      tokens[] = [29871, 29873, 29882, 29872]
                = [" ", "t", "h", "e"]         ← 4 个 token

  第 2 步：贪心合并循环

      ---- 第 0 轮 ----
        选中位置 best_idx = 0
        合并前 : [29871: ] [29873:t] [29882:h] [29872:e]
        拼接串 : " " + "t" = " t"
        查表   : id = 260, score = -1.0   （当前最高分）
        合并后 : [260: t] [29882:h] [29872:e]
        token 数 4 → 3

      ---- 第 1 轮 ----
        选中位置 best_idx = 0
        合并前 : [260: t] [29882:h] [29872:e]
        拼接串 : " t" + "h" = " th"
        查表   : id = 266, score = -7.0
        合并后 : [266: th] [29872:e]
        token 数 3 → 2

      ---- 第 2 轮 ----
        选中位置 best_idx = 0
        拼接串 : " th" + "e" = " the"
        查表   : id = 278, score = -19.0
        合并后 : [278: the]
        token 数 2 → 1

      ---- 第 3 轮：没有任何相邻对能在词表里找到 → 退出循环 ----

      ★ 最终：4 个单字符 token 被合并成 1 个 → {278}
      ★ 验证：直接调 encode("the", bos=0, eos=0) = {278}  ✓ 完全吻合
```

**`best_score` 初值必须是 `-1e10f`**：

```c
  float best_score = -1e10f;   /* ★ 必须是负大数 */

  为什么？
      Llama-2 的 score 全是负数（-1, -7, -19, -1000000000 ...）。
      如果初值写成 0.0f，所有负 score 都 `> 0.0f` 不成立，
      一对都选不中 → 循环第一轮就退出
      → 编码结果停在"一字符一 token"
      → "I believe the meaning of life is" 从 8 个 token 变成 40 多个
      → **不报错，但完全错。**

  为什么是 -1e10 而不是 -1e9？
      词表里 score 最小的是 -1000000000.0（=-1e9，16 个空白 token）。
      -1e10 比它还小，保证"第一轮一定能选中某对"，
      或者在"根本不该合并"时正确地让 best_idx 停在 -1。
```

### 3.6 byte fallback：为什么是 `+3`

```c
  token_id = (unsigned char)byte + 3;
```

```text
  词表的前 3 个是：
      id 0 = <unk>
      id 1 = <s>      BOS
      id 2 = </s>     EOS

  单字节 token 从 id = 3 开始：
      id 3   = <0x00>   （0x00 + 3 = 3）
      id 4   = <0x01>   （0x01 + 3 = 4）
      id 13  = <0x0A>   （0x0A + 3 = 13）← 换行符
      id 35  = <0x20>   （0x20 + 3 = 35）← 空格
      id 68  = <0x41>   （0x41 + 3 = 68）← 字母 'A'
      id 258 = <0xFF>   （0xFF + 3 = 258）

  ★ 这是靠"约定"而非"计算"建立的关系。
    build_tokenizer 读的时候并没有验证这一点，
    但 Llama-2 的文件格式保证它成立。
```

**实测：什么时候真的触发 fallback**

```text
  【实验 A】"中文"（6 字节，2 个汉字）—— 词表【有】
      encode 结果： 29871 30275 30333
        [0] 29871 = [空格]      ← dummy_prefix 前缀，不是正文
        [1] 30275 = [中]        ← 词表命中，一个 token 装下整个汉字
        [2] 30333 = [文]        ← 词表命中
      ★ 32000 词的词表里收录了大量汉字，所以"中文"不需要 fallback。
        这也说明 Llama-2 的词表是【多语言】的。

  【实验 B】"🙂"（4 字节，1 个字符）—— 词表【没有】
      UTF-8 字节序列： F0 9F 99 82
      encode 结果： 29871 243 162 156 133
        [0] 29871 = [空格]      ← dummy_prefix，不是 fallback
        [1] 243   = [<0xF0>]    ← 字节 0xF0  （id = 0xF0 + 3 = 243）
        [2] 162   = [<0x9F>]    ← 字节 0x9F  （id = 0x9F + 3 = 162）
        [3] 156   = [<0x99>]    ← 字节 0x99  （id = 0x99 + 3 = 156）
        [4] 133   = [<0x82>]    ← 字节 0x82  （id = 0x82 + 3 = 133）

      ★ 1 个字符 → 4 个 token，代价是序列变长，
        但 4 个字节【一个都没丢】。
      ★ decode 回去 emoji 完整重现。
      ★ 如果写成"查不到就跳过"，模型收到的只有 dummy_prefix，
        等于输入了一个空句子。这就是 fallback 必须是"拆"不是"丢"。
```

### 3.7 `decode()` 的两个坑与 `safe_printf` 的过滤

**坑 1：BOS 之后的空格要跳过**

```c
  if (prev_token == 1 && piece[0] == ' ') piece++;
```

`piece++` 是移动**指针**而不是改**内容**——`vocab[]` 里的字符串是共享的，改内容会污染词表。

**坑 2：单字节 token 长得像 `"<0x0A>"`，不能直接打印**

```c
  unsigned char byte_val;
  if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
      piece = (char*)t->byte_pieces + byte_val * 2;
  }
```

```text
  ★ %02hhX 的三个修饰符：
      %02   至少 2 位，不足补 0
      hh    参数是 unsigned char（C99 的单字节修饰符）
      X     大写十六进制
    sscanf 返回"成功匹配的项数"，返回 1 说明格式完全对上了。

  ★ byte_pieces 的布局（每字节占 2 格）：
      byte_pieces 下标:  [0]  [1]  [2]  [3]  [4]  [5] ...
      字节值:           0x00 0x00 0x01 0x00 0x02 0x00 ...
      对应字符串:       "\0" "\x01" "\x02" ...

    为什么每字节占 2 格？因为 decode() 返回 char*，
    printf("%s") 要求它是一段以 '\0' 结尾的 C 字符串。
    如果 256 个字节紧密排列，第 2 个字节就会被当成第 1 个的结尾。

    ★ 当 i=0 时，byte_pieces[0] = 0x00 就是 '\0'，
      所以 <0x00> 这个 token 还原出来就是一个空串——
      decode() 里必须提前判 piece[0] == '\0' 才返回。
```

**`safe_printf` 为什么必须过滤**

```text
  decode() 返回的 piece 里可能有真正的控制字符：

      0x00 空     0x07 终端响铃   0x08 退格      0x1B ESC
      0x09 制表符 0x0A 换行       0x0D 回车

  其中 ESC(0x1B) 最危险：终端看到 ESC [ 3 1 m 会把它解释成
  "设置前景色"，看到 ESC [ 2 J 会清屏。
  模型一旦生成它，你正在看的终端就可能花掉。

  所以 safe_printf 的规则：
      if (!(isprint(byte_val) || isspace(byte_val))) return;

      isprint('a') = true      isprint('\n') = false
      isspace('\n') = true     isspace(' ')  = true
      → 可打印字符 + 空白字符放行，其余（控制字符、ESC、DEL）全拦掉。

  ★ isprint / isspace 的参数类型是 int 且代表【字符的 unsigned char 值】。
    直接传 char（signed）给负数（0x80 以上的字节）是【未定义行为】，
    glibc 的查找表可能越界。必须先转成 unsigned char。
```

**实测的过滤清单**（演示 6 的真实输出）：

```text
  字节     id    isprint  isspace  会不会打印   实际后果
  0x00    3     否       否       跳过         什么都不显示
  0x07    10    否       否       跳过         终端响铃
  0x08    11    否       否       跳过         删掉前一个字符
  0x09    12    否       是       会打印       对齐一格（合法）
  0x0A    13    否       是       会打印       换行（合法）
  0x0D    16    否       是       会打印       光标回到行首
  0x1B    34    否       否       跳过         ★ ESC，转义序列前缀，最危险
  0x20    35    是       是       会打印       普通空格
  0x41    68    是       否       会打印       字母 A
  0x7F    130   否       否       跳过         DEL
  0x80    131   否       否       跳过         非 ASCII（UTF-8 后续字节）
  0xFF    258   否       否       跳过         非 ASCII（FF）
```

**现场演示一个含 ESC 的序列**：

```text
  token 序列 = {60, 34, 36, 54, 52, 49, 32, 79, 20}
  这些拼起来是 "<" ESC "[" "3" "1" "m" "O" "K"

  这正是 ANSI 转义序列 "<ESC>[31m"，终端会把它变成红色！

  用 safe_printf 输出 → ESC 被过滤掉了，剩下的只是几个普通字符。
  用裸 printf 输出 → 肉眼看不出区别（0x1B 是不可见的），
                    但它在【字节流】里。真正接到终端上时，
                    这一个字节会让整个屏幕变形。
```

### 3.8 一个真实的往返案例

```text
  【验收用例】"I believe the meaning of life is"
    字节数 32 → token 数 8 （压缩比 4.00 字节/token）

    下标 id       score      原文片段
    ─────────────────────────────────────────────────────────
    0      1        0.0        [\x0A<s>\x0A]
    1      306      -47.0      [I]
    2      4658     -4399.0    [ believe]
    3      278      -19.0      [ the]
    4      6593     -6334.0    [ meaning]
    5      310      -51.0      [ of]
    6      2834     -2575.0    [ life]
    7      338      -79.0      [ is]

  【中文句子】
    "Once upon a time, there was a little girl named Lily."
    字节数 53 → token 数 15 （压缩比 3.53 字节/token）
      9038 "Once" / 2501 " upon" / 263 " a" / 931 " time" / 29892 ","
      727 " there" / 471 " was" / 263 " a" / 2217 " little" / 7826 " girl"
      4257 " named" / 365 " L" / 2354 "ily" / 29889 "."

  ★ 注意 " Lily" 被切成了 " L" + "ily"：
    " Lily" 这个形态词表里没有，但 " L" 和 "ily" 各自都在。
    BPE 就是这样"不完美但能用"的——它保证不丢信息，
    但不保证切得"语义最优"。

  ★ decode 还原时会多一个 "\n<s>\n"：
    这是 id=1 (BOS) 的【真实内容】——词表里存的就是
    0x0A '<' 's' '>' 0x0A 五个字节。
    decode() 只在 prev_token == 1 时跳过【前导空格】，
    它并不认识 "<s>" 这个记号，所以原样打印了出来。

    那生成文本时该怎么处理？`generate()` 的打印循环里：
        for (int i = 0; i < str_len; i++) {
            if (i > 0) { decode(...); safe_printf(...); }  ← i==0 时不打印
            prev_token = token;
        }
    它干脆【跳过第 0 个 token】，所以 BOS 永远不会被显示。
```

---

## 四、代码精读（`day09_tokenizer.c` 逐段讲解）

### 4.1 第 1 段：为什么需要分词器

纯注释块 + 一张"文本 ⇄ 分词器 ⇄ 整数"的对照图 + 词表 id 布局。

### 4.2 第 2 段：BPE 原理

用 "low lower lowest" 的 4 轮合并图（ASCII），加上 score 的含义解释。

**强调训练 vs 推理的差别**：训练按频次（慢，要统计整个语料），推理按 score（快，训练阶段算好的固定表）。

### 4.3 第 3 段：`compare_tokens` 与 `bsearch`

```c
static int compare_tokens(const void *a, const void *b)
{
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}
```

**关键点**：强制类型转换 `((const TokenIndex*)a)->str` —— `qsort` 传的是 `void*`，它不知道里面装的是什么，我们自己知道。这就是 `void*` 的意义：**类型擦除的万能钥匙**。

### 4.4 第 4 段：`build_tokenizer`

```c
static int build_tokenizer(Tokenizer *t, const char *path, int vocab_size)
```

四件事：

1. 分配 `vocab`（`char**`）和 `vocab_scores`（`float*`），`sorted_vocab = NULL`（**延迟初始化**）
2. 预填 `byte_pieces[512]`（每字节 2 格）
3. 读 `max_token_length`
4. 循环 32000 次，每次三个 `fread`（score / len / bytes）+ 一个 `malloc`

**三个必查点**：

```c
  /* ① 每个 fread 都要检查返回值 */
  if (fread(t->vocab_scores[i], sizeof(float), 1, file) != 1) { ... }

  /* ② len 必须做上界检查 ← 唯一可能被外部输入触发的内存破坏 */
  if (len < 0 || len > 20000) { fprintf(stderr, "词表损坏\n"); goto fail; }

  /* ③ malloc(len + 1) 后必须补 '\0' */
  t->vocab[i][len] = '\0';
```

**`fail:` 标签的作用**：出错时把已经分配的内存全部还回去。

```c
fail:
    fclose(file);
    for (int i = 0; i < vocab_size; i++) {
        if (t->vocab[i] != NULL) free(t->vocab[i]);
    }
    free(t->vocab);
    free(t->vocab_scores);
    return -1;
    /* ★ 只有 i 个 vocab[i] 已经分配成功，所以要遍历整个 vocab_size，
      靠 `!= NULL` 判断哪些是真的分配过的（其余是 malloc 未初始化时的垃圾值，
      不能 free）。 */
```

### 4.5 第 5 段：`encode()`

本文件最核心的函数，五步：

```c
static void encode(Tokenizer *t, const char *text, int bos, int eos,
                   int *tokens, int *n_tokens)
{
    /* ① 懒加载：建 sorted_vocab */
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id  = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    /* 临时缓冲：拼接两个 token 时用 */
    char *str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;
    *n_tokens = 0;

    /* ② 加 BOS */
    if (bos) tokens[(*n_tokens)++] = 1;

    /* ② 加 dummy_prefix（text 非空才加） */
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    /* ③ 逐字符解析 UTF-8 + 查表 + byte fallback */
    for (const char *c = text; *c != '\0'; c++) {
        if ((*c & 0xC0) != 0x80) str_len = 0;    /* 新字符开头 */

        str_buffer[str_len++] = *c;
        str_buffer[str_len]   = '\0';

        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;  /* 还没读完 */

        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            /* ★ byte fallback：拆成逐字节，绝不能跳过 */
            for (size_t i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;
    }

    /* ④ 贪心合并循环 */
    while (1) {
        float best_score = -1e10f;
        int   best_id = -1, best_idx = -1;
        for (int i = 0; i < (*n_tokens - 1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id; best_idx = i;
            }
        }
        if (best_idx == -1) break;

        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) tokens[i] = tokens[i + 1];
        (*n_tokens)--;
    }

    /* ⑤ 加 EOS */
    if (eos) tokens[(*n_tokens)++] = 2;
    free(str_buffer);
}
```

**为什么 `sorted_vocab` 是懒加载**：不是所有程序都需要 `encode`（有的只要 `build` + `decode`），排序 32000 次 `strcmp` 纯属浪费。C 里没有构造函数，"第一次用到时再准备"是标准做法。

**缓冲区大小的推导**：

```text
  max_token_length*2   两个最长 token 拼起来
  +1                   '\0'
  +2                   留点余量，防 max_token_length = 1 时的边界
  ────────────────────
  27*2 + 1 + 2 = 57 字节
```

### 4.6 第 6 段：`decode` 与 `safe_printf`

```c
static char *decode(Tokenizer *t, int prev_token, int token)
{
    char *piece = t->vocab[token];           /* ★ 只读，绝不修改 */

    if (prev_token == 1 && piece[0] == ' ') piece++;   /* 坑 1 */

    unsigned char byte_val = 0;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {  /* 坑 2 */
        piece = (char *)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

static void safe_printf(const char *piece)
{
    if (piece == NULL) return;
    if (piece[0] == '\0') return;
    if (piece[1] == '\0') {                    /* 长度恰好为 1 → 可能是原始字节 */
        unsigned char byte_val = (unsigned char)piece[0];   /* ★ 必须转 */
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    printf("%s", piece);
}
```

**为什么只检查长度恰好为 1 的**：长度 > 1 的一定是正常词元（含 UTF-8 多字节字符，但那些是"词条"而不是"原始字节"）。

### 4.7 自检：必须逐位一致

```c
static int self_test(const Tokenizer *t)
{
    const char *text = "I believe the meaning of life is";
    const int   want[] = { 1, 306, 4658, 278, 6593, 310, 2834, 338 };
    const int   want_n = 8;
    ...
    /* 逐位比对，并打印每个 token 的原文 */
}
```

**为什么把自检做成"启动时自动跑"**：分词器最容易悄悄坏掉。改动 UTF-8 解析、score 初值、`qsort` 比较器中的任何一个，**程序都不会崩溃**，只会输出乱码。有自检就能第一时间发现。

**真实运行结果**：

```text
  输入："I believe the meaning of life is"
  期望：{1, 306, 4658, 278, 6593, 310, 2834, 338}
  实际：{1, 306, 4658, 278, 6593, 310, 2834, 338}

  ✓ 下标 0  id = 1      片段 ".<s>."
  ✓ 下标 1  id = 306    片段 "I"
  ✓ 下标 2  id = 4658   片段 " believe"
  ✓ 下标 3  id = 278    片段 " the"
  ✓ 下标 4  id = 6593   片段 " meaning"
  ✓ 下标 5  id = 310    片段 " of"
  ✓ 下标 6  id = 2834   片段 " life"
  ✓ 下标 7  id = 338    片段 " is"

  ✓✓✓ 自检通过！encode() 与 Llama-2 官方分词器的已知答案完全一致。
```

**自检失败时的排查清单**（程序会自己打印）：

```text
  常见原因：① vocab_size 传错（应为 32000）
            ② best_score 初值不是负大数
            ③ qsort 和 bsearch 用了不同的比较器
```

### 4.8 交互工具

```text
  en <文本>    把文本编码成 token 序列 + 每个 token 的原文片段
  de <id...>   把 token 编号还原成文本
  q            退出
```

**实际使用**：

```text
  > en hello world
    tokens = {1, 29871, 22172, 3186}  （共 4 个 token）
    逐 token 明细：
      0   id=1       score=0.0          [\x0A<s>\x0A]
      1   id=29871   score=-1000000000.0 [ ]
      2   id=22172   score=-21913.0     [hello]
      3   id=3186    score=-2927.0      [ world]
    还原为文本：" hello world"

  > de 1 306 4658 278 6593 310 2834 338
    还原结果："
<s>
I believe the meaning of life is"
```

---
 

**验证自检**：

```bash
cd LLM.C
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day09 days/day09_tokenizer.c -lm
./day09 <<< "q"
# 启动时必须打印：
#   ✓✓✓ 自检通过！encode() 与 Llama-2 官方分词器的已知答案完全一致。
```

**验证在 `days/` 下也能跑**：

```bash
cd days && ./day09 <<< "q"      # 自动找 ../data/tokenizer.bin
```

**试试交互模式**：

```bash
./day09 <<EOF
en Once upon a time
de 1 9038 2501 263 931
q
EOF
```

---
 

##  常见错误

### 1. `best_score` 初值写成 `0.0f`

**症状**：**不崩溃、不报错，只是结果完全错**。编码停在一字符一 token。

```c
  /* ✗ 错误 */
  float best_score = 0.0f;

  /* ✓ 正确 */
  float best_score = -1e10f;
```

**验证**：编码结果必须和 `{1, 306, 4658, 278, 6593, 310, 2834, 338}` 逐位一致。

**检查**：问自己"Llama-2 的 score 是正数还是负数？"

### 2. `vocab_size` 传错

**症状**：词表全是错位的乱码，编码结果毫无意义。

```c
  /* ✗ 硬编码一个随便的数 */
  build_tokenizer(&t, path, 30000);

  /* ✓ 从 Config 读，或者用 Llama-2 的 32000 */
  build_tokenizer(&t, path, 32000);
```

**检查**：`tokenizer.bin` 只有 32000 组记录，循环次数多了会读到文件末尾（`fread` 返回 0），少了就丢掉末尾的词条。

### 3. `qsort` 和 `bsearch` 用不同的比较器

**症状**：查表时好时坏，偶尔查到错的 id。

```c
  /* ✗ 排序用 strcmp，查找用包装函数 —— 未定义行为 */
  qsort(v, n, sizeof(TokenIndex), cmp_by_str);
  TokenIndex *res = bsearch(&k, v, n, sizeof(TokenIndex), cmp_by_something_else);

  /* ✓ 两边用同一个 */
  qsort(v, n, sizeof(TokenIndex), compare_tokens);
  TokenIndex *res = bsearch(&k, v, n, sizeof(TokenIndex), compare_tokens);
```

### 4. `len` 没做上界检查（**安全漏洞**）

**症状**：如果文件损坏或被恶意构造，`len` 可能是 1000000，`fread` 会写穿缓冲区。

```c
  /* ✗ 危险 */
  t->vocab[i] = (char *)malloc(len + 1);
  fread(t->vocab[i], len, 1, file);

  /* ✓ 安全 */
  if (len < 0 || len > MAX_TOKEN_LEN) {   /* MAX_TOKEN_LEN = 256 */
      fprintf(stderr, "第 %d 条 len = %d 非法，文件已损坏\n", i, len);
      goto fail;
  }
```

**检查**：这是本文件**唯一可能被外部输入触发的内存破坏**。加载任何来自网络的二进制文件都要做这个检查。

### 5. 忘记 `t->vocab[i][len] = '\0'`

**症状**：随机崩溃，或者打印出超长的乱码。

**原因**：`malloc` 返回的内存内容是**垃圾值**，没有 `'\0'` 结尾时 `strcmp` / `printf` 会一直读到越界。

**修法**：`malloc(len + 1)` 的那多出来的一格就是留给 `'\0'` 的，别忘了写。

### 6. `byte_pieces` 每字节只占 1 格

**症状**：`decode` 出来的单字节 token 是乱码。

```c
  /* ✗ 错误 */
  for (int i = 0; i < 256; i++) t->byte_pieces[i] = (unsigned char)i;

  /* ✓ 每字节 2 格：内容 + '\0' */
  for (int i = 0; i < 256; i++) {
      t->byte_pieces[i * 2]     = (unsigned char)i;
      t->byte_pieces[i * 2 + 1] = '\0';
  }
```

**原因**：`printf("%s")` 要求 `'\0'` 结尾。256 个字节紧密排列的话，第 2 个字节就被当成第 1 个的结尾了。

### 7. `sprintf` 拼接 token 时撑爆缓冲区

**症状**：长句子崩溃，或输出里出现乱码。

```c
  /* ✗ 危险 */
  char pair[32];
  sprintf(pair, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);

  /* ✓ 安全 */
  char pair[256];
  snprintf(pair, sizeof(pair), "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
```

**原因**：两个 `max_token_length = 27` 的 token 拼起来是 54 字节，32 格的缓冲区直接写穿。

### 8. UTF-8 解析漏了 `str_len < 4` 保护

**症状**：遇到损坏的 UTF-8 输入（比如以 `0x80` 开头的孤立字节）时崩溃或产生堆溢出。

```c
  /* ✗ 危险 */
  if ((*(c + 1) & 0xC0) == 0x80) continue;

  /* ✓ 安全 */
  if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;
```

**原因**：UTF-8 最多 4 字节。损坏的序列里多余的 `10xxxxxx` 会让 `str_len` 无限增长，越过 `malloc` 的边界。这是真实存在的攻击面。

### 9. `isprint` / `isspace` 直接传 `char`

**症状**：某些 libc 实现上崩溃；glibc 上可能"恰好没事"。

```c
  /* ✗ 危险 */
  if (!(isprint(piece[0]) || isspace(piece[0]))) return;

  /* ✓ 安全 */
  unsigned char b = (unsigned char)piece[0];
  if (!(isprint(b) || isspace(b))) return;
```

**原因**：`char` 是有符号的，`0x80`~`0xFF` 变成 `-128`~`-1`，`ctype.h` 的查找表以负数下标访问 → 越界。

### 10. `fail:` 路径忘了 `fclose`

**症状**：文件描述符泄漏，反复调用 `build_tokenizer` 会耗尽 fd。

```c
  fail:
      /* ★ 忘了 fclose(file) 会漏掉一个 fd */
      for (int i = 0; i < vocab_size; i++) { if (t->vocab[i]) free(t->vocab[i]); }
      free(t->vocab); free(t->vocab_scores);
      return -1;
```

---
 
