/* ============================================================================
 *  Day 9 · 让计算机读懂一句英语
 *  ---------------------------------------------------------------------------
 *  ★ 今天按"现象 → 推导"的顺序走：
 *
 *    ① 为什么需要      计算机只会处理整数，文字必须先变成一串整数；
 *                      而且要变得"好"：太碎则序列太长，太粗则无法泛化
 *    ② 是什么          BPE：从 256 个单字节出发，反复合并最常一起出现的一对
 *    ③ 为什么是这种形式  为什么要特殊 token、为什么要 byte fallback、
 *                      为什么查表用二分而不是线性
 *    ④ 用 C 手写        encode / decode / bsearch / UTF-8 位运算
 *    ⑤ 在整体流程里的位置 有了 token id，剩下的就是"一个整数 → 288 个数字"
 *
 *  学习目标：
 *    1. 能说清"必须分词"的两个方向的理由：一个字符一个整数 → 序列太长；
 *       一整句一个整数 → 完全无法泛化到新句子
 *    2. 手写 BPE（Byte Pair Encoding）：从 256 个字节出发，
 *       反复合并 score 最高的相邻对，理解 score 就是"合并优先级"
 *    3. 能手工演示 "low lower lowest" 的三轮合并，并解释 score 为什么不等于频次
 *    4. 说清三个格式细节：BOS=1 / EOS=2 / <unk>=0 的职责；
 *       byte fallback 为什么是"字节值 + 3"；为什么永远不会丢信息
 *    5. 读懂 tokenizer.bin 的二进制格式：
 *       max_token_length(int) + 32000 组 (score:float, len:int, bytes[len])
 *    6. 掌握 qsort + bsearch 二分查找，把词表查找从 O(n) 降到 O(log n)
 *    7. 精读 encode()：dummy_prefix 前缀空格、UTF-8 手工解析、
 *       贪心合并 while 循环；精读 decode() 与 safe_printf() 的三个坑
 *
 *  新引入的 C 语法：qsort / bsearch、函数指针比较器、结构体数组排序、
 *                    UTF-8 位运算 ((*c & 0xC0) != 0x80)、%02hhX 格式化、
 *                    sprintf 拼串、malloc/free 大量小对象、char* 指针数组
 *  前置知识：Day 3（函数与分层）、Day 4（指针、指针数组、函数指针）、
 *            Day 5（字符串、结构体、文件 IO、sprintf/sscanf）、
 *            Day 8（mmap 打开模型文件）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day09 days/day09_tokenizer.c -lm
 *  运行：  ./day09                     （交互模式，在 LLM.C/ 下运行）
 *          ./day09 data/tokenizer.bin  （手动指定路径）
 *          ./day09 ../data/tokenizer.bin（在 days/ 下运行）
 *
 *  【验收】启动时内置自检必须打印 ✓：
 *          "I believe the meaning of life is"
 *            → {1, 306, 4658, 278, 6593, 310, 2834, 338}
 *          （期望值来自 Llama-2 官方分词器，数字必须一位不差）
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* ===========================================================================
 * 开场推导：一句英语，怎么变成一串模型能吃的整数
 * ===========================================================================
 *
 *  ---------------------------------------------------------------------
 *  ① 【为什么需要分词】模型的第一步是矩阵乘法，它只认整数下标
 *  ---------------------------------------------------------------------
 *      你敲了一句话：
 *
 *          "I believe the meaning of life is"
 *
 *      它在你眼里是 35 个字符。但模型拿到文本后的第一个动作是：
 *
 *          matmul(s->logits, x, w->wcls, dim, vocab_size);
 *
 *      这是一次矩阵乘法，w->wcls 是一张 (dim, vocab_size) = (288, 32000) 的表，
 *      它要从表里**按整数下标**取一行。所以"文本"必须先变成整数。
 *
 *      问题是：变成什么样的整数？
 *
 *      【方案一】一个字符一个整数（字符级）
 *          unbelievable → u n b e l i e v a b l e = 12 个 token
 *          优点：词表极小（256 个），任何文本都能编码。
 *          缺点：序列太长。上下文窗口是有限的（这里 seq_len = 256），
 *                128 个单词的短故事就要 700 多个 token，
 *                而且每个 token 只有一个字符，模型要学的东西成倍增加。
 *
 *      【方案二】一整句一个整数（句级）
 *          "I believe the meaning of life is" → 1 个 token
 *          优点：序列极短。
 *          缺点：彻底不能泛化。训练时见过的句子之外，一个新句子
 *                在词表里查不到，就只能丢掉或报错。
 *                模型从没见过任何"部分句子"，学不到任何语言规律。
 *
 *      【BPE 的位置】在两个极端之间找一个可泛化的中间点：
 *          常见片段合并成一个 token，罕见片段退化成几个 token。
 *          常用词 1 个 token，生僻词自动拆成 2~4 个 —— 长度自适应，
 *          而且**任何字节都不会丢**。
 *
 *  ---------------------------------------------------------------------
 *  ② 【BPE 是什么】从 256 个单字节出发，反复合并最常一起出现的一对
 *  ---------------------------------------------------------------------
 *      一句话：**用合并次数当优先级，反复合并得分最高的一对相邻片段。**
 *
 *          第 0 轮（起点）：256 个单字节 token，任何文本都能表示
 *                ↓ 统计"哪两个字节挨得最多"
 *          第 1 轮：合并出现最多的那一对 → 词表 +1
 *                ↓ 再统计（注意：统计的是**合并后的新片段**）
 *          第 2 轮：再合并出现最多的那一对 → 词表 +1
 *                ↓ ...
 *          第 N 轮：直到达到 32000 个条目为止
 *
 *      训练阶段做的事就是一遍遍统计 + 合并，把词表和 score 表存成
 *      tokenizer.bin。推理阶段（今天）完全不需要训练：
 *      按同一套规则**反过来**走一遍 —— 不断找"得分最高的相邻对"合并，
 *      直到没有任何一对可以合并。
 *
 *  ---------------------------------------------------------------------
 *  ③ 【为什么要有特殊 token】模型得知道"句子从哪开始、到哪结束"
 *  ---------------------------------------------------------------------
 *      词表里最前面几个不是词，是"标点符号级别的约定"：
 *          id 0 = <unk>   未知 / 占位（正常编码流程里几乎不会出现，
 *                           因为 byte fallback 保证任何字节都能表示）
 *          id 1 = <s>     BOS = 1，句子开头标记（begin of sequence）
 *          id 2 = </s>    EOS = 2，句子结尾标记（end of sequence）
 *
 *      为什么必须有 BOS：训练时每一篇文章前面都带 <s>，
 *          位置编码（RoPE）也是从"第 0 个位置"开始数的。
 *          推理时如果漏掉 BOS，第一个词就被当成第 1 个位置，
 *          所有位置全错一位，输出立刻变得莫名其妙。
 *
 *      为什么必须有 EOS：**模型是靠它知道该停了**。
 *          生成循环每步都在问"下一个词是什么"，
 *          模型采到 id=2 时就意味着"这句话说完了"，
 *          整段文本在训练数据里就是以 </s> 结尾的。
 *          没有 EOS，模型就只能一直写、直到撞上 seq_len 上限。
 *
 *  ---------------------------------------------------------------------
 *  ④ 【为什么要有 byte fallback】保证永远不丢信息
 *  ---------------------------------------------------------------------
 *      词表是有限的，一定会有词表里没有的字符（人名、emoji、拼写错误、
 *      混排的多种文字）。此时**绝不能丢**，只能降级：
 *
 *          整个字符查不到 → 拆成单字节，一个字节一个 token
 *          token_id = (unsigned char)byte + 3
 *
 *      那个 +3 来自格式约定：词表前 3 个是 <unk>/<s>/</s>，
 *      256 个单字节 token 恰好从 id=3 排到 id=258。
 *
 *      ★ 这是今天最重要的工程性质：
 *        **encode() 永远不会失败、永远不会丢字节。**
 *        最坏情况（一串随机二进制）只是 token 数量变多而已。
 *
 *  ---------------------------------------------------------------------
 *  ⑤ 【为什么用二分查找】因为每轮合并都要查几千次
 *  ---------------------------------------------------------------------
 *      encode 的贪心合并循环里，每一轮都要为**每一对相邻 token**
 *      查一次词表。句子长一点，一轮就是几千次查询；
 *      循环还要跑几十轮，总查询量上万。
 *
 *      32000 个元素线性扫 = 32000 次 strcmp；二分只要 log2(32000) ≈ 15 次。
 *      差 2000 多倍，而且这个差距随词表增大而拉大。
 *      前提是：**排序和查找必须用同一个比较器**，
 *      所以 TokenIndex 把 (字符串, 原编号) 打包成可排序的单元一起搬。
 *
 *  ---------------------------------------------------------------------
 *  ⑥ 【今天在整体流程里的位置】
 *  ---------------------------------------------------------------------
 *      有了 token id，剩下的问题就只剩一个：
 *
 *          一个整数 id
 *              │
 *              ├─ 正向：w->token_embedding_table[id] → 288 个数字（Day 5 读到的表）
 *              └─ 反向：decode() → 人类看得懂的字符
 *
 *      Day 8 备好了权重（嵌入表就在里面），今天补上"文字 ⇄ 编号"这一环，
 *      Day 12 就能把整条链路接上：文本 → id → 288 个数字 → forward。
 * ========================================================================*/

/* ssize_t / isprint / isspace 属于 POSIX 与 C 标准库，
 * -std=c11 严格模式下 ssize_t 需要先定义 _POSIX_C_SOURCE。 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>   /* qsort / bsearch / malloc / free / abs */
#include <string.h>   /* strcmp / strlen / strncpy */
#include <stdint.h>   /* int8_t */
#include <ctype.h>    /* isprint / isspace */
#include <math.h>     /* fabsf（自检里比对浮点分数用） */

#define DEFAULT_TOKENIZER "data/tokenizer.bin"      /* 在 LLM.C/ 下运行时的默认路径 */
#define FALLBACK_TOKENIZER "../data/tokenizer.bin"  /* 在 days/ 下运行时的兜底路径 */

/* ===========================================================================
 * 第 1 段：为什么需要分词器
 * ===========================================================================
 *
 *  你敲了一句话：
 *
 *      "I believe the meaning of life is"
 *
 *  它在你眼里是 35 个字符。但模型的第一步是：
 *
 *      matmul(s->logits, x, w->wcls, dim, vocab_size);
 *
 *  这是一次矩阵乘法，w->wcls 是一张 (dim, vocab_size) = (288, 32000) 的表。
 *  它要从表里**按整数下标**取一行：wcls[row] 的第 row 行 = 第 row 个词的分数。
 *
 *  ★ 所以在"文本"和"矩阵乘法"之间，必须有一个翻译官：
 *
 *      文本（人类）              分词器                 整数（机器）
 *      "bel" + "ieve"   ──▶   BPE 查表 + 合并   ──▶   4658
 *      "the"             ──▶   词表里有            ──▶   278
 *
 *  这个翻译官就是 **tokenizer（分词器）**。它做两件事：
 *      encode()：文本 → token id 序列（正向，送进模型）
 *      decode()：token id 序列 → 文本（反向，从模型输出还原成人话）
 *
 *  ★ 词表（vocabulary）就是"所有合法的 token 的清单"。
 *    Llama-2 有 32000 个条目，编号 0 ~ 31999。
 *    前 3 个是特殊的：
 *        id 0 = <unk>   未知 / 占位
 *        id 1 = <s>     BOS，句子开头标记（begin of sequence）
 *        id 2 = </s>    EOS，句子结尾标记（end of sequence）
 *    第 4 个开始，id 3 ~ 258 是 256 个**单字节 token**：
 *        id 3 = <0x00>  字节 0x00
 *        id 4 = <0x01>  字节 0x01
 *        ...
 *        id 258 = <0xFF> 字节 0xFF
 *    ★ 这个"id = 字节值 + 3"的排布是 byte fallback 机制的基础，
 *      encode() 里那个 +3 就是这么来的（后面第 5 段细讲）。
 *
 *  ★ 为什么不用"一个词一个 id"（比如 32000 常用词）？
 *    因为会遇到没见过的词（人名、专业术语、拼写错误），
 *    一旦词表里没有，就只能整个丢掉或报错，信息全失。
 *    BPE 的解法：**永远不丢字节**。任何字符都能拆成单字节 token 兜底，
 *    代价只是变长了几个 token，但信息一点不丢。
 * ========================================================================*/

/* ===========================================================================
 * 第 2 段：BPE（Byte Pair Encoding）原理
 * ===========================================================================
 *
 *  BPE 的思想只有一句话：**从最小的单位开始，反复合并最常一起出现的相邻对。**
 *
 *  拿 "low lower lowest" 举例（空格用 □ 表示）：
 *
 *  ---- 第 0 轮：全部拆成单字符（8 个 token）--------------------------------
 *      l □ o w □ l o w e r □ l o w e s t
 *      ①□②w   统计相邻对出现次数：
 *      l+□ = 2 次   □+l = 2 次   w+□ = 2 次   l+o = 2 次
 *      o+w = 2 次   w+e = 1 次   r+□ = 1 次   s+t = 1 次 ...
 *      ★ 并列最高的是 2 次，随便挑一个（按 score 表决定），
 *        这里假设训练时选中的是 "l o" → "lo"
 *
 *  ---- 第 1 轮：合并 l+o → lo --------------------------------------------
 *      l □ o w □ lo w e r □ lo w e s t          8 个 → 6 个
 *      再统计：□+lo = 2, lo+w = 2 ...
 *
 *  ---- 第 2 轮：合并 □+lo → □lo ------------------------------------------
 *      l □lo w □lo w e r □ lo w e s t           6 个 → 5 个
 *
 *  ---- 第 3 轮：合并 "lowe" （l+o+w+e）→ "lowe" --------------------------
 *      实际上 BPE 是**两两合并**，一轮只合并一种 pair：
 *      lo+w → low 之后是  l □lo w □lo w e r □ low e s t
 *      再 w+e → we：   l □lo w □lo we r □ low es t
 *      不断重复，直到没有任何 pair 的频次达到合并门槛。
 *
 *  最终词表里会有：l  □  o  w  lo  low  □lo  lowe  lower  □lower  ...
 *  越长的片段 score 越高（越少见、越长）。
 *
 *  ★ 关键设计：score 不是"频次"，而是**负的合并序号**！
 *
 *      vocab.bin 里存的是：  " the"  score = -19
 *                            " of"   score = -51
 *                            " and"  score = -1000（很后面才合并进来）
 *                            " believe" score = -4399
 *
 *    越负 = 越晚被合并 = 在训练语料里出现得**越少**。
 *    编码时的规则就是：**优先合并 score 最大的（也就是最接近 0、最先学会的）**。
 *    这样的好处：编码结果在不同分词版本之间保持稳定（早学的规则优先）。
 *
 *  ★ 那张"合并顺序表"是怎么来的？
 *    训练阶段统计整个语料里每一对相邻符号的出现频率，
 *    从最高到低依次记录合并顺序，训练完把词表和顺序一起存成 tokenizer.bin。
 *    推理阶段（也就是今天）完全**不需要训练**，只需要按表查表 + 合并。
 * ========================================================================*/

/* 一个"字符串 → 词表编号"的索引项
 * 为什么要有它：我们需要按**字符串**查找，但词表天然是按**顺序**存的。
 * 这个结构把 (字符串, 编号) 打包成一个可排序的单元。 */
typedef struct {
    char *str;   /* 指向 Tokenizer.vocab[i]，不复制内容，只是记地址 */
    int   id;    /* 它在词表里的原始编号 */
} TokenIndex;

/* 分词器对象：词表 + 分数 + 排序索引
 * ★ 注意里面**没有任何一个指针指向文件**：
 *   tokenizer.bin 是用 fread 逐条读进来的（因为里面有 32000 个变长字符串，
 *   没法像权重那样整个 mmap 进来）。这就是 Day 8 和 Day 9 的关键区别。 */
typedef struct {
    char        **vocab;         /* [vocab_size] 每个词元的字节串（malloc 出来的） */
    float        *vocab_scores;  /* [vocab_size] 每个词元的合并分数（score） */
    TokenIndex   *sorted_vocab;  /* 按字符串排序的索引，bsearch 用；首次 encode 时才建 */
    int           vocab_size;    /* 词表大小，stories15M / Llama-2 = 32000 */
    unsigned int  max_token_length; /* 最长词元有几个字节（tokenizer.bin 第 1 个 int） */
    unsigned char byte_pieces[512]; /* 256 个单字节串，每个占 2 格（1 字节内容 + '\0'）
                                    * decode() 遇到 <0xXX> 时从这里取回真正的字节 */
} Tokenizer;

/* ===========================================================================
 * 第 3 段：compare_tokens —— 排序与二分查找的比较器
 * ===========================================================================
 *
 *  qsort 和 bsearch 都接受一个"比较器函数指针"，签名必须是：
 *      int cmp(const void *a, const void *b)
 *  返回值约定（C 标准规定）：
 *      < 0   a 排在 b 前面
 *      = 0   a 和 b 等价
 *      > 0   a 排在 b 后面
 *
 *  ★ 我们要按**字符串**排，所以比较器里做 strcmp。
 *    关键一步是那个强制类型转换 ((const TokenIndex*)a)->str：
 *    qsort 传给我们的是"void 指针"，它不知道里面装的是什么，
 *    我们自己知道，所以可以安全地转回来。这就是 void* 的意义：
 *    **类型擦除的万能钥匙**（Day 4 讲过）。
 *
 *  ★ bsearch 要求数组**已经按同一个比较器排好序**。
 *    如果你用 qsort 用 cmp_a 排，却用 bsearch 配 cmp_b 找，
 *    结果是未定义行为 —— 可能查到，可能查不到，可能查到错的。
 *    这是 C 标准库里最隐蔽的 bug 来源之一，排查起来极其痛苦。
 * ========================================================================*/

static int compare_tokens(const void *a, const void *b)
{
    /* a、b 实际上是 TokenIndex*，我们不知道 bsearch/qsort 的具体类型，
     * 所以先转成 const void* 再转成 const TokenIndex*。
     * ★ 写成 ((TokenIndex*)a) 而不是 ((const TokenIndex*)a) 在 -Wall -Wextra
     *   下会丢掉 const 限定，语义上也不对。这里统一用 const。 */
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

/* 在排序好的词表里二分查找一个字符串
 * 输入：const char* str（要找的串）、const TokenIndex* sorted_vocab（已排序）、
 *       int vocab_size（元素个数）
 * 输出：找到返回词表 id，没找到返回 -1
 * 为什么它存在：encode() 每处理一个字符、每检查一对相邻 token 都要查一次表，
 *              32000 个元素线性扫要 32000 次 strcmp，
 *              二分只要 log2(32000) ≈ 15 次，快 2000 多倍。
 *
 * ★ bsearch 的返回值是"命中项的地址"，不是下标。
 *   所以要通过 res->id 反查出原始编号 —— 这正是 TokenIndex 存在的理由：
 *   **排序会打乱顺序，必须把原编号一起带走**。 */
static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size)
{
    /* 构造一个"只有关键字、没有 id"的查找键。
     * ★ 用 = {0} 而不是 { .str = str }：后者的 C99 写法虽然也合法，
     *   但这里明确让编译器把所有未指定字段清零，避免 id 是垃圾值
     *   （compare_tokens 不看 id，所以功能上等价，但清零是好习惯）。 */
    TokenIndex tok;
    tok.str = (char *)str;   /* ★ str 是 const，要转成 char* 才能存进非 const 成员。
                              *   实际不会写入，纯粹为了绕过 const 限制。
                              *   Day 4 讲过：const 只能"流入"不能"流出"。 */
    tok.id  = -1;             /* 比较器用不到，随便填个哨兵值 */

    const TokenIndex *res =
        bsearch(&tok, sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);

    return (res != NULL) ? res->id : -1;
}

/* ===========================================================================
 * 第 4 段：build_tokenizer —— 读 tokenizer.bin
 * ===========================================================================
 *
 *  tokenizer.bin 是一个**纯自定义的二进制格式**，没有魔数、没有版本号，
 *  只能靠"约定"来读。图示（vocab_size = 32000 时）：
 *
 *    字节偏移      内容
 *    ──────────────────────────────────────────────────────────────
 *    0  .. 3       max_token_length (unsigned int, 4 字节) = 27
 *    4  .. 7       [0] score   (float, 4 字节) = 0.0
 *    8  .. 11      [0] len     (int,   4 字节) = 5
 *    12 .. 16      [0] bytes   (5 字节) = "<unk>"
 *    17 .. 20      [1] score = 0.0
 *    21 .. 24      [1] len   = 5
 *    25 .. 29      [1] bytes = "\n<s>\n"     ← 注意 <s> 的字节串带换行！
 *    ...           重复 32000 组，总大小约 433,869 字节
 *    ──────────────────────────────────────────────────────────────
 *
 *  ★ 为什么每条记录是"变长"的（bytes 长度由 len 决定）？
 *    因为词条本身长度不一："the" 3 字节，" believe" 8 字节，
 *    最长的一个 27 字节。定长会导致大量浪费。
 *    代价：**没法用 mmap 一把端上来**（Day 8 的零拷贝在这里失效），
 *    只能用 fread 逐条读，而且每条都要 malloc 一小块。
 *    这也是为什么 tokenizer.bin 只有 434KB 却让程序启动慢了十几毫秒：
 *    32000 次 malloc + 32000 次 fread。
 *
 *  ★ 词表大小为什么要从外面传进来（vocab_size 参数）？
 *    答案很朴素：**文件里根本没存这个数**。
 *        "我真该把 vocab_size 写进 tokenizer 文件里……"
 *    tokenizer.bin 只存了 max_token_length 和 32000 组词条，
 *    没有存"一共有多少组"。于是只能由调用方从模型 Config 里
 *    读出 vocab_size = 32000 再传进来。
 *    **这就是为什么 read_checkpoint 和 build_tokenizer 都传 vocab_size。**
 * ========================================================================*/

/* 构建分词器
 * 输入：Tokenizer* t（输出）、const char* path、int vocab_size（词表大小，从 Config 来）
 * 输出：无（成功时 t 被填满，失败时 t->vocab 为 NULL）
 * 为什么它存在：这是"把二进制文件变成内存里可查的词表"的唯一入口 */
static int build_tokenizer(Tokenizer *t, const char *path, int vocab_size)
{
    t->vocab_size = vocab_size;
    t->sorted_vocab = NULL;   /* 延迟初始化：第一次 encode 时才 malloc + qsort */

    /* 词表和分数各是一块连续数组 */
    t->vocab = (char **)malloc((size_t)vocab_size * sizeof(char *));
    t->vocab_scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (t->vocab == NULL || t->vocab_scores == NULL) {
        fprintf(stderr, "内存不足，无法分配词表（%d 项）\n", vocab_size);
        free(t->vocab);
        free(t->vocab);
        t->vocab = NULL;
        t->vocab_scores = NULL;
        return -1;
    }

    /* ★ byte_pieces 预填 256 个单字节串：
     *   byte_pieces[i*2]     = 字节 i 的值
     *   byte_pieces[i*2+1]   = '\0'  ← 每 2 格存 1 个"单字节 C 字符串"
     *
     *   为什么每字节占 2 格？因为 decode() 返回的是 char*，
     *   printf("%s") 要求它是一段**以 '\0' 结尾的 C 字符串**。
     *   如果把 256 个字节紧密排列，第 2 个字节就会当成第 1 个的结尾，
     *   完全乱掉。所以必须"1 字节 + 1 个 '\0'"交替排列。
     *
     *   ASCII 图（i = 0x41 = 'A'）：
     *     byte_pieces 下标:  [0]  [1]  [2]  [3]  [4]  [5] ...
     *     字节值:           0x00 0x00 0x01 0x00 0x02 0x00 ...
     *     对应字符串:       "\0" "\x01" "\x02" ...
     *     ★ 当 i=0 时，byte_pieces[0] = 0x00 就是 '\0'，
     *       所以 <0x00> 这个 token 还原出来就是一个空串 ——
     *       decode() 里必须提前判 piece[0] == '\0' 才返回。
     */
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2]     = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    /* --- 打开文件 --- */
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "无法打开分词器文件：%s\n", path);
        free(t->vocab);
        free(t->vocab_scores);
        t->vocab = NULL;
        t->vocab_scores = NULL;
        return -1;
    }

    /* --- 读 max_token_length --- */
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "读 max_token_length 失败：%s（文件可能不是分词器）\n", path);
        fclose(file);
        free(t->vocab);
        free(t->vocab_scores);
        t->vocab = NULL;
        t->vocab_scores = NULL;
        return -1;
    }

    /* --- 逐条读 32000 个词元 --- */
    int len = 0;
    for (int i = 0; i < vocab_size; i++) {
        /* fread 返回"读了几组"，每次都期望 1 组。
         * ★ 三个 fread 一个都不能省检查：
         *   文件被截断 / 下载不完整时，少一个字节整个词表就全错位。 */
        if (fread(&t->vocab_scores[i], sizeof(float), 1, file) != 1) {
            fprintf(stderr, "读第 %d 条 score 失败（文件不完整？）\n", i);
            goto fail;
        }
        if (fread(&len, sizeof(int), 1, file) != 1) {
            fprintf(stderr, "读第 %d 条 len 失败（文件不完整？）\n", i);
            goto fail;
        }
        if (len < 0) {
            fprintf(stderr, "第 %d 条 len = %d 非法，文件已损坏\n", i, len);
            goto fail;
        }
        /* malloc(len + 1)：多出来的那 1 格留给结尾的 '\0' */
        t->vocab[i] = (char *)malloc((size_t)len + 1);
        if (t->vocab[i] == NULL) {
            fprintf(stderr, "内存不足（正在分配第 %d 条词元）\n", i);
            goto fail;
        }
        /* fread 返回 size_t，len 是 int，必须转成同类型再比，否则有符号性警告 */
        if (fread(t->vocab[i], 1, (size_t)len, file) != (size_t)len) {
            fprintf(stderr, "读第 %d 条字节串失败（文件不完整？）\n", i);
            goto fail;
        }
        t->vocab[i][len] = '\0';   /* ★ 补结尾标记，否则 strlen/strcmp/printf 全会越界读 */
    }

    fclose(file);
    return 0;

fail:
    /* 出错路径必须把已经分配的内存全部还回去，否则 valgrind 会报一堆泄漏。
     * ★ 注意：只有 i 个 vocab[i] 已经分配成功，所以只释放前 i 个。 */
    fclose(file);
    for (int i = 0; i < vocab_size; i++) {
        if (t->vocab[i] != NULL) free(t->vocab[i]);
    }
    free(t->vocab);
    free(t->vocab_scores);
    t->vocab = NULL;
    t->vocab_scores = NULL;
    return -1;
}

/* 释放分词器
 * 输入：Tokenizer* t
 * 输出：无
 * 为什么它存在：32000 次 malloc 必须配 32000 次 free，
 *              否则跑一次泄漏 434KB，跑 1000 次就是 434MB */
static void free_tokenizer(Tokenizer *t)
{
    if (t->vocab != NULL) {
        for (int i = 0; i < t->vocab_size; i++) {
            if (t->vocab[i] != NULL) free(t->vocab[i]);
        }
        free(t->vocab);
        t->vocab = NULL;
    }
    free(t->vocab_scores);   /* free(NULL) 是合法的空操作，不需要判空 */
    t->vocab_scores = NULL;
    free(t->sorted_vocab);
    t->sorted_vocab = NULL;
}

/* ===========================================================================
 * 第 5 段：encode() —— 本文件最核心的函数
 * ===========================================================================
 *
 *  整个流程五步：
 *
 *    ① 懒加载：第一次调用时 malloc + qsort 建立 sorted_vocab
 *    ② 加 BOS（可选）+ dummy_prefix 前缀空格
 *    ③ 逐字符解析 UTF-8，查词表；查不到就 byte fallback 逐字节降级
 *    ④ 贪心合并循环：反复合并 score 最高的一对相邻 token
 *    ⑤ 加 EOS（可选）+ 释放临时缓冲
 *
 *  ---- 步骤 ②：dummy_prefix 为什么要在最前面加一个空格？ -----------------
 *
 *    Llama-2 的词表里收录的是"词 + 前导空格"的形态（SentencePiece 风格）：
 *
 *        " the"   id=278      而不是 "the"
 *        " of"    id=310
 *        " I"     id=306      ← 大写 I 前面也带空格
 *
 *    这叫 **add_dummy_prefix**。如果用户输入是 "the meaning"，不加前缀就会
 *    查不到 " the"，只能退化成 "th" + "e"，token 数凭空多一倍。
 *    所以 SentencePiece 规定：**任何非空输入前面都先补一个空格**，
 *    相当于告诉模型"这句话前面还有一个词"。这是 Llama 系分词器的
 *    历史包袱，所有用它微调的模型都必须遵守，否则效果会明显下降。
 *
 *  ---- 步骤 ③：UTF-8 手工解析 ------------------------------------------
 *
 *    一个汉字 "中" 在 UTF-8 里是 3 个字节：E4 B8 AD
 *    一个 emoji "🙂" 是 4 个字节：F0 9F 99 82
 *    一个字母 "I" 是 1 个字节：49
 *
 *    UTF-8 的编码规则（首字节决定长度）：
 *
 *      首字节模式        码点范围         后续字节个数
 *      ──────────────────────────────────────────────
 *      0xxxxxxx         U+0000~U+007F    0 个（ASCII，直接单字节）
 *      110xxxxx         U+0080~U+07FF    1 个
 *      1110xxxx         U+0800~U+FFFF    2 个  ← 所有汉字都在这里
 *      11110xxx         U+10000+         3 个  ← 所有 emoji 都在这里
 *
 *      所有**后续字节**都是 10xxxxxx。
 *
 *    判断技巧（今天的核心位运算）：
 *
 *      (*c & 0xC0) != 0x80
 *
 *      0xC0 = 11000000 二进制   取首字节的**最高 2 位**
 *      0x80 = 10000000 二进制   跟"后续字节必须是 10xxxxxx"比较
 *
 *      所以 (*c & 0xC0) != 0x80 等价于"这个字节不是后续字节"
 *      → 意味着它是一个新字符的**首字节**（或者是 ASCII）。
 *      → 这时候要把 str_buffer 清空，重新开始收集一个字符。
 *
 *    ★ 为什么不直接用 wchar_t / mbstowcs？
 *      那样更简单，但会让本程序依赖具体的 locale 设置，
 *      换个系统、换个终端编码就可能行为不同。
 *      手工解析 UTF-8 只有十几行，还顺便让我们看清了字节到底长什么样。
 *
 *  ---- 步骤 ③（续）：byte fallback 为什么是 +3？ --------------------------
 *
 *    查不到整个字符怎么办？**不能丢**！降级成单字节 token：
 *
 *        token_id = (unsigned char)byte + 3;
 *
 *    为什么 +3？因为词表的前 3 个是 <unk> / <s> / </s>，
 *    单字节 token 从 id = 3 开始（id 3 = <0x00>，id 4 = <0x01>，……）。
 *    所以"字节值 + 3"正好映射到那个位置。
 *    ★ 这是靠"约定"而非"计算"建立的关系 —— tokenizer.bin 里
 *      单字节 token 恰好排在 3 ~ 258，build_tokenizer 读的时候
 *      并没有验证这一点，但 Llama-2 的文件格式保证它成立。
 *
 *  ---- 步骤 ④：贪心合并循环 ----------------------------------------------
 *
 *    刚才是"逐字符查表"，结果往往是一个字一个 token（最长）。
 *    接下来反复做同一件事：
 *
 *        每一轮：
 *          1. 遍历所有相邻对 (tokens[i], tokens[i+1])
 *          2. 把它们的字符串拼起来（sprintf "%s%s"）
 *          3. 查这个拼接串在词表里有没有
 *          4. 记录 score 最大的那一对
 *          5. 没有可合并的就退出；否则把它俩换成 best_id，
 *             后面的元素整体**左移一位**（长度 -1）
 *
 *    ASCII 图（合并 tokens[3] 和 tokens[4]）：
 *
 *      合并前: [0][1][2][ 3 ][ 4 ][5][6]
 *      合并后: [0][1][2][ ★ ][5][6]        长度 7 → 6
 *                                       ↑ best_idx = 3
 *      搬运代码（数组左移）：
 *          tokens[best_idx] = best_id;
 *          for (i = best_idx + 1; i < n_tokens - 1; i++)
 *              tokens[i] = tokens[i + 1];
 *          n_tokens--;
 *
 *    ★ 为什么用 best_score = -1e10 当初值？
 *      因为 Llama-2 的 score 全是负数（-19, -51, -4399 ...）。
 *      如果初值写成 0.0f，所有负 score 都比不过 0，一轮都合并不了。
 *      写成 -1e10 意味着"比任何真实 score 都差"。
 *      ★ 顺带一提：像 <unk> 这种特殊 token 的 score 是 **-1000000000.0**
 *        （正好是 -1e10），所以 `> best_score` 的严格大于号保证了
 *        它们永远不会被选中来合并。这是设计上的巧合，不是刻意为之。
 * ========================================================================*/

static void encode(Tokenizer *t, const char *text, int bos, int eos,
                   int *tokens, int *n_tokens)
{
    if (text == NULL) {
        fprintf(stderr, "encode 收到 NULL 文本\n");
        *n_tokens = 0;
        return;
    }

    /* ---- ① 懒加载：建 sorted_vocab -------------------------------------
     * ★ 为什么不在 build_tokenizer 里就排序？
     *   因为有些程序只需要 build + decode（比如只要查词表看某个 id 是啥），
     *   不需要 encode，排序纯属浪费 32000 次 strcmp。
     *   C 里没有构造函数，"第一次用到时再准备"是标准做法。 */
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = (TokenIndex *)malloc((size_t)t->vocab_size * sizeof(TokenIndex));
        if (t->sorted_vocab == NULL) {
            fprintf(stderr, "内存不足，无法建立排序词表\n");
            *n_tokens = 0;
            return;
        }
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];   /* 记地址，不复制字符串 */
            t->sorted_vocab[i].id  = i;             /* ★ 把原始编号一起带走 */
        }
        /* qsort 用 C 库实现（通常快 8~10 倍的混合排序），我们只提供比较器。
         * ★ 第四个参数 sizeof(TokenIndex) 是"元素多大"，
         *   qsort 内部靠它计算第 i 个元素的地址。写错会导致内存错乱。 */
        qsort(t->sorted_vocab, (size_t)t->vocab_size,
              sizeof(TokenIndex), compare_tokens);
    }

    /* 临时缓冲：拼接两个 token 时用。
     * 大小 = max_token_length*2（两个最长 token 拼起来）
     *      + 1（'\0'）
     *      + 2（留点余量，防 max_token_length = 1 时的边界） */
    size_t buf_size = (size_t)t->max_token_length * 2 + 1 + 2;
    char *str_buffer = (char *)malloc(buf_size);
    if (str_buffer == NULL) {
        fprintf(stderr, "内存不足，无法分配拼接缓冲\n");
        *n_tokens = 0;
        return;
    }
    size_t str_len = 0;

    /* ---- 初始化 token 序列 ---- */
    *n_tokens = 0;

    /* ---- ② 加 BOS ---- */
    if (bos) tokens[(*n_tokens)++] = 1;

    /* ---- ② 加 dummy_prefix ---- */
    /* ★ 条件 text[0] != '\0'：空串不能加前缀，
     *   否则 encode("") 会凭空多出一个空格 token。 */
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix < 0) {
            fprintf(stderr, "词表里找不到单个空格，dummy_prefix 失效\n");
        } else {
            tokens[(*n_tokens)++] = dummy_prefix;
        }
    }

    /* ---- ③ 逐字符解析 UTF-8 + 查表 + byte fallback ---- */
    for (const char *c = text; *c != '\0'; c++) {

        /* 遇到"不是后续字节"（首字节或 ASCII）→ 开始一个新字符，清空缓冲 */
        if ((*c & 0xC0) != 0x80) {
            str_len = 0;
        }

        str_buffer[str_len++] = *c;      /* 把这个字节塞进缓冲 */
        str_buffer[str_len]   = '\0';    /* 每一步都补 '\0'，随时可以拿去查表 */

        /* 下一个字节是后续字节（10xxxxxx）→ 还没读完这个字符，继续收集。
         * ★ 加上 str_len < 4 的保护：UTF-8 最多 4 字节，
         *   遇到损坏的序列（多出来的 10xx）时不要无限往缓冲里塞，
         *   否则会越过 buf_size 造成堆溢出。 */
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        /* 到这里，一个完整的 UTF-8 字符已经凑齐了 */
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            /* 命中词表：整个字符作为 1 个 token */
            tokens[(*n_tokens)++] = id;
        } else {
            /* ★ byte fallback：整个字符拆成逐字节的 token。
             *   绝不能"跳过"——跳过去就等于把这个字符从输入里删掉了，
             *   模型会看到一个和原文语义完全不同的句子。 */
            for (size_t i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;   /* 防"孤立的连续字节"把缓冲搞乱 */
    }

    /* ---- ④ 贪心合并循环 ---- */
    while (1) {
        float best_score = -1e10f;   /* ★ 必须是负大数：所有真实 score 都是负的 */
        int   best_id    = -1;        /* 合并后要写入的 token id */
        int   best_idx   = -1;        /* 合并发生的位置（左边的那个 token） */

        /* 遍历所有相邻对，找 score 最高（最接近 0）的一对 */
        for (int i = 0; i < (*n_tokens - 1); i++) {
            /* 把两个 token 的字符串拼起来，查词表。
             * ★ buf_size 保证了拼出来的串一定放得下。
             *   sprintf 会自动补 '\0'，不用我们管。 */
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);

            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

            /* ★ 三个条件缺一不可：
             *   ① id != -1     拼出来的串必须在词表里存在
             *   ② score > best 必须是目前最好的（严格大于，并列时保留先出现的）
             *   ③ 未被排除的特殊 token（score = -1e10）自然会被 ③ 卡掉 */
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id    = id;
                best_idx   = i;
            }
        }

        /* 一对都找不到 → 合并结束 */
        if (best_idx == -1) break;

        /* 合并：best_idx 位置写入新 id，后面的整体左移一位 */
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--;
    }

    /* ---- ⑤ 加 EOS ---- */
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

/* ===========================================================================
 * 第 6 段：decode() 与 safe_printf()
 * ===========================================================================
 *
 *  ---- decode 的两个坑 ----
 *
 *  坑 1：BOS 之后的空格要跳过
 *
 *      encode 时我们在最前面加了个 dummy_prefix 空格，
 *      它对应词表里的 " " 这个独立条目（Llama-2 里是 id 29871，
 *      注意**不是** 3~258 那一段 —— 那段是 <0xXX> 形式的字节 token）。
 *      decode 时如果原样打印，输出就会变成 " I believe..."（多个前导空格）。
 *      所以规则是：**如果上一个 token 是 BOS(1)，就跳过本 token 的前导空格**。
 *
 *          if (prev_token == 1 && piece[0] == ' ') piece++;
 *
 *      ★ 注意 `piece++` 是移动指针而不是改内容 —— vocab[] 里的字符串是共享的，
 *        改内容会污染词表。这是"读别人数据"的基本纪律（Day 4 讲过 const 的意义）。
 *
 *  坑 2：单字节 token 长得像 "<0x0A>"，不能直接打印
 *
 *      词表里 id 3~258 这 256 个条目，存的不是真正的字节，而是
 *      **4 个字符的十六进制记号**："<0x00>"、"<0x0A>"、……
 *
 *      "<0x0A>" 对应的其实是字节 0x0A，也就是 ASCII 的换行符 LF。
 *      如果直接 printf("%s", "<0x0A>")，你会看到字面的 "<0x0A>" 五个字符，
 *      而不是真的换一个行——甚至更糟：如果模型真的生成了一个 0x07 字节，
 *      直接输出会让终端响铃。
 *
 *      所以 decode() 用 sscanf 把这个"十六进制记号"解析回真正的字节：
 *
 *          unsigned char byte_val;
 *          if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
 *              piece = (char*)t->byte_pieces + byte_val * 2;
 *          }
 *
 *      ★ %02hhX 的三个修饰符：
 *        %02   至少 2 位，不足补 0（对应文件里的两位十六进制）
 *        hh    参数是 unsigned char（hh 是 C99 的"单字节修饰符"）
 *        X     大写十六进制
 *      sscanf 返回"成功匹配的项数"，返回 1 才说明格式完全对上了，
 *      返回 0 说明 piece 长得不像 <0xXX>，那它就是一个普通词元，原样返回。
 *
 *  ---- safe_printf 为什么要过滤字符 ----
 *
 *      decode() 返回的 piece 里可能有真正的控制字符：
 *          0x00 空     0x07 终端响铃   0x08 退格   0x1B ESC（会改变终端状态）
 *          0x0A 换行   0x0D 回车     0x09 制表符
 *
 *      其中 ESC(0x1B) 最危险：模型一旦生成它，后面跟着的字符可能被终端
 *      当成"控制序列"解释，甚至清屏。
 *      所以 safe_printf 的规则是：**单字节 token 且既不是可打印字符、
 *      也不是空白字符 → 直接不打印**（返回空操作）。
 *
 *          if (!(isprint(byte_val) || isspace(byte_val))) return;
 *
 *      isprint('a') = true    isprint('\n') = false
 *      isspace('\n') = true   isspace(' ') = true
 *      所以可打印字符 + 空白字符（空格/换行/制表）都放行，
 *      其余（控制字符、 DEL、ESC）全部拦掉。
 *
 *      ★ 注意 isprint / isspace 的参数类型是 int 且代表**字符的 unsigned char 值**。
 *        直接传 char（signed）给负数（0x80 以上的字节）是**未定义行为**，
 *        glibc 的 lookup 表可能越界。必须先转成 unsigned char。
 * ========================================================================*/

/* 把一个 token 还原成它的原始字节串
 * 输入：Tokenizer* t、int prev_token（前一个 token，用于判 BOS）、int token（当前 token）
 * 输出：char* 指向的原始字节（可能是一个字节，也可能是一整串词）
 * 为什么它存在：decode 的"查表 + 两个坑"的实现部分 */
static char *decode(Tokenizer *t, int prev_token, int token)
{
    char *piece = t->vocab[token];   /* ★ 只读，绝不修改这个字符串 */

    /* 坑 1：BOS 后面跟着的空格是 dummy_prefix，跳过它 */
    if (prev_token == 1 && piece[0] == ' ') {
        piece++;
    }

    /* 坑 2：形如 <0x0A> 的单字节 token，解析回真正的字节 */
    unsigned char byte_val = 0;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        /* byte_pieces 里每个字节占 2 格（内容 + '\0'），所以偏移是 byte_val * 2 */
        piece = (char *)t->byte_pieces + byte_val * 2;
    }

    return piece;
}

/* 安全打印一个词元的原文（过滤掉控制字符）
 * 输入：char* piece（decode 的返回值）
 * 输出：无（直接 printf）
 * 为什么它存在：见第 6 段末尾的说明 */
static void safe_printf(const char *piece)
{
    if (piece == NULL) return;         /* 空指针，什么都不做 */
    if (piece[0] == '\0') return;      /* 空串（比如 <0x00> 还原出来的） */

    /* 只有"长度恰好为 1"的 token 才可能是原始字节，长串一定是正常词元 */
    if (piece[1] == '\0') {
        /* ★ 必须转成 unsigned char 再传给 isprint/isspace，
         *   否则 0x80 以上的字节会被当成负数，触发未定义行为。 */
        unsigned char byte_val = (unsigned char)piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;   /* 控制字符、ESC、响铃……一律不打印 */
        }
    }

    printf("%s", piece);
}

/* ===========================================================================
 * 演示区：从这里开始是"给人看"的输出
 * ===========================================================================*/

/* 把 token 序列打印成 {1, 306, ...} 的形式 */
static void print_tokens(const char *label, const int *tokens, int n)
{
    printf("  %s = {", label);
    for (int i = 0; i < n; i++) {
        printf("%s%d", (i > 0) ? ", " : "", tokens[i]);
    }
    printf("}  （共 %d 个 token）\n", n);
}

/* 演示 1：词表速览
 * 输入：const Tokenizer* t
 * 输出：词表规模、特殊 token、单字节 token 区间、最长词元
 * 为什么它存在：先看看手里这份"字典"长什么样，再开始查 */
static void demo_vocab(const Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] 词表速览 —— 手里这份 32000 条目的字典\n");
    printf("========================================================\n");

    printf("  词表大小 vocab_size = %d  （0 ~ %d）\n", t->vocab_size, t->vocab_size - 1);
    printf("  最长词元长度 max_token_length = %u 字节\n", t->max_token_length);

    printf("\n  【前 6 个条目：3 个特殊 token + 3 个单字节 token】\n");
    printf("    %-6s %-12s %14s  %s\n", "id", "score", "内容(转义显示)", "说明");
    printf("    ----------------------------------------------------------------\n");
    const char *names[6] = { "<unk> 未知", "<s>   BOS 开头标记", "</s>  EOS 结尾标记",
                             "<0x00> 字节0x00", "<0x01> 字节0x01", "<0x02> 字节0x02" };
    for (int i = 0; i < 6; i++) {
        /* ★ %-12s 打不可见字符会错位，所以先把控制字符转义成人能读的样子 */
        char safe[32];
        size_t k = 0;
        for (const char *c = t->vocab[i]; *c != '\0' && k < sizeof(safe) - 8; c++) {
            unsigned char ch = (unsigned char)*c;
            if (ch < 0x20 || ch == 0x7F) {
                k += (size_t)snprintf(safe + k, sizeof(safe) - k, "\\x%02X", ch);
            } else {
                safe[k++] = (char)ch;
            }
        }
        safe[k] = '\0';
        printf("    %-6d %-12.1f %-14s %s\n", i, (double)t->vocab_scores[i], safe, names[i]);
    }

    printf("\n  ★ 关键排布（byte fallback 依赖它）：\n");
    printf("      id 0        = <unk>\n");
    printf("      id 1        = <s>     BOS，句首标记\n");
    printf("      id 2        = </s>    EOS，句尾标记\n");
    printf("      id 3 ~ 258  = <0x00> ~ <0xFF>   256 个单字节 token\n");
    printf("      id 259 ~    = 正常词元（\" t\"、\" the\"、\" believe\" ...）\n");
    printf("      所以\"字节值 + 3\"就是单字节 token 的 id。\n");

    /* 找几个有代表性的词元（id 都是从真实词表里查出来的，不是背的） */
    printf("\n  【几个有代表性的词元（注意它们的形态）】\n");
    /* 用 str_lookup 现查，而不是写死 id —— 这样换成别的词表也照样正确 */
    const char *sample_strs[] = { " the", " I", " of", " believe",
                                  " meaning", " life", " is", " " };
    const char *sample_notes[] = {
        "最高频的词（score 最接近 0）", "大写也带前导空格", "高频介词",
        "长一点的常见词",             "更长、更少见",     "常见名词", "高频动词",
        "dummy_prefix 用的单个空格"
    };
    for (int i = 0; i < 8; i++) {
        int id = str_lookup(sample_strs[i], t->sorted_vocab, t->vocab_size);
        if (id < 0 || id >= t->vocab_size) continue;
        printf("    [%-9s] id %-6d score %-12.1f %s\n",
               sample_strs[i], id, (double)t->vocab_scores[id], sample_notes[i]);
    }
    printf("\n  ★ 注意 \" the\"、\" of\"、\" I\" 都带一个前导空格，\n");
    printf("    而单独的空格是一个 id = %d 的独立词元。\n",
           str_lookup(" ", t->sorted_vocab, t->vocab_size));
    printf("    这就是 SentencePiece 的 add_dummy_prefix 风格，encode() 会配合处理。\n");

    /* 找最长词元 */
    int longest_id = 0;
    for (int i = 0; i < t->vocab_size; i++) {
        if (strlen(t->vocab[i]) > strlen(t->vocab[longest_id])) longest_id = i;
    }
    printf("\n  最长的词元：id %d，长度 %zu 字节，内容 [%s]\n",
           longest_id, strlen(t->vocab[longest_id]), t->vocab[longest_id]);
    printf("  ★ max_token_length = %u 就是这样量出来的（文件里已经存好了）。\n",
           t->max_token_length);
}

/* 演示 2：BPE 合并过程可视化
 * 输入：const Tokenizer* t
 * 输出：用**真实词表**跑一遍 encode("the")，逐轮打印合并了什么
 * 为什么它存在：第 2 段讲了原理，这里让它在自己眼前跑一遍。
 *              ★ 下面每一个数字都是从 data/tokenizer.bin 里真读出来的，
 *                不是编的。你可以自己改字符串重跑验证。 */
static void demo_bpe_process(const Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] BPE 合并过程 —— 用真实词表跑一遍 encode(\"the\")\n");
    printf("========================================================\n");

    /* ---- 2a：先看 UTF-8 逐字符查表的结果（还没合并）---- */
    printf("\n  【第 1 步】dummy_prefix + 逐字符查表\n");
    printf("\n");
    printf("    dummy_prefix：str_lookup(\" \") = %d  →  [\"%s\"]  score %.1f\n",
           str_lookup(" ", t->sorted_vocab, t->vocab_size),
           t->vocab[str_lookup(" ", t->sorted_vocab, t->vocab_size)],
           (double)t->vocab_scores[str_lookup(" ", t->sorted_vocab, t->vocab_size)]);
    printf("    ★ 注意这个空格 token 的 id 是 %d，**不是** 259~298 那一段。\n",
           str_lookup(" ", t->sorted_vocab, t->vocab_size));
    printf("      因为它是 SentencePiece 专门为 dummy_prefix 保留的独立条目。\n");

    printf("\n");
    printf("    接着逐字符查表（每个 ASCII 字符单独查一次词表）：\n");
    printf("      字符 't' → str_lookup(\"t\") = %-6d [\"%s\"]  score %.1f\n",
           str_lookup("t", t->sorted_vocab, t->vocab_size),
           t->vocab[str_lookup("t", t->sorted_vocab, t->vocab_size)],
           (double)t->vocab_scores[str_lookup("t", t->sorted_vocab, t->vocab_size)]);
    printf("      字符 'h' → str_lookup(\"h\") = %-6d [\"%s\"]  score %.1f\n",
           str_lookup("h", t->sorted_vocab, t->vocab_size),
           t->vocab[str_lookup("h", t->sorted_vocab, t->vocab_size)],
           (double)t->vocab_scores[str_lookup("h", t->sorted_vocab, t->vocab_size)]);
    printf("      字符 'e' → str_lookup(\"e\") = %-6d [\"%s\"]  score %.1f\n",
           str_lookup("e", t->sorted_vocab, t->vocab_size),
           t->vocab[str_lookup("e", t->sorted_vocab, t->vocab_size)],
           (double)t->vocab_scores[str_lookup("e", t->sorted_vocab, t->vocab_size)]);

    printf("\n    此时 tokens[] = [");
    int single_ids[4] = {
        str_lookup(" ", t->sorted_vocab, t->vocab_size),
        str_lookup("t", t->sorted_vocab, t->vocab_size),
        str_lookup("h", t->sorted_vocab, t->vocab_size),
        str_lookup("e", t->sorted_vocab, t->vocab_size)
    };
    for (int i = 0; i < 4; i++) printf("%s%d", i ? ", " : "", single_ids[i]);
    printf("]\n");
    printf("              = [\"%s\", \"%s\", \"%s\", \"%s\"]   ← 4 个 token\n",
           t->vocab[single_ids[0]], t->vocab[single_ids[1]],
           t->vocab[single_ids[2]], t->vocab[single_ids[3]]);

    /* ---- 2b：真实跑一遍合并循环 ---- */
    printf("\n  【第 2 步】贪心合并循环：每一轮找 score 最高（最接近 0）的一对\n");
    printf("\n");

    /* 用真实的 vocab_scores 跑一遍，完整复现 encode() 的合并阶段 */
    int toks[64];
    int n = 0;
    for (int i = 0; i < 4; i++) toks[n++] = single_ids[i];

    int round = 0;
    while (1) {
        /* 找最佳对（逻辑与 encode() 内部完全一致） */
        float best_score = -1e10f;
        int   best_id = -1, best_idx = -1;
        char  merged[128];
        for (int i = 0; i < n - 1; i++) {
            char pair[128];
            sprintf(pair, "%s%s", t->vocab[toks[i]], t->vocab[toks[i + 1]]);
            int id = str_lookup(pair, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
                strncpy(merged, pair, sizeof(merged) - 1);
                merged[sizeof(merged) - 1] = '\0';
            }
        }
        if (best_idx == -1) {
            printf("    ---- 第 %d 轮：没有任何相邻对能在词表里找到 → 退出循环 ----\n", round);
            printf("\n");
            break;
        }
        printf("    ---- 第 %d 轮 ----\n", round);
        printf("      选中位置 best_idx = %d\n", best_idx);
        printf("      合并前 : ");
        for (int i = 0; i < n; i++) printf("[%d:%s] ", toks[i], t->vocab[toks[i]]);
        printf("\n      拼接串 : \"%s\" + \"%s\" = \"%s\"\n",
               t->vocab[toks[best_idx]], t->vocab[toks[best_idx + 1]], merged);
        printf("      查表   : id = %d, score = %.1f   （当前最高分）\n", best_id, (double)best_score);
        toks[best_idx] = best_id;
        for (int i = best_idx + 1; i < n - 1; i++) toks[i] = toks[i + 1];
        n--;
        printf("      合并后 : ");
        for (int i = 0; i < n; i++) printf("[%d:%s] ", toks[i], t->vocab[toks[i]]);
        printf("\n      token 数 %d → %d（数组左移一位，后面的整体前移）\n\n", n + 1, n);
        round++;
    }

    printf("    ★ 最终结果：4 个单字符 token 被合并成 1 个 token\n");
    printf("      [\" \",\"t\",\"h\",\"e\"]  →  [%d:\"%s\"]\n", toks[0], t->vocab[toks[0]]);
    printf("      4 个 token 变成 1 个，**信息完全没丢**。这就是 BPE 的价值。\n");

    /* ---- 2c：验证 encode() 的输出确实如此 ---- */
    printf("\n  【验证】直接调 encode() 看结果\n");
    int check[64];
    int cn = 0;
    encode((Tokenizer *)t, "the", 0, 0, check, &cn);
    printf("    encode(\"the\", bos=0, eos=0) = {");
    for (int i = 0; i < cn; i++) printf("%s%d", i ? ", " : "", check[i]);
    printf("}\n");
    printf("    ★ 和上面手推的结果一致：%s\n",
           (cn == 1 && check[0] == toks[0]) ? "✓ 完全吻合" : "✗ 不一致！");

    /* ---- 2d：dummy_prefix 的真实作用 ---- */
    printf("\n  【重点】dummy_prefix 到底起了什么作用？\n");
    int with_dp = -1, without_dp = -1;
    with_dp    = str_lookup(" the", t->sorted_vocab, t->vocab_size);
    without_dp = str_lookup("the",  t->sorted_vocab, t->vocab_size);
    printf("    词表里查 \"the\"  → id %d, score %.1f   （裸的 the）\n",
           without_dp, (double)t->vocab_scores[without_dp]);
    printf("    词表里查 \" the\" → id %d, score %.1f   （带前导空格）\n",
           with_dp, (double)t->vocab_scores[with_dp]);
    printf("\n    ★ 两个都在词表里，但 score 差得很远：\n");
    printf("      \"the\"  score = %.1f   ← 合并得**晚**（在语料里作为独立形态出现较少）\n",
           (double)t->vocab_scores[without_dp]);
    printf("      \" the\" score = %.1f   ← 合并得**早**（英语里 the 前面几乎总有空格）\n",
           (double)t->vocab_scores[with_dp]);
    printf("\n    合并循环是\"选 score 最高\"，也就是**选最接近 0 的**。\n");
    printf("    所以它必然选 \" the\" 而不是 \"the\" —— dummy_prefix 保证了这一点。\n");
    printf("\n    ★ 如果去掉 dummy_prefix，\"the\" 会被拆成 \"the\" + \" \",\n");
    printf("      甚至在句中出现 \"inthe\" 这种黏连时彻底失控（词表里没有 \"inthe\"）。\n");
    printf("      dummy_prefix 是 Llama-2 与 GPT 系分词器的核心区别之一。\n");

    /* ---- 2e：score 的极值 ---- */
    printf("\n  【补充】score 到底是什么数？\n");
    float smin = 1e30f, smax = -1e30f;
    int n_neg_big = 0;
    for (int i = 0; i < t->vocab_size; i++) {
        if (t->vocab_scores[i] < smin) smin = t->vocab_scores[i];
        if (t->vocab_scores[i] > smax) smax = t->vocab_scores[i];
        if (t->vocab_scores[i] <= -1e9f) n_neg_big++;
    }
    printf("    最大 score = %.1f   （= 0.0，是 <unk>/<s>/</s> 和单字节 token）\n", (double)smax);
    printf("    最小 score = %.1f   （= -1e9，是各种长度的空白 token）\n", (double)smin);
    printf("    score <= -1e9 的条目共有 %d 个，全是空白 token。\n", n_neg_big);
    printf("\n    ★ 这直接解释了 best_score 初值为什么必须是 **-1e10**：\n");
    printf("      比最小真实 score（-1e9）还要小，才能保证\"第一轮一定能选中某对\"，\n");
    printf("      或者在\"根本不该合并\"时正确地让 best_idx 停在 -1。\n");
    printf("      如果写成 0.0f，因为所有 score ≤ 0，永远不会有一对被选中，\n");
    printf("      编码结果就永远停留在\"一字符一 token\"，句子长度直接爆炸。\n");
}

/* 把一个字节打印成 8 位二进制（教学辅助）
 * 输入：unsigned char c
 * 输出：指向一个 8 字符的字符串（内部静态缓冲，**不可跨次调用保存**）
 * 为什么它存在：UTF-8 的判断全靠看二进制，必须把位摆出来给学员看。
 * ★ 返回内部静态缓冲区是"一次性资源"，只能立刻用掉。
 *   要想长期保存就必须让调用方自己提供缓冲区（传 char* 参数）。
 *   这是 C 里最常见的"隐蔽共享状态"陷阱，Day 4 讲过。 */
static const char *bits8(unsigned char c)
{
    static char buf[16];
    for (int i = 0; i < 8; i++) {
        buf[i] = ((c >> (7 - i)) & 1) ? '1' : '0';
    }
    buf[8] = '\0';
    return buf;
}

/* 演示 3：UTF-8 手工解析
 * 输入：无
 * 输出：ASCII / 中文 / emoji 的字节展开 + 首字节判断
 * 为什么它存在：encode() 里那两行位运算，必须亲眼看字节才记得住 */
static void demo_utf8(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] UTF-8 手工解析 —— encode() 里那两行位运算\n");
    printf("========================================================\n");

    printf("\n  【UTF-8 编码规则：首字节的高位决定有几个后续字节】\n");
    printf("\n");
    printf("    首字节二进制   码点范围          后续字节   例子\n");
    printf("    ------------------------------------------------------------------\n");
    printf("    0xxxxxxx       U+0000~U+007F     0 个       \"I\"  = 0x49\n");
    printf("    110xxxxx       U+0080~U+07FF     1 个       \"é\" = 0xC3 0xA9\n");
    printf("    1110xxxx       U+0800~U+FFFF     2 个       \"中\" = 0xE4 0xB8 0xAD\n");
    printf("    11110xxx       U+10000~          3 个       \"🙂\"= 0xF0 0x9F 0x99 0x82\n");
    printf("\n");
    printf("    ★ 共同点：**所有后续字节都是 10xxxxxx**（高位是 10）。\n");
    printf("      这条性质就是判断\"要不要接着收集\"的依据。\n");

    /* 具体例子 */
    const char *examples[] = { "I", "\xC3\xA9", "\xE4\xB8\xAD", "\xF0\x9F\x99\x82" };
    const char *labels[]   = { "I  (ASCII)", "é (2字节)", "中 (3字节)", "🙂 (4字节)" };

    printf("\n  【逐字节验证 (*c & 0xC0) != 0x80】\n");
    for (int e = 0; e < 4; e++) {
        const unsigned char *s = (const unsigned char *)examples[e];
        int len = 0;
        while (s[len] != '\0') len++;
        printf("\n    %s  共 %d 字节：\n", labels[e], len);
        printf("      ");
        for (int i = 0; i < len; i++) printf("%02X ", s[i]);
        printf("\n");
        for (int i = 0; i < len; i++) {
            unsigned char c = s[i];
            unsigned char hi2 = (unsigned char)(c & 0xC0);
            const char *verdict;
            if (hi2 == 0x80)      verdict = "10xxxxxx → 后续字节，接着收集";
            else if (hi2 == 0xC0) verdict = "110xxxxx → 新字符首字节，清空缓冲";
            else if (hi2 == 0xE0) verdict = "1110xxxx → 新字符首字节，清空缓冲";
            else if (hi2 == 0xF0) verdict = "11110xxx → 新字符首字节，清空缓冲";
            else                   verdict = "0xxxxxxx → ASCII 字符，清空缓冲";
            printf("      第%d字节 0x%02X = %s   & 0xC0 = 0x%02X  %s\n",
                   i, c, bits8(c), hi2, verdict);
        }
        printf("      → encode() 收集到 %d 个字节后去查一次词表。\n", len);
    }

    printf("\n  ★ 为什么 ASCII 字符要特殊对待？\n");
    printf("    ASCII 的 & 0xC0 结果是 0x00，不等于 0x80，所以每遇到一个 ASCII\n");
    printf("    都会重置缓冲 —— 这正是我们要的：一个字母 = 一个字节 = 一个 token。\n");

    printf("\n  ★ 如果去掉 str_len < 4 这个保护会怎样？\n");
    printf("    遇到损坏的 UTF-8（比如一个孤立的 0x80 开头），str_buffer 会一直涨，\n");
    printf("    越过 malloc 分配的边界 → **堆缓冲区溢出** → 可能被恶意输入打成任意代码执行。\n");
    printf("    这不是理论问题，是真实存在的攻击面，所以 C 语言所有字符串 API 都这么小心。\n");
}

/* 演示 4：byte fallback 演示
 * 输入：const Tokenizer* t
 * 输出：一个词表里没有的字符被拆成多个字节 token 的过程
 * 为什么它存在：让"+3"这个魔数变得可见 */
static void demo_byte_fallback(const Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] byte fallback —— 查不到词表时怎么保证不丢信息\n");
    printf("========================================================\n");

    printf("\n  【规则】token_id = (unsigned char)byte + 3\n");
    printf("    因为词表前 3 个是 <unk>/<s>/</s>，单字节 token 从 id=3 开始：\n");
    printf("\n");
    printf("      字节值  →  id  →  词表里的样子\n");
    printf("      -------------------------------------------\n");
    for (int b = 0; b < 5; b++) {
        int id = b + 3;
        printf("      0x%02X    →  %-4d →  [%s]\n", b, id, t->vocab[id]);
    }
    printf("      ...\n");
    printf("      0xFF    →  %-4d →  [<0xFF>]\n", 255 + 3);

    printf("\n  【实验 A】一个词表里**有**的多字节字符：\"中文\"\n");
    printf("\n");
    const char *easy = "\xE4\xB8\xAD\xE6\x96\x87";   /* "中文" 两个汉字 = 6 字节 */
    int toks_easy[64];
    int ne = 0;
    encode((Tokenizer *)t, easy, 0, 0, toks_easy, &ne);
    printf("      输入 \"中文\"（%zu 字节，2 个汉字）\n", strlen(easy));
    printf("      encode 结果：");
    for (int i = 0; i < ne; i++) printf(" %d", toks_easy[i]);
    printf("\n\n");
    printf("      逐 token 分解：\n");
    for (int i = 0; i < ne; i++) {
        /* ★ 先把 dummy_prefix 摘出来单独说，否则它会被误判成"词表命中"。
         *   判据：内容恰好是一个空格，且它是本句的第 0 个 token。 */
        if (i == 0 && strlen(t->vocab[toks_easy[i]]) == 1 &&
            t->vocab[toks_easy[i]][0] == ' ') {
            printf("        [%d] %-5d = [空格]      ← dummy_prefix 前缀，不是正文\n",
                   i, toks_easy[i]);
            continue;
        }
        printf("        [%d] %-5d = [%-8s] ← 词表命中，一个 token 装下整个汉字\n",
               i, toks_easy[i], t->vocab[toks_easy[i]]);
    }
    printf("\n      ★ 32000 词的词表里收录了大量汉字，所以 \"中文\" 不需要 fallback。\n");
    printf("        这也说明 Llama-2 的词表是**多语言**的，中文能用是因为\n");
    printf("        它恰好分到了足够多的汉字条目，不是因为分词器懂中文。\n");

    printf("\n  【实验 B】一个词表里**没有**的字符：emoji \"🙂\"（4 字节 UTF-8）\n");
    printf("\n");
    const char *hard = "\xF0\x9F\x99\x82";   /* 🙂 */
    int toks_hard[64];
    int nh = 0;
    encode((Tokenizer *)t, hard, 0, 0, toks_hard, &nh);
    printf("      输入 \"🙂\"（%zu 字节，1 个字符）\n", strlen(hard));
    printf("      UTF-8 字节序列：");
    for (size_t i = 0; i < strlen(hard); i++) {
        printf(" %02X", (unsigned char)hard[i]);
    }
    printf("\n");
    printf("      encode 结果：");
    for (int i = 0; i < nh; i++) printf(" %d", toks_hard[i]);
    printf("   ← %d 个 token（dummy_prefix 1 个 + 4 个字节 token）\n\n", nh);

    printf("      逐 token 分解：\n");
    for (int i = 0; i < nh; i++) {
        if (i == 0 && strlen(t->vocab[toks_hard[i]]) == 1 &&
            t->vocab[toks_hard[i]][0] == ' ') {
            printf("        [%d] %-5d = [空格]      ← dummy_prefix，不是 fallback\n",
                   i, toks_hard[i]);
            continue;
        }
        unsigned char raw = (unsigned char)(toks_hard[i] - 3);
        printf("        [%d] %-5d = [%-8s] ← 字节 0x%02X  （id = 0x%02X + 3 = %d）\n",
               i, toks_hard[i], t->vocab[toks_hard[i]], raw, raw, toks_hard[i]);
    }

    printf("\n      ★ 这才是 byte fallback 真正发生的样子：\n");
    printf("        1 个字符 → %d 个 token，代价是序列变长\n", nh - 1);
    printf("        但 4 个字节**一个都没丢**。\n");

    printf("\n      【验证 A】decode 还原（用 fwrite 写原始字节）：\"");
    int prev = -1;
    for (int i = 0; i < nh; i++) {
        const char *piece = decode((Tokenizer *)t, prev, toks_hard[i]);
        if (piece[0] != '\0') fwrite(piece, 1, strlen(piece), stdout);
        prev = toks_hard[i];
    }
    printf("\"   ← emoji 完整回来了，证明\"拆而不丢\"\n");
    printf("        肉眼可能看不出变化，但字节流一个不差。\n");

    printf("\n      【验证 B】改用 safe_printf 输出：\"");
    prev = -1;
    for (int i = 0; i < nh; i++) {
        safe_printf(decode((Tokenizer *)t, prev, toks_hard[i]));
        prev = toks_hard[i];
    }
    printf("\"\n");
    printf("        ★ 这里只打出一个空格，emoji **没显示出来**！\n");
    printf("          因为 0xF0/0x9F/0x99/0x82 都不是 isprint 也不是 isspace，\n");
    printf("          被 safe_printf 全拦下了。\n");
    printf("          这不是 bug，是**故意**的：模型如果生成了 ESC(0x1B) 之类\n");
    printf("          的控制字符，放到终端里会让屏幕变形。safe_printf 宁可\n");
    printf("          少显示，也绝不让不可见字节跑到终端去。\n");
    printf("          回到 Day 14：生成结果文件时用的是裸 fwrite，不是 safe_printf。\n");

    printf("\n      ★ 如果 encode 写成\"查不到就跳过\"，模型收到的就是：\n");
    printf("        只有 dummy_prefix 一个 token，等于输入了一个空句子。\n");
    printf("        这就是为什么 fallback 必须是\"拆成字节\"而不是\"丢弃\"——\n");
    printf("        **一个字节都不能少。**\n");
}

/* 演示 5：decode + safe_printf 往返验证
 * 输入：const Tokenizer* t
 * 输出：编码 → 解码 → 原文是否一致
 * 为什么它存在：证明双向可逆（除了 dummy_prefix 那个空格） */
static void demo_roundtrip(const Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] 文本 ⇄ token 双向往返\n");
    printf("========================================================\n");

    const char *samples[] = {
        "I believe the meaning of life is",
        "hello world",
        "Once upon a time, there was a little girl named Lily.",
        "\xE4\xB8\xAD\xE6\x96\x87\xE5\xAD\x97\xE6\xB5\x8B\xE8\xAF\x95",  /* 中文字节测试 */
        "\xF0\x9F\x99\x82\xF0\x9F\xA4\x96",  /* 🙂🤖 走 byte fallback */
    };
    const char *labels[] = { "验收用例", "英文短句", "英文长句",
                             "中文（词表命中）", "emoji（走 byte fallback）" };

    int max_tokens = 512;
    int *toks = (int *)malloc((size_t)max_tokens * sizeof(int));
    if (toks == NULL) {
        printf("  内存不足，跳过本演示。\n");
        return;
    }

    for (int s = 0; s < 5; s++) {
        int n = 0;
        encode((Tokenizer *)t, samples[s], 1, 0, toks, &n);
        if (n > max_tokens) n = max_tokens;

        printf("\n  【%s】%s\n", labels[s], samples[s]);
        printf("    字节数 %zu → token 数 %d （压缩比 %.2f 字节/token）\n",
               strlen(samples[s]), n, (double)strlen(samples[s]) / (n > 0 ? n : 1));

        /* 逐 token 打印原文片段 */
        printf("    %-6s %-8s %-10s %s\n", "下标", "id", "score", "原文片段");
        printf("    --------------------------------------------------------------\n");
        int prev = -1;
        for (int i = 0; i < n; i++) {
            const char *piece = decode((Tokenizer *)t, prev, toks[i]);
            prev = toks[i];
            /* 把控制字符转义显示，避免表格错位（教学演示专用） */
            char shown[40];
            size_t k = 0;
            for (const char *c = piece; *c != '\0' && k < sizeof(shown) - 8; c++) {
                unsigned char ch = (unsigned char)*c;
                if (ch < 0x20 || ch == 0x7F) {
                    k += (size_t)snprintf(shown + k, sizeof(shown) - k, "\\x%02X", ch);
                } else {
                    shown[k++] = (char)ch;
                }
            }
            shown[k] = '\0';
            printf("    %-6d %-8d %-10.1f [%s]\n", i, toks[i],
                   (double)t->vocab_scores[toks[i]], shown);
        }

        /* 用 safe_printf 拼回原文 */
        printf("    decode + safe_printf 还原 → \"");
        prev = -1;
        for (int i = 0; i < n; i++) {
            safe_printf(decode((Tokenizer *)t, prev, toks[i]));
            prev = toks[i];
        }
        printf("\"\n");
    }

    printf("\n  ★ 注意还原出来的那一串 \"\\n<s>\\n\"：\n");
    printf("      这是 id=1 (BOS) 的**真实内容** —— 词表里存的就是三个字节 0x0A 3C 73 3E 0x0A。\n");
    printf("      decode() 只在 prev_token == 1 时跳过**前导空格**，\n");
    printf("      它并不认识 \"<s>\" 这个记号，所以原样打印了出来。\n");
    printf("      ★ 那真正生成文本时怎么处理？Day 14 的 generate() 里：\n");
    printf("          for (int i = 0; i < str_len; i++) {\n");
    printf("              if (i > 0) { decode(...); safe_printf(...); }   ← i==0 时不打印\n");
    printf("              prev_token = token;\n");
    printf("          }\n");
    printf("        它干脆**跳过第 0 个 token**，所以 BOS 永远不会被显示。\n");
    printf("        我们今天的表格故意全打印，是为了让你看清每个 token 的内容。\n");

    free(toks);
}

/* 演示 6：safe_printf 的过滤行为
 * 输入：const Tokenizer* t
 * 输出：各种字节 token 的打印效果对照
 * 为什么它存在：把"为什么要过滤"从理论变成看得见的对比 */
static void demo_safe_printf(const Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [6] safe_printf —— 为什么不能直接打印原始字节 token\n");
    printf("========================================================\n");

    printf("\n  【危险的 token 清单：id 3 ~ 258 是全部 256 个字节】\n");
    printf("    字节     id    isprint  isspace  会不会打印   实际后果\n");
    printf("    ------------------------------------------------------------------\n");

    /* 挑几个有代表性的字节 */
    const unsigned char picks[] = {
        0x00, 0x07, 0x08, 0x09, 0x0A, 0x0D, 0x1B, 0x20, 0x41, 0x7F, 0x80, 0xFF
    };
    const char *effects[] = {
        "什么都不显示", "终端响铃", "删掉前一个字符", "对齐一格（合法）",
        "换行（合法）", "光标回到行首", "★ ESC，转义序列前缀，最危险", "普通空格",
        "字母 A", "DEL", "非 ASCII（UTF-8 后续字节）", "非 ASCII（FF）"
    };

    for (int i = 0; i < 12; i++) {
        unsigned char b = picks[i];
        int id = b + 3;
        int printable = isprint(b);
        int space     = isspace(b);
        int will_show = (printable || space) && b != 0x00;
        const char *piece = (const char *)t->byte_pieces + b * 2;
        printf("    0x%02X    %-5d %-8s %-8s  %-12s %s\n",
               b, id, printable ? "是" : "否", space ? "是" : "否",
               will_show ? "会打印" : "跳过", effects[i]);
        (void)piece;
    }

    printf("\n  ★ 0x1B（ESC）为什么最危险：\n");
    printf("      终端看到 ESC [ 3 1 m 会把它解释成\"设置前景色\"，\n");
    printf("      看到 ESC [ 2 J 会清屏。模型只要生成一个 ESC，\n");
    printf("      你正在看的终端就可能花掉。所以必须拦。\n");

    printf("\n  【现场演示：一个含 ESC 的 token 序列】\n");
    /* 手工造一个序列：'<'  '>'  ESC  '['  '3'  '1'  'm'  'O'  'K' */
    int evil[] = { 60, 3 + 0x1B, 3 + '[', 3 + '3', 3 + '1', 3 + 'm', 3 + 'O', 3 + 'K' };
    printf("    token 序列 = {");
    for (int i = 0; i < 8; i++) printf("%s%d", i ? ", " : "", evil[i]);
    printf("}\n");
    printf("    这些拼起来是 %s ESC [ 3 1 m %s O K %s\n", "\"<\">", "\"\"", "\"\"");
    printf("    这正是 ANSI 转义序列 \"<ESC>[31m\"，终端会把它变成红色！\n");

    printf("    用 safe_printf 输出 → \"");
    int prev = -1;
    for (int i = 0; i < 8; i++) {
        safe_printf(decode((Tokenizer *)t, prev, evil[i]));
        prev = evil[i];
    }
    printf("\"   ← ESC 被过滤掉了，剩下的只是几个普通字符。\n");

    printf("\n  用裸 printf 输出同样的内容 → \"");
    prev = -1;
    for (int i = 0; i < 8; i++) {
        /* 这里故意不用 safe_printf，演示危险（但不会真的发出 ESC，
         * 因为 printf 只是把 0x1B 写进 stdout 的缓冲区） */
        const char *piece = decode((Tokenizer *)t, prev, evil[i]);
        if (piece[0] != '\0') fwrite(piece, 1, strlen(piece), stdout);
        prev = evil[i];
    }
    printf("\"\n");
    printf("    ★ 肉眼看不出区别（0x1B 是不可见的），但它在**字节流**里。\n");
    printf("      真正接到终端上时，这一个字节会让整个屏幕变形。\n");
}

/* ===========================================================================
 * 内置自检 —— 必须是 {1, 306, 4658, 278, 6593, 310, 2834, 338}
 * ===========================================================================
* 这是 Llama-2 官方分词器的期望值，数字一位都不能差。
 *  之所以把它做成"启动时自动跑"，是因为分词器最容易悄悄坏掉：
 *  改动 UTF-8 解析、score 初值、qsort 比较器中的任何一个，
 *  程序都不会崩溃，只会输出乱码。有自检就能第一时间发现。
 * ========================================================================*/

static int self_test(const Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [自检] 编码结果必须与 Llama-2 官方分词器逐位一致\n");
    printf("========================================================\n");

    const char  *text = "I believe the meaning of life is";
    const int    want[] = { 1, 306, 4658, 278, 6593, 310, 2834, 338 };
    const int    want_n = 8;

    int toks[64];
    int n = 0;
    encode((Tokenizer *)t, text, 1, 0, toks, &n);

    printf("  输入：\"%s\"\n", text);
    printf("  期望：{");
    for (int i = 0; i < want_n; i++) printf("%s%d", (i > 0) ? ", " : "", want[i]);
    printf("}\n");
    printf("  实际：{");
    for (int i = 0; i < n; i++) printf("%s%d", (i > 0) ? ", " : "", toks[i]);
    printf("}\n\n");

    /* 逐位比对，并打印每个 token 的原文，出错时一眼就能看出是哪一位 */
    int ok = 1;
    int i = 0;
    for (; i < want_n && i < n; i++) {
        const char *piece = decode((Tokenizer *)t, (i > 0) ? toks[i - 1] : -1, toks[i]);
        char shown[24];
        size_t k = 0;
        for (const char *c = piece; *c != '\0' && k < sizeof(shown) - 4; c++) {
            unsigned char ch = (unsigned char)*c;
            shown[k++] = (ch >= 0x20 && ch < 0x7F) ? (char)ch : '.';
        }
        shown[k] = '\0';

        if (toks[i] != want[i]) {
            printf("  ✗ 下标 %-2d 期望 %-6d 实际 %-6d  (%s)\n", i, want[i], toks[i], shown);
            ok = 0;
        } else {
            printf("  ✓ 下标 %-2d id = %-6d 片段 \"%s\"\n", i, toks[i], shown);
        }
    }
    if (n != want_n) {
        printf("  ✗ token 数量期望 %d，实际 %d\n", want_n, n);
        ok = 0;
    }

    printf("\n");
    if (ok) {
        printf("  ✓✓✓ 自检通过！encode() 与官方分词器完全一致。\n");
        printf("         （期望值参考 Llama-2 官方分词器）\n");
    } else {
        printf("  ✗✗✗ 自检失败！词表读错了，或 encode 的逻辑被改坏了。\n");
        printf("         常见原因：① vocab_size 传错（应为 32000）\n");
        printf("                   ② best_score 初值不是负大数\n");
        printf("                   ③ qsort 和 bsearch 用了不同的比较器\n");
    }
    return ok;
}

/* 把一行形如 "1 9038 2501, 263" 的 id 列表解析出来，再用 safe_printf 还原成文本
 * 输入：Tokenizer* t、int* toks（缓冲区）、int cap（缓冲区容量）、
 *       const char* p（待解析的字符串）
 * 输出：无（结果直接 printf 出来）
 * 为什么它存在：交互工具的 "de" 命令和"直接输一串数字"是同一件事，抽出来复用。
 *
 * ★ 关键点：sscanf 的 %n 会把"已消耗的字符数"写进你给的变量，
 *   这个变量必须和"已解析了几个 id"的计数器【分开】。
 *   复用同一个变量的话，第 2 轮就会把第 1 轮的 id 写到错误的下标上，
 *   而且【不会崩溃】——只是还原出来的文本变成乱码，非常难查。 */
static void decode_id_list(Tokenizer *t, int *toks, int cap, const char *p)
{
    int count  = 0;        /* 已解析了几个 id */
    int consumed = 0;      /* sscanf %n 的输出：本次消耗了几个字符 */
    int id = 0;

    while (sscanf(p, "%d%n", &id, &consumed) == 1) {
        /* 先检查容量再写入：★ 越界写会踩坏堆，是真实的安全漏洞 */
        if (count >= cap) {
            printf("  ⚠️ 超过 %d 个 id，只处理前 %d 个\n", cap, count);
            break;
        }
        if (id >= 0 && id < t->vocab_size) {
            toks[count] = id;
        } else {
            printf("  ⚠️ id %d 超出范围（0 ~ %d），跳过\n", id, t->vocab_size - 1);
            toks[count] = -1;
        }
        count++;
        /* ★ 推进指针：消耗 0 个字符会死循环，必须防御性检查 */
        if (consumed <= 0) break;
        p += consumed;
    }

    if (count == 0) {
        printf("  没有解析到任何 token id。格式：de 1 306 4658 278\n");
        return;
    }

    printf("  共 %d 个 token，还原结果：\"", count);
    int prev = -1;
    for (int i = 0; i < count; i++) {
        if (toks[i] >= 0) {
            safe_printf(decode(t, prev, toks[i]));
        }
        prev = toks[i];
    }
    printf("\"\n");
}

/* ===========================================================================
 * 交互工具：文本 → token，以及 token → 文本
 * ===========================================================================*/
static void interactive_mode(Tokenizer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [交互] 文本 ⇄ token 双向工具\n");
    printf("========================================================\n");
    printf("  输入 en <文本>    把文本编码成 token 序列\n");
    printf("  输入 de <id...>   把 token 编号还原成文本\n");
    printf("  输入 q           退出\n");
    printf("========================================================\n");

    char line[4096];
    int *toks = (int *)malloc(512 * sizeof(int));
    if (toks == NULL) {
        printf("  内存不足，无法启动交互模式。\n");
        return;
    }

    while (1) {
        printf("\n> ");
        fflush(stdout);   /* ★ 交互程序必须手动刷缓冲，否则提示符不会显示 */

        /* fgets 读一整行。返回 NULL 说明遇到 EOF（Ctrl-D）。 */
        if (fgets(line, sizeof(line), stdin) == NULL) {
            printf("\n（读到文件结束，退出）\n");
            break;
        }

        /* 去掉行尾的换行符 —— fgets 会把 '\n' 也读进来 */
        size_t len = strlen(line);
        if (len > 0 && line[len - 1] == '\n') line[len - 1] = '\0';
        if (len > 0 && line[len - 1] == '\r') line[len - 1] = '\0';

        if (line[0] == '\0') continue;   /* 空行，跳过 */

        if (line[0] == 'q' && (line[1] == '\0' || line[1] == ' ')) {
            printf("再见。\n");
            break;
        }

        if (strncmp(line, "en ", 3) == 0) {
            /* ---- 文本 → token ---- */
            const char *text = line + 3;
            int n = 0;
            encode(t, text, 1, 0, toks, &n);
            if (n > 512) n = 512;

            print_tokens("tokens", toks, n);
            printf("  逐 token 明细：\n");
            int prev = -1;
            for (int i = 0; i < n; i++) {
                const char *piece = decode(t, prev, toks[i]);
                char shown[40];
                size_t k = 0;
                for (const char *c = piece; *c != '\0' && k < sizeof(shown) - 8; c++) {
                    unsigned char ch = (unsigned char)*c;
                    if (ch < 0x20 || ch == 0x7F) {
                        k += (size_t)snprintf(shown + k, sizeof(shown) - k, "\\x%02X", ch);
                    } else {
                        shown[k++] = (char)ch;
                    }
                }
                shown[k] = '\0';
                printf("    %-4d id=%-6d score=%-11.1f [%-14s]\n",
                       i, toks[i], (double)t->vocab_scores[toks[i]], shown);
                prev = toks[i];
            }
            printf("  还原为文本：\"");
            prev = -1;
            for (int i = 0; i < n; i++) {
                safe_printf(decode(t, prev, toks[i]));
                prev = toks[i];
            }
            printf("\"\n");
            continue;
        }

        if (strncmp(line, "de ", 3) == 0) {
            /* ---- token → 文本 ---- */
            decode_id_list(t, toks, 512, line + 3);
            continue;
        }

        /* 简写：直接输一串数字也当成 de */
        if (line[0] >= '0' && line[0] <= '9') {
            decode_id_list(t, toks, 512, line);
            continue;
        }

        printf("  指令不认识。试试：en hello world   /   de 1 278 310   /   q\n");
    }

    free(toks);
}

/* ===========================================================================
 * 程序入口
 * ===========================================================================*/
int main(int argc, char **argv)
{
    printf("########################################################\n");
    printf("#  Day 9 · 让计算机读懂一句英语\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    /* --- 定位分词器文件 --------------------------------------------------- */
    const char *paths[3];
    int n_paths = 0;
    if (argc > 1 && argv[1] != NULL) paths[n_paths++] = argv[1];
    paths[n_paths++] = DEFAULT_TOKENIZER;
    paths[n_paths++] = FALLBACK_TOKENIZER;

    char chosen[256];
    const char *found = NULL;
    for (int i = 0; i < n_paths; i++) {
        FILE *probe = fopen(paths[i], "rb");
        if (probe != NULL) {
            fclose(probe);
            strncpy(chosen, paths[i], sizeof(chosen) - 1);
            chosen[sizeof(chosen) - 1] = '\0';
            found = chosen;
            break;
        }
        printf("  ✗ 找不到：%s\n", paths[i]);
    }
    if (found == NULL) {
        fprintf(stderr, "\n  ✗✗✗ 三个候选路径都打不开分词器文件：\n");
        for (int i = 0; i < n_paths; i++) fprintf(stderr, "      %s\n", paths[i]);
        fprintf(stderr, "\n  下一步怎么办：\n");
        fprintf(stderr, "    1) 确认你在 LLM.C/ 目录下运行（ls -l data/ 能看到 tokenizer.bin）\n");
        fprintf(stderr, "    2) 或者手动指定：./day09 data/tokenizer.bin\n");
        fprintf(stderr, "    3) tokenizer.bin 应该约 433,869 字节\n");
        return 1;
    }
    printf("  ✓ 找到分词器文件：%s\n", found);

    /* ★ 词表大小必须传 32000：tokenizer.bin 里没存这个数字（原作者的疏忽） */
    Tokenizer t;
    if (build_tokenizer(&t, found, 32000) != 0) {
        fprintf(stderr, "\n  ✗✗✗ 分词器加载失败，请检查文件是否完整\n");
        return 1;
    }
    printf("  ✓ 词表加载完成：%d 个词元\n", t.vocab_size);

    /* --- 自检：先验证，再教学 --------------------------------------------- */
    int ok = self_test(&t);

    /* --- 教学演示 --------------------------------------------------------- */
    demo_vocab(&t);            /* [1] 词表速览 */
    demo_bpe_process(&t);      /* [2] BPE 合并过程 */
    demo_utf8();               /* [3] UTF-8 手工解析 */
    demo_byte_fallback(&t);    /* [4] byte fallback */
    demo_roundtrip(&t);        /* [5] 双向往返 */
    demo_safe_printf(&t);      /* [6] safe_printf 过滤 */

    /* --- 交互 ------------------------------------------------------------- */
    interactive_mode(&t);

    /* --- 释放 ------------------------------------------------------------- */
    free_tokenizer(&t);

    /* ---------- 收尾：小结 ---------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Day 9 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ 为什么分词：模型只认整数下标，文本必须先变成 token id 序列\n");
    printf("  ✓ BPE：从 256 个字节出发，反复合并 score 最高的相邻对\n");
    printf("  ✓ score 是负的合并序号（越负 = 越晚合并 = 越少见）\n");
    printf("  ✓ tokenizer.bin = max_token_length(int) + 32000 × (score, len, bytes)\n");
    printf("  ✓ qsort + bsearch：O(n) → O(log n) ≈ 15 次 vs 32000 次 strcmp\n");
    printf("  ✓ TokenIndex 把\"字符串\"和\"原编号\"打包，才能排序后反查 id\n");
    printf("  ✓ dummy_prefix：任何非空输入前面补一个空格（Llama-2 强制要求）\n");
    printf("  ✓ UTF-8：(*c & 0xC0) != 0x80 判断\"不是后续字节\"= 新字符开始\n");
    printf("  ✓ byte fallback：token_id = (unsigned char)byte + 3，永不丢信息\n");
    printf("  ✓ best_score 初值必须是 -1e10f，因为所有真实 score 都是负的\n");
    printf("  ✓ safe_printf：过滤 isprint 和 isspace 之外的控制字符（尤其 ESC）\n");
    printf("  ✓ decode：%%02hhX + sscanf 把 <0x0A> 还原成真正的字节 0x0A\n");
    printf("\n");
    printf("  自检结果：%s\n", ok ? "✓ 通过" : "✗ 失败");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 为什么 best_score 的初值必须写成 -1e10f？写成 0.0f 会发生什么？\n");
    printf("   2. dummy_prefix 那个空格如果去掉，\"the\" 会被拆成几个 token？\n");
    printf("   3. qsort 排完序之后，为什么不直接用 vocab[i] 查表，偏要建 sorted_vocab？\n");
    printf("\n");
    printf("  ★ 今天的位置：文字和编号之间的翻译官已经就位。剩下的就是\n");
    printf("    \"一个整数 → 288 个数字\"——那是 Day 8 已经切好的嵌入表。\n");
    printf("\n");
    printf("  明日预告 Day 10：除了注意力，一层里还需要什么\n");
    printf("                  rmsnorm / softmax / SiLU-SwiGLU / RoPE\n");
    printf("########################################################\n");

    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day09_exercises.c）
 *
 *  [ ] 1. ★★  手写一个二分查找函数（不要用 bsearch）：
 *          int my_bsearch(const char **sorted, int n, const char *key)
 *          验收：在 7 个元素的数组上找对中位数
 *          在哪儿用得上：str_lookup 的底层就是它
 *
 *  [ ] 2. ★★  手写 utf8_char_count(const char *s)：数出字符串里有几个
 *          UTF-8 字符（不是几个字节）。
 *          验收："中文abc" → 5 个字符 / 8 个字节
 *          在哪儿用得上：估算一句话会产生多少 token 的上界
 *
 *  [ ] 3. ★★★ 模拟一轮 BPE 合并：给定一个字符串数组和一个"分数表"，
 *          只做**一轮**合并（找到最高分的一对合并，其余不动）。
 *          在哪儿用得上：encode() 里 while(1) 循环体的最小版本
 *
 *  [ ] 4. ★★★ 实现 token_id_to_str(const Tokenizer*, int id)：
 *          把一个 token 编号还原成可读字符串（含 <0xXX> 的十六进制展开）。
 *          在哪儿用得上：Day 13 采样器打印 top-10 候选词时要用
 *
 *  [ ] 5. ★★★★ 实现一个"最长匹配优先"的分词器（最长优先匹配 / 最大匹配法），
 *          和 BPE 对比同一句话产生的 token 数差异，并解释为什么 BPE 更高效。
 *          在哪儿用得上：中文分词的经典方法对比，理解 BPE 的优势
 *
 * ==========================================================================*/
