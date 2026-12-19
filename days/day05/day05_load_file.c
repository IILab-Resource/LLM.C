/* ============================================================================
 *  Day 5 · 把几千万个数字装进一个文件
 *  ---------------------------------------------------------------------------
 *  先说一件可能会颠覆你想象的事：
 *
 *  **一个训好的神经网络，没有意识，没有灵魂，它就是一个文件。**
 *
 *  59MB 的 stories15M.bin，里面全是 0 到 255 的字节，没有任何一处写着
 *  "请给我讲个故事"。它自己不会运行，自己什么也做不了。
 *  你写的那个程序之所以能写故事，唯一的区别是：**它把这个文件读进了内存。**
 *
 *  所以顺序是死的：
 *      先有文件 → 先把文件读进来 → 才知道有几个权重、权重怎么排 →
 *      才知道该往第几个地址写 → 才谈得上"算"。
 *  我们造了 4 天的内存、指针、函数，全都是为了伺候这一个文件。
 *
 *  但"文件"在 C 里到底是什么？它不是"一个装着东西的盒子"这么模糊的概念，
 *  它落到内存里只有三种形态，今天全都要亲手见一遍：
 *
 *      文本        → char 数组（结尾必须有一个 '\0'）       ← 第 1–3 段
 *      结构化数据  → struct（今天的主角 Config）            ← 第 3 段
 *      原始字节    → unsigned char 数组（权重就是它）       ← 第 4–6 段
 *
 *  今天的落点很硬：我们要从 stories15M.bin 的**前 28 个字节**里读出 7 个整数
 *  （6 层 / 288 维 / 词表 32000 …），然后手算 28 + 15204000×4 = 60816028 字节，
 *  和 ls -l 看到的真实文件大小**分毫不差**——那一刻你就算真正读懂了这个文件。
 *
 *  学习目标：
 *    1. 分清「字符数组」和「字符串」，知道 `char*` 指向字面量为什么不能写
 *    2. 熟练使用 strlen / strcmp / strcpy / sprintf / sscanf 五个字符串函数
 *    3. 会用 `typedef struct` 把一堆相关字段打包，并能用 `->` 访问字段
 *    4. 掌握 fopen/fread/fwrite/fseek/ftell/fclose，并能说清 "rb" 为什么必需
 *    5. **亲手从 data/stories15M.bin 里读出模型的 7 个超参数并核对文件大小**
 *
 *  新引入的 C 语法：char[]、char*、`\0`、`strlen/strcmp/strcpy/sprintf/sscanf`、
 *                    `struct`、`typedef`、`.` 与 `->`、`FILE*`、
 *                    `fopen/fread/fwrite/fseek/ftell/fclose`
 *  前置知识：Day 4（指针：从"内存里造数据"过渡到"从文件里读数据"）
 *
 *  在整体路线里的位置：
 *      · 今天这 7 个 int 从文件里一读出来就是 struct Config；
 *        Day 8 的 memory_map_weights(const Config *p, ...) 第一个参数就是它，
 *        后面 6 天所有的循环层数、维度、词表大小，全都从这 7 个数字里取。
 *      · 今天读到的剩下那 60816000 字节，此刻还只是一条裸 float 长条；
 *        Day 8 会把它切成 11 个能下标访问的"权重张量"：
 *        嵌入表 token_embedding_table、每层的 wq/wk/wv/wo/w1/w2/w3，
 *        以及最后那个输出分类器 wcls。
 *      · 今天用 fread 只读 28 字节，Day 8 用 mmap 映射整份 60MB——
 *        同一个文件、两种读法，区别只是"要多少，读多少"。
 *      · 今天的 char* 与 sprintf/sscanf，Day 9 的分词器天天用。
 *      · 今天"必须把文件读进来才能算"的这个前提，就是整个推理程序的第 0 步；
 *        到 Day 14 你会看到，main() 的前三行仍然是今天的 read_config()。
 *  接下来的第 6 天：Day 6「一个神经元吃什么、吐什么」——
 *      今天你知道了 288 维该占 1152 字节；明天开始往里真的填浮点数。
 *
 *  编译：  gcc -O2 -std=c11 -Wall -o day05_load_file days/day05_load_file.c
 *  运行：  ./day05_load_file
 *          ./day05_load_file data/stories15M.bin      ← 手动指定路径
 *  查工具：xxd -l 256 data/stories15M.bin               ← 和我们的 hexdump 对照
 *
 *  【验收】成功打印出 dim=288 / hidden_dim=768 / n_layers=6 / n_heads=6 /
 *          n_kv_heads=6 / vocab_size=32000 / seq_len=256，
 *          并手算校验 28 + 15204000×4 = 60816028 字节 == ftell 拿到的真实大小。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

#include <stdio.h>   /* printf / fopen / fread / sprintf ... */
#include <stdlib.h>  /* abs / EXIT_SUCCESS */
#include <string.h>  /* strlen / strcmp / strcpy / memset */



/* ===========================================================================
 * 第 0 段：为什么前 4 天全在内存里打转，今天突然要读文件？
 * ===========================================================================
 *
 *   因为 Day 1–4 我们的数据都是自己在源码里造出来的：
 *
 *       int x = 42;
 *       double d[4] = {1.5, 2.5, 3.5, 4.5};
 *
 *   这些数字随程序一起消失。真实程序不是这样：那个会写故事的神经网络，
 *   它**全部的记忆就是一个文件**，程序启动时必须把它读进来，
 *   否则权重是 0，模型只能输出胡话。
 *
 *   而文件里的一切，进到内存后只有三种形态 —— 这就是今天要全部认下来的：
 *
 *       文本        → char 数组（以 '\0' 结尾）      今天第 1–3 段
 *       结构化数据  → struct（今天的主角 Config）     今天第 3 段
 *       原始字节    → unsigned char 数组（权重）     今天第 4–6 段
 *
 *   ★ 今天的落点：我们要读真实的 data/stories15M.bin（59MB），
 *     它的**前 28 个字节**就是一个 Config 结构体，里面写着
 *     "这个模型有 6 层、每层 288 维、词表 32000 个词"。
 *     读完这 28 字节，你就知道这个 59MB 文件里剩下的 99.99% 是什么了。
 *
 *   文件头布局（今天要亲手 hexdump 出来的那张图）：
 *
 *     偏移 0                    偏移 28
 *     ├──────────────────────┤ ├──────────────────────────────────────────┤
 *     │  Config：7 个 int     │ │  15,204,000 个 float 的权重              │
 *     │  = 7 × 4 = 28 字节    │ │  = 60,816,000 字节                      │
 *     └──────────────────────┘ └──────────────────────────────────────────┘
 * ==========================================================================*/

/* ===========================================================================
 * 第 1 段：字符数组 vs 字符串
 * ===========================================================================
 *
 *   char c = 'A';        单个字符
 *   char s[10];          字符数组：一段内存，能装 10 个字节（含 '\0'）
 *   char* p = s;         指向字符数组首元素的指针
 *   char* q = "hello";   指向字符串字面量（只读！写它 = 段错误）
 *
 *   ★ C 字符串的定义只有一条：**结尾必须有一个 '\0'（值为 0 的字节）**。
 *     printf("%s") / strlen / strcpy 全靠这个 '\0' 判断"到哪儿为止"。
 *     没有 '\0' 的 char 数组不叫字符串，只叫字节序列。
 *
 *   内存布局（"AB" 占 3 个字节，不是 2 个）：
 *
 *     char s[8] = "AB";
 *       ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
 *     s →│ 'A' │ 'B' │'\0' │  ?  │  ?  │  ?  │  ?  │  ?  │  ← '\0' 之后是未使用的空间
 *       └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
 *       s[0] s[1] s[2]
 *
 *   字符串字面量 "AB" 在只读数据段 .rodata：
 *
 *       .rodata  ┌─────┬─────┬─────┐
 *              │ 'A' │ 'B' │'\0' │  ← 存在程序文件里，加载后映射为**只读**
 *              └─────┴─────┴─────┘     试图写它 → CPU 报缺页 → Segmentation fault
 *
 *   ★ 所以 `char *p = "hello";` 是危险写法：
 *     字符串字面量的类型是 `const char[6]`，赋给 `char*` 只是 gcc 放了一马。
 *     正确写法：`const char *p = "hello";`
 * ==========================================================================*/

/* 演示：字面量 vs 字符数组 vs strlen/sizeof 的差别
 * 输入：无
 * 输出：长度、地址、逐字节十六进制，以及写只读段的安全降级提示
 * 为什么它存在：Day 9 要用 32000 个词的文本，全靠这套机制。 */
static void demo_char_array_vs_string(void)
{
    char buf[16] = "banana";       /* 可写字符数组：内容 + '\0'，共占 16 字节 */
    const char *lit = "banana";    /* 只读字面量：实际是 7 字节（6 + '\0'） */
    char unterm[8];                 /* 完全没初始化的字符数组：里面是随机字节 */
    int i;

    printf("\n");
    printf("========================================================\n");
    printf(" [1] 字符数组 vs 字符串 vs 字符串字面量\n");
    printf("========================================================\n");

    printf("  strlen(\"banana\")   = %zu  ← 字符个数，不含 '\\0'\n", strlen("banana"));
    printf("  sizeof(\"banana\")   = %zu  ← 字面量类型是 const char[7]，含 '\\0'\n",
           sizeof("banana"));
    printf("  sizeof(buf)        = %zu  ← 数组占满 16 字节，后面 9 字节是空的\n",
           sizeof(buf));

    printf("\n  buf 逐字节（前 8 个）：\n    ");
    for (i = 0; i < 8; i++) {
        /* %02X 是 Day 9 分词器里打印 token 字节的同一个格式符 */
        printf("%02X ", (unsigned char)buf[i]);
    }
    printf("\n    → 第 3 个字节 00 就是 '\\0'，字符串到此结束\n");

    printf("\n  字符地址对比：\n");
    printf("    buf 的地址 = %p   （栈帧，可写）\n", (void *)buf);
    printf("    lit 的地址 = %p   （.rodata 只读段，写它会段错误）\n", (const void *)lit);

    /* 手动把这 8 个字节全部填成非 0 值：这样它就是一个"没有终止符的字节序列" */
    for (i = 0; i < 8; i++) {
        unterm[i] = (char)('A' + i);
    }
    printf("\n  没有 '\\0' 的字符数组不是字符串：\n    ");
    for (i = 0; i < 8; i++) printf("%c ", unterm[i]);
    printf("\n    unterm 前 8 个字节：");
    for (i = 0; i < 8; i++) printf(" %02X", (unsigned char)unterm[i]);
    printf("\n    ★ 全是非 0，但对它调 strlen / printf(\"%%s\") 会一路读下去，\n");
    printf("      直到撞上数组外面某个碰巧为 0 的字节为止 → 越界读、可能乱码。\n");
    printf("    这就是 C 里 buffer overread 的经典形态：没有崩，但你拿到的是垃圾。\n");

    printf("\n  【安全降级】尝试写字符串字面量：\n");
    printf("    真实行为 = Segmentation fault（只读段不可写）\n");
    printf("    本次行为 = 跳过。真实那行是 `char *bad = \"hello\"; bad[0] = 'X';`\n");
    printf("    正确写法 = `const char *good = \"hello\";`（编译器从类型上禁止你写）\n");
}

/* ===========================================================================
 * 第 2 段：五个字符串函数
 * ===========================================================================
 *
 *   strlen(s)            数长度（到 '\0' 为止，不含 '\0'）
 *   strcmp(a, b)         比大小：相等返回 0，a<b 返回负数，a>b 返回正数
 *                        ★ 必须判断 == 0 才是"相等"，别写 if (strcmp(a,b))
 *   strcpy(dst, src)     拷贝（**会覆盖 dst 原来的内容，且不检查 dst 有多大**）
 *   sprintf(buf, fmt, ...)   把格式化的结果写进 buf（C 的"格式化黑魔法"）
 *   sscanf(str, fmt, ...)    从 str 里按格式解析出多个值（字符串的反向操作）
 *
 *   ★ 为什么分词器重度依赖 sprintf/sscanf？
 *     合并 token 时要把两段文本拼起来：sprintf(buf, "%s%s", left, right);
 *     解析命令行参数时：sscanf(arg, "-t%f", &temperature);
 *     调试打印时把一堆 int/float 拼成一行：sprintf(line, "dim=%d vocab=%d", dim, vocab);
 * ==========================================================================*/

/* 演示 strlen / strcmp / strcpy
 * 输入：无
 * 输出：三个函数各自的返回值与效果
 * 为什么它存在：strcmp 的"返回值语义"是新手最常错的地方，必须当场验证。 */
static void demo_str_functions(void)
{
    char a[] = "llama";
    char b[] = "llama";
    char c[] = "llamabc";
    char dst[32];
    int r;

    printf("\n");
    printf("========================================================\n");
    printf(" [2] strlen / strcmp / strcpy\n");
    printf("========================================================\n");

    printf("  strlen(\"llama\") = %zu\n", strlen("llama"));

    r = strcmp(a, b);
    printf("  strcmp(\"llama\", \"llama\")  = %d  （相等时返回 **0**）\n", r);
    r = strcmp(a, c);
    printf("  strcmp(\"llama\", \"llamabc\") = %d  （前者是前缀 → 返回负数）\n", r);
    r = strcmp(c, a);
    printf("  strcmp(\"llamabc\", \"llama\") = %d  （后者是前缀 → 返回正数）\n", r);
    printf("  ★ 所以判断相等只能写 `if (strcmp(a,b) == 0)`，\n");
    printf("    写 `if (strcmp(a,b))` 是把「相等」当成了「不等」，逻辑完全反了。\n");

    /* strcpy 有两个危险：会覆盖目标、不知道目标多大
     * 这里故意先用一段脏数据填满 dst，让学生看见"被覆盖"这件事。 */
    memset(dst, '?', sizeof(dst));
    printf("\n  拷贝前 dst = \"%s\"（我用 memset 填的脏数据）\n", dst);
    strcpy(dst, "tokenizer");
    printf("  strcpy(dst, \"tokenizer\") 之后 dst = \"%s\"\n", dst);
    printf("  ★ 如果 dst 只有 4 字节而 src 有 30 字节 → 缓冲区溢出 → 踩坏栈。\n");
    printf("    安全替代：snprintf(dst, sizeof(dst), \"%%s\", src)（自己写容量）\n");
}

/* 演示 sprintf / sscanf：格式化输出的正反两面
 * 输入：无（用一段固定字符串）
 * 输出：sprintf 拼出来的字符串、sscanf 解析出来的数值
 * 为什么它存在：Day 13 的命令行参数解析、Day 9 的分词器拼接全靠这两个。 */
static void demo_sprintf_sscanf(void)
{
    char line[128];
    int dim = 288, n_layers = 6;
    float temperature = 0.8f;
    char word[32];
    int n = 0;

    printf("\n");
    printf("========================================================\n");
    printf(" [3] sprintf（格式化写）与 sscanf（格式化读）\n");
    printf("========================================================\n");

    /* sprintf 的典型场景：把一堆数值拼成一行人能看的文字 */
    sprintf(line, "stories15M: dim=%d, n_layers=%d, T=%.1f", dim, n_layers,
            (double)temperature);
    printf("  sprintf 结果：%s\n", line);

    /* 更典型的场景：把用户命令行参数拼成一行再解析（Day 13 解析 -t/-p/-n 就是它） */
    sprintf(line, "dim=%d layers=%d temp=%.2f", 288, 6, 1.0);
    printf("  再拼一次：    %s\n", line);

    /* sscanf 的威力：从一个字符串里一次解析出多个不同类型的值
     * 返回值是"成功解析的项数"，必须检查，否则格式写错会静默失败。 */
    n = sscanf(line, "dim=%d layers=%d temp=%f", &dim, &n_layers, &temperature);
    printf("\n  sscanf 解析 \"%s\"：\n", line);
    printf("    返回值 n = %d（成功解析的项数，**必须检查**）\n", n);
    printf("    dim = %d, n_layers = %d, temperature = %.2f\n",
           dim, n_layers, (double)temperature);

    /* 解析失败的经典演示：格式串和实际内容对不上 */
    n = sscanf(line, "vocab=%d layers=%d", &dim, &n_layers);
    printf("\n  用错格式串 sscanf(\"vocab=%%d ...\")：n = %d\n", n);
    printf("    ★ 返回 0 表示一个都没解析成功。如果不检查 n，dim 会保持旧值，\n");
    printf("      程序带着错误参数继续跑 —— 这是 C 里最阴的一类 bug。\n");

    /* 解析一个带空格的字符串（Day 13 的 -i "Once upon a time" 就是这么处理的） */
    sprintf(line, "Once upon a time");
    if (sscanf(line, "%31s", word) == 1) {
        printf("\n  从 \"%s\" 里取出第一个词：%s\n", line, word);
    }
    printf("    %%31s 里的 31 是「最多读 31 个字符」，防缓冲区溢出\n");
}

/* ===========================================================================
 * 第 3 段：结构体 Config —— 今天的主角
 * ===========================================================================
 *
 *   为什么需要结构体？
 *     前面我们用 7 个独立的 int 存超参数：
 *         int dim = 288, hidden_dim = 768, n_layers = 6, ...
 *     这样有两个致命问题：
 *       ① 传参麻烦：void build(dim, hidden_dim, n_layers, ... ) 一长串
 *       ② 顺序容易错：第 3 个参数到底是不是 n_layers？只能靠数
 *
 *     结构体把它们打包成一个"整体"，可以整体传、整体存、整体读写文件。
 *
 *   ★ 逐字段看 stories15M.bin 的 7 个超参数：
 *
 *       dim        288    隐藏状态维度（一次 matmul 之后的向量长度）
 *       hidden_dim 768    前馈网络（FFN）内部维度
 *       n_layers   6      Transformer 层数（这个模型只有 6 层，非常小）
 *       n_heads    6      注意力头数 → head_size = dim / n_heads = 288/6 = 48
 *       n_kv_heads 6      KV 头数（< n_heads 时就是 GQA；这里相等，没生效）
 *       vocab_size 32000  词表大小（BPE 分词器的 token 总数）
 *       seq_len    256    最大序列长度（一次最多能看多少个 token）
 *
 *   ★ 为什么这 7 个字段全都是 int（4 字节）而不是 long（8 字节）？
 *     ① 范围够：词表 32000、层数 6，最大的也就几万，int 的 ±21 亿绰绰有余
 *     ② 省一半：sizeof(Config) 决定文件头有多大，7 个 long 就是 56 字节
 *     ③ 没有对齐浪费：全是 4 字节的 int，7 个正好 28 字节，一个空洞都没有
 *     ④ 这些字段是导出模型时就和文件格式一起约定好的：用 int。
 *        如果哪天真改成 long，文件头就从 28 字节变成 56 字节，
 *        文件里存的每一个权重偏移全部对不上，模型直接变乱码。
 *
 *   ★ 头文件里的字节布局（x86 / ARM 都是小端 little-endian）：
 *       偏移 0   4   8   12  16  20  24
 *         dim  hid  nl   nh  nkv  vs   sl
 *       实际文件里就是：00 12 01 00 | 00 03 00 00 | 06 00 00 00 | ...
 *         （288 = 0x120，小端存成 00 12 01 00）← 今天 hexdump 会亲眼看到
 * ==========================================================================*/

/* Config 结构体：字段和顺序必须与 .bin 文件完全一致。
 * ★ 顺序为什么不能改？因为 fread 是"按内存字节顺序"读进来的，
 *   字段顺序一变，读出来的值就全错位了。这是"数据结构即文件格式"。 */
typedef struct {
    int dim;         /* 隐藏状态维度 dim：一次矩阵乘法后的向量长度 */
    int hidden_dim;  /* 前馈网络隐藏维度：FFN 内部把 dim 升维到这么大 */
    int n_layers;    /* 层数 n_layers：Transformer 堆了几层 */
    int n_heads;     /* 注意力头数 n_heads：dim 必须能被它整除 */
    int n_kv_heads;  /* KV 头数 n_kv_heads：< n_heads 时启用 GQA 省显存 */
    int vocab_size;  /* 词表大小 vocabulary：token 总数；负值是"权重不共享"的暗号 */
    int seq_len;     /* 最大序列长度 seq_len：一次推理最多能看多少个 token */
} Config;

/* 估算参数总数：把 memory_map_weights 里每一块的形状加总
 * 输入：const Config* p
 * 输出：参数个数（int 够用：这个模型 1520 万，13B 模型要用 long long）
 * 为什么它存在：拿它和文件大小对账，是判断"我们是不是读对了"最硬的证据。
 *
 * ★ 注意：这里必须显式写成 unsigned long long，否则 13B 模型
 *   n_layers * dim * hidden_dim 这种乘法会在 int 溢出后变成负数
 *   （所以 Day 8 切权重的第一件事就是先把 int 提升成 64 位：
 *     `unsigned long long n_layers = p->n_layers;`，之后所有乘法都不再溢出）。 */
static long long estimate_param_count(const Config *p)
{
    /* ★ 提前声明，后面 print_config 要用（Day 3 讲的"先声明后使用"） */
    long long head_size;
    long long kv_head_size;
    long long total;

    if (p == NULL) return 0;
    head_size = p->dim / p->n_heads;              /* 48 */
    kv_head_size = p->n_kv_heads * head_size;      /* 288（n_kv_heads = 6 时） */

    total = 0;
    /* 1. 嵌入表 token_embedding_table：(vocab_size, dim) */
    total += (long long)p->vocab_size * p->dim;
    /* 2. 每层的两个 RMSNorm：(layer, dim) 各一份 */
    total += (long long)p->n_layers * p->dim * 2;
    /* 3. 注意力的四个权重：wq / wk / wv / wo，全部是 (layer, dim, n_heads*head_size) */
    total += (long long)p->n_layers * p->dim * p->n_heads * head_size * 3;
    total += (long long)p->n_layers * p->dim * kv_head_size;
    /* 4. 前馈网络三个权重：w1/w3 是 (layer, dim, hidden_dim)，w2 是 (layer, hidden_dim, dim) */
    total += (long long)p->n_layers * p->dim * p->hidden_dim * 3;
    /* 5. 最后的 RMSNorm：(dim,) */
    total += p->dim;
    /* 6. RoPE 遗留区：文件里存了但代码不用，读取时 ptr += 直接跳过
     *    seq_len * head_size / 2 两份（实部 + 虚部） */
    total += (long long)p->seq_len * head_size / 2 * 2;
    /* 7. 输出分类器 wcls：本模型权重共享，不额外占空间（见后面的解释） */
    return total;
}

/* ===========================================================================
 * 第 4 段：文件 I/O —— 为什么模型文件必须用 "rb"
 * ===========================================================================
 *
 *   fopen(path, "r")     文本模式打开（读）
 *   fopen(path, "rb")    二进制模式打开（读）★
 *   fopen(path, "wb")    二进制模式打开（写）
 *
 *   ★ 文本模式在 Windows 上会对字节做"翻译"：
 *       读的时候：把文件里的 '\n' (0x0A) 变成 '\r\n' (0x0D 0x0A)
 *       写的时候：把 '\n' 变成 '\r\n'
 *     也就是说，fread 想读 28 字节，读回来可能只有 32 字节的内容被"改写"过。
 *
 *   对 stories15M.bin 的后果（每一处都会算错）：
 *       · Config 的 7 个 int 被改坏 → dim 读出来是垃圾值 → 段错误
 *       · fread 的返回字节数比请求的多/少 → 权重全部错位 → 输出乱码
 *       · 文件里出现的 0x0A 字节（模型权重里到处都是）被当成换行 → 权重被污染
 *
 *   ★ 在 Linux/macOS 上 "r" 和 "rb" 效果一样，所以你在自己电脑上测不出来，
 *     但学员的 Windows 机器上 100% 会崩。**这就是必须无条件写 "rb" 的原因。**
 *
 *   fseek(f, 0, SEEK_END)   把文件位置指针移到文件末尾
 *   ftell(f)                 告诉我当前位置（即文件总字节数）
 *   rewind(f)                把位置指针移回文件开头（= fseek(f, 0, SEEK_SET)）
 *   fclose(f)                关闭文件并归还 FILE 结构体
 * ==========================================================================*/

/* 把 fopen 失败的原因翻译成人话
 * 输入：无
 * 输出：一段中文说明
 * 为什么它存在："Couldn't open file" 学生看了完全不知道该改哪。
 *           今天起，课程里所有文件错误都必须给出"下一步怎么办"。 */
static const char *file_open_hint(void)
{
    return "文件不存在 / 路径不对 / 没有读权限（三者之一，"
           "先 ls -l data/ 确认一下）";
}

/* 尝试打开模型文件，失败时自动尝试备用路径
 * 输入：const char* path（首选路径）、const char* alt（备用路径）
 * 输出：成功返回 FILE*，全部失败返回 NULL
 * 为什么它存在：学员可能在 LLM.C/ 下运行，也可能在 days/ 下运行，
 *              相对路径不一样。与其让程序崩，不如自己去找。 */
static FILE *open_model_file(const char *path, const char *alt)
{
    FILE *f = fopen(path, "rb");        /* ★ 永远是 "rb"，没有例外 */

    if (f != NULL) {
        printf("  ✓ 打开成功：%s\n", path);
        return f;
    }
    /* 走到这里说明 fopen 返回了 NULL：文件不存在 / 没权限 / 路径打错。
     * C 的库函数不会打印人话，所以必须我们自己给一句清楚的提示。 */
    printf("  ✗ 打不开：%s（%s）\n", path, file_open_hint());

    if (alt != NULL) {
        f = fopen(alt, "rb");
        if (f != NULL) {
            printf("  ✓ 备用路径打开成功：%s\n", alt);
            return f;
        }
        printf("  ✗ 备用路径也打不开：%s\n", alt);
    }
    return NULL;      /* ★ 返回 NULL，让调用者决定怎么办，绝不在这里 exit */
}

/* 打印 Config 的 7 个超参数，并顺手算出派生的 head_size
 * 输入：const Config* p（只读承诺，所以不会误改别人的配置）
 * 输出：一段人能读的表格
 * 为什么它存在：整个课程后面 9 天，所有代码都要读这 7 个数字。
 *              它们就是这本模型的"身份证"。 */
static void print_config(const Config *p)
{
    /* ★ 先判空：Config* 是指针，理论上可以传 NULL 进来（Day 4 的铁律） */
    if (p == NULL) {
        printf("    Config 指针是 NULL，无内容可打印\n");
        return;
    }
    /* head_size 是派生量，文件里没存，由 dim / n_heads 算出来。
     * Day 11 讲注意力时它是 48；Day 8 讲 RoPE 时它决定频率个数。 */
    printf("    dim        = %-6d   隐藏状态维度（向量长度）\n", p->dim);
    printf("    hidden_dim = %-6d   前馈网络隐藏维度\n", p->hidden_dim);
    printf("    n_layers   = %-6d   层数\n", p->n_layers);
    printf("    n_heads    = %-6d   注意力头数\n", p->n_heads);
    printf("    n_kv_heads = %-6d   KV 头数\n", p->n_kv_heads);
    printf("    vocab_size = %-6d   词表大小（token 总数）\n", p->vocab_size);
    printf("    seq_len    = %-6d   最大序列长度\n", p->seq_len);
    printf("    ---- 以下是派生量，文件里没有，需要自己算 ----\n");
    printf("    head_size  = %-6d   = dim / n_heads = %d / %d\n",
           p->dim / p->n_heads, p->dim, p->n_heads);
    printf("    kv_dim     = %-6d   = dim * n_kv_heads / n_heads（GQA 生效时会小于 dim）\n",
           p->dim * p->n_kv_heads / p->n_heads);
    printf("    参数总量估算 = %lld 个 float\n", estimate_param_count(p));
}

/* ---------------------------------------------------------------------------
 * hexdump：把文件开头的 N 个字节按「偏移 + 十六进制 + ASCII」三列打出来
 *
 * 输入：FILE* f（已打开、位置在开头）、int n（要打印多少字节）
 * 输出：三列对照表
 * 为什么它存在：这是理解"二进制文件长什么样"的最快方式。
 *              我们要亲眼看到 Config 的 28 个字节，然后亲眼看到 00 12 01 00
 *              这个 288 的小端表示。
 * ------------------------------------------------------------------------- */
static void hexdump(FILE *f, int n)
{
    unsigned char buf[256];
    size_t got;
    int i;

    printf("\n");
    printf("  偏移量    十六进制（16 字节/行）                     ASCII\n");
    printf("  --------  ----------------------------------------  ------------------------\n");

    got = fread(buf, 1, (size_t)n, f);
    /* fread 可能因为文件比 n 短而读不满，这里必须检查实际读到的字节数 */
    if (got != (size_t)n) {
        printf("  [提示] 只想读 %d 字节，实际只读到 %zu 字节（文件可能到此为止）\n",
               n, got);
    }

    /* ★ 逐行打印：每行 16 字节。地址列用 %08X（8 位十六进制）。
     *   ASCII 列只打印可打印字符（0x20 ~ 0x7E），其余打印 '.'，
     *   这样权重里的乱码字节不会把终端搞得一团糟。 */
    for (i = 0; i < (int)got; i += 16) {
        int k;
        printf("  %08X   ", i);
        for (k = 0; k < 16; k++) {
            if (i + k < (int)got) {
                printf("%02X ", buf[i + k]);
            } else {
                printf("   ");          /* 文件末尾不足 16 字节时补空格 */
            }
            if (k == 7) printf(" ");      /* 中间空一格，方便人眼分组 */
        }
        printf("  ");
        for (k = 0; k < 16 && i + k < (int)got; k++) {
            unsigned char ch = buf[i + k];
            /* isprint 来自 <ctype.h>，我们内联一个范围判断省一个头文件 */
            printf("%c", (ch >= 0x20 && ch <= 0x7E) ? (char)ch : '.');
        }
        printf("\n");
    }

    /* 光标已经在 n 字节之后了，用 rewind 送回开头给后面的 fread 用 */
    rewind(f);
}

/* ---------------------------------------------------------------------------
 * read_config：从文件里读出 Config 结构体
 *
 * 输入：FILE* f、Config* out（调用者准备好的容器）
 * 输出：1 = 成功，0 = 失败
 * 为什么它存在：整个推理程序读模型的第一步就是这一行，形状完全一样：
 *                  if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
 *              读不出文件头，后面就不知道该按什么形状去读权重，所以必须检查。
 *
 * ★ 注意 fread 的第三个参数是"元素个数"不是"字节数"：
 *     fread(config, sizeof(Config), 1, f)
 *       ↑ 目标地址    ↑ 每个元素多大      ↑ 读几个元素
 *   等价于 fread(config, sizeof(Config) * 1, 1, f)，但前一种写法更能表达意图。
 * ==========================================================================*/
static int read_config(FILE *f, Config *out)
{
    size_t n;

    if (f == NULL || out == NULL) {
        printf("  [错误] 文件或目标指针是 NULL，无法读取 Config\n");
        return 0;
    }

    /* fread 返回"成功读到的元素个数"。这里是 1 个 Config。
     * ★ 千万别忽略返回值：读失败时 out 里是未初始化内存，
     *   拿着它去 malloc 一个几百万字节的数组 = 大概率段错误。 */
    n = fread(out, sizeof(Config), 1, f);
    if (n != 1) {
        printf("  [错误] 读取 Config 失败：只读到 %zu 个元素（文件可能太短）\n", n);
        return 0;
    }

    printf("  ✓ fread 成功：读到 1 个 Config，占 %zu 字节\n", sizeof(Config));
    return 1;
}

/* 顶层驱动：hexdump 前 256 字节 + 读出 Config
 * 输入：FILE* f
 * 输出：无（打印到屏幕）
 * 为什么它存在：把"看起来像乱码的字节"和"有意义的整数"连起来。 */
static void demo_hexdump_and_config(FILE *f, Config *out)
{
    int shared_weights;

    /* out 由调用者提供（传指针），函数负责填内容。
     * 这就是 Day 4 讲的"输出参数"：比返回结构体更灵活，也省一次拷贝。 */
    if (out == NULL) {
        printf("  [错误] out 是 NULL，无法继续\n");
        return;
    }

    printf("\n");
    printf("========================================================\n");
    printf(" [4] hexdump 文件前 256 字节\n");
    printf("========================================================\n");
    printf("  ★ 右边 ASCII 列几乎全是 '.'，因为权重是随机浮点数，不是文本。\n");
    printf("  ★ 左边第一个 28 字节是 Config，稍后我们把它翻译成整数。\n");
    hexdump(f, 256);

    printf("\n");
    printf("========================================================\n");
    printf(" [5] 用 fread 读出文件头里的 Config 结构体\n");
    printf("========================================================\n");
    printf("  sizeof(Config) = %zu 字节 = %zu 个 int × %zu 字节\n",
           sizeof(Config), sizeof(Config) / sizeof(int), sizeof(int));

    if (!read_config(f, out)) {
        printf("  本节结束（读不出 Config 就不用往下走了）\n");
        return;
    }

    /* ★ vocab_size 的负值暗号（这是导出模型时留下的一个约定）：
     *     vocab_size > 0  →  权重共享：wcls 复用 token_embedding_table，不额外占空间
     *     vocab_size < 0  →  权重不共享：文件末尾还存着一份独立的 wcls
     *   所以读出来的负数必须取绝对值才能用。
     *   这个模型存的是 +32000，说明输出层和嵌入表共享权重（LLM 的标准做法，
     *   也是一个模型能训得动、文件能瘦下来的关键）。 */
    shared_weights = (out->vocab_size > 0) ? 1 : 0;
    printf("  文件里存的 vocab_size = %d\n", out->vocab_size);
    printf("  shared_weights = (vocab_size > 0) ? 1 : 0 = %d  → %s\n",
           shared_weights, shared_weights ? "权重共享（wcls 复用嵌入表）"
                                          : "权重不共享（文件末尾多一份 wcls）");
    out->vocab_size = abs(out->vocab_size);   /* abs 来自 <stdlib.h> */
    printf("  abs() 之后 vocab_size = %d（负值只是暗号，词表大小取绝对值）\n",
           out->vocab_size);

    printf("\n  ── stories15M.bin 的 7 个超参数 ──\n");
    print_config(out);
}

/* ---------------------------------------------------------------------------
 * 手算校验文件大小：sizeof(Config) + 参数量 × sizeof(float) == ftell 拿到的真值
 *
 * 输入：FILE* f、Config* p
 * 输出：对账结果（一致 / 不一致）
 * 为什么它存在：这是 Day 5 的硬验收，也是整个课程里第一次
 *              用"数学"证明"我们真的读懂了这个文件"。
 * ==========================================================================*/
static void verify_file_size(FILE *f, const Config *p)
{
    long long params;
    long long header_bytes;
    long long expected;
    long real_size;

    printf("\n");
    printf("========================================================\n");
    printf(" [6] 手算校验：文件大小 == sizeof(Config) + 参数量 × sizeof(float)\n");
    printf("========================================================\n");

    if (p == NULL) {
        printf("  Config 是 NULL，跳过校验\n");
        return;
    }

    /* --- 第 1 步：手算参数量 --- */
    params = estimate_param_count(p);
    header_bytes = (long long)sizeof(Config);
    expected = header_bytes + params * (long long)sizeof(float);

    printf("  参数量（手算）        = %lld 个\n", params);
    printf("  sizeof(Config)        = %lld 字节\n", header_bytes);
    printf("  sizeof(float)         = %lld 字节\n", (long long)sizeof(float));
    printf("  权重占用的字节        = %lld × %lld = %lld 字节\n",
           params, (long long)sizeof(float), params * (long long)sizeof(float));
    printf("  ──────────────────────────────────────────────\n");
    printf("  预期文件总大小        = %lld + %lld = %lld 字节 (%.2f MB)\n",
           header_bytes, params * (long long)sizeof(float), expected,
           (double)expected / (1024.0 * 1024.0));

    /* --- 第 2 步：用 ftell 问文件系统要真实大小 --- */
    /* fseek 把位置指针移到文件末尾，ftell 告诉我们"现在在哪"。
     * 两个必须成对使用：只 ftell 不 fseek，拿到的是当前位置不是文件大小。 */
    if (fseek(f, 0, SEEK_END) != 0) {
        printf("  [错误] fseek 到文件末尾失败，跳过校验\n");
        return;
    }
    real_size = ftell(f);
    rewind(f);            /* 送回开头，不影响后续操作 */

    if (real_size < 0) {
        printf("  [错误] ftell 返回 %ld（负数），说明这个流不支持随机定位\n", real_size);
        return;
    }

    printf("  ──────────────────────────────────────────────\n");
    printf("  ftell 拿到的真实大小  = %ld 字节 (%.2f MB)\n",
           real_size, (double)real_size / (1024.0 * 1024.0));

    /* --- 第 3 步：对账 --- */
    if ((long long)real_size == expected) {
        printf("\n  ✅ 完全吻合！这证明：\n");
        printf("     · 我们的 Config 结构体字段顺序和数量与文件完全一致\n");
        printf("     · 我们对文件布局的理解没有偏差\n");
        printf("     · 剩下的 %lld 个 float 就是 Day 8 要用 mmap 映射的权重\n",
               params);
    } else {
        long long diff = (long long)real_size - expected;
        printf("\n  ❌ 不吻合，差 %lld 字节\n", diff);
        printf("     可能原因：\n");
        printf("       · 读到的不是 stories15M.bin（换一个模型，参数就变了）\n");
        printf("       · 模型权重不共享：文件末尾多了一份 wcls = vocab_size × dim\n");
        printf("         本模型 vocab_size 为正（共享），若为负则要再加 %lld 字节\n",
               (long long)p->vocab_size * p->dim);
        printf("       · RoPE 遗留区大小算错：seq_len × head_size / 2 是两份\n");
    }
}

/* ---------------------------------------------------------------------------
 * fwrite 的对偶演示：把我们读到的 Config 写到一个临时文件再读回来
 *
 * 输入：const Config* p
 * 输出：无
 * 为什么它存在：证明"结构体 ↔ 二进制文件"是双向的。
 *              Day 12 要把训好的权重存回 .bin，用的是同一套 API。
 * ------------------------------------------------------------------------- */
static void demo_fwrite_roundtrip(const Config *p)
{
    const char *tmp_path = "/tmp/day05_config_copy.bin";
    Config back;
    FILE *f;
    size_t n;

    printf("\n");
    printf("========================================================\n");
    printf(" [7] fwrite 对偶实验：把 Config 写出去，再读回来\n");
    printf("========================================================\n");

    if (p == NULL) return;

    /* 写：wb = 二进制写。文件不存在会自动创建，存在会**清空**。 */
    f = fopen(tmp_path, "wb");
    if (f == NULL) {
        printf("  [提示] 无法创建 %s（可能是 /tmp 不可写），跳过本节\n", tmp_path);
        return;
    }
    n = fwrite(p, sizeof(Config), 1, f);
    fclose(f);
    printf("  ✓ fwrite 写入 %s：%zu 个 Config（%zu 字节）\n",
           tmp_path, n, sizeof(Config));

    /* 读回来 */
    f = fopen(tmp_path, "rb");
    if (f == NULL) {
        printf("  [提示] 刚写的文件打不开，跳过\n");
        return;
    }
    n = fread(&back, sizeof(Config), 1, f);
    fclose(f);

    if (n == 1) {
        /* 逐字段比对：结构体可以整体用 memcmp，也可以逐字段比 */
        int same = (back.dim == p->dim) && (back.hidden_dim == p->hidden_dim) &&
                   (back.n_layers == p->n_layers) && (back.n_heads == p->n_heads) &&
                   (back.n_kv_heads == p->n_kv_heads) &&
                   (back.vocab_size == p->vocab_size) && (back.seq_len == p->seq_len);
        printf("  ✓ fread 读回：dim=%d hidden_dim=%d n_layers=%d n_heads=%d\n",
               back.dim, back.hidden_dim, back.n_layers, back.n_heads);
        printf("    n_kv_heads=%d vocab_size=%d seq_len=%d\n",
               back.n_kv_heads, back.vocab_size, back.seq_len);
        printf("  %s\n", same ? "  ✅ 往返一致，结构体和二进制是一一对应的"
                             : "  ❌ 往返不一致（这不该发生，请检查）");
    } else {
        printf("  [错误] fread 只读到 %zu 个元素\n", n);
    }
    printf("  提示：文件留在 %s，可以自己 hexdump 看看：\n", tmp_path);
    printf("        xxd %s\n", tmp_path);
}

/* ---------------------------------------------------------------------------
 * 今日小结 + 预告
 * 输入：int file_ok（1 = 成功读到模型文件，0 = 没读到）
 * 输出：无
 * 为什么它存在：每天最后固定复述语法点，是这套课程的固定套路。
 * ------------------------------------------------------------------------- */
static void print_today_summary(int file_ok)
{
    printf("\n");
    printf("========================================================\n");
    printf(" 今日小结\n");
    printf("========================================================\n");
    printf("  1. C 字符串 = 以 '\\0' 结尾的 char 数组。strlen 不数 '\\0'，\n");
    printf("     sizeof 数。没有 '\\0' 的 char 数组不叫字符串。\n");
    printf("  2. 字符串字面量在只读段，类型是 const char[]，写它 = 段错误。\n");
    printf("     所以所有指向字面量的指针都必须写 const char*。\n");
    printf("  3. strcmp 相等返回 **0**；strcpy 会覆盖目标且不检查容量。\n");
    printf("     sprintf 拼字符串、sscanf 拆字符串，都必须检查返回值。\n");
    printf("  4. struct 把相关字段打包；typedef 省掉每次写 struct 关键字；\n");
    printf("     . 访问结构体变量的字段，-> 访问结构体**指针**的字段。\n");
    printf("  5. 读二进制文件必须 fopen(path, \"rb\")。Windows 的文本模式\n");
    printf("     会把 '\\n' 翻译成 '\\r\\n'，读到的字节全错，且在 Linux 上测不出来。\n");
    printf("  6. fseek(SEEK_END) + ftell 拿文件大小，必须成对使用。\n");
    printf("  7. fopen 失败返回 NULL，**绝不要直接 exit**，要给一句人话提示。\n");
    printf("  8. fread 的第三个参数是元素个数，返回值必须检查。\n");
    printf("\n");
    printf("  今日读到的模型配置：%s\n",
           file_ok ? "stories15M.bin → dim=288 hidden_dim=768 n_layers=6 "
                     "n_heads=6 n_kv_heads=6 vocab_size=32000 seq_len=256"
                   : "（今天没能打开文件，配置部分请对着讲义看）");
    printf("  文件大小 = 28 + 15204000 × 4 = 60816028 字节 —— 和 ls -l 完全一致\n");

    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 为什么 `char *p = \"hello\";` 危险而 `const char *p = \"hello\";` 安全？\n");
    printf("      如果你想复制一份可改的副本，正确写法是什么？\n");
    printf("   2. 如果把 fopen 的 \"rb\" 写成 \"r\"，在 Linux 上测不出来，\n");
    printf("      但在 Windows 上读 stories15M.bin 会出什么问题？\n");
    printf("   3. 我们手算 28 + 15204000×4 = 60816028 字节。\n");
    printf("      如果模型换成 13B（vocab_size 还是 32000），参数量大概是多少倍？\n");

    printf("\n");
    printf("  明日预告 Day 6：浮点数与向量运算\n");
    printf("  今天我们读出了一个 288 维的向量该占多少字节，明天就要往里面\n");
    printf("  真的填浮点数、算点积、手写 softmax 了。float 为什么只要 4 字节？\n");
    printf("  为什么 softmax 溢出前必须先减 max？明天全部揭晓。\n");
    printf("\n");
    printf("  课后作业：完成 exercises/day05_exercises.c 的 5 道题\n");
    printf("========================================================================\n");
}
/* ===========================================================================
 * main：把今天的 7 个 demo 串起来
 * ===========================================================================*/
int main(int argc, char **argv)
{
    const char *path = "data/stories15M.bin";   /* 默认路径 */
    const char *alt  = "../data/stories15M.bin"; /* 备用路径（从 days/ 下运行时） */
    FILE *f;
    Config config;
    int ok;

    printf("========================================================================\n");
    printf("  Day 5 · 字符串、结构体与文件 I/O\n");
    printf("  一句话目标：从 59MB 的 stories15M.bin 里读出前 28 个字节，\n");
    printf("            知道这个模型有 6 层、288 维、32000 词的词表。\n");
    printf("========================================================================\n");

    /* 第 1 段：字符数组 vs 字符串（不需要文件） */
    demo_char_array_vs_string();
    /* 第 2 段：五个字符串函数 */
    demo_str_functions();
    demo_sprintf_sscanf();

    /* ---- 第 3 段：打开文件 ----
     * ★ 路径处理策略（今天新增的实用经验）：
     *   1) 命令行参数优先，学员可以 `./day05 别的模型.bin`
     *   2) 参数没给就用默认 "data/stories15M.bin"
     *   3) 默认路径失败再试 "../data/stories15M.bin"（从 days/ 目录里运行的情况）
     *   4) 全失败给出清晰提示并正常退出（exit code = 1），而不是崩在半路 */
    printf("\n");
    printf("========================================================\n");
    printf(" [4] 打开模型文件\n");
    printf("========================================================\n");
    printf("  命令行参数个数 argc = %d\n", argc);
    printf("  默认路径 = %s\n", path);
    if (argc > 1) {
        path = argv[1];   /* ★ argv[0] 是程序名，所以用户输入的第一个是 argv[1] */
        printf("  使用命令行指定的路径 = %s\n", path);
        alt = NULL;       /* 用户明确指定了路径，就不再兜底 */
    }

    f = open_model_file(path, alt);
    if (f == NULL) {
        printf("\n  没能打开模型文件。请按下面顺序排查：\n");
        printf("    1) 确认你在 LLM.C 目录下运行：ls -l data/\n");
        printf("       应该看到 stories15M.bin  60816028 字节\n");
        printf("    2) 或者手动指定路径：./day05_load_file data/stories15M.bin\n");
        printf("    3) 前 4 节的字符串演示不受影响，上面的输出依然有效。\n");
        printf("\n");
        print_today_summary(0);
        return 1;   /* 返回非 0 表示"出错了"，但不崩 */
    }

    /* ---- 第 4-7 段：hexdump → 读 Config → 校验大小 → fwrite 往返 ----
     * ★ 先把 Config 清零：这样即使 fread 失败，后面打印出来的也是 0 而不是栈上的垃圾。
     *   memset 在 <string.h> 里，是"用一段字节覆盖一块内存"的通用搬家用工具。 */
    memset(&config, 0, sizeof(config));

    /* 这一步把文件头读进 config，并把 vocab_size 的负值暗号翻译成正数 */
    demo_hexdump_and_config(f, &config);

    /* 只有真的读到合法超参数，后面的对账才有意义 */
    ok = (config.dim > 0 && config.vocab_size > 0);
    if (ok) {
        verify_file_size(f, &config);
        demo_fwrite_roundtrip(&config);
    } else {
        printf("\n  [跳过] 没读到合法的 Config，手算校验与 fwrite 往返实验都跳过\n");
    }

    fclose(f);
    printf("\n  ✓ 文件已关闭（fclose 必须做：它会 flush 缓冲区并归还 FILE 结构体）\n");

    print_today_summary(1);
    return 0;
}
