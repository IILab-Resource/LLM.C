/* ============================================================================
 *  Day 8 · 参数怎么进到内存里
 *  ---------------------------------------------------------------------------
 *  ★ 今天按"现象 → 推导"的顺序走，而不是按"代码里有个函数我们来讲它"走：
 *
 *    ① 是什么          磁盘上那 60MB 到底是一串什么样的字节
 *    ② 为什么需要      为什么用 mmap 而不是 read，为什么必须 munmap
 *    ③ 为什么是这种形式 一个连续 float 大数组，怎么变出 11 个语义指针
 *    ④ 用 C 手写        open / mmap / 指针游标 / munmap / close 五行主线
 *    ⑤ 在整体流程里的位置  到今天，"神经网络就是几千万个 float"已没有神秘感
 *
 *  学习目标：
 *    1. 画出 stories15M.bin 的完整字节排布图：开头 7 个 int（Config，28 字节），
 *       后面全是裸 float 一个挨一个 —— 文件里没有名字，只有数字
 *    2. 说得出 read() 与 mmap() 的区别：一个是"复制一份"，一个是"贴个标签"，
 *       以及零拷贝和按需分页到底省掉了什么
 *    3. 掌握 POSIX 四件套 open / mmap / munmap / close，讲清 fd 和虚拟内存区
 *       是两个**互相独立**的生命周期（忘了 munmap，valgrind 会报泄漏）
 *    4. 精读 memory_map_weights()：一个连续的 float 大数组，
 *       如何用"偏移量游标 ptr 不断前移"切成一堆带语义的指针
 *    5. 手算核对文件大小，并用三种算法把参数量对到同一个数 15,204,000
 *    6. 理解两个格式细节：负 vocab_size 是"权重不共享"的暗号；
 *       RoPE 遗留区（freq_cis_real/imag）已废弃但必须跳过
 *
 *  新引入的 C 语法：open、mmap/munmap、MAP_PRIVATE/PROT_READ、MAP_FAILED、
 *                    指针游标模式（ptr += n）、ssize_t、%p 打印地址、
 *                    unsigned long long 防溢出、指针相减求元素个数
 *  前置知识：Day 4（指针算术、指针相减）、Day 5（struct 与文件 IO、fread/fseek/ftell）、
 *            Day 6（float32、sizeof）、Day 7（w[i*n+j] 行优先偏移公式）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day08 days/day08_load_weights.c -lm
 *  运行：  ./day08                      （在 LLM.C/ 目录下运行）
 *          ./day08 data/stories15M.bin  （手动指定路径）
 *          ./day08 ../data/stories15M.bin（在 days/ 目录下运行）
 *
 *  ⚠️ Windows 用户注意（跟课前先读这一段）：
 *    · 本文件依赖 POSIX：open / mmap / munmap / close / sysconf / clock_gettime，
 *      以及 <unistd.h> / <sys/mman.h>。**原生 Windows（MSVC、MinGW-w64）编译不过**，
 *      MSYS2 的原生终端也不行；请在 WSL2（Ubuntu）里跟课。
 *      Cygwin 也提供 mmap，但路径风格不同，不是首选。
 *    · 运行程序时 Windows 的产物带 .exe：要敲 .\day08 或 day08.exe，不是 ./day08；
 *      -lm 在 Windows 上不需要（数学函数就在 C 运行库里）。
 *    · Windows 没有"一一对应"的同名接口，对应的 API 是：
 *        open             → CreateFile
 *        fd（int）        → HANDLE
 *        mmap             → CreateFileMapping + MapViewOfFile（失败返回 NULL！）
 *        munmap(addr,len) → UnmapViewOfFile(addr)（**没有长度参数**）
 *        close            → CloseHandle（映射对象句柄也要关，比 POSIX 多一个）
 *        sysconf 页大小    → GetSystemInfo 的 dwPageSize（分配粒度通常 64KB）
 *        clock_gettime    → QueryPerformanceCounter
 *        SIGSEGV / SIGBUS → EXCEPTION_ACCESS_VIOLATION / EXCEPTION_IN_PAGE_ERROR
 *        valgrind         → Dr. Memory 或 Visual Studio 诊断工具
 *    · long 在 64 位 Windows 上只有 4 字节（LLP64）：
 *        把地址强转成 unsigned long 再 %lx 打印会被截断；看地址请用 %p。
 *        ftell 返回 long，超过 2GB 的文件（7B 模型）会溢出，
 *        Windows 上要用 _fseeki64 / _ftelli64。
 *    · 控制台是 UTF-8 中文：cmd 先 chcp 65001；MSVC 编译要加 /utf-8
 *      （本课程用 gcc，不受影响）；%zu 在 VS2015 之前的 MSVC 不支持。
 *    下面每处不兼容的地方，注释里会就地再提醒一次。
 *
 *  【验收】打印出 dim=288 / hidden_dim=768 / n_layers=6 / n_heads=6 /
 *          n_kv_heads=6 / vocab_size=32000 / seq_len=256、head_size=48 /
 *          kv_dim=288 / kv_mul=1，参数总数 = 15,204,000，
 *          且各权重指针（wcls 与 token_embedding_table 同址）的地址互不重叠、
 *          能从映射区里真实读出权重值。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* ===========================================================================
 * 开场推导：一个 60MB 的文件，是怎么变成 11 个能用的指针的
 * ===========================================================================
 *
 *  ---------------------------------------------------------------------
 *  ① 【是什么】先看清磁盘上到底有什么
 *  ---------------------------------------------------------------------
 *      模型文件 data/stories15M.bin 是 60,816,028 字节。
 *      它不是压缩包，里面没有目录、没有词条名、没有任何标记，
 *      就是**一串裸字节**：
 *
 *          字节 0 ────── 27              字节 28 ─────────────── 文件末尾
 *          ┌──────────────────┬──────────────────────────────────────────┐
 *          │ 7 个 int = 28 字节│ 15,204,000 个 float，一个挨着一个       │
 *          │ Config「身份证」  │ 嵌入表 / RMSNorm / 权重矩阵 / 全在里面   │
 *          └──────────────────┴──────────────────────────────────────────┘
 *
 *      开头那 7 个 int 就是模型超参数：dim / hidden_dim / n_layers /
 *      n_heads / n_kv_heads / vocab_size / seq_len（Day 5 第一次读出来过）。
 *      剩下 60,815,996 字节全是 4 字节小端 float，
 *      **没有一个字节浪费在"格式信息"上**。
 *
 *      ★ 于是今天的问题就变得非常具体了：
 *        文件里有 1520 万个数字，但**没有一个数字带着名字**。
 *        哪个是嵌入表？哪个是第 3 层的 wq？全靠开头那 7 个 int 推出来。
 *        我们要做的，就是把这条"裸字节流"翻译成"11 个有名字的矩阵"。
 *
 *  ---------------------------------------------------------------------
 *  ② 【为什么需要 mmap】如果用 read() 会发生什么
 *  ---------------------------------------------------------------------
 *      read() 路线：先申请 60MB 堆内存，再把文件内容**拷贝**进去。
 *
 *          文件 / page cache                     进程堆内存
 *          ┌────────────────────┐   read() 60MB  ┌────────────────────┐
 *          │ 同一份字节流 60MB  │ ────────────> │ 又一份 60MB        │
 *          └────────────────────┘   整份拷贝    └────────────────────┘
 *          ★ 峰值内存 = 2 份；而且必须等拷贝**全部结束**才能开始算。
 *
 *      而推理的访问模式恰好是"数据大、访问密集"：
 *      每一层都要把好几张矩阵完整扫一遍。复制一遍纯属浪费。
 *
 *      mmap 路线：让操作系统建立"虚拟地址 → 文件字节"的映射，**零拷贝**。
 *
 *          进程虚拟地址空间
 *          ┌────────────────────────────────────────────┐
 *          │ data[0]  data[1]  data[2]   ...   data[N-1] │
 *          └────────────────────────────────────────────┘
 *                        ▲
 *                        └── 被"贴"到那个 60MB 文件上（读哪一页给哪一页）
 *
 *      你读 data[i]，操作系统负责保证第 i 个字节能立刻拿到；
 *      两个进程打开同一个文件时，两边共享同一批物理页。
 *      程序还因此"按需分页"：只读了前 1KB，物理内存就只花 4KB。
 *
 *  ---------------------------------------------------------------------
 *  ③ 【为什么必须 munmap】fd 和虚拟内存是两件不同的事
 *  ---------------------------------------------------------------------
 *
 *          open()  ──►  fd = 3  ──close()──►   只是把这格标记成空
 *                        │
 *                        └──► 建立映射 ──munmap()──► 虚拟地址还给操作系统
 *
 *      POSIX 明确规定：mmap 之后 fd 可以**立刻** close，映射照样有效；
 *      munmap 也不会删文件，它只解除地址映射，磁盘一个字节都不动。
 *
 *      两个句柄各有各的生命周期，**互不代替**，所以两头都必须做：
 *        · 忘了 munmap → 这段虚拟地址一直被占着，valgrind 会报泄漏，
 *                         反复加载模型最终把地址空间耗尽
 *        · 忘了 close   → 文件描述符被耗尽，再也 open 不掉新文件
 *      本文件末尾的 free_transformer() 就是把这两件事配对做完。
 *
 *  ---------------------------------------------------------------------
 *  ④ 【为什么是这种形式】一个连续数组怎么变出 11 个指针
 *  ---------------------------------------------------------------------
 *      文件里只有**一个** float 大数组。那 11 个"权重"不是 11 个数组，
 *      而是同一个数组的 11 个**切片** —— 差别只有起始下标：
 *
 *          float *ptr = data + 7      （跳过 28 字节的 Config 头）
 *              │
 *              ├─ w->token_embedding_table = ptr   ptr += vocab_size * dim
 *              ├─ w->rms_att_weight        = ptr   ptr += n_layers * dim
 *              ├─ w->wq                    = ptr   ptr += ...
 *              └─ w->wcls                  = token_embedding_table（同址！）
 *
 *      "游标 + 段长"是全课程最关键的指针技巧之一：
 *      它和 Day 7 的 w[i*n+j] 是**同一个思想的两个尺度**——
 *      一个是在一张矩阵内部定位，一个是在整个 1520 万个元素里定位。
 *
 *  ---------------------------------------------------------------------
 *  ⑤ 【今天在整体流程里的位置】
 *  ---------------------------------------------------------------------
 *      Day 5   文件头 7 个 int 是什么
 *      Day 7   一层神经元 = 一张 out × in 的矩阵
 *      Day 8  ← 今天：60MB 裸字节 → 11 个能下标访问的矩阵  ★ 权重到位
 *      Day 9   文本 → token id
 *      Day 10  三个数学零件：RMSNorm / SwiGLU / RoPE
 *      Day 11  注意力：让词与词互相看见
 *      Day 12  把零件按顺序串成一次 forward
 *      Day 13  从 32000 个分数里挑出一个
 *      Day 14  串成一个会写故事的程序
 *
 *      ★ 到今天为止，"神经网络就是几千万个 float"这件事已经彻底没有神秘感了：
 *        它是一个文件、一次映射、一个游标，和你在 Day 4 里算过的数组偏移
 *        是同一件小事，只是数量大了一点。
 * ========================================================================*/

/* clock_gettime 属于 POSIX，-std=c11 严格模式默认不暴露，
 * 必须先定义 _POSIX_C_SOURCE，且这一行要写在所有 #include 之前。
 * ⚠️ Windows：这个宏是给 POSIX 系统用的。原生 Windows 的问题不是"宏没定义"，
 *   而是根本没有 mmap / <sys/mman.h> / <unistd.h>（MSVC）或没有 mmap（MinGW），
 *   定义这个宏也变不出这些接口。 */
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>   /* abs / EXIT_SUCCESS / EXIT_FAILURE */
#include <string.h>
#include <fcntl.h>    /* open / O_RDONLY */
#include <unistd.h>   /* close / read */
#include <sys/mman.h> /* mmap / munmap / MAP_PRIVATE / PROT_READ / MAP_FAILED */
#include <time.h>     /* clock_gettime */
#include <math.h>      /* sqrt：演示 4a 里算嵌入向量的 RMS */

/* ⚠️ Windows：<unistd.h> 和 <sys/mman.h> 在 MSVC 里不存在；
 *    MinGW-w64 有 <unistd.h>，但没有 <sys/mman.h>（mmap 不是 Windows API）。
 *    典型的报错：fatal error: sys/mman.h: No such file or directory。
 *    想不改代码跑起来，用 WSL2 或 Cygwin。 */

#define DEFAULT_CHECKPOINT "data/stories15M.bin"      /* 在 LLM.C/ 下运行时的默认路径 */
#define FALLBACK_CHECKPOINT "../data/stories15M.bin"  /* 在 days/ 下运行时的兜底路径 */

/* ===========================================================================
 * 第 1 段：文件 vs 内存 —— read() 与 mmap() 到底差在哪
 * ===========================================================================
 *
 *  我们要读 60,816,028 字节（约 58 MB）。有两种做法：
 *
 *  ① read() 路线：把文件内容**复制**一份到进程的堆内存里
 *
 *      文件（磁盘/page cache）              进程堆内存
 *      ┌──────────────────────┐           ┌──────────────────────┐
 *      │ 0x00 0x01 0x02 ...    │  read()  │ w0 w1 w2 w3 ...        │
 *      │ ... 0x58 0x59 0x5A   │  ──────> │ ...                   │
 *      └──────────────────────┘  拷贝 58MB └──────────────────────┘
 *                                ↑              ↑
 *                          数据在这里       又要一份在这里
 *                          （本来就有）    （再复制一遍！）
 *      代价：① 内存占用 ×2（文件占一份，堆里又占一份）
 *            ② 58MB 的 memcpy，按 10 GB/s 也要 6 毫秒
 *
 *  ② mmap() 路线：把进程的**一段虚拟地址**直接指向这个文件
 *
 *      文件（磁盘/page cache）              进程虚拟地址空间
 *      ┌──────────────────────┐           ┌──────────────────────┐
 *      │ 0x00 0x01 0x02 ...    │  mmap()  │ data[0] data[1] ...   │
 *      │ ...                  │  ──────> │ data[2] ...           │
 *      └──────────────────────┘  只贴标签 └──────────────────────┘
 *                            （零字节拷贝）
 *      好处：① 零拷贝，mmap 调用本身只要几十微秒
 *            ② 内存占用 ×1（虚拟地址是"免费"的，物理页用时才分配）
 *            ③ 天生支持随机访问：data[i] 直接就是文件第 i 个字节
 *
 *  ★ 关键认知：mmap 出来的内存是**只读**的（我们用 PROT_READ），
 *    而且是**按需分页**的——你只读了前 1KB，物理内存就只花 4KB。
 *    第一次读到某页时会发生"缺页中断"（page fault），
 *    操作系统这时才真正把那一页从磁盘读进物理内存。
 *    所以"mmap 立刻完成"不等于"58MB 立刻都在内存里"，
 *    只是"58MB 随时可以在你碰到它时立刻拿到"。
 *
 *  ★ 为什么 Llama 推理要用 mmap？
 *    推理时权重的访问模式是"随机但密集"的：每一层都要完整扫一遍矩阵。
 *    read() 路线会一次性把 58MB 全塞进堆里，堆就爆了；
 *    mmap 让操作系统按需分页 + 复用 page cache，多个进程共享同一份物理页。
 * ========================================================================*/

/* ===========================================================================
 * 第 2 段：Config —— 模型的"身份证"
 * ===========================================================================
 *
 *  stories15M.bin 的开头 28 个字节，就是把这个结构体原样写进去的。
 *
 *  文件字节布局（小端 little-endian，x86/ARM 都是）：
 *
 *      字节偏移  0    4     8     12    16    20    24
 *              ┌────┬─────┬─────┬─────┬─────┬─────┬────┐
 *              │dim │hid  │ L   │ H   │n_kv │vocab│seq │
 *              └────┴─────┴─────┴─────┴─────┴─────┴────┘
 *              288  768   6     6     6    32000 256
 *
 *  ★ sizeof(Config) = 7 × sizeof(int) = 7 × 4 = 28 字节
 *    —— 注意是 **28 不是 24**，因为有 7 个字段（含 seq_len）。
 *    Day 5 已经手算过一次，今天再用文件大小反推一次。
 *
 *  ★ 字段顺序绝对不能改：fread 是按内存里的字节顺序读的。
 *    字段顺序一变，读出来的值全部错位，而且程序不会报错，
 *    会在几百行之后以"输出是乱码"的形式爆炸。这是"数据结构即文件格式"。
 * ========================================================================*/

typedef struct {
    int dim;         /* 隐藏状态维度 dim：一次矩阵乘法之后向量有多长。
                      *   它同时也是每个注意力头维度的 n_heads 倍（dim = n_heads * head_size），
                      *   还决定 RMSNorm 的向量长度、注意力分数的分母。 */
    int hidden_dim;  /* 前馈网络隐藏维度：FFN 内部把 dim 升维到这么大再降回来。
                      *   stories15M = 768，是 dim 的 2.67 倍。 */
    int n_layers;    /* 层数 n_layers：Transformer 块堆了几层。
                      *   stories15M = 6，它是深度的主要来源。 */
    int n_heads;     /* 注意力头数 n_heads：dim 要被它整除（288 / 6 = 48）。
                      *   它决定把 dim 切成几份，每份独立做注意力。 */
    int n_kv_heads;  /* KV 头数 n_kv_heads：< n_heads 时启用 GQA（多查询分组）省显存。
                      *   stories15M = 6 == n_heads，所以 GQA 没生效，kv_mul = 1。 */
    int vocab_size;  /* 词表大小 vocabulary：token 总数。
                      *   ★ 负值是"权重不共享"的暗号（bit yikes，见第 6 段详解）。 */
    int seq_len;     /* 最大序列长度 seq_len：一次推理最多看多少个 token。
                      *   它决定 KV cache 的大小，也是 RoPE 遗留区的长度。 */
} Config;

/* ===========================================================================
 * 第 3 段：TransformerWeights —— 12 个指针，指向同一块内存的不同位置
 * ===========================================================================
 *
 *  ★ 这就是今天的核心认知：
 *      模型文件里只有**一个**连续的 float 大数组（15,204,000 个）。
 *      TransformerWeights 里这 12 个 float* **没有一个是 malloc 出来的**，
 *      它们的差别仅仅是"起始下标不同"。
 *
 *      float *data                          ← mmap 出来的整块内存
 *      │
 *      ├─ token_embedding_table  = data+0                    (第 0 项开始)
 *      ├─ rms_att_weight         = data+9,216,000
 *      ├─ wq                     = data+9,217,728
 *      ├─ ...
 *      └─ wcls                   = token_embedding_table     （共享时是同一个地址！）
 *
 *      换句话说：**权重不是 12 个数组，是 1 个数组的 12 个切片。**
 *
 *  ★ 为什么 shape 注释里"输出维度"写在前面？
 *      matmul 的签名是 matmul(xout, x, w, n, d)，
 *      内部算 xout[i] = Σ_j w[i*n + j] * x[j]，i 是输出神经元、j 是输入。
 *      行优先 + (out, in) 布局 → w 的一行就是"一个输出神经元"的所有输入权重，
 *      内层循环 j 遍历的是连续的内存 → cache 友好（Day 7 实测过 2.14x 差距）。
 *      所以 wq 是 (layer, dim, n_heads*head_size) 而不是 (layer, n_heads*head_size, dim)：
 *      dim = 288 是"输入"（每个头读全部 288 维），
 *      n_heads*head_size = 288 是"输出"（6 个头 × 48 维）。
 * ========================================================================*/

typedef struct {
    /* --- ① 嵌入表：把 token 编号变成向量 ----------------------------------- */
    /* shape (vocab_size, dim) = (32000, 288)
     * 作用：token_embedding_table[token] 就是第 token 个词的 288 维向量。
     *       模型的一切计算都从"查这一行"开始。
     * 排布：[vocab 0 的 288 个][vocab 1 的 288 个]...[vocab 31999 的 288 个]
     * ★ out=vocab 在前：给一个词，要一次读完它的 288 维（连续内存）→ cache 友好。 */
    float *token_embedding_table;

    /* --- ②③ 每层两个 RMSNorm 的缩放向量 ------------------------------------ */
    /* shape (n_layers, dim) = (6, 288)
     * 作用：rms_att_weight[l] 归一化第 l 层进入注意力的向量；
     *       rms_ffn_weight[l] 归一化第 l 层进入 FFN 的向量。
     * 注意：RMSNorm 只有"缩放"，没有"平移"（详见 Day 10）。 */
    float *rms_att_weight;
    float *rms_ffn_weight;

    /* --- ④⑤⑥⑦ 注意力的四个投影矩阵 ---------------------------------------- */
    /* shape (n_layers, dim, n_heads * head_size) = (6, 288, 288)
     * 作用：wq 把激活投影成 query（我在找什么）
     *       wk 投影成 key   （我是什么）
     *       wv 投影成 value （我携带的信息）
     *       wo 把多头拼接后的结果再投影回 dim 维（混合各个头的信息）
     * ★ 为什么 wq/wk/wv 的形状都是 dim × dim？
     *      因为 stories15M 的 n_kv_heads == n_heads == 6，输出维度 = 输入维度 = 288。
     *      如果 n_kv_heads 是 2（Llama-2 7B 就是 2），
     *      wk/wv 的形状会变成 (layer, dim, n_kv_heads*head_size) = (32, 4096, 1024)，
     *      输出维度只有 256，比输入 4096 小得多——这就是 GQA 省显存的地方。 */
    float *wq;   /* (layer, dim,            n_heads * head_size) */
    float *wk;   /* (layer, dim,            n_kv_heads * head_size) */
    float *wv;   /* (layer, dim,            n_kv_heads * head_size) */
    /* shape (n_layers, n_heads * head_size, dim) = (6, 288, 288)
     * ★ wo 的 out 和 in 换了位置！理由：输入是"拼接后的多头结果"（288 维），
     *   输出要回到"残差主干的 288 维"。形状上 (288, 288) 看着一样，
     *   但在 7B 模型里它是 (32, 4096, 4096)，语义完全不同。 */
    float *wo;   /* (layer, n_heads*head_size, dim) */

    /* --- ⑧⑨⑩ 前馈网络的三个矩阵（SwiGLU 结构，Day 10 详解）----------------- */
    /* shape (n_layers, dim, hidden_dim) = (6, 288, 768)
     * 作用：w1 升维，产生"门控信号"的原料 */
    float *w1;
    /* shape (n_layers, hidden_dim, dim) = (6, 768, 288)
     * 作用：w2 把 hidden_dim 降回 dim，完成"升维→非线性→降维"的 FFN */
    float *w2;
    /* shape (n_layers, dim, hidden_dim) = (6, 288, 768)
     * 作用：w3 升维，产生"被门控的内容"
     * ★ w1 和 w3 形状完全一样，但作用不同：
     *     out = w2( silu(w1(x)) ⊙ w3(x) )
     *         └── w1(x) 过 SiLU 当"门"，w3(x) 当"内容"，逐元素相乘（⊙）
     *     三个矩阵合起来占 3 × 6 × 288 × 768 = 3,981,312 个 float，
     *     是整个模型里最大的一块（占 26%）。 */
    float *w3;

    /* --- ⑪ 最后的 RMSNorm -------------------------------------------------- */
    /* shape (dim,) = (288,)
     * 作用：全部 6 层跑完后，在算 logits 之前再归一化一次 */
    float *rms_final_weight;

    /* --- ⑫ 输出分类器 ----------------------------------------------------- */
    /* shape (dim, vocab_size) = (288, 32000)
     * 作用：把 288 维的最终向量乘成 32000 个 logits（每个词一个分数）
     * ★ 权重共享时它就是 token_embedding_table 的同一个地址（少 36MB！）
     *   不共享时（vocab_size 写成负数）文件末尾才有独立的 wcls。 */
    float *wcls;
} TransformerWeights;

/* 把 Config + 权重 + 内存映射句柄打包成一个"完整的模型对象"
 * 为什么需要它：映射文件需要同时记住 fd（要 close）和 file_size（要 munmap），
 *           单靠一个 float* 记不住这些信息。 */
typedef struct {
    Config              config;   /* 超参数：模型的蓝图 */
    TransformerWeights  weights;  /* 权重：12 个语义指针 */
    int                 fd;       /* 文件描述符，free 时要 close */
    float              *data;     /* mmap 出来的内存首地址，free 时要 munmap */
    long long           file_size;/* 文件字节数，munmap 必须原样传回去。
                                   * ⚠️ Windows：ftell 返回 long（Windows 上 32 位），
                                   * 超过 2GB 的文件会溢出，要用 _fseeki64/_ftelli64 */
} Transformer;

/* ===========================================================================
 * 第 4 段：memory_map_weights —— 偏移量游标模式（本文件的心脏）
 * ===========================================================================
 *
 *  ★ 为什么这一步是全文件的心脏？
     *    因为在此之前，60MB 只是"一堆没有名字的字节"；在此之后，
     *    它变成了"嵌入表 / 每层两个 RMSNorm / 四个注意力矩阵 / 三个 FFN 矩阵"——
     *    后面 6 天所有的计算，访问的都是这里切出来的这些指针。
     *
     *  ★ 核心思想：不 malloc、不复制、不做任何花哨操作，
 *    只是让一个叫 ptr 的指针从内存开头一路"走"到尾，
 *    每到一个关键位置就"截"一个指针出来，给它起个语义名字。
 *
 *      ptr ──► [emb 9,216,000 个]
 *               │
 *               ├─ w->token_embedding_table = ptr   （截一个！名字叫"嵌入表"）
 *               │  ptr += vocab_size * dim          （走 9,216,000 步）
 *               ▼
 *             [rms_att 1,728 个]
 *               │
 *               ├─ w->rms_att_weight = ptr
 *               │  ptr += n_layers * dim
 *               ▼
 *             [wq 497,664 个] ...
 *
 *  这个模式和 Day 7 学的 w[i*n+j] 是**同一个思想的两个尺度**：
 *      w[i*n+j]  = 在"一层矩阵"内部按二维索引定位
 *      ptr += n  = 在"整个文件"内部按块偏移定位
 *      今天学的这行 ptr += 就是把 Day 7 的偏移公式套到了 1520 万个元素上。
 *
 *  ★ 整个 stories15M.bin 的完整排布（dim=288 hidden_dim=768 L=6 H=6 KV=6 V=32000 SL=256，
 *    head_size = 288/6 = 48）：
 *
 *      字节偏移              float 下标      内容                        个数       字节数
 *      ─────────────────────────────────────────────────────────────────────────────────
 *      0                     ─              Config（7 个 int）           7         28
 *      ─────────────────────────────────────────────────────────────────────────────────
 *      28                    0              token_embedding_table       9,216,000 36,864,000
 *                                            (32000 词 × 288 维)          占 60.6%
 *      36,864,028            9,216,000      rms_att_weight              1,728      6,912
 *                                            (6 层 × 288)
 *      36,870,940            9,217,728      wq                          497,664    1,990,656
 *                                            (6 层 × 288 × 288)
 *      38,861,596            9,715,392      wk                          497,664    1,990,656
 *      40,852,252            10,213,056     wv                          497,664    1,990,656
 *      42,842,908            10,710,720     wo                          497,664    1,990,656
 *      44,833,564            11,208,384     rms_ffn_weight              1,728      6,912
 *      44,840,476            11,210,112     w1                          1,327,104  5,308,416
 *                                            (6 层 × 288 × 768)
 *      50,148,892            12,537,216     w2                          1,327,104  5,308,416
 *                                            (6 层 × 768 × 288)
 *      55,457,308            13,864,320     w3                          1,327,104  5,308,416
 *      60,765,724            15,191,424     rms_final_weight            288        1,152
 *      ─────────────────────────────────────────────────────────────────────────────────
 *      60,766,876            15,191,712     freq_cis_real（已废弃）      6,144      24,576
 *                                            256 个位置 × 24 个频率
 *      60,791,452            15,197,856     freq_cis_imag（已废弃）      6,144      24,576
 *      ─────────────────────────────────────────────────────────────────────────────────
 *      60,816,028            15,204,000     文件结束
 *      ★ wcls：不占空间！vocab_size = +32000 > 0 → 权重共享
 *              wcls 就是 token_embedding_table 的同一个地址（data + 0）
 *
 *      合计 15,204,000 个 float × 4 字节 + 28 字节头 = 60,816,028 字节 ✓
 *      与 ls -l data/stories15M.bin 的结果完全一致。
 *
 *  ★ 再看 wq 这一块内部的排布（(6, 288, 288) 三维数组摊平）：
 *
 *      wq[l][i][j]  ≡  wq[l * 288 * 288 + i * 288 + j]
 *
 *      wq ──► ┌─────────────────────────┐ l=0 第 0 层
 *             │ wq[0][0][0..287]  第 0 个输出神经元  ┐ 288 个 float 连续
 *             │ wq[0][1][0..287]  第 1 个输出神经元  ┘
 *             │ ...                               共 288 行 = 82,944 个 float
 *             ├─────────────────────────┤ l=1 第 1 层（偏移 82,944）
 *             │ ...                     │ ... 依次类推，共 6 层
 *             └─────────────────────────┘ 结束于 497,664
 * ========================================================================*/

void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights)
{
    int head_size = p->dim / p->n_heads;

    /* ★★ 这一行是本函数最容易被学员忽略、却最关键的一行 ★★
     *
     * 看起来只是"把 int 赋值给 unsigned long long"，其实是在做**类型提升**：
     *
     *   n_layers 是 int（32 位，最大 2,147,483,647）
     *   下面所有的乘法 n_layers * dim * hidden_dim 如果全在 int 里算，
     *   对于 Llama-2 13B（n_layers=40, dim=5120, hidden_dim=13824）：
     *       40 * 5120 * 13824 = 2,829,619,200
     *                                      ↑ 超过 INT_MAX = 2,147,483,647
     *   int 溢出在 C 里是**未定义行为**（Day 7 实测过）：
     *   gcc 可能直接把这个乘法优化掉，程序不崩溃，但后面所有指针全错，
     *   最终以"输出乱码"或"段错误"的形式爆炸，而且极难定位。
     *
     *   提前把 n_layers 提升成 64 位，后面的乘法就全部在 64 位里进行：
     *   2,829,619,200 在 unsigned long long 里轻轻松松。
     *   ★ 记住这个套路：**只要涉及"模型大小"的乘法，第一个操作数就转成 64 位。** */
    unsigned long long n_layers = p->n_layers;

    /* --- ① 嵌入表：(vocab_size, dim) ----------------------------------- */
    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;

    /* --- ② 注意力前的 RMSNorm：(n_layers, dim) ----------------------- */
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;

    /* --- ③④⑤ Q/K/V 投影：(n_layers, dim, n_heads_or_kv_heads * head_size) */
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);

    /* --- ⑥ 多头输出投影：(n_layers, n_heads * head_size, dim) --------- */
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;

    /* --- ⑦ FFN 前的 RMSNorm：(n_layers, dim) ------------------------- */
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;

    /* --- ⑧⑨⑩ FFN 的 w1 / w2 / w3 ------------------------------------- */
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;

    /* --- ⑪ 最后的 RMSNorm：(dim,) ------------------------------------- */
    w->rms_final_weight = ptr;
    ptr += p->dim;

    /* --- 遗留区：RoPE 的预计算频率表，代码已不用，但文件里还在 -------- */
    /* ★ 这两行"什么也没干"却不能删，原因有三：
     *   ① **文件格式兼容**：早期的推理实现把预计算的旋转频率
     *      （cos/sin）预存进权重文件。现在改成位置到达时现算（Day 10 讲 RoPE），
     *      这块数据就成了没人读的死数据。但文件格式不能改——
     *      改了所有已发布的 .bin 权重就全部作废。
     *   ② **指针必须走到正确的位置**：不跳过它们，ptr 停的地方就错了，
     *      wcls 会被指向一堆垃圾数据，输出全是随机数。
     *   ③ 跳过的是 seq_len * head_size / 2 个 float：
     *      seq_len=256 个位置，每位置 head_size/2 = 24 个频率，
     *      实部 6,144 + 虚部 6,144 = 12,288 个 float = 49,152 字节。
     *
     *   教学要点：**读别人定的格式，不兼容就"跳过"，不要"改造"。**
     *   这跟"数据库读到旧版本字段"是一个道理。 */
    ptr += p->seq_len * head_size / 2;   /* 跳过 freq_cis_real（实部） */
    ptr += p->seq_len * head_size / 2;   /* 跳过 freq_cis_imag（虚部） */

    /* --- ⑫ 输出分类器：权重共享还是独立存 -------------------------------- */
    /* ★ "负 vocab_size 是暗号"这件事（这就是那种"读别人定的格式"的注释）：
     *   文件里只写了一个 vocab_size，没有"是否共享"这个字段。
     *   约定：vocab_size > 0 → 输入嵌入和输出分类器**共享**同一份权重
     *        vocab_size < 0 → 不共享，文件末尾有独立的 wcls
     *   为什么可以这么省？嵌入表查第 i 行 = 词 i 的"向量表示"，
     *   wcls 的第 i 行 = "输出词 i 的打分"，两者语义确实不同，
     *   但小模型（15M / 7B）参数紧张，强行共享能省下 36MB。
     *   stories15M 文件里存的是 +32000，所以走共享分支。
     *   —— **这种"用符号位藏标志位"的做法很脏，但现实中很常见，
     *      读代码时一定要翻注释，否则会以为是 bug。** */
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

/* ===========================================================================
 * 第 5 段：read_checkpoint —— 四步流水线
 * ===========================================================================
 *
 *      第 1 步  fopen + fread  读 28 字节 Config 头（用标准库，方便）
 *      第 2 步  fseek + ftell  算出文件总字节数（要传给 munmap）
 *      第 3 步  fclose        立刻关掉 FILE*（Config 已经在内存里了）
 *      第 4 步  open + mmap    用 POSIX 把整个文件贴进虚拟地址空间
 *
 *  ★ 为什么 Config 用 fread 读、权重却用 mmap 读？两个都是"读"，各有所长：
 *      fread  → 简单，会帮你做缓冲区管理，但 58MB 要一次搬进堆
 *      mmap   → 零拷贝，但需要先知道文件大小（所以必须先 fseek/ftell）
 *    头小（28 字节）就用最省事的 fread；体大（58MB）就用 mmap。
 *
 *  ★ fd 和虚拟内存是两个**互相独立**的生命周期，图示：
 *
 *      open(checkpoint, O_RDONLY)  ──►  fd = 3   （进程文件描述符表的第 4 格）
 *            │                              │
 *            │                              ├─► close(fd) 只是把这格标记成空
 *            │                              │    **已经建立的映射不会失效**
 *            │                              │    （POSIX 明确规定的行为）
 *            │                              ▼
 *            │                        munmap(data, size)
 *            │                              │  把那段虚拟地址还给操作系统
 *            ▼                              ▼
 *      进程地址空间：  ┌───────────────┐     文件在磁盘/page cache 里始终存在
 *                    │ 0x7f... 映射区 │  ← munmap 撤销的是"映射"，
 *                    └───────────────┘     不是"文件"，文件一个字节都不会变
 *
 *    两个常见误解：
 *      ✗ "close 了 fd，映射就失效了" → 错，POSIX 说 mmap 之后 fd 可立刻关闭
 *      ✗ "munmap 会删掉文件"          → 错，它只解除地址映射，不动磁盘内容
 *
 *  ★ 为什么**必须** munmap（否则 valgrind 会报泄漏）：
 *      ① mmap 划出的是进程虚拟地址空间里的一块区域。
 *         不 munmap，这块地址就永远被你的程序"占着"。
 *         加载一次模型占 58MB 虚拟地址，反复加载 100 次就地址空间耗尽了。
 *      ② valgrind 追踪的是"进程向操作系统要过的内存"。
 *         mmap 要了一块，它就记一笔；没有 munmap 就永远没有对应的"还"，
 *         于是报 `still reachable` / `definitely lost` 级别的泄漏。
 *         今天的 free_transformer() 就是为了让 valgrind 输出干净的
 *         `0 errors from 0 contexts`。
 * ========================================================================*/

void read_checkpoint(const char *checkpoint, Config *config, TransformerWeights *weights,
                     int *fd, float **data, long long *file_size)
{
    /* --- 第 1 步：读 Config 头 ------------------------------------------- */
    FILE *file = fopen(checkpoint, "rb");
    if (file == NULL) {
        /* 路径是调用者传的，这里只负责报错，不 exit —— 让上层决定怎么办 */
        fprintf(stderr, "无法打开模型文件：%s\n", checkpoint);
        return;
    }
    /* ★ 必须检查 fread 的返回值。它返回"成功读了几组数据"，
     *   我们请求 1 组。返回 0 说明文件太短（可能不是模型文件）。 */
    if (fread(config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "读取 Config 失败：%s（文件小于 %zu 字节，不像是模型文件）\n",
                checkpoint, sizeof(Config));
        fclose(file);
        return;
    }

    /* ★ "负 vocab_size 是权重不共享的暗号"（用符号位藏标志位的典型写法）：
     *   先用完符号信息（判断 shared），再把符号去掉拿到真实的词表大小。
     *   顺序不能反：先 abs 了就看不出正负了。
     * 顺带这里也暴露了一个坑：**同一份数据被写成了两个含义**，
     *      一个正负号承载了 bool 的信息。所以这种代码要立刻注释。 */
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);

    /* --- 第 2 步：算文件大小 -------------------------------------------- */
    /* fseek(SEEK_END) 把位置指针移到末尾；ftell 告诉我"我现在在第几字节"。
     * 两个必须配对使用：先定位，再查询。
     * ⚠️ Windows：long 是 32 位，ftell 对超过 2GB 的文件会溢出
     *   （Llama-2 7B 的权重约 27GB）。MSVC 用 _fseeki64/_ftelli64，
     *   MinGW/Cygwin 可用 fseeko/ftello。stories15M 只有 58MB，今天没事。 */
    fseek(file, 0, SEEK_END);
    *file_size = (long long)ftell(file);

    /* --- 第 3 步：立刻关掉 FILE* ----------------------------------------- */
    /* Config 已经在内存里了，FILE* 没有任何存在的理由。
     * ★ 更重要的是：这个 FILE* 和后面 open() 拿到的 fd 是**两套完全不同的句柄**，
     *   各有各的生命周期，后面 close(fd) 关不掉它。 */
    fclose(file);

    if (*file_size < (long long)sizeof(Config)) {
        fprintf(stderr, "文件太小：%s 只有 %lld 字节\n", checkpoint, *file_size);
        *fd = -1;
        *data = NULL;
        return;
    }

    /* --- 第 4 步：open + mmap ------------------------------------------- */
    /* O_RDONLY = 只读打开。我们绝不修改模型文件（60MB 全量写回毫无意义）。 */
    *fd = open(checkpoint, O_RDONLY);
    if (*fd == -1) {
        fprintf(stderr, "open 失败：%s（fd = -1，通常是没有读权限）\n", checkpoint);
        *data = NULL;
        return;
    }

    /* mmap 的五个参数，逐个解释：
     *   addr   = NULL  → 让操作系统自己挑一段空闲地址（我们不挑）
     *   length = file_size → 映射整个文件
     *   prot   = PROT_READ  → 这段内存只允许读（写会 SIGSEGV 崩溃）
     *   flags  = MAP_PRIVATE → 改动不写回文件（即使 prot 允许写也不写）
     *   fd     = *fd     → 从哪个文件读
     *   offset = 0      → 从文件第 0 字节开始
     *
     * ⚠️ Windows 上对应的两步是：
     *   HANDLE hMap = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
     *   void  *addr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
     *   没有 PROT_READ / MAP_PRIVATE 这种参数，而是 PAGE_READONLY / FILE_MAP_READ 标志。 */
    *data = (float *)mmap(NULL, (size_t)*file_size, PROT_READ, MAP_PRIVATE, *fd, 0);

    /* ★★ MAP_FAILED 检查是 mmap 唯一必需的错误处理 ★★
     *   mmap 失败时**不返回 NULL**，而是返回 (void*)-1，也就是 MAP_FAILED。
     *   只写 if (data == NULL) 是最经典的错误，程序会在下一行
     *   "尝试访问一个地址 0xFFFFFFFFFFFFFFFF" 时段错误，
     *   而且报错信息完全指不到 mmap 头上。
     *
     * ⚠️ Windows：MapViewOfFile 失败时返回的是 NULL，正好和 POSIX 相反。
     *   所以"if (data == NULL) 是错的"这句话只在 POSIX 上成立；
     *   换平台必须重新对照文档，别凭记忆搬代码。 */
    if (*data == MAP_FAILED) {
        fprintf(stderr, "mmap 失败：%s（可能内存不足，或文件被截断）\n", checkpoint);
        *data = NULL;
        close(*fd);
        *fd = -1;
        return;
    }

    /* 把 Config 之后的部分交给偏移游标去切。
     * ★ sizeof(Config)/sizeof(float) = 28/4 = 7：
     *   Config 是 7 个 int（28 字节），而我们的指针类型是 float*（步长 4 字节），
     *   所以必须换算成"7 个 float"才能正确跳过文件头。
     *   写成 sizeof(Config) 或 sizeof(Config)+1 都会让所有权重错位 3 个 float。 */
    float *weights_ptr = *data + sizeof(Config) / sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

/* 释放模型占用的资源：先 munmap 再 close
 * 输入：Transformer* t
 * 输出：无
 * 为什么要它存在：见第 5 段末尾——不 munmap 会漏虚拟地址、valgrind 会报泄漏。
 * ★ 顺序有讲究吗？没有强制要求，两者互不依赖。但习惯上先"解除映射"，
 *   再"关掉文件描述符"，读起来更符合"用完再关"的直觉。
 * ⚠️ Windows：对应的是 UnmapViewOfFile(t->data)（**没有长度参数**）和
 *   CloseHandle(t->fd)；而且 CreateFileMapping 得到的映射句柄也必须
 *   CloseHandle 一次——Windows 比 POSIX 多一个要关的句柄。
 *   valgrind 在 Windows 上不可用，可改用 Dr. Memory 或 VS 诊断工具。 */
static void free_transformer(Transformer *t)
{
    if (t->data != NULL && t->data != MAP_FAILED) {
        munmap(t->data, (size_t)t->file_size);   /* ★ 长度必须和 mmap 时一致 */
        t->data = NULL;
    }
    if (t->fd != -1) {
        close(t->fd);        /* ★ 关的是 fd，不是指针 */
        t->fd = -1;
    }
}

/* ===========================================================================
 * 教学辅助：定位模型文件
 * ===========================================================================
 *  学员可能站在 LLM.C/ 下运行（路径是 data/xxx），
 *  也可能站在 days/ 下运行（路径是 ../data/xxx）。
 *  与其让程序崩，不如自己按顺序试一遍，都失败才给清晰的提示。
 * ========================================================================*/

/* 按优先级依次尝试若干个路径，返回第一个能打开的
 * 输入：const char** paths（路径数组）、int n（数组长度）
 * 输出：成功返回首行字符串（调用者 printf 用），全失败返回 NULL
 * 为什么它存在：路径问题是最常见的"跑不起来"原因，且报错信息毫无信息量 */
static const char *locate_checkpoint(const char **paths, int n, char *chosen, size_t chosen_size)
{
    for (int i = 0; i < n; i++) {
        FILE *probe = fopen(paths[i], "rb");
        if (probe != NULL) {
            fclose(probe);
            /* ★ strncpy 不保证补 '\0'，所以手动补一个。这是 Day 5 讲过的坑。 */
            strncpy(chosen, paths[i], chosen_size - 1);
            chosen[chosen_size - 1] = '\0';
            return chosen;
        }
        printf("  ✗ 找不到：%s\n", paths[i]);
    }
    return NULL;
}

/* 打印 Config 的 7 个超参数 + 3 个派生量
 * 输入：const Config* p
 * 输出：一段人能读的表格
 * 为什么它存在：后面 6 天所有代码都要读这 7 个数字，它们是模型的身份证 */
static void print_config(const Config *p)
{
    printf("  【文件头里的 7 个超参数（Config，7 个 int = %zu 字节）】\n", sizeof(Config));
    printf("    dim        = %-6d   隐藏状态维度（向量长度）\n", p->dim);
    printf("    hidden_dim = %-6d   前馈网络隐藏维度\n", p->hidden_dim);
    printf("    n_layers   = %-6d   层数\n", p->n_layers);
    printf("    n_heads    = %-6d   注意力头数（dim 必须被它整除）\n", p->n_kv_heads ? p->n_heads : p->n_heads);
    printf("    n_kv_heads = %-6d   KV 头数（< n_heads 时启用 GQA）\n", p->n_kv_heads);
    printf("    vocab_size = %-6d   词表大小（读进来时已是 abs 后的正值）\n", p->vocab_size);
    printf("    seq_len    = %-6d   最大序列长度\n", p->seq_len);

    printf("  【派生量：文件里没有，必须自己算】\n");
    printf("    head_size = %-6d   = dim / n_heads = %d / %d   ← 每个头有 %d 维\n",
           p->dim / p->n_heads, p->dim, p->n_heads, p->dim / p->n_heads);
    printf("    kv_dim    = %-6d   = dim * n_kv_heads / n_heads = %d * %d / %d\n",
           p->dim * p->n_kv_heads / p->n_heads, p->dim, p->n_kv_heads, p->n_heads);
    printf("    kv_mul    = %-6d   = n_heads / n_kv_heads = %d / %d\n",
           p->n_heads / p->n_kv_heads, p->n_heads, p->n_kv_heads);
    if (p->n_kv_heads == p->n_heads) {
        printf("    ★ kv_mul = 1，说明 stories15M 用的是标准 MHA，"
               "GQA（多查询分组）在这里**没有生效**。\n");
    }
}

/* 一个权重的"档案"，用来把 12 个指针统一成一张表打印 */
typedef struct {
    const char *name;   /* 与 TransformerWeights 里的字段同名，方便对照 */
    char        shape[48]; /* 形状，如 "(32000, 288)"。用固定长度数组而不是
                          * char*，是为了避免"局部数组出了作用域就变野指针"
                          * 这个本课程在 Day 4 已经强调过的坑。 */
    float       *ptr;   /* 该权重的首地址 */
    long long    count; /* float 元素个数 */
} WeightDesc;

/* 填写 12 个权重的档案（顺序 = TransformerWeights 里的字段顺序）
 * 输入：TransformerWeights* w、const Config* p、WeightDesc* d（输出，12 格）
 * 输出：无
 * 为什么它存在：12 个指针手写 12 遍 printf 太啰嗦，
 *              而且"地址 / 元素数 / 字节数"三件事必须对齐才能看出排布 */
static void fill_weight_descs(const TransformerWeights *w, const Config *p, WeightDesc *d)
{
    long long head_size = p->dim / p->n_heads;
    long long kv_out    = p->n_kv_heads * head_size;
    long long qk_out    = p->n_heads * head_size;

    /* ① 嵌入表 */
    d[0].name  = "token_embedding_table";
    snprintf(d[0].shape, sizeof(d[0].shape), "(%d, %d)", p->vocab_size, p->dim);
    d[0].ptr   = w->token_embedding_table;
    d[0].count = (long long)p->vocab_size * p->dim;

    /* ② 注意力前 RMSNorm */
    d[1].name  = "rms_att_weight";
    snprintf(d[1].shape, sizeof(d[1].shape), "(n_layers, dim) = (%d, %d)",
             p->n_layers, p->dim);
    d[1].ptr   = w->rms_att_weight;
    d[1].count = (long long)p->n_layers * p->dim;

    /* ③④⑤ Q / K / V */
    d[2].name  = "wq";
    snprintf(d[2].shape, sizeof(d[2].shape), "(n_layers, dim, n_heads*head_size)");
    d[2].ptr   = w->wq;
    d[2].count = (long long)p->n_layers * p->dim * qk_out;

    d[3].name  = "wk";
    snprintf(d[3].shape, sizeof(d[3].shape), "(n_layers, dim, n_kv_heads*head_size)");
    d[3].ptr   = w->wk;
    d[3].count = (long long)p->n_layers * p->dim * kv_out;

    d[4].name  = "wv";
    snprintf(d[4].shape, sizeof(d[4].shape), "(n_layers, dim, n_kv_heads*head_size)");
    d[4].ptr   = w->wv;
    d[4].count = (long long)p->n_layers * p->dim * kv_out;

    /* ⑥ 多头输出投影 */
    d[5].name  = "wo";
    snprintf(d[5].shape, sizeof(d[5].shape), "(n_layers, n_heads*head_size, dim)");
    d[5].ptr   = w->wo;
    d[5].count = (long long)p->n_layers * qk_out * p->dim;

    /* ⑦ FFN 前 RMSNorm */
    d[6].name  = "rms_ffn_weight";
    snprintf(d[6].shape, sizeof(d[6].shape), "(n_layers, dim) = (%d, %d)",
             p->n_layers, p->dim);
    d[6].ptr   = w->rms_ffn_weight;
    d[6].count = (long long)p->n_layers * p->dim;

    /* ⑧⑨⑩ FFN 三矩阵 */
    d[7].name  = "w1";
    snprintf(d[7].shape, sizeof(d[7].shape), "(n_layers, dim, hidden_dim) = (%d, %d, %d)",
             p->n_layers, p->dim, p->hidden_dim);
    d[7].ptr   = w->w1;
    d[7].count = (long long)p->n_layers * p->dim * p->hidden_dim;

    d[8].name  = "w2";
    snprintf(d[8].shape, sizeof(d[8].shape), "(n_layers, hidden_dim, dim) = (%d, %d, %d)",
             p->n_layers, p->hidden_dim, p->dim);
    d[8].ptr   = w->w2;
    d[8].count = (long long)p->n_layers * p->hidden_dim * p->dim;

    d[9].name  = "w3";
    snprintf(d[9].shape, sizeof(d[9].shape), "(n_layers, dim, hidden_dim) = (%d, %d, %d)",
             p->n_layers, p->dim, p->hidden_dim);
    d[9].ptr   = w->w3;
    d[9].count = (long long)p->n_layers * p->dim * p->hidden_dim;

    /* ⑪ 最后的 RMSNorm */
    d[10].name  = "rms_final_weight";
    snprintf(d[10].shape, sizeof(d[10].shape), "(dim,) = (%d,)", p->dim);
    d[10].ptr   = w->rms_final_weight;
    d[10].count = p->dim;

    /* ⑫ 输出分类器（共享时不占空间，count 直接取 0） */
    d[11].name = "wcls";
    if (w->wcls == w->token_embedding_table) {
        /* 权重共享：形状写出来是为了说明它"本来"该长什么样 */
        snprintf(d[11].shape, sizeof(d[11].shape), "(%d,%d) ←与嵌入表共享",
                 p->dim, p->vocab_size);
    } else {
        snprintf(d[11].shape, sizeof(d[11].shape), "(dim,vocab) = (%d, %d)",
                 p->dim, p->vocab_size);
    }
    d[11].ptr   = w->wcls;
    d[11].count = (w->wcls == w->token_embedding_table)
                      ? 0
                      : (long long)p->dim * p->vocab_size;
}

/* ===========================================================================
 * 演示 1：read() 与 mmap() 的路线对比
 * 输入：const Transformer* t（已加载的模型）、const char* path（实际使用的文件路径）
 * 输出：两段耗时 + mmap 调用本身的耗时
 * 为什么它存在：把"零拷贝"从口号变成可以打印出来的数字
 * ========================================================================*/

static void demo_read_vs_mmap(const Transformer *t, const char *path)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] read() vs mmap() —— 两种读 58MB 文件的方式\n");
    printf("========================================================\n");

    if (t->data == NULL) {
        printf("  模型没加载成功，本演示跳过。\n");
        return;
    }

    struct timespec a, b;
    long long file_size = t->file_size;

    /* --- 路线 A：read() 复制到堆内存 --- */
    clock_gettime(CLOCK_MONOTONIC, &a);
    /* 故意只读文件的头 1MB 做对照，58MB 全读会拖慢课堂演示 */
    const long long probe = file_size < (1 << 20) ? file_size : (1 << 20);
    float *heap = (float *)malloc((size_t)probe);
    if (heap == NULL) {
        printf("  堆内存不足，read() 路线演示跳过。\n");
    } else {
        FILE *f = fopen(path, "rb");
        if (f != NULL) {
            /* fread 的返回值必须检查：返回"读了几组"，这里期望 probe/4 组 */
            size_t got = fread(heap, 1, (size_t)probe, f);
            clock_gettime(CLOCK_MONOTONIC, &b);
            double ms_read = (double)(b.tv_sec - a.tv_sec) * 1e3 +
                             (double)(b.tv_nsec - a.tv_nsec) / 1e6;
            fclose(f);
            printf("  路线 A  read()：把 %lld 字节复制进堆内存，耗时 %.3f ms\n",
                   (long long)got, ms_read);
            printf("           峰值内存 = 文件 %lld 字节 + 堆里又一份 %lld 字节\n",
                   file_size, (long long)got);
        }
        free(heap);
    }

    /* --- 路线 B：mmap() 零拷贝 --- */
    clock_gettime(CLOCK_MONOTONIC, &a);
    int fd2 = open(path, O_RDONLY);
    if (fd2 != -1) {
        float *m = (float *)mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd2, 0);
        clock_gettime(CLOCK_MONOTONIC, &b);
        double ms_mmap = (double)(b.tv_sec - a.tv_sec) * 1e3 +
                         (double)(b.tv_nsec - a.tv_nsec) / 1e6;
        if (m != MAP_FAILED) {
            printf("  路线 B  mmap()：只贴一个标签，耗时 %.3f ms\n", ms_mmap);
            /* ⚠️ Windows：unsigned long 是 32 位（LLP64），这一行会把 64 位地址
             * 截成 32 位打印。要看完整地址请改用 %p。 */
            printf("           虚拟地址 0x%012lx，物理内存用时才分配\n",
                   (unsigned long)(size_t)m);
            /* ★ 真正耗时的不是 mmap，是"第一次读"（缺页中断 + 读盘）。
             *   下面这行才是它真实的代价： */
            volatile float touch = m[0];
            (void)touch;
            clock_gettime(CLOCK_MONOTONIC, &a);
            /* 再读一次：这一页已经在内存里了，不会再缺页 */
            touch = m[0];
            clock_gettime(CLOCK_MONOTONIC, &b);
            double ms_second = (double)(b.tv_sec - a.tv_sec) * 1e3 +
                               (double)(b.tv_nsec - a.tv_nsec) / 1e6;
            printf("           首次读 m[0] 触发缺页中断；第二次读只需 %.6f ms\n", ms_second);
            printf("           ★ mmap 调用本身接近 0，真正的开销在你**碰到**数据的时刻。\n");
            munmap(m, (size_t)file_size);
        }
        close(fd2);
    }
}

/* ===========================================================================
 * 演示 2：把同一个文件映射两次，用指针相减量出映射长度
 * 输入：const Transformer* t、const char* path（实际使用的文件路径）
 * 输出：两次映射的地址、它们的距离、以及距离与文件大小的关系
 * 为什么它存在：这是课程计划里明确要求的课堂演示。
 *              它能直观说明 mmap 建立的是"虚拟地址 → 文件"的映射关系，
 *              而不是一份物理拷贝。
 * ========================================================================*/

/* 系统内存页大小（一般是 4096 字节）。
 * mmap 的长度和起始地址都必须按页对齐，这是内核的要求。
 * ⚠️ Windows：没有 sysconf。要用 GetSystemInfo(&si)，取 si.dwPageSize（通常 4096）；
 *   但 MapViewOfFile 挑选的基址是按 dwAllocationGranularity（通常 64KB）对齐的，
 *   下面"两次映射相邻、相减得长度"的演示在 Windows 上不会成立。 */
static long sys_page_size(void)
{
    long ps = sysconf(_SC_PAGESIZE);   /* POSIX 标准接口 */
    return (ps > 0) ? ps : 4096;       /* 万一失败就按最常见的 4096 兜底 */
}

/* 把 x 向上取整到 page 的整数倍 */
static long long align_up(long long x, long page)
{
    long long r = x % page;
    return (r == 0) ? x : x + (page - r);
}

static void demo_double_mapping(const Transformer *t, const char *path)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] 把同一个文件映射两次 —— 用指针相减量出映射长度\n");
    printf("========================================================\n");

    if (t->data == NULL) return;

    long page = sys_page_size();
    long long file_size = t->file_size;
    /* ★ mmap 的长度必须按页对齐：文件 60,816,028 字节不是 4096 的整数倍，
     *   最后一个不满的页也要被映射进来（多出来的字节读不到而已）。
     *   这就是为什么"指针相减量出来的长度"会比文件大小略大一点。 */
    long long map_len = align_up(file_size, page);

    printf("  文件真实大小        = %lld 字节\n", file_size);
    printf("  内存页大小 page     = %ld 字节\n", page);
    printf("  向上对齐后的映射长度 = %lld 字节 = %lld 页（向上取整）\n",
           map_len, map_len / page);
    printf("  ★ 差额 %lld 字节是最后一个不满的页，访问它会收到 SIGBUS。\n",
           map_len - file_size);

    /* ★ 文件的第 0 字节就是 Config 结构体的开头，不是 float。
     *   我们这里要重复 open 一份 fd —— 主流程持有的那个不能乱动，
     *   因为 free_transformer() 还要拿它去 close。 */
    int fd = open(path, O_RDONLY);
    if (fd == -1) {
        printf("  第二次 open 失败，跳过本演示。\n");
        return;
    }

    /* --- 两次独立的 mmap(NULL) ---------------------------------------------
     * ★ 为什么用 addr=NULL 而不是给个建议地址？
     *   Linux 的 mmap 从一个"映射基址"往**低地址方向**生长。
     *   连续两次请求同样大小的映射，内核通常会把第二块紧挨着第一块下方放，
     *   于是两个首地址之差**恰好等于映射长度**（页对齐之后）。
     *   这正是课程计划里"映射同一文件两次，用指针相减算出文件大小"的原理。
     *   ⚠️ 但方向不保证：第二块可能在下面（差为负），也可能被别的映射挤开。
     *     所以代码里取绝对值，并且打印实际方向。
     *   ⚠️ Windows：MapViewOfFile 的基址由系统挑选（按 64KB 分配粒度），
     *     两次映射之间没有"距离 = 映射长度"这种规律，
     *     这个实验只在 Linux 上有教学意义（原理本身仍是"映射 ≠ 拷贝"）。 */
    float *m1 = (float *)mmap(NULL, (size_t)map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m1 == MAP_FAILED) {
        printf("  第一次 mmap 失败，跳过本演示。\n");
        close(fd);
        return;
    }
    float *m2 = (float *)mmap(NULL, (size_t)map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m2 == MAP_FAILED) {
        printf("  第二次 mmap 失败，跳过本演示。\n");
        munmap(m1, (size_t)map_len);
        close(fd);
        return;
    }

    printf("\n  两次独立映射（addr 都传 NULL，交给内核挑）\n");
    printf("    m1 = %p\n", (void *)m1);
    printf("    m2 = %p\n", (void *)m2);
    printf("    两个虚拟地址%s，但看到的是同一批物理页。\n",
           (m1 == m2) ? "居然相同（说明内核复用了刚释放的区间）" : "不同");
    /* ★ 文件的前 4 个字节不是 float，是 Config 里的第一个 int（dim = 288）。
     *   如果按 float 读它，288 的位模式 0x00000120 会被当成一个
     *   小到几乎为 0 的非规格化浮点数，打印出来就是 0.000000。
     *   这正好提醒我们：文件里放什么类型，只有读的时候才知道。 */
    printf("    按 int 读 m1[0] 的位 = %d  ← 这才是真正的 dim\n", *(const int *)m1);
    printf("    按 float 读同一个位置 = %.6f  ← 位模式被误当成浮点数\n", (double)m1[0]);
    printf("    两者都指向文件第 0 字节，**只是解释方式不同**。\n");

    /* --- 用指针相减量出映射长度 -------------------------------------------
     * ★ 指针相减得到的是"相差几个元素"，不是字节数。
     *   因为 m1、m2 都是 float*，C 规定 a - b 的类型是 ptrdiff_t，
     *   单位是"元素"。要字节数必须先转成 char*（char 的大小恒为 1 字节）。 */
    long long floats_between = (long long)(m2 - m1);
    long long bytes_between  = (long long)((char *)m2 - (char *)m1);
    long long distance       = (bytes_between < 0) ? -bytes_between : bytes_between;

    printf("\n  【用指针相减量出映射长度】\n");
    printf("    m2 - m1              = %lld 个 float  （%s）\n",
           floats_between, (floats_between < 0) ? "m2 在 m1 下方" : "m2 在 m1 上方");
    printf("    (char*)m2 - (char*)m1 = %lld 字节\n", bytes_between);
    printf("    取绝对值             = %lld 字节\n", distance);
    printf("    我们请求的映射长度    = %lld 字节\n", map_len);
    printf("    文件真实大小          = %lld 字节\n", file_size);
    if (distance == map_len) {
        printf("    ✓ 距离 = 页对齐后的映射长度，两块映射紧挨着，一次相减就量出来了。\n");
    } else {
        printf("    （两块映射没有紧挨着，距离 %lld ≠ %lld；这也正常，\n", distance, map_len);
        printf("      说明中间还有别的映射。**这提醒我们别把这个技巧当成 API**，\n");
        printf("      生产代码里文件大小一律用 fseek/ftell 拿，那才是可靠的。)\n");
    }
    printf("    ★ 注意量出来的是 %lld 而不是 %lld：差的这 %lld 字节是最后一个不满的页。\n",
           map_len, file_size, map_len - file_size);

    /* 另一个方向的反证：数据指针自己走到末尾，看差多少 float */
    long long total_floats = (t->file_size - (long long)sizeof(Config)) / 4;
    printf("\n  【换一种量法：数据指针走到末尾】\n");
    printf("    data[0] 的地址      = %p\n", (void *)t->data);
    printf("    data[%lld] 的地址   = %p   ← 这一格已经越过文件末尾，**越界**\n",
           total_floats, (void *)(t->data + total_floats));
    printf("    两者相差            = %lld 字节 = (文件 %lld - 头 %zu)\n",
           (long long)((char *)(t->data + total_floats) - (char *)t->data),
           t->file_size, sizeof(Config));
    printf("    ★ 我们只**计算**了这个地址，从没解引用它，所以没出事。\n");
    printf("      这正是 Day 4 强调的：指针运算合法 ≠ 解引用合法。\n");

    /* ⚠️ Windows：没有 SIGSEGV 信号。往只读内存写入会触发结构化异常
     *   EXCEPTION_ACCESS_VIOLATION（0xC0000005），处理机制完全不同。 */
    printf("\n  【顺手验证 mmap 的只读性】PROT_READ 意味着写入会收到 SIGSEGV。\n");
    printf("    今天不真的去写它（会直接杀掉进程），Day 14 才讲怎么防御。\n");

    /* ★ 两个映射都要 munmap，漏掉任何一个都会让 valgrind 报泄漏 */
    munmap(m1, (size_t)map_len);
    munmap(m2, (size_t)map_len);
    close(fd);
}

/* ===========================================================================
 * 演示 3：完整的权重内存布局表
 * 输入：const Transformer* t
 * 输出：12 个权重的地址 / 形状 / 元素数 / 字节数 + 累计偏移
 * 为什么它存在：这就是课程计划里"画出 stories15M.bin 完整布局"的交付物
 * ========================================================================*/

static void demo_memory_layout(const Transformer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] stories15M.bin 的完整内存布局 —— 一个数组的 12 个切片\n");
    printf("========================================================\n");

    if (t->data == NULL) return;

    const Config *p = &t->config;
    WeightDesc d[12];
    fill_weight_descs(&t->weights, p, d);

    printf("  文件首地址 data = %p\n", (void *)t->data);
    printf("  文件大小 = %lld 字节 = %lld 个 float + %zu 字节 Config 头\n\n",
           t->file_size, (t->file_size - (long long)sizeof(Config)) / 4, sizeof(Config));

    printf("  %-22s %-38s %14s %14s\n", "字段名", "shape", "float 个数", "字节数");
    printf("  --------------------------------------------------------------------------\n");

    long long cum = 0;
    for (int i = 0; i < 12; i++) {
        printf("  %-22s %-38s %14lld %14lld\n",
               d[i].name, d[i].shape, d[i].count, d[i].count * 4);
        cum += d[i].count;
    }
    printf("  --------------------------------------------------------------------------\n");
    printf("  合计（含已废弃的 RoPE 遗留区）                            %14lld %14lld\n",
           cum + (long long)p->seq_len * (p->dim / p->n_heads) / 2 * 2,
           (cum + (long long)p->seq_len * (p->dim / p->n_heads) / 2 * 2) * 4);

    printf("\n  【12 个指针的地址（%p）】\n", (void *)t->data);
    printf("    token_embedding_table = %p\n", (void *)t->weights.token_embedding_table);
    printf("    rms_att_weight        = %p\n", (void *)t->weights.rms_att_weight);
    printf("    rms_ffn_weight        = %p\n", (void *)t->weights.rms_ffn_weight);
    printf("    wq                    = %p\n", (void *)t->weights.wq);
    printf("    wk                    = %p\n", (void *)t->weights.wk);
    printf("    wv                    = %p\n", (void *)t->weights.wv);
    printf("    wo                    = %p\n", (void *)t->weights.wo);
    printf("    w1                    = %p\n", (void *)t->weights.w1);
    printf("    w2                    = %p\n", (void *)t->weights.w2);
    printf("    w3                    = %p\n", (void *)t->weights.w3);
    printf("    rms_final_weight      = %p\n", (void *)t->weights.rms_final_weight);
    printf("    wcls                  = %p\n", (void *)t->weights.wcls);

    /* ★ 关键验证：每个指针相对 data 的偏移，应该等于"Config 头 + 前面所有块的和"。
     *   注意基准不是 0：data 指向文件第 0 字节，也就是 Config 结构体的开头。
     *   Config 是 7 个 int = 28 字节 = 7 个 float 的宽度，
     *   所以第一个权重（嵌入表）的偏移恰好是 **7**，不是 0。 */
    printf("\n  【验证：指针偏移 ≡ Config 头 + 累计 float 数】\n");
    printf("    基准：sizeof(Config)/sizeof(float) = %zu/%zu = %lld 个 float\n\n",
           sizeof(Config), sizeof(float), (long long)(sizeof(Config) / sizeof(float)));
    cum = (long long)(sizeof(Config) / sizeof(float));   /* 从 Config 头之后开始累计 */
    for (int i = 0; i < 11; i++) {   /* 只到 rms_final_weight，wcls 单独说 */
        long long off = (long long)(d[i].ptr - t->data);
        printf("    %-22s 偏移 %13lld float  累计应为 %-13lld %s\n",
               d[i].name, off, cum, (off == cum) ? "✓" : "✗ 不符！");
        cum += d[i].count;
    }
    printf("\n    wq 这一块内部（layer, 288, 288）的三级偏移，抽查验证：\n");
    printf("      wq[0][0][0]   = %p   （应等于 wq 本身）\n", (void *)(t->weights.wq + 0));
    printf("      wq[1][0][0]   = %p   （应等于 wq + 288*288 = wq + %d 个 float）\n",
           (void *)(t->weights.wq + 288 * 288), 288 * 288);
    printf("      wq[5][287][287]= %p  （应是 wq 最后一个元素 +1）\n",
           (void *)(t->weights.wq + (long long)6 * 288 * 288 - 1));
    printf("    （第 11 块 rms_final_weight 之后还有 %lld 个 float 的 RoPE 遗留区被跳过）\n",
           (long long)p->seq_len * (p->dim / p->n_heads) / 2 * 2);
    long long off_wcls = (long long)(t->weights.wcls - t->data);
    printf("\n    wcls 偏移 = %lld float", off_wcls);
    if (t->weights.wcls == t->weights.token_embedding_table) {
        printf("   ← 权重共享！与 token_embedding_table 完全同址 ✓\n");
        printf("      这省下了 %lld 字节（%.1f MB），是 stories15M 只有 58MB 的关键之一。\n",
               (long long)p->dim * p->vocab_size * 4,
               (double)p->dim * p->vocab_size * 4 / 1024.0 / 1024.0);
    } else {
        printf("   ← 权重不共享，文件末尾有独立的 wcls ✓\n");
    }
}

/* ===========================================================================
 * 演示 4：从 mmap 里真实读出权重值
 * 输入：const Transformer* t
 * 输出：一堆真实数字（不是编造的）
 * 为什么它存在：证明"指针真的指向了文件里的数据"，而不是一堆野指针。
 * ========================================================================*/

static void demo_real_weights(const Transformer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] 从 mmap 里真实读出权重值（这些数字真的来自 58MB 文件）\n");
    printf("========================================================\n");

    if (t->data == NULL) return;

    const TransformerWeights *w = &t->weights;
    int dim = t->config.dim;

    /* --- 4a：嵌入表第 0 行 = <unk> 的 288 维向量 --- */
    printf("  【4a】token_embedding_table 前 8 个元素 = 词 <unk>（id=0）的向量前 8 维\n");
    printf("    ");
    for (int i = 0; i < 8; i++) {
        printf("%9.6f ", (double)w->token_embedding_table[i]);
    }
    printf("\n");
    /* 统计一下这个向量的统计量，证明它不是一堆 0 */
    double sum = 0.0, sumsq = 0.0;
    double vmin = 1e30, vmax = -1e30;
    for (int i = 0; i < dim; i++) {
        double v = (double)w->token_embedding_table[i];
        sum += v;
        sumsq += v * v;
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    printf("    整行统计量（%d 维）：均值 %.6f  RMS %.6f  最小 %.6f  最大 %.6f\n",
           dim, sum / dim, sqrt(sumsq / dim), vmin, vmax);
    printf("    ★ 均值 %.6f 非常接近 0 —— 训练好的嵌入向量天然是中心化的。\n",
           sum / dim);
    printf("      而 RMSNorm 的权重（下面 4b）普遍大于 0.5，是可学习的增益。\n");

    /* --- 4b：RMSNorm 缩放向量 --- */
    printf("\n  【4b】rms_att_weight 前 8 个元素（第 0 层的缩放系数）\n");
    printf("    ");
    for (int i = 0; i < 8; i++) {
        printf("%9.6f ", (double)w->rms_att_weight[i]);
    }
    printf("\n");
    double wmin = 1e9, wmax = -1e9;
    for (int i = 0; i < dim; i++) {
        double v = (double)w->rms_att_weight[i];
        if (v < wmin) wmin = v;
        if (v > wmax) wmax = v;
    }
    printf("    范围 [%.6f, %.6f]  → 全是正数，这就是 RMSNorm 的\"可学习增益\"\n",
           wmin, wmax);
    printf("    ★ 回顾 Day 10 要实现的公式：o[j] = weight[j] * (ss * x[j])\n");
    printf("      这个 weight[j] 就是眼前这 288 个数，每层都不一样。\n");

    /* --- 4c：wq 第 0 层的前 8 个权重 --- */
    printf("\n  【4c】wq 第 0 层前 8 个元素（WQ[0][0][0..7]）\n");
    printf("    ");
    for (int i = 0; i < 8; i++) {
        printf("%9.6f ", (double)w->wq[i]);
    }
    printf("\n");
    printf("    第 0 层最后一个元素 wq[0][287][287] = %.6f\n",
           (double)w->wq[(long long)dim * dim - 1]);

    /* --- 4d：现场做一次 matmul，证明权重真的能用 --- */
    printf("\n  【4d】现场 matmul：拿 x=1 的向量乘 wq[0]，看输出的量级\n");
    float x[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    for (int i = 0; i < dim; i++) {
        float val = 0.0f;
        for (int j = 0; j < 8; j++) {
            val += w->wq[i * dim + j] * x[j];
        }
        printf("    q[%d] = %.4f\n", i, (double)val);
        if (i >= 4) break;   /* 只打前 5 个，别刷屏 */
    }
    printf("    ★ 这就是 Day 7 的 matmul(xout, x, w, n=dim, d=dim)，\n");
    printf("      只不过 x 只有前 8 维非零，所以内层循环 j 只跑到 8 就够了。\n");

    /* --- 4e：RMSNorm 最终权重的统计 --- */
    printf("\n  【4e】rms_final_weight 前 8 个元素（最后的归一化增益）\n    ");
    for (int i = 0; i < 8; i++) {
        printf("%9.6f ", (double)w->rms_final_weight[i]);
    }
    printf("\n    它的长度是 dim = %d，总共 %ld 字节。\n", dim, (long)dim * 4);
}

/* ===========================================================================
 * 演示 5：参数总量三方对账
 * 输入：const Transformer* t
 * 输出：一行"三种算法算出同一个数"的表格
 * 为什么它存在：这是本天的【验收】。三份账对得上，才说明我们读对了。
 * ========================================================================*/

static void demo_verify(const Transformer *t)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] 参数总量三方对账 —— 三种算法必须给出同一个数\n");
    printf("========================================================\n");

    if (t->data == NULL) return;

    const Config *p = &t->config;
    WeightDesc d[12];
    fill_weight_descs(&t->weights, p, d);

    /* 三本账统一口径：**只数权重，不数 28 字节的 Config 头**。
     * 记住 Config 占 7 个 float 的宽度（28/4），做任何"指针相减"时
     * 都要先把这一段减掉，否则每次都会多出 7。这是本文件最容易踩的坑。 */
    const long long header_floats = (long long)(sizeof(Config) / sizeof(float));

    /* 账本 A：把 12 块加起来 */
    long long sum_blocks = 0;
    for (int i = 0; i < 12; i++) sum_blocks += d[i].count;
    /* 加上被跳过的 RoPE 遗留区（wcls 共享时 count 为 0，不影响） */
    long long rope_skip = (long long)p->seq_len * (p->dim / p->n_heads) / 2 * 2;
    sum_blocks += rope_skip;

    /* 账本 B：文件大小反推 */
    long long from_file = (t->file_size - (long long)sizeof(Config)) / 4;

    /* 账本 C：从 data 出发量到文件末尾。
     * ★ 关键：必须写成 (end_ptr - data) 让**指针相减**先发生，
     *   结果的单位是"float 个数"。
     *   如果写成 (long long)end_ptr - (long long)data，那就是两个整数相减，
     *   单位变成了**字节**，答案会大 4 倍（60816000）。 */
    const float *end_ptr = t->data + (t->file_size - (long long)sizeof(Config)) / 4;
    long long from_cursor = (long long)(end_ptr - t->data);

    printf("  三本账统一口径：只数权重，不数开头 %zu 字节的 Config 头"
           "（= %lld 个 float）\n", sizeof(Config), header_floats);
    printf("\n");
    printf("  账本 A  逐块相加        = %lld 个 float\n", sum_blocks);
    printf("  账本 B  文件大小反推    = %lld 个 float  （(%lld - %zu) / 4）\n",
           from_file, t->file_size, sizeof(Config));
    printf("  账本 C  data 指针走到底 = %lld 个 float  （(末尾地址 - 首地址) / 4）\n",
           from_cursor);
    printf("\n");

    const long long expect = 15204000;   /* 15,204,000 = stories15M 的参数量 */
    printf("  期望值（手算）      = %lld 个 float = %lld 字节\n",
           expect, expect * 4 + (long long)sizeof(Config));
    printf("  实际文件            = %lld 字节（ls -l 可自行核对）\n\n", t->file_size);

    if (sum_blocks == from_file && from_file == from_cursor && from_file == expect) {
        printf("  ✓✓✓ 三方对账全部一致，权重切分正确！\n");
        printf("       这意味着：从这行往下，w->wq 等指针指向的位置分毫不差。\n");
    } else {
        printf("  ✗✗✗ 对账失败！权重切分有错，后面所有计算都会是错的。\n");
    }

    /* 占比统计，帮学生建立"哪块最大"的直觉 */
    printf("\n  【参数量分布：谁最占地】\n");
    printf("  %-24s %12s %8s\n", "权重", "float 个数", "占比");
    printf("  ----------------------------------------------------\n");
    for (int i = 0; i < 12; i++) {
        if (d[i].count == 0) {
            printf("  %-24s %12s %7s\n", d[i].name, "0", "共享");
            continue;
        }
        printf("  %-24s %12lld %7.2f%%\n", d[i].name, d[i].count,
               100.0 * (double)d[i].count / (double)expect);
    }
    printf("  %-24s %12lld %7.2f%%\n", "(RoPE 遗留区，已废弃)", rope_skip,
           100.0 * (double)rope_skip / (double)expect);
}

/* ===========================================================================
 * 程序入口
 * ===========================================================================*/
int main(int argc, char **argv)
{
    printf("########################################################\n");
    printf("#  Day 8 · 参数怎么进到内存里\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    /* --- 定位模型文件 ---------------------------------------------------- */
    printf("\n");
    printf("========================================================\n");
    printf(" [0] 定位模型文件\n");
    printf("========================================================\n");

    /* argv[1] 优先，然后默认路径，最后兜底路径。
     * 三级都失败才给清晰的中文错误提示并 return 1 —— 绝不 abort 崩溃。 */
    const char *paths[3];
    int n_paths = 0;
    if (argc > 1 && argv[1] != NULL) {
        paths[n_paths++] = argv[1];            /* ① 命令行指定 */
    }
    paths[n_paths++] = DEFAULT_CHECKPOINT;      /* ② LLM.C/ 下的默认路径 */
    paths[n_paths++] = FALLBACK_CHECKPOINT;    /* ③ days/ 下的兜底路径 */

    char chosen[256];
    const char *found = locate_checkpoint(paths, n_paths, chosen, sizeof(chosen));
    if (found == NULL) {
        fprintf(stderr, "\n");
        fprintf(stderr, "  ✗✗✗ 三个候选路径都打不开模型文件：\n");
        for (int i = 0; i < n_paths; i++) fprintf(stderr, "      %s\n", paths[i]);
        fprintf(stderr, "\n");
        fprintf(stderr, "  下一步怎么办：\n");
        fprintf(stderr, "    1) 确认你在 LLM.C/ 目录下运行（ls -l data/ 能看到 .bin 文件）\n");
        fprintf(stderr, "    2) 或者手动指定路径：./day08 data/stories15M.bin\n");
        fprintf(stderr, "    3) 模型文件应该长这样：60,816,028 字节 ≈ 58 MB\n");
        return 1;
    }
    printf("  ✓ 找到模型文件：%s\n", found);

    /* --- 加载模型 -------------------------------------------------------- */
    Transformer t;
    t.fd = -1;
    t.data = NULL;
    t.file_size = 0;
    read_checkpoint(found, &t.config, &t.weights, &t.fd, &t.data, &t.file_size);

    if (t.data == NULL) {
        fprintf(stderr, "\n  ✗✗✗ 加载失败：请检查文件是否完整（重新下载 data/stories15M.bin）\n");
        if (t.fd != -1) close(t.fd);
        return 1;
    }

    printf("\n");
    printf("========================================================\n");
    printf(" [0b] Config —— 模型的身份证\n");
    printf("========================================================\n");
    print_config(&t.config);

    demo_read_vs_mmap(&t, found);      /* [1] read vs mmap */
    demo_double_mapping(&t, found);    /* [2] 映射两次量出映射长度 */
    demo_memory_layout(&t);     /* [3] 完整布局表 */
    demo_real_weights(&t);      /* [4] 真实权重值 */
    demo_verify(&t);            /* [5] 参数总量对账 */

    /* --- 收尾：必须释放 --------------------------------------------------- */
    printf("\n");
    printf("========================================================\n");
    printf(" 释放资源：munmap + close\n");
    printf("========================================================\n");
    printf("  映射首地址 = %p，长度 = %lld 字节\n", (void *)t.data, t.file_size);
    printf("  文件描述符 fd = %d\n", t.fd);
    free_transformer(&t);
    printf("  ✓ munmap(addr, %lld) 已撤销虚拟映射\n", t.file_size);
    printf("  ✓ close(fd)    已释放文件描述符\n");
    printf("  ★ 不 munmap 的话 valgrind 会报泄漏；地址空间也一直被占着。\n");

    /* ---------- 收尾：小结 ---------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Day 8 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ 文件里只有一串裸字节：7 个 int 的 Config 头 + 15,204,000 个 float\n");
    printf("  ✓ read() = 复制一份进堆；mmap() = 给虚拟地址贴个文件标签，零拷贝\n");
    printf("  ✓ 四件套：open → mmap → munmap → close，两个句柄各自独立\n");
    printf("  ✓ MAP_FAILED ≠ NULL，mmap 失败返回 (void*)-1，必须单独判断\n");
    printf("  ✓ Config 7 个 int = 28 字节；60,816,028 = 28 + 15,204,000 × 4\n");
    printf("  ✓ 偏移量游标：一个连续 float 数组切出 12 个语义指针\n");
    printf("  ✓ unsigned long long n_layers = p->n_layers; 为 13B 模型防溢出\n");
    printf("  ✓ vocab_size > 0 → wcls 与嵌入表共享（省 36MB）\n");
    printf("  ✓ RoPE 遗留区 freq_cis_real/imag 已废弃，但必须 ptr += 跳过\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. mmap 失败时返回什么？为什么 if (data == NULL) 拦不住它？\n");
    printf("   2. `unsigned long long n_layers = p->n_layers;` 这一行为什么必须写？\n");
    printf("      如果直接写 ptr += n_layers * dim * hidden_dim，13B 模型会怎样？\n");
    printf("   3. 文件里 vocab_size 存的是 +32000，为什么代码里还要 abs()？\n");
    printf("      如果不写 abs()，memory_map_weights 会算出什么？\n");
    printf("\n");
    printf("  ★ 今天的位置：权重已经全部到位。剩下的只是把它们按顺序用起来——\n");
    printf("    Day 9 让句子变成 token，Day 10/11 造零件，Day 12 串成一次 forward。\n");
    printf("\n");
    printf("  明日预告 Day 9：让计算机读懂一句英语（分词 / BPE）\n");
    printf("########################################################\n");

    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day08_exercises.c）
 *
 *  [ ] 1. ★★  写一个 read_config_header(path, Config*) 用 fread 读文件头，
 *          并把读到的 7 个 int 用 %d 打印出来；故意拿 tokenizer.bin 去读，
 *          观察会读出什么样的垃圾值。
 *          在哪儿用得上：Day 5 的 read_config、Day 14 的命令行 -m 参数解析
 *
 *  [ ] 2. ★★  写一个 file_size_of(const char *path)：fopen → fseek(0,SEEK_END)
 *          → ftell → fclose，返回字节数。
 *          验收：对 data/stories15M.bin 返回 60816028
 *          在哪儿用得上：mmap 必须知道长度；read_checkpoint 的第 2 步
 *
 *  [ ] 3. ★★★ 写一个 weight_byte_offset(const Config *p, int layer, int i, int j)
 *          返回 wq[l*dim*dim + i*dim + j] 相对文件开头的**字节**偏移。
 *          验收：layer=0, i=0, j=0 → 28；layer=1, i=0, j=0 → 28 + 497664*4
 *          在哪儿用得上：把 C 里的偏移公式翻译成"od 命令的偏移"，方便 hexdump 验证
 *
 *  [ ] 4. ★★★ 用 fseek + fread 定位到文件的第 1000 个 float 并读出它的值，
 *          再用 mmap 读同一个位置，比对两者是否一致。
 *          验收：两个值一位不差
 *          在哪儿用得上：证明 fread 和 mmap 看到的是同一批字节（排查错位问题）
 *
 *  [ ] 5. ★★★★ 自己实现一个"按偏移量切指针"的分段函数：
 *          给定 base 和一串 (名字, 元素数)，输出每个块的起止 float 下标，
 *          并画成 ASCII 条形图（长度按比例）。
 *          在哪儿用得上：这就是 memory_map_weights 的通用版；
 *              换成 7B 模型（40 层、4096 维）同样能跑
 *
 * ==========================================================================*/
