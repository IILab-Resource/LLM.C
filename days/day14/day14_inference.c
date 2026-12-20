/* ============================================================================
 *  Day 14 · 组装成一个会写故事的东西
 *  ---------------------------------------------------------------------------
 *  ★ 今天没有新零件。今天做的事是：把所有零件串起来，跑通，然后验收。
 *
 *    是什么          一句话就能说清的数据流：加载 → 编码 → 循环 → 回收
 *    为什么需要      前面 6 天每个零件都能单独跑，为什么还写不出故事？
 *                    因为它们从来没有在同一个进程、同一个循环里协作过
 *    为什么是这种形式 为什么这个文件按"运行时用到的顺序"分区，而不是按学习顺序
 *    用 C 手写        8 个部分、约 3000 行，串成 ./day14 -i "..." -n 100
 *    在整体流程里的位置 这是 14 天的终点：程序会自己写故事了
 *
 *  学习目标：
 *    1. 把前 6 天的零件合并成**一份**可发布、可运行的程序，
 *       并且能指着任意一行说出"它在解决什么问题、输入输出是什么、有什么坑"
 *    2. 完整走通一遍数据流：build_transformer → build_tokenizer → build_sampler
 *       → generate / chat，并把 60MB 权重 + 32000 词表 + KV cache 的生命周期
 *       管到 valgrind 一行不报
 *    3. 用上 6 个教学开关：-T 分词器自检 / -w 权重统计 / -d 分级调试 /
 *       -l top-k / -r 残差开关 / -u 强制 GQA
 *    4. 学会用 -O3 / -Ofast / -march=native / OpenMP 做**可测量**的性能优化
 *    5. 能说出几个"签名看起来奇怪"的地方，**并解释它为什么必须长这样**：
 *       为什么 KV cache 要三维扁平化、为什么 sample 要就地改 logits、
 *       为什么 forward 固定返回 s->logits 而不是拷贝
 *
 *  新引入的 C 语法：#ifdef _OPENMP 条件编译、omp_get_max_threads / _OPENMP 环境变量、
 *                    手写 argparse 里"有值参数 / 无值参数"两种解析形态、
 *                    -Wall -Wextra 零警告的写法规范（const 正确性、有符号/无符号比较）、
 *                    popen / pclose（结业收尾时真的把 `make help` 跑起来给你看）
 *  前置知识：Day 8（mmap 与权重加载）、Day 9（BPE 分词器）、
 *            Day 10（rmsnorm / softmax / silu / RoPE / matmul）、
 *            Day 11（多头注意力、GQA、KV cache）、
 *            Day 12（完整 forward）、Day 13（采样策略）、
 *            ★ Day 1（gcc 四步流水线 + Make 是什么：`make dayNN` 就是你今天的入口）
 *
 *  编译（单线程，最稳）：
 *      gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter \
 *          -o day14 days/day14_inference.c -lm
 *      gcc -O3 -std=c11 -fopenmp -Wall -Wextra \
 *          -o day14 days/day14_inference.c -lm                 （多线程，推荐）
 *  构建（★ Day 1 讲过 Make，这里是它第一次真正派上用场）：
 *      make dayNN        编译并运行某一天（时间戳没变就跳过 gcc）
 *      make all          编译全部 14 天
 *      make perf         ★ 编译优化等级性能矩阵 —— 今天下午手敲 5 次的那 5 条命令
 *      make threads      ★ OpenMP 线程数加速比实测（1/2/4/8 线程）
 *      make story        ★ 生成小故事
 *      make help         列出所有目标
 *  运行：
 *      ./day14 data/stories15M.bin -z data/tokenizer.bin \
 *            -i "Once upon a time" -n 100 -t 1.0 -p 0.9     ★ 结业验收命令
 *      ./day14 data/stories15M.bin -z data/tokenizer.bin -T  分词器自检
 *      ./day14 --help                                          看全部开关
 *
 *  【验收】`-i "Once upon a time" -n 100 -t 1.0 -p 0.9` 输出一段**通顺的英文小故事**；
 *          `-T` 打印 5 个 ✓；`-d/-w/-r/-u/-l` 五个开关都真的生效；
 *          结尾打印"结业清单"；`valgrind --leak-check=full` 报 0 errors；
 *          结业清单之后打印「结业感言」框、「接下来能做的 5 件事」，
 *          以及 `make help` 的**真实输出**（不是写死的示例文本）。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* ===========================================================================
 *  ★★★ 这份程序由什么组成：一句话数据流 + 8 个分区 ★★★
 * ---------------------------------------------------------------------------
 *  一句话数据流（main() 里就是按这四行顺序写的）：
 *
 *      加载模型 → 建词表 → 建采样器 → 提示词编码成 token
 *         └─► 循环 { 前向传播 → 从分布里挑一个 → 还原成字符打印 }
 *              └─► 报 tok/s → 逐块还内存 → 打印结业清单
 *
 *  ★ 这 8 个分区按**运行时用到的顺序**排，不按学习顺序排。
 *    为什么？因为读一个程序最自然的顺序是"它开机后都干了什么"，
 *    而不是"我是第几天学的"。等程序跑起来了，再回头对照
 *    Day 8/9/10/11/12/13 的讲义，每一段都会突然变得眼熟。
 *
 *  ┌────┬───────────────────────────────────┬────────────────────────────────────┐
 *  │ 部分│ 站点                              │ 它解决什么问题                     │
 *  ├────┼───────────────────────────────────┼────────────────────────────────────┤
 *  │  1 │ 让文件里的数字变成有名字的矩阵      │ 3 个结构体，0 行可执行代码          │
 *  │  2 │ 让 60MB 的参数进入内存             │ mmap 零拷贝 + 指针游标切 11 个矩阵  │
 *  │  3 │ 五个数值零件                        │ 归一化/概率化/矩阵乘/门控/旋转      │
 *  │  4 │ 一次前向传播                        │ ★ 一个 token → 32000 个分数 ★     │
 *  │  5 │ 让计算机读懂一句英语                │ 文本 ⇄ token id（分词器）          │
 *  │  6 │ 从概率里挑出下一个词                │ 32000 个分数 → 1 个 token          │
 *  │  7 │ 把上面两件事串进一个循环            │ 生成 / 对话，外加长度限制与截断     │
 *  │  8 │ 命令行接口与结业清单                │ 让你能控制它，并证明它真的跑通了    │
 *  └────┴───────────────────────────────────┴───────────────────────────────────┘
 *
 *  ★ 在这个文件里，**没有一个函数是"抄来的"**：
 *    它们全是你在过去 6 天里一行一行敲过、当天就验证过的东西。
 *    今天唯一的新事，是让它们在同一个进程里、在同一个循环里、
 *    按同一个顺序互相调用 —— 然后看着输出变成一段英文。
 *
 *  ★ 平台说明：本课程只讲 Linux / macOS，用的是 POSIX 的 open/mmap/clock_gettime。
 *    在 Windows 上这三个接口都不存在，需要自己补一层垫片函数
 *    （本课程把那个分支删掉了，因为它对理解推理流程没有贡献）。
 * ========================================================================*/

/* clock_gettime / mmap / open 都是 POSIX 接口，
 * 在 -std=c11 严格模式下默认不暴露，必须先定义 _POSIX_C_SOURCE。
 * ★ 这一行必须写在所有 #include 之前，否则 gcc 会报
 *   "error: implicit declaration of function 'mmap'"。 */
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>    /* malloc / free / calloc / exit / atoi / atof / abs */
#include <string.h>    /* strcmp / strlen / memcpy / memset / strcpy / sprintf / strncpy */
#include <ctype.h>     /* isprint / isspace（safe_printf 用） */
#include <time.h>      /* clock_gettime / time */
#include <math.h>      /* sqrtf / expf / powf / cosf / sinf / logf */
#include <fcntl.h>     /* open / O_RDONLY */
#include <unistd.h>    /* close */
#include <sys/mman.h>  /* mmap / munmap / MAP_PRIVATE / PROT_READ / MAP_FAILED */

#ifdef _OPENMP
#include <omp.h>       /* OpenMP：仅在 -fopenmp 时才存在 */
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 1 部分 · 让文件里的数字变成有名字的矩阵
 *  ---------------------------------------------------------------------------
 *  本部分只有三个 typedef，不含任何可执行逻辑。
 *  但整份 60MB 的模型文件"是什么"，全写在这三个结构体里。
 *  ========================================================================*/

/* ---------------------------------------------------------------------------
 * Config —— 模型的"身份证"（7 个 int = 28 字节）
 * ---------------------------------------------------------------------------
 *  文件开头 28 个字节就是这个结构体的原始内存：
 *
 *      字节偏移  0    4     8     12    16    20    24
 *              ┌────┬─────┬─────┬─────┬─────┬─────┬────┐
 *              │dim │hid  │ L   │ H   │n_kv │vocab│seq │
 *              └────┴─────┴─────┴─────┴─────┴─────┴────┘
 *              288  768   6     6     6    32000 256
 *
 *  ★ sizeof(Config) = 7 × 4 = 28 字节（注意不是 24，因为有 7 个字段）。
 *  ★ 字段顺序绝对不能改：fread 按内存字节顺序读，改了顺序全部错位，
 *    而且**不会报错**，只会在几百行之后以"输出乱码"的形式爆炸。
 *    这就是"数据结构即文件格式"。
 *
 *  【为什么必须是 struct 而不是 7 个散装 int】
 *    fread(config, sizeof(Config), 1, file) 一次就把 28 字节搬进内存，
 *    不用管字段有几个、每个多大；而如果分开存 7 个变量，
 *    就得手写 7 次 fread，任何一处漏了都会读出垃圾值。
 *  ---------------------------------------------------------------------- */
typedef struct {
    int dim;         /* 隐藏状态维度：向量多长。dim = n_heads × head_size */
    int hidden_dim;  /* 前馈网络隐藏维度：FFN 内部升维到这么大（768） */
    int n_layers;    /* 层数：Transformer 块堆了几层（6） */
    int n_heads;     /* 注意力头数：dim 要被它整除（288/6 = 48） */
    int n_kv_heads;  /* KV 头数：< n_heads 时启用 GQA 省显存（6 → 不生效） */
    int vocab_size;  /* 词表大小（32000）。★ 负值是"权重不共享"的暗号 */
    int seq_len;     /* 最大序列长度（256）。决定 KV cache 大小 */
} Config;

/* ---------------------------------------------------------------------------
 * TransformerWeights —— 12 个指针，全部指向同一块 mmap 内存
 * ---------------------------------------------------------------------------
 *  ★★ 全课最关键的认知：
 *      模型文件里只有**一个**连续的 float 大数组。
 *      这 12 个 float* **没有一个是 malloc 出来的**，
 *      它们的差别仅仅是"起始下标不同"。
 *
 *      float *data                     ← mmap 出来的整块内存
 *      │
 *      ├─ token_embedding_table = data + 0          (第 0 项开始)
 *      ├─ rms_att_weight        = data + 9,216,000
 *      ├─ wq                    = data + 9,217,728
 *      └─ wcls                  = token_embedding_table（共享时同址！）
 *
 *      一句话：**权重不是 12 个数组，是 1 个数组的 12 个切片。**
 *
 *  ★ 为什么 shape 里"输出维度"写在前面？
 *      matmul 签名是 (xout, x, w, n, d)，内部算 xout[i] = Σ_j w[i*n+j]*x[j]。
 *      行优先 + (out,in) 布局 → w 的一行 = 一个输出神经元的全部输入权重，
 *      内层循环 j 遍历连续内存 → cache 友好（Day 7 实测 2.14 倍差距）。
 * ---------------------------------------------------------------------- */
typedef struct {
    /* ① 嵌入表 (vocab_size, dim) = (32000, 288)
     * 模型的一切计算都从"查这一行"开始：w->token_embedding_table + token*dim */
    float *token_embedding_table;

    /* ②③ 每层两个 RMSNorm 的缩放向量 (n_layers, dim) = (6, 288)
     * 注意：RMSNorm 只有"缩放"，没有"平移"（Day 10）。 */
    float *rms_att_weight;
    float *rms_ffn_weight;

    /* ④⑤⑥⑦ 注意力的四个投影矩阵
     * wq : (layer, dim, n_heads    * head_size) = (6, 288, 288)
     * wk : (layer, dim, n_kv_heads * head_size) = (6, 288, 288)
     * wv : (layer, dim, n_kv_heads * head_size) = (6, 288, 288)
     * wo : (layer, n_heads*head_size, dim)      = (6, 288, 288)  ← out/in 互换
     * GQA 生效时 wk/wv 的输出维度 = n_kv_heads*head_size < dim，这就是省显存的地方。 */
    float *wq;
    float *wk;
    float *wv;
    float *wo;

    /* ⑧⑨⑩ 前馈网络三矩阵（SwiGLU：out = w2( silu(w1(x)) ⊙ w3(x) )）
     * w1/w3 : (layer, dim,        hidden_dim) = (6, 288, 768)
     * w2    : (layer, hidden_dim, dim)        = (6, 768, 288)
     * ★ 三者合计 3×6×288×768 = 3,981,312 个 float，占全模型 26%，
     *   是模型里最大的一块。 */
    float *w1;
    float *w2;
    float *w3;

    /* ⑪ 最后的 RMSNorm (dim,) = (288,)。6 层跑完、算 logits 之前再归一化一次。 */
    float *rms_final_weight;

    /* ⑫ 输出分类器 (dim, vocab_size) = (288, 32000)
     * 把 288 维最终向量乘成 32000 个分数，每个词一个。
     * ★ 权重共享时它就是 token_embedding_table 的同一个地址（省 36MB）。 */
    float *wcls;
} TransformerWeights;

/* ---------------------------------------------------------------------------
 * Transformer —— "完整的模型对象"
 * ---------------------------------------------------------------------------
 *  为什么需要它？munmap() 需要知道"解除哪一段映射、多长"，close() 需要知道
 *  "关哪个 fd"，forward 还需要拿到那几块激活缓冲区。
 *  单个 float* 记不住这些信息，所以必须打包成一个"模型对象"，
 *  好让后面每个函数只接收一个指针就能把模型用起来。
 * ---------------------------------------------------------------------- */
typedef struct {
    Config              config;    /* 超参数：模型的蓝图 */
    TransformerWeights  weights;   /* 权重：12 个语义指针 */
    struct RunState_    *state;    /* 激活缓冲区（第 4 部分完整定义） */
    /* 以下 3 个字段唯一的用途是"把内存正确地还回去"：
     * 没有它们，free_transformer() 既不知道关哪个 fd，
     * 也不知道 munmap 的时候长度该传多少（长度必须和 mmap 时一字不差）。 */
    int                 fd;        /* 文件描述符，free 时要 close() */
    float              *data;      /* mmap 首地址，free 时要 munmap() */
    long long           file_size; /* 文件字节数，munmap 必须原样传回去 */
} Transformer;

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 2 部分 · 让 60MB 的参数进入内存
 *  ---------------------------------------------------------------------------
 *  这一段要回答的问题是："60MB 的文件怎么变成能下标访问的矩阵？"
 *    ① read() vs mmap()：一个复制，一个贴标签
 *    ② fd 与虚拟内存是**两个互相独立**的生命周期 → 所以要 close + munmap
 *    ③ memory_map_weights：偏移量游标 ptr 不断前移，切出 11 个语义指针
 *    ④ 负 vocab_size 是暗号 / RoPE 遗留区必须跳过
 *  ========================================================================*/

/* ---------------------------------------------------------------------------
 * 作用：把模型文件里的一个连续 float 大数组，按顺序切成一堆语义指针
 * 输入：w=输出结构体  p=配置  ptr=权重数据首地址  shared_weights=是否复用嵌入表
 * 输出：w 的 12 个字段全部指向正确位置
 * 注意：ptr 是"游标"，每切一段就 += 段长，这是全文件最关键的技巧
 * ------------------------------------------------------------------------- */
void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights)
{
    int head_size = p->dim / p->n_heads;

    /* ★★ 本函数最容易被忽略、却最关键的一行 ★★
     * 看起来只是"int 赋给 unsigned long long"，其实在做**类型提升**：
     *   n_layers 是 int（32 位）。下面所有乘法若全在 int 里算，
     *   对 Llama-2 13B（n_layers=40, dim=5120, hidden_dim=13824）：
     *       40 × 5120 × 13824 = 2,829,619,200 > INT_MAX = 2,147,483,647
     *   int 溢出在 C 里是**未定义行为**：gcc 可能直接优化掉这个乘法，
     *   程序不崩，但后面所有指针全错，最终以"输出乱码/段错误"的形式爆炸。
     *   提前提升成 64 位，后面全部安全。
     *   ★ 记住套路：**只要涉及"模型大小"的乘法，第一个操作数就转 64 位。** */
    unsigned long long n_layers = (unsigned long long)p->n_layers;

    /* --- ① 嵌入表：(vocab_size, dim) ----------------------------------- */
    w->token_embedding_table = ptr;
    ptr += (unsigned long long)p->vocab_size * p->dim;

    /* --- ② 注意力前的 RMSNorm：(n_layers, dim) ------------------------ */
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;

    /* --- ③④⑤ Q/K/V 投影 ---------------------------------------------- */
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);

    /* --- ⑥ 多头输出投影：(n_layers, n_heads*head_size, dim) ----------- */
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;

    /* --- ⑦ FFN 前的 RMSNorm：(n_layers, dim) -------------------------- */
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
    /* 这两行"什么也没干"却不能删，原因有三：
     *   ① **文件格式兼容**：早期版本把预计算的 cos/sin 存在文件里。
     *      现在改成 pos 到达时现算（Day 10），这块数据成了没人读的死数据。
     *      但文件格式不能改——改了所有已发布的 .bin 权重全部作废。
     *   ② **指针必须走到正确位置**：不跳过，wcls 会指向一堆垃圾，输出全是随机数。
     *   ③ 跳过的是 seq_len × head_size / 2 个 float ×2（实部+虚部）：
     *      256 × 24 = 6,144 ×2 = 12,288 个 float = 49,152 字节。
     *
     *   ★ 教学要点：**读别人定的格式，不兼容就"跳过"，不要"改造"。** */
    ptr += (unsigned long long)p->seq_len * head_size / 2;  /* freq_cis_real  */
    ptr += (unsigned long long)p->seq_len * head_size / 2;  /* freq_cis_imag  */

    /* --- ⑫ 输出分类器：权重共享还是独立存 -------------------------------- */
    /* ★ "负 vocab_size 是暗号"（原注释：bit yikes）：
     *   文件里只写了一个 vocab_size，没有"是否共享"这个字段。约定：
     *     vocab_size > 0 → 输入嵌入与输出分类器**共享**同一份权重
     *     vocab_size < 0 → 不共享，文件末尾有独立的 wcls
     *   为什么可以这么省？嵌入表查第 i 行 = 词 i 的"向量表示"，
     *   wcls 第 i 行 = "输出词 i 的打分"，语义确实不同，
     *   但小模型（15M）参数紧张，共享能省 36MB。
     *   stories15M 存的是 +32000，所以走共享分支。
     *   —— **用符号位藏标志位很脏但现实中很常见，读代码时一定翻注释。** */
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

/* ---------------------------------------------------------------------------
 * 作用：把 checkpoint 文件变成"可用的权重指针"，四步流水线
 * 输入：checkpoint 路径、Config*、TransformerWeights*、fd/data/file_size 的输出地址
*  输出：无（成功时 config / weights / fd / data / file_size 全部被填好）
 * 注意：Config 用 fread（28 字节，最省事），权重用 mmap（58MB，零拷贝）
 *
 *   第 1 步  fopen + fread  读 28 字节 Config 头（标准库，方便）
 *   第 2 步  fseek + ftell  算文件总字节数（munmap 时必须原样传回）
 *   第 3 步  fclose        立刻关掉 FILE*（Config 已经在内存里了）
 *   第 4 步  open + mmap    用 POSIX 把整个文件贴进虚拟地址空间
 * ------------------------------------------------------------------------- */
void read_checkpoint(const char *checkpoint, Config *config, TransformerWeights *weights,
                     int *fd, float **data, long long *file_size)
{
    /* --- 第 1 步：读 Config 头 ------------------------------------------- */
    FILE *file = fopen(checkpoint, "rb");
    if (file == NULL) {
        fprintf(stderr, "无法打开模型文件：%s\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    /* ★ 必须检查 fread 返回值：它返回"成功读了几组"，我们请求 1 组。
     *   返回 0 说明文件太短（可能不是模型文件）。 */
    if (fread(config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "读取 Config 失败：%s（文件小于 %zu 字节，不像是模型文件）\n",
                checkpoint, sizeof(Config));
        fclose(file);
        exit(EXIT_FAILURE);
    }

    /* ★ "负 vocab_size 是权重不共享的暗号"。先用完符号信息（判 shared），
     *   再去掉符号拿真实词表大小。顺序不能反：先 abs 了就看不出正负。 */
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);

    /* --- 第 2 步：算文件大小 -------------------------------------------- */
    /* fseek(SEEK_END) 把位置指针移到末尾，ftell 告诉我"我现在在第几字节"。
     * 两个必须配对：先定位，再查询。 */
    fseek(file, 0, SEEK_END);
    *file_size = (long long)ftell(file);

    /* --- 第 3 步：立刻关掉 FILE* ----------------------------------------- */
    /* ★ 更重要的是：这个 FILE* 与后面 open() 拿到的 fd 是**两套完全不同的
     *   句柄**，各有各的生命周期，后面 close(fd) 关不掉它。 */
    fclose(file);

    if (*file_size < (long long)sizeof(Config)) {
        fprintf(stderr, "文件太小：%s 只有 %lld 字节\n", checkpoint, *file_size);
        exit(EXIT_FAILURE);
    }

    /* --- 第 4 步：open + mmap ------------------------------------------- */
    /* O_RDONLY = 只读打开。我们绝不修改模型文件。 */
    *fd = open(checkpoint, O_RDONLY);
    if (*fd == -1) {
        fprintf(stderr, "open 失败：%s（fd = -1，通常是没有读权限）\n", checkpoint);
        exit(EXIT_FAILURE);
    }

    /* mmap 的五个参数，逐个解释：
     *   addr   = NULL       → 让操作系统自己挑一段空闲地址
     *   length = file_size  → 映射整个文件
     *   prot   = PROT_READ  → 这段内存只允许读（写会 SIGSEGV）
     *   flags  = MAP_PRIVATE → 改动不写回文件
     *   fd     = *fd        → 从哪个文件读
     *   offset = 0          → 从文件第 0 字节开始 */
    *data = (float *)mmap(NULL, (size_t)*file_size, PROT_READ, MAP_PRIVATE, *fd, 0);

    /* ★★ MAP_FAILED 检查是 mmap 唯一必需的错误处理 ★★
     *   mmap 失败时**不返回 NULL**，而返回 (void*)-1，即 MAP_FAILED。
     *   只写 if (data == NULL) 是最经典的错误：程序会在下一行
     *   "访问地址 0xFFFF..." 段错误，而且报错完全指不到 mmap 头上。 */
    if (*data == MAP_FAILED) {
        fprintf(stderr, "mmap 失败：%s（可能内存不足，或文件被截断）\n", checkpoint);
        close(*fd);
        exit(EXIT_FAILURE);
    }

    /* 把 Config 之后的部分交给偏移游标去切。
     * ★ sizeof(Config)/sizeof(float) = 28/4 = 7：Config 是 7 个 int（28 字节），
     *   而我们的指针类型是 float*（步长 4 字节），必须换算成"7 个 float"。
     *   写成 sizeof(Config) 会让所有权重错位。 */
    float *weights_ptr = *data + sizeof(Config) / sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

/* 前向声明：malloc_run_state / free_run_state 的完整定义在第 4 部分
 * （RunState 结构体那里）。C 要求"先声明后使用"，这正是 Day 3 讲过的规则。
 * ★ 也可以把第 4 部分整块搬到第 2 部分前面，那样连声明都不需要——
 *   但那样读代码的人要先看 RunState 才能理解模型加载，顺序反而更差。 */
void malloc_run_state(Transformer *t);
void free_run_state(Transformer *t);

/* ---------------------------------------------------------------------------
 * 作用：组装出一个可用的模型对象（Config + 权重指针 + 激活缓冲区）
 * 输入：Transformer* t（输出）、checkpoint_path
 * 输出：无
 * 注意：RunState 在第 4 部分才完整定义，这里用前置声明 struct RunState_
 * ------------------------------------------------------------------------- */
void build_transformer(Transformer *t, char *checkpoint_path)
{
    /* 先把 Config 和权重从 .bin 里读出来 */
    read_checkpoint(checkpoint_path, &t->config, &t->weights,
                    &t->fd, &t->data, &t->file_size);
    /* 再分配激活缓冲区（第 4 部分的 malloc_run_state） */
    malloc_run_state(t);
}

/* ---------------------------------------------------------------------------
 * 作用：释放模型占用的**全部**资源，让 valgrind 报 0 errors
 * 输入：Transformer* t
 * 输出：无
 * 注意：munmap 的长度必须和 mmap 时一字不差，否则行为未定义
 *
 *   ┌────────────┐        ┌─────────────────────────────┐
 *   │  fd = 3    │        │ 进程地址空间 0x7f... 映射区  │
 *   │ close(fd)  │        │  58MB，只读                  │
 *   │  只是把这格│        │  munmap(data, 60816028)     │
 *   │  标记成空  │        │  把这段虚拟地址还给操作系统  │
 *   │  映射不会  │        │  ★ 长度必须一字不差          │
 *   │  失效！    │        └─────────────────────────────┘
 *   └────────────┘        磁盘上的文件一个字节都不会变
 *
 *   两个常见误解：
 *     ✗ "close 了 fd，映射就失效了" → 错，POSIX 说 mmap 之后 fd 可立刻关
 *     ✗ "munmap 会删掉文件"          → 错，它只解除地址映射
 * ---------------------------------------------------------------------- */
void free_transformer(Transformer *t)
{
    if (t->data != NULL && t->data != MAP_FAILED) {
        munmap(t->data, (size_t)t->file_size);
        t->data = NULL;          /* 释放后立刻置空：挡住 double free */
    }
    if (t->fd != -1) {
        close(t->fd);            /* ★ 关的是 fd，不是指针 */
        t->fd = -1;
    }
    free_run_state(t);
}

/* ---------------------------------------------------------------------------
 * ★★ Day 14 结业改造点 2 ★★ 打印各权重张量的统计量
 * 作用：对每个权重张量扫一遍，打印 元素数 / 字节数 / mean / std / min / max
 * 输入：Transformer* t
 * 输出：无（直接 fprintf 到 stderr，不污染 stdout 的故事正文）
 * 为什么需要：训练完的权重长什么样？没有直观的印象，就无法判断
 *            "输出乱码"到底是权重坏了还是我的代码错了。
 *
 * ★ 下面每一个数字都是从 mmap 出来的**真实权重**里算出来的，没有一个是编的。
 *   std 用的是总体标准差：sqrt(Σ(x-mean)² / n)。
 *   两趟扫描：第一趟求 min/max/mean，第二趟求 Σ(x-mean)²。
 *   为什么两趟？因为 mean 要先知道。也可以一趟用 Σx 和 Σx²（数值上更不稳）。
 * ---------------------------------------------------------------------- */
static void tensor_stats(const float *v, long long n, double *out_mean,
                         double *out_std, float *out_min, float *out_max)
{
    double sum = 0.0;
    float  mn = v[0], mx = v[0];
    long long i;

    for (i = 0; i < n; i++) {
        sum += (double)v[i];
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    double mean = sum / (double)n;

    double acc = 0.0;
    for (i = 0; i < n; i++) {
        double d = (double)v[i] - mean;
        acc += d * d;
    }
    double var = acc / (double)n;   /* 除以 n = 总体方差；除以 n-1 = 样本方差 */

    *out_mean = mean;
    *out_std  = sqrt(var);
    *out_min  = mn;
    *out_max  = mx;
}

static void print_weight_stats(const Transformer *t)
{
    const Config *p = &t->config;
    const TransformerWeights *w = &t->weights;
    int head_size = p->dim / p->n_heads;
    int kv_dim    = (p->dim * p->n_kv_heads) / p->n_heads;
    long long L   = (long long)p->n_layers;

    /* 12 个张量的 (名字, 指针, 形状, 元素数) —— 和 memory_map_weights 的
     * 12 次 ptr += 一一对应。TransformerWeights 里正好 12 个 float*。
     * ★ 数量必须数对：数组开 13 个却只填 12 个，
     *   循环里读到第 13 个时就是**未初始化的栈垃圾指针** → 段错误。
     *   （这正是 Day 3 讲"数组越界/未初始化"时说的那种最难查的 bug：
     *    代码看起来完全正常，只是数量差了一个。） */
    struct { const char *name; const float *ptr; const char *shape; long long n; } tab[12];
    int k = 0;
    long long total = 0;

    /* 形状字符串手写而不是 snprintf：13 个固定字符串，代码更直白 */
    tab[k].name = "token_embedding_table"; tab[k].ptr = w->token_embedding_table;
    tab[k].shape = "(vocab, dim)"; tab[k].n = (long long)p->vocab_size * p->dim; k++;
    tab[k].name = "rms_att_weight";        tab[k].ptr = w->rms_att_weight;
    tab[k].shape = "(L, dim)";     tab[k].n = L * p->dim; k++;
    tab[k].name = "wq";                    tab[k].ptr = w->wq;
    tab[k].shape = "(L, dim, H*hs)"; tab[k].n = L * p->dim * p->n_heads * head_size; k++;
    tab[k].name = "wk";                    tab[k].ptr = w->wk;
    tab[k].shape = "(L, dim, KV*hs)"; tab[k].n = L * p->dim * p->n_kv_heads * head_size; k++;
    tab[k].name = "wv";                    tab[k].ptr = w->wv;
    tab[k].shape = "(L, dim, KV*hs)"; tab[k].n = L * p->dim * p->n_kv_heads * head_size; k++;
    tab[k].name = "wo";                    tab[k].ptr = w->wo;
    tab[k].shape = "(L, H*hs, dim)"; tab[k].n = L * p->n_heads * head_size * p->dim; k++;
    tab[k].name = "rms_ffn_weight";        tab[k].ptr = w->rms_ffn_weight;
    tab[k].shape = "(L, dim)";     tab[k].n = L * p->dim; k++;
    tab[k].name = "w1";                    tab[k].ptr = w->w1;
    tab[k].shape = "(L, dim, hid)"; tab[k].n = L * p->dim * p->hidden_dim; k++;
    tab[k].name = "w2";                    tab[k].ptr = w->w2;
    tab[k].shape = "(L, hid, dim)"; tab[k].n = L * p->hidden_dim * p->dim; k++;
    tab[k].name = "w3";                    tab[k].ptr = w->w3;
    tab[k].shape = "(L, dim, hid)"; tab[k].n = L * p->dim * p->hidden_dim; k++;
    tab[k].name = "rms_final_weight";      tab[k].ptr = w->rms_final_weight;
    tab[k].shape = "(dim,)";       tab[k].n = p->dim; k++;
    tab[k].name = "wcls";                  tab[k].ptr = w->wcls;
    tab[k].shape = "(dim, vocab)"; tab[k].n = (long long)p->dim * p->vocab_size; k++;

    fprintf(stderr, "\n");
    fprintf(stderr, "========================================================\n");
    fprintf(stderr, " 权重统计（-w）—— 数据全部来自 mmap 出来的真实权重\n");
    fprintf(stderr, "========================================================\n");
    /* ★ 表头一律用 ASCII：printf 的 %-8s 按**字节数**补空格，
     *   一个汉字 UTF-8 占 3 字节但只显示 2 列，中文表头一定错位。 */
    fprintf(stderr, "  %-22s %-18s %14s %12s %9s %9s %9s %9s\n",
            "tensor", "shape", "elements", "bytes", "mean", "std", "min", "max");
    fprintf(stderr, "  --------------------------------------------------------------------\n");
    for (k = 0; k < 12; k++) {
        double mean, std; float mn, mx;
        tensor_stats(tab[k].ptr, tab[k].n, &mean, &std, &mn, &mx);
        fprintf(stderr, "  %-22s %-18s %14lld %12lld %9.5f %9.5f %9.4f %9.4f\n",
                tab[k].name, tab[k].shape, tab[k].n, tab[k].n * 4,
                mean, std, (double)mn, (double)mx);
        if (k != 11) total += tab[k].n;   /* wcls 与嵌入表同址，不重复计数 */
    }
    fprintf(stderr, "  --------------------------------------------------------------------\n");

    /* ---- 手算核对：把三个数字对上，学员才相信"模型被正确加载了" ---- */
    long long legacy = 2LL * p->seq_len * head_size / 2;   /* 废弃的 RoPE 频率表 */
    fprintf(stderr, "  有效模型参数 = %lld 个 float = %lld 字节\n", total, total * 4);
    fprintf(stderr, "  文件里的 float 总数 = 有效参数 %lld + 废弃 RoPE 遗留区 %lld = %lld\n",
            total, legacy, total + legacy);
    fprintf(stderr, "  文件总字节数 = 28 (Config) + %lld × 4 = %lld\n",
            total + legacy, 28 + (total + legacy) * 4);
    fprintf(stderr, "  实测文件字节数 = %lld   %s\n", t->file_size,
            (t->file_size == 28 + (total + legacy) * 4) ? "✓ 完全一致" : "✗ 不一致！");
    fprintf(stderr, "  ★ 注意 wcls 指向的地址和 token_embedding_table %s（权重共享）\n",
            (w->wcls == w->token_embedding_table) ? "完全相同" : "不同（未共享）");
    fprintf(stderr, "  ★ head_size = %d，kv_dim = %d，kv_mul = %d（GQA %s生效）\n",
            head_size, kv_dim, p->n_heads / p->n_kv_heads,
            (p->n_kv_heads < p->n_heads) ? "已" : "未");
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 3 部分 · 五个数值零件
 *  ---------------------------------------------------------------------------
 *  这 5 个函数加起来不到 60 行代码，实测却消耗约 90% 的运行时间。
 *  它们各自都极其简单，难点全在"为什么这么写"。
 *  难的不是它们怎么算，而是"为什么它们必须长这样"——
 *  而这件事每一条都是当初学那个零件时就想清楚的，今天只是搬过来。
 *  ========================================================================*/

/* ---------------------------------------------------------------------------
 * 作用：均方根归一化  o[j] = weight[j] * x[j] / sqrt(mean(x²) + eps)
 * 输入：o（输出，长度 size）、x（输入，可与 o 同指针）、weight（缩放向量）、size
 * 输出：无（结果写进 o）
 * 注意：两趟循环。第一趟算 ss，第二趟才写 o，所以 o == x 也安全
 *
 * 【公式】
 *   ss  = (Σ x[j]²) / size + 1e-5      ← eps 必须在**这一行**加，不能等到最后
 *   o[j] = weight[j] * x[j] / sqrt(ss)
 *
 * 【为什么需要归一化】
 *   层数越深，激活值的量级越容易指数级放大或缩小。到第 50 层时
 *   向量元素可能已经到 1e30 或 1e-30，此时：
 *     · 1e30 平方一下就溢出 float32（上限 3.4e38）
 *     · 1e-30 平方就是 0，除法直接得到 NaN
 *   归一化把每一层的输出强行拉回"均方根 = 1"的尺度，
 *   相当于每层都重新校准一次刻度尺，深度才堆得起来。
 *
 * 【为什么是 RMS 而不是 LayerNorm】
 *   LayerNorm = 减均值再除标准差（两个参数：中心化 + 缩放）
 *   RMSNorm   = 只除均方根，不减均值（只有一个参数：缩放）
 *   省掉了减均值这一步，也省掉了对应的 bias 参数，数学上更简洁。
 *   Llama 选了 RMSNorm，配合 SwiGLU 让整个块更"轻"。
 * ---------------------------------------------------------------------- */
void rmsnorm(float *o, float *x, float *weight, int size)
{
    /* 第一趟：求均方。"约分"技巧——先加再除，不开两次方。 */
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= (float)size;
    ss += 1e-5f;                    /* eps：防除零。必须加在这一步 */
    ss = 1.0f / sqrtf(ss);          /* 归一化因子，注意是 1/sqrt 不是 sqrt */

    /* 第二趟：逐元素缩放。weight[j] 是这一层学出来的"该维度放大多少倍"。
     * ★ o 与 x 同指针时也安全：o[j] 只依赖 x[j] 自己，不依赖别的元素。 */
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

/* ---------------------------------------------------------------------------
 * 作用：softmax（**原地修改** x）  p_i = e^{x_i} / Σ e^{x_j}
 * 输入：x（长度 size，函数会把它改掉）、size
 * 输出：无（x 从"分数"变成"概率"，且 Σ p_i = 1）
 * 注意：**减 max 不能省**，否则 float32 的 expf 会溢出成 Inf，Inf/Inf = NaN
 *
 * 【为什么减 max 不改变结果】
 *   e^{x_i} / Σ e^{x_j} = e^{x_i - m} / Σ e^{x_j - m}
 *   分子分母同乘 e^{-m}，比值不变。这是恒等变形，不是近似。
 *
 * 【手算给你看】
 *   不减：exp(800) 在 float32 里是 Inf → Inf/Inf = NaN → 全废
 *   减掉：exp(800-800)=1，exp(710-800)=exp(-90)=8.2e-40，完全正常
 *
 * 【在 Transformer 里的两个用途】
 *   ① 注意力：scores → softmax → 每个历史 token 被关注的概率（Day 11）
 *   ② 输出分布：最后一层 logits → softmax → 32000 个词的概率（Day 13）
 * ---------------------------------------------------------------------- */
void softmax(float *x, int size)
{
    /* ① 找最大值。初值取 x[0] 而不是 0.0f：logits 可能全是负数。 */
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    /* ②③ 减 max 后取 exp，同时累加总和 */
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    /* ④ 归一化。此时 x[i] ∈ (0,1]，sum > 0（至少有一项 exp(0)=1），除法必安全 */
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* ---------------------------------------------------------------------------
 * 作用：矩阵乘法  xout = W @ x，W 形状 (d, n)，x 形状 (n,)
 * 输入：xout（输出缓冲，长度 d）、x（输入向量，长度 n）、w（权重，(d,n) 行优先）、
 *       n（输入维度）、d（输出维度）
 * 输出：无（结果写进 xout）
 * 注意：xout 与 x 可能是同一指针，所以必须"算完一个元素才写"
 *
 * 【三个数字千万别记混】
 *   n = 输入维度 = x 的长度     = w 每一行的长度
 *   d = 输出维度 = xout 的长度 = w 的行数
 *   w[i*n + j] = 第 i 个输出神经元对第 j 个输入的权重
 *
 * 【为什么 (out, in) 而不是 (in, out)】
 *   行优先存储下，固定 i 时 j 连续 → 内层循环顺序访问 cache line。
 *   Day 7 实测：(in,out) 布局比 (out,in) 慢 2.14 倍。
 *
 * 【OpenMP（Day 14 结业改造点 6 的"简单版"，★★★★★ 手动版见练习题 6）】
 *   每个线程算不同的 i，互不重叠地写 xout[i] → 无数据竞争。
 *   ★ 为什么必须用 #ifdef _OPENMP 包起来？
 *     没加 -fopenmp 时 gcc 会把 #pragma omp 报成 unknown-pragmas 警告，
 *     我们要求 -Wall -Wextra 零警告，所以整段条件编译掉。
 *   ★ i 和 j 都必须 private：
 *     默认情况下循环变量是 shared，多个线程同时写 i 就直接数据竞争。
 * ---------------------------------------------------------------------- */
void matmul(float *xout, float *x, float *w, int n, int d)
{
    int i, j;
#ifdef _OPENMP
    #pragma omp parallel for private(i, j) schedule(static)
#endif
    for (i = 0; i < d; i++) {
        /* i 固定 → w 的第 i 行 → 一个输出神经元的全部输入权重（连续内存） */
        float val = 0.0f;
        for (j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];   /* ★ 行优先偏移 */
        }
        xout[i] = val;                     /* ★ 算完一个才写，保证 x==xout 也安全 */
    }
}

/* ---------------------------------------------------------------------------
 * 作用：SiLU 激活  silu(x) = x · σ(x) = x / (1 + e^(-x))
 * 输入：float x（任意实数）
 * 输出：float（silu(x)）
 * 注意：forward 的 FFN 循环里只需要算这一个数，
 *       抽成独立函数纯粹是为了讲清楚；如果你追求极限速度，
 *       编译器会把这次函数调用自动内联掉，数学与性能都不受影响
 *
 * 【性质表】
 *        函数        公式              x=-3    x=0    x=3     特点
 *        ReLU        max(0,x)          0.0    0.0    3.0    简单但死神经元
 *        sigmoid     1/(1+e^-x)       0.047  0.5    0.953  两端饱和
 *        SiLU        x·sigmoid(x)     -0.278  0.0    2.951  ★ Llama 用这个
 *
 * 【为什么 FFN 要"三个矩阵"而不是一个】
 *   silu(x) 有正有负：x>0 放大，x<0 翻转符号变成抑制，x=0 完全关闭。
 *   这种"能放大也能抑制"的性质叫**门控（gating）**：
 *   网络自己决定"这个神经元这一步要不要输出"。
 *   SwiGLU = w2( silu(w1(x)) ⊙ w3(x) )，w1 当门，w3 当内容，⊙ 是逐元素乘。
 * ---------------------------------------------------------------------- */
float silu(float x)
{
    return x * (1.0f / (1.0f + expf(-x)));
}

/* ---------------------------------------------------------------------------
 * 作用：RoPE 旋转位置编码，把相邻二元组 (v0,v1) 转 θ = pos × freq 角度
 * 输入：vec（要旋转的向量，就地修改）、head_size、pos（当前位置）、is_q
 * 输出：无（vec 被就地旋转）
 * 注意：**只旋转 q 和 k，绝不旋转 v**
 *
 * 【要解决的问题】
 *   注意力做的事是 out = Σ_t att[t]·V[t]，att[t] = softmax(q·k_t)。
 *   它只看 q、k 的**内容**，完全不知道 t 是第几个位置。
 *   于是"狗咬人"和"人咬狗"打分完全一样——词没变，只是顺序变了。
 *
 * 【RoPE 的解法】
 *   不改架构、不加参数，只把 q 和 k 按位置"转个角度"：
 *       [v0']   [ cosθ  -sinθ ] [v0]
 *       [v1'] = [ sinθ   cosθ ] [v1]
 *   把 (v0,v1) 看成复数 z = v0 + i·v1，旋转就是乘 e^{iθ}（模长不变，只转相位）。
 *   q 转 pos·freq、k 转同一个角度，于是 q·k 里就自然带上了相对位置信息。
 *
 * 【为什么只旋 q 和 k】
 *   v 不参与"打分"，位置信息已经在 q·k 里传递完了，
 *   再旋 v 会把位置信息泄漏到输出内容里，反而有害。
 *
 * 【freq 的几何级数】
 *   freq = 1 / 10000^(head_dim / head_size)
 *   低维转得慢（管近距离），高维转得快（管远距离），形成几何级数。
 *   ★ (float) 强转必须写：46/48 在 C 里是整数除法 = 0，
 *     powf(10000, 0) = 1 会让所有频率全变成 1，RoPE 退化成恒等变换。
 * ---------------------------------------------------------------------- */
void rope(float *vec, int head_size, int pos, int is_q)
{
    /* ★ 步长循环 i += 2：RoPE 每次处理 2 个维度，指针步长必须是 2。
     *   写成 i++ 会让 vec[i+1] 读到下一个 head 的数据。 */
    for (int i = 0; i < head_size; i += 2) {
        int   head_dim = i;                                    /* head 内部从 0 编号 */
        float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
        float val  = (float)pos * freq;                        /* 旋转角 = pos × freq */
        float fcr  = cosf(val);
        float fci  = sinf(val);

        /* ★ 先把两个分量都存到局部变量再写回。
         *   如果写成 vec[i] = vec[i]*fcr - vec[i+1]*fci; 立刻改写 vec[i]，
         *   下一行再用 vec[i] 就已经是被改过的值，结果完全错。 */
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;

        /* ★ is_q 在这个函数体里其实用不上（vec 传进来就已经确定是 q 还是 k）。
         *   保留它是为了让调用点的意图自解释：
         *     rope(s->q + ..., ..., 1)   ← 我在旋 q
         *     rope(s->k + ..., ..., 0)   ← 我在旋 k
         *   写成 (void)is_q 是为了消掉"未使用参数"警告；
         *   比悄悄删掉参数更诚实 —— 它记录了这个接口当初是怎么设计的。 */
        (void)is_q;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 4 部分 · 一次前向传播：整个程序的心脏
 *  ---------------------------------------------------------------------------
 *  ★★★ 全课最核心的 130 行 ★★★
 *  ========================================================================*/

/* ---------------------------------------------------------------------------
 * 作用：存 forward 全过程用到的**全部**临时缓冲区
 * 为什么要结构体：这些缓冲区是一一对应的（x 与 xb 配对、hb 与 hb2 配对），
 *              散成 20 个全局变量不但难读，而且 forward 里要传 20 个参数。
 *              打成包之后 forward(t, token, pos) 只有 3 个参数。
 *
 *  【KV cache 的内存布局】—— Day 11 最重要的一张图
 *      key_cache / value_cache 是 (n_layers, seq_len, kv_dim) 的三维摊平：
 *
 *      key_cache[ l ][ t ][ d ]  ≡  key_cache[ l * seq_len * kv_dim + t * kv_dim + d ]
 *
 *      l   第几层          ↑ 各层独立，因为每层的 K/V 投影矩阵不同
 *      t   第几个位置      ↑ 每步写入一个新位置，历史位置永远不变
 *      d   kv_dim 内的维   ↑
 *
 *      loff = l * seq_len * kv_dim    ← 层的偏移，forward 里每层算一次
 *      pos 位置就在第 pos 格： s->k = key_cache + loff + pos*kv_dim
 *
 *      stories15M: 6 × 256 × 288 × 4 字节 × 2（K 和 V）= 3,538,944 字节 ≈ 3.4MB
 *
 *  ★★ 为什么必须"三维扁平化"成一维 float*？★★（本文件最容易看不懂的接口）
 *      ① C 没有三维动态数组。维数在编译期定死，而这里的三个维度
 *         (n_layers, seq_len, kv_dim) 是**运行时**从 Config 读出来的。
 *         唯一能表达"运行时形状的 N 维数组"的方式，就是一维数组 + 偏移公式。
 *      ② 更关键的是：必须能算出**一个元素的地址**。
 *         forward 里要写当前 token 的 k/v（位置 pos），
 *         注意力里又要读任意历史位置 t 的 k/v，
 *         两者都要能用一行算式定位：
 *             key_cache[l * seq_len * kv_dim + t * kv_dim + d]
 *         如果用 6 个一维数组分别代表层，代码会变成 key_cache[l][...]，
 *         既多一层间接寻址，也没法在同一个表达式里算出完整偏移。
 *      ③ 一次 calloc 就能分配整块内存，free 时只要一次。
 *         6 层各自分配反而要管 6 个指针的生命周期。
 *      所以：一个 float* + 一条扁平化公式，就是 C 里"运行时 N 维数组"的标准解法。
 *
 *  ★ 为什么用 calloc 而不是 malloc？
 *    ① 未写过的位置是 0 而不是垃圾值，调试时好判断（att 只用前 pos+1 格）；
 *    ② 大块 calloc 拿到的是内核已经清零的页，几乎零成本；
 *    ③ 写"我打算把这块当 0 用"本身就是一种自我说明。
 * ---------------------------------------------------------------------- */
typedef struct RunState_ {
    /* --- 当前这一"波"的激活值，全部 float --- */
    float *x;       /* 残差主干，当前时刻的隐藏状态        (dim,)          288 */
    float *xb;      /* 残差支路：进 RMSNorm / 注意力 / FFN  (dim,)          288 */
    float *xb2;     /* 额外的便利缓冲（wo 的输出）         (dim,)          288 */
    float *hb;      /* FFN 隐藏维度缓冲 ①（w1 的输出）      (hidden_dim,)  768 */
    float *hb2;     /* FFN 隐藏维度缓冲 ②（w3 的输出）      (hidden_dim,)  768 */
    float *q;       /* query 向量                          (dim,)          288 */
    float *k;       /* key 向量：**直接指向 key_cache 里当前格**，不单独分配 */
    float *v;       /* value 向量：同上                                   */
    float *att;     /* 注意力分数/权重缓冲  (n_heads, seq_len)  6 × 256 = 1536 */
    float *logits;  /* 输出 logits          (vocab_size,)   32000 */

    /* --- KV cache：把历史位置的 K/V 存下来，避免重算 --- */
    float *key_cache;    /* (n_layers, seq_len, kv_dim) */
    float *value_cache;  /* (n_layers, seq_len, kv_dim) */
} RunState;

/* ---------------------------------------------------------------------------
 * 作用：按 Config 的形状分配 RunState 里的 11 个缓冲区
 * 输入：Transformer* t（t->config 已经填好）
 * 输出：无；任何一次 calloc 失败都直接 exit
 * 注意：kv_dim = dim * n_kv_heads / n_heads，GQA 时比 dim 小
 * ---------------------------------------------------------------------- */
void malloc_run_state(Transformer *t)
{
    Config *p = &t->config;
    /* calloc 而不是 malloc：① 未写过的格是 0 便于调试；② valgrind 更友好 */
    RunState *s = (RunState *)calloc(1, sizeof(RunState));
    if (s == NULL) {
        fprintf(stderr, "malloc_run_state: 分配 RunState 失败\n");
        exit(EXIT_FAILURE);
    }
    t->state = s;

    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    s->x          = (float *)calloc((size_t)p->dim, sizeof(float));
    s->xb         = (float *)calloc((size_t)p->dim, sizeof(float));
    s->xb2        = (float *)calloc((size_t)p->dim, sizeof(float));
    s->hb         = (float *)calloc((size_t)p->hidden_dim, sizeof(float));
    s->hb2        = (float *)calloc((size_t)p->hidden_dim, sizeof(float));
    s->q          = (float *)calloc((size_t)p->dim, sizeof(float));
    s->key_cache  = (float *)calloc((size_t)((long long)p->n_layers * p->seq_len * kv_dim),
                                    sizeof(float));
    s->value_cache= (float *)calloc((size_t)((long long)p->n_layers * p->seq_len * kv_dim),
                                    sizeof(float));
    s->att        = (float *)calloc((size_t)((long long)p->n_heads * p->seq_len), sizeof(float));
    s->logits     = (float *)calloc((size_t)p->vocab_size, sizeof(float));

    /* ★ 一次判空，全有或全无。任何一项为 NULL 就说明系统内存不足，
     *   此时继续跑只会到处段错误，不如立刻报错退出。 */
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q ||
        !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "malloc_run_state: 内存不足，无法分配激活缓冲区\n");
        exit(EXIT_FAILURE);
    }
}

/* 释放 RunState 的 11 个缓冲区
 * 输入：Transformer* t
 * 输出：无
 * 注意：free(NULL) 是合法的空操作，所以不需要判空 */
void free_run_state(Transformer *t)
{
    RunState *s = t->state;
    if (s == NULL) return;
    free(s->x);           free(s->xb);          free(s->xb2);
    free(s->hb);          free(s->hb2);         free(s->q);
    free(s->att);         free(s->logits);
    free(s->key_cache);   free(s->value_cache);
    /* k 和 v 不单独 free：它们是指向 key_cache / value_cache 内部的指针，
     * ★ 千万不要 free(s->k)！那是对 calloc 块中间位置 free，
     *   glibc 会直接 abort："free(): invalid pointer"。 */
    free(s);
    t->state = NULL;
}

/* ---------------------------------------------------------------------------
 * ★★ Day 14 教学增强：调试与统计开关（-d / -r / -u / -l）★★
 * ---------------------------------------------------------------------------
 *  风格规范原则上禁止全局可变状态；这里**故意**用一个全局结构体，
 *  是因为：
 *    ① 它的语义是"本次运行的实验配置"，本质上是只读的命令行参数快照；
 *    ② forward() 的三个参数 (模型, token, pos) 已经完整决定了它要做什么，
 *       不该再塞进"这次要不要打印中间量"这种与计算无关的东西。
 *       所以调试等级只能从外面送进去。
 *  显式标注：教学演示用的全局可变状态，唯一一处例外。
 * ---------------------------------------------------------------------- */
typedef struct {
    int debug;         /* -d  0=关 1=关键节点 2=每层 3=每层每头 */
    int residual;      /* -r  1=正常残差（默认） 0=关掉残差连接 */
    int n_kv_override; /* -u  >0 时覆盖 Config.n_kv_heads，触发 GQA */
    int topk;          /* -l  >0 时启用 top-k 采样 */
    int selftest;      /* -T  只跑分词器自检 */
    int wstats;        /* -w  打印权重统计 */
} DebugOpts;
static DebugOpts g_opts = { 0, 1, 0, 0, 0, 0 };   /* resa 默认 1：残差是默认行为 */

/* --- 调试小工具：向量范数 ------------------------------------------------ */
static float vec_norm(const float *v, int n)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += v[i] * v[i];
    return sqrtf(ss);
}
/* 打印向量的前 k 个分量 + 范数（一眼看出量级对不对） */
static void dbg_vec(const char *tag, const float *v, int n, int k)
{
    if (k > n) k = n;
    fprintf(stderr, "      %-14s |v|=%8.3f  前 %d 项 [", tag, (double)vec_norm(v, n), k);
    for (int i = 0; i < k; i++) fprintf(stderr, "%s%8.4f", (i > 0) ? " " : "", (double)v[i]);
    fprintf(stderr, "]\n");
}
/* 标量打印 */
static void dbg_f(const char *tag, float v)
{
    fprintf(stderr, "      %-14s = %12.5f\n", tag, (double)v);
}
/* ---------------------------------------------------------------------------
 * ★★ Day 14 结业改造点 3 ★★ 每层注意力熵
 * 作用：算一个头在当前 pos 上的注意力分布有多"分散"
 * 输入：att（长度 pos+1 的概率分布）
 * 输出：float（单位 nat；0 = 全部集中在一个 token，越大越分散）
 *
 * 【为什么这个数字有用】
 *   熵 ≈ 0     → 模型非常确定，只看一个 token（多见于生成到关键名词）
 *   熵 ≈ ln(pos+1) → 完全平均分配（多见于刚开机、上下文还很少时）
 *   中间值      → 正常状态
 *   逐层打印出来，你能**亲眼看到**层与层之间的分工：
 *   浅层往往很分散（看局部语法），深层往往很尖锐（看语义、指代）。
 * ---------------------------------------------------------------------- */
static float attention_entropy(const float *att, int n)
{
    float h = 0.0f;
    for (int i = 0; i < n; i++) {
        if (att[i] > 0.0f) {
            /* ★ 必须先判 > 0：p·ln(p) 在 p=0 时是 0·(-∞) = NaN，
             *   NaN 参与任何比较都返回 false，会静默污染整个输出。 */
            h -= att[i] * logf(att[i]);
        }
    }
    return h;
}

/* ---------------------------------------------------------------------------
 * 作用：把一个 token 变成 vocab_size 个分数，是全课的心脏
 * 输入：Transformer* t、int token（当前 token id）、int pos（当前是第几个位置）
 * 输出：float*，指向 s->logits（长度 vocab_size）
 * 注意：会**就地修改** s->logits 和 KV cache；同一个 pos 重复调用两次，
 *       第二次结果相同（除了数值抖动），但 s->att 会被覆盖
 * ---------------------------------------------------------------------------
 *
 *  ★★★ 前向传播完整流程图（Day 12 的核心板书）★★★
 *
 *  token ──► [① Embedding 查表] ──► x(dim=288)
 *     │
 *     └─► for l in 0..5  (每一层)  ─────────────────────────────────────
 *           │  ② rms_att_weight : x → xb        (注意力前归一化)
 *           │  ③④⑤ 三个 matmul : xb → q / k / v
 *           │  ⑥ RoPE           : 旋转 q 和 k
 *           │  ⑦ 多头注意力     : q·k → softmax → ·v → xb
 *           │  ⑧ wo matmul      : xb → xb2
 *           │  ⑨ 残差连接       : x += xb2
 *           │  ⑩ rms_ffn_weight : x → xb        (FFN 前归一化)
 *           │  ⑪⑫ w1/w3 matmul  : xb → hb / hb2
 *           │  ⑬ SwiGLU         : hb = silu(hb)·hb2
 *           │  ⑭ w2 matmul      : hb → xb
 *           │  ⑮ 残差连接       : x += xb
 *     │                                                              │
 *     └─► [⑯ rms_final_weight] ──► x ──► [⑰ wcls matmul] ──► logits(32000)
 *
 *  ◄─ 每一步都回答三个问题：读哪个权重？写哪个缓冲区？改变量是多少？ ◄─
 *
 *  ★ 一次 forward 的矩阵乘法次数（自己数一遍，不要背）：
 *        每层 7 次：wq / wk / wv / wo / w1 / w3 / w2
 *        层外 1 次：wcls
 *        合计 = n_layers × 7 + 1 = 6 × 7 + 1 = **43 次**
 *    （如果只按"逻辑投影步骤"去数，一层会被算成 5 步、6 层共 31 步：
 *      因为 q/k/v 是"一次描述、三个矩阵"，w1/w3 也是"一次升维、两个矩阵"。
 *      两个数都对，但只有 43 是**函数真实被调用的次数**，算力账按它算。）
 *
 *  ★ 一次 forward 的浮点运算量（FLOPs，2 FLOPs 一次乘加）：
 *        每层 7 次 matmul，形状分别是
 *          wq(288,288) wk(288,288) wv(288,288) wo(288,288)
 *          w1(768,288) w3(768,288) w2(288,768)
 *        合计每层 MACs = 4×288² + 3×288×768 = 331,776 + 663,552 = 995,328
 *        ×6 层 + 一次 wcls(32000,288) = 9,800,160 MACs ≈ 19.6 MFLOPs / token
 *    这个数字在结业清单里会现场算给你看。
 * ---------------------------------------------------------------------- */
float *forward(Transformer *t, int token, int pos)
{
    Config             *p = &t->config;
    TransformerWeights *w = &t->weights;
    RunState           *s = t->state;
    float *x = s->x;
    int dim       = p->dim;
    /* kv_dim = 每个 K/V 头的总维度。GQA 时 n_kv_heads < n_heads，kv_dim < dim */
    int kv_dim    = (p->dim * p->n_kv_heads) / p->n_heads;
    /* kv_mul = 一个 KV 头被几个 Q 头共享。stories15M: 6/6 = 1（GQA 不生效） */
    int kv_mul    = p->n_heads / p->n_kv_heads;
    int hidden_dim= p->hidden_dim;
    int head_size = dim / p->n_heads;
    int dbg       = g_opts.debug;

    /* ═══ 步骤 ①：Embedding 查表 ═══ */
    /* token 只是个编号，这里把它变成一个 288 维向量。
     * 二维数组的 w[token][0..dim) 在 C 里必须手写成偏移量：
     *   token * dim  = 跳过前 token 行的 float
     * memcpy 一次搬 288×4 = 1152 字节，比逐个赋值快 20 倍以上。 */
    float *content_row = w->token_embedding_table + (long long)token * dim;
    memcpy(x, content_row, (size_t)dim * sizeof(*x));

    if (dbg >= 1) {
        fprintf(stderr, "\n--- forward(pos=%d, token=%d) ---\n", pos, token);
        dbg_vec("[1] embedding", x, dim, 6);
        dbg_f("x 初始范数", vec_norm(x, dim));
    }

    /* ═══ 6 层 Transformer 块 ═══ */
    for (long long l = 0; l < p->n_layers; l++) {

        /* --- 步骤 ②：注意力前的 RMSNorm --- */
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);
        if (dbg >= 2) dbg_vec("[2] rms_att", s->xb, dim, 4);

        /* --- KV cache：k 和 v 不单独分配，直接指向 cache 里当前这一格 --- */
        int loff = (int)(l * (long long)p->seq_len * kv_dim);   /* 本层的起始偏移 */
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        /* --- 步骤 ③④⑤：Q/K/V 三个投影（3 次 matmul）--- */
        matmul(s->q, s->xb, w->wq + l * dim * dim,         dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim,      dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim,      dim, kv_dim);
        if (dbg >= 2) {
            dbg_vec("[3] q", s->q, dim, 4);
            dbg_vec("[4] k", s->k, kv_dim, 4);
            dbg_vec("[5] v", s->v, kv_dim, 4);
        }

        /* --- 步骤 ⑥：RoPE 旋转位置编码 ---
         * ★ 这里写成"两个循环 + 两次 rope()"，而不是把 q、k 拼起来一次循环，
         *   原因只有一个：**GQA 模型里 k 比 q 短**。
         *   kv_mul > 1 时 kv_dim < dim，k 的有效范围只有前 kv_dim 个元素，
         *   q 的其余部分根本没有配对的 k，必须跳过。
         *   分成两个循环之后，"旋几个头"这件事就自动是对的，
         *   不用再写一个 `i < kv_dim ? 旋两个 : 旋一个` 的三元判断。 */
        for (int h = 0; h < p->n_heads; h++) {
            rope(s->q + h * head_size, head_size, pos, 1);
        }
        for (int h = 0; h < p->n_kv_heads; h++) {
            rope(s->k + h * head_size, head_size, pos, 0);
        }

        /* --- 步骤 ⑦：多头注意力（Day 11 的灵魂）---
         *
         *   对每个头 h：
         *     ① 取 q 头       q = s->q + h*head_size
         *     ② 算分数       score[t] = q · k[t] / sqrt(head_size)
         *                       k[t] = key_cache[loff + t*kv_dim + (h/kv_mul)*head_size]
         *                       ★ h/kv_mul 就是 GQA 的"分组"：
         *                         kv_mul=3、h=0,1,2 都映射到 KV 头 0，共享同一份 K/V。
         *     ③ softmax       softmax(score[0..pos])   ← 只到 pos，不多不少
         *     ④ 加权求和      xb_h = Σ_t att[t] * v[t]
         *
         *   为什么除以 sqrt(head_size)？
         *     两个随机向量点积的方差随维度线性增长。dim=48 时标准差约 √48，
         *     不除的话分数量级 ±6.9，softmax 会几乎饱和成 one-hot，
         *     梯度消失、注意力退化成"只看一个 token"。
         *     除以 √d 把方差拉回 1，softmax 落在正常工作区间。
         *
         *   为什么每个头互相独立？因为不同头学的是不同关系：
         *     有的头管"上一个词是什么"，有的头管"3 个词之前是什么"，
         *     有的头管"主谓一致"。切头是让它们互不干扰地各学各的。 */
        {
            int h;
#ifdef _OPENMP
            #pragma omp parallel for private(h)
#endif
            for (h = 0; h < p->n_heads; h++) {
                float *q   = s->q + h * head_size;
                float *att = s->att + h * p->seq_len;
                float inv  = 1.0f / sqrtf((float)head_size);   /* 提出来，省 48 次 sqrtf */

                for (int tt = 0; tt <= pos; tt++) {
                    float *k = s->key_cache + loff + tt * kv_dim
                             + (h / kv_mul) * head_size;
                    float score = 0.0f;
                    for (int i = 0; i < head_size; i++) {
                        score += q[i] * k[i];       /* 点积 */
                    }
                    att[tt] = score * inv;          /* 除以 sqrt(head_size) */
                }

                /* ★ 只对 att[0..pos] 做 softmax。传 pos+1 而不是 seq_len：
                 *   未来的位置根本没算过分数，att 那些格是 calloc 的 0，
                 *   参与 softmax 不会改变结果（exp(0-max) 极小），
                 *   但传 seq_len 会白白多算几百次 expf。 */
                softmax(att, pos + 1);

                /* 加权求和：xb_h = Σ_t att[t] * v[t] */
                float *xb_h = s->xb + h * head_size;
                memset(xb_h, 0, (size_t)head_size * sizeof(float));
                for (int tt = 0; tt <= pos; tt++) {
                    float *v = s->value_cache + loff + tt * kv_dim
                              + (h / kv_mul) * head_size;
                    float a  = att[tt];
                    for (int i = 0; i < head_size; i++) {
                        xb_h[i] += a * v[i];
                    }
                }
            }
        }

        /* --- 调试：每层注意力权重 + 每层注意力熵（-d 2 / -d 3）--- */
        if (dbg >= 2) {
            for (int h = 0; h < p->n_heads; h++) {
                float *att = s->att + h * p->seq_len;
                float H    = attention_entropy(att, pos + 1);
                fprintf(stderr, "      [6] layer %d head %d 熵=%.4f (max=%.4f, n=%d) 权重[",
                        (int)l, h, (double)H, (double)logf((float)(pos + 1)), pos + 1);
                /* pos 很大时 256 个数会把屏幕刷爆，只在 <=16 时全打，
                 * 否则只打权重最大的 8 个 + 剩余质量的和。 */
                if (pos + 1 <= 16) {
                    for (int tt = 0; tt <= pos; tt++) {
                        fprintf(stderr, "%s%.3f", (tt > 0) ? " " : "", (double)att[tt]);
                    }
                } else {
                    int shown = 0; float rest = 0.0f;
                    /* 选择排序取前 8 大：只看 8×(pos+1)，比 qsort 便宜得多 */
                    int *used = (int *)calloc((size_t)(pos + 1), sizeof(int));
                    for (int top = 0; top < 8 && top <= pos; top++) {
                        int bi = -1; float bp = -1.0f;
                        for (int tt = 0; tt <= pos; tt++) {
                            if (!used[tt] && att[tt] > bp) { bp = att[tt]; bi = tt; }
                        }
                        if (bi < 0) break;
                        used[bi] = 1;
                        fprintf(stderr, "%s@%d=%.3f", (shown > 0) ? " " : "", bi, (double)bp);
                        shown++;
                    }
                    for (int tt = 0; tt <= pos; tt++) if (!used[tt]) rest += att[tt];
                    fprintf(stderr, " 其余%d个合计=%.3f", pos + 1 - shown, (double)rest);
                    free(used);
                }
                fprintf(stderr, "]\n");
            }
        }

        /* --- 步骤 ⑧：wo 投影，把 6 个头拼起来的 288 维再混合一次 --- */
        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);
        if (dbg >= 2) dbg_vec("[7] wo 输出", s->xb2, dim, 4);

        /* --- 步骤 ⑨：残差连接 1 ---
         * ★ 这是"残差连接"，-r 0 会把它关掉做实验。
         *   为什么不可缺？把 x 想象成一条从输入到输出的"主干公路"，
         *   xb2 是这条路上的一条"支线"。x += xb2 让梯度有一条直通路径：
         *     若这一支的梯度很小，主干 x 几乎原封不动地传下去。
         *   没有它，梯度每过一层就要乘一个矩阵，深度 50 层就是 0.5^50 ≈ 1e-15，
         *   参数根本学不动（这就是 2015 年"深层网络训不起来"的原因，
         *   ResNet 2015 提出残差连接后深度才爆炸式增长）。
         *
         *   ★★ 实测：-r 0 的真实表现是"复读机"，不是 NaN，也不是乱码。
         *     原因可以精确推导：
         *       关掉 x += xb2 之后，x 在整个 6 层循环里**一次都没有被改过**，
         *       所以最后送进 rms_final_weight 和 wcls 的那个 x，
         *       永远等于「第一个 prompt token 的嵌入向量」——
         *       也就是一个**与 pos 无关的常量**。
         *       于是 logits 恒定 → 采样分布恒定 → 每一步抽到同一个 token。
         *     这比"乱码"更有说服力：它精确地告诉你
         *     「6 层算出来的所有信息都被丢掉了，模型退化成了一张查找表」。
         *     想看"半退化"的版本就把 ⑨ 关掉、⑮ 保留（或反过来），亲手试。 */
        if (g_opts.residual) {
            for (int i = 0; i < dim; i++) x[i] += s->xb2[i];
        }
        if (dbg >= 2) dbg_vec("[8] 残差后 x", x, dim, 4);

        /* --- 步骤 ⑩：FFN 前的 RMSNorm --- */
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        /* --- 步骤 ⑪⑫：w1 / w3 两个升维（2 次 matmul）--- */
        matmul(s->hb,  s->xb, w->w1 + l * dim * hidden_dim, dim,  hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l * dim * hidden_dim, dim,  hidden_dim);
        if (dbg >= 2) dbg_vec("[9] ffn hb", s->hb, hidden_dim, 4);

        /* --- 步骤 ⑬：SwiGLU 门控 ---
         *   hb = silu(hb) ⊙ hb2     ⊙ 是**逐元素乘**，不是矩阵乘
         * silu(x) = x·sigmoid(x) = x/(1+e^{-x})
         * 有正有负 → 能放大也能抑制 → 网络自己决定每个神经元"这一步要不要说话"。 */
        for (int i = 0; i < hidden_dim; i++) {
            float val = silu(s->hb[i]);
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        /* --- 步骤 ⑭：w2 降维（1 次 matmul）--- */
        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);
        if (dbg >= 2) dbg_vec("[10] ffn 输出", s->xb, dim, 4);

        /* --- 步骤 ⑮：残差连接 2 --- */
        if (g_opts.residual) {
            for (int i = 0; i < dim; i++) x[i] += s->xb[i];
        }
        if (dbg >= 2) dbg_vec("[11] 残差后 x", x, dim, 4);
    }

    /* --- 步骤 ⑯：最后的 RMSNorm --- */
    /* ★ 注意 o 和 x 是同一个指针（原地归一化）。
     *   rmsnorm 里两趟循环，每趟只依赖自己那一格，所以安全。 */
    rmsnorm(x, x, w->rms_final_weight, dim);

    /* --- 步骤 ⑰：分类器，288 维 → 32000 个分数（1 次 matmul）---
     *   wcls 就是 token_embedding_table（权重共享），所以这一步
     *   在数学上是"把隐藏状态往 32000 个词的嵌入方向上投影"，
     *   谁的方向夹角小，谁的分数就高。 */
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);

    /* --- 调试：最终 logits 的 top-10（-d 1 及以上）--- */
    if (dbg >= 1) {
        int v = p->vocab_size;
        /* 复制一份来算概率，绝不破坏 logits（Day 13 讲过 sample 的副作用） */
        float *tmp = (float *)malloc((size_t)v * sizeof(float));
        if (tmp != NULL) {
            memcpy(tmp, s->logits, (size_t)v * sizeof(float));
            float mx = tmp[0];
            for (int i = 1; i < v; i++) if (tmp[i] > mx) mx = tmp[i];
            for (int i = 0; i < v; i++) tmp[i] = expf(tmp[i] - mx);
            float sum = 0.0f;
            for (int i = 0; i < v; i++) sum += tmp[i];
            for (int i = 0; i < v; i++) tmp[i] /= sum;
            /* 选择排序取前 10 */
            int idx[10]; float pv[10]; int m = v < 10 ? v : 10;
            for (int r = 0; r < m; r++) {
                int bi = -1; float bp = -1.0f;
                for (int i = 0; i < v; i++) if (tmp[i] > bp) { bp = tmp[i]; bi = i; }
                idx[r] = bi; pv[r] = bp; tmp[bi] = -1.0f;
            }
            fprintf(stderr, "      [12] logits top-%d（x 的范数=%.3f）:\n", m, (double)vec_norm(x, dim));
            for (int r = 0; r < m; r++) {
                fprintf(stderr, "            #%-2d id=%-6d logit=%8.3f  概率=%7.4f\n",
                        r + 1, idx[r], (double)s->logits[idx[r]], (double)pv[r]);
            }
            free(tmp);
        }
    }
    return s->logits;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 5 部分 · 让计算机读懂一句英语
 *  ---------------------------------------------------------------------------
 *  文本 ⇄ token。模型只认整数，所有"读懂文字"的能力都在这里。
 *  tokenizer.bin 是变长记录格式，只能 fread 逐条读（mmap 零拷贝在这里失效）。
 *
 *  为什么放在第 4 部分后面？因为它**不参与计算**：
 *  程序启动时用它把提示词变成 token，生成完再用它把 token 变回字符。
 *  真正吃 token 的是第 4 部分的 forward。
 *  ========================================================================*/

/* "字符串 → 词表编号"的索引项
 * 为什么要有它：我们要按**字符串**查找，但词表天然是按**顺序**存的。
 * 这个结构把 (字符串, 编号) 打包成一个可排序的单元。 */
typedef struct {
    char *str;   /* 指向 Tokenizer.vocab[i]，只记地址，不复制内容 */
    int   id;    /* 它在词表里的原始编号 */
} TokenIndex;

typedef struct {
    char        **vocab;          /* [vocab_size] 每个词元的字节串（各自 malloc） */
    float        *vocab_scores;   /* [vocab_size] 每个词元的合并分数（BPE 优先级） */
    TokenIndex   *sorted_vocab;   /* 按字符串排序的索引，bsearch 用；首次 encode 才建 */
    int           vocab_size;     /* 32000 */
    unsigned int  max_token_length;/* 最长词元的字节数（文件第 1 个 int，= 27） */
    /* 256 个单字节串，每个占 2 格（1 字节内容 + '\0'）。
     * decode() 遇到形如 "<0x0A>" 的 token 时，从这里取回真正的字节。 */
    unsigned char byte_pieces[512];
} Tokenizer;

/* qsort / bsearch 的比较器：按字符串字典序。
 * ★ 返回值约定：< 0 表示 a 排在 b 前，= 0 等价，> 0 a 排在 b 后。
 * ★ bsearch 要求数组**已经用同一个比较器**排好序。用 A 排、用 B 找，
 *   是 C 标准库里最隐蔽的未定义行为之一。 */
static int compare_tokens(const void *a, const void *b)
{
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

/* ---------------------------------------------------------------------------
 * 作用：在排序好的词表里二分查找一个字符串
 * 输入：const char* str、const TokenIndex* sorted_vocab、int vocab_size
 * 输出：找到返回词表 id，没找到返回 -1
 * 为什么需要：encode() 每处理一个字符、每检查一对相邻 token 都要查一次表。
 *              32000 个元素线性扫要 32000 次 strcmp，
 *              二分只要 log2(32000) ≈ 15 次，快 2000 多倍。
 * ★ bsearch 返回"命中项的地址"而不是下标，所以要用 res->id 反查原始编号
 *   —— 这正是 TokenIndex 存在的理由：**排序会打乱顺序，必须把原编号一起带走。**
 * ------------------------------------------------------------------------- */
static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size)
{
    TokenIndex tok;
    tok.str = (char *)str;   /* ★ str 是 const，要转成 char* 才能存进非 const 成员。
                               *   实际绝不写入，纯粹为了绕过 const 限制。 */
    tok.id  = -1;             /* 比较器用不到，随便填个哨兵值 */
    const TokenIndex *res =
        bsearch(&tok, sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);
    return (res != NULL) ? res->id : -1;
}

/* ---------------------------------------------------------------------------
 * 作用：把 tokenizer.bin 读成内存里可查的词表
 * 输入：Tokenizer* t（输出）、const char* path、int vocab_size（从 Config 来）
 * 输出：int，0 成功 / -1 失败
 *
 *  【tokenizer.bin 的二进制格式】（vocab_size = 32000 时）
 *      字节偏移      内容
 *      0  .. 3       max_token_length (unsigned int) = 27
 *      4  .. 7       [0] score (float)
 *      8  .. 11      [0] len   (int)
 *      12 .. 16      [0] bytes = "<unk>"
 *      17 .. 20      [1] score ...            重复 32000 组
 *      25 .. 29      [1] bytes = "\n<s>\n"  ← 注意 <s> 的字节串带换行！
 *
 *  ★ 为什么是变长记录？因为词条长度不一（"the" 3 字节，最长的 27 字节），
 *    定长会浪费大量空间。代价是**没法 mmap 一把端上来**，只能 fread 逐条读，
 *    而且每条都要 malloc 一小块 → 32000 次 malloc，启动慢十几毫秒。
 *
 *  ★ 为什么 vocab_size 要从外面传？原注释说得很直白：
 *      "i should have written the vocab_size into the tokenizer file... sigh"
 *    文件里没存，只能由调用方从 Config 读到 32000 再传进来。
 * ------------------------------------------------------------------------- */
static int build_tokenizer(Tokenizer *t, const char *path, int vocab_size)
{
    t->vocab_size = vocab_size;
    t->sorted_vocab = NULL;   /* 延迟初始化：第一次 encode 时才 malloc + qsort */

    t->vocab        = (char **)malloc((size_t)vocab_size * sizeof(char *));
    t->vocab_scores = (float  *)malloc((size_t)vocab_size * sizeof(float));
    if (t->vocab == NULL || t->vocab_scores == NULL) {
        fprintf(stderr, "build_tokenizer: 内存不足，无法分配词表（%d 项）\n", vocab_size);
        free(t->vocab); free(t->vocab_scores);
        t->vocab = NULL; t->vocab_scores = NULL;
        return -1;
    }
    /* ★ 全部初始化为 NULL，这样 fail 分支可以无脑遍历整个数组 free，
     *   不用记录"已经成功分配了几个"。 */
    for (int i = 0; i < vocab_size; i++) t->vocab[i] = NULL;

    /* 预填 256 个单字节串：byte_pieces[i*2] = 字节 i，byte_pieces[i*2+1] = '\0'
     * ★ 为什么每字节占 2 格？因为 decode 返回 char*，
     *   printf("%s") 要求它是以 '\0' 结尾的 C 字符串。
     *   256 个字节紧密排列的话，第 2 个字节就会被当成第 1 个的结尾。 */
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2]     = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "build_tokenizer: 无法打开分词器文件：%s\n", path);
        free(t->vocab); free(t->vocab_scores);
        t->vocab = NULL; t->vocab_scores = NULL;
        return -1;
    }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "build_tokenizer: 读 max_token_length 失败（文件可能不是分词器）\n");
        fclose(file);
        free(t->vocab); free(t->vocab_scores);
        t->vocab = NULL; t->vocab_scores = NULL;
        return -1;
    }

    int i;
    int len = 0;
    for (i = 0; i < vocab_size; i++) {
        /* ★ 三个 fread 一个都不能省检查：文件被截断时，
         *   少一个字节整个词表就全错位，而程序不会报错。 */
        if (fread(&t->vocab_scores[i], sizeof(float), 1, file) != 1) goto fail;
        if (fread(&len, sizeof(int), 1, file) != 1) goto fail;
        if (len < 0) goto fail;
        t->vocab[i] = (char *)malloc((size_t)len + 1);   /* +1 格留给结尾 '\0' */
        if (t->vocab[i] == NULL) goto fail;
        /* fread 返回 size_t，len 是 int，必须显式转成同类型再比，否则有符号性警告 */
        if (fread(t->vocab[i], 1, (size_t)len, file) != (size_t)len) goto fail;
        t->vocab[i][len] = '\0';   /* ★ 不补结尾标记，strlen/strcmp/printf 全会越界读 */
    }
    fclose(file);
    return 0;

fail:
    fprintf(stderr, "build_tokenizer: 读取 %s 时第 %d 条附近失败（文件不完整？）\n", path, i);
    fclose(file);
    for (i = 0; i < vocab_size; i++) free(t->vocab[i]);   /* free(NULL) 是合法空操作 */
    free(t->vocab);
    free(t->vocab_scores);
    t->vocab = NULL; t->vocab_scores = NULL;
    return -1;
}

/* 释放分词器
 * 输入：Tokenizer* t
 * 输出：无
 * 为什么需要：32000 次 malloc 必须配 32000 次 free，
 *             否则跑一次泄漏 434KB，跑 1000 次就是 434MB */
static void free_tokenizer(Tokenizer *t)
{
    if (t->vocab != NULL) {
        for (int i = 0; i < t->vocab_size; i++) free(t->vocab[i]);
        free(t->vocab);
        t->vocab = NULL;
    }
    free(t->vocab_scores);   t->vocab_scores  = NULL;
    free(t->sorted_vocab);   t->sorted_vocab  = NULL;
}

/* ---------------------------------------------------------------------------
 * 作用：把一段文本编码成一串 token（真正的 BPE 在这里）
 * 输入：Tokenizer* t、const char* text、int bos（非 0 加 BOS=1）、int eos（非 0 加 EOS=2）、
 *       int* tokens（**调用方预分配好的**输出数组）、int* n_tokens（输出实际个数）
 * 输出：无（结果写进 tokens，个数写进 *n_tokens）
 * 注意：tokens 的容量必须够大 —— 最坏情况是"每个字节一个 token"
 *       （比如一串随机字节），generate() 用 (strlen(prompt)+3) 来估
 *
 *  五步流程：
 *    ① 懒加载：第一次调用时 malloc + qsort 建立 sorted_vocab
 *    ② 加 BOS + dummy_prefix（一个空格）
 *    ③ 逐字符解析 UTF-8，查词表；查不到就 byte fallback 逐字节降级
 *    ④ 贪心合并循环：反复合并 score 最高的一对相邻 token
 *    ⑤ 加 EOS + 释放临时缓冲
 *
 *  【步骤 ②：dummy_prefix 为什么前面要加空格】
 *    Llama-2 词表收录的是"词 + 前导空格"（SentencePiece 风格）：
 *        " the" id=278   " I" id=306   " of" id=310
 *    如果输入 "the meaning" 不加前缀，就查不到 " the"，
 *    只能退化成 "th"+"e"，token 数凭空多一倍。
 *    所以规定：**任何非空输入前面都先补一个空格**。
 *    ★ 这是 Llama 系分词器的历史包袱，微调时必须遵守，否则效果明显下降。
 *
 *  【步骤 ③：UTF-8 手工解析】
 *        首字节 0xxxxxxx        U+0000~U+007F   0 个后续字节（ASCII）
 *        首字节 110xxxxx (>=0xC0) U+0080~U+07FF 1 个
 *        首字节 1110xxxx        U+0800~U+FFFF 2 个  ← 所有汉字
 *        首字节 11110xxx        U+10000+        3 个  ← 所有 emoji
 *        所有后续字节都是 10xxxxxx (0x80~0xBF)
 *    判断技巧：(*c & 0xC0) != 0x80  等价于"这个字节不是后续字节"。
 *
 *  【步骤 ③（续）：byte fallback 为什么是 +3】
 *    查不到整个字符时绝不能丢，降级成单字节 token：
 *        token_id = (unsigned char)byte + 3;
 *    因为词表前 3 个是 <unk>/<s>/</s>，单字节 token 恰好从 id=3 开始。
 *    ★ 这是靠"约定"而非"计算"建立的关系。
 *
 *  【步骤 ④：贪心合并】
 *    每一轮：
 *      1. 遍历所有相邻对 (tokens[i], tokens[i+1])
 *      2. sprintf 拼成 "%s%s"
 *      3. 查这个拼接串在词表里有没有
 *      4. 记录 score 最大的那一对（score 越接近 0 越优先合并）
 *      5. 没有可合并的就退出；否则把它俩换成 best_id，后面整体左移一位
 *
 *      合并前: [0][1][2][ 3 ][ 4 ][5][6]
 *      合并后: [0][1][2][ ★ ][5][6]      长度 7 → 6，best_idx = 3
 *
 *    ★ 为什么 best_score 初值是 -1e10？
 *      Llama-2 的 score 全是负数（-19, -51, -4399…）。
 *      初值写 0.0f 的话所有负 score 都比不过 0，一轮都合并不了。
 *      顺带一提 <unk> 的 score 正好是 -1e10，严格大于号保证它永远不会被选中。
 * ------------------------------------------------------------------------- */
static void encode(Tokenizer *t, const char *text, int bos, int eos,
                   int *tokens, int *n_tokens)
{
    if (text == NULL) {
        fprintf(stderr, "encode: 收到 NULL 文本\n");
        *n_tokens = 0;
        return;
    }

    /* ---- ① 懒加载：建 sorted_vocab ----
     * ★ 为什么不在 build_tokenizer 里就排序？
     *   只需要 build + decode 的程序（比如查某个 id 是啥）完全用不到 encode，
     *   排序纯属浪费 32000 次 strcmp。C 里没有构造函数，
     *   "第一次用到时再准备"是标准做法。 */
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = (TokenIndex *)malloc((size_t)t->vocab_size * sizeof(TokenIndex));
        if (t->sorted_vocab == NULL) {
            fprintf(stderr, "encode: 内存不足，无法建立排序词表\n");
            *n_tokens = 0;
            return;
        }
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];   /* 记地址，不复制字符串 */
            t->sorted_vocab[i].id  = i;             /* ★ 把原始编号一起带走 */
        }
        qsort(t->sorted_vocab, (size_t)t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    /* 临时缓冲：拼接两个 token 时用。
     * 大小 = max_token_length*2 + 1（'\0'）+ 2（防 max_token_length = 1 的边界） */
    size_t buf_size = (size_t)t->max_token_length * 2 + 1 + 2;
    char *str_buffer = (char *)malloc(buf_size);
    if (str_buffer == NULL) {
        fprintf(stderr, "encode: 内存不足，无法分配拼接缓冲\n");
        *n_tokens = 0;
        return;
    }
    size_t str_len = 0;
    *n_tokens = 0;

    /* ---- ② 加 BOS ---- */
    if (bos) tokens[(*n_tokens)++] = 1;

    /* ---- ② 加 dummy_prefix ----
     * ★ 条件 text[0] != '\0'：空串不能加前缀，
     *   否则 encode("") 会凭空多出一个空格 token。 */
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix < 0) {
            fprintf(stderr, "encode: 词表里找不到单个空格，dummy_prefix 失效\n");
        } else {
            tokens[(*n_tokens)++] = dummy_prefix;
        }
    }

    /* ---- ③ 逐字符解析 UTF-8 + 查表 + byte fallback ---- */
    for (const char *c = text; *c != '\0'; c++) {
        /* 不是后续字节（首字节或 ASCII）→ 开始新字符，清空缓冲 */
        if ((*c & 0xC0) != 0x80) str_len = 0;

        str_buffer[str_len++] = *c;      /* 塞进缓冲 */
        str_buffer[str_len]   = '\0';    /* 每步补 '\0'，随时可查表 */

        /* 下一个字节是后续字节 → 这个字符还没读完。
         * ★ str_len < 4 的保护：UTF-8 最多 4 字节，
         *   遇到损坏序列时不要无限往缓冲塞，否则越过 buf_size 堆溢出。 */
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;

        /* 一个完整的 UTF-8 字符已凑齐 */
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            /* 命中词表：整个字符作为 1 个 token */
            tokens[(*n_tokens)++] = id;
        } else {
            /* ★ byte fallback：整个字符拆成逐字节 token。
             *   绝不能"跳过"——跳过去等于把这个字符从输入里删掉了，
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
        int   best_id    = -1;       /* 合并后要写入的 token id */
        int   best_idx   = -1;       /* 合并发生的位置（左边的那个 token） */

        for (int i = 0; i < (*n_tokens - 1); i++) {
            /* buf_size 保证了拼出来的串一定放得下，sprintf 会自动补 '\0' */
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            /* ★ 三个条件缺一不可：
             *   ① id != -1      拼出来的串必须在词表里存在
             *   ② score > best  必须是目前最好的（严格大于，并列保留先出现的）
             *   ③ <unk> 这类 score = -1e10 的特殊 token 被 ③ 自然卡掉 */
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id    = id;
                best_idx   = i;
            }
        }
        if (best_idx == -1) break;   /* 一对都找不到 → 合并结束 */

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

/* ---------------------------------------------------------------------------
 * 作用：把一个 token 还原成它的原始字节串
 * 输入：Tokenizer* t、int prev_token（前一个 token，用于判 BOS）、int token（当前 token）
 * 输出：char* 指向的原始字节（可能是一个字节，也可能是一整串词）
 *
 *  坑 1：BOS 之后的空格要跳过
 *      encode 时在最前面加了个 dummy_prefix 空格（词表里的独立条目）。
 *      decode 时原样打印会出现多个前导空格，所以：
 *          if (prev_token == 1 && piece[0] == ' ') piece++;
 *      ★ piece++ 是移动指针而不是改内容 —— vocab[] 里的字符串是共享的，
 *        改内容会污染词表。这是"读别人数据"的基本纪律。
 *
 *  坑 2：单字节 token 长得像 "<0x0A>"，不能直接打印
 *      词表 id 3~258 存的是 4 个字符的十六进制记号 "<0x00>"…"<0xFF>"，
 *      而不是真正的字节。直接 printf 会看到字面的 "<0x0A>"；
 *      更糟的是 0x07（终端响铃）会让终端真的响。
 *      所以用 sscanf 把它解析回真正的字节：
 *          sscanf(piece, "<0x%02hhX>", &byte_val) == 1
 *      ★ %02 = 至少 2 位补零；hh = 参数是 unsigned char；X = 大写十六进制。
 *      sscanf 返回"成功匹配的项数"，返回 1 才说明格式完全对上。
 * ------------------------------------------------------------------------- */
static char *decode(Tokenizer *t, int prev_token, int token)
{
    char *piece = t->vocab[token];   /* ★ 只读，绝不修改这个字符串 */

    if (prev_token == 1 && piece[0] == ' ') piece++;   /* 坑 1 */

    unsigned char byte_val = 0;                       /* 坑 2 */
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        /* byte_pieces 里每字节占 2 格（内容 + '\0'），所以偏移是 byte_val * 2 */
        piece = (char *)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

/* ---------------------------------------------------------------------------
 * 作用：安全地打印一个词元，过滤掉控制字符
 * 输入：const char* piece（decode 的返回值）
 * 输出：无（内部 printf）
 *
 *  ★ 为什么必须过滤？decode 返回的 piece 里可能有真正的控制字符：
 *      0x00 空   0x07 终端响铃   0x08 退格   0x1B ESC（会改变终端状态，甚至清屏）
 *      0x0A 换行 0x0D 回车       0x09 制表符
 *    其中 ESC 最危险：模型一旦生成它，后面跟着的字符可能被终端当成控制序列。
 *    规则：**单字节 token 且既不是可打印字符、也不是空白字符 → 直接不打印。**
 *
 *      isprint('a')=true   isprint('\n')=false
 *      isspace('\n')=true  isspace(' ')=true
 *    ★ isprint/isspace 的参数必须是 unsigned char 值；
 *      直接传 signed char 给 0x80 以上的字节是**未定义行为**，glibc 会越界。
 * ------------------------------------------------------------------------- */
static void safe_printf(const char *piece)
{
    if (piece == NULL) return;        /* 空指针，什么都不做 */
    if (piece[0] == '\0') return;     /* 空串（比如 <0x00> 还原出来的） */

    /* 只有"长度恰好为 1"的 token 才可能是原始字节，长串一定是正常词元 */
    if (piece[1] == '\0') {
        unsigned char byte_val = (unsigned char)piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    printf("%s", piece);
}

/* ---------------------------------------------------------------------------
 * ★★ Day 14 新增：分词器自检（-T / --selftest）★★
 * 作用：跑 5 条已知答案的编码用例，验证 BPE / 词表 / UTF-8 全部正确
 * 输入：Tokenizer* t
 * 输出：无（逐条打印 ✓ / ✗）
 *
 *  ★ 为什么要自检？
 *    推理链路上有 4 个环节：加载权重 → 分词 → 前向 → 采样。
 *    输出乱码时，你需要知道是哪一环坏了。
 *    而分词这一环**秒级完成、不需要模型**，
 *    所以"先跑自检，再去调生成"永远是排查问题的第一步。
 *
 *  ★ 5 条用例的期望值参考 Llama-2 官方分词器的公开结果。
 *    我们把它们**硬编码**在代码里，而不是运行时去别处读——
 *    这正是单元测试的意义：**固定的输入必须得到固定的输出**。
 *    只要这 5 条全绿，就说明你的 BPE 合并规则、词表读取、
 *    UTF-8 解析、byte fallback 四件事全部是对的。
 *    一旦哪天输出乱码，先跑 -T：99% 的概率问题出在这一环。
 * ------------------------------------------------------------------------- */
static int self_test_tokenizer(Tokenizer *t)
{
    struct Case { const char *text; int n; int expect[64]; };  /* 最长的用例 49 项 */
    /* 期望 token 序列（参考 Llama-2 官方分词器的公开结果，硬编码成基准数据） */
    struct Case cases[5];
    int nc = 0;

    /* test 0：空串（只应有 BOS） */
    cases[nc].text = "";
    cases[nc].n = 1; cases[nc].expect[0] = 1; nc++;

    /* test 1：★ Day 9 的验收用例 */
    cases[nc].text = "I believe the meaning of life is";
    cases[nc].n = 8;
    { int e[] = {1, 306, 4658, 278, 6593, 310, 2834, 338};
      for (int i = 0; i < 8; i++) cases[nc].expect[i] = e[i]; } nc++;

    /* test 2：Meta 官方 example_text_completion.py 的例句 */
    cases[nc].text = "Simply put, the theory of relativity states that ";
    cases[nc].n = 13;
    { int e[] = {1, 3439, 17632, 1925, 29892, 278, 6368, 310, 14215, 537, 5922, 393, 29871};
      for (int i = 0; i < 13; i++) cases[nc].expect[i] = e[i]; } nc++;

    /* test 3：含 \n 的多行文本（验证换行 token） */
    cases[nc].text = "A brief message congratulating the team on the launch:"
                     "\n\n        Hi everyone,\n\n        I just ";
    cases[nc].n = 26;
    { int e[] = {1, 319, 11473, 2643, 378, 629, 271, 18099, 278, 3815, 373, 278,
                 6826, 29901, 13, 13, 4706, 6324, 14332, 29892, 13, 13, 4706,
                 306, 925, 29871};
      for (int i = 0; i < 26; i++) cases[nc].expect[i] = e[i]; } nc++;

    /* test 4：带法文重音字符 peppermint（验证多字节 UTF-8）
     * ★ 注意 "poivrée" 的 'é' = UTF-8 的 0xC3 0xA9。
     *   必须写成 "\xc3\xa9" "e" 两个字符串拼起来：
     *   如果直接写 "\xc3\xa9e"，C 会把后面的 'e' 也当成十六进制位，
     *   解析成一个越界的十六进制数（gcc 会警告 hex escape sequence out of range）。 */
    cases[nc].text = "Translate English to French:\n\n        sea otter => loutre de mer"
                     "\n        peppermint => menthe poivr\xc3\xa9" "e"
                     "\n        plush girafe => girafe peluche\n        cheese =>";
    cases[nc].n = 50;
    { int e[] = {1, 4103, 9632, 4223, 304, 5176, 29901, 13, 13, 4706, 7205, 4932,
                 357, 1149, 301, 449, 276, 316, 2778, 13, 4706, 1236, 407, 837,
                 524, 1149, 6042, 354, 772, 440, 29878, 1318, 13, 4706, 715, 1878,
                 330, 3055, 1725, 1149, 330, 3055, 1725, 4639, 28754, 13, 4706,
                 923, 968, 1149};
      for (int i = 0; i < 50; i++) cases[nc].expect[i] = e[i]; } nc++;

    int pass = 0;
    fprintf(stderr, "\n========================================================\n");
    fprintf(stderr, " 分词器自检（-T）—— 期望值参考 Llama-2 官方分词器\n");
    fprintf(stderr, "========================================================\n");

    for (int c = 0; c < nc; c++) {
        /* 容量：+3 的余量来自三处额外开销（BOS + dummy_prefix + '\0'）。
         * 最坏情况（每个字节一个 token）也不超过 3 + 2×字节数。 */
        size_t cap = strlen(cases[c].text) * 2 + 4;
        int *toks = (int *)malloc(cap * sizeof(int));
        int  n    = 0;
        if (toks == NULL) { fprintf(stderr, "  自检：内存不足\n"); return 0; }
        encode(t, cases[c].text, 1, 0, toks, &n);

        int ok = (n == cases[c].n);
        if (ok) {
            for (int i = 0; i < n; i++) if (toks[i] != cases[c].expect[i]) { ok = 0; break; }
        }
        fprintf(stderr, "  test %d  %s  \"%s\"\n", c, ok ? "✓" : "✗", cases[c].text);
        fprintf(stderr, "        期望 {");
        for (int i = 0; i < cases[c].n; i++) fprintf(stderr, "%s%d", i ? ", " : "", cases[c].expect[i]);
        fprintf(stderr, "}\n        实际 {");
        for (int i = 0; i < n; i++) fprintf(stderr, "%s%d", i ? ", " : "", toks[i]);
        fprintf(stderr, "}\n");
        if (ok) pass++;
        free(toks);
    }
    fprintf(stderr, "--------------------------------------------------------\n");
    fprintf(stderr, "  结果：%d / %d 通过   %s\n", pass, nc, (pass == nc) ? "全部 ✓" : "有 ✗");
    return pass;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 6 部分 · 从概率里挑出下一个词
 *  ---------------------------------------------------------------------------
 *  把 32000 个分数变成 1 个 token。三种策略 + Day 14 新增的 top-k。
 *  它和第 5 部分一样，是 forward 的"外面一层"：
 *  forward 负责给分布，这里负责做一个决策。
 *  ========================================================================*/

/* 排序用的"概率 + 原下标"二元组。
 * 为什么不能直接把 probabilities 排序？因为排序会打乱下标，
 * 而我们要返回**词表里原始的 token id**。所以把"概率"和"它的原始下标"
 * 打包在一起搬，排序完再靠 index 还原。 */
typedef struct {
    float prob;   /* 候选词的概率 */
    int   index;  /* 它在 probabilities 数组里的原始下标 = token id */
} ProbIndex;

typedef struct {
    int           vocab_size;               /* 32000 */
    ProbIndex    *probindex;                /* 排序缓冲区（top-k / top-p 共用） */
    float         temperature;              /* 温度 T，0.0f 退化成贪心 */
    float         topp;                     /* 核采样阈值，<=0 或 >=1 表示关闭 */
    unsigned long long rng_state;           /* 随机数状态，也就是"种子" */
    int           topk;                     /* ★ Day 14 新增：top-k，0 = 关闭 */
} Sampler;

/* qsort 的降序比较器。
 * ★ 方向最容易搞错：qsort 按"比较器返回值 > 0 就把 a 往后放"，
 *   所以**降序**排列必须让概率大的返回 -1。
 *   写反了会得到升序，表现为"top-p 好像没生效"这种极难查的 bug。 */
static int compare_prob_desc(const void *a, const void *b)
{
    const ProbIndex *pa = (const ProbIndex *)a;
    const ProbIndex *pb = (const ProbIndex *)b;
    if (pa->prob > pb->prob) return -1;   /* 概率大的排前面 → 降序 */
    if (pa->prob < pb->prob) return 1;
    return 0;                             /* 相等时必须返回 0 */
}

/* ---------------------------------------------------------------------------
 * 作用：贪心采样，返回概率最大的下标
 * 输入：probabilities（长度 n）、n
 * 输出：最大值所在的下标（token id）
 *
 * ★ 关键事实：argmax(p) = argmax(softmax(p/T))，对任意 T > 0 都成立。
 *   因为 softmax 是**严格单调递增**变换，谁大谁小不会翻转。
 *   所以贪心解码时温度完全不起作用 —— 这正是 sample() 里
 *   "T == 0.0f 就走 argmax、不除温度也不 softmax"却结果完全正确的原因。
 *   省掉一次 32000 次的除法和一次 softmax，纯属白捡的加速。
 * ★ 初始化成第 0 个元素：这样 n == 1 时也天然正确，不需要特判。
 * ★ 用 > 而不是 >=：并列时保留更靠前的下标，结果稳定可复现。
 * ------------------------------------------------------------------------- */
static int sample_argmax(float *probabilities, int n)
{
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) { max_i = i; max_p = probabilities[i]; }
    }
    return max_i;
}

/* ---------------------------------------------------------------------------
 * 作用：按 xorshift 生成一个 32 位随机数
 * 输入：unsigned long long* state（状态机的状态）
 * 输出：unsigned int（32 位随机数）
 *
 *   状态更新（三步异或移位）：
 *       state ^= state >> 12
 *       state ^= state << 25
 *       state ^= state >> 27
 *   返回值 = (state * 0x2545F4914F6CDD1D) >> 32
 *
 * 【为什么自己写而不用 rand()】
 *   · rand() 的结果依赖 libc 实现，同种子在 glibc 和 macOS 上序列不同
 *   · rand() 的内部状态可能被库里的其他代码污染（线程、atexit 回调）
 *   · RAND_MAX 只有 2^31-1，我们要均匀的 32/64 位
 *   · 我们要的只是"能复现"：种子相同 → 序列完全相同
 *
 * 【⚠️ 致命陷阱：state 必须是 0 之外的数】
 *   0 >> 12 = 0，0 << 25 = 0，0 ^ 0 = 0 —— 状态永远是 0，永远返回 0。
 *   所以 main 里有：if (rng_seed <= 0) rng_seed = (unsigned long long)time(NULL);
 *
 * 【位运算逐个解释】
 *   state >> 12  低 12 位信息挪到高位，随机性被推向高位
 *   state << 25  高位信息挪到低位（顺带溢出丢最高位）
 *   state >> 27  低位信息往高位推，让低位也参与搅动
 *   异或 ^ 的性质：a ^ a = 0，a ^ 0 = a，所以它既是"混合"又是"可逆"
 *
 * 【为什么返回前要乘那个魔数】
 *   xor 只是把 64 个 bit 重新洗牌，洗出来的 64 位里高低两半统计性质不同。
 *   乘 0x2545F4914F6CDD1D 是"把高 32 位的信息混进低 32 位"，
 *   再右移 32 位取高半部分，每个输出 bit 都受全部 64 个输入 bit 影响。
 *
 * ★ 注意是**通过指针**改 state：随机数的本质就是状态机，
 *   传值的话调用方的种子永远不变，random_f32 每次返回同一个数。
 * ★ 乘法溢出是**故意**的：unsigned long long 溢出是良定义的（按 2^64 取模），
 *   而有符号整数溢出在 C 里是未定义行为。所以这里必须是 unsigned long long。
 * ------------------------------------------------------------------------- */
static unsigned int random_u32(unsigned long long *state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (unsigned int)((*state * 0x2545F4914F6CDD1Dull) >> 32);
}

/* 32 位随机数 → [0,1) 的 float
 *   >> 8  丢掉低 8 位（低 8 位在 xorshift 输出里质量最差）
 *   / 16777216.0f = / 2^24 刚好落在 [0,1) 的**半开**区间
 *   ★ 必须是 2 的幂才能得到严格均匀的等距取值；
 *     写成 / 16777215.0f 会取到 1.0，抽签越界。 */
static float random_f32(unsigned long long *state)
{
    return (float)(random_u32(state) >> 8) / 16777216.0f;
}

/* ---------------------------------------------------------------------------
 * 作用：累积分布采样（多分类抽样），coin 是 [0,1) 的均匀随机数
 * 输入：probabilities（长度 n，**加起来必须等于 1**）、n、coin
 * 输出：被抽中的下标
 *
 *   把概率想成一根长为 1 的尺子：
 *      0.0      0.30        0.55      0.75              1.0
 *      ├────────┼───────────┼─────────┼─────────────────┤
 *      token0   token1      token2    token3            token4
 *      0.30     0.25        0.20      0.25              （例）
 *            ↑ coin=0.42 落在这里 → 返回 token1
 *
 *   正确性证明：掷硬币用均匀分布，每段长度 = 该 token 的概率，
 *   所以"落在某一段"的概率恰好等于这段的长度。
 *
 * ★ 末尾的 return n - 1 干什么？
 *   累加 n 个 float 可能因舍入误差导致总和略小于 1.0，
 *   coin 恰好落在这条极窄的缝里就会走完循环都没命中。
 *   此时返回最后一个下标（概率最小的），选错代价最小。这不是 bug，是数值兜底。
 * ------------------------------------------------------------------------- */
static int sample_mult(float *probabilities, int n, float coin)
{
    float cdf = 0.0f;   /* cumulative distribution function，累积分布函数 */
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];   /* 尺子上的下一个刻度 */
        /* 严格小于：区间是左闭右开 [a,b)，这样才有边界约定 */
        if (coin < cdf) return i;
    }
    return n - 1;   /* in case of rounding errors —— 数值兜底 */
}

/* ---------------------------------------------------------------------------
 * 作用：top-p（nucleus）核采样
 * 输入：probabilities（长度 n）、n、topp、probindex（工作缓冲区）、coin
 * 输出：被抽中的下标
 *
 *   只从"累计概率刚超过 topp 的最小集合"里采样：
 *      概率降序:  A=0.45  B=0.30  C=0.12  D=0.07  E=0.04  F=0.02
 *      累计:      0.45     0.75     0.87    0.94    0.98    1.00
 *                                              ↑
 *                                    topp=0.90 时在这里截断 → 保留 A B C D
 *
 *   为什么要它：sample_mult 会从 32000 个候选里抽签，
 *   哪怕第 25000 名只有 1e-9 的概率也有机会被抽到，然后把故事带跑偏。
 *   核采样把这些"不可能出现在人类语感里的长尾"直接清零。
 *
 *   cutoff 优化：cutoff = (1 - topp) / (n - 1)
 *   剩下那 (1-topp) 的概率质量要分给 n-1 个尾部 token，平均每个 (1-topp)/(n-1)。
 *   比这个平均值还小的 token 无论怎么累加都凑不满 topp，绝无入选可能——
 *   排序前就扔掉，32000 个候选瞬间缩到几十个。
 * ------------------------------------------------------------------------- */
static int sample_topp(float *probabilities, int n, float topp,
                       ProbIndex *probindex, float coin)
{
    int n0 = 0;
    const float cutoff = (1.0f - topp) / (float)(n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;      /* 存原始下标，排序完靠它还原 token id */
            probindex[n0].prob  = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, (size_t)n0, sizeof(ProbIndex), compare_prob_desc);

    /* 截断：找到累计概率刚超过 topp 的那一项 */
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1;   /* 兜底：万一累加完都没超过 topp（分布特别平时），全都保留 */
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) { last_idx = i; break; }
    }

    /* ★ 为什么要再乘一次 coin？
     *   核内概率加起来是 cumulative_prob（通常 1.0 或 0.95），不等于 1。
     *   把 coin 缩放到 [0, cumulative_prob) 才是等概率正确的抽签，
     *   否则最高概率的 token 会被系统性高估（coin 越接近 1 越明显）。 */
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) return probindex[i].index;   /* ★ 返回原始下标，不是排序后的 i */
    }
    return probindex[last_idx].index;   /* in case of rounding errors */
}

/* ---------------------------------------------------------------------------
 * ★★ Day 14 结业改造点 1 ★★ top-k 采样
 * 作用：只保留概率最大的 k 个 token，其余清零，然后在这 k 个里抽签
 * 输入：probabilities（长度 n）、n、topk、probindex（工作缓冲区）、coin
 * 输出：被抽中的下标
 *
 * 【top-k 与 top-p 的关键差别：k 是固定个数，p 是自适应质量】
 *   · 分布很尖时（模型很确定）：top-k 会切掉一些仍然重要的 token
 *   · 分布很平时（模型不确定）：top-k 可能保留 50 个长尾词
 *   · top-p 两种情况都自适应，所以是现在的默认选择
 *   两者**不冲突**：先 top-k 砍掉离谱的长尾，再在核内用 top-p 精修，
 *   这是很多推理框架的默认组合。
 *
 * 【算法：k 趟选择排序，不用 qsort】
 *   第 1 遍：重复 k 次"在剩下的里找一个最大值"，
 *             把下标和概率写进 probindex[0..k-1]（降序），
 *             同时累加它们的概率总和 total
 *   第 2 遍：r = coin * total；cdf 从 0 累加，一旦 r < cdf 就返回
 *   复杂度 O(n·k)。k 通常只有几十到几百，远比 qsort 的 O(n log n) 划算
 *   （n = 32000 时 qsort 要比较约 47 万次，而 k=40 时只要 128 万次但没有
 *    排序的常数开销，且可以提前退出）。
 *
 * ⚠️ 副作用：为了标记"已选中"，本函数会把 probabilities[i] 置成 -1.0f。
 *    需要保留原始分布的调用方请先自己拷一份（Day 13 的 sample 也是就地改 logits）。
 * ------------------------------------------------------------------------- */
static int sample_topk(float *probabilities, int n, int topk,
                       ProbIndex *probindex, float coin)
{
    if (topk < 1) topk = 1;
    if (topk > n) topk = n;

    for (int k = 0; k < topk; k++) {
        int   bi = -1;
        float bp = -1.0f;
        for (int i = 0; i < n; i++) {
            if (probabilities[i] > bp) { bp = probabilities[i]; bi = i; }
        }
        if (bi < 0) break;                       /* 理论上到不了这里 */
        probindex[k].index = bi;
        probindex[k].prob  = bp;
        probabilities[bi] = -1.0f;              /* 打标记，本轮不再被选 */
    }

    float total = 0.0f;
    for (int k = 0; k < topk; k++) total += probindex[k].prob;
    if (total <= 0.0f) return 0;                /* 全零输入的数值兜底 */

    float r   = coin * total;                   /* ★ 不乘 total = 让硬币落在核外 */
    float cdf = 0.0f;
    for (int k = 0; k < topk; k++) {
        cdf += probindex[k].prob;
        if (r < cdf) return probindex[k].index;
    }
    return probindex[topk - 1].index;           /* in case of rounding errors */
}

/* ---------------------------------------------------------------------------
 * 作用：把"采样策略"的四个决策存进 Sampler，并分配它的工作缓冲区
 * 输入：Sampler* s、vocab_size、temperature、topp、rng_seed
 * 输出：无
 * 注意：参数列表里**没有 topk**，所以 topk 只能在 main 里拿到开关之后
 *       直接写 sampler.topk（见第 8 部分）。
 *       为什么这么做？因为这四个参数是"每次调用都要用"的，
 *       topk 是"只在 top-k 路径里用一次"的。
 *       把只在一个分支里用到的参数塞进构造函数，
 *       会让"温度=0 走贪心"这条路径也背上它，接口就不干净了。
 *       直接写字段在 C 里是完全正常的做法，不是偷懒。
 * ------------------------------------------------------------------------- */
static void build_sampler(Sampler *s, int vocab_size, float temperature,
                          float topp, unsigned long long rng_seed)
{
    s->vocab_size  = vocab_size;
    s->temperature = temperature;
    s->topp        = topp;
    s->topk        = 0;                                  /* Day 14 新增，默认关闭 */
    /* ★ 种子直接存进状态机。整数种子 0 必须兜底：xorshift 的全零状态是死点。 */
    s->rng_state   = (rng_seed == 0ull) ? (unsigned long long)time(NULL) : rng_seed;
    s->probindex   = (ProbIndex *)malloc((size_t)vocab_size * sizeof(ProbIndex));
    if (s->probindex == NULL) {
        fprintf(stderr, "build_sampler: 内存分配失败（要 %zu 字节）\n",
                (size_t)vocab_size * sizeof(ProbIndex));
        exit(EXIT_FAILURE);
    }
}

static void free_sampler(Sampler *s)
{
    free(s->probindex);
    s->probindex  = NULL;    /* 释放后立刻置空：挡住 double free */
    s->vocab_size = 0;
}

/* ---------------------------------------------------------------------------
 * 作用：把上面所有零件装配成一个函数，返回下一个 token
 * 输入：Sampler* s、float* logits（长度 vocab_size）
 * 输出：采样得到的 token id
 *
 * ★★★ 为什么这个函数**必须**就地修改 logits？★★★（签名看起来奇怪的原因）
 *     每次调用要做三件事：除温度（32000 次）、softmax（32000 次）、
 *     再抽一个随机数。如果为了"不破坏调用方的数据"而另开一个缓冲区：
 *       · 每步多分配 + 多拷贝 128KB（vocab 32000 × 4 字节）
 *       · 一次生成 256 步就是 256 次 malloc/free
 *       · 而调用方（generate）下一步本来就会用 forward() 的新结果
 *         把这块内存**整个覆盖掉**——备份下来的旧值根本没人会读。
 *     也就是说：拷贝一份数据，付出性能代价，去保护一个没人用的旧值。
 *     所以这里选择就地修改，并在注释里把这件事写清楚，
 *     让调用方"知道自己在传出一个会被消费的缓冲区"。
 *
 * ⚠️ 副作用警告：`logits[q] /= temperature` 之后，调用方数组里装的不再是
 *    logits 而是"概率"（softmax 还会再改一次）。
 *    generate() 每步都重新填 logits，所以没问题；
 *    但你要是想在采样前后对比"原始分数"，一定要先备份。
 *
 * ★ 决策树：
 *     T == 0            → 贪心 argmax（温度不起作用，见 sample_argmax 的注释）
 *     topk > 0          → top-k 硬砍 k 个（Day 14 改造点 1）
 *     topp <= 0 或 >= 1 → 全分布多项抽样
 *     否则              → 核采样（在 topk 砍过的分布上再做 top-p）
 * ------------------------------------------------------------------------- */
static int sample(Sampler *s, float *logits)
{
    int next;
    if (s->temperature == 0.0f) {
        next = sample_argmax(logits, s->vocab_size);
    } else {
        /* 第 1 步：就地除温度。T 越小，同样的 logit 差距被放大得越厉害。 */
        for (int q = 0; q < s->vocab_size; q++) logits[q] /= s->temperature;
        /* 第 2 步：就地 softmax，logits 数组从此变成 probabilities */
        softmax(logits, s->vocab_size);
        /* 第 3 步：抛一枚 [0,1) 的硬币，这是采样唯一的随机来源 */
        float coin = random_f32(&s->rng_state);
        /* 第 4 步：按 topk / topp 选策略 */
        if (s->topk > 0 && s->topk < s->vocab_size) {
            /* ★ top-k 先砍。top-p 与 top-k 是"串联"而不是"互斥"：
             *   top-k 保证候选个数不超过 k，top-p 再保证总概率不超过 topp。 */
            int v = s->vocab_size;
            float *tmp = (float *)malloc((size_t)v * sizeof(float));
            if (tmp == NULL) { next = sample_argmax(logits, v); }
            else {
                memcpy(tmp, logits, (size_t)v * sizeof(float));
                next = sample_topk(tmp, v, s->topk, s->probindex, coin);
                free(tmp);
            }
        } else if (s->topp <= 0.0f || s->topp >= 1.0f) {
            next = sample_mult(logits, s->vocab_size, coin);
        } else {
            next = sample_topp(logits, s->vocab_size, s->topp, s->probindex, coin);
        }
    }
    return next;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 7 部分 · 把上面两件事串进一个循环
 *  ---------------------------------------------------------------------------
 *  生成循环就是一句话：**forward → sample → decode → 打印**，重复 steps 次。
 *  唯一有点绕的地方是"前半段在喂提示词、后半段才采样"。
 *  循环一合上，前面 6 天学的所有零件就第一次真正协作起来了。
 *  ========================================================================*/

/* 作用：取当前墙钟时间的毫秒数，用来算 tok/s
 * 输入：无
 * 输出：long（毫秒）
 * 注意：CLOCK_REALTIME 是**墙钟**，可能被 NTP 调整（甚至往回跳）。
 *       要做严格耗时测量应该用 CLOCK_MONOTONIC。
 *       这里求的是 tok/s 这种"大致吞吐"，用墙钟就够了。 */
static long time_in_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

/* 读一行到 buffer（去掉结尾的 '\n'）
 * 输入：guide（提示语，直接 printf 出去）、buffer（输出）、bufsize
 * 输出：无
 * 为什么需要：chat 模式要从终端拿 system prompt 和用户输入 */
static void read_stdin(const char *guide, char *buffer, size_t bufsize)
{
    printf("%s", guide);
    fflush(stdout);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') buffer[len - 1] = '\0';
    }
}

/* 本次运行的统计，用于结业清单 */
typedef struct {
    long   steps_done;   /* 实际推进了多少个位置 */
    int    prompt_tokens;/* 提示词占掉多少个位置 */
    int    out_tokens;   /* 模型自己生成了多少个 token */
    double tok_per_s;    /* 实测吞吐，0 表示样本太少不可测 */
} RunStats;

/* ---------------------------------------------------------------------------
 * 作用：从提示词出发，自回归生成最多 steps 个 token
 * 输入：Transformer* t、Tokenizer* tk、Sampler* s、const char* prompt、int steps
 * 输出：无（结果写进 RunStats）
 *
 *  【★★ 这里藏着生成循环唯一的小陷阱 ★★】
 *      while (pos < steps) {
 *          forward(token, pos)
 *          if (pos < num_prompt_tokens - 1)
 *              next = prompt_tokens[pos + 1];   <-- 还在吃提示词，强制
 *          else
 *              next = sample(...);               <-- 提示词吃完了，开始采样
 *          pos++;
 *          ...
 *      }
 *      注意 `pos < num_prompt_tokens - 1` 里的 -1：
 *      pos = num_prompt_tokens - 1 的时候，采样已经开始了，
 *      因为这次 forward 喂进去的正是提示词的**最后一个** token，
 *      它预测出来的就是第一个要生成的新 token。
 *
 *  【★ 正确截断的三条规则（改造点 5）】
 *      ① steps == 0 或 steps > seq_len → 强制取 seq_len
 *         超过 seq_len 会在 forward 里把 KV cache 写越界（段错误），
 *         因为 cache 只有 seq_len × kv_dim 格。
 *      ② 生成的 token 数 = steps - num_prompt_tokens
 *         所以 "-n 100" 里有一部分是**用来吃提示词的**，
 *         提示词 4 个 token 时其实只生成 96 个。
 *      ③ BOS(=1) 会终止生成：next == 1 时 break。
 *         这是**数据相关的终止条件**：模型自己判断"这句话说完了"，
 *         也就是这里唯一的提前退出点（其余情况都要跑满 steps 步）。
 *
 *  【tok/s 怎么算才公平】
 *      start 在**第一次迭代之后**才初始化 —— 因为第一次 forward 会触发
 *      mmap 的缺页中断（把 58MB 从磁盘读进物理页），比后面慢得多。
 *      计为 (pos - 1) 个 token / 耗时。★ 这个"丢掉第一次"是必须保留的。
 * ------------------------------------------------------------------------- */
static void generate(Transformer *t, Tokenizer *tk, Sampler *s,
                     const char *prompt, int steps, RunStats *st)
{
    const char *empty_prompt = "";
    if (prompt == NULL) prompt = empty_prompt;

    /* 把字符串提示词编码成 token 序列。
     * ★ 容量 (strlen(prompt)+3)：最坏情况是"每个字节一个 token"
     *   （例如一串随机字节），加上 BOS + dummy_prefix + '\0' 的 3 个余量。 */
    int num_prompt_tokens = 0;
    int *prompt_tokens = (int *)malloc((strlen(prompt) + 3) * sizeof(int));
    if (prompt_tokens == NULL) {
        fprintf(stderr, "generate: 内存不足\n");
        exit(EXIT_FAILURE);
    }
    encode(tk, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "generate: 出了点问题，至少应该得到 1 个提示词 token\n");
        free(prompt_tokens);
        exit(EXIT_FAILURE);
    }
    /* ★ 提示词比 steps 还长时会怎样？答案：**什么都不特殊处理**。
     *   循环条件是 while (pos < steps)，所以：
     *     · pos 最大只到 steps-1 ≤ seq_len-1，KV cache 永远写不越界
     *     · prompt_tokens[pos+1] 只在 pos < num_prompt_tokens-1 时才读，
     *       即下标 ≤ num_prompt_tokens-2，永远在数组内
     *   结果：**一个 token 都不会生成**，只是把提示词原样打印一遍。
     *   我们只打印一条提醒（走 stderr，不污染 stdout 的正文）。
     *   ★ 故意**不**去裁剪提示词长度：
     *     循环条件已经保证了不越界，而擅自裁剪会让"-n 步"这个语义变得含糊
     *     （到底是生成 n 步，还是吃掉提示词之后只生成剩下的？）。
     *     宁可什么都不做，也不要悄悄改变用户给的数字的含义。 */
    if (num_prompt_tokens >= steps) {
        fprintf(stderr, "generate: 提醒——提示词占 %d 个 token 而步数只有 %d，"
                        "这次不会生成任何新 token（想生成请调大 -n）\n",
                num_prompt_tokens, steps);
    }

    long start = 0;   /* 只在第一次迭代之后才初始化 */
    int  next  = 0;
    int  token = prompt_tokens[0];   /* 用提示词的第一个 token 启动 */
    int  pos   = 0;

    while (pos < steps) {
        /* ① 前向传播：token → 32000 个分数 */
        float *logits = forward(t, token, pos);

        /* ② 推进状态机：还在吃提示词就强制下一个，否则采样 */
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(s, logits);
        }
        pos++;

        /* ③ 数据相关的终止条件：BOS(=1) 分隔序列 */
        if (next == 1) break;

        /* ④ 解码 + 安全打印 */
        char *piece = decode(tk, token, next);
        safe_printf(piece);
        fflush(stdout);          /* ★ 流式输出必须 fflush，否则终端看不到逐字生成 */
        token = next;

        /* ⑤ 计时器在这里初始化：第一次迭代往往慢得多（缺页中断） */
        if (start == 0) start = time_in_ms();
    }
    printf("\n");

    /* ⑥ 报告 tok/s（pos-1 因为计时器在第一次迭代后才起跑） */
    st->steps_done    = pos;
    st->prompt_tokens = num_prompt_tokens;
    st->out_tokens    = pos - num_prompt_tokens;
    st->tok_per_s     = 0.0;
    if (pos > 1) {
        long end = time_in_ms();
        double dt = (double)(end - start);
        if (dt > 0.0) {
            st->tok_per_s = (pos - 1) / dt * 1000.0;
            fprintf(stderr, "achieved tok/s: %f\n", st->tok_per_s);
        }
    }
    free(prompt_tokens);
}

/* ---------------------------------------------------------------------------
 * 作用：与模型轮流对话，用 Llama 2 Chat 的 [INST] 模板渲染提示
 * 输入：t / tk / s / cli_user_prompt（命令行给的，可以是 NULL）/ cli_system_prompt /
 *       steps
 * 输出：无（结果写进 RunStats）
 *
 *  【★ Llama 2 Chat 的提示模板】
 *      无 system prompt：  [INST] 用户说的话 [/INST]
 *      有 system prompt：  [INST] <<SYS>>
 *                                 系统提示
 *                          <</SYS>>
 *
 *                          用户说的话 [/INST]
 *      ★ 这些尖括号和换行是**训练时就固定**的格式，
 *        改一个空格效果就会明显下降 —— 提示模板不是"随便拼的字符串"，
 *        它是训练数据的一部分。
 *        （也因此，这个 chat 模式只对 Llama 2 Chat 这类**做过指令微调**的模型
 *         有意义；拿 stories15M 这种只做过预训练的模型来聊天，
 *         它只会像接话一样往下续写。）
 *
 *  【轮次是怎么切换的】
 *      模型每生成一个 token，如果采到 EOS(=2)，就把 user_turn 置 1，
 *      下一轮开始读用户的下一句话。pos 是**全局**递增的，
 *      不会在轮次之间归零 —— 也就是说多轮对话时模型能看到全部历史。
 *
 *  【★ 一个必须知道的安全隐患】
 *      system_prompt[512] / user_prompt[512] / rendered_prompt[1152]
 *      是**栈上固定数组**。所以下面两处拷贝一律用 strncpy + 手动补 '\0'，
 *      渲染模板一律用 snprintf(..., sizeof(buf), ...) ——
 *      -y 传一个超过 500 字符的字符串就会踩坏栈。
 *      ★ 这里必须显式写出来：不是"以前有人用 strcpy 也没出事"，
 *        而是"缓冲区有上限，所以每个写入都要带上这个上限"。
 * ------------------------------------------------------------------------- */
static void chat(Transformer *t, Tokenizer *tk, Sampler *s,
                 const char *cli_user_prompt, const char *cli_system_prompt,
                 int steps, RunStats *st)
{
    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int  num_prompt_tokens = 0;
    int *prompt_tokens = (int *)malloc((size_t)(steps + 8) * sizeof(int));
    if (prompt_tokens == NULL) {
        fprintf(stderr, "chat: 内存不足\n");
        exit(EXIT_FAILURE);
    }
    int user_idx = 0;

    int user_turn = 1;   /* 1 = 该用户说话了；0 = 该模型说话了 */
    int next = 0, token = 0, prev_token = 0;
    int pos  = 0;
    (void)prev_token;       /* 本轮不用它；显式消掉"未使用变量"警告 */

    system_prompt[0] = '\0';
    user_prompt[0]   = '\0';

    while (pos < steps) {

        /* --- 该用户说话了 --- */
        if (user_turn) {
            if (pos == 0) {
                /* pos == 0 时可以顺便收一个 system prompt */
                if (cli_system_prompt == NULL) {
                    read_stdin("Enter system prompt (optional): ",
                               system_prompt, sizeof(system_prompt));
                } else {
                    /* strcpy 不检查长度，见上面的安全提示 */
                    strncpy(system_prompt, cli_system_prompt, sizeof(system_prompt) - 1);
                    system_prompt[sizeof(system_prompt) - 1] = '\0';
                }
            }
            if (pos == 0 && cli_user_prompt != NULL) {
                strncpy(user_prompt, cli_user_prompt, sizeof(user_prompt) - 1);
                user_prompt[sizeof(user_prompt) - 1] = '\0';
            } else {
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }

            /* 渲染成 Llama 2 Chat 的格式 */
            if (pos == 0 && system_prompt[0] != '\0') {
                snprintf(rendered_prompt, sizeof(rendered_prompt),
                         "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]",
                         system_prompt, user_prompt);
            } else {
                snprintf(rendered_prompt, sizeof(rendered_prompt),
                         "[INST] %s [/INST]", user_prompt);
            }
            encode(tk, rendered_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
            user_idx = 0;      /* 复位：这一轮从提示词第 0 个开始喂 */
            user_turn = 0;
            printf("Assistant: ");
            fflush(stdout);
        }

        /* --- 决定下一个喂进模型的 token --- */
        if (user_idx < num_prompt_tokens) {
            token = prompt_tokens[user_idx++];   /* 还在喂提示词 */
        } else {
            token = next;                        /* 提示词喂完了，用上一步采到的 */
        }
        /* EOS(=2) 结束 Assistant 的这一轮 → 交还给用户 */
        if (token == 2) user_turn = 1;

        float *logits = forward(t, token, pos);
        next = sample(s, logits);
        pos++;

        if (user_idx >= num_prompt_tokens && next != 2) {
            /* 只有"模型在说话"的时候才打印 */
            char *piece = decode(tk, token, next);
            safe_printf(piece);
            fflush(stdout);
        }
        if (next == 2) printf("\n");
    }
    printf("\n");

    st->steps_done    = pos;
    st->prompt_tokens = num_prompt_tokens;
    st->out_tokens    = pos - num_prompt_tokens;
    st->tok_per_s     = 0.0;   /* chat 模式人机交互，tok/s 没有意义 */

    free(prompt_tokens);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  第 8 部分 · 命令行接口与结业清单
 *  ---------------------------------------------------------------------------
 *  main 是整个程序的"总装图"：解析参数 → 建模型 → 建分词器 → 建采样器
 *  → 跑 → 回收。资源回收的顺序不能乱。
 *  如果你只读一个函数就读这一个：它把这 3000 行的其余部分全串起来了。
 *  它的最后一段是 print_farewell()：结业感言 + 接下来能做的 5 件事 +
 *  Makefile 收束（真的会去敲一次 make help）。
 *  ========================================================================*/

/* ---------------------------------------------------------------------------
 * 作用：打印用法并 exit
 * 输入/输出：无
 * 注意：这是"友好的失败"。参数写错时程序不应该崩在某个空指针上，
 *       而应该立刻告诉用户正确的用法。
 * ------------------------------------------------------------------------- */
static void usage(FILE *out)
{
    fprintf(out, "用法：  day14 <checkpoint> [选项]\n");
    fprintf(out, "示例：  day14 data/stories15M.bin -z data/tokenizer.bin -n 100 -i \"Once upon a time\"\n\n");
    fprintf(out, "基础参数（加载 / 采样 / 生成）：\n");
    fprintf(out, "  -t <float>  温度 temperature，[0,+inf)，默认 1.0。0 = 贪心（会复读）\n");
    fprintf(out, "  -p <float>  top-p 核采样阈值 [0,1]，默认 0.9。0 或 1 = 关闭\n");
    fprintf(out, "  -s <int>    随机种子，默认用 time(NULL)\n");
    fprintf(out, "  -n <int>    生成步数，默认 256。0 或 > seq_len 时取 seq_len\n");
    fprintf(out, "  -i <string> 输入提示词\n");
    fprintf(out, "  -z <string> 分词器路径，默认 data/tokenizer.bin\n");
    fprintf(out, "  -m <string> 模式：generate | chat，默认 generate\n");
    fprintf(out, "  -y <string> chat 模式下的 system prompt（可选）\n");
    fprintf(out, "\nDay 14 教学开关（额外新增，用来「看见」程序内部）：\n");
    fprintf(out, "  -d <0..3>   ★改造点3★ 调试详细度：0=关 1=关键节点 2=每层 3=每层每头\n");
    fprintf(out, "                       打印 embedding / 每层注意力权重与熵 / 残差 / top-10 logits\n");
    fprintf(out, "  -l <int>    ★改造点1★ top-k 采样：只保留概率最大的 k 个候选，0 = 关闭\n");
    fprintf(out, "  -w          ★改造点2★ 打印所有权重张量的 元素数/字节数/mean/std/min/max\n");
    fprintf(out, "  -r <0|1>    ★残差实验★ 残差连接开关，默认 1。-r 0 关掉后输出退化成复读机（证明残差不可或缺）\n");
    fprintf(out, "  -u <int>    ★改造点4★ 覆盖 n_kv_heads，强制触发 GQA 路径（> n_heads 会被拒绝）\n");
    fprintf(out, "  -T          分词器自检（等价 --selftest），跑 5 条已知答案的用例\n");
    fprintf(out, "  -h          显示本帮助\n");
    fprintf(out, "\nOpenMP：编译时加 -fopenmp，运行前用 OMP_NUM_THREADS=n 指定线程数\n");
    fprintf(out, "  例：  OMP_NUM_THREADS=4 ./day14 data/stories15M.bin -n 100 -i \"Once upon a time\"\n");
}

/* ---------------------------------------------------------------------------
 * 作用：把一条 shell 命令的真实输出逐行打出来（每行前面缩进 indent 个空格）
 * 输入：cmd = 一条命令；indent = 缩进列数
 * 输出：命令的 stdout + stderr（所以命令串里都要带 2>&1）；返回 pclose 的等待状态
 *
 * ★ 为什么这里要真的执行一次 make？
 *   Day 1 讲过：gcc 是翻译官，Make 是替他调度的人。
 *   14 天里你敲的每一条 `make dayNN` 都是这个人在替你干活，
 *   但你从来没看过它的"简历"。结业这天把它叫出来念一遍。
 * ------------------------------------------------------------------------- */
static int print_shell_output(const char *cmd, int indent)
{
    /* ★ 2>&1 不能省：make 的诊断信息走 stderr，不合并的话你一条都看不到。 */
    FILE *pipe_fp = popen(cmd, "r");
    if (pipe_fp == NULL) {
        printf("      ★ popen 失败，这条命令没能执行：%s\n", cmd);
        return -1;
    }
    char line[1024];
    while (fgets(line, (int)sizeof line, pipe_fp) != NULL) {
        for (int i = 0; i < indent; i++) {
            putchar(' ');
        }
        fputs(line, stdout);
    }
    /* pclose 返回的是"等待状态"：退出码被左移 8 位塞在高 8 位里。
     * 读法是"非 0 = 失败"，想知道确切退出码得再 >> 8。 */
    return pclose(pipe_fp);
}

/* ---------------------------------------------------------------------------
 * 作用：结业感言 + 接下来能做的 5 件事 + Makefile 收束
 * 输入/输出：无
 *
 * ★ 为什么一定要放在结业清单**之后**？
 *   结业清单回答的是"程序跑通了吗"——那是过去 14 天的账。
 *   这一页回答的是"然后呢"——是往前看的路。
 *   顺序不能反：先对账，再展望；人也是这么收心的。
 *
 * ★ 为什么最后还要真的跑一次 `make help`？
 *   因为这 14 天里你其实一天也没离开过这个 Makefile。
 *   `make dayNN`、`make perf`、`make threads`、`make story`，
 *   每一条都是它在替你敲 gcc。今天把它叫出来，让你亲眼认一遍。
 * ------------------------------------------------------------------------- */
static void print_farewell(void)
{
    printf("\n");
    printf("┌──────────────────────────────────────────────────────────┐\n");
    printf("│  ★ 结业感言                                             │\n");
    printf("│                                                         │\n");
    printf("│  从 Day 1 的第一个 int main(void)，                     │\n");
    printf("│  到今天这个能读懂英文、预测下一个词、                   │\n");
    printf("│  并把预测一个字一个字打出来的程序 ——                    │\n");
    printf("│  全部是你这 14 天一行一行敲出来的。                     │\n");
    printf("└──────────────────────────────────────────────────────────┘\n");

    /* ---------------------------------------------------------------
     *  接下来你能做的 5 件事
     *  每一条都必须"具体到今天晚上就能动手"，
     *  否则"你可以继续努力"这种话等于没说。
     * ------------------------------------------------------------- */
    printf("\n");
    printf("========================================================\n");
    printf(" 接下来你能做的 5 件事（按难度排序，都已经不需要别人带）\n");
    printf("========================================================\n");

    printf("\n  [1] 换一个更大的模型 —— 一个字的代码都不用改\n");
    printf("      现在你跑的是 ./bin/day14_inference data/stories15M.bin -z data/tokenizer.bin\n");
    printf("      把**第一个位置参数**换成别的模型路径就行，分词器照旧。\n");
    printf("      先换小的练手（几十 M 参数量级最合适），盯住这两行输出：\n");
    printf("          dim / n_layers / seq_len 变了 → 前面每一层的形状全跟着变\n");
    printf("          [5/5] 生成 的 tok/s 变了      → 算力需求变了\n");
    printf("      ★ 动手前先算一笔账：参数量 × 4 字节 + 激活缓冲区，\n");
    printf("        这就是你机器必须腾出来的内存。free -h 看一下再开跑。\n");
    printf("      ★ 换到 n_kv_heads < n_heads 的模型时，你之前用 -u 硬改的那个实验\n");
    printf("        才第一次**真的**生效（权重文件里的排布本来就是对的）。\n");

    printf("\n  [2] 改一种采样策略 —— top-k 已经有了，缺的是另外两种\n");
    printf("      你已经实现的：温度 T（-t）、核采样 top-p（-p）、top-k（-l）。\n");
    printf("      还能加的，按难度从低到高：\n");
    printf("        · 循环惩罚 repetition penalty\n");
    printf("          在第 6 部分 sample() 里，采样前扫一遍已出现过的 token，\n");
    printf("          把它们的 logit 减去一个系数（典型 1.1），再走原来的流程。\n");
    printf("          新开关就照 -l 的样子加：'-R <float>'，一个 atof 加一个 case。\n");
    printf("        · 束搜索 beam search\n");
    printf("          把生成()里那个\"只留 1 条\"的循环改成\"留 K 条\"：\n");
    printf("          每步对 K 条各跑一次 forward，堆起来排序再砍回 K 条。\n");
    printf("          ★ 注意：这是本课程第一次必须同时持有 K 份 KV cache，\n");
    printf("            state 的尺寸要跟着乘 K —— 想清楚内存从哪来。\n");
    printf("      验证办法不用变：同一个 -s 种子，比对两次输出。\n");

    printf("\n  [3] 把它写成一个库 —— 让别人 import 而不是自己编译\n");
    printf("      现在这个程序是**一个 main**，别人想用只能把它整个跑一遍。\n");
    printf("      拆法（每一步都已经能独立编译了）：\n");
    printf("        load   <- build_transformer + build_tokenizer 合并成一个句柄\n");
    printf("        step   <- forward + sample，返回下一个 token\n");
    printf("        reset  <- 把 KV cache 指针归零、清空已生成序列\n");
    printf("      然后：main() 里所有 exit(EXIT_FAILURE) 改成 return 错误码，\n");
    printf("      8 个分区各出一对 .h / .c，Makefile 加一条 `make lib` 产出 .a。\n");
    printf("      ★ 这就是 Day 1 那个 Makefile 第一次真正为你工作：\n");
    printf("        一条 bin/%%: days/%%.c 的模式规则，管 14 个文件；\n");
    printf("        换成 .o 再加一条 %%.o: %%.c，14 个文件的编译就一起管了。\n");

    printf("\n  [4] 去读一个 7B 的模型 —— 只是数字变大，代码一个字都不改\n");
    printf("      7B 是什么？参数量 70 亿，权重文件 70 亿 × 4 字节 ≈ 13GB。\n");
    printf("      你要改的东西：一个都没有。\n");
    printf("        · dim 从 288 变成几千        → Config 是从文件里读出来的\n");
    printf("        · n_layers 从 6 变成 32     → 前向传播本来就是循环 n_layers 次\n");
    printf("        · seq_len 变成 4096          → KV cache 按 seq_len 现算大小\n");
    printf("        · n_kv_heads 小于 n_heads    → kv_mul 自动 > 1，GQA 走起来\n");
    printf("      ★ 这就是 Day 5 那 28 字节文件头的价值：\n");
    printf("        模型的所有尺寸都写在文件里，程序没有一处硬编码。\n");
    printf("        唯一的门槛是内存 —— 13GB 权重 + KV cache，起步就要 16GB 机器。\n");
    printf("        没有就先用第 [1] 条从小的往上爬，代码是同一份。\n");

    printf("\n  [5] 从头训练一个自己的模型 —— 需要 PyTorch，但反向传播你已经懂了\n");
    printf("      你现在只有**前向**。训练就是：前向算 loss → 反向算梯度 → 更新权重。\n");
    printf("      而反向传播的每一步，你都已经能推出来了：\n");
    printf("        · 矩阵乘法的梯度 = 转置乘另一侧（Day 7 的形状推导直接用）\n");
    printf("        · RMSNorm / softmax / SiLU 的局部导数（Day 10 都手算过）\n");
    printf("        · 注意力里的 softmax 后向 = (g - softmax·g) / T（Day 11 那张图）\n");
    printf("      训练循环本身你会写：文本 → 分词 → 分批 → 前向 → loss → 反向 → SGD。\n");
    printf("      ★ 前向用 C 写、后向用 PyTorch 写，是最省事的组合：\n");
    printf("        .bin 文件 C 读得懂，PyTorch 也读得懂，两边用同一个文件。\n");
    printf("\n");
    printf("  ★ 每一条你现在都有能力做。缺的不是知识，是练手的勇气。\n");

    /* ---------------------------------------------------------------
     *  Makefile 收束：这 14 天你一直在用，但可能从没打开看过它
     * ------------------------------------------------------------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Makefile 收束 —— 这 14 天它一直在替你敲 gcc\n");
    printf("========================================================\n");
    printf("\n");
    printf("      make help       列出所有目标\n");
    printf("      make dayNN      编译并运行某一天\n");
    printf("      make all        编译全部 14 天\n");
    printf("      make perf       编译优化等级性能矩阵\n");
    printf("      make threads    线程加速比实测\n");
    printf("      make story      生成小故事\n");
    printf("      make clean      清理\n");
    printf("\n");
    printf("      ★ 它的全部秘密就是 Day 1 讲的三行：\n");
    printf("          目标: 依赖\n");
    printf("          \t命令（Tab 缩进）\n");
    printf("        加上一个它自己比时间戳的习惯，和一句 .PHONY。\n");
    printf("        你今天手敲的那条 gcc 命令，它替你敲了整整 14 天。\n");
    printf("\n");

    /* 真的跑一次 make help：上面那张表是"抄在纸上的简历"，
     * 下面这一段是它当场念出来的自我介绍。 */
    FILE *probe = fopen("Makefile", "r");
    if (probe == NULL) {
        printf("      （你现在不在课程根目录，make 找不到 Makefile，念不了简历。\n");
        printf("        cd 回 LLM.C/ 再敲 `make help` 就能看到。）\n");
    } else {
        fclose(probe);
        printf("      下面是它当场念的自我介绍（`make help` 的真实输出）：\n");
        printf("\n");
        if (print_shell_output("make help 2>&1", 6) != 0) {
            printf("      ★ make help 跑失败了，去根目录手敲一次看看报什么。\n");
        }
    }
    printf("\n");
}

/* ---------------------------------------------------------------------------
 * 作用：命令行入口
 * 输入：argc / argv
 * 输出：int 退出码（0 = 成功）
 *
 *  【手写 argparse 的三个坑】
 *   ① **有值开关和无值开关必须分开处理**。
 *      本程序里 -w / -T / -h 后面不跟值，如果无脑地"每次吃掉两个 argv"，
 *      -w 就会把下一个参数当成它的值。
 *      所以改成：每个参数自己决定要不要吃掉 argv[i+1]。
 *   ② 每个有值开关必须检查"后面还有没有值"。写成 atof(NULL) 是段错误。
 *   ③ 参数值非法时要**回退到默认值**而不是崩掉：
 *      temperature < 0 → 0；topp 越界 → 0.9；steps < 0 → 0（随后取 seq_len）。
 *      一个交互程序永远不该因为用户手滑打错一个数字就段错误退出。
 *
 *  【argv[1] 为什么特殊】
 *      模型路径是**位置参数**，而 -h 之类的却是**选项**。
 *      两者混在同一串里，只能靠"长什么样"（首字符是不是 '-'）来判断。
 *      这就是 argparse 里"位置参数 vs 可选参数"的判定顺序。
 * ------------------------------------------------------------------------- */
int main(int argc, char *argv[])
{
    /* ---- 默认参数 ---- */
    char *checkpoint_path = NULL;
    const char *tokenizer_path = "data/tokenizer.bin";
    float temperature     = 1.0f;   /* 0.0 = 贪心确定；1.0 = 原始分布，别调高 */
    float topp            = 0.9f;   /* 核采样。1.0 = 关。0.9 好用但稍慢 */
    int   steps           = 256;    /* 生成步数 */
    const char *prompt    = NULL;   /* 提示词 */
    unsigned long long rng_seed = 0ull;  /* 0 = 用 time(NULL) */
    const char *mode      = "generate";
    const char *system_prompt = NULL;

    /* ★ argv[1] 是"必填的位置参数"（模型路径），但在认它之前要先问一句：
     *   `./day14 -h` 的 argv[1] 是 "-h"，如果直接当模型路径，
     *   程序会老老实实去 open("-h") 然后报「无法打开模型文件：-h」，
     *   用户完全想不到自己只是想看帮助。
     *   所以：**只在 argv[1] 不是开关时**才把它当 checkpoint_path。
     *   这和 argparse 里"位置参数 vs 可选参数"的判定顺序是同一个道理。 */
    if (argc >= 2 && argv[1][0] != '-') {
        checkpoint_path = argv[1];
    } else if (argc >= 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        usage(stdout);
        return 0;      /* ★ 想看帮助是"成功"，退出码 0 —— 讲义 §七.7 承诺过这一点 */
    } else {
        fprintf(stderr, "缺少模型文件参数。用法：day14 <checkpoint> [选项]\n");
        fprintf(stderr, "只想看用法可以直接运行：day14 -h\n\n");
        usage(stderr);
        return EXIT_FAILURE;
    }

    /* ---- 解析命令行 ---- */
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];

        /* --- 无值开关：不吃下一个参数 --- */
        if (strcmp(a, "-T") == 0 || strcmp(a, "--selftest") == 0) {
            g_opts.selftest = 1; continue;
        }
        if (strcmp(a, "-w") == 0) {
            g_opts.wstats = 1; continue;
        }
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(stdout); return 0;
        }

        /* --- 有值开关：必须恰好是 -x 一个字母，且后面要有值 --- */
        if (a[0] != '-') { fprintf(stderr, "参数必须以 - 开头：%s\n\n", a); usage(stderr); return EXIT_FAILURE; }
        if (a[1] == '\0' || a[2] != '\0') {
            fprintf(stderr, "无法识别的选项：%s（只支持 -x 一个字母）\n\n", a);
            usage(stderr); return EXIT_FAILURE;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "选项 %s 后面缺少参数值\n\n", a);
            usage(stderr); return EXIT_FAILURE;
        }
        const char *v = argv[i + 1];

        switch (a[1]) {
            case 't': temperature    = (float)atof(v);              break;
            case 'p': topp           = (float)atof(v);              break;
            case 's': rng_seed       = (unsigned long long)atoll(v); break;
            case 'n': steps          = atoi(v);                     break;
            case 'i': prompt         = v;                           break;
            case 'z': tokenizer_path = v;                           break;
            case 'm': mode           = v;                           break;
            case 'y': system_prompt  = v;                           break;
            /* ★ Day 14 新增的 5 个开关。字母选择理由见讲义：
             *   -l 而不是 -k（原计划用 k，但 k 容易和"k 个候选"混淆，
             *   而且 -t/-p 已经占了温度/核，-l 留给"Limit"更整齐）；
             *   -d 留给"Debug 详细度"；-w 留给"Weights 统计"。 */
            case 'd': g_opts.debug = atoi(v);                      break;
            case 'l': g_opts.topk  = (int)(atof(v) + 0.5f);       break;
            case 'r': g_opts.residual = atoi(v);                   break;
            case 'u': g_opts.n_kv_override = atoi(v);              break;
            default:
                fprintf(stderr, "未知选项：%s\n\n", a);
                usage(stderr); return EXIT_FAILURE;
        }
        i++;   /* ★ 吃掉这个选项的值，for 的 i++ 会再前进一格 */
    }

    /* ---- 参数校验与覆盖：非法值一律拉回默认值，绝不崩掉 ---- */
    /* ★ rng_seed <= 0 → 用时间当种子。因为 xorshift 的全零状态是死点。 */
    if (rng_seed == 0ull) rng_seed = (unsigned long long)time(NULL);
    if (temperature < 0.0f) temperature = 0.0f;
    if (topp < 0.0f || topp > 1.0f) topp = 0.9f;
    if (steps < 0) steps = 0;
    if (g_opts.debug < 0) g_opts.debug = 0;
    if (g_opts.debug > 3) g_opts.debug = 3;
    if (g_opts.residual != 0) g_opts.residual = 1;   /* 只有 0 是"关"，其余一律"开" */

    /* ---- 只跑分词器自检：不需要模型也能跑（vocab_size 缺省 32000）---- */
    if (g_opts.selftest) {
        Tokenizer tk;
        int vs = 32000;
        if (build_tokenizer(&tk, tokenizer_path, vs) != 0) {
            fprintf(stderr, "自检无法进行：分词器加载失败\n");
            return EXIT_FAILURE;
        }
        int pass = self_test_tokenizer(&tk);
        free_tokenizer(&tk);
        return (pass > 0) ? 0 : EXIT_FAILURE;
    }

    /* ================= 数据流三段式开始 ================= */

    /* --- ① build_transformer：打开 60MB 模型，建好 12 个权重指针 --- */
    Transformer transformer;
    transformer.fd  = -1;
    transformer.data = NULL;
    transformer.state = NULL;
    transformer.file_size = 0;
    build_transformer(&transformer, checkpoint_path);

    /* ★★ Day 14 结业改造点 4：GQA 实验 ★★
     * 把 Config 里的 n_kv_heads 强行改小，kv_mul = n_heads/n_kv_heads 就 > 1，
     * 于是 forward 里的 `(h / kv_mul)` 头映射和 RoPE 的
     * `i < kv_dim ? 2 : 1` 分支都会被触发。
     *
     * ⚠️ 必须讲清楚的**实验局限**（不然你会以为自己改错了）：
     *   权重文件里的 wk/wv 是按**原来的** n_kv_heads=6 排布的，
     *   你事后把 Config 改成 2 并不会重新排布文件。
     *   于是：
     *     · 第 0 层读到的是 wk 的前 dim×96 个数 = 正确的"前 2 个 KV 头"
     *     · 第 1~5 层因为 l*dim*kv_dim 偏移变小，会读到"上一层的数据"
     *   所以输出会变成**乱码**。这完全符合预期：
     *   这个实验验证的是"代码路径能不能跑通、数值会不会 NaN/段错误"，
     *   而**不是**"能不能得到一个好模型"。
     *   想让 GQA 真正生效，必须重新导出权重（export.py 里改 n_kv_heads）。
     *
     * ★ 为什么这样改不会崩？kv_dim 变**小**了：
     *   key_cache 已按旧的 kv_dim=288 分配（更大），用它装更小的 kv_dim=96
     *   一定装得下；wk 的最大访问下标 5×288×96 + 288×96 = 165,888
     *   小于 wk 的总长 497,664，也在界内。所以两个方向都不会越界。 */
    if (g_opts.n_kv_override > 0) {
        if (g_opts.n_kv_override > transformer.config.n_heads) {
            fprintf(stderr, "-u %d 大于 n_heads=%d，无效（KV 头不能比 Q 头多）\n",
                    g_opts.n_kv_override, transformer.config.n_heads);
        } else {
            fprintf(stderr, "\n[GQA 实验] n_kv_heads: %d → %d，kv_dim: %d → %d，kv_mul: %d → %d\n",
                    transformer.config.n_kv_heads, g_opts.n_kv_override,
                    transformer.config.dim,
                    (transformer.config.dim * g_opts.n_kv_override) / transformer.config.n_heads,
                    transformer.config.n_heads / transformer.config.n_kv_heads,
                    transformer.config.n_heads / g_opts.n_kv_override);
            fprintf(stderr, "[GQA 实验] ★ 权重文件未重排布：第 1~5 层会读到上一层的 KV 权重，\n");
            fprintf(stderr, "[GQA 实验]   所以输出必然是语无伦次的乱码（实测：夹杂外文与乱字节），\n");
            fprintf(stderr, "[GQA 实验]   但**不会 NaN、不会段错误** —— 这正是本实验要验证的。\n");
            transformer.config.n_kv_heads = g_opts.n_kv_override;
        }
    }
    if (!g_opts.residual) {
        fprintf(stderr, "\n[残差实验] 已关闭全部 %d 处残差连接（-r 0）\n",
                2 * transformer.config.n_layers);
        fprintf(stderr, "[残差实验] ★ 6 层算出来的信息被全部丢弃，x 恒等于第一个 token 的嵌入，\n");
        fprintf(stderr, "[残差实验]   所以 logits 恒定 → 输出必然退化成**复读机**（这是正确行为）\n");
    }

    /* ★ 步骤数保护：steps == 0 或超过 seq_len 时，取 seq_len。
     *   超过 seq_len 会在 forward 里把 KV cache 写越界（段错误）。 */
    if (steps == 0 || steps > transformer.config.seq_len) {
        steps = transformer.config.seq_len;
    }

    /* --- ② build_tokenizer：读 32000 条词表（变长记录，只能 fread）--- */
    Tokenizer tokenizer;
    if (build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size) != 0) {
        free_transformer(&transformer);
        return EXIT_FAILURE;
    }

    /* --- ③ build_sampler：把采样策略打包 --- */
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);
    /* ★ topk 直接写字段（不在 build_sampler 的参数里），理由见第 6 部分 */
    sampler.topk = g_opts.topk;
    if (sampler.topk < 0 || sampler.topk >= transformer.config.vocab_size) sampler.topk = 0;

    fprintf(stderr, "[Day 14] 模型 %s | vocab=%d | T=%.2f | top-p=%.2f | top-k=%d | 残差=%s | seed=%llu\n",
            checkpoint_path, transformer.config.vocab_size, (double)temperature,
            (double)topp, sampler.topk, g_opts.residual ? "开" : "关", rng_seed);
#ifdef _OPENMP
    fprintf(stderr, "[Day 14] OpenMP 已启用，线程数 = %d（用 OMP_NUM_THREADS 环境变量控制）\n",
            omp_get_max_threads());
#else
    fprintf(stderr, "[Day 14] 未启用 OpenMP（重编译时加 -fopenmp 可开多线程）\n");
#endif
    if (g_opts.wstats) print_weight_stats(&transformer);

    /* ================= 数据流三段式的最后一段：跑起来 ================= */
    RunStats st;
    st.steps_done = 0; st.prompt_tokens = 0; st.out_tokens = 0; st.tok_per_s = 0.0;

    if (strcmp(mode, "generate") == 0) {
        generate(&transformer, &tokenizer, &sampler, prompt, steps, &st);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps, &st);
    } else {
        fprintf(stderr, "未知模式：%s\n", mode);
        usage(stderr);
        free_sampler(&sampler);
        free_tokenizer(&tokenizer);
        free_transformer(&transformer);
        return EXIT_FAILURE;
    }

    /* ================= 资源回收（顺序不能乱）=================
     *  ★ 为什么是这个顺序？
     *    ① free_sampler   —— sampler 不引用任何别的资源，先拆最"独立"的
     *    ② free_tokenizer —— 32000 次 free 最慢，放在中间
     *    ③ free_transformer —— munmap 58MB + close(fd) + 释放激活缓冲区
     *    其实三者互不依赖（见上面的数据流图），任何顺序都正确。
     *    但**逆序**释放符合"后建先拆"的直觉，也方便日后加依赖时不出错。 */
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);

    /* ---- 结业清单 ---- */
    const Config *p = NULL;
    /* Transformer 已被 free_transformer 释放，这里用局部副本打印，避免用悬垂指针 */
    p = &transformer.config;   /* Transformer 是栈变量，free 只动了 data/fd/state，
                                 * config 是 POD 值，仍然有效 */
    {
        long long L   = (long long)p->n_layers;
        int head_size = p->dim / p->n_heads;
        int kv_dim    = (p->dim * p->n_kv_heads) / p->n_heads;
        long long legacy = 2LL * p->seq_len * head_size / 2;
        /* 参数量：把 memory_map_weights 的 12 次 ptr += 逐条抄一遍，
         * 保证"打印的参数量"和"实际映射的参数量"来自同一套算式。 */
        long long params =
              (long long)p->vocab_size * p->dim          /* token_embedding_table */
            + L * p->dim                                   /* rms_att_weight       */
            + L * p->dim * p->n_heads * head_size          /* wq                   */
            + L * p->dim * p->n_kv_heads * head_size       /* wk                   */
            + L * p->dim * p->n_kv_heads * head_size       /* wv                   */
            + L * p->n_heads * head_size * p->dim          /* wo                   */
            + L * p->dim                                   /* rms_ffn_weight       */
            + L * p->dim * p->hidden_dim                   /* w1                   */
            + L * p->hidden_dim * p->dim                   /* w2                   */
            + L * p->dim * p->hidden_dim                   /* w3                   */
            + p->dim;                                      /* rms_final_weight     */
        /* matmul 次数：每层 7 次（wq/wk/wv/wo/w1/w3/w2），层外 1 次 wcls */
        long long matmuls = L * 7 + 1;
        /* MACs（乘加次数）：每层 4 个 dim×dim + 3 个 dim×hidden，一次 dim×vocab */
        long long macs = L * (4LL * p->dim * p->dim + 3LL * p->dim * p->hidden_dim)
                       + (long long)p->dim * p->vocab_size;

        printf("\n");
        printf("========================================================\n");
        printf(" ★★★ 结业清单 · Day 14 Complete ★★★\n");
        printf("========================================================\n");
        printf("  [1/5] 模型加载      ✓  mmap %lld 字节，12 个权重指针已就位\n", transformer.file_size);
        printf("  [2/5] 分词器        ✓  词表 %d 条，最长词元 %u 字节\n",
               p->vocab_size, tokenizer.max_token_length);
        printf("  [3/5] 前向传播      ✓  %lld 层 × (7 次 matmul + RoPE + 注意力) + 1 次分类\n", L);
        printf("  [4/5] 采样          ✓  T=%.2f top-p=%.2f top-k=%d seed=%llu\n",
               (double)temperature, (double)topp, sampler.topk, rng_seed);
        printf("  [5/5] 生成          ✓  推进 %ld 步 = 提示词 %d + 生成 %d\n",
               st.steps_done, st.prompt_tokens, st.out_tokens);
        printf("--------------------------------------------------------\n");
        printf("  参数量（有效）      %lld 个 float = %lld 字节 (%.1f MB)\n",
               params, params * 4, (double)params * 4.0 / 1048576.0);
        printf("  文件内 float 总数  %lld（= 有效参数 %lld + 废弃 RoPE 遗留区 %lld）\n",
               params + legacy, params, legacy);
        printf("  每次 forward        %lld 次 matmul，约 %.2f MFLOPs\n",
               matmuls, (double)(macs * 2) / 1e6);
        printf("  KV cache 大小       %lld 字节 = %d 层 × %d 位 × %d 维 × 4 字节 × 2\n",
               (long long)2 * L * p->seq_len * kv_dim * 4, p->n_layers, p->seq_len, kv_dim);
        printf("  性能                %.1f tok/s（%d 线程）\n", st.tok_per_s,
#ifdef _OPENMP
               omp_get_max_threads()
#else
               1
#endif
               );
        printf("========================================================\n");
        printf("  下一步：换更大的模型 / 换更好的采样 / 把它写成一个库\n");
        printf("========================================================\n");
    }

    /* ---- 结业清单之后：结业感言 + 接下来能做的 5 件事 + Makefile 收束 ----
     * ★ 顺序不能反：先对账（前 14 天的账），再展望（往后看的路）。
     * 这一段只往 stdout 写东西，不碰 forward、不碰任何已有逻辑。 */
    print_farewell();

    return 0;
}

/* ============================================================================
 *  ★★★ 结业感言：这份程序是你自己造出来的 ★★★
 *  ---------------------------------------------------------------------------
 *  再回到上面那张数据流图，把一天一天对上去：
 *
 *      mmap / 指针游标    ← 你自己写过一个 60MB 的加载器
 *      BPE / 二分查找    ← 你自己定义过一张 32000 条的词表和它的合并顺序
 *      RMSNorm / SwiGLU   ← 你自己推导过为什么必须有它
 *      RoPE              ← 你自己画过 24 条频率怎么随维度衰减
 *      多头 / GQA / KV   ← 你自己验证过"缓存和不缓存结果完全一样，只是快"
 *      forward 的 13 步  ← 你自己在白板上画过那张顺序图
 *      采样 / 温度 / top-p← 你自己演示过复读机是怎么来的、又是怎么被救回来的
 *      手写 argparse      ← 你自己踩过"无值开关吃掉下一个参数"的坑
 *
 *  ★★ 这 14 天里最值钱的不是那个 15M 的模型，
 *    而是你对下面这句话的确认：
 *
 *      「大模型没有魔法。它是一个文件、一个循环、和几千万次乘加。」
 *
 *    今天这个程序能跑通，说明这句话你已经不用背了 ——
 *    你能在任意一行代码上指出它在解决什么问题、为什么必须这么写。
 *
 *  ★★ 结业清单打完之后，请记住一句话：
 *
 *      这个程序，从第一个字节到最后一个字节，
 *      都是这 14 天里你一行一行敲出来的。
 *      它能读懂英文、预测下一个词、并且把预测写出来。
 *
 *  ★ 接下来你可以（按难度排序，都已经不需要别人带你了）。
 *    ★ 这 5 条和程序里 print_farewell() 打印出来的那 5 条是**同一份**，
 *      两边必须一致：学员在终端上看到的是运行时那一版，这段注释是它的讲义版。
 *      ① 换一个更大的模型文件：格式完全一样，改第一个位置参数和路径就行；
 *         7B 只要内存装得下（≈13GB 权重）就能跑，你会亲眼看到
 *         n_kv_heads < n_heads 时 GQA 真正生效、kv_mul > 1
 *      ② 改一种采样策略（循环惩罚 repetition penalty、或者束搜索 beam search），
 *         插进第 6 部分 sample() 就行；top-k 已经用 -l 给你打过样
 *      ③ 把它写成一个库：暴露 load / step / reset 三个接口，
 *         8 个分区变成 8 个 .h/.c，去掉 main 里的 exit()，让函数返回错误码
 *      ④ 去读 7B：只是 dim / seq_len 变大、文件变成 13GB，
 *         **代码一行都不用改** —— 因为所有尺寸都写在文件里，程序没有硬编码
 *      ⑤ 从头训练一个自己的模型：需要 PyTorch，但前向传播的每一步你都已经懂了，
 *         缺的只是反向传播那几个局部导数
 *
 *  ★★ 还有一件你可能没意识到的事：这 14 天里你**一次也没手敲过完整的构建命令**。
 *    每一次 `make dayNN`、`make perf`、`make threads`、`make story`，
 *    都是 Day 1 教你的那个 Makefile 在替你敲 gcc。
 *    它的全部秘密仍然是那三行 —— 目标: 依赖 / (Tab 缩进) 命令 —— 外加
 *    "比时间戳"这个习惯和一句 .PHONY。结业这天，程序会把它叫出来当场念一遍。
 *
 *    每一条你现在都有能力做。缺的不是知识，是练手的勇气。
 *  ========================================================================*/
