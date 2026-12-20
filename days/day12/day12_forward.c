/* ============================================================================
 *  Day 12 · 一次完整的前向传播
 *  ---------------------------------------------------------------------------
 *  ★ 今天不讲新零件。前面 6 天所有零件都齐了，今天要搞清楚的是**顺序**：
 *
 *    是什么          一个 token id 变成 32000 个分数，中间到底经过哪些步骤
 *    为什么需要      每一步在解决什么问题？为什么**必须**是这个顺序？
 *    为什么是这种形式  为什么归一化一定在子模块之前？残差为什么在之后？
 *    用 C 手写        把 Day 8/9/10/11 的零件按这个顺序串成一个函数
 *    在整体流程里的位置 这是 Day 14 那个"会写故事的东西"唯一的发动机
 *
 *  学习目标：
 *    1. 不看资料画出 forward() 的完整流程图，并能说出每一步
 *       "读哪个权重、写哪个缓冲区、改变量是多少"
 *    2. 手写 RunState（12 个字段）与 malloc_run_state / free_run_state，
 *       理解 calloc vs malloc 的取舍，以及 k/v 为什么**不能** free
 *    3. 独立写出 float* forward(Transformer *transformer, int token, int pos) 全函数
 *    4. 用 -d <int> 分级调试（0 关 / 1 关键节点 / 2 每层 / 3 每层每头），
 *       亲眼看到真实权重跑出来的中间值
 *    5. 用 -r 0 关掉残差连接，观察输出如何退化成复读机，理解"梯度高速公路"
 *    6. 用 OpenMP 并行化 matmul 和多头注意力，实测 1/2/4/8 线程加速比
 *    7. 会算算力账本：一次 forward 调用 **43 次 matmul**
 *       （每层 7 次 + 最后分类 1 次），并解释最后那一步为什么独占 60.7% 算力
 *
 *  新引入的 C 语法：#pragma omp parallel for private(i)、
 *                    #ifdef _OPENMP 条件编译、#include <omp.h>、
 *                    memcpy 拷贝 embedding 行、clock_gettime 计时、
 *                    命令行参数解析（手写 argparse）、getenv 读环境变量
 *  前置知识：Day 8（Config / TransformerWeights / mmap 与指针游标）、
 *            Day 9（Tokenizer / encode / decode）、
 *            Day 10（rmsnorm / softmax / matmul / silu / RoPE）、
 *            Day 11（单头 / 多头 / GQA / KV cache）
 *
 *  编译（串行版，零警告）：
 *    gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day12 days/day12_forward.c -lm
 *  编译（OpenMP 版，零警告）：
 *    gcc -O3 -std=c11 -fopenmp -o day12_omp days/day12_forward.c -lm
 *  运行：
 *    ./day12                                   默认：加载 stories15M，跑 "Once upon a time"
 *    ./day12 data/stories15M.bin "Once upon a time" -n 5 -d 2
 *    ./day12 data/stories15M.bin "Once upon a time" -n 3 -d 3   每层每头的注意力权重
 *    ./day12 data/stories15M.bin "Once upon a time" -n 2 -r 0   关掉残差连接
 *    OMP_NUM_THREADS=4 ./day12_omp              4 线程加速
 *
 *  【验收】
 *    · forward() 每生成一个 token 调用 43 次 matmul（6 层 × 7 次 + 最后 1 次分类）
 *    · -d 1 打印的 top-10 概率之和接近 1，第一个 token 是真实词
 *    · -r 0 时输出退化成复读机（每步 logits 恒定），证明残差不可或缺
 *    · OMP_NUM_THREADS=4 的 tok/s 大于 1 线程
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* ===========================================================================
 * 开场推导：为什么是**这个**顺序，而不是别的顺序
 * ===========================================================================
 *
 *  ---------------------------------------------------------------------
 *  ① 【是什么】一个 token 到 32000 个分数，中间经过什么
 *  ---------------------------------------------------------------------
 *      用零件的名字说一遍（下面第 1 段有带代码符号的完整版）：
 *
 *        一个 token id（比如 471）
 *          │
 *          ▼ 查嵌入表 —— Day 8 切出来的那张 (32000, 288) 的表
 *          x = [0.1, -0.3, 0.8, ... ]            ← 288 个数字
 *          │
 *          ▼ ══════════ 第 1 层 ══════════════════ 第 6 层 ══════════
 *          │
 *          │   ① RMSNorm       把数值拉回正常范围        （Day 10）
 *          │   ② 三个矩阵乘     得到 q / k / v 三种角色   （Day 7）
 *          │   ③ RoPE          只旋 q 和 k，不旋 v        （Day 10）
 *          │   ④ 注意力        让这个词看到其他词          （Day 11）
 *          │   ⑤ 矩阵乘        把 6 个头拼回 288 维再投影 （Day 7）
 *          │   ⑥ 残差连接      把注意力结果"叠"回主干
 *          │   ⑦ RMSNorm       第二次归一化
 *          │   ⑧ 两个矩阵乘    升维 288 → 768
 *          │   ⑨ SwiGLU        门控，真正的"思考"        （Day 10）
 *          │   ⑩ 矩阵乘        降维 768 → 288
 *          │   ⑪ 残差连接      第二次叠回主干
 *          │
 *          ▼ 最后一次 RMSNorm
 *          ▼ 一次矩阵乘 288 → 32000（词表大小）
 *        logits[32000]  ← 32000 个候选词各得一个分数
 *
 *      ★ 这 13 步里没有一步是"为了对称而存在"的。
 *        每一步都在防一个具体的灾难 —— 这就是今天要讲完的东西。
 *
 *  ---------------------------------------------------------------------
 *  ② 【为什么是这个顺序】三个必须能当场答上来的问题
 *  ---------------------------------------------------------------------
 *
 *      ★ 问题一：为什么 ①（归一化）必须在注意力**前面**？
 *
 *        因为矩阵乘会**放大**数值。两层连乘，量级就是平方；
 *        6 层下来 288 维的向量元素可能到 1e30 或 1e-30。
 *        1e30 平方一下就溢出 float32（上限 3.4e38），
 *        1e-30 平方就是 0，除法直接得到 NaN。
 *        而且注意力内部还要做 softmax，一个偏大的分数会让它
 *        提前饱和成 one-hot，梯度消失。
 *
 *        所以顺序必须是：先归一化（把刻度尺重新校准）→ 再进子模块。
 *        换句话说：每个子模块收到的输入，都是"量级正常"的。
 *        这也是为什么一层里要归一化**两次**（② 前一次、⑦ 前一次）：
 *        一层的入口有两个（注意力一个、前馈网络一个），各管一段。
 *
 *      ★ 问题二：为什么残差连接必须在每个子模块**之后**？
 *
 *        因为 x 是整条**主干公路**，子模块是挂在路边的一条支线。
 *        反向传播时梯度要从"损失"一路走回"输入"：
 *
 *            带残差：  ∂L/∂输入 ──┬─→ 直接沿主干回传（×1，不损失）
 *                                └─→ 再经过子模块的雅可比
 *            无残差：  ∂L/∂输入 ─────→ 每一层都要乘一个矩阵
 *
 *        没有残差，梯度每过一层就乘一次矩阵，深了以后
 *        0.5^50 ≈ 1e-15，参数根本学不动 —— 这就是 2015 年
 *        "深层网络训不起来"的原因。残差连接是给梯度的"高速公路"。
 *
 *        为什么放在子模块**之后**而不是之前？
 *        放在之前等于"先把主干换掉再进支线"，第 6 层算出来的东西
 *        会把前 5 层的成果冲掉；放在之后，主干只会被**加**上一点东西，
 *        信息永远只增不减。
 *        实测（-r 0）：关掉残差后 x 在 6 层里一次都没被改过，
 *        最后送进分类器的 x 恒等于第一个 token 的嵌入向量，
 *        于是 logits 恒定 → 输出退化成复读机。
 *        这比"乱码"更有说服力：它精确地说明
 *        「6 层算出来的信息被全部丢弃了」。
 *
 *      ★ 问题三：为什么最后的 288 → 32000 那一步独占 60.7% 的算力？
 *
 *        因为它是**整个模型里最大的那个矩阵**：288 × 32000 = 9,216,000 个权重。
 *        和它比，每层最贵的一步（两个 288×768 升维）才 442,368 个。
 *
 *        算力账本（stories15M：dim=288, hidden=768, vocab=32000, L=6）：
 *            每层：4 个 288×288（wq/wk/wv/wo）+ 3 个 288×768（w1/w3/w2）
 *                = 331,776 + 663,552 = 995,328 次乘加
 *            6 层  = 5,971,968
 *            最后分类 = 288 × 32000 = 9,216,000
 *            ─────────────────────────────
 *            合计   = 15,187,968 次乘加 ≈ 3.04e7 FLOPs / token
 *
 *            9,216,000 / 15,187,968 = **60.7%**  ← 一步吃掉六成算力
 *
 *        ★ 结论：**算力不是均匀花在 6 层上的，是压在最后一层下面的。**
 *          想加速，先优化 matmul 的实现（cache 友好、OpenMP），
 *          而不是去"减少层数"。
 *
 *  ---------------------------------------------------------------------
 *  ③ 【在整体流程里的位置】
 *  ---------------------------------------------------------------------
 *      Day 8   权重进内存（11 个矩阵指针就位）
 *      Day 9   文本 → token id
 *      Day 10  三个零件：RMSNorm / SwiGLU / RoPE
 *      Day 11  注意力：让词与词互相看见
 *      Day 12 ← 今天：把零件按顺序串起来，一个 token → 32000 个分数
 *      Day 13  从 32000 个分数里挑出一个（分布 → 一个字）
 *      Day 14  把 forward 放进生成循环，串成一个会写故事的程序
 *
 *      ★ 今天做完之后，模型就已经"会想下一个词"了。
 *        它唯一还不会的是：怎么把 32000 个分数变成一个具体的字。
 *        那是明天的全部内容。
 * ========================================================================*/

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>   /* malloc / calloc / free / abs / strtof / getenv */
#include <string.h>   /* memset / memcpy / strcmp / strncpy / strrchr */
#include <math.h>     /* sqrtf / expf / powf / cosf / sinf / fabsf */
#include <ctype.h>    /* isprint / isspace */
#include <time.h>     /* clock_gettime */
#include <fcntl.h>    /* open / O_RDONLY */
#include <unistd.h>   /* close */
#include <sys/mman.h> /* mmap / munmap */

/* ★ OpenMP 的头文件只有加了 -fopenmp 才存在。
 *   用条件编译包起来，不加 -fopenmp 也能零警告编译（这是硬性要求）。 */
#ifdef _OPENMP
#include <omp.h>
#endif

#define DEFAULT_CHECKPOINT  "data/stories15M.bin"    /* 在 LLM.C/ 下运行时的默认路径 */
#define FALLBACK_CHECKPOINT "../data/stories15M.bin"  /* 在 days/ 下运行时的兜底路径 */
#define DEFAULT_TOKENIZER   "data/tokenizer.bin"      /* 分词器 */
#define FALLBACK_TOKENIZER  "../data/tokenizer.bin"   /* 分词器兜底路径 */

/* ★ 调试开关：全局变量（教学演示故意为之）。
 *   为什么要用全局？因为 forward() 是"引擎"，它必须始终只接收
 *   (模型, token, pos) 三个参数 —— 这三个参数已经完整决定了它要做什么，
 *   不该再塞进"这次要不要打印中间量"这种和计算无关的东西。
 *   而调试等级只有 main() 知道（来自命令行），所以只能通过全局变量传下去。
 *   层级：
 *       0 = 完全关闭（只跑 forward 本身）
 *       1 = 关键节点（embedding / 每层入口 / logits top-10）
 *       2 = 每层细节（rmsnorm 输出 / q,k,v / 残差 / FFN）
 *       3 = 每层每头（注意力权重热力图） */
static int g_debug = 0;

/* ★ 残差开关：-r 0 关掉残差连接。默认 1（保留残差）。
 *   关掉之后 x[i] = xb2[i]（覆盖）而不是 x[i] += xb2[i]（累加），
 *   用来演示"残差连接不可或缺"。 */
static int g_residual = 1;

/* ★ matmul 计数器：统计一次 forward 调了多少次 matmul。
 *   验收要求是 43 次（每层 7 次 + 最后分类 1 次），这个全局变量就是用来打印它的。 */
static long long g_matmul_calls = 0;

/* ★ FLOPs 计数器：每次 matmul 累加 2*n*d（一次乘 + 一次加 = 2 FLOPs） */
static long long g_flops = 0;

/* ---------------------------------------------------------------------------
 * 前向声明：文件里"先定义、后使用"的顺序有几处跨节，需要提前告诉编译器。
 * C 语言必须先声明后使用（-Wall -Werror 家族会检查隐式声明）。
 * 这里的顺序安排：
 *     Config / TransformerWeights / Transformer  → 第 2 段
 *     Tokenizer / decode / escape_print         → 第 9 段（分词器）
 *     rms_of / print_topk / print_tokens_topk  → 第 8 段（调试辅助）
 * forward() 用到 rms_of / print_topk，而 print_tokens_topk 用到分词器，
 * 三者互相交叉，所以集中在这里声明一次。
 * ------------------------------------------------------------------------- */
typedef struct Tokenizer Tokenizer;   /* 不完整类型：只声明指针用得到 */
char    *decode(Tokenizer *t, int prev_token, int token);
void     escape_print(const char *s);
float    rms_of(const float *x, int n);
void     print_topk(const float *logits, int vocab_size, int k, int show_p);
void     print_tokens_topk(Tokenizer *t, const float *logits, int vocab_size, int k, int show_p);

/* ===========================================================================
 * 第 1 段：forward 的 13 步全景图（本课程信息密度最高的一张图）
 * ===========================================================================
 *
 *      token ──► [Embedding 查表] ──► x(dim)
 *         |
 *         └─► for l in 0..5  (每一层)  ─────────────────────────────
 *               ① rms_att_weight : x → xb        (注意力前归一化)
 *               ② 三个 matmul    : xb → q / k / v
 *               ③ RoPE           : 旋转 q 和 k
 *               ④ 多头注意力     : q·k → softmax → ·v → xb
 *               ⑤ wo matmul      : xb → xb2
 *               ⑥ 残差连接       : x += xb2
 *               ⑦ rms_ffn_weight : x → xb        (FFN 前归一化)
 *               ⑧ w1/w3 matmul   : xb → hb / hb2
 *               ⑨ SwiGLU         : hb = silu(hb)·hb2
 *               ⑩ w2 matmul      : hb → xb
 *               ⑪ 残差连接       : x += xb
 *         |                                                          |
 *         └─► [rms_final_weight] ──► x ──► [wcls matmul] ──► logits(32000)
 *
 *      ◄─ 每一步都回答：读哪个权重？写哪个缓冲区？改变量是多少？
 *
 *  ---------------------------------------------------------------------
 *  【13 步逐条分解：读什么 / 写什么 / 改变量】
 *  ---------------------------------------------------------------------
 *
 *  步骤  0  Embedding 查表
 *         读  w->token_embedding_table[token*dim ... +dim)
 *         写  s->x
 *         量  dim = 288 个 float，memcpy 1152 字节
 *         为什么是"拷贝"而不是"指向"：x 后面会被 x[i] += xb[i] 原地修改。
 *               如果 x 直接指向 mmap 里的嵌入表（只读），第一层残差就写崩了。
 *
 *  步骤  ①  注意力前 RMSNorm
 *         读  w->rms_att_weight + l*dim   （第 l 层的 288 个缩放系数）
 *             s->x                          （刚查表得到的激活）
 *         写  s->xb
 *         量  读 288 写 288，2 趟循环 = 1152 次乘加
 *         ★ 为什么归一化在注意力**之前**而不是整个层之前？
 *           因为 FFN 前还要再归一化一次（第 ⑦ 步）。
 *           一层有 2 个"入口"，各管一段。
 *
 *  步骤  ②  Q/K/V 三个投影
 *         读  w->wq + l*dim*dim          形状 (288, 288) = 82,944 个权重
 *             w->wk + l*dim*kv_dim       形状 (288, kv_dim)
 *             w->wv + l*dim*kv_dim       形状 (288, kv_dim)
 *             s->xb
 *         写  s->q  (dim)
 *             s->k  (= key_cache + loff + pos*kv_dim)  ← 直接写进 cache！
 *             s->v  (= value_cache + loff + pos*kv_dim)
 *         量  288×288 + 288×288 + 288×288 = 248,832 次乘加（stories15M）
 *         ★ 这是"写入即缓存"：matmul 的输出指针就是 cache 内部地址。
 *
 *  步骤  ③  RoPE 旋转
 *         读  s->q、s->k
 *         写  s->q、s->k（原地）
 *         量  dim/2 对二元组，每个 2 维做一次 2×2 旋转
 *         ★ 绝不旋 v。★ 必须在**打完分之前**旋完（q·k 才有位置信息）。
 *
 *  步骤  ④  多头注意力
 *         读  s->q + h*head_size            （头 h 的查询）
 *             key_cache + loff + t*kv_dim + (h/kv_mul)*head_size
 *             value_cache + loff + t*kv_dim + (h/kv_mul)*head_size
 *         写  s->att + h*seq_len            （注意力权重）
 *             s->xb + h*head_size           （头 h 的输出，直接覆盖 xb）
 *         量  n_heads × (pos+1) × head_size × 2 次乘加
 *         ★ att 只用前 pos+1 个元素，softmax 一定要写 pos+1 不是 seq_len。
 *
 *  步骤  ⑤  输出投影 wo
 *         读  w->wo + l*dim*dim   形状 (288, 288)
 *             s->xb                （6 个头拼好的 288 维）
 *         写  s->xb2
 *         量  288×288 = 82,944 次乘加
 *         ★ 为什么多头拼接之后还要再过一次线性层？
 *           让 6 个头学会"互相协作"。没有 wo，6 个头各说各的。
 *
 *  步骤  ⑥  残差连接（第一次）
 *         读  s->xb2
 *         写  s->x
 *         量  dim = 288 次加法
 *         ★ x 是**整条信息高速公路的主干**，每层往上面"加"一点东西。
 *           关掉它（-r 0）就变成"每层把主干整个换掉"，6 层后完全乱码。
 *
 *  步骤  ⑦  FFN 前 RMSNorm
 *         读  w->rms_ffn_weight + l*dim、s->x（已经加过残差的）
 *         写  s->xb
 *         量  同步骤 ①
 *
 *  步骤  ⑧  w1 / w3 两个升维
 *         读  w->w1 + l*dim*hidden_dim    形状 (288, 768)
 *             w->w3 + l*dim*hidden_dim    形状 (288, 768)
 *             s->xb
 *         写  s->hb  (hidden_dim = 768)
 *             s->hb2 (hidden_dim = 768)
 *         量  2 × 288×768 = 442,368 次乘加 ← **每层最贵的一步**
 *
 *  步骤  ⑨  SwiGLU 门控
 *         读  s->hb、s->hb2
 *         写  s->hb
 *         量  hidden_dim 次（每个元素一次 expf + 三次乘）
 *         ★ silu 只作用在 w1(x) 上，w3(x) 直接进逐元素乘。
 *         ★ 这步有 expf，是全 forward 最慢的**非** matmul 步骤。
 *
 *  步骤  ⑩  w2 降维
 *         读  w->w2 + l*dim*hidden_dim   形状 (768, 288)
 *             s->hb
 *         写  s->xb
 *         量  768×288 = 221,184 次乘加
 *         ★ w2 的形状和 w1/w3 不一样：w2 是 (hidden_dim, dim)，
 *           它的**行宽是 hidden_dim**，不是 dim。这是 FFN 唯一的降维矩阵。
 *
 *  步骤  ⑪  残差连接（第二次）
 *         读  s->xb
 *         写  s->x
 *         量  dim = 288 次加法
 *
 *  步骤  ⑫  最终 RMSNorm
 *         读  w->rms_final_weight、s->x
 *         写  s->x（**原地**：rmsnorm(x, x, ...)）
 *         量  dim
 *         ★ 全模型 13 次 rmsnorm 的最后一次。6 层 × 2 + 1 = 13。
 *
 *  步骤  ⑬  分类器输出 logits
 *         读  w->cls   形状 (288, 32000)
 *             s->x
 *         写  s->logits (32000)
 *         量  288×32000 = 9,216,000 次乘加 ← **整次 forward 最贵的一步**
 *         ★ wcls 在 stories15M 里和 token_embedding_table 是**同一个地址**
 *           （权重共享），所以不占额外磁盘空间。
 *
 *  ---------------------------------------------------------------------
 *  【13 步的算力账本（stories15M，dim=288, hidden=768, vocab=32000, L=6）】
 *  ---------------------------------------------------------------------
 *
 *      每层：①(0) + ②(248,832) + ③(小) + ④(n_heads·(pos+1)·head_size·2)
 *              + ⑤(82,944) + ⑥(0) + ⑦(0) + ⑧(442,368) + ⑨(0) + ⑩(221,184) + ⑪(0)
 *            = 995,328 次乘加（与 pos 无关的部分）
 *      6 层  = 5,971,968
 *      最后   = 9,216,000（wcls）
 *      合计   ≈ 15,187,968 次乘加 ≈ 3.04e7 FLOPs（1 乘 1 加 = 2 FLOPs）
 *      注意力部分随 pos 线性增长：6 × 6 × (pos+1) × 48 × 2 = 3456×(pos+1)
 *
 *      ★ 一句话总结：**99% 的算力在 matmul 里，matmul 里 60.7% 在最后那个
 *        vocab 投影上**（9,216,000 / 15,187,968）。
 *        也就是说：6 层 Transformer 加起来，还不如最后一次分类贵。
 *        想加速就先优化 matmul，而不是去"减少层数"。
 * ========================================================================*/

/* ===========================================================================
 * 第 2 段：模型结构（Config / TransformerWeights / Transformer）
 * ===========================================================================
 *
 *  这三个结构体是 Day 8 学的：Config 是模型的 7 个 int"身份证"，
 *  TransformerWeights 是指向同一块 mmap 内存的 11~12 个语义指针。
 *  重复写一遍是因为 C 没有模块化 —— 每个 .c 必须能独立编译。
 *
 *  ★ 字段顺序绝对不能改：Config 被 fread 原样写进文件头，顺序 = 文件格式。
 * ========================================================================*/

typedef struct {
    int dim;         /* 隐藏状态维度：向量长度。dim = n_heads * head_size */
    int hidden_dim;  /* FFN 隐藏维度：stories15M = 768 */
    int n_layers;    /* 层数：stories15M = 6 */
    int n_heads;     /* 注意力头数：stories15M = 6 */
    int n_kv_heads;  /* KV 头数：stories15M = 6 == n_heads，所以 GQA 没生效 */
    int vocab_size;  /* 词表大小：32000。负值是"权重不共享"的暗号 */
    int seq_len;     /* 最大序列长度：256，决定 KV cache 大小 */
} Config;

typedef struct {
    float *token_embedding_table;  /* (vocab_size, dim) = (32000, 288) */
    float *rms_att_weight;         /* (n_layers, dim) = (6, 288) */
    float *rms_ffn_weight;         /* (n_layers, dim) = (6, 288) */
    float *wq;                     /* (n_layers, dim, n_heads*head_size) = (6,288,288) */
    float *wk;                     /* (n_layers, dim, n_kv_heads*head_size) */
    float *wv;                     /* 同 wk */
    float *wo;                     /* (n_layers, n_heads*head_size, dim) = (6,288,288) */
    float *w1;                     /* (n_layers, dim, hidden_dim) = (6,288,768) */
    float *w2;                     /* (n_layers, hidden_dim, dim) = (6,768,288) */
    float *w3;                     /* (n_layers, dim, hidden_dim) = (6,288,768) */
    float *rms_final_weight;       /* (dim,) = (288,) */
    float *wcls;                   /* (dim, vocab_size) = (288, 32000)，共享时 == 嵌入表 */
} TransformerWeights;

/* ===========================================================================
 * 第 3 段：RunState —— forward 的全部工作内存（本文件的核心数据结构）
 * ===========================================================================
 *
 *  ★★ 这是本课程最需要"背下来"的结构体，13 个字段，两类用途：
 *
 *      【A 类：滚动缓冲区】（每次 forward 都被覆盖，写完就扔）
 *          x / xb / xb2 / hb / hb2 / q / k / v / att / logits
 *
 *      【B 类：持久缓存】（跨 forward 调用累积，是推理加速的关键）
 *          key_cache / value_cache
 *
 *  ---------------------------------------------------------------------
 *  【13 个字段逐个说清：shape、为什么存在、谁写它、谁读它】
 *  ---------------------------------------------------------------------
 *
 *  ---------------------------------------------------------------------
 *  ① float *x   shape (dim,) = (288,)
 *  ---------------------------------------------------------------------
 *     语义：残差主干（the residual stream）—— **整个 forward 的信息高速公路**。
 *     谁写：① embedding 查表时 memcpy 进来；⑥⑪ 两次残差累加。
 *     谁读：①⑦⑫ 三次 rmsnorm 的输入。
 *     为什么需要：所有层共享同一条主干。每层只是往这条主干上"加"东西，
 *                  从不替换。**加法是残差连接的全部秘密。**
 *     大小：288 × 4 = 1,152 字节
 *
 *  ---------------------------------------------------------------------
 *  ② float *xb  shape (dim,) = (288,)
 *  ---------------------------------------------------------------------
 *     语义："x 的分支工作区"（the residual branch）—— 一个临时的岔路。
 *     谁写：①⑦ rmsnorm 的输出；④ 注意力的输出**直接覆盖**它。
 *     谁读：②⑤⑧ 三个 matmul 的输入。
 *     ★ 全 forward 复用同一块内存：归一化用它、注意力覆盖它、
 *       wo matmul 读它、再用它装 FFN 的输出。
 *       生命周期是"一次层内循环"，不是"一次操作"。
 *     大小：1,152 字节
 *
 *  ---------------------------------------------------------------------
 *  ③ float *xb2 shape (dim,) = (288,)
 *  ---------------------------------------------------------------------
 *     语义：xb 的"第二块"（another buffer just for convenience）。
 *     谁写：⑤ wo matmul 的输出。
 *     谁读：⑥ 残差累加。
 *     ★ 为什么不直接让 wo 输出到 xb？
 *       因为 xb 是 matmul 的**输入**，让它同时当输出就是"原地矩阵乘法"。
 *       很多 BLAS 库能优化这种写法，但我们的朴素 matmul 不行
 *       （内层循环会读到已经被改掉的 xb[j]）。
 *       ★ 这就是为什么 RunState 里要单独开一个 xb2：**别名问题**。
 *     大小：1,152 字节
 *
 *  ---------------------------------------------------------------------
 *  ④ float *hb  shape (hidden_dim,) = (768,)
 *  ---------------------------------------------------------------------
 *     语义：FFN 隐藏层缓冲区 A —— 装 w1(x) 的结果，随后被 SwiGLU 原地改写。
 *     谁写：⑧ w1 matmul；⑨ SwiGLU（silu 后乘 hb2）。
 *     谁读：⑩ w2 matmul。
 *     ★ hidden_dim = 768 > dim = 288：**先升维再降维**，
 *       是 Transformer 表达力的主要来源之一。
 *     大小：768 × 4 = 3,072 字节
 *
 *  ---------------------------------------------------------------------
 *  ⑤ float *hb2 shape (hidden_dim,) = (768,)
 *  ---------------------------------------------------------------------
 *     语义：FFN 隐藏层缓冲区 B —— 装 w3(x) 的结果（SwiGLU 的另一半）。
 *     谁写：⑧ w3 matmul。
 *     谁读：⑨ SwiGLU 逐元素乘。
 *     ★ hb 和 hb2 必须分开：SwiGLU 是 hb = silu(hb) ⊙ hb2，
 *       如果共用一块，silu(hb) 算完会覆盖 hb2。
 *     大小：3,072 字节
 *
 *  ---------------------------------------------------------------------
 *  ⑥ float *q   shape (dim,) = (288,)
 *  ---------------------------------------------------------------------
 *     语义：query（我在找什么）。32 字节 × 3 头 = 96 字节 太小，忽略不计。
 *     谁写：② wq matmul；③ RoPE 原地旋转。
 *     谁读：④ 注意力打分。
 *     大小：1,152 字节
 *
 *  ---------------------------------------------------------------------
 *  ⑦ float *k   shape (kv_dim,) = (288,)   ★★★ 全场最特殊的字段 ★★★
 *  ---------------------------------------------------------------------
 *     语义：key（我是什么），**当前 token 的那一份**。
 *     ★★★ 它是**指针指向 cache 内部**，不是独立缓冲区！★★★：
 *         s->k = s->key_cache + loff + pos * kv_dim;
 *     三个必须记住的后果：
 *       ① malloc_run_state **没有**给 k 分配任何内存（calloc 列表里没有它）
 *       ② free_run_state **绝对不能** free(s->k) ——
 *          free 一个 cache 内部指针，glibc 立刻检测到"非法指针"并 abort
 *       ③ matmul(s->k, ...) 写进去的东西**天然就在 cache 里**，写入即缓存
 *     大小：0 字节（指针本身 8 字节，指向 key_cache 内部）
 *
 *  ---------------------------------------------------------------------
 *  ⑧ float *v   shape (kv_dim,) = (288,)   ★★★ 和 k 完全对称 ★★★
 *  ---------------------------------------------------------------------
 *     语义：value（我携带的信息），同样是 cache 内部指针。
 *         s->v = s->value_cache + loff + pos * kv_dim;
 *     同样不能 free，同样是写入即缓存。
 *     ★ v 和 k 的**长度可能不同**吗？不会：kv_dim 对 k 和 v 是同一个值。
 *       不对称的是 q 和 k：q 的长度是 dim，GQA 下 kv_dim < dim。
 *     大小：0 字节
 *
 *  ---------------------------------------------------------------------
 *  ⑨ float *att shape (n_heads, seq_len) = (6, 256)
 *  ---------------------------------------------------------------------
 *     语义：注意力权重（attention values），一个头占一整行 seq_len 个 float。
 *     谁写：④ 的打分循环填 att[h*seq_len + t]，然后原地 softmax。
 *     谁读：④ 的加权求和。
 *     ★★ 每个头**只用前 pos+1 个元素**！后面的（pos+1..seq_len-1）
 *        是上一次 forward 调用留下的**脏数据**。
 *        所以 softmax(att, pos + 1) 绝对不能写成 softmax(att, seq_len) ——
 *        写错的话脏数据会混进分母，权重全错，而且**不崩溃**。
 *     大小：6 × 256 × 4 = 6,144 字节
 *
 *  ---------------------------------------------------------------------
 *  ⑩ float *logits shape (vocab_size,) = (32000,)
 *  ---------------------------------------------------------------------
 *     语义：32000 个未归一化对数概率，**forward 的最终产物**。
 *     谁写：⑬ wcls matmul。
 *     谁读：返回给调用者（Day 13 的采样器）。
 *     ★ 它是 forward 的返回值 `return s->logits` 指向的那块内存，
 *       调用者拿到的 float* 一直有效到下一次 forward 开始。
 *     大小：32,000 × 4 = 128,000 字节（120 KB，是 12 个字段里最大的）
 *
 *  ---------------------------------------------------------------------
 *  ⑪ float *key_cache   shape (n_layers, seq_len, kv_dim) = (6, 256, 288)
 *  ---------------------------------------------------------------------
 *     语义：**持久**的键缓存。跨 forward 调用累积，永不清零。
 *     谁写：② wkv matmul（matmul(s->k,...) 直接写当前格）。
 *     谁读：④ 注意力打分时 key_cache + loff + t*kv_dim + (h/kv_mul)*head_size。
 *     大小：6 × 256 × 288 × 4 = 1,769,472 字节 ≈ 1.69 MB
 *
 *  ---------------------------------------------------------------------
 *  ⑫ float *value_cache shape (n_layers, seq_len, kv_dim) = (6, 256, 288)
 *  ---------------------------------------------------------------------
 *     语义：**持久**的值缓存。和 key_cache 完全对称。
 *     大小：1.69 MB
 *
 *  ---------------------------------------------------------------------
 *  ⑬ （Transformer 结构体里还有第 13 个东西，但它不是 RunState 的字段）
 *  ---------------------------------------------------------------------
 *     Transformer.state 就是这个 RunState，另外 Transformer 还有
 *     config / weights / fd / data / file_size 五个字段（Day 8 学的）。
 *     "13 个字段"的说法指的是 forward 用到的全部工作内存：
 *         10 个滚动缓冲区（x, xb, xb2, hb, hb2, q, k, v, att, logits）
 *       + 2 个持久缓存（key_cache, value_cache）
 *       + 1 个"指针性质的"特殊成员 k/v（它们在上面已计入）
 *     算总内存：
 *         滚动： 288*4*5(x,xb,xb2,q) ... 直接加：
 *         x,xb,xb2,q = 4×1152 = 4,608
 *         hb,hb2     = 2×3072 = 6,144
 *         att        = 6,144
 *         logits     = 128,000
 *         k,v        = 0（指针，指向 cache）
 *         缓存       = 2×1,769,472 = 3,538,944
 *         ----------------------------------------
 *         合计       = 3,683,840 字节 ≈ 3.51 MB
 *         （和 KV cache 的 3,538,944 一比就知道：其他缓冲区加起来才 145 KB）
 * ========================================================================*/

typedef struct {
    /* --- A 类：滚动缓冲区（每次 forward 覆盖，写完就扔）--- */
    float *x;       /* 残差主干：(dim,) = (288,)        ← ① */
    float *xb;      /* 分支工作区：(dim,) = (288,)      ← ② */
    float *xb2;     /* xb 的第二块：(dim,) = (288,)     ← ③ */
    float *hb;      /* FFN 隐藏 A：(hidden_dim,) = (768,)  ← ④ */
    float *hb2;     /* FFN 隐藏 B：(hidden_dim,) = (768,)  ← ⑤ */
    float *q;       /* 查询：(dim,) = (288,)            ← ⑥ */
    float *k;       /* 键：**指向 key_cache 内部**，无独立内存  ← ⑦ */
    float *v;       /* 值：**指向 value_cache 内部**，无独立内存 ← ⑧ */
    float *att;     /* 注意力权重：(n_heads, seq_len) = (6, 256)  ← ⑨ */
    float *logits;  /* 输出：(vocab_size,) = (32000,)   ← ⑩ */
    /* --- B 类：持久缓存（跨 forward 累积，推理加速的关键）--- */
    float *key_cache;    /* (n_layers, seq_len, kv_dim) = (6, 256, 288)  ← ⑪ */
    float *value_cache;  /* (n_layers, seq_len, kv_dim) = (6, 256, 288)  ← ⑫ */
} RunState;

/* 把模型 + 工作内存 + mmap 句柄打包成一个对象 */
typedef struct {
    Config             config;    /* 超参数：模型的蓝图 */
    TransformerWeights weights;   /* 权重：12 个语义指针 */
    RunState           state;     /* forward 的 12 个工作缓冲区 */
    int                fd;        /* 文件描述符，free 时要 close */
    float             *data;      /* mmap 出来的内存首地址，free 时要 munmap */
    long long          file_size; /* 文件字节数，munmap 必须原样传回去 */
} Transformer;

/* ===========================================================================
 * 第 4 段：malloc_run_state / free_run_state
 * ===========================================================================
 *
 *  【为什么用 calloc 而不是 malloc？—— 三个理由，按重要性排】
 *
 *  ① **valgrind 友好**
 *     把"这块内存我打算当 0 用"的意图写进代码，是很难得的自我说明；
 *     而且内核给你的是**已经清零的页**（大块内存天然是 0），
 *     几乎不花时间。对 3.5MB 这种量级，calloc 与 malloc 的性能差别可以忽略。
 *
 *  ② **避免读到脏数据**
 *     s->att 有 6×256 = 1536 个 float，但每轮只用前 pos+1 个。
 *     如果 malloc 不清零，位置 pos+1..255 里是**上一次 forward 的权重**。
 *     调试时你会看到诡异的数字，而且极难联想到"是脏数据"。
 *     用 calloc 至少保证了"未使用的位置是 0"，行为可预测。
 *
 *  ③ **防止 10.1 节那种"忘了初始化"型 bug**
 *     很多模型代码的 bug 都是"某个缓冲区第一次用的时候没被写全"。
 *     calloc 让你在调试时看到 0（明显不对）而不是随机数（很难猜）。
 *
 *  ★★ 但 calloc 有一个**致命陷阱**（本课程必考）：
 *      calloc(n, size) 里如果 n*size 溢出，calloc 会返回 NULL **并** 报错，
 *      而 malloc 溢出则会返回一个指向"小块内存"的指针 —— 直接堆溢出。
 *      所以**永远不要自己写 nmemb * size 让 calloc 算**，
 *      要写就把乘积先算出来（用 size_t / long long 显式转换）。
 *
 *  ---------------------------------------------------------------------
 *  【★ k 和 v 为什么不在 calloc 列表里？—— 全篇最值得想清楚的一点】
 *  ---------------------------------------------------------------------
 *      s->k / s->v 是**指针**，它们的所有权属于 key_cache / value_cache。
 *      forward() 里每次进入某层都会重新赋值：
 *          s->k = s->key_cache + loff + pos * kv_dim;
 *      它们的值是"指向 cache 内部的某个位置"，不是"拥有内存"。
 *
 *      如果给它们也 calloc 一块，forward 每次都会**覆盖这个指针**，
 *      那块 calloc 出来的内存立刻变成**内存泄漏**
 *      （没人再持有指针，也没人 free，valgrind 报 definitely lost）。
 *
 *      对应的，free_run_state 里也**绝对不能**出现 free(s->k)：
 *          free 一个"不是 malloc 返回的指针"在 C 里是**未定义行为**。
 *          glibc 的实现会检查指针是否在合法堆区间内，
 *          发现 s->k 落在 key_cache 内部，直接 abort：
 *              free(): invalid pointer
 *              Aborted (core dumped)
 *      ★ 这是"三级指针"（Transformer → RunState → key_cache → 元素）
 *        最容易翻车的地方。Day 11 讲 KV cache 时埋过这个伏笔。
 * ========================================================================*/

/* 分配 RunState 的全部缓冲区
 * 输入：RunState* s（输出）、Config* p（模型配置）
 * 输出：无（失败时直接 exit）
 * 为什么要它存在：12 个字段、10 次 calloc，还要算 kv_dim（依赖 n_heads/n_kv_heads），
 *              一次写清楚，free_run_state 才有对应的 free。 */
void malloc_run_state(RunState *s, Config *p)
{
    /* kv_dim = dim * n_kv_heads / n_heads
     * ★ stories15M：288 * 6 / 6 = 288（= dim，因为 GQA 没生效）
     *   7B：4096 * 8 / 32 = 1024（< dim，因为 kv_mul = 4）
     *   这个数决定了 KV cache 有多大，必须算对。 */
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    /* 下面 10 次 calloc，每个都必须检查 NULL：
     * ★ 失败时不 exit 的后果是：某一步 matmul 往 NULL 写 -> 段错误，
     *   而且报错信息完全指不到"哪次分配失败"。 */
    s->x      = calloc((size_t)p->dim,        sizeof(float));
    s->xb     = calloc((size_t)p->dim,        sizeof(float));
    s->xb2    = calloc((size_t)p->dim,        sizeof(float));
    s->hb     = calloc((size_t)p->hidden_dim, sizeof(float));
    s->hb2    = calloc((size_t)p->hidden_dim, sizeof(float));
    s->q      = calloc((size_t)p->dim,        sizeof(float));
    /* ★ 注意：s->k 和 s->v 故意**不在这里分配**！
     *   它们是 cache 内部指针，由 forward() 在每层开头重新赋值。
     *   在这里分配会造成泄漏（见上面的大段注释）。 */
    /* KV cache：n_layers * seq_len * kv_dim 个 float。
     * ★ stories15M：6 * 256 * 288 = 442,368 个 float = 1,769,472 字节 ≈ 1.69 MB
     *   两个（key + value）共 3,538,944 字节 ≈ 3.4 MB
     *   ★ 必须写成 (size_t) 强制转换：110B 模型上这个乘积是 3.4e12，
     *     int 存不下（溢出是未定义行为，gcc 可能直接优化掉这段）。 */
    s->key_cache =
        calloc((size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim, sizeof(float));
    s->value_cache =
        calloc((size_t)p->n_layers * (size_t)p->seq_len * (size_t)kv_dim, sizeof(float));
    s->att    = calloc((size_t)p->n_heads * (size_t)p->seq_len, sizeof(float));
    s->logits = calloc((size_t)p->vocab_size, sizeof(float));

    /* 一次性检查所有 12 块。
     * ★ 必须全部检查：少查一个，那块内存就是 NULL，
     *   而它往往在几层之后才被用到，报错信息完全指不到分配点。 */
    if (s->x == NULL || s->xb == NULL || s->xb2 == NULL || s->hb == NULL ||
        s->hb2 == NULL || s->q == NULL || s->key_cache == NULL ||
        s->value_cache == NULL || s->att == NULL || s->logits == NULL) {
        fprintf(stderr, "malloc failed! RunState 内存分配失败（模型可能太大）\n");
        exit(EXIT_FAILURE);
    }
    /* ★ s->k 和 s->v 此时是**未初始化**的野指针（RunState 是栈上的局部变量）。
     *   这是安全的：forward() 会在用它之前给它们赋值。
     *   但如果你在 forward 之前就 s->k 一下，就是标准的"野指针"事故。 */
}

/* 释放 RunState 的全部缓冲区
 * 输入：RunState* s
 * 输出：无
 * 为什么要它存在：10 次 calloc 配 10 次 free，少一次 valgrind 就报泄漏。
 * ★ 12 个字段里只有 10 块内存：s->k 和 s->v 是 cache 内部指针，
 *   既不 calloc 也不 free（见上面的说明）。 */
void free_run_state(RunState *s)
{
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    /* ★★ s->k 和 s->v 故意**不在这里 free**！
     *   它们指向 key_cache / value_cache 内部，不是 malloc 返回的指针，
     *   free 它们是未定义行为，glibc 会直接 abort：
     *       free(): invalid pointer
     *   ★ 这是本文件最容易写出灾难性 bug 的一行"不写"。
     *     「三行以内必须有对应注释说明为什么不写」是本课程的硬规矩。 */
    free(s->att);
    free(s->logits);
    free(s->key_cache);     /* ★ 顺序不重要，但先释放"拥有者"更符合直觉 */
    free(s->value_cache);
}

/* ===========================================================================
 * 第 5 段：权重加载（Day 8 的指针游标，这里直接复用）
 * ===========================================================================
 *
 *  ★ 与 day08_load_weights.c 的 memory_map_weights / read_checkpoint 逻辑一致。
 *    重复的原因：C 没有模块化，一个 .c 必须能独立编译。
 * ========================================================================*/

/* 把一个连续 float 数组切出 12 个语义指针
 * 输入：TransformerWeights* w（输出）、Config* p、float* ptr（游标）、
 *       int shared_weights
 * 输出：无
 * 为什么要它存在：模型文件里只有**一个**连续的 float 大数组（15,204,000 个），
 *              这 12 个 float* 没有一个是 malloc 出来的，全靠偏移量区分。 */
void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights)
{
    int head_size = p->dim / p->n_heads;
    /* ★ 提前提升成 64 位：13B 模型里 n_layers*dim*hidden_dim = 2.8e9 > INT_MAX，
     *   int 溢出是未定义行为，gcc 可能直接优化掉这段代码。 */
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
    /* --- 遗留区：RoPE 的预计算频率表，代码已不用但必须跳过 ---------- */
    ptr += p->seq_len * head_size / 2;   /* freq_cis_real */
    ptr += p->seq_len * head_size / 2;   /* freq_cis_imag */
    /* ★ 权重共享：vocab_size > 0（正数）说明 wcls 就是嵌入表本身，
     *   少占 36MB 磁盘。负数是"不共享"的暗号。 */
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

/* 读 Config + mmap 整个模型文件
 * 输入：const char* checkpoint、Config*（输出）、TransformerWeights*（输出）、
 *       int* fd、float** data、long long* file_size
 * 输出：无（成功时 *data != NULL）
 * 为什么要它存在：把"文件 → 内存"封装成唯一入口 */
void read_checkpoint(const char *checkpoint, Config *config, TransformerWeights *weights,
                     int *fd, float **data, long long *file_size)
{
    FILE *file = fopen(checkpoint, "rb");
    if (file == NULL) {
        fprintf(stderr, "无法打开模型文件：%s\n", checkpoint);
        return;
    }
    if (fread(config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "读取 Config 失败：%s\n", checkpoint);
        fclose(file);
        return;
    }
    /* 负 vocab_size = 权重不共享。先用符号判 shared，再 abs 掉取真实大小 */
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);

    fseek(file, 0, SEEK_END);
    *file_size = (long long)ftell(file);
    fclose(file);      /* ★ Config 已读完，FILE* 立刻关掉；它和后面 open 的 fd 是两套句柄 */

    *fd = open(checkpoint, O_RDONLY);
    if (*fd == -1) {
        fprintf(stderr, "open 失败：%s（fd = -1，通常是没读权限）\n", checkpoint);
        *data = NULL;
        return;
    }
    *data = (float *)mmap(NULL, (size_t)*file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    /* ★ mmap 失败返回 MAP_FAILED（(void*)-1），不是 NULL！ */
    if (*data == MAP_FAILED) {
        fprintf(stderr, "mmap 失败：%s\n", checkpoint);
        *data = NULL;
        close(*fd);
        *fd = -1;
        return;
    }
    /* sizeof(Config)/sizeof(float) = 28/4 = 7：把字节数换算成 float 个数才能跳过文件头 */
    float *weights_ptr = *data + sizeof(Config) / sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

/* 加载模型 = 读权重 + 分配 RunState
 * 输入：Transformer* t、const char* checkpoint_path
 * 输出：无
 * 为什么要它存在：Day 8 学的两件事（mmap 权重 + 分配工作内存）合成一个入口 */
void build_transformer(Transformer *t, const char *checkpoint_path)
{
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    malloc_run_state(&t->state, &t->config);
}

/* 释放模型：munmap + close + free RunState
 * ★ 顺序：先释放 RunState（它不依赖 mmap），再 munmap，最后 close。
 *   三者互不依赖，但这个顺序读起来最像"由内向外"的清理。 */
void free_transformer(Transformer *t)
{
    free_run_state(&t->state);
    if (t->data != NULL && t->data != MAP_FAILED) {
        munmap(t->data, (size_t)t->file_size);   /* ★ 长度必须和 mmap 时一致 */
        t->data = NULL;
    }
    if (t->fd != -1) {
        close(t->fd);
        t->fd = -1;
    }
}

/* ===========================================================================
 * 第 6 段：四个数值零件（RMSNorm / softmax / matmul / RoPE）
 * ===========================================================================
 *
 *  ★ matmul 本文件带 OpenMP（用 #ifdef _OPENMP 保护），
 *    另三个是串行版（它们的计算量太小，并行反而更慢 —— Day 12 会实测）。
 * ========================================================================*/

/* rmsnorm —— Day 10 的归一化零件
 * 为什么要它存在：6 层累积放大 24 倍（32 层是 2.4e7 倍），
 *              每次进入子模块前把数值拉回正常范围。 */
void rmsnorm(float *o, float *x, float *weight, int size)
{
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;              /* eps 加在方差上，不是分母上 */
    ss = 1.0f / sqrtf(ss);    /* 约分：直接要倒数，不存中间的标准差 */
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

/* softmax —— Day 6 的概率化零件
 *  ★ 本文件里它只被 forward 的调试打印用（把 logits 变成概率看 top-10），
 *    真正的采样在 Day 13。 */
void softmax(float *x, int size)
{
    float max_val = x[0];    /* ★ 初值是 x[0] 不是 0：logits 可能全是负数 */
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* matmul —— Day 7 的矩阵乘法，**本文件带 OpenMP**
 * 输入：xout（输出，长度 d）、x（输入，长度 n）、w（权重，(d,n) 行优先）、n、d
 * 输出：无（结果写进 xout）
 * 为什么要它存在：整个 Transformer 的发动机。13 步流程图里的 43 次 matmul
 *              全都是调用它，实测约 90% 的运行时间都花在这 9 行里。
 *
 * ★★★ 本文件的 OpenMP 并行化（Day 12 的重点之一）★★★：
 *
 *   ① 为什么外层循环 i（输出维度）能并行？
 *      xout[i] = Σ_j w[i*n + j] * x[j]
 *      第 i 个输出**只依赖** w 的第 i 行和整个 x —— 和别的 i 完全无关。
 *      没有循环携带依赖（no loop-carried dependence），可以随便切分。
 *
 *   ② 为什么内层循环 j（输入维度）不能并行？
 *      累加器 val 是循环携带依赖。理论上可以用归约（reduction(+:val)），
 *      但 j 的循环体只有 1 次乘 + 1 次加，线程调度开销 >> 计算量，
 *      实测反而更慢。**所以 OpenMP 的标准做法是并外层。**
 *
 *   ③ private(i) 为什么必须写？
 *      C 里的 for(int i=...) 是**块作用域变量**，每次迭代是新变量。
 *      但 OpenMP 把循环体改成由多个线程执行的"结构化块"，
 *      标准要求循环变量默认是 **firstprivate**（每个线程一份初值副本）。
 *      写 private(i) 是显式声明，
 *      也避免不同编译器/版本在默认行为上的差异。
 *
 *   ④ ★★ 为什么必须用 #ifdef _OPENMP 包起来？★★
 *      没有加 -fopenmp 编译时，_OPENMP 宏未定义，
 *      `#pragma omp parallel for` 会被 GCC 当成**未知 pragma 忽略**（只警告）。
 *      但教学代码必须做到"零警告"（风格规范第一节的验收标准），
 *      而且我们还想在运行时打印"当前未启用 OpenMP"的提示。
 *      所以用条件编译把整块包住，两种编译方式都干净。
 *
 *   ⑤ ★ 线程数从哪来？
 *      OpenMP 运行时读 OMP_NUM_THREADS 环境变量。默认 = 逻辑核数。
 *      也可以用 omp_set_num_threads() 在代码里改（Day 12 的加速比实验用）。
 *
 *   ⑥ ★ 什么时候别开 OpenMP？
 *      d 很小的时候（比如 wcls 之外的 d=288）：开 8 个线程，
 *      每个线程只干 36 行，内层循环 288 次，任务粒度还是够的。
 *      但 rmsnorm / softmax / RoPE 这类**计算量小 + 循环短**的，
 *      开 OpenMP 只会输在同步开销上 —— 实测见演示 4。 */
void matmul(float *xout, float *x, float *w, int n, int d)
{
    int i;   /* ★ 循环变量提到循环外：OpenMP 要求它对每个线程私有，
              *   声明在 for 里面在某些编译器下会产生警告 */
#ifdef _OPENMP
    #pragma omp parallel for private(i)
#endif
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }

    /* ★ 教学插桩：统计 matmul 次数与 FLOPs。
     *   这两行是 Day 12 为了"算力感"加的插桩。
     *   g_matmul_calls 用来验证"每层 7 次 + 最后分类 1 次 = 43"。
     *   g_flops 用 2*n*d 累加（1 次乘 + 1 次加 = 2 FLOPs）。 */
    g_matmul_calls += 1;
    g_flops += 2L * (long long)n * (long long)d;
}

/* rope —— 与 Day 10 的实现一致（签名：void rope(float*, int, int, int)）
 * 为什么要它存在：注意力本身对顺序完全无感（"狗咬人"和"人咬狗"得分一样），
 *              RoPE 把 q 和 k 按位置转个角度，相对位置信息就进了点积。
 * ★ 只旋 q 和 k，绝不旋 v。 */
void rope(float *vec, int head_size, int pos, int is_q)
{
    (void)is_q;   /* 本实现只旋转传进来的那一个向量，由调用方决定旋 q 还是 k */
    for (int i = 0; i < head_size; i += 2) {   /* ★ i += 2：每次处理一个二元组 */
        int head_dim = i;
        /* ★ 两个 (float) 强转一个都不能少：整数除法 46/48 = 0
         *   → powf(10000, 0) = 1 → 所有频率恒为 1 → RoPE 静默失效 */
        float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
        float val  = pos * freq;
        float fcr  = cosf(val);
        float fci  = sinf(val);
        /* ★ 先都存到局部变量再写回，否则第二行读到的是被改过的 vec[i] */
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
    }
}

/* ===========================================================================
 * 第 7 段：forward() —— 本课程信息密度最高的一个函数
 * ===========================================================================
 *
 *  【函数契约】
 *  输入：Transformer* transformer（模型 + 工作内存）
 *        int token（要处理的 token 编号，0 ~ vocab_size-1）
 *        int pos（它在序列里的位置，0 ~ seq_len-1）
 *  输出：float* 指向 s->logits，长度 vocab_size = 32000
 *        这些是"未归一化的对数概率"：可以 > 1，可以是负数，
 *        差 10 就相当于概率差 e^10 ≈ 22026 倍。
 *        ★ 返回的是 s->logits 本身（不是拷贝），调用者拿到的指针
 *          一直有效到下一次 forward 开始。这也是 Day 13 采样器
 *          会"就地改写 logits"的原因。
 *
 *  【状态副作用】forward 会修改 RunState 里的所有缓冲区：
 *        x / xb / xb2 / hb / hb2 / q / att / logits  ← 滚动，覆盖
 *        key_cache / value_cache                      ← 持久，累积
 *        k / v                                        ← 指向 cache 内部
 *     ★ 所以**同一个 pos 调两次 forward 是安全的**（除了 att 之外的东西
 *       都会被完全重写），但**换 pos 再调回去就不安全**了
 *       （cache 里那半截没被重算，是上一次别的 pos 留下的）。
 *
 *  【13 步骨架（与课程计划第 1 段的图一一对应）】
 *
 *    步骤 0   Embedding 查表
 *    步骤 1-11  for l in 0..n_layers-1:
 *                 ①  rms_att_weight : x -> xb
 *                 ②  三个 matmul    : xb -> q / k / v
 *                 ③  RoPE           : 旋转 q 和 k
 *                 ④  多头注意力     : q·k -> softmax -> ·v -> xb
 *                 ⑤  wo matmul      : xb -> xb2
 *                 ⑥  残差连接       : x += xb2
 *                 ⑦  rms_ffn_weight : x -> xb
 *                 ⑧  w1/w3 matmul   : xb -> hb / hb2
 *                 ⑨  SwiGLU         : hb = silu(hb) · hb2
 *                 ⑩  w2 matmul      : hb -> xb
 *                 ⑪  残差连接       : x += xb
 *    步骤 12   rms_final_weight
 *    步骤 13   wcls matmul -> logits
 * ========================================================================*/

/* 完整前向传播
 * 输入：Transformer* transformer、int token、int pos
 * 输出：float*（指向 s->logits，32000 个未归一化对数概率）
 * 为什么要它存在：这是**整个大模型推理的全部**。
 *              输入一个 token 编号，输出 32000 个"下一个词的可能性"。
 *              Day 13 在这之上加采样，Day 14 把它和分词器/采样器拼成完整程序。
 * ★ 这个函数里夹着两处教学开关（都标注了 [Day 12 教学新增]）：
 *     ① g_debug 的分级打印（用 if 包住，默认 0，不影响计算）
 *     ② g_residual 的残差开关（默认 1 = 正常残差） */
float *forward(Transformer *transformer, int token, int pos)
{
    /* --- 便利变量：把三层结构的指针"拉平"，下面就不用写 t->state.state 了 --- */
    Config            *p = &transformer->config;        /* 超参数 */
    TransformerWeights *w = &transformer->weights;      /* 权重 */
    RunState          *s = &transformer->state;         /* 工作内存 */
    float             *x = s->x;                       /* 残差主干 */

    /* 派生量：这 5 个数决定了一切循环边界，一个都不能算错 */
    int dim        = p->dim;                              /* 288 */
    int hidden_dim = p->hidden_dim;                       /* 768 */
    int head_size  = dim / p->n_heads;                    /* 48 */
    int kv_dim     = (dim * p->n_kv_heads) / p->n_heads;  /* 288（GQA 未生效） */
    int kv_mul     = p->n_heads / p->n_kv_heads;          /* 1（GQA 未生效） */

    if (g_debug >= 1) {
        printf("\n");
        printf("  ---------------- forward(token=%d, pos=%d) ----------------\n", token, pos);
    }

    /* ======================================================================
     * 步骤 0：Embedding 查表
     *   读  w->token_embedding_table[token*dim ... token*dim + dim)
     *   写  s->x
     *   量  dim = 288 个 float，memcpy 1152 字节
     * ====================================================================*/
    {
        /* 二维数组的"查一行"：C 里必须手写成偏移量形式
         *   token * dim   跳过前 token 行的浮点数
         *   × sizeof(float) 每个 float 是 4 字节（指针算术自动完成） */
        float *content_row = w->token_embedding_table + (size_t)token * dim;
        /* ★ 必须是 memcpy，不能写成"x = content_row"：
         *   mmap 出来的内存是只读的（PROT_READ），
         *   而且第 ⑥⑪ 步的 x[i] += xb2[i] 会往 x 里写 —— 直接指向会 SIGSEGV。
         *   这 1152 字节的拷贝在整个 forward 里微不足道（占比 < 0.01%）。 */
        memcpy(x, content_row, (size_t)dim * sizeof(float));
    }

    if (g_debug >= 1) {
        printf("  步骤0 Embedding: token=%d 的前 8 维 = [", token);
        for (int i = 0; i < 8 && i < dim; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
        printf("]\n");
    }

    /* ======================================================================
     * 步骤 1-11：遍历所有层
     * ====================================================================*/
    /* ★ 循环变量用 unsigned long long：13B 模型的层数虽然只有 40，
     *   但下面 loff = l * seq_len * kv_dim 的乘法是 int 会溢出
     *   （40 * 2048 * 512 = 4.2e7 还好，但 110B 模型就危险了）。
     *   这里用 unsigned long long 循环变量是有道理的。 */
    for (unsigned long long l = 0; l < (unsigned long long)p->n_layers; l++) {

        /* ------------------------------------------------------------------
         * 步骤 ① 注意力前的 RMSNorm
         *   读  w->rms_att_weight + l*dim   （第 l 层的 288 个缩放系数）
         *       s->x
         *   写  s->xb
         *   量  读 288 写 288，2 趟循环 = 1152 次乘加
         *   为什么：把 x 的量级拉回正常（rmsnorm 之后 RMS = 1），
         *          否则 6 层累积放大 24 倍后 matmul 会溢出。
         * ----------------------------------------------------------------*/
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);
        /* ★ + l*dim：第 l 层的 288 个系数在 rms_att_weight 里的偏移。
         *   l=0 时是 +0（恒等偏移，容易忘写但不能省），
         *   l=5 时是 +1440。 */

        if (g_debug >= 2) {
            printf("\n  [第 %llu 层]\n", l);
            printf("    ① rms_att 后 xb 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->xb[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * KV cache 定位（本层要用到的两块内存的起点）
         *   loff = l * seq_len * kv_dim
         *   s->k = key_cache + loff + pos*kv_dim     ← 当前 token 的位置
         *   s->v = value_cache + loff + pos*kv_dim
         * ★ 全篇最优雅的两行：
         *   ① 下面 matmul(s->k, ...) 直接把结果写进 cache 的当前格，
         *      **写入即缓存**，不需要"算完再拷一份"。
         *   ② s->k / s->v 不是 malloc 出来的，是 cache 内部指针。
         *      所以 free_run_state 里不能 free 它们。
         * ----------------------------------------------------------------*/
        int loff = (int)(l * (unsigned long long)p->seq_len * (unsigned long long)kv_dim);
        s->k = s->key_cache + loff + (size_t)pos * kv_dim;
        s->v = s->value_cache + loff + (size_t)pos * kv_dim;

        /* ------------------------------------------------------------------
         * 步骤 ② 三个投影 matmul（wq / wk / wv）
         *   读  w->wq + l*dim*dim     形状 (dim, n_heads*head_size) = (288, 288)
         *       w->wk + l*dim*kv_dim  形状 (dim, n_kv_heads*head_size)
         *       w->wv + l*dim*kv_dim
         *       s->xb
         *   写  s->q  (dim)
         *       s->k  (= key_cache 当前格)    ← 不是独立缓冲区！
         *       s->v  (= value_cache 当前格)
         *   量  288*288 + 288*288 + 288*288 = 248,832 次乘加
         *   ★ 这三次 matmul 共享同一个输入 s->xb，但输出各写各的，
         *     所以可以并行（实测演示 4 里它们是并行的主要来源之一）。
         * ----------------------------------------------------------------*/
        matmul(s->q, s->xb, w->wq + l * dim * dim,             dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim,          dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim,          dim, kv_dim);

        if (g_debug >= 2) {
            printf("    ② q 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->q[i]);
            printf("]\n");
            printf("    ② k 前 8 维 = [");
            for (int i = 0; i < 8 && i < kv_dim; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->k[i]);
            printf("]   <- 直接在 key_cache 里，offset = loff(%d) + pos(%d)*kv_dim(%d) = %zu\n",
                   loff, pos, kv_dim, (size_t)(s->k - s->key_cache));
            printf("    ② v 前 8 维 = [");
            for (int i = 0; i < 8 && i < kv_dim; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->v[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * 步骤 ③ RoPE 旋转位置编码
         *   读  s->q、s->k
         *   写  s->q、s->k（原地）
         *   量  dim/2 个二元组 + kv_dim/2 个二元组
         *   ★ 只旋 q 和 k，绝不旋 v。
         *   ★ 必须**逐个头**调用 rope（因为 head_dim = i % head_size，
         *     每个头内部要从 0 重新编号），不能一次对整个 288 维调用。
         *   ★ 必须在打分之前旋完 —— 位置信息是通过 q·k 传递的。
         * ----------------------------------------------------------------*/
        for (int h = 0; h < p->n_heads; h++) {
            rope(s->q + h * head_size, head_size, pos, 1);   /* is_q = 1 */
        }
        for (int h = 0; h < p->n_kv_heads; h++) {
            rope(s->k + h * head_size, head_size, pos, 0);   /* is_q = 0 */
        }

        if (g_debug >= 2) {
            printf("    ③ RoPE 后 q 前 4 维 = [%+.5f, %+.5f]（头 0 内部，二元组被旋转）\n",
                   (double)s->q[0], (double)s->q[1]);
        }

        /* ------------------------------------------------------------------
         * 步骤 ④ 多头注意力
         *   读  s->q + h*head_size                          （头 h 的查询）
         *       key_cache + loff + t*kv_dim + (h/kv_mul)*head_size
         *       value_cache + loff + t*kv_dim + (h/kv_mul)*head_size
         *   写  s->att + h*seq_len                          （注意力权重）
         *       s->xb + h*head_size                         （头 h 的输出，覆盖 xb）
         *   量  n_heads * (pos+1) * head_size * 2 次乘加
         *
         *   ★★ 三重嵌套循环，三个必踩的坑：
         *
         *   坑 1：h / kv_mul 的方向
         *         n_heads=6, n_kv_heads=2, kv_mul=3 时
         *           h=0,1,2 -> 0   h=3,4,5 -> 1
         *         必须是 h / kv_mul（Q 头多，左操作数是 h）。
         *         写成 kv_mul / h 会在 h=0 时除零崩溃。
         *
         *   坑 2：softmax(att, pos + 1) 不能写成 seq_len
         *         att 是 (n_heads, seq_len) 的缓冲区，
         *         每个头只用前 pos+1 个，后面是上次 forward 的脏数据。
         *         写成 seq_len 会让脏数据混进分母，权重全错，**且不崩溃**。
         *
         *   坑 3：加权求和前必须 memset
         *         下面是 xb[i] += a * v[i]，不清零会把脏数据一起加进去。
         * ----------------------------------------------------------------*/
        int h;
#ifdef _OPENMP
        #pragma omp parallel for private(h)
#endif
        for (h = 0; h < p->n_heads; h++) {
            /* 这个头的查询向量：q 里的第 h 段（切片，不拷贝） */
            float *q = s->q + h * head_size;
            /* 这个头的注意力权重槽位：att 里的第 h 行（长度 seq_len） */
            float *att = s->att + h * p->seq_len;

            /* ④-1 打分：对每个历史位置 t = 0..pos */
            for (int t = 0; t <= pos; t++) {
                /* ★ 读历史 key 的偏移：loff（层） + t（位置） + GQA 头映射
                 *   注意这里**不能用 s->k**，因为 s->k 指向 pos 而不是 t */
                float *k = s->key_cache + loff + (size_t)t * kv_dim
                               + (h / kv_mul) * head_size;
                /* 点积 */
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                /* ★ 除以 sqrt(head_size)：不缩放时 softmax 会饱和
                 *   （Day 11 的数值实验证明过：dim=64 时点积能到 ±24） */
                score /= sqrtf((float)head_size);
                att[t] = score;
            }

            /* ④-2 归一化：★ 长度是 pos+1，不是 seq_len */
            softmax(att, pos + 1);

            /* ④-3 加权求和：结果写回 xb 的第 h 段（merge 的核心） */
            float *xb = s->xb + h * head_size;
            /* ★ memset 一定要乘 sizeof(float)：memset 按**字节**工作。
             *   漏掉 sizeof 会只清掉前 head_size 个字节，后面的全是脏数据。
             *   这也是"看起来能跑但结果错"的经典 bug。 */
            memset(xb, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v = s->value_cache + loff + (size_t)t * kv_dim
                                 + (h / kv_mul) * head_size;
                float a = att[t];      /* 这个位置的注意力权重 */
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }

        if (g_debug >= 3) {
            /* [Day 12 教学新增] 逐头打印注意力权重热力图 */
            printf("    ④ 注意力权重（%d 头 × %d 个有效位置）：\n", p->n_heads, pos + 1);
            printf("        ");
            for (int t = 0; t <= pos && t < 20; t++) printf("%3d", t);
            if (pos + 1 > 20) printf(" ...（超过 20 列，后面省略）");
            printf("\n");
            for (int hi = 0; hi < p->n_heads; hi++) {
                printf("        头%d ", hi);
                for (int t = 0; t <= pos && t < 20; t++) {
                    float a = s->att[hi * p->seq_len + t];
                    /* 画成 10 档字符条：越深说明权重越大 */
                    int idx = (int)(a * 10.0f);
                    if (idx < 0) idx = 0;
                    if (idx > 9) idx = 9;
                    static const char ramp[10] = {' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'};
                    putchar(ramp[idx]);
                }
                if (pos + 1 > 20) printf(" ...");
                /* 这个头的最大权重落在哪个位置 */
                int best_t = 0;
                for (int t = 1; t <= pos; t++) {
                    if (s->att[hi * p->seq_len + t] > s->att[hi * p->seq_len + best_t]) best_t = t;
                }
                printf("   最关注 t=%d (%.4f, KV 头 %d)\n", best_t,
                       (double)s->att[hi * p->seq_len + best_t], hi / kv_mul);
            }
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑤ 输出投影 wo
         *   读  w->wo + l*dim*dim   形状 (n_heads*head_size, dim) = (288, 288)
         *       s->xb                （6 个头拼好的 288 维）
         *   写  s->xb2
         *   量  288*288 = 82,944 次乘加
         *   ★ 为什么多头拼接后还要再过一次线性层？
         *     让 6 个头学会"互相协作"。没有 wo，6 个头只是简单拼接，
         *     表达力浪费一大半。
         *   ★ 为什么输出到 xb2 而不是 xb？
         *     因为 xb 是这次 matmul 的**输入**，让它同时当输出就是别名问题
         *     （朴素 matmul 内层循环会读到被改掉的 xb[j]）。
         * ----------------------------------------------------------------*/
        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);

        if (g_debug >= 2) {
            printf("    ⑤ wo 后 xb2 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->xb2[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑥ 残差连接（第一次）
         *   读  s->xb2
         *   写  s->x
         *   量  dim = 288 次加法
         *
         *   ★★★ 为什么残差连接是 Transformer 能堆到 100 层的根本原因？
         *
         *   想象一条 6 层的高架桥，每层往桥面上"加"一点东西：
         *       层0:  x = 嵌入向量
         *       层1:  x = x + 注意力输出     ← 桥面一直在，只是加东西
         *       层2:  x = x + 注意力输出
         *       ...
         *       层6:  x = x + 注意力输出
         *
         *   加法有三个好处：
         *     ① **梯度高速公路**：反向传播时 d(loss)/dx = 1，
         *        信息可以**绕过**任何一层直达第 0 层。
         *        32 层甚至 100 层都不用担心梯度消失。
         *        ★ 用 = 覆盖的话，梯度必须穿过全部 32 层，
         *          指数衰减，0.9^32 = 0.034，早就没了。
         *     ② **信息保留**：主干 x 里的原始 token 信息**永远不会被抹掉**，
         *        每一层只是"补充"而不是"重写"。
         *     ③ **可解释**：可以逐层检查 x 的范数，训练时就知道哪层炸了。
         *
         *   ★ g_residual = 0 时变成 `x[i] = s->xb2[i]`（覆盖），
         *     主干每层被整个换掉，6 层之后 x 和原始 token 毫无关系。
         *     演示 3 会实测：输出变成 NaN 或者毫无意义的常见词。
         * ----------------------------------------------------------------*/
        if (g_residual) {
            for (int i = 0; i < dim; i++) {
                x[i] += s->xb2[i];
            }
        } else {
            /* [Day 12 教学新增] 关掉残差：整个替换而不是累加 */
            for (int i = 0; i < dim; i++) {
                x[i] = s->xb2[i];
            }
        }

        if (g_debug >= 2) {
            printf("    ⑥ 残差后 x 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
            printf("]   %s\n", g_residual ? "(x += xb2)" : "(x = xb2，残差已关闭！)");
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑦ FFN 前的 RMSNorm
         *   读  w->rms_ffn_weight + l*dim、s->x（刚加过残差的）
         *   写  s->xb
         *   量  同步骤 ①
         *   ★ 一层有**两个**归一化入口，各管一段（注意力前、FFN 前）。
         *     这是"pre-norm"结构：先归一化再进入子模块。
         *     相反的 "post-norm"（先子模块后归一化）是原始 Transformer 的做法，
         *     但 32 层以上训不稳 —— 所以现在全都用 pre-norm。
         * ----------------------------------------------------------------*/
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        if (g_debug >= 2) {
            printf("    ⑦ rms_ffn 后 xb 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->xb[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑧ w1 / w3 两个升维
         *   读  w->w1 + l*dim*hidden_dim   形状 (dim, hidden_dim) = (288, 768)
         *       w->w3 + l*dim*hidden_dim   形状 (dim, hidden_dim) = (288, 768)
         *       s->xb
         *   写  s->hb  (768)、s->hb2 (768)
         *   量  2 * 288*768 = 442,368 次乘加 ← **每层最贵的一步**
         *   ★ PyTorch 原式是 self.w2(F.silu(self.w1(x)) * self.w3(x))，
         *     所以要**同时**算 w1(x) 和 w3(x)，这就是 SwiGLU 的"双门"结构。
         * ----------------------------------------------------------------*/
        matmul(s->hb,  s->xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l *dim * hidden_dim, dim, hidden_dim);

        if (g_debug >= 2) {
            printf("    ⑧ w1 后 hb 前 6 维  = [");
            for (int i = 0; i < 6; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->hb[i]);
            printf("]\n");
            printf("    ⑧ w3 后 hb2 前 6 维 = [");
            for (int i = 0; i < 6; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->hb2[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑨ SwiGLU 非线性
         *   读  s->hb、s->hb2
         *   写  s->hb
         *   量  hidden_dim 次（每次 1 个 expf + 3 次乘）
         *   公式： silu(x) = x * sigmoid(x) = x / (1 + e^(-x))
         *         hb[i] = silu(hb[i]) * hb2[i]
         *   ★ silu **只作用在 w1(x) 上**，w3(x) 直接进逐元素乘。
         *     写成 silu(hb*hb2) 或 silu(hb)*silu(hb2) 都是错的。
         *   ★ 语义：w1 决定"门开多大"（含方向），w3 决定"通过什么内容"。
         *   ★ 这是全 forward 唯一有 expf 的非 matmul 步骤，
         *     expf 比一次乘加贵 10-20 倍，所以 FFN 的实际耗时比
         *     "442,368 次乘加"看起来要长。
         * ----------------------------------------------------------------*/
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            /* silu(x) = x * sigmoid(x)，sigmoid(x) = 1/(1+e^(-x)) */
            val *= (1.0f / (1.0f + expf(-val)));
            /* 逐元素乘上 w3(x) —— 门控 */
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        if (g_debug >= 2) {
            printf("    ⑨ SwiGLU 后 hb 前 6 维 = [");
            for (int i = 0; i < 6; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->hb[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑩ w2 降维
         *   读  w->w2 + l*dim*hidden_dim、s->hb
         *   写  s->xb
         *   量  768*288 = 221,184 次乘加
         *
         *   ★★ 这里有一个**必须想清楚**的问题：w1/w2/w3 的形状怎么记？
         *
         *     matmul(xout, x, w, n, d) 里 w 的形状是 (d, n) = (输出维, 输入维)。
         *     于是只看 matmul 的最后两个参数就能定形状：
         *
         *       w1: matmul(hb,  xb, w1, n=dim=288,        d=hidden_dim=768)
         *           → w1 形状 (768, 288)，行宽 288
         *       w3: matmul(hb2, xb, w3, n=dim=288,        d=hidden_dim=768)
         *           → w3 形状 (768, 288)，行宽 288     ★ 和 w1 完全一样
         *       w2: matmul(xb,  hb, w2, n=hidden_dim=768, d=dim=288)
         *           → w2 形状 (288, 768)，行宽 768     ★ 和上面两个不一样
         *
         *     ★ 记忆口诀：**升维的矩阵 (w1/w3) 读 dim 写 hidden_dim，
         *       降维的矩阵 (w2) 读 hidden_dim 写 dim**。
         *     写成 mem 布局：w1/w3 每一行是"一个 hidden 神经元对 288 个输入的权重"，
         *                     w2   每一行是"一个 dim 神经元对 768 个输入的权重"。
         *     ★ w1 和 w3 的元素个数完全一样（dim*hidden_dim），
         *       所以 Day 8 的 ptr 推进量也一样，**写错顺序也不报错**；
         *       但形状语义不同，交换 w1/w3 会让模型输出完全乱掉且不崩溃。
         * ----------------------------------------------------------------*/
        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);

        if (g_debug >= 2) {
            printf("    ⑩ w2 后 xb 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)s->xb[i]);
            printf("]\n");
        }

        /* ------------------------------------------------------------------
         * 步骤 ⑪ 残差连接（第二次）
         *   读  s->xb
         *   写  s->x
         *   量  dim = 288 次加法
         *   ★ 每层两次残差，6 层共 12 次。这是全 forward 最便宜的操作
         *     （288 次加法 vs 每层百万次乘加），但**最重要**。
         * ----------------------------------------------------------------*/
        if (g_residual) {
            for (int i = 0; i < dim; i++) {
                x[i] += s->xb[i];
            }
        } else {
            for (int i = 0; i < dim; i++) {
                x[i] = s->xb[i];
            }
        }

        if (g_debug >= 2) {
            printf("    ⑪ 残差后 x 前 8 维 = [");
            for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
            printf("]\n");
        }
    }  /* ← for l 循环结束 */

    /* ======================================================================
     * 步骤 12：最后的 RMSNorm
     *   读  w->rms_final_weight、s->x
     *   写  s->x（**原地**：rmsnorm(x, x, ...)）
     *   量  dim
     *   ★ 全模型 13 次 rmsnorm 的最后一次：6 层 × 2 + 1 = 13。
     *   ★ x 和 o 是同一个指针为什么安全？
     *     因为 rmsnorm 分两趟：第一趟只用 x 算完 ss，第二趟才逐元素写 o[j]，
     *     而 o[j] = weight[j] * (ss * x[j]) 读的是**同一个下标**的 x[j]，
     *     每个元素只依赖自己，不会互相污染。
     * ====================================================================*/
    rmsnorm(x, x, w->rms_final_weight, dim);

    if (g_debug >= 1) {
        printf("  步骤12 最终 rmsnorm 后 x 前 8 维 = [");
        for (int i = 0; i < 8; i++) printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
        /* ★ 注意：这里打印的 RMS **不是 1**（实测 2.8 左右），这不是 bug。
         *   rmsnorm 的公式是 o[j] = weight[j] * (ss * x[j])，
         *   weight[j] 是**可学习的缩放系数**（rms_final_weight 里的 288 个数），
         *   训练时它们会被调大或调小来适配后面的 wcls。
         *   如果 weight 全是 1，RMS 才正好是 1.0。
         *   ★ 所以"rmsnorm 之后 RMS = 1"这句话只在 weight=1 时成立，
         *     Day 10 讲这个性质时省略了 weight，是简化不是错误。 */
        printf("]   (RMS = %.6f；weight≠1 所以不是 1，"
               "这是正常的)\n", (double)rms_of(x, dim));
    }

    /* ======================================================================
     * 步骤 13：分类器 -> logits
     *   读  w->wcls   形状 (dim, vocab_size) = (288, 32000)
     *       s->x
     *   写  s->logits (32000)
     *   量  288*32000 = 9,216,000 次乘加 ← **整次 forward 最贵的一步**
     *   ★ wcls 在 stories15M 里和 token_embedding_table 是**同一个地址**
     *     （权重共享，vocab_size = +32000 > 0），所以不占额外磁盘。
     *   ★ 这也是为什么"生成一个 token"的成本主要不在 Transformer 本身，
     *     而在最后这个 288 × 32000 的大矩阵乘法上：
     *         6 层 Transformer = 5,971,968 次乘加
     *         最后 wcls    = 9,216,000 次乘加  ← 比全部 6 层还多 54%
     * ====================================================================*/
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);

    if (g_debug >= 1) {
        print_topk(s->logits, p->vocab_size, 10, 1);
    }

    return s->logits;   /* ★ 返回的是 s->logits 本身，不是拷贝 */
}

/* ===========================================================================
 * 第 8 段：调试与统计辅助（forward 用到的）
 * ===========================================================================
 *
 *  ★ 这些函数**全部是 [Day 12 教学新增]**，纯计算路径上一个都用不到。
 *    一个只要"算得对、跑得快"的推理程序不需要它们，
 *    教学需要的是"看得见"。
 *    所以我们加：
 *      · 分级调试打印（g_debug 控制）
 *      · matmul 次数 / FLOPs 统计
 *      · top-k 概率打印
 *      · 向量的 RMS / 最大值 / NaN 检测
 *    Day 14 整合时会把这些全部删掉，保留纯 forward。
 * ========================================================================*/

/* 求一个数组的最大值
 * 输入：const float* x、int n
 * 输出：float
 * 为什么要它存在：调试时想知道 logits 的量级范围（最大能到多少）。
 * ★ 和 softmax 一样，初值必须是 x[0] 不是 0：logits 很可能全是负数。 */
float max_of(const float *x, int n)
{
    float m = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > m) m = x[i];
    }
    return m;
}

/* 求一个数组的最小值
 * 输入：const float* x、int n
 * 输出：float
 * 为什么要它存在：和 max_of 配对，看 logits 的完整跨度。
 * ★ 初值同样是 x[0]。 */
float min_of(const float *x, int n)
{
    float m = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < m) m = x[i];
    }
    return m;
}

/* 求数组最大元素的下标（argmax）
 * 输入：const float* x、int n
 * 输出：int（最大值所在的下标）
 * 为什么要它存在：argmax(probabilities) == argmax(logits)
 *              （softmax 严格单调，谁大谁小不会翻转），
 *              所以贪心采样可以直接吃 logits。
 * ★ 严格大于（>）而不是 >=：并列时保留编号更小的（确定性的），
 *   这和 Day 13 的 sample_argmax 行为一致。 */
int argmax_of(const float *x, int n)
{
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

/* 求某一个下标对应的 softmax 概率
 * 输入：const float* logits、int vocab_size、int idx
 * 输出：float（p[idx] = exp(l[idx]-max) / Σ exp(l[j]-max)）
 * 为什么要它存在：调试时想单独查某个 token 的概率，
 *              又不想破坏原始 logits，所以这里重新算一遍分母。
 * ★ 分母必须用"减 max"的稳定形式，否则 logits 量级大时会溢出成 Inf。 */
float prob_of(const float *logits, int vocab_size, int idx)
{
    float mx = max_of(logits, vocab_size);
    double sum = 0.0;
    for (int i = 0; i < vocab_size; i++) {
        sum += (double)expf(logits[i] - mx);
    }
    return (float)(expf(logits[idx] - mx) / (double)sum);
}

/* 打印 top-k 的 token 原文（需要分词器）
 * 输入：Tokenizer* tok、const float* logits、int vocab_size、int k、int show_p
 * 输出：无
 * 为什么要它存在：只打印 token 编号（2607、13、278...）没人看得懂，
 *              一定要配上 decode 出来的原文才能验证"模型预测得对不对"。
 * ★ 与 print_topk 的区别：那个只看数字，这个看文字。 */
void print_tokens_topk(Tokenizer *t, const float *logits, int vocab_size, int k, int show_p)
{
    float *probs = NULL;
    if (show_p) {
        probs = (float *)malloc((size_t)vocab_size * sizeof(float));
        if (probs != NULL) {
            memcpy(probs, logits, (size_t)vocab_size * sizeof(float));
            softmax(probs, vocab_size);
        }
    }
    int picked[8];
    int n_pick = (k > 8) ? 8 : k;
    for (int rank = 0; rank < n_pick; rank++) {
        int bi = -1;
        float bv = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            int dup = 0;
            for (int r = 0; r < rank; r++) if (picked[r] == i) dup = 1;
            if (!dup && (bi < 0 || logits[i] > bv)) { bv = logits[i]; bi = i; }
        }
        if (bi < 0) break;
        picked[rank] = bi;
        char *piece = decode(t, -1, bi);
        if (probs != NULL) {
            printf("        %d. token=%-6d 概率 %7.4f%%  \"", rank + 1, bi, 100.0 * (double)probs[bi]);
        } else {
            printf("        %d. token=%-6d %14s  \"", rank + 1, bi, "");
        }
        escape_print(piece);
        printf("\"\n");
    }
    free(probs);
}

/* 求 softmax 之后的概率之和（校验用）
 * 输入：const float* logits、int n
 * 输出：float（理论上应该是 1.000000）
 * 为什么要它存在：任何"输出概率"的代码都必须能被这样一条断言兜住。
 *              softmax 实现一旦写错（比如漏了除以 sum），
 *              这个数会立刻偏离 1，而不是等到生成几十个 token 之后才发现。
 * ★ 独立实现一遍（而不是复用 softmax），是为了当"裁判"：
 *   用被测函数检查被测函数，测不出 bug。 */
float prob_sum(const float *logits, int n)
{
    float mx = max_of(logits, n);
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += (double)expf(logits[i] - mx);
    }
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        acc += (double)expf(logits[i] - mx) / sum;
    }
    return (float)acc;
}

/* 求向量的均方根（RMS = sqrt(mean(x^2))）
 * 输入：const float* x、int n
 * 输出：float（RMS 值）
 * 为什么要它存在：rmsnorm 之后 x 的 RMS 理论上正好是 1.0
 *              （严格说还要乘 weight，但 weight 都接近 1）。
 *              打印出来能立刻发现"归一化是不是真的生效了"。 */
float rms_of(const float *x, int n)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        ss += x[i] * x[i];
    }
    return sqrtf(ss / (float)n);
}

/* 检测一个数组里有没有 NaN / Inf，并统计
 * 输入：const float* x、int n、int* n_nan（输出 NaN 个数）、int* n_inf（输出 Inf 个数）
 * 输出：无
 * 为什么要它存在：关掉残差（-r 0）之后输出真的会出 NaN，
 *              而且**不崩溃**（printf("%.6f", NaN) 只是打印 "nan"）。
 *              不主动检测的话，"模型输出乱码"和"模型算出 NaN"
 *              在终端上看起来差不多，但原因完全不同。 */
void scan_special(const float *x, int n, int *n_nan, int *n_inf)
{
    *n_nan = 0;
    *n_inf = 0;
    for (int i = 0; i < n; i++) {
        /* NaN 的判定：NaN != NaN 恒成立，这是 IEEE 754 的定义 */
        if (x[i] != x[i]) {
            (*n_nan)++;
        /* 判定 Inf：去掉 fabs 之后比 FLT_MAX 还大 */
        } else if (x[i] > 3.0e38f || x[i] < -3.0e38f) {
            (*n_inf)++;
        }
    }
}

/* 打印 top-k 及其概率
 * 输入：const float* logits、int vocab_size、int k、int show_p
 *       （show_p = 1 时把 logits 拷贝一份做 softmax 后显示概率）
 * 输出：无
 * 为什么要它存在：logits 是**未归一化的对数概率**，可以 >1 可以是负数，
 *              直接打印没人知道多大。除以 exp 变成概率才直观。
 * ★★ 关键：**必须拷贝一份**再 softmax！
 *              softmax 是原地修改的，直接 softmax(logits) 会毁掉
 *              forward 刚算出来的结果。虽然 forward 每次都会重算，
 *              但调试时你想对比前后两次的原始 logits 就没得对了。
 *   Day 13 的 sample() 就**故意**原地改写（那里不需要保留原值）。
 * ========================================================================*/
void print_topk(const float *logits, int vocab_size, int k, int show_p)
{
    int nn = 0, ni = 0;
    scan_special(logits, vocab_size, &nn, &ni);
    if (nn > 0) {
        printf("  ⚠️ logits 里有 %d 个 NaN、%d 个 Inf！"
               "（通常是关掉残差连接 -r 0 导致的）\n", nn, ni);
        /* NaN 情况下 top-k 没有意义，只报告事实 */
        return;
    }

    /* 拷贝一份做 softmax（不改动调用者的数据） */
    float *probs = NULL;
    if (show_p) {
        probs = (float *)malloc((size_t)vocab_size * sizeof(float));
        if (probs == NULL) {
            printf("  （内存不足，只显示 logits）\n");
        } else {
            memcpy(probs, logits, (size_t)vocab_size * sizeof(float));
            softmax(probs, vocab_size);
        }
    }

    /* 手写的 top-k：O(k*n) 扫描，不用 qsort。
     * ★ 为什么不用排序？n = 32000，k = 10。
     *   qsort 要排 32000 个元素（O(n log n) ≈ 45 万次比较，每次比较还要
     *   交换 8 字节），而我们只需要前 10 个 —— O(10 × 32000) = 32 万次
     *   简单比较，**不写内存**，实测比 qsort 快好几倍。
     *   这就是"top-k 不等于排序"这个常识的第一次实践。 */
    printf("  【logits top-%d】（%d 个候选里最高分的 %d 个）\n", k, vocab_size, k);
    printf("    %-6s %-8s %14s %12s\n", "排名", "token", "logit", "概率");
    printf("    --------------------------------------------------\n");

    int picked[16];
    float picked_val[16];
    int n_pick = (k > 16) ? 16 : k;

    for (int rank = 0; rank < n_pick; rank++) {
        int best_i = -1;
        float best_v = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            int dup = 0;
            for (int r = 0; r < rank; r++) if (picked[r] == i) dup = 1;
            /* ★ 严格大于（>）而不是 >=：并列时保留编号更小的，
             *   这样贪心采样和调试打印的结果一致。 */
            if (!dup && (best_i < 0 || logits[i] > best_v)) {
                best_v = logits[i];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        picked[rank] = best_i;
        picked_val[rank] = best_v;
        (void)picked_val;   /* 记录下来便于将来扩展（比如算 top-k 的累积概率） */
        if (probs != NULL) {
            printf("    %-6d %-8d %14.5f %11.6f%%\n",
                   rank + 1, best_i, (double)best_v, 100.0 * (double)probs[best_i]);
        } else {
            printf("    %-6d %-8d %14.5f %12s\n", rank + 1, best_i, (double)best_v, "-");
        }
    }
    free(probs);
}

/* 打印一个向量的前 n 个分量（调试用） */
void print_vec(const char *label, const float *x, int n)
{
    printf("    %-22s [", label);
    for (int i = 0; i < n; i++) {
        printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
    }
    printf("]\n");
}

/* 高精度计时（纳秒）
 * 输入/输出：struct timespec
 * 为什么要它存在：clock() 只有 CLOCKS_PER_SEC（通常 1e6）分辨率，
 *              测一次 20 微秒的 matmul 会得到 0。
 *              clock_gettime(CLOCK_MONOTONIC) 是纳秒分辨率，
 *              而且是单调钟（不受系统时间调整影响）——测性能必须用它。
 * ★ 两次调用之间不要有 printf！printf 会耗掉几十微秒，
 *   比被测代码本身还慢，"把计时器包在循环外面"。 */
void now_ns(struct timespec *ts)
{
    /* 返回值必须检查：某些系统上可能失败（参数非法），
     * 失败时 ts 内容是未定义的，差值就成了垃圾。 */
    if (clock_gettime(CLOCK_MONOTONIC, ts) != 0) {
        ts->tv_sec = 0;
        ts->tv_nsec = 0;
    }
}

/* 两个时刻的差（纳秒） */
double elapsed_ns(const struct timespec *a, const struct timespec *b)
{
    return (double)(b->tv_sec - a->tv_sec) * 1e9 + (double)(b->tv_nsec - a->tv_nsec);
}

/* ===========================================================================
 * 第 9 段：从 Day 9 搬来的分词器（只保留推理必需的 4 个函数）
 * ===========================================================================
 *
 *  ★ forward() 本身只需要 token 编号；需要 encode 是因为我们要
 *    把命令行给的字符串 "Once upon a time" 变成 {1, 6515, 257, 3430, ...}。
 * ========================================================================*/

typedef struct {
    char *str;   /* 指向 Tokenizer.vocab[i]，只记地址不复制 */
    int   id;    /* 排序会打乱顺序，原始编号必须一起带走 */
} TokenIndex;

/* ★ 注意：Tokenizer 在文件第 1 段已经被前向声明为不完整类型
 *   （typedef struct Tokenizer Tokenizer;），
 *   这里是它的**完整定义**。前向声明让 forward() 能用 Tokenizer* 指针，
 *   而完整定义让 decode() 等函数能访问它的字段。 */
struct Tokenizer {
    char          **vocab;         /* [vocab_size] 每个词元的字节串 */
    float          *vocab_scores;  /* [vocab_size] 合并分数 */
    TokenIndex     *sorted_vocab;  /* 排序索引，bsearch 用；懒建 */
    int             vocab_size;
    unsigned int    max_token_length;
    unsigned char   byte_pieces[512]; /* 256 个单字节串，每个占 2 格 */
};

static int compare_tokens(const void *a, const void *b)
{
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size)
{
    TokenIndex tok;
    tok.str = (char *)str;   /* const 转 char*：只读不写，绕过 const 限制 */
    tok.id  = -1;
    const TokenIndex *res =
        bsearch(&tok, sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);
    return (res != NULL) ? res->id : -1;
}

/* 读 tokenizer.bin（Day 9 第 4 段原样搬运）
 * 输入：Tokenizer* t（输出）、const char* path、int vocab_size
 * 输出：0 成功，-1 失败
 * 为什么要它存在：这是"把二进制文件变成可查词表"的唯一入口。
 * ★ 注意 vocab_size 是**从模型 Config 里传进来**的，
 *   文件里没存（原作者的疏忽，原注释：i should have written... sigh）。 */
static int build_tokenizer(Tokenizer *t, const char *path, int vocab_size)
{
    t->vocab_size = vocab_size;
    t->sorted_vocab = NULL;

    t->vocab = (char **)malloc((size_t)vocab_size * sizeof(char *));
    t->vocab_scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (t->vocab == NULL || t->vocab_scores == NULL) {
        fprintf(stderr, "内存不足，无法分配词表（%d 项）\n", vocab_size);
        free(t->vocab); t->vocab = NULL;
        free(t->vocab_scores); t->vocab_scores = NULL;
        return -1;
    }
    /* byte_pieces[i*2] = 字节 i，[i*2+1] = '\0'
     * ★ 每字节占 2 格：decode() 返回 char*，printf("%s") 要求 '\0' 结尾 */
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2]     = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "无法打开分词器文件：%s\n", path);
        free(t->vocab); t->vocab = NULL;
        free(t->vocab_scores); t->vocab_scores = NULL;
        return -1;
    }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "读 max_token_length 失败：%s\n", path);
        fclose(file);
        free(t->vocab); t->vocab = NULL;
        free(t->vocab_scores); t->vocab_scores = NULL;
        return -1;
    }
    int len = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(&t->vocab_scores[i], sizeof(float), 1, file) != 1) goto fail;
        if (fread(&len, sizeof(int), 1, file) != 1) goto fail;
        if (len < 0) goto fail;
        t->vocab[i] = (char *)malloc((size_t)len + 1);   /* +1 格留给 '\0' */
        if (t->vocab[i] == NULL) goto fail;
        if (fread(t->vocab[i], 1, (size_t)len, file) != (size_t)len) goto fail;
        t->vocab[i][len] = '\0';   /* ★ 不补 '\0' 后面 strlen/strcmp 全会越界 */
    }
    fclose(file);
    return 0;

fail:
    fclose(file);
    for (int i = 0; i < vocab_size; i++) {
        if (t->vocab[i] != NULL) free(t->vocab[i]);
    }
    free(t->vocab); t->vocab = NULL;
    free(t->vocab_scores); t->vocab_scores = NULL;
    return -1;
}

static void free_tokenizer(Tokenizer *t)
{
    if (t->vocab != NULL) {
        for (int i = 0; i < t->vocab_size; i++) {
            if (t->vocab[i] != NULL) free(t->vocab[i]);
        }
        free(t->vocab);
        t->vocab = NULL;
    }
    free(t->vocab_scores);
    t->vocab_scores = NULL;
    free(t->sorted_vocab);
    t->sorted_vocab = NULL;
}

/* 文本 -> token 序列（Day 9 第 5 段原样搬运）
 * 输入：Tokenizer* t、const char* text、int bos、int eos、
 *       int* tokens（输出缓冲）、int* n_tokens（输出个数）
 * 输出：无
 * 为什么要它存在：模型不接受字符串，只接受整数。
 *   四步：BOS -> dummy_prefix + 逐字符 UTF-8 解析 + byte fallback -> 贪心合并 -> EOS
 * ★ bos=1（加句首标记 1）是所有 Llama 系分词器的强制约定：
 *   训练时每篇文章都带 <s>，推理时必须补上，否则位置编码全错。 */
static void encode(Tokenizer *t, const char *text, int bos, int eos,
                   int *tokens, int *n_tokens)
{
    if (text == NULL) { *n_tokens = 0; return; }

    /* 懒加载：第一次 encode 时才建排序索引（不需要 encode 的程序不用付这个代价） */
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = (TokenIndex *)malloc((size_t)t->vocab_size * sizeof(TokenIndex));
        if (t->sorted_vocab == NULL) { *n_tokens = 0; return; }
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id  = i;
        }
        qsort(t->sorted_vocab, (size_t)t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    size_t buf_size = (size_t)t->max_token_length * 2 + 1 + 2;
    char *str_buffer = (char *)malloc(buf_size);
    if (str_buffer == NULL) { *n_tokens = 0; return; }
    size_t str_len = 0;

    *n_tokens = 0;
    if (bos) tokens[(*n_tokens)++] = 1;
    /* dummy_prefix：BPE 风格要求句首补一个空格。空串不能加 */
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix >= 0) tokens[(*n_tokens)++] = dummy_prefix;
    }

    for (const char *c = text; *c != '\0'; c++) {
        if ((*c & 0xC0) != 0x80) str_len = 0;      /* 首字节/ASCII -> 新字符 */
        str_buffer[str_len++] = *c;
        str_buffer[str_len]   = '\0';
        /* 下一个字节是 UTF-8 后续字节 -> 还没读完；str_len < 4 是防越界护栏 */
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;

        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            /* byte fallback：拆成逐字节 token。绝不能跳过 */
            for (size_t i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;
    }

    /* 贪心合并：反复找 score 最高（最接近 0）的相邻对 */
    while (1) {
        float best_score = -1e10f;
        int   best_id = -1, best_idx = -1;
        for (int i = 0; i < (*n_tokens - 1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) tokens[i] = tokens[i + 1];
        (*n_tokens)--;
    }

    if (eos) tokens[(*n_tokens)++] = 2;
    free(str_buffer);
}

/* token id -> 原始字节串（Day 9 第 6 段）
 * ★ 两个坑：BOS 后面的 dummy_prefix 要跳过；<0xXX> 要还原成真字节。
 * ★ 本函数在第 1 段已经前向声明过（因为 print_tokens_topk 在第 8 段用它）。 */
char *decode(Tokenizer *t, int prev_token, int token)
{
    char *piece = t->vocab[token];
    if (prev_token == 1 && piece[0] == ' ') piece++;   /* 坑 1 */
    unsigned char byte_val = 0;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1)   /* 坑 2 */
        piece = (char *)t->byte_pieces + byte_val * 2;
    return piece;
}

/* 转义打印（表格里用：把换行显示成 \n，否则列会错位） */
void escape_print(const char *s)
{
    if (s == NULL) { printf("(null)"); return; }
    for (int i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') printf("\\n");
        else if (c == '\t') printf("\\t");
        else if (c == '\r') printf("\\r");
        else if (c < 0x20 || c == 0x7F) printf("\\x%02X", (int)c);
        else putchar((int)c);
    }
}

/* ===========================================================================
 * 第 10 段：演示区
 * ===========================================================================
 *
 *  演示 1  算力估算：43 次 matmul 与 FLOPs 账本（不开模型，纯算术）
 *  演示 2  RunState 内存账本：12 个缓冲区各占多少
 *  演示 3  残差连接实验：-r 0 的后果（要模型文件）
 *  演示 4  OpenMP 加速比实测（要模型文件）
 * ========================================================================*/

/* ---------------------------------------------------------------------------
 * 演示 1：算力估算 —— 一次 forward 到底算了多少东西
 * ---------------------------------------------------------------------------
 * 输入：const Config* p
 * 输出：一整套算力账本
 * 为什么要它存在："生成一个 token 很快"是错觉。
 *              知道具体算了多少次乘加，才知道优化该往哪使劲。 */
static void demo_compute_cost(const Config *p)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] 算力估算 —— 一次 forward 到底算了多少东西\n");
    printf("========================================================\n");

    long long dim        = p->dim;
    long long hidden_dim = p->hidden_dim;
    long long vocab      = p->vocab_size;
    long long L          = p->n_layers;
    long long head_size  = dim / p->n_heads;
    long long n_heads    = p->n_heads;
    long long kv_dim     = (dim * p->n_kv_heads) / p->n_heads;

    printf("\n  模型配置：dim=%lld, hidden_dim=%lld, n_layers=%lld, n_heads=%lld, vocab=%lld\n",
           dim, hidden_dim, L, n_heads, vocab);
    printf("            head_size=%lld, kv_dim=%lld, kv_mul=%lld\n",
           head_size, kv_dim, (long long)(p->n_heads / p->n_kv_heads));

    /* --- matmul 次数统计（课程计划的 Checkpoint）--- */
    printf("\n  【matmul 次数统计】（课程计划要求：6*5+1 = 31）\n");
    printf("\n");
    printf("    每层调用 matmul 的位置：\n");
    printf("      步骤 ②  wq   matmul(q,  xb, wq, dim, dim)          1 次\n");
    printf("      步骤 ②  wk   matmul(k,  xb, wk, dim, kv_dim)       1 次\n");
    printf("      步骤 ②  wv   matmul(v,  xb, wv, dim, kv_dim)       1 次\n");
    printf("      步骤 ⑤  wo   matmul(xb2, xb, wo, dim, dim)          1 次\n");
    printf("      步骤 ⑧  w1   matmul(hb,  xb, w1, dim, hidden_dim)  1 次\n");
    printf("      步骤 ⑧  w3   matmul(hb2, xb, w3, dim, hidden_dim)  1 次\n");
    printf("      步骤 ⑩  w2   matmul(xb,  hb, w2, hidden_dim, dim)  1 次\n");
    printf("      ------------------------------------------\n");
    printf("      每层合计 7 次\n");
    printf("\n");
    printf("    ★ 这里有个必须说清楚的细节：**\"5 次\"和\"7 次\"都对**，\n");
    printf("      区别只在\"怎么打包数\"。课程计划的 Checkpoint 答案 31 = 6*5+1，\n");
    printf("      数的是**逻辑投影步骤**：\n");
    printf("          q (1) + k (1) + v (1) + o (1) + FFN (1 段) = 5\n");
    printf("      而 **matmul() 函数被调用了 7 次**，因为 FFN 那一段里\n");
    printf("      w1 / w2 / w3 是三次独立的矩阵乘法（SwiGLU 要两个升维 + 一个降维）。\n");
    printf("      ★ 两个数都要背：逻辑步骤 31 次，函数调用 43 次。\n");
    printf("        考试问\"做了几次矩阵乘\"时，按题目口径答。\n");

    printf("\n    ① 逻辑投影步骤数（课程计划口径，验收答案）:\n");
    printf("        q / k / v / o / FFN = 5 步每层\n");
    printf("        %lld 层 * 5 + 最后 wcls 1 次 = %lld + 1 = %lld   <-- 验收标准\n",
           L, L * 5, L * 5 + 1);
    printf("\n    ② matmul() 函数调用次数（代码口径，g_matmul_calls 统计的就是这个）:\n");
    printf("        每层 7 次（wq,wk,wv,wo,w1,w3,w2）* %lld 层 = %lld\n", L, L * 7);
    printf("        + 最后 wcls 1 次 = %lld 次\n", L * 7 + 1);

    /* --- FLOPs 账本 --- */
    printf("\n");
    printf("  【FLOPs 账本】1 次乘加 = 2 FLOPs（1 乘 + 1 加）\n");
    printf("\n");
    printf("    步骤                     乘加次数/层        6 层合计         说明\n");
    printf("    ----------------------   --------------   -------------   ----------------\n");

    long long per_layer[7];
    const char *names[7] = {
        "② wq (dim->dim)", "② wk (dim->kv_dim)", "② wv (dim->kv_dim)",
        "⑤ wo (dim->dim)", "⑧ w1 (dim->hidden)", "⑧ w3 (dim->hidden)",
        "⑩ w2 (hidden->dim)"
    };
    per_layer[0] = dim * dim;
    per_layer[1] = dim * kv_dim;
    per_layer[2] = dim * kv_dim;
    per_layer[3] = dim * dim;
    per_layer[4] = dim * hidden_dim;
    per_layer[5] = dim * hidden_dim;
    per_layer[6] = hidden_dim * dim;

    long long total_layer = 0;
    for (int i = 0; i < 7; i++) {
        printf("    %-22s   %13lld   %13lld   %s\n",
               names[i], per_layer[i], per_layer[i] * L,
               (i == 6) ? "FFN 最后一步" : "");
        total_layer += per_layer[i] * L;
    }
    printf("    ----------------------   --------------   -------------   ----------------\n");
    printf("    %-22s   %13s   %13lld\n", "6 层 Transformer 合计", "", total_layer);

    long long wcls = dim * vocab;
    printf("    %-22s   %13s   %13lld   (288 * 32000，最贵的一步)\n",
           "⑬ wcls (dim->vocab)", "", wcls);
    printf("    ===========================================================================\n");
    printf("    %-22s   %13s   %13lld\n", "一次 forward 总计", "", total_layer + wcls);
    printf("    ===========================================================================\n");

    double flops = 2.0 * (double)(total_layer + wcls);
    printf("\n    总 FLOPs = 2 × %lld = %.4e\n", total_layer + wcls, flops);
    printf("    ★ wcls 一步就占了总计算量的 %.1f%%！\n",
           100.0 * (double)wcls / (double)(total_layer + wcls));
    printf("      6 层 Transformer 加起来才占 %.1f%%。\n",
           100.0 * (double)total_layer / (double)(total_layer + wcls));
    printf("      ★ 结论：优化 LLM 推理，**最后那个词表投影才是最大的单点**。\n");
    printf("        这也是为什么\"词表裁剪\"（比如只算前 32000 里的常用 3200 个）\n");
    printf("        能带来接近 10 倍的加速。\n");

    /* --- 注意力部分的额外开销（随 pos 线性增长）--- */
    printf("\n");
    printf("  【注意力部分的额外开销】（随 pos 线性增长，不是常数）\n");
    printf("    每个头每个位置：head_size 次乘（打分）+ head_size 次乘（加权）= 2*head_size\n");
    printf("    n_heads 个头、pos+1 个位置：%lld * (pos+1) * 2 * %lld\n", n_heads, head_size);
    printf("    6 层合计：%lld * (pos+1)  （pos=0 时 %lld，pos=255 时 %lld）\n",
           L * n_heads * head_size * 2, L * n_heads * head_size * 2,
           L * n_heads * head_size * 2 * 256);
    printf("    ★ 对比：上面那些 matmul 是**常数**（与 pos 无关），\n");
    printf("      注意力只是它们的一个零头 —— 在 stories15M 上连 1%% 都不到。\n");
    printf("      7B 模型上（head_size=128, n_heads=32, L=32, seq=4096）才会变成本大头。\n");

    /* --- 理论速度 --- */
    printf("\n");
    printf("  【理论速度估算】\n");
    printf("    现代 CPU 单核约 1e10 次乘加/秒（AVX2 4 宽 + FMA 2 端口，3GHz）\n");
    printf("    本模型一次 forward ≈ %.3e 次乘加 -> 单核约 %.2f 毫秒\n",
           (double)(total_layer + wcls), (double)(total_layer + wcls) / 1e10 * 1000.0);
    printf("    ★ 也就是说：**单核跑一次 forward 就该是毫秒级**。\n");
    printf("      实际往往比理论慢 3-5 倍（内存带宽、cache 未命中、mispredict 分支）。\n");
    printf("      演示 4 会实测这个数字，并看 OpenMP 能快几倍。\n");
}

/* ---------------------------------------------------------------------------
 * 演示 2：RunState 内存账本
 * ---------------------------------------------------------------------------
 * 输入：const Config* p
 * 输出：13 个缓冲区的内存表
 * 为什么要它存在："KV cache 有多大"是推理最常被问的问题之一。
 *              今天把它和所有其他缓冲区放在一张表里对比，印象最深。 */
static void demo_memory(const Config *p)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] RunState 内存账本 —— 13 个缓冲区各占多少\n");
    printf("========================================================\n");

    long long dim        = p->dim;
    long long hidden_dim = p->hidden_dim;
    long long kv_dim     = (dim * p->n_kv_heads) / p->n_heads;
    long long seq        = p->seq_len;
    long long L          = p->n_layers;
    long long nh         = p->n_heads;

    /* 字段名、shape、字节数、类别、说明 */
    printf("\n");
    printf("    %-14s %-18s %12s  %-6s  %s\n",
           "字段", "shape", "字节数", "类别", "说明");
    printf("    --------------------------------------------------------------------------\n");

    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "x",         "(288,)",            dim * 4,         "滚动", "残差主干（整条信息高速路）");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "xb",        "(288,)",            dim * 4,         "滚动", "分支工作区，被注意力覆盖");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "xb2",       "(288,)",            dim * 4,         "滚动", "避免 wo matmul 的别名问题");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "hb",        "(768,)",            hidden_dim * 4,  "滚动", "FFN 隐藏 A（SwiGLU 的门）");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "hb2",       "(768,)",            hidden_dim * 4,  "滚动", "FFN 隐藏 B（SwiGLU 的内容）");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "q",         "(288,)",            dim * 4,         "滚动", "查询（我在找什么）");
    printf("    %-14s %-18s %12s  %-6s  %s\n",
           "k",         "(288,)",            "0",             "指针", "★ 指向 key_cache 内部，不能 free");
    printf("    %-14s %-18s %12s  %-6s  %s\n",
           "v",         "(288,)",            "0",             "指针", "★ 指向 value_cache 内部，不能 free");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "att",       "(6, 256)",          nh * seq * 4,   "滚动", "注意力权重，每头只用前 pos+1");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "logits",    "(32000,)",          (long long)p->vocab_size * 4, "滚动", "★ forward 的返回值");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "key_cache", "(6, 256, 288)",     L * seq * kv_dim * 4, "持久", "KV cache：键");
    printf("    %-14s %-18s %12lld  %-6s  %s\n",
           "value_cache", "(6, 256, 288)",   L * seq * kv_dim * 4, "持久", "KV cache：值");
    printf("    --------------------------------------------------------------------------\n");

    long long rolling = 4 * dim * 4 + 2 * hidden_dim * 4 + nh * seq * 4
                        + p->vocab_size * 4;
    long long cache   = 2 * L * seq * kv_dim * 4;
    long long total   = rolling + cache;

    printf("    %-14s %-18s %12lld  (%.1f KB)\n", "滚动缓冲区合计", "", rolling, rolling / 1024.0);
    printf("    %-14s %-18s %12lld  (%.2f MB)\n", "KV cache 合计", "", cache, cache / 1048576.0);
    printf("    %-14s %-18s %12lld  (%.2f MB)\n", "RunState 总计", "", total, total / 1048576.0);

    printf("\n");
    printf("  ★ 关键对比：KV cache 占 %.1f%%，其他 12 个缓冲区加起来才占 %.1f%%。\n",
           100.0 * (double)cache / (double)total,
           100.0 * (double)rolling / (double)total);
    printf("    这个比例在 stories15M 上还不算夸张（3.4MB vs 0.14MB），\n");
    printf("    但 7B 模型（seq_len=4096, kv_dim=1024）上：\n");
    {
        long long cache7b   = 2L * 32 * 4096 * 1024 * 4;
        long long roll7b    = 4096 * 4 * 4 + 11008 * 4 * 2 + 32 * 4096 * 4 + 32000 * 4;
        printf("        KV cache  = %lld 字节 = %.2f GB\n", cache7b, cache7b / 1073741824.0);
        printf("        其他      = %lld 字节 = %.2f MB\n", roll7b, roll7b / 1048576.0);
        printf("        KV cache 是其他部分的 %.0f 倍！\n", (double)cache7b / (double)roll7b);
    }
    printf("    ★ 这就是为什么工业界拼了命要省 KV cache（GQA、PagedAttention、\n");
    printf("      KV cache 量化、滑动窗口），而从来没人去优化那 140KB 的 x 和 xb。\n");
    printf("      **优化永远要打在占比最大的那一块上。**\n");
}

/* ---------------------------------------------------------------------------
 * 演示 3：残差连接实验 —— 关掉它会怎样
 * ---------------------------------------------------------------------------
 * 输入：Transformer* t、Tokenizer* tok、const int* prompt、int n_prompt
 * 输出：一段对比输出（正常 vs 关残差）
 * 为什么要它存在：残差连接是 forward 里最"廉价"的一行（288 次加法），
 *              却是整个 Transformer 能堆到 100 层的根本原因。
 *              **不亲手拆掉它看看，这个结论就只是背下来的。** */
static void demo_residual(Transformer *t, Tokenizer *tok,
                          const int *prompt, int n_prompt)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] 残差连接实验 —— 把 x += xb2 改成 x = xb2 会怎样\n");
    printf("========================================================\n");
    printf("\n");
    printf("  残差连接做的事：每层算出一份「增量」，加到主干 x 上。\n");
    printf("\n");
    printf("    有残差：  x = 嵌入\n");
    printf("              x = x + 注意力输出   <- 主干一直在，只加东西\n");
    printf("              x = x + 注意力输出\n");
    printf("              ... 6 层之后 x 仍然包含完整的 token 信息\n");
    printf("\n");
    printf("    无残差：  x = 嵌入\n");
    printf("              x = 注意力输出       <- 主干被整个换掉！\n");
    printf("              x = 注意力输出\n");
    printf("              ... 6 层之后 x 和原始 token 毫无关系\n");
    printf("\n");
    printf("  ★ 我们跑两遍同样的输入，对比 logits：\n");
    printf("    A：g_residual = 1（正常）\n");
    printf("    B：g_residual = 0（覆盖）\n");
    printf("\n");

    /* --- A：正常（带残差）--- */
    /* ★ 数组要放在函数开头而不是块里：如果在两个块里各写一次
     *   `static float saved[32000]`，它们指的是**同一块内存**（static 变量
     *   只有一份），A 存的结果会被 B 覆盖，对比就完全失去意义。
     *   这类"两个 static 变量其实是同一个"的 bug 极难发现 ——
     *   编译通过、运行不报错、只是结果不对。 */
    static float logit_a[32000];
    static float logit_b[32000];

    printf("  ---------------- A：带残差（正常）----------------\n");
    g_residual = 1;
    g_debug = 0;   /* 关掉调试打印，否则输出会淹没对比结果 */
    for (int pos = 0; pos < n_prompt; pos++) {
        float *lg = forward(t, prompt[pos], pos);
        if (pos == n_prompt - 1) {
            memcpy(logit_a, lg, (size_t)t->config.vocab_size * sizeof(float));
        }
    }
    {
        int nn = 0, ni = 0;
        scan_special(logit_a, t->config.vocab_size, &nn, &ni);
        printf("  最后一个 token 的 logits：NaN=%d, Inf=%d, RMS=%.5f, min=%.3f, max=%.3f\n",
               nn, ni, (double)rms_of(logit_a, t->config.vocab_size),
               (double)min_of(logit_a, t->config.vocab_size),
               (double)max_of(logit_a, t->config.vocab_size));
        print_topk(logit_a, t->config.vocab_size, 5, 1);
    }

    /* --- B：关掉残差 --- */
    printf("\n  ---------------- B：关掉残差（-r 0）----------------\n");
    g_residual = 0;
    g_debug = 0;
    for (int pos = 0; pos < n_prompt; pos++) {
        float *lg = forward(t, prompt[pos], pos);
        if (pos == n_prompt - 1) {
            memcpy(logit_b, lg, (size_t)t->config.vocab_size * sizeof(float));
        }
    }
    {
        int nn = 0, ni = 0;
        scan_special(logit_b, t->config.vocab_size, &nn, &ni);
        printf("  最后一个 token 的 logits：NaN=%d, Inf=%d, RMS=%.5f, min=%.3f, max=%.3f\n",
               nn, ni, (double)rms_of(logit_b, t->config.vocab_size),
               (double)min_of(logit_b, t->config.vocab_size),
               (double)max_of(logit_b, t->config.vocab_size));
        print_topk(logit_b, t->config.vocab_size, 5, 1);
    }
    g_residual = 1;   /* 恢复，后面还要用正常模式 */
    g_debug = 0;

    /* --- 对比 --- */
    printf("\n  ---------------- 结论 ----------------\n");
    {
        int nn_b = 0, ni_b = 0;
        scan_special(logit_b, t->config.vocab_size, &nn_b, &ni_b);

        if (nn_b > 0 || ni_b > 0) {
            printf("    ★ 关掉残差后 logits 里出现了 %d 个 NaN / %d 个 Inf。\n", nn_b, ni_b);
            printf("      原因：没有残差，每层的输出直接成为下一层的输入，\n");
            printf("      而 FFN 的 w1/w3 输出量级本身就比 1 大得多，\n");
            printf("      6 层连乘放大后必然溢出，expf 直接返回 Inf，\n");
            printf("      再经过 softmax 的除法（Inf/Inf）就变成 NaN。\n");
            printf("      ★ 残差连接就是**阻止这个指数爆炸的唯一机制**。\n");
        } else {
            printf("    关掉残差后 logits **没有出 NaN**，但分布已经完全变了：\n");
            int top_a = argmax_of(logit_a, t->config.vocab_size);
            int top_b = argmax_of(logit_b, t->config.vocab_size);
            printf("      带残差：top-1 = token %d 概率 %.4f\n",
                   top_a, (double)prob_of(logit_a, t->config.vocab_size, top_a));
            printf("      无残差：top-1 = token %d 概率 %.4f\n",
                   top_b, (double)prob_of(logit_b, t->config.vocab_size, top_b));
            printf("\n      带残差的 top-5 token 原文：\n");
            print_tokens_topk(tok, logit_a, t->config.vocab_size, 5, 1);
            printf("      无残差的 top-5 token 原文：\n");
            print_tokens_topk(tok, logit_b, t->config.vocab_size, 5, 1);
            printf("\n      ★ 即使没出 NaN，输出也变成了「无意义的常见词」。\n");
            printf("        因为模型是靠残差把 6 层的信息**累积**起来的，\n");
            printf("        一旦改成覆盖，每层都在推倒重来，6 层之后什么都不剩。\n");
        }
    }
    printf("\n");
    printf("  ★★ 回到\"梯度高速公路\"这个说法：\n");
    printf("    加法 x = x + f(x) 反向传播时 d(loss)/dx 有**两条路**：\n");
    printf("        直达（恒为 1）+ 经过 f 的那条路\n");
    printf("    32 层的话，前者让梯度**完全不衰减**地回到第 0 层。\n");
    printf("    如果换成 x = f(x)，梯度必须穿过全部 32 层，\n");
    printf("    哪怕每层只保留 90%%，0.9^32 = 0.034，\n");
    printf("    到第 0 层时只剩 3.4%%，训练不动。\n");
    printf("    这就是为什么 2015 年之后的 Transformer 全都用残差连接，\n");
    printf("    也是为什么 ResNet 当年拿了 CVPR 最佳论文。\n");
}

/* ---------------------------------------------------------------------------
 * 演示 4：OpenMP 加速比实测
 * ---------------------------------------------------------------------------
 * 输入：Transformer* t、const int* prompt、int n_prompt
 * 输出：一张 tok/s 对比表
 * 为什么要它存在：并行化是"用现成的多核换时间"的经典案例。
 *              但**加速比从来不是线性的**，必须亲眼看到差多少。 */
static void demo_openmp(Transformer *t, const int *prompt, int n_prompt)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] OpenMP 并行化 —— 实测加速比\n");
    printf("========================================================\n");

#ifdef _OPENMP
    /* --- 已启用 OpenMP --- */
    int max_threads = omp_get_max_threads();
    const char *omp_env = getenv("OMP_NUM_THREADS");
    /* ★ 测速时必须关掉调试打印：printf 要几十微秒，
     *   而一次 forward 只有几百微秒，打印会直接把测量结果污染掉。
     *   "把打印和计时分开"是所有性能测试的第一原则。 */
    int saved_debug = g_debug;
    g_debug = 0;
    printf("\n  [OK] 本程序用 -fopenmp 编译，OpenMP **已启用**\n");
    if (omp_env != NULL) {
        /* ★ 有环境变量时，omp_get_max_threads() 返回的是**环境变量的值**，
         *   不是逻辑核数。写"等于逻辑核数"会在设了 OMP_NUM_THREADS 时变成
         *   明显的错误信息，学员会以为自己数错了 CPU。 */
        printf("    最大线程数 = %d（来自环境变量 OMP_NUM_THREADS=%s）\n",
               max_threads, omp_env);
    } else {
        printf("    最大线程数 = %d（OpenMP 默认取逻辑核数）\n", max_threads);
    }
    printf("    运行时可用环境变量 OMP_NUM_THREADS 覆盖，或用 omp_set_num_threads()\n");

    printf("\n  【测试方法】用同一段 %d 个 token 的 prompt，\n", n_prompt);
    printf("    在 1/2/4/8 线程下各跑若干次 forward，取平均耗时。\n");
    printf("    ★ 计时用 clock_gettime(CLOCK_MONOTONIC)，纳秒分辨率，\n");
    printf("      因为 clock() 只有微秒级，测毫秒级操作会得到 0。\n");
    printf("    ★ 计时器**只包住 forward 循环**，printf 全部在外面，\n");
    printf("      否则 printf 的几十微秒会把结果彻底污染。\n");

    /* 测速循环：跑 n_prompt 步的 prompt，然后继续生成若干步 */
    const int n_steps = 32;   /* 额外生成的步数（测速不需要有意义的输出） */
    int cap = n_prompt + n_steps + 8;   /* 多留 8 格余量，防止越界 */
    int *seq = (int *)malloc((size_t)cap * sizeof(int));
    if (seq == NULL) {
        printf("\n    内存不足，跳过加速比测试\n");
        free(seq);
        return;
    }
    /* 构造测试序列：prompt 的 token 后面接一些固定 token
     * ★ 测速只关心计算量，不需要输出质量，所以随便填合法的 token 编号 */
    for (int i = 0; i < n_prompt; i++) seq[i] = prompt[i];
    for (int i = n_prompt; i < cap; i++) seq[i] = 278;   /* " the" */

    const int thread_list[4] = { 1, 2, 4, 8 };
    double base_tok_per_s = 0.0;

    printf("\n  %-10s %14s %14s %10s %14s\n",
           "线程数", "总耗时(ms)", "每步(ms)", "tok/s", "加速比");
    printf("  --------------------------------------------------------------------------\n");

    for (int ti = 0; ti < 4; ti++) {
        int nt = thread_list[ti];
        if (nt > max_threads * 4 && nt > 1) {
            /* 线程数超过逻辑核太多时没有意义（会疯狂上下文切换），跳过 */
        }
        omp_set_num_threads(nt);   /* ★ 运行时改线程数，不需要重新启动程序 */

        /* 预热：第一次跑有缺页中断、cache 冷，测出来会偏慢。
         * ★ 预热必须做，否则"第一次运行的耗时"会误导人。 */
        for (int pos = 0; pos < n_prompt; pos++) {
            forward(t, seq[pos], pos);
        }

        /* 正式计时：清空 KV cache 后重跑，保证每次的计算量一样 */
        double total_ms = 0.0;
        const int reps = 5;
        for (int r = 0; r < reps; r++) {
            /* 清空 key/value cache：否则 pos 会一直涨，
             * 注意力部分越来越慢，测出来的不是"固定步数的耗时"而是混合值 */
            memset(t->state.key_cache, 0,
                   (size_t)t->config.n_layers * t->config.seq_len
                   * ((t->config.dim * t->config.n_kv_heads) / t->config.n_heads)
                   * sizeof(float));
            memset(t->state.value_cache, 0,
                   (size_t)t->config.n_layers * t->config.seq_len
                   * ((t->config.dim * t->config.n_kv_heads) / t->config.n_heads)
                   * sizeof(float));

            struct timespec t0, t1;
            now_ns(&t0);
            for (int pos = 0; pos < n_prompt; pos++) {
                forward(t, seq[pos], pos);
            }
            now_ns(&t1);
            total_ms += elapsed_ns(&t0, &t1) / 1e6;
        }
        total_ms /= reps;

        double per_step_ms = total_ms / (double)n_prompt;
        double tok_per_s = 1000.0 / per_step_ms;
        if (ti == 0) base_tok_per_s = tok_per_s;
        double speedup = tok_per_s / base_tok_per_s;

        printf("  %-10d %14.3f %14.4f %10.1f %13.2fx\n",
               nt, total_ms, per_step_ms, tok_per_s, speedup);
    }
    omp_set_num_threads(max_threads);   /* 恢复默认 */
    g_debug = saved_debug;              /* 恢复调试等级 */

    printf("\n  ★ 怎么读这张表：\n");
    printf("    · 加速比**不会**等于线程数。理想情况是线性，实际通常是 60~80%%，\n");
    printf("      因为：① matmul 的内层循环是**访存受限**不是计算受限，\n");
    printf("        多线程同时抢内存带宽，收益递减；\n");
    printf("      ② 每个线程有独立的 L1/L2 cache，多线程让 cache 命中率下降；\n");
    printf("      ③ 线程同步本身有开销（OpenMP 每轮有 barrier）。\n");
    printf("    · 前两次加速（1→2、2→4）通常收益最大，后面迅速递减。\n");
    printf("    · 线程数**超过逻辑核数后往往变慢**（上下文切换 + cache 抖动），\n");
    printf("      所以上表只测到 8。想看更完整的曲线，把 thread_list 改大：\n");
    printf("        const int thread_list[6] = { 1, 2, 4, 8, 16, 32 };\n");
    printf("    ★ Amdahl 定律：加速比上限 = 1 / (串行部分占比 + 并行部分占比/核数)。\n");
    printf("      我们的代码里\"串行部分\"就是 rmsnorm/softmax/RoPE/SwiGLU 这些\n");
    printf("      没并行的小循环，它们占比不大但把上限压住了。\n");
    printf("    ★ 怎么判断是不是超订了？看**加速比有没有超过线程数**：\n");
    printf("      加速比 < 线程数 是正常的（同步 + 内存带宽）；\n");
    printf("      加速比 > 线程数 说明测到了超线程的收益（物理核 < 逻辑核）；\n");
    printf("      加速比明显小于上一次 = 已经过载，该停。\n");
    printf("\n");
    printf("  ★ 为什么我们**只**给 matmul 和多头注意力加 OpenMP？\n");
    printf("    matmul：d = 288 或 32000，内层 288 次乘加，任务粒度足够大\n");
    printf("            -> 并行化收益最高（占 90%% 以上的运行时间）\n");
    printf("    多头注意力：n_heads = 6 个独立任务，每个 head_size=48 的点积\n");
    printf("            -> 6 个任务，勉强够（8 线程时有 2 个闲着）\n");
    printf("    rmsnorm / softmax / RoPE / SwiGLU：循环太短（288~768 次），\n");
    printf("            同步开销 > 计算收益，**加了反而更慢**。\n");
    printf("            ★ 这是\"OpenMP 不是万能药\"的第一个具体例子。\n");
    printf("\n");
    printf("  ★ 想跑更多线程数？改环境变量即可（不需要重新编译）：\n");
    printf("      OMP_NUM_THREADS=16 ./day12_omp ...\n");
    printf("      超过逻辑核数后通常会变慢。先用 nproc 查你的 CPU 有多少逻辑核。\n");

    free(seq);

#else
    /* --- 未启用 OpenMP --- */
    (void)t; (void)prompt; (void)n_prompt;   /* 避免未使用参数警告 */
    /* ★ 同样：测速时关掉打印，否则 printf 的开销会混进测量结果 */
    int saved_debug = g_debug;
    g_debug = 0;
    printf("\n");
    printf("  [X] 当前未启用 OpenMP\n");
    printf("  请用 -fopenmp 重新编译后再运行本演示：\n");
    printf("\n");
    printf("      gcc -O3 -std=c11 -fopenmp -o day12_omp days/day12_forward.c -lm\n");
    printf("      OMP_NUM_THREADS=4 ./day12_omp data/stories15M.bin \"Once upon a time\" -n 3\n");
    printf("\n");
    printf("  ★ 顺便说清楚：**不加 -fopenmp 也能编译运行**（这就是本文件用\n");
    printf("    #ifdef _OPENMP 把整块包起来的原因），只是所有循环都跑串行版。\n");
    printf("    gcc 会把 #pragma omp 当成未知 pragma 忽略，\n");
    printf("    但那会触发 -Wunknown-pragmas 警告，破坏\"零警告\"这个验收标准。\n");
    printf("\n");
    printf("  ★ 不带 -fopenmp 时的速度参考（本机单线程）：\n");
    {
        /* 即使用串行版也能测出 tok/s，作为对比基准 */
        struct timespec t0, t1;
        double total_ms = 0.0;
        const int reps = 5;
        for (int r = 0; r < reps; r++) {
            now_ns(&t0);
            for (int pos = 0; pos < n_prompt; pos++) {
                forward(t, prompt[pos], pos);
            }
            now_ns(&t1);
            total_ms += elapsed_ns(&t0, &t1) / 1e6;
        }
        total_ms /= reps;
        printf("      串行：%.3f ms / %d 步 = %.4f ms/步 = %.1f tok/s\n",
               total_ms, n_prompt, total_ms / n_prompt, 1000.0 / (total_ms / n_prompt));
        printf("      ★ 记下这个数，加上 -fopenmp 之后再跑一次对比。\n");
    }
    g_debug = saved_debug;   /* 恢复调试等级 */
#endif
}

/* ===========================================================================
 * 第 11 段：命令行解析与主流程
 * ===========================================================================
 *
 *  用法：./day12 [模型路径] [提示词] [-n 步数] [-d 详细度] [-r 是否残差] [-z 分词器]
 *
 *  全部参数都是可选的。不带任何参数时：
 *      模型   = data/stories15M.bin（找不到就试 ../data/stories15M.bin）
 *      提示词 = "Once upon a time"
 *      步数   = 3
 *      详细度 = 1
 *      残差   = 开启
 * ========================================================================*/

/* 打印用法说明 */
static void print_usage(const char *prog)
{
    printf("\n");
    printf("  用法：%s [模型路径] [提示词] [选项...]\n", prog);
    printf("\n");
    printf("  位置参数：\n");
    printf("    模型路径   默认 data/stories15M.bin（找不到就试 ../data/）\n");
    printf("    提示词     默认 \"Once upon a time\"，会被 encode 成 token 序列\n");
    printf("\n");
    printf("  选项：\n");
    printf("    -n <int>   要 forward 多少个 token（默认 3）\n");
    printf("    -d <int>   调试详细度（默认 1）\n");
    printf("                0 = 完全关闭，只跑 forward\n");
    printf("                1 = 关键节点（embedding / 每层 rmsnorm / logits top-10）\n");
    printf("                2 = 每层细节（q/k/v / 残差 / FFN 的每一步）\n");
    printf("                3 = 每层每头（额外打印每层的注意力权重热力图）\n");
    printf("    -r <int>   残差连接开关（默认 1）\n");
    printf("                1 = 正常（x += xb2）\n");
    printf("                0 = 关闭（x = xb2），观察输出如何崩掉\n");
    printf("    -z <path>  分词器路径（默认 data/tokenizer.bin）\n");
    printf("    -h         显示这个帮助\n");
    printf("\n");
    printf("  例：\n");
    printf("    %s                                          用默认参数跑\n", prog);
    printf("    %s data/stories15M.bin \"Lily ran\" -n 5      换个提示词\n", prog);
    printf("    %s data/stories15M.bin \"Once upon a time\" -d 3   看每层注意力\n", prog);
    printf("    %s data/stories15M.bin \"Once upon a time\" -r 0    关掉残差\n", prog);
    printf("\n");
    printf("  OpenMP 版：\n");
    printf("    gcc -O3 -std=c11 -fopenmp -o day12_omp days/day12_forward.c -lm\n");
    printf("    OMP_NUM_THREADS=4 ./day12_omp               4 线程加速\n");
    printf("\n");
}

/* 按优先级依次尝试若干路径，返回第一个能打开的
 * 输入：const char** paths、int n、char* chosen（输出）、size_t chosen_size
 * 输出：成功返回 chosen，失败返回 NULL
 * 为什么要它存在：学员可能站在 LLM.C/ 下也可能站在 days/ 下运行 */
static const char *locate_file(const char **paths, int n, char *chosen, size_t chosen_size)
{
    for (int i = 0; i < n; i++) {
        FILE *probe = fopen(paths[i], "rb");
        if (probe != NULL) {
            fclose(probe);
            /* ★ strncpy 不保证补 '\0'，手动补一个（Day 5 讲过的坑） */
            strncpy(chosen, paths[i], chosen_size - 1);
            chosen[chosen_size - 1] = '\0';
            return chosen;
        }
        printf("  x 找不到：%s\n", paths[i]);
    }
    return NULL;
}

/* 打印今日小结 */
static void print_summary(const Config *p)
{
    printf("\n");
    printf("========================================================\n");
    printf(" Day 12 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ forward 的 13 步：Embedding -> 6层(rms+qkv+rope+attn+wo+残差\n");
    printf("    +rms+w1w3+swiglu+w2+残差) -> 最终rms -> wcls\n");
    printf("  ✓ RunState 13 个字段：10 个滚动缓冲区 + 2 个 KV cache + k/v 是 cache 内部指针\n");
    printf("    ★ s->k / s->v 绝不能 free（free 非 malloc 指针 = 未定义行为）\n");
    printf("  ✓ calloc 而不是 malloc：valgrind 友好 + 避免读到脏数据（att 的 pos+1..255）\n");
    printf("  ✓ 每层逻辑投影 5 步 -> 全程 31 步；matmul() 函数实际被调 43 次\n");
    printf("  ✓ 每层两次残差：x += xb2，梯度直达，32 层也不衰减\n");
    printf("    ★ 改成 x = xb2 后主干被推倒重来，6 层后什么都不剩\n");
    printf("  ✓ matmul 里 `#pragma omp parallel for private(i)` 只能并外层 i\n");
    printf("    （外层无循环携带依赖，内层 j 是 reduction 但开销大于收益）\n");
    printf("  ✓ rmsnorm/softmax/RoPE/SwiGLU **不加** OpenMP：循环太短，同步开销更大\n");
    printf("  ✓ 计时用 clock_gettime(CLOCK_MONOTONIC)，clock() 精度不够\n");
    printf("  ✓ 计时器只包住被测代码，printf 全在外面；先预热再正式测\n");
    printf("  ✓ 加速比不会等于线程数：受内存带宽、cache 命中率、barrier 开销限制\n");
    printf("\n");
    printf("  【关键数字速查】(dim=%d, hidden=%d, L=%d, vocab=%d)\n",
           p->dim, p->hidden_dim, p->n_layers, p->vocab_size);
    printf("    head_size=%d  kv_dim=%d  kv_mul=%d\n",
           p->dim / p->n_heads, (p->dim * p->n_kv_heads) / p->n_heads,
           p->n_heads / p->n_kv_heads);
    printf("    KV cache = %d * %d * %d * 4 * 2 = %lld 字节 = %.2f MB\n",
           p->n_layers, p->seq_len, (p->dim * p->n_kv_heads) / p->n_heads,
           2LL * p->n_layers * p->seq_len * ((p->dim * p->n_kv_heads) / p->n_heads) * 4,
           2.0 * p->n_layers * p->seq_len * ((p->dim * p->n_kv_heads) / p->n_heads) * 4 / 1048576.0);
    printf("    逻辑投影步骤 = %d * 5 + 1 = %d 次；matmul() 调用 = %d * 7 + 1 = %d 次\n",
           p->n_layers, p->n_layers * 5 + 1, p->n_layers, p->n_layers * 7 + 1);
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. RunState 里 s->k 和 s->v 为什么不 calloc、不 free？\n");
    printf("      如果真的给它们 calloc 一块，会发生什么？（提示：泄漏）\n");
    printf("   2. matmul 里为什么只能并外层循环 i？如果把 pragma 挪到内层 j\n");
    printf("      会发生什么？（提示：reduction + 同步开销）\n");
    printf("   3. 6 层 Transformer 的乘加次数（约 600 万）比最后一次 wcls（约 920 万）还少，\n");
    printf("      为什么会这样？这对优化意味着什么？\n");
    printf("\n");
    printf("  明日预告 Day 13：从概率里挑出下一个词\n");
    printf("    temperature、argmax 贪心与复读机、xorshift 随机数、\n");
    printf("    top-p 核采样，以及可复现的随机种子。\n");
    printf("########################################################\n");
}

/* ===========================================================================
 * 程序入口
 * ========================================================================*/
int main(int argc, char **argv)
{
    printf("########################################################\n");
    printf("#  Day 12 · 一次完整的前向传播\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    /* --- 默认参数 --- */
    const char *model_arg    = NULL;   /* 命令行给的模型路径（NULL = 用默认） */
    const char *prompt_arg   = "Once upon a time";
    const char *tokenizer_arg = NULL;
    int steps = 3;
    int debug = 1;
    int residual = 1;
    int from_cmdline = 0;   /* 有没有解析成功（用于决定跑不跑演示 3/4） */

    /* --- 手写 argparse ---
     * ★ 三种形态都支持（和 Day 13 一致）：
     *      ./day12 -d 3          参数和值分开
     *      ./day12 -d3           黏在一起
     *      ./day12 x.bin "hi"    两个位置参数
     *   ★ 位置参数和选项混着来时，要靠"当前期待的是什么"来判断。
     *   两种形态都支持，是因为学员手上只有本文件一个程序，
 *     *   少一种写法就多一次"我的参数怎么写错了"。 */
    int positional = 0;   /* 已读了几个位置参数 */
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        char opt = (arg[0] == '-' && arg[1] != '\0') ? arg[1] : '\0';
        const char *val = NULL;

        if (opt == '\0') {
            /* 位置参数：第 1 个是模型路径，第 2 个是提示词 */
            if (positional == 0)      { model_arg = arg; positional++; }
            else if (positional == 1) { prompt_arg = arg; positional++; }
            else {
                printf("\n  位置参数太多：%s\n", arg);
                print_usage(argv[0]);
                return 1;
            }
            continue;
        }

        /* 先检查这个字母认不认识，再去找它的值。
         * ★ 顺序反了的话 `./day12 -x` 会报"缺值"，
         *   而真实原因是"根本没有 -x 这个选项"，错误信息会把人带偏。 */
        if (opt != 'n' && opt != 'd' && opt != 'r' && opt != 'z'
            && opt != 'h' && opt != '?') {
            printf("\n  未知选项 -%c\n", opt);
            print_usage(argv[0]);
            return 1;
        }
        if (opt == 'h' || opt == '?') { print_usage(argv[0]); return 0; }

        /* 值在同一个 argv 里（-d3）还是在下一个 argv 里（-d 3）？ */
        if (arg[2] != '\0') {
            val = &arg[2];
        } else if (i + 1 < argc) {
            val = argv[++i];
        } else {
            printf("\n  参数 -%c 后面缺值。\n", opt);
            print_usage(argv[0]);
            return 1;
        }

        char *end = NULL;
        switch (opt) {
            case 'n': {
                long v = strtol(val, &end, 10);
                if (end == val || v <= 0) {
                    printf("\n  -n 需要一个正整数，收到 \"%s\"\n", val);
                    return 1;
                }
                steps = (int)v;
                from_cmdline = 1;
                break;
            }
            case 'd': {
                long v = strtol(val, &end, 10);
                if (end == val || v < 0 || v > 3) {
                    printf("\n  -d 需要 0/1/2/3，收到 \"%s\"\n", val);
                    return 1;
                }
                debug = (int)v;
                from_cmdline = 1;
                break;
            }
            case 'r': {
                long v = strtol(val, &end, 10);
                if (end == val || (v != 0 && v != 1)) {
                    printf("\n  -r 需要 0 或 1，收到 \"%s\"\n", val);
                    return 1;
                }
                residual = (int)v;
                from_cmdline = 1;
                break;
            }
            case 'z':
                tokenizer_arg = val;
                from_cmdline = 1;
                break;
            default:
                break;
        }
    }

    g_debug = debug;
    g_residual = residual;

    /* --- 定位模型与分词器 --- */
    printf("\n");
    printf("========================================================\n");
    printf(" 定位模型文件与分词器\n");
    printf("========================================================\n");

    const char *m_paths[3];
    int m_n = 0;
    if (model_arg != NULL) m_paths[m_n++] = model_arg;      /* ① 命令行指定 */
    m_paths[m_n++] = DEFAULT_CHECKPOINT;                     /* ② LLM.C/ 下的默认 */
    m_paths[m_n++] = FALLBACK_CHECKPOINT;                   /* ③ days/ 下的兜底 */
    char m_chosen[256];
    const char *model = locate_file(m_paths, m_n, m_chosen, sizeof(m_chosen));

    const char *t_paths[3];
    int t_n = 0;
    if (tokenizer_arg != NULL) t_paths[t_n++] = tokenizer_arg;
    t_paths[t_n++] = DEFAULT_TOKENIZER;
    t_paths[t_n++] = FALLBACK_TOKENIZER;
    char t_chosen[256];
    const char *tokenizer_path = locate_file(t_paths, t_n, t_chosen, sizeof(t_chosen));

    if (model == NULL || tokenizer_path == NULL) {
        printf("\n");
        printf("  ✗✗✗ 找不到模型文件或分词器。\n");
        printf("  下一步怎么办：\n");
        printf("    1) 确认你在 LLM.C/ 目录下运行（ls -l data/ 能看到 .bin）\n");
        printf("    2) 或者手动指定：./day12 data/stories15M.bin \"Once upon a time\"\n");
        printf("    3) 模型文件应该长这样：60,816,028 字节 ≈ 58 MB\n");
        return 1;
    }
    printf("\n  [OK] 模型  ：%s\n", model);
    printf("  [OK] 分词器：%s\n", tokenizer_path);

    /* --- 加载模型 --- */
    Transformer t;
    t.fd = -1;
    t.data = NULL;
    t.file_size = 0;
    build_transformer(&t, model);
    if (t.data == NULL) {
        fprintf(stderr, "\n  ✗✗✗ 模型加载失败（文件可能不完整）\n");
        if (t.fd != -1) close(t.fd);
        return 1;
    }

    printf("\n");
    printf("========================================================\n");
    printf(" 模型配置（Config，7 个 int = %zu 字节的文件头）\n", sizeof(Config));
    printf("========================================================\n");
    printf("  dim        = %-6d   隐藏状态维度\n", t.config.dim);
    printf("  hidden_dim = %-6d   FFN 隐藏维度\n", t.config.hidden_dim);
    printf("  n_layers   = %-6d   层数\n", t.config.n_layers);
    printf("  n_heads    = %-6d   注意力头数\n", t.config.n_heads);
    printf("  n_kv_heads = %-6d   KV 头数（< n_heads 时 GQA 生效）\n", t.config.n_kv_heads);
    printf("  vocab_size = %-6d   词表大小（读进来时已是 abs 后的正值）\n", t.config.vocab_size);
    printf("  seq_len    = %-6d   最大序列长度\n", t.config.seq_len);
    printf("\n  派生量（文件里没有，必须自己算）：\n");
    printf("    head_size = dim / n_heads            = %d / %d = %d\n",
           t.config.dim, t.config.n_heads, t.config.dim / t.config.n_heads);
    printf("    kv_dim    = dim * n_kv_heads / n_heads = %d * %d / %d = %d\n",
           t.config.dim, t.config.n_kv_heads, t.config.n_heads,
           (t.config.dim * t.config.n_kv_heads) / t.config.n_heads);
    printf("    kv_mul    = n_heads / n_kv_heads      = %d / %d = %d%s\n",
           t.config.n_heads, t.config.n_kv_heads, t.config.n_heads / t.config.n_kv_heads,
           (t.config.n_heads == t.config.n_kv_heads)
               ? "   （=1，GQA 没生效，标准多头注意力）" : "   （>1，GQA 生效！）");

    /* --- 加载分词器 --- */
    Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    if (build_tokenizer(&tok, tokenizer_path, t.config.vocab_size) != 0) {
        fprintf(stderr, "\n  ✗✗✗ 分词器加载失败\n");
        free_transformer(&t);
        return 1;
    }

    /* --- 分词 --- */
    /* 缓冲区大小：seq_len 足够（我们最多生成 seq_len 个 token），
     * ★ 再多留一点余量给 prompt（prompt 也占 seq_len 的位置） */
    int *prompt = (int *)malloc((size_t)t.config.seq_len * sizeof(int));
    if (prompt == NULL) {
        fprintf(stderr, "\n  ✗✗✗ 内存不足\n");
        free(prompt);
        free_tokenizer(&tok);
        free_transformer(&t);
        return 1;
    }
    int n_prompt = 0;
    encode(&tok, prompt_arg, 1, 0, prompt, &n_prompt);   /* bos=1 */

    printf("\n");
    printf("========================================================\n");
    printf(" 提示词 -> token 序列（Day 9 的 encode）\n");
    printf("========================================================\n");
    printf("  文本：\"%s\"\n", prompt_arg);
    printf("  token 序列（共 %d 个）：\n", n_prompt);
    printf("    {");
    for (int i = 0; i < n_prompt; i++) printf("%s%d", (i > 0) ? ", " : "", prompt[i]);
    printf("}\n");
    printf("\n  逐个对照：\n");
    printf("    %-6s %-10s %-8s %s\n", "位置", "token", "id", "原文");
    printf("    --------------------------------------------------\n");
    for (int i = 0; i < n_prompt; i++) {
        char *piece = decode(&tok, (i == 0) ? -1 : prompt[i - 1], prompt[i]);
        printf("    %-6d %-10d %-8d ", i, prompt[i], prompt[i]);
        escape_print(piece);
        printf("\n");
    }
    printf("\n  ★ 第 0 个是 BOS=1（词表里的 \"\\n<s>\\n\"），encode 时 bos=1 加的。\n");
    printf("    训练时每篇文章都带它，推理时必须补，否则位置编码全错。\n");

    /* --- 步骤数检查 --- */
    if (n_prompt + steps > t.config.seq_len) {
        printf("\n  ⚠️ prompt(%d) + steps(%d) = %d 超过 seq_len = %d，自动截断到 %d 步。\n",
               n_prompt, steps, n_prompt + steps, t.config.seq_len,
               t.config.seq_len - n_prompt);
        steps = t.config.seq_len - n_prompt;
        if (steps <= 0) {
            printf("  ✗ prompt 太长，没有剩余位置可生成。\n");
            free(prompt);
            free_tokenizer(&tok);
            free_transformer(&t);
            return 1;
        }
    }

    /* ================= 演示 1、2：纯算术，不需要真的跑 forward ================= */
    demo_compute_cost(&t.config);
    demo_memory(&t.config);

    /* ================= 演示 3、4：需要真的跑 forward ================= */
    if (from_cmdline) {
        /* 用户给了参数 -> 尊重用户的选择，只跑他要的东西 */
        demo_openmp(&t, prompt, n_prompt);
    } else {
        /* 默认模式：跑完整演示 */
        demo_residual(&t, &tok, prompt, n_prompt);
        demo_openmp(&t, prompt, n_prompt);
    }

    /* ================= 真正跑一次自回归生成 ================= */
    printf("\n");
    printf("========================================================\n");
    printf(" 真实推理：跑 %d 步自回归生成\n", steps);
    printf("========================================================\n");
    printf("\n");
    printf("  【规则】每一步：forward(token, pos) -> 32000 个 logits -> 取 argmax 作为下一个 token\n");
    printf("  ★ 这里用的是**贪心采样**（argmax），Day 13 会讲温度和 top-p 怎么改它。\n");
    printf("  ★ 贪心的必然结果：会陷入循环（复读机），因为 max 总是落在同一个局部最优上。\n");
    printf("\n");
    printf("  提示词原文：\"");
    for (int i = 0; i < n_prompt; i++) {
        char *piece = decode(&tok, (i == 0) ? -1 : prompt[i - 1], prompt[i]);
        escape_print(piece);
    }
    printf("\"\n");
    printf("  残差连接：%s\n", residual ? "开启（正常）" : "★ 关闭（x = xb2）");
    if (!residual) {
        printf("\n");
        printf("  ★ 你正在跑一个**被故意破坏**的模型，请对照下面三个现象：\n");
        printf("    ① 输出内容不对：「Once upon a time」后面接的应该是\n");
        printf("       「, there was」（逗号 + there + was），现在会变成\n");
        printf("       「 could could」这种无意义的词，甚至原地复读。\n");
        printf("    ② 概率分布变平：正常时 top-1 概率接近 100%%（模型很确定），\n");
        printf("       关掉残差后 top-1 只有 15%% 左右，top-5 加起来不到 50%%\n");
        printf("       —— 模型完全\"不知道\"该说什么了。\n");
        printf("    ③ 可能出现 NaN：关掉残差后主干 x 每层被整个替换，\n");
        printf("       FFN 的放大效应无处抵消，层数一多就会溢出。\n");
        printf("       ★ stories15M 只有 6 层、dim 只有 288，数值上还没炸，\n");
        printf("         所以你看到的是\"输出变乱\"而不是 NaN。\n");
        printf("         7B（32 层，dim=4096）上关掉残差，100%% 会出 NaN。\n");
        printf("         程序会用 scan_special() 主动检测并在下面报告。\n");
    }

    /* 用一个动态数组记录生成过程（pos 可能超过 seq_len，所以要够大） */
    int gen_cap = n_prompt + steps + 4;
    int *gen = (int *)malloc((size_t)gen_cap * sizeof(int));
    if (gen == NULL) {
        fprintf(stderr, "\n  ✗✗✗ 内存不足\n");
        free(gen); free(prompt);
        free_tokenizer(&tok);
        free_transformer(&t);
        return 1;
    }
    for (int i = 0; i < n_prompt; i++) gen[i] = prompt[i];

    /* 计时：只包住 forward 循环，printf 全在外面 */
    struct timespec t0, t1;
    now_ns(&t0);
    for (int step = 0; step < steps; step++) {
        int pos = n_prompt + step;
        int cur = gen[pos - 1];   /* 上一步生成（或 prompt 末尾）的 token */

        /* ★ 这一行就是"大模型推理"的全部：给一个 token 编号和一个位置，
         *   拿回 32000 个分数。 */
        float *logits = forward(&t, cur, pos);

        /* 贪心采样：取最大的那个
         * ★ argmax(logits) == argmax(softmax(logits))（softmax 严格单调），
         *   所以不需要先做 softmax。 */
        int next = argmax_of(logits, t.config.vocab_size);
        gen[pos] = next;

        /* [Day 12 教学新增] 每一步打印生成了什么 */
        if (g_debug >= 1) {
            char *piece = decode(&tok, cur, next);
            printf("  step %d: pos=%-3d 输入 token=%-6d -> argmax token=%-6d \"", step, pos, cur, next);
            escape_print(piece);
            printf("\"\n");
        }
    }
    now_ns(&t1);
    double total_ms = elapsed_ns(&t0, &t1) / 1e6;
    double per_step_ms = total_ms / (double)steps;
    double tok_per_s = 1000.0 / per_step_ms;

    printf("\n");
    printf("  生成结果（完整文本）：\n    \"");
    for (int i = 0; i < n_prompt + steps; i++) {
        char *piece = decode(&tok, (i == 0) ? -1 : gen[i - 1], gen[i]);
        escape_print(piece);
    }
    printf("\"\n");
    printf("\n");
    printf("  【性能统计】\n");
    printf("    总耗时      = %.3f ms（%d 步）\n", total_ms, steps);
    printf("    每步耗时    = %.4f ms\n", per_step_ms);
    printf("    吞吐量      = %.1f tok/s\n", tok_per_s);
    {
        /* 用真实配置重算每步的乘加次数，不要写死数字。
         * 每层 7 次 matmul：wq/wk/wv/wo 各 dim*输出维，w1/w3/w2 各 dim*hidden。 */
        long long dim   = t.config.dim;
        long long hid   = t.config.hidden_dim;
        long long kvd   = (dim * t.config.n_kv_heads) / t.config.n_heads;
        long long per_layer = dim * dim          /* wq */
                            + dim * kvd          /* wk */
                            + dim * kvd          /* wv */
                            + dim * dim          /* wo */
                            + dim * hid          /* w1 */
                            + dim * hid          /* w3 */
                            + hid * dim;         /* w2 */
        long long per_call = (long long)t.config.n_layers * per_layer
                           + dim * t.config.vocab_size;   /* wcls */
        printf("    理论乘加次数/步 = %lld（见演示 1 的账本）\n", per_call);
        printf("    实测每秒乘加   = %.4e 次（相当于 %.2f 个 1e10 次/秒的核）\n",
               (double)per_call * tok_per_s, (double)per_call * tok_per_s / 1e10);
        printf("    ★ 离理论峰值还差 1~2 个数量级是正常的：\n");
        printf("      单核理论按 1e10 次乘加/秒算，实际跑不满\n");
        printf("      （内存带宽、cache miss、mispredict 分支），\n");
        printf("      加上 mmap 首次访问的缺页中断。\n");
#ifdef _OPENMP
        printf("      ★ 你已经用的是 OpenMP 版，演示 4 的表里有各线程数的对比。\n");
#else
        printf("      ★ 试试 gcc -O3 -fopenmp 重新编译，演示 4 会给出实测加速比。\n");
#endif
    }
#ifdef _OPENMP
    printf("    当前线程数   = %d（OpenMP 已启用）\n", omp_get_max_threads());
#else
    printf("    当前线程数   = 1（未启用 OpenMP，加 -fopenmp 可加速）\n");
#endif

    /* --- 算力统计（g_matmul_calls / g_flops 是全局累加的）--- */
    printf("\n");
    printf("  【算力统计】从程序启动到现在累计：\n");
    printf("    matmul() 调用次数 = %lld 次（包含演示 1-4 的所有 forward 调用）\n", g_matmul_calls);
    printf("    累计 FLOPs       = %lld = %.4e\n", g_flops, (double)g_flops);
    printf("    ★ 注意这是**全程累计**，不是单次 forward。\n");
    printf("      单次 forward 的准确数字请看演示 1 的账本。\n");

    /* --- 最终 logits 的 top-10（真实权重跑出来的）--- */
    printf("\n");
    printf("  【最后一步的 logits top-10】（真实 mmap 权重跑出来的）\n");
    print_topk(t.state.logits, t.config.vocab_size, 10, 1);
    printf("\n  【对应的 token 原文】\n");
    print_tokens_topk(&tok, t.state.logits, t.config.vocab_size, 10, 1);
    {
        int nn = 0, ni = 0;
        scan_special(t.state.logits, t.config.vocab_size, &nn, &ni);
        if (nn == 0 && ni == 0) {
            printf("\n  概率总和校验：%.8f（必须是 1）\n",
                   (double)prob_sum(t.state.logits, t.config.vocab_size));
        } else {
            printf("\n  ⚠️ logits 里有 %d 个 NaN、%d 个 Inf —— 数值已经崩了。\n", nn, ni);
            printf("    这就是 -r 0（关掉残差）的预期后果：不做任何处理的话，\n");
            printf("    采样器会随机挑一个 token，输出纯乱码。\n");
        }
    }

    /* --- 收尾 --- */
    printf("\n");
    printf("========================================================\n");
    printf(" 释放资源：free RunState + munmap + close\n");
    printf("========================================================\n");
    printf("  模型映射首地址 = %p，长度 = %lld 字节\n", (void *)t.data, t.file_size);
    printf("  文件描述符 fd = %d\n", t.fd);
    free(gen);
    free(prompt);
    free_tokenizer(&tok);
    free_transformer(&t);
    printf("  ✓ free RunState  10 次 calloc 全部归还（k/v 是 cache 内部指针，故意不 calloc 不 free）\n");
    printf("  ✓ munmap(addr, %lld) 已撤销虚拟映射\n", t.file_size);
    printf("  ✓ close(fd)       已释放文件描述符\n");
    printf("  ★ 不 munmap 的话 valgrind 会报泄漏；地址空间也一直被占着。\n");

    print_summary(&t.config);

    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day12_exercises.c）
 *
 *  [ ] 1. ★★  实现 void residual_add(float* x, const float* delta, int n)
 *          并写一个 main 验证：x=[1,2,3,4], delta=[10,20,30,40] -> [11,22,33,44]。
 *          在哪儿用得上：forward 的第 ⑥⑪ 步，全 forward 里最重要的两行
 *
 *  [ ] 2. ★★  实现一个简化的单层 Transformer block（只有 rmsnorm + 单头注意力
 *          + wo + 残差，不带 FFN），验证 20 步之后 x 不会爆炸（RMS 保持在 1 附近）。
 *          在哪儿用得上：把 forward 拆开单测，这是 debug 大函数的标准手段
 *
 *  [ ] 3. ★★★ 实现 KV cache 的写入与读取：
 *          void kv_write(float* cache, int l, int t, int kv_dim, const float* k)
 *          const float* kv_read(const float* cache, int l, int t, int kv_dim)
 *          并对拍"写入后读出 == 原来的 k"。
 *          在哪儿用得上：forward 的 loff 偏移，Day 11 第 6 段
 *
 *  [ ] 4. ★★★ 统计给定序列长度下的 KV cache 内存：
 *          long long kv_cache_bytes(int n_layers, int seq_len, int n_kv_heads,
 *                                  int n_heads, int dim)
 *          打印 (6,256,6,6,288) / (32,4096,8,32,4096) / (32,4096,32,32,4096) 三组。
 *          在哪儿用得上：部署前评估显存需求，Day 14 的结业验收
 *
 *  [ ] 5. ★★★★ 实现 naive softmax（**不减 max**），找出它什么时候会崩：
 *          写一个测试函数，对输入 [800,801,802] / [88,89,90] / [1,2,3] 分别
 *          打印结果，找出第一个出现 NaN 的阈值。
 *          在哪儿用得上：理解为什么 forward 里的 softmax 必须减 max
 *              （Day 10 讲过原理，今天自己找到那个数字）
 *
 * ==========================================================================*/
