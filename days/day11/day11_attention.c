/* ============================================================================
 *  Day 11 · 词与词之间怎么互相"看见"
 *  ---------------------------------------------------------------------------
 *  ★ 这门课不是"把一个别人写好的大项目拆开来逐行解释"。
 *    每天的顺序固定是五步，今天按这个顺序走：
 *        ① 是什么           —— 注意力在计算机里到底长什么样
 *        ② 为什么需要       —— 没有它会发生什么、会坏在哪
 *        ③ 为什么是这种形式
 *        ④ 用 C 手写出来
 *        ⑤ 它在整体流程里的位置
 *
 *  ============================ 今天的推导链 =============================
 *
 *  --- ② 为什么需要注意力：Day 10 留下的那个洞 ---
 *
 *      Day 10 的 SwiGLU 前馈网络是"每个词各算各的"：
 *          第 3 个词的 FFN 输出 = W2(silu(W1 x₃) ⊙ W3 x₃)
 *      x₃ 里只有第 3 个词自己的信息，它**看不到第 1、2 个词**。
 *      整层做 6 遍，6 遍都是各算各的，词之间永远不交流。
 *
 *      于是一个致命的问题出现了：
 *
 *          "Lily 把它给了 Tom"  里的"它"指谁？
 *          模型只看到"它"这个孤立的一串数字，
 *          要判断它指 Lily 还是 Tom，**必须让词之间互相看见**。
 *
 *      注意力就是干这件事的：让每个词都能看到其他所有词，
 *      并自己决定该关注谁。Transformer 的一切聪明都从这一步开始。
 *
 *  --- ① 是什么：Q / K / V 的三句话（图书馆检索类比）---
 *
 *      你走进图书馆，手里拿着一张写着「量子力学」的检索单。
 *
 *          Q（query，查询） = 我在找什么      ← 你的检索单
 *          K（key，  键）   = 我是什么        ← 每本书封面上的标签
 *          V（value，值）   = 我携带的信息    ← 每本书的正文（真正有用的）
 *
 *      检索三步，就是注意力的全部数学：
 *
 *          ① 打分    scores[t] = (q · k_t) / sqrt(head_size)
 *          ② 归一化  att[t]    = softmax(scores[0..pos])
 *          ③ 混合    out[i]    = Σ_t att[t] * v_t[i]
 *
 *      ★ 两个必须分清的点：
 *        · K 只用来"被打分"，V 只用来"被混合"，所以 wk 和 wv 是
 *          两次独立的投影，不能合成一个矩阵再切片；
 *        · 权重是**软**的：不是"选 1 本扔掉 2 本"，而是
 *          0.60 / 0.27 / 0.13 这样按相关度同时吸收多本书的信息。
 *
 *  --- ③ 为什么必须除以 sqrt(head_size)：不是拍脑袋的魔数 ---
 *
 *      假设 q 和 k 的每个分量均值 0、方差 1，那么
 *          Var(q · k) = head_size      （方差相加）
 *          标准差 = sqrt(head_size)
 *      head_size 越大，dot 越容易跑到 ±20 这种量级；
 *      而一旦所有 score 的差距超过约 20，exp 之后除了最大的那个
 *      其余全是 e^-20 ≈ 2e-9，**softmax 直接饱和成 one-hot**：
 *          · 注意力退化成"只看一个 token"，多头的意义全部消失
 *          · softmax 导数 ∝ p(1-p)，p→1 时导数→0 → 梯度消失
 *      除以 sqrt(head_size) 之后：
 *          标准差 = sqrt(d) / sqrt(d) = 1，与维度无关
 *      （为什么不是除以 d？因为要压到 1 的是**标准差**，不是方差。）
 *      演示 [3] 的 demo_scaling() 会用 head_size = 4/16/64/256/1024
 *      实测点积标准差随维度开方增长。
 *
 *  --- ③ 为什么要多头：不同的头学不同的关系 ---
 *
 *      一维的点积只能表达"一种相似度"。
 *          头 0：语法依赖（找到它的动词）
 *          头 1：主谓一致（找到它的主语）
 *          头 2：共指（找到前面提到的同一个实体）
 *          头 3：相邻位置偏好
 *      而且几乎免费：dim=288 切成 6 个 48 维的头，
 *      参数量 6 × (48×288) = 288×288，和单头一模一样。
 *
 *  --- ③ 为什么还要 GQA：KV cache 是推理时的显存大户 ---
 *
 *      KV cache = n_layers × seq_len × kv_dim × 4 字节 × 2
 *      7B 模型标准多头要 4GB，上下文开到 32K 时变成 32GB。
 *      GQA 让 8 个 Q 头共用 2 组 KV（kv_mul = 32/8 = 4），
 *      **KV cache 直接缩小 4 倍**。代码里只有一行 `h / kv_mul`。
 *
 *  --- ③ 为什么需要 KV Cache：n²/2 次 vs n 次 ---
 *
 *      算第 5 个 token 时，第 0~4 个 token 的 k、v 和算第 0 个 token 时
 *      **完全一样**（同样的 x_b、同样的 wk/wv），朴素实现却一遍遍重算：
 *
 *          每步重算：  1 + 2 + ... + n = n²/2 次投影
 *          用 cache： 每步只算当前这一个 = n 次投影
 *          n = 2048 时：2,098,176 次 vs 2,048 次，**差 1000 倍**
 *
 *      而且不是"懒得重算"而是"根本取不到"：历史 token 的 x_b
 *      是它自己那次 forward 的中间结果，早被下一层覆盖了。
 *      ★ 缓存的是 K 和 V，不是 Q：Q 只用一次，K/V 要被后面每一步反复读。
 *      演示 [6] 的 demo_kv_cache() 会把两种算法各跑一遍做**数值对拍**：
 *      结果完全一样（差 < 1e-6），只有乘法次数差一个数量级。
 *
 *  --- 缓存在哪：三维数组扁平化 ---
 *
 *      C 没有真正的多维数组，(n_layers, seq_len, kv_dim) 只能拍成一维：
 *
 *          key_cache[(l * seq_len + t) * kv_dim + d]
 *                       └── 本层起点 loff   └── 本层第 t 个位置  └─ 第 d 维
 *
 *  --- ⑤ 它在整体流程里的位置 ---
 *
 *      Day 10  一层里先归一化、算出 q/k/v、旋 RoPE（还差"互相看见"这一步）
 *      Day 11  注意力补上这一步：q·k → 缩放 → softmax → 加权混合 v
 *      Day 12  6 层串起来 = 一次完整前向传播
 *      Day 13  最后一层出 logits → softmax → 采样出下一个 token
 *      Day 14  生成每个 token 都要重跑一遍上面这条链
 *
 *  ★ 下面四个函数（softmax / matmul / rmsnorm / rope）是 Day 10 亲手写过
 *    的，签名一个字都不改——Day 12 的 forward() 会同时调用它们
 *    和今天新写的注意力函数，所以签名从今天起就定死了。
 *        void  softmax(float* x, int size)
 *        void  matmul (float* xout, float* x, float* w, int n, int d)
 *        void  rmsnorm(float* o, float* x, float* weight, int size)
 *        void  rope   (float* vec, int head_size, int pos, int is_q)
 *    今天新写的 attention_multihead() 是把"一层循环里那段最难读的三重
 *    嵌套"抽成了独立函数，数学完全等价，只是把 s-> 换成了显式参数，
 *    于是它可以被单独调用、单独打印、单独对拍。
 *
 *  学习目标：
 *    1. 用一句话说清 Q / K / V：**Q = 我在找什么，K = 我是什么，
 *       V = 我携带的信息**。能从"图书馆检索"和"找钥匙开锁"两个类比
 *       推导出后面所有公式，而不是背公式
 *    2. 能说清"为什么必须有注意力"：Day 10 的 FFN 是每个词各算各的，
 *       词之间不交流，所以"它指谁"这种问题根本无从判断
 *    3. 从零手写单头注意力：`scores = q·k/sqrt(head_size)` → `softmax`
 *       → `Σ att[t]·v[t]`，用 head_size=4 的小例子对着纸笔验算
 *    4. 用**数值实验**（不是口头解释）证明为什么要除以 sqrt(head_size)：
 *       不缩放时点积量级随 head_size 线性增长，softmax 直接饱和成 one-hot
 *    5. 多头注意力：把 dim=288 切成 6 个 48 维的头，算完再拼回去，
 *       彻底吃透 `s->xb + h*head_size` 这个偏移量技巧
 *    6. GQA（多查询分组）：`kv_mul = n_heads / n_kv_heads`，
 *       `h / kv_mul` 把 Q 头映射到 KV 头，理解它为什么能把 KV cache 缩小数倍
 *    7. KV cache：三块 buffer 的内存布局、`loff` 偏移，
 *       用实验证明"每步重算"和"用 cache"**数值完全相同**，只是快慢不同
 *
 *  新引入的 C 语法：memset 清零、整数除法做 GQA 头映射 `h / kv_mul`、
 *                    一维数组模拟三维缓存 (l*seq_len + t)*kv_dim + d、
 *                    静态 char* 数组作"字符画尺"、long long 计数与格式化输出
 *  前置知识：Day 7（matmul 与 w[i*n+j] 行优先布局）、
 *            Day 8（mmap 与权重加载）、Day 9（Tokenizer 与 encode）、
 *            Day 10（rmsnorm / softmax / silu / RoPE 四个零件）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day11 days/day11_attention.c -lm
 *  运行：  ./day11            跑全部 7 个演示
 *          ./day11 2          只跑第 2 个演示（单头注意力手算）
 *          ./day11 7          只跑第 7 个演示（真实模型注意力可视化，需要模型文件）
 *          ./day11 0          跳过所有需要模型文件的演示
 *
 *  【验收】
 *    · 单头注意力小例子（head_size=4）的输出必须是 [0.451863, 0.274069, 0.274069, 0.0]，
 *      三个 softmax 权重之和 = 1.0
 *    · KV cache 实验里"每步重算"与"用 cache"两种方式的输出，最大绝对误差 < 1e-6
 *      （证明 cache 只省算力，不改变结果）
 *    · GQA 实验（n_heads=6, n_kv_heads=2）打印出的 KV 头映射必须是 0,0,0,1,1,1
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>   /* malloc / calloc / free / abs / EXIT_ */
#include <string.h>   /* memset / strcmp / strncpy / sprintf / strlen */
#include <math.h>     /* sqrtf / expf / powf / cosf / sinf / fabsf */
#include <ctype.h>    /* isprint / isspace */
#include <fcntl.h>    /* open / O_RDONLY */
#include <unistd.h>   /* close */
#include <sys/mman.h> /* mmap / munmap */

#define DEFAULT_CHECKPOINT  "data/stories15M.bin"    /* 在 LLM.C/ 下运行时的默认路径 */
#define FALLBACK_CHECKPOINT "../data/stories15M.bin"  /* 在 days/ 下运行时的兜底路径 */
#define DEFAULT_TOKENIZER   "data/tokenizer.bin"      /* 分词器 */
#define FALLBACK_TOKENIZER  "../data/tokenizer.bin"   /* 分词器兜底路径 */

/* ===========================================================================
 * 第 1 段：Q / K / V 的直觉 —— 三句话 + 两个类比
 * ===========================================================================
 *
 *  ★ 本课程的"灵魂段落"。后面所有公式都是这三句话的展开，
 *    如果这三句话没想清楚，背下公式也写不出代码。
 *
 *      Q（query，查询） = 我在找什么
 *      K（key，  键）   = 我是什么
 *      V（value，值）   = 我携带的信息
 *
 *  ---------------------------------------------------------------------
 *  类比一：图书馆检索（query-key 检索系统）
 *  ---------------------------------------------------------------------
 *
 *    你走进图书馆，手里拿着一张写着「量子力学」的检索单。
 *
 *      Q：你脑子里的检索词  「量子力学」      ← 我在找什么
 *      K：每本书封面上的标签「历史/物理/小说/量子力学」 ← 我是什么
 *      V：每本书的正文内容（真正有用的知识）    ← 我携带的信息
 *
 *    检索流程：
 *
 *      ① 你拿 Q 去和**每一本书的 K** 比对（点积）
 *            Q·K_物理   = 0.8   ← 标签高度相关
 *            Q·K_历史   = 0.3
 *            Q·K_小说   = -0.1  ← 几乎无关
 *      ② 把这些分数归一化成权重（softmax）
 *            [0.8, 0.3, -0.1] → [0.60, 0.27, 0.13]
 *      ③ 按权重**混合**每本书的 V
 *            out = 0.60·V_物理 + 0.27·V_历史 + 0.13·V_小说
 *
 *    ★ 关键洞察：**K 只用来"被打分"，V 只用来"被混合"，两者是分开的**。
 *      所以 K 和 V 是两次独立的投影（wk 和 wv），不是一次投影切两半。
 *      这是 90% 的人第一次读注意力代码时会搞混的地方。
 *
 *    ★ 第二个洞察：权重 0.60/0.27/0.13 是**软**的，不是"选 1 本扔掉 2 本"。
 *      这就是注意力比关键词匹配强的地方：它同时吸收 3 本书的信息，
 *      只是按相关度分配了不同的比重。
 *
 *  ---------------------------------------------------------------------
 *  类比二：找钥匙开锁（更贴近"q·k"的数学味）
 *  ---------------------------------------------------------------------
 *
 *    你手上有一把钥匙（Q），走廊里有 100 把锁（每把锁有一个 K）。
 *
 *      · 钥匙的齿型 = Q 的各分量
 *      · 锁芯的齿型 = K 的各分量
 *      · 齿型越吻合 → 点积越大 → 越匹配
 *      · 点积还会被 /sqrt(head_size) 压缩到合理的量级
 *      · 匹配度最高的那把锁概率最大，但**不是独占**（softmax 是软的）
 *      · 打开所有锁，取出里面的东西 = Σ att[t]·V[t]
 *
 *  ---------------------------------------------------------------------
 *  落到公式上（三步，记住这三步就够用了）
 *  ---------------------------------------------------------------------
 *
 *    scores[t] = (q · k_t) / sqrt(head_size)     t = 0..pos    ① 打分
 *    att[t]    = softmax(scores[0..pos])                        ② 归一化
 *    out[i]    = Σ_t att[t] * v_t[i]                           ③ 加权求和
 *
 *  ---------------------------------------------------------------------
 *  ★★ 三个必须同时成立的前提（Transformer 的"因果性"从哪来）
 *  ---------------------------------------------------------------------
 *
 *    ①  t 只取 0..pos，**不取 pos+1 之后**：每个 token 只能看到自己和它前面的人。
 *       这就是"因果注意力"（causal attention），也是训练时能并行、
 *          推理时却必须一个一个来的根本原因。
 *    ②  每个 t 有自己独立的 q / k / v：由同一个 x_b 通过三个不同的矩阵
 *       （wq / wk / wv）投影得到。位置不同 → x 不同 → q/k/v 全都不同。
 *    ③  softmax 作用在**分数**上，加权求和得到的是**注意力输出**。
 *       这两个量千万别混：
 *           att[t]  标量，表示"注意力去了 t 多少"        → 用于可视化
 *           out[i]  向量，本次 forward 的注意力模块输出   → 送进 wo
 *
 *  ---------------------------------------------------------------------
 *  为什么"必须"要有注意力？—— 先看 Day 10 留下的那个洞
 *  ---------------------------------------------------------------------
 *
 *      Day 10 的 FFN 是"每个词各算各的"：
 *          第 3 个词的输出 = W2(silu(W1 x₃) ⊙ W3 x₃)
 *      x₃ 里只有第 3 个词自己的信息，**它看不到第 1、2 个词**。
 *      所以"Lily 把它给了 Tom"里的"它"，对模型来说是一个孤立符号。
 *      要判断"它"指谁，就必须让词之间能互相看见 —— 这就是注意力。
 *
 *      历史上还有另一条路：
 *      RNN  ：x_t 只依赖 x_{t-1}，信息要走 100 步才能传到最后，梯度也传不回来
 *      注意力：x_t 可以**直接**看到任意 t' < t，一次到位，而且路径长度恒定
 *            → 梯度高速公路（这也是 Day 12 残差连接要配合它的原因）
 * ========================================================================*/

/* ===========================================================================
 * 第 2 段：从 Day 10 搬来的四个零件（签名一个字都不改）
 * ===========================================================================
 *
 *  ★ 为什么要"搬"而不是"调用"？因为 C 没有模块化和链接单元的概念，
 *    一个 .c 必须能独立编译（风格规范第一节）。所以每天的做法是：
 *        Day 10 第一次手写这 4 个函数 → Day 11 抄过来 → Day 12 再抄过来
 *    代价是重复，收益是**每天都能从零看懂完整的一行**。
 *  ★ 抄的时候一个字都不要改：Day 12 的 forward() 会同时调用它们
 *    和今天新写的注意力函数，签名对不上就全盘要改。
 * ========================================================================*/

/* softmax —— 签名与 Day 10 一字不差
 * 输入：float* x（原地修改）、int size
 * 输出：无（x 变成概率，Σ x[i] = 1）
 * 为什么要它存在：把"任意实数分数"变成"概率分布"。
 *              Day 11 用它处理注意力分数，Day 12 之后还用它处理 logits。
 *
 * ★ 初值必须是 x[0] 而不是 0.0f：注意力分数可以是全负数
 *   （所有历史 token 都不相关时就会这样），初值 0 会让 max 恒为 0，
 *   "减 max"就变成了"减 0"，等于没减。 */
void softmax(float *x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    /* 减完之后所有指数 <= 0，expf 结果 <= 1，float32 绝不可能溢出。
     * 数学上是恒等变形（分子分母同乘 e^(-max)），不是近似。 */
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    /* 此时每个 x[i] ∈ (0, 1]，且至少有一个 exp(0) = 1，所以 sum > 0，
     * 除法一定安全。 */
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* matmul —— 签名与 Day 10 一字不差
 *              （今天是串行版，Day 12 加 OpenMP）
 * 输入：xout（输出，长度 d）、x（输入，长度 n）、w（权重，(d,n) 行优先）、n、d
 * 输出：无（结果写进 xout）
 * 为什么要它存在：Q/K/V 三个投影、wo、w1/w3/w2 全部是它。
 *              整个 Transformer 90% 的运行时间都花在这 9 行里。
 * ★ xout 和 x 允许是同一个指针（Day 10 的 rmsnorm(x,x,...) 就是这样），
 *   所以必须"一个元素算完立刻写"，不能先批量写 xout 再读 x。 */
void matmul(float *xout, float *x, float *w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

/* rmsnorm —— 签名与 Day 10 一字不差
 * 为什么要它存在：进入注意力前把激活值拉回正常范围，防 6 层累积放大 24 倍。 */
void rmsnorm(float *o, float *x, float *weight, int size)
{
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

/* rope —— 与 Day 10 的实现一致（签名：void rope(float*, int, int, int)）
 * 输入：vec（原地旋转）、head_size、pos（位置）、is_q
 * 输出：无
 * 为什么要它存在：注意力本身对顺序完全无感，"狗咬人"和"人咬狗"得分一样。
 *              RoPE 把 q 和 k 按位置转个角度，相对位置信息就进了点积。
 * ★ 只旋 q 和 k，绝不旋 v：v 不参与打分，旋它等于把位置泄漏到输出内容里。 */
void rope(float *vec, int head_size, int pos, int is_q)
{
    /* i += 2：RoPE 每次处理一个二元组 (vec[i], vec[i+1]) */
    for (int i = 0; i < head_size; i += 2) {
        int head_dim = i;   /* 每个 head 内部从 0 重新编号 */

        /* ★ 两个 (float) 强转一个都不能少：head_dim / head_size 是整数除法，
         *   46/48 = 0 → powf(10000, 0) = 1 → 所有频率恒为 1 → RoPE 失效。
         *   这是本课程最高频的隐藏 bug，不崩溃、不报警、只是效果变差。 */
        float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);

        float val = pos * freq;    /* 旋转角 θ = 位置 × 频率 */
        float fcr = cosf(val);
        float fci = sinf(val);

        /* ★ 先都存到局部变量再写回。
         *   直接写 vec[i] = vec[i]*fcr - vec[i+1]*fci 之后，
         *   下一行再用 vec[i] 就已经是被改过的值了，结果完全错。 */
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;

        (void)is_q;   /* 本实现只旋转传进来的那一个向量，由调用方决定旋 q 还是 k */
    }
}

/* ===========================================================================
 * 第 3 段：单头注意力 —— 今天的主角
 * ===========================================================================
 *
 *  【教学版函数】从头到尾手写单头注意力，每一步都打印中间值。
 *  ★ 这是"能对着纸笔验算"的版本，故意写得很啰嗦。
 *    Day 12 的 forward() 里不会用它（那里用下面的 attention_multihead），
 *    它的存在意义是：**让你确认自己真的懂，而不是抄了个函数名。**
 *
 *  【公式】
 *      scores[t] = (q · k_t) / sqrt(head_size)     t = 0 .. n_keys-1
 *      att[t]    = softmax(scores[0..n_keys-1])
 *      out[i]    = Σ_t att[t] * v_t[i]              i = 0 .. head_size-1
 *
 *  ---------------------------------------------------------------------
 *  ★ 为什么 K 和 V 要分成两个参数、两种矩阵？
 *  ---------------------------------------------------------------------
 *      K 决定"你被关注多少"，V 决定"你能提供什么"。
 *      把它们合成一个矩阵再切片，会诱导初学者以为"key 就是 value"，
 *      这是本模块 90% 的人会搞混的地方。
 *      所以 wk / wv 必须是两个独立矩阵，投影也是两次独立的 matmul。
 * ========================================================================*/

/* 单头注意力（教学版，逐步打印）
 * 输入：const float* q         —— 查询向量，长度 head_size
 *       const float* K         —— 键矩阵，(n_keys, head_size) 行优先
 *                                 K[t*head_size + i] = 第 t 个 token 的 key 第 i 维
 *       const float* V         —— 值矩阵，(n_keys, head_size) 行优先，布局同 K
 *       int n_keys             —— 已经算出来的 K/V 有多少行（= pos+1）
 *       int head_size          —— 一个头有多少维
 *       float* att             —— 输出，注意力权重，长度 >= n_keys
 *       float* out             —— 输出，注意力结果向量，长度 >= head_size
 *       int verbose            —— 1 = 打印每一步中间值，0 = 安静模式
 * 输出：无（结果写进 att 和 out）
 * 为什么要它存在：它是"注意力"这个概念的最小完整实现。 */
void attention_single_head(const float *q, const float *K, const float *V,
                           int n_keys, int head_size,
                           float *att, float *out, int verbose)
{
    float scale = sqrtf((float)head_size);

    if (verbose) {
        printf("  【第 1 步】查询向量 q（长度 %d）\n", head_size);
        printf("    q = [");
        for (int i = 0; i < head_size; i++) {
            printf("%s%8.4f", (i > 0) ? ", " : "", (double)q[i]);
        }
        printf("]\n\n");

        printf("  【第 2 步】全部 %d 个 key（每个长度 %d）\n", n_keys, head_size);
        for (int t = 0; t < n_keys; t++) {
            printf("    k[%d] = [", t);
            for (int i = 0; i < head_size; i++) {
                printf("%s%8.4f", (i > 0) ? ", " : "", (double)K[t * head_size + i]);
            }
            printf("]\n");
        }
        printf("\n");
    }

    /* ---- ① 打分：scores[t] = (q · k_t) / sqrt(head_size) ---- */
    if (verbose) {
        printf("  【第 3 步】逐个算点积 q · k_t，再除以 sqrt(head_size) = %.4f\n",
               (double)scale);
    }
    for (int t = 0; t < n_keys; t++) {
        /* ★ k 是"第 t 个 token 的 key"，用偏移量 t*head_size 定位。
         *   这就是 Day 7 学的 w[i*n+j] 在二维场景下的样子：
         *   行号 t × 行宽 head_size + 列号 i。 */
        const float *k = K + t * head_size;

        float dot = 0.0f;                    /* 先算裸点积 */
        for (int i = 0; i < head_size; i++) {
            dot += q[i] * k[i];
        }

        /* ★ 除以 sqrt(head_size) 是本段的重点，第 4 段的实验会证明为什么。
         *   一句话版本：head_size 越大，dot 的量级越大（~sqrt(head_size) 倍），
         *   softmax 会被推进饱和区，权重变成 one-hot，注意力等于"只看一个 token"。 */
        att[t] = dot / scale;

        if (verbose) {
            printf("    t=%d:  q·k[%d] = %+10.6f   / sqrt(%d)=%6.4f  ->  score = %+10.6f\n",
                   t, t, (double)dot, head_size, (double)scale, (double)att[t]);
        }
    }

    /* ---- ② 归一化：softmax(scores[0..n_keys-1]) ---- */
    /* ★ 只对前 n_keys 个做 softmax，不是对整个 att 缓冲区。
     *   att 缓冲区是 (n_heads, seq_len) 大小，后面 pos+1 .. seq_len-1 那些位置
     *   本轮根本没用到，它们还是上一次 forward 留下的脏数据。
     *   如果误写成 softmax(att, seq_len)，那些脏数据会一起参与归一化，
     *   分母被污染，权重全部错位 —— 而且**不崩溃**，只是输出变乱码。 */
    softmax(att, n_keys);

    if (verbose) {
        float s = 0.0f;
        for (int t = 0; t < n_keys; t++) s += att[t];
        printf("\n  【第 4 步】softmax 之后（这 %d 个数之和 = %.8f，必须是 1）\n",
               n_keys, (double)s);
        for (int t = 0; t < n_keys; t++) {
            /* 把权重画成一条水平条，权重去了哪里一目了然 */
            int bar_len = (int)(att[t] * 40.0f + 0.5f);
            printf("    att[%d] = %8.6f  ", t, (double)att[t]);
            for (int b = 0; b < bar_len; b++) printf("#");
            printf("\n");
        }
        printf("\n");
    }

    /* ---- ③ 加权求和：out[i] = Σ_t att[t] * v_t[i] ---- */
    /* ★ 必须先清零再累加：下面是 out[i] += ... 的形式，
     *   不清零就会把脏数据一起加进去（Day 10 的"今日三问"第 3 题问的就是这个）。 */
    for (int i = 0; i < head_size; i++) {
        out[i] = 0.0f;
    }
    for (int t = 0; t < n_keys; t++) {
        const float *v = V + t * head_size;
        float a = att[t];
        for (int i = 0; i < head_size; i++) {
            out[i] += a * v[i];
        }
    }

    if (verbose) {
        printf("  【第 5 步】加权求和 out[i] = Σ_t att[t] * v_t[i]\n");
        for (int t = 0; t < n_keys; t++) {
            printf("    att[%d]=%.6f × v[%d] = [", t, (double)att[t], t);
            for (int i = 0; i < head_size; i++) {
                printf("%s%8.4f", (i > 0) ? ", " : "", (double)V[t * head_size + i]);
            }
            printf("]\n");
        }
        printf("    out   = [");
        for (int i = 0; i < head_size; i++) {
            printf("%s%8.6f", (i > 0) ? ", " : "", (double)out[i]);
        }
        printf("]\n");
        printf("    ★ 手算验证：out[i] 就是各行 v[i] 按 att 权重的加权平均。\n");
        printf("      权重全压在 t=0 上时 out ≈ v[0]；权重平均分布时 out ≈ 各 v 的重心。\n");
    }
}

/* ===========================================================================
 * 第 4 段：为什么除以 sqrt(head_size) —— 用数值说话
 * ===========================================================================
 *
 *  【为什么需要缩放？三步推导】
 *
 *  ① 假设 q 和 k 的每个分量都是独立随机数，均值 0、方差 1。
 *
 *  ② 点积 dot = Σ_{i=1..d} q_i · k_i 的期望是 0（正负抵消），
 *     **方差是 d**：每一项的方差是 E[q²k²] = E[q²]·E[k²] = 1·1 = 1（独立），
 *     d 项相加，**方差相加** → Var(dot) = d。
 *
 *  ③ 所以 dot 的标准差 = sqrt(d)。d 越大，dot 越容易跑到 ±20、±30 这种量级。
 *
 *  【然后看 softmax 被逼成什么样】
 *
 *      scores = [20.0, 19.8, 19.5, ...]      ← 不缩放
 *      exp(s - max) = [1.0, 0.8187, 0.6065, ...]
 *      softmax       = [0.6, 0.25, 0.11, ...] 或者更极端
 *
 *      一旦所有 score 的差距超过 ~20，exp(s - max) 里除了最大的那个，
 *      其余全是 e^-20 = 2e-9，softmax 退化成 [1, 0, 0, 0, ...]。
 *      这就是 **softmax 饱和**。
 *
 *  【饱和的三个后果】
 *      ① 注意力退化为"只看一个 token"，多头的意义全部消失
 *      ② 反向传播时 softmax 的导数 ∝ p(1-p)，p→1 时导数→0 → **梯度消失**
 *      ③ 训练时权重会互相"躲开"以免打分爆炸
 *         （LLM 里这叫 logits 增大的压力，是模型必须配 RMSNorm + 温度的原因）
 *
 *  【除以 sqrt(head_size) 之后】
 *      dot / sqrt(d) 的标准差 = sqrt(d) / sqrt(d) = 1.0，与维度无关！
 *      这就是缩放因子取 **sqrt(d) 而不是 d** 的原因：
 *          要把标准差压到 1 → 除以 sqrt(d)
 *          要把方差压到 1   → 除以 d
 *      √ 是"标准差"和"方差"之间的桥。
 *
 *  【下面演示 3 会用 head_size = 4 / 16 / 64 / 256 / 1024 做实测，
 *    打印点积的实际标准差，验证"标准差 ≈ sqrt(head_size)"这条规律】
 * ========================================================================*/

/* ===========================================================================
 * 第 5 段：多头注意力 —— 把 1 个头拆成 n_heads 个头
 * ===========================================================================
 *
 *  【为什么要多头？—— 三个理由】
 *
 *  ① 一维的点积只能表达"一种相似度"。
 *      「苹果」和「iPhone」在"公司实体"这个维度上很像，在"水果"这个维度上不像。
 *      不同的头可以分别学到不同类型的相似性：
 *          头 0：语法依赖（找到它的动词）
 *          头 1：主谓一致（找到它的主语）
 *          头 2：共指（找到前面提到的同一个实体）
 *          头 3：相邻位置偏好
 *      ★ 这不是比喻，是可验证的：LayerNorm + 残差让这些模式能被单独线性读出。
 *
 *  ② 多头可以并行。6 个头同时算，共享同一份 x_b，但各自读各自的 wq/wk/wv 切片。
 *      计算量完全不变（还是 dim×dim 的矩阵），表达力却大幅提升。
 *
 *  ③ 成本极低：把 dim=288 切成 6 个 48 维的头，
 *      总参数量 = 6 × (48×288) = 82,944 = 288×288，和单头一模一样。
 *      **免费涨表达力**，这是深度学习里最划算的交易之一。
 *
 *  ---------------------------------------------------------------------
 *  【split：把 q 切成 6 份（核心就是一句 `+ h*head_size`）】
 *  ---------------------------------------------------------------------
 *
 *      q (288 维，1 个连续数组)
 *      |-- q + 0*48 = [  0.. 47]  <- 头 0
 *      |-- q + 1*48 = [ 48.. 95]  <- 头 1
 *      |-- q + 2*48 = [ 96..143]  <- 头 2
 *      |-- q + 3*48 = [144..191]  <- 头 3
 *      |-- q + 4*48 = [192..239]  <- 头 4
 *      +-- q + 5*48 = [240..287]  <- 头 5  <- 最后一格正好是 dim-1
 *
 *      ★ 为什么这样切是对的？因为 wq 的第 h*head_size 行输出
 *        就属于头 h（行优先布局 w[i*n+j] 里 i = 输出神经元编号）。
 *        wq 训练时就知道"第 0~47 行专门喂给头 0"，
 *        所以取头 h 的 q 只要跳过前 h*48 行 —— 这就是 h*head_size。
 *        ★ 是**切片**不是拷贝：6 段互不重叠，6 个头可以真正并行
 *          （OpenMP 的循环变量就是 h，Day 12 打开）。
 *
 *  ---------------------------------------------------------------------
 *  【merge：把 6 份拼回 288 维（更简单，就往同一个数组的不同段写）】
 *  ---------------------------------------------------------------------
 *
 *      float* xb = s->xb + h * head_size;   <- 头 h 的输出写进 xb 的第 h 段
 *      memset(xb, 0, head_size*sizeof(float));
 *      for t: for i: xb[i] += att[t] * v_t[i];
 *
 *      xb (288 维)
 *      |-- [  0.. 47]  <- 头 0 的 48 维输出（memset 清零后累加得到）
 *      |-- [ 48.. 95]  <- 头 1
 *      ...
 *      +-- [240..287]  <- 头 5
 *
 *      ★ merge 是"免费"的：因为 6 个头写的区间互不重叠（[h*48, h*48+48)），
 *        根本不需要额外的 memcpy。每个头各自 memset 自己那段、各自累加，
 *        等 6 个头都跑完，xb 里就是拼好的 288 维向量。
 *      ★ 顺带一个细节：xb 在进循环前装的是 rmsnorm 之后的 x_b，
 *        注意力结果**直接覆盖**它，于是省下一个 (dim,) 的缓冲区。
 *        "用完就扔"是 C 内存管理的常用套路（Day 4 讲过）。
 * ========================================================================*/

/* 多头注意力（把"一层循环里那段三重嵌套"抽成独立函数，数学完全等价）
 * 输入：const float* q            —— 查询，(n_heads * head_size) = dim 维
 *       const float* key_cache    —— 键缓存，(n_layers*seq_len*kv_dim) 扁平化
 *       const float* value_cache  —— 值缓存，同上
 *       int pos                   —— 当前处理到第几个 token（0 起）
 *       int n_heads, int n_kv_heads
 *       int head_size, int kv_dim, int seq_len
 *       int loff                  —— 本层在 cache 里的起始偏移 = l*seq_len*kv_dim
 *       float* xb                 —— 输出，注意力结果，(n_heads*head_size) 维
 *       float* att                —— 输出，注意力权重，(n_heads*seq_len) 维
 * 输出：无
 * 为什么要它存在：把一层循环里最难读的三重嵌套循环抽出来，可以单独调用、
 *              单独打印、单独对拍。**注意 att 的每个头只会用到前 pos+1 个元素**，
 *              后面的元素是上次的脏数据（原因见上面 softmax 那一段）。
 *
 * ★ 与内联写法的唯一差别：内联版里 k、v 直接从 s->k / s->v 取（那是
 *   matmul 刚写进 cache 当前位置的指针）；这里我们从 key_cache/value_cache
 *   的 loff+pos 处取 —— 本质是同一块内存的同一个位置，
 *   只是把"谁写的"这件事交给调用方，函数因此更纯粹、更好测。 */
void attention_multihead(const float *q,
                         const float *key_cache, const float *value_cache,
                         int pos, int n_heads, int n_kv_heads,
                         int head_size, int kv_dim, int seq_len, int loff,
                         float *xb, float *att)
{
    int kv_mul = n_heads / n_kv_heads;   /* GQA 的核心：几个 Q 头共享一组 KV */

    for (int h = 0; h < n_heads; h++) {
        /* ---- 这个头的查询向量：q 里的第 h 段（切片，不拷贝）---- */
        const float *qh = q + h * head_size;

        /* ---- 这个头的注意力权重槽位：att 里的第 h 行（长度 seq_len）---- */
        float *at = att + h * seq_len;

        /* ---- ① 打分：对每个历史位置 t = 0..pos ---- */
        for (int t = 0; t <= pos; t++) {
            /* ★ h / kv_mul 是**整数除法**，这一步就是 GQA 的全部秘密：
             *     n_heads=6, n_kv_heads=2, kv_mul=3 时
             *       h=0,1,2 -> 0,0,0   （三个 Q 头共用 KV 头 0）
             *       h=3,4,5 -> 1,1,1   （三个 Q 头共用 KV 头 1）
             *   写法必须是 h / kv_mul（Q 头多，所以左操作数是 h），
             *   写成 kv_mul / h 会在 h > kv_mul 时全变成 0，GQA 静默失效。 */
            const float *k = key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;

            float score = 0.0f;
            for (int i = 0; i < head_size; i++) {
                score += qh[i] * k[i];
            }
            score /= sqrtf((float)head_size);
            at[t] = score;
        }

        /* ---- ② 归一化：只对 0..pos（★ 不能写成 seq_len）---- */
        softmax(at, pos + 1);

        /* ---- ③ 加权求和，结果写回 xb 的第 h 段 ---- */
        float *xbh = xb + h * head_size;   /* ★ merge 的核心：偏移量技巧 */
        memset(xbh, 0, (size_t)head_size * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float *v = value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
            float a = at[t];
            for (int i = 0; i < head_size; i++) {
                xbh[i] += a * v[i];
            }
        }
    }
}

/* ===========================================================================
 * 第 6 段：GQA（多查询分组，Grouped-Query Attention）
 * ===========================================================================
 *
 *  【问题：KV cache 是推理时的显存大户】
 *
 *      KV cache 大小 = n_layers × seq_len × kv_dim × 4 字节 × 2（key+value）
 *
 *      Llama-2 7B：n_layers=32, seq_len=4096, dim=4096, n_heads=32
 *          标准 MHA（n_kv_heads = 32）：kv_dim = 4096
 *              32 × 4096 × 4096 × 4 × 2 = 4,294,967,296 字节 ≈ 4.0 GB
 *          ★ 光 KV cache 就要 4GB，而 7B 权重本身才 13GB。
 *             上下文开到 32K 时，KV cache 变成 **32 GB**，比模型还大。
 *
 *  【GQA 的解法：让多个 Q 头共享同一组 K/V】
 *
 *      n_heads    = 32   （Q 头数，保留全部表达力）
 *      n_kv_heads = 8    （KV 头数，从 32 砍到 8）
 *      kv_mul     = 32 / 8 = 4    （4 个 Q 头共享 1 组 KV）
 *
 *      kv_dim = dim × n_kv_heads / n_heads = 4096 × 8 / 32 = 1024
 *      KV cache = 32 × 4096 × 1024 × 4 × 2 = 1,073,741,824 ≈ 1.0 GB
 *      ★ 正好省到 1/4。而实测质量几乎不掉（论文 Ainslie et al. 2023）。
 *
 *  ---------------------------------------------------------------------
 *  【为什么这样不损失质量？—— 直觉】
 *  ---------------------------------------------------------------------
 *      关键发现：**打分只需要"够用"的信息，混合信息才需要"丰富"**。
 *      Q 头（用来打分）需要 32 份不同的探针，才有 32 种不同的"找法"；
 *      K/V 头（被匹配、被混合）用 8 份就够了 —— 因为一个头的输出
 *      反正会被 4 个 Q 头的加权和共享，粗一点的信息已经够用。
 *      这就像：4 个学生在同一份参考资料上做笔记，笔记可以共用。
 *
 *  【代码里只有一行】
 *      h / kv_mul
 *      把 32 个 Q 头映射到 8 个 KV 头：
 *          h =  0, 1, 2, 3  ->  KV 头 0
 *          h =  4, 5, 6, 7  ->  KV 头 1
 *          ...
 *          h = 28..31       ->  KV 头 7
 *
 *  【★ stories15M 的特殊情况】
 *      n_heads = 6, n_kv_heads = 6 -> kv_mul = 1
 *      h / 1 = h，**GQA 在这个模型里根本没有生效**，
 *      6 个 Q 头各有自己的 K/V，wk/wv 的形状和 wq 一样都是 (6, 288, 288)。
 *      所以 Day 12 跑 stories15M 时，kv_dim = dim = 288。
 *      但**代码必须完整支持 kv_mul > 1** —— 你换成 Llama-2 7B 就是 4。
 * ========================================================================*/

/* 把 Q 头编号映射到 KV 头编号（GQA 的全部逻辑就这一个函数）
 * 输入：int h（Q 头编号）、int kv_mul（= n_heads / n_kv_heads）
 * 输出：对应的 KV 头编号
 * 为什么要它存在：把 `h / kv_mul` 这个魔法表达式起个名字，
 *              练习题第 4 题会让你自己实现一遍。 */
int kv_head_of(int h, int kv_mul)
{
    /* ★ 整数除法向 0 截断。h >= 0 且 kv_mul >= 1，结果一定落在 [0, n_kv_heads)。
     *   如果 kv_mul == 0（n_kv_heads > n_heads 的非法配置）会直接崩，
     *   所以调用方必须先保证 Config 合法。 */
    return h / kv_mul;
}

/* ===========================================================================
 * 第 7 段：KV cache —— 推理加速的核心
 * ===========================================================================
 *
 *  【没有 cache 会怎样？—— 先想清楚"每步重算"意味着什么】
 *
 *  自回归生成：token 0 跑完 forward，采样出 token 1；
 *  token 1 跑 forward，采样出 token 2；……
 *
 *  ★ 致命问题：算第 5 个 token 时，第 0~4 个 token 的 k 和 v
 *    **和算第 0 个 token 时完全一样**（同样的 x_b、同样的 wk/wv），
 *    但朴素实现会把它们**一遍一遍重新算一遍**。
 *
 *    朴素：每步重算全部 0..pos 的 K/V
 *        步 pos=0  : 1 次投影
 *        步 pos=1  : 2 次投影
 *        ...
 *        步 pos=N-1: N 次投影
 *        合计      : N(N+1)/2 次投影      <- O(N²)
 *
 *    用 cache：每步只算**当前这一个** token 的 K/V，存起来复用
 *        每步      : 1 次投影
 *        合计      : N 次投影            <- O(N)
 *
 *    N=2048 时：朴素 2098176 次 vs cache 2048 次，**差 1000 倍**。
 *
 *  ---------------------------------------------------------------------
 *  【还有第二个问题：历史值存不下也取不到】
 *  ---------------------------------------------------------------------
 *
 *    历史 token 的 x_b 是怎么来的？→ 它们自己那次 forward 的中间结果，
 *    **早就被下一层覆盖了**。x 只保留"当前这一刻"的激活。
 *    所以不是"懒得重算"，而是"根本没有地方去取"。
 *    KV cache 就是专门为这件事开辟的那块内存：
 *        存 k 和 v，因为**只有它们需要在层与层之间、在步与步之间被反复读取**。
 *        （注意：x、xb、hb 这些中间量**不需要**缓存，因为每层只用一次。）
 *
 *  ---------------------------------------------------------------------
 *  【内存布局：为什么是三个指针而不是一个三维数组】
 *  ---------------------------------------------------------------------
 *
 *  C 没有真正的多维数组。三维 (n_layers, seq_len, kv_dim) 只能拍平成一维：
 *
 *      key_cache[(l * seq_len + t) * kv_dim + d]
 *
 *      图（n_layers=3, seq_len=4, kv_dim=2 时）：
 *
 *        下标   0  1 | 2  3 | 4  5 | 6  7
 *               +----+----+----+----+
 *               l=0 |l=0 |l=0 |l=0
 *               t=0 |t=0 |t=1 |t=1 | ... t=2 在下标 4,5
 *        ------ ...  ...  ...  ...  ...
 *        下标  12 13 |14 15 |16 17 |18 19
 *               l=1 从下标 l*seq_len*kv_dim = 1*4*2 = 8 开始
 *
 *      这个下标公式怎么读：
 *          l * seq_len * kv_dim  本层起始偏移 loff（跳过前面所有层）
 *          + t * kv_dim          跳过本层前面所有位置
 *          + d                   层内第 d 个分量
 *
 *      stories15M：loff = l * 256 * 288 = l * 73728（float 个数）
 *          l=0 -> 0      l=1 -> 73,728     l=5 -> 368,640
 *      每个 float 4 字节，key_cache + value_cache 共
 *          6 × 256 × 288 × 4 × 2 = 3,538,944 字节 ≈ 3.4 MB
 *
 *  ---------------------------------------------------------------------
 *  【写入：s->k 是一个"会滑动"的指针】
 *  ---------------------------------------------------------------------
 *
 *      int loff = l * p->seq_len * kv_dim;         <- 本层起点
 *      s->k = s->key_cache + loff + pos * kv_dim;  <- 当前位置
 *      s->v = s->value_cache + loff + pos * kv_dim;
 *
 *      ★ 这两行是全篇最优雅的写法：
 *        ① matmul(s->k, ...) 直接把结果写进 cache 的当前格子 —— **写入即缓存**，
 *           不需要"算完再拷一份"这个额外步骤。
 *        ② 后面读历史 key 时重新算偏移：
 *              key_cache + loff + t*kv_dim + (h/kv_mul)*head_size
 *           注意这里**不能用 s->k**，因为 t 不等于 pos。
 *
 *  【★ 重要提醒：为什么 s->k 是个指针成员而不是每次现算？】
 *      因为 RunState 里 k/v 是指针（不是数组），malloc_run_state 没有给它们
 *      calloc 空间！它们唯一的值就是"指向 cache 的某个位置"。
 *      这就是 s->k / s->v 不在 malloc 列表里的原因，
 *      也是 free_run_state 里不 free(s->k) 的原因
 *      （free 一个 cache 内部指针，glibc 会直接 abort）。
 *
 *  ---------------------------------------------------------------------
 *  【★ 下面演示 6 的核心实验】
 *  ---------------------------------------------------------------------
 *      同一段序列、同一套随机权重，两种方式各算一遍：
 *          方式 A：每步把 0..pos 的 K/V 全部重算（朴素）
 *          方式 B：只算当前 pos 的 K/V，历史从 cache 读（KV cache）
 *      打印：两者的输出、逐元素最大绝对误差、两种方式的乘法累加次数。
 *      ★ 预期：**误差为 0（或 1e-7 级的浮点舍入）**，但乘法次数差一个数量级。
 *        这就是"KV cache 只省算力、不改结果"的铁证。
 * ========================================================================*/

/* 把当前 token 的 k 或 v 写进 cache 的 (l, pos) 位置
 * 输入：float* cache（整个 key_cache 或 value_cache 的首地址）、
 *       int loff（本层偏移）、int pos（当前位置）、int kv_dim、
 *       const float* src（k 或 v，长度 kv_dim）
 * 输出：无
 * 为什么要它存在：把"扁平化三维下标"这个最容易算错的地方单独封装，
 *              练习题第 3 题会让你自己实现一遍并对拍。
 * ★ 写进去用 memcpy 而不是 288 次赋值：内存连续，一次搬 1152 字节最快。
 * ★ 注意调用方可以**直接把 cache 内部指针当 matmul 的输出**，
 *   那时连这个函数都不用调（matmul 写进去的那一格本身就是缓存位）。 */
void kv_cache_store(float *cache, int loff, int pos, int kv_dim, const float *src)
{
    float *dst = cache + loff + pos * kv_dim;   /* ★ 三项相加，一个都不能少 */
    memcpy(dst, src, (size_t)kv_dim * sizeof(float));
}

/* 从 cache 的 (l, pos, kv_head) 处取出 K 或 V 的首地址
 * 输入：const float* cache、int loff、int pos、int kv_dim、
 *       int kv_head、int head_size
 * 输出：const float* 指向该 KV 头的第一个分量（长度 head_size）
 * 为什么要它存在：把"读历史"的三项偏移 + GQA 映射打包，
 *              演示和练习都对这一个函数，避免出现两份可能不一致的算式。 */
const float *kv_cache_load(const float *cache, int loff, int pos, int kv_dim,
                           int kv_head, int head_size)
{
    (void)head_size;   /* head_size 只用来让调用方的意图更清楚，这里不需要参与计算 */
    return cache + loff + pos * kv_dim + kv_head * head_size;
}

/* ===========================================================================
 * 第 8 段：从 Day 8 搬来的模型加载部分
 * ===========================================================================
 *
 *  ★ 结构体的定义和 memory_map_weights / read_checkpoint 与 day08_load_weights.c
 *    **完全一致**（连字段顺序都一致，因为字段顺序 = 文件格式）。
 *    这里重复一遍是因为每个 .c 必须能独立编译（风格规范第一节）。
 *
 *  ★ 演示 1-6 全部用随机数据，**不需要模型文件**；
 *    只有演示 7（真实注意力可视化）才需要 mmap 打开 stories15M.bin。
 * ========================================================================*/

typedef struct {
    int dim;         /* 隐藏状态维度：向量长度。dim = n_heads * head_size */
    int hidden_dim;  /* FFN 隐藏维度：stories15M = 768 */
    int n_layers;    /* 层数：stories15M = 6 */
    int n_heads;     /* 注意力头数：stories15M = 6（288/6 = 48 每头） */
    int n_kv_heads;  /* KV 头数：stories15M = 6 == n_heads，所以 GQA 没生效 */
    int vocab_size;  /* 词表大小：32000。负值是"权重不共享"的暗号 */
    int seq_len;     /* 最大序列长度：256，决定 KV cache 大小 */
} Config;

typedef struct {
    float *token_embedding_table;  /* (vocab_size, dim) = (32000, 288) */
    float *rms_att_weight;         /* (n_layers, dim) = (6, 288) */
    float *rms_ffn_weight;         /* (n_layers, dim) = (6, 288) */
    float *wq;                     /* (n_layers, dim, n_heads*head_size) = (6,288,288) */
    float *wk;                     /* (n_layers, dim, n_kv_heads*head_size)，GQA 时输出维更小 */
    float *wv;                     /* 同 wk */
    float *wo;                     /* (n_layers, n_heads*head_size, dim) = (6,288,288) */
    float *w1;                     /* (n_layers, dim, hidden_dim) = (6,288,768) */
    float *w2;                     /* (n_layers, hidden_dim, dim) = (6,768,288) */
    float *w3;                     /* (n_layers, dim, hidden_dim) = (6,288,768) */
    float *rms_final_weight;       /* (dim,) = (288,) */
    float *wcls;                   /* (dim, vocab_size) = (288, 32000)，共享时 == 嵌入表 */
} TransformerWeights;

/* 把模型打包成一个对象（fd 和 data 必须一起记，单独的指针记不住这些） */
typedef struct {
    Config             config;
    TransformerWeights weights;
    int                fd;
    float             *data;
    long long          file_size;
} Transformer;

/* 把一个连续 float 数组切出 12 个语义指针（Day 8 第 4 段原样搬运）
 * 输入：TransformerWeights* w（输出）、Config* p、float* ptr（当前游标）、
 *       int shared_weights
 * 输出：无（w 的 12 个指针被填好，ptr 被推进到文件末尾）
 * 为什么要它存在：模型文件里只有**一个**连续的 float 大数组，
 *              这 12 个 float* 没有一个 malloc，全靠偏移量区分。 */
void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights)
{
    int head_size = p->dim / p->n_heads;
    /* ★ 提前提升成 64 位：13B 模型里 n_layers*dim*hidden_dim = 2.8e9 > INT_MAX，
     *   int 溢出是未定义行为，gcc 可能直接优化掉这段代码。 */
    unsigned long long n_layers = p->n_layers;

    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2;   /* 跳过废弃的 freq_cis_real */
    ptr += p->seq_len * head_size / 2;   /* 跳过废弃的 freq_cis_imag */
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

/* 读 Config + mmap 整个模型文件（Day 8 第 6 段原样搬运）
 * 输入：const char* checkpoint、Config*（输出）、TransformerWeights*（输出）、
 *       int* fd、float** data、long long* file_size
 * 输出：无（成功时 *data != NULL）
 * 为什么要它存在：把"文件 → 内存"这一步封装成唯一入口。 */
void read_checkpoint(const char *checkpoint, Config *config, TransformerWeights *weights,
                     int *fd, float **data, long long *file_size)
{
    FILE *file = fopen(checkpoint, "rb");
    if (file == NULL) {
        fprintf(stderr, "无法打开模型文件：%s\n", checkpoint);
        return;
    }
    if (fread(config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "读取 Config 失败：%s（文件可能不是模型）\n", checkpoint);
        fclose(file);
        return;
    }
    /* 负 vocab_size = 权重不共享。先用符号判 shared，再 abs 掉取真实大小。
     * ★ 顺序不能反：先 abs 了就看不出正负了。 */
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
    /* ★ mmap 失败返回 MAP_FAILED（(void*)-1），不是 NULL！
     *   只判 NULL 会漏掉它，然后程序在访问 0xFFFF... 时段错误，
     *   报错信息完全指不到 mmap 头上。 */
    if (*data == MAP_FAILED) {
        fprintf(stderr, "mmap 失败：%s（可能内存不足或文件被截断）\n", checkpoint);
        *data = NULL;
        close(*fd);
        *fd = -1;
        return;
    }
    /* sizeof(Config)/sizeof(float) = 28/4 = 7：把字节数换算成 float 个数
     * 才能跳过文件头。写成 sizeof(Config) 会让所有权重错位 3 个 float。 */
    float *weights_ptr = *data + sizeof(Config) / sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

/* 释放模型：先 munmap 再 close（Day 8 第 5 段）
 * ★ 不 munmap 的话虚拟地址一直被占着，valgrind 也会报泄漏。 */
static void free_transformer(Transformer *t)
{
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
 * 第 9 段：从 Day 9 搬来的分词器（只保留推理必需的 4 个函数）
 * ===========================================================================
 *
 *  ★ 今天的演示 7 要把一句英文变成 token，所以需要 encode。
 *    decode / safe_printf 也一起搬过来（打印注意力表头要用）。
 * ========================================================================*/

typedef struct {
    char *str;   /* 指向 Tokenizer.vocab[i]，只记地址不复制 */
    int   id;    /* 它在词表里的原始编号（排序会打乱顺序，必须一起带走） */
} TokenIndex;

typedef struct {
    char          **vocab;         /* [vocab_size] 每个词元的字节串 */
    float          *vocab_scores;  /* [vocab_size] 合并分数 */
    TokenIndex     *sorted_vocab;  /* 按字符串排序的索引，bsearch 用；懒建 */
    int             vocab_size;
    unsigned int    max_token_length;
    unsigned char   byte_pieces[512]; /* 256 个单字节串，每个占 2 格（内容 + '\0'） */
} Tokenizer;

static int compare_tokens(const void *a, const void *b)
{
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

/* 在排序好的词表里二分查找（32000 次 strcmp -> 15 次，快 2000 倍） */
static int str_lookup(const char *str, const TokenIndex *sorted_vocab, int vocab_size)
{
    TokenIndex tok;
    tok.str = (char *)str;   /* str 是 const，要转 char* 才能存进非 const 成员；只读不写 */
    tok.id  = -1;
    const TokenIndex *res =
        bsearch(&tok, sorted_vocab, (size_t)vocab_size, sizeof(TokenIndex), compare_tokens);
    return (res != NULL) ? res->id : -1;
}

/* 读 tokenizer.bin（Day 9 第 4 段原样搬运）
 * 输入：Tokenizer* t（输出）、const char* path、int vocab_size（从 Config 来）
 * 输出：0 成功，-1 失败（失败时 t->vocab 已被置 NULL）
 * 为什么要它存在：这是"把二进制文件变成内存里可查的词表"的唯一入口。 */
static int build_tokenizer(Tokenizer *t, const char *path, int vocab_size)
{
    t->vocab_size = vocab_size;
    t->sorted_vocab = NULL;   /* 懒加载：第一次 encode 时才 qsort */

    t->vocab = (char **)malloc((size_t)vocab_size * sizeof(char *));
    t->vocab_scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (t->vocab == NULL || t->vocab_scores == NULL) {
        fprintf(stderr, "内存不足，无法分配词表（%d 项）\n", vocab_size);
        free(t->vocab);
        t->vocab = NULL;
        t->vocab_scores = NULL;
        return -1;
    }
    /* byte_pieces[i*2] = 字节 i，[i*2+1] = '\0'
     * ★ 每字节占 2 格：decode() 返回 char*，printf("%s") 要求 '\0' 结尾的 C 字符串。
     *   如果 256 字节紧密排列，第 2 个字节就会被当成第 1 个的结尾，完全乱掉。 */
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2]     = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "无法打开分词器文件：%s\n", path);
        free(t->vocab);
        t->vocab = NULL;
        free(t->vocab_scores);
        t->vocab_scores = NULL;
        return -1;
    }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "读 max_token_length 失败：%s（文件可能不是分词器）\n", path);
        fclose(file);
        free(t->vocab);
        t->vocab = NULL;
        free(t->vocab_scores);
        t->vocab_scores = NULL;
        return -1;
    }
    int len = 0;
    for (int i = 0; i < vocab_size; i++) {
        /* ★ 三个 fread 一个都不能省检查：文件被截断时少一个字节整个词表就错位 */
        if (fread(&t->vocab_scores[i], sizeof(float), 1, file) != 1) goto fail;
        if (fread(&len, sizeof(int), 1, file) != 1) goto fail;
        if (len < 0) goto fail;
        t->vocab[i] = (char *)malloc((size_t)len + 1);   /* +1 格留给 '\0' */
        if (t->vocab[i] == NULL) goto fail;
        /* fread 返回 size_t，len 是 int，必须转成同类型再比，否则有符号性警告 */
        if (fread(t->vocab[i], 1, (size_t)len, file) != (size_t)len) goto fail;
        t->vocab[i][len] = '\0';   /* ★ 不补 '\0' 后面 strlen/strcmp 全会越界读 */
    }
    fclose(file);
    return 0;

fail:
    fclose(file);
    for (int i = 0; i < vocab_size; i++) {
        if (t->vocab[i] != NULL) free(t->vocab[i]);
    }
    free(t->vocab);
    t->vocab = NULL;
    free(t->vocab_scores);
    t->vocab_scores = NULL;
    return -1;
}

/* 释放分词器：32000 次 malloc 必须配 32000 次 free */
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
 *              四步：dummy_prefix -> 逐字符查表(byte fallback) -> 贪心合并 -> EOS。 */
static void encode(Tokenizer *t, const char *text, int bos, int eos,
                   int *tokens, int *n_tokens)
{
    if (text == NULL) { *n_tokens = 0; return; }

    /* ---- ① 懒加载：建 sorted_vocab（第一次 encode 才排序）---- */
    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = (TokenIndex *)malloc((size_t)t->vocab_size * sizeof(TokenIndex));
        if (t->sorted_vocab == NULL) { *n_tokens = 0; return; }
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];   /* 记地址，不复制字符串 */
            t->sorted_vocab[i].id  = i;             /* ★ 把原始编号一起带走 */
        }
        qsort(t->sorted_vocab, (size_t)t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    size_t buf_size = (size_t)t->max_token_length * 2 + 1 + 2;
    char *str_buffer = (char *)malloc(buf_size);
    if (str_buffer == NULL) { *n_tokens = 0; return; }
    size_t str_len = 0;

    *n_tokens = 0;
    if (bos) tokens[(*n_tokens)++] = 1;
    /* dummy_prefix：BPE 风格要求句首补一个空格。空串不能加，否则凭空多出空格 token */
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix >= 0) tokens[(*n_tokens)++] = dummy_prefix;
    }

    /* ---- ② 逐字符解析 UTF-8 + 查表 + byte fallback ---- */
    for (const char *c = text; *c != '\0'; c++) {
        if ((*c & 0xC0) != 0x80) str_len = 0;      /* 首字节/ASCII -> 新字符，清缓冲 */
        str_buffer[str_len++] = *c;
        str_buffer[str_len]   = '\0';               /* 每步补 '\0'，随时能查表 */
        /* 下一个字节是 UTF-8 后续字节（10xxxxxx）-> 还没读完，继续收集
         * ★ str_len < 4 是防越界的护栏：损坏序列会无限往缓冲里塞 */
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) continue;

        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            /* byte fallback：拆成逐字节 token。绝不能跳过 —— 跳过等于把这个字符
             * 从输入里删掉，模型会看到一个语义完全不同的句子 */
            for (size_t i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;
    }

    /* ---- ③ 贪心合并：反复找 score 最高（最接近 0）的相邻对合并 ---- */
    while (1) {
        float best_score = -1e10f;   /* 所有真实 score 都是负的，初值必须够小 */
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

    /* ---- ④ 加 EOS ---- */
    if (eos) tokens[(*n_tokens)++] = 2;
    free(str_buffer);
}

/* token id -> 原始字节串（Day 9 第 6 段）
 * ★ 两个坑：BOS 后面的 dummy_prefix 要跳过；<0xXX> 要还原成真字节。 */
static char *decode(Tokenizer *t, int prev_token, int token)
{
    char *piece = t->vocab[token];
    if (prev_token == 1 && piece[0] == ' ') piece++;   /* 坑 1 */
    unsigned char byte_val = 0;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1)   /* 坑 2 */
        piece = (char *)t->byte_pieces + byte_val * 2;
    return piece;
}

/* 安全打印一个词元的原文（过滤控制字符，避免终端被转义序列搞花） */
static void safe_printf(const char *piece)
{
    if (piece == NULL) return;
    if (piece[0] == '\0') return;
    if (piece[1] == '\0') {
        /* ★ 必须转成 unsigned char 再传给 isprint/isspace，
         *   否则 0x80 以上的字节会被当成负数，触发未定义行为（Day 9 踩过） */
        unsigned char byte_val = (unsigned char)piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    printf("%s", piece);
}

/* 转义打印：把换行/制表/回车显示成 \n \t \r，控制字符显示成 \xNN
 * 输入：const char* s
 * 输出：无（直接 printf）
 * 为什么要它存在：BOS 词元 "\n<s>\n" 里真的带换行符，
 *              直接 printf 会把表格撑成两行，列全对不齐。
 *              表格里必须用这个版本；正文里用 safe_printf。 */
static void escape_print(const char *s)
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
 * 教学辅助工具
 * ========================================================================*/

/* 打印一个向量（前 n 个分量），统一格式 */
static void vec_print(const char *label, const float *x, int n)
{
    printf("    %-18s [", label);
    for (int i = 0; i < n; i++) {
        printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
    }
    printf("]\n");
}

/* 可复现的伪随机数（线性同余，和 Day 7 / Day 10 完全一样）
 * ★ 教学程序必须"每次运行结果一样"，否则学员没法判断自己抄写有没有抄错 */
static void fill_pseudo_random(float *buf, int n, unsigned int seed)
{
    for (int i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        buf[i] = ((float)((seed >> 16) & 0x7FFF) / 16384.0f) - 1.0f;  /* [-1, 1) */
    }
}

/* 打印一个注意力权重"字符块"：把 [0,1] 的概率映射到 10 个字符
 * 输入：float a（概率，0~1）
 * 输出：无（直接 putchar）
 * 为什么要它存在：打印 20 个小数位不如画一排小方块直观，
 *              终端里 '.' 到 '@' 的 10 个字符刚好组成一把"概率尺子"。 */
static void att_block(float a)
{
    static const char *ramp = " .:-=+*#%@";   /* ★ 静态局部数组：10 档字符尺 */
    int idx = (int)(a * 10.0f);   /* 截断：0.99 -> 9，1.00 -> 10（下面夹到 9） */
    if (idx < 0) idx = 0;
    if (idx > 9) idx = 9;
    putchar(ramp[idx]);
}

/* 按优先级依次尝试若干路径，返回第一个能打开的
 * 输入：const char** paths、int n、char* chosen（输出缓冲）、size_t chosen_size
 * 输出：成功返回 chosen，失败返回 NULL
 * 为什么要它存在：学员可能站在 LLM.C/ 下（data/xxx）也可能站在 days/ 下
 *              （../data/xxx）。与其崩，不如自己按顺序试一遍。 */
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

/* ===========================================================================
 * 演示 1：Q / K / V 的三句话
 * ========================================================================*/
static void demo_qkv_intuition(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] Q / K / V 的直觉 —— 三句话\n");
    printf("========================================================\n");
    printf("\n");
    printf("     Q（query，查询） = 我在找什么\n");
    printf("     K（key，  键）   = 我是什么\n");
    printf("     V（value，值）   = 我携带的信息\n");
    printf("\n");
    printf("  【图书馆类比】\n");
    printf("\n");
    printf("     你 --手握检索单「量子力学」--> 书架\n");
    printf("      |                              |\n");
    printf("      | Q = 检索词「量子力学」        | K_物理 = 「物理」\n");
    printf("      |                              | K_历史 = 「历史」\n");
    printf("      |                              | K_小说 = 「小说」\n");
    printf("      |                              |\n");
    printf("      |  ① 逐本比对标签（点积）      | V_* = 每本书的正文\n");
    printf("      |  ② softmax 归一化            |\n");
    printf("      v  ③ 按权重混合正文            |\n");
    printf("     out = 0.60*V_物理 + 0.27*V_历史 + 0.13*V_小说\n");
    printf("\n");
    printf("  ★ 三句话的三个关键结论：\n");
    printf("    · K 只用来「被打分」，V 只用来「被混合」，两者是两次独立投影\n");
    printf("    · 权重是「软」的：0.60/0.27/0.13，不是选一本扔两本\n");
    printf("    · t 只取 0..pos：每个 token 只能看到自己和它前面的人（因果性）\n");
    printf("\n");
    printf("  【落到公式上：只有三行】\n");
    printf("\n");
    printf("     scores[t] = (q · k_t) / sqrt(head_size)   t = 0..pos   ① 打分\n");
    printf("     att[t]    = softmax(scores[0..pos])                      ② 归一化\n");
    printf("     out[i]    = Σ_t att[t] * v_t[i]                         ③ 加权求和\n");
    printf("\n");
    printf("  【两个绝对不能混的量】\n");
    printf("\n");
    printf("     att[t]   标量  「注意力分给了 t 多少」      -> 用来可视化（热力图）\n");
    printf("     out[i]   向量  「本次 forward 的注意力输出」 -> 送进 wo 投影\n");
    printf("\n");
    printf("  【为什么必须有注意力？】\n");
    printf("     RNN    ：x_t 只能看 x_{t-1}，信息走 100 步才到最后，梯度传不回来\n");
    printf("     注意力：x_t 可以**直接**看到任意 t'<t，一次到位，路径长度恒定\n");
    printf("            -> 这就是 Day 12 残差连接要配合的「梯度高速公路」\n");
}

/* ===========================================================================
 * 演示 2：手写单头注意力（head_size = 4，对着纸笔验算）
 * ========================================================================*/
static void demo_single_head(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] 手写单头注意力 —— head_size=4 的手算例子\n");
    printf("========================================================\n");

    const int head_size = 4;   /* 每个头 4 维，点积手算只需 4 次乘法 */
    const int n_keys    = 3;   /* 3 个历史 token：t = 0, 1, 2 */

    /* --- 构造一个能手算的极小例子 ---
     * q  = [1, 0, 1, 0]     检索词 = 「成分A + 成分C」
     * k0 = [1, 0, 1, 0]     完全一样   -> 点积 2.0（最大）
     * k1 = [0, 1, 1, 0]     共享一个成分 -> 点积 1.0
     * k2 = [1, 1, 0, 0]     共享一个成分 -> 点积 1.0
     * ★ 刻意选成"一个完全相同 + 两个各共享一半"，纸笔能直接验算。 */
    const float q[4] = { 1.0f, 0.0f, 1.0f, 0.0f };
    const float K[3 * 4] = {
        1.0f, 0.0f, 1.0f, 0.0f,   /* t=0 */
        0.0f, 1.0f, 1.0f, 0.0f,   /* t=1 */
        1.0f, 1.0f, 0.0f, 0.0f    /* t=2 */
    };
    /* v 挑成三个不同的单位向量 e0 / e1 / e2
     * ★ 这样加权求和的结果就是 [att0, att1, att2, 0]，
     *   注意力权重和输出长得一模一样，验算特别直观。 */
    const float V[3 * 4] = {
        1.0f, 0.0f, 0.0f, 0.0f,   /* t=0 -> e0 */
        0.0f, 1.0f, 0.0f, 0.0f,   /* t=1 -> e1 */
        0.0f, 0.0f, 1.0f, 0.0f    /* t=2 -> e2 */
    };

    float att[8] = {0};
    float out[4] = {0};

    attention_single_head(q, K, V, n_keys, head_size, att, out, 1);

    printf("\n  【手算对照表（拿笔跟着算一遍）】\n");
    printf("    点积：q·k0 = 1*1 + 0*0 + 1*1 + 0*0 = 2.0\n");
    printf("          q·k1 = 1*0 + 0*1 + 1*1 + 0*0 = 1.0\n");
    printf("          q·k2 = 1*1 + 0*1 + 1*0 + 0*0 = 1.0\n");
    printf("    缩放：sqrt(head_size) = sqrt(4) = 2  ->  score = [1.0, 0.5, 0.5]\n");
    printf("    softmax：e^1.0=2.718282, e^0.5=1.648721\n");
    printf("             和 = 2.718282 + 1.648721 + 1.648721 = 6.015724\n");
    printf("             att = [0.451863, 0.274069, 0.274069]\n");
    printf("    加权：v0=e0, v1=e1, v2=e2\n");
    printf("          out = 0.451863*e0 + 0.274069*e1 + 0.274069*e2\n");
    printf("              = [0.451863, 0.274069, 0.274069, 0.0]\n");
    printf("\n");

    /* --- 自动对拍：程序结果 vs 手算预期 --- */
    const float want_att[3] = { 0.4518634f, 0.2740692f, 0.2740692f };
    const float want_out[4] = { 0.4518634f, 0.2740692f, 0.2740692f, 0.0f };
    float max_err = 0.0f;
    for (int i = 0; i < 3; i++) {
        float e = fabsf(att[i] - want_att[i]);
        if (e > max_err) max_err = e;
    }
    for (int i = 0; i < 4; i++) {
        float e = fabsf(out[i] - want_out[i]);
        if (e > max_err) max_err = e;
    }
    printf("  【自动对拍】程序输出 vs 手算预期，最大绝对误差 = %.3e\n", (double)max_err);
    printf("    %s\n", (max_err < 1e-5f) ? "[通过] 你的理解正确" : "[不通过] 检查上面的计算");

    float sum = 0.0f;
    for (int i = 0; i < n_keys; i++) sum += att[i];
    printf("    Σ att[t] = %.8f  %s\n", (double)sum,
           (fabsf(sum - 1.0f) < 1e-6f) ? "[OK] 必须是 1" : "[FAIL] 归一化失败");

    printf("\n  ★ 为什么选 v0=e0, v1=e1, v2=e2 这种\"极端\"例子？\n");
    printf("    因为加权平均的坐标就是权重本身：out[i] = att[i]。\n");
    printf("    真实模型里 v 是稠密向量，看不出这层结构；\n");
    printf("    这个小例子把\"注意力权重\"和\"输出\"的关系直接摆在你面前。\n");
    printf("\n");
    printf("  ★ 再看一个极端：把 k1、k2 都换成和 k0 一样会怎样？\n");
    printf("    score = [1.0, 1.0, 1.0] -> att = [1/3, 1/3, 1/3]（完全均匀）\n");
    printf("    out = (v0+v1+v2)/3 —— 这时注意力**没有任何选择性**。\n");
    printf("    ★ 记住这个反例：q 和 k 越像，点积越大，注意力越集中。\n");
}

/* ===========================================================================
 * 演示 3：为什么除以 sqrt(head_size) —— 数值实验
 * ========================================================================*/
static void demo_scaling(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] 为什么除以 sqrt(head_size) —— 用数字说话\n");
    printf("========================================================\n");
    printf("\n");
    printf("  【理论】假设 q、k 分量独立、均值 0、方差 1：\n");
    printf("    dot = Σ_{i=1..d} q_i * k_i\n");
    printf("    E[dot] = 0（正负抵消）\n");
    printf("    Var[dot] = Σ Var[q_i*k_i] = Σ E[q_i^2]*E[k_i^2] = Σ 1*1 = d\n");
    printf("  ★ 所以标准差 = sqrt(d)。**方差相加，不是标准差相加**。\n");
    printf("    除以 sqrt(d) 之后标准差 = sqrt(d)/sqrt(d) = 1.0，与维度无关。\n");
    printf("    （如果除以 d 的话方差才是 1，但那样会把分数压得太小，\n");
    printf("      softmax 恒等于平均分配，注意力失去选择性）\n");

    /* --- 实验 A：head_size 越大，点积量级越大 --- */
    printf("\n");
    printf("  【实验 A】固定 %d 个 key，改变 head_size，实测点积的量级\n", 200);
    printf("\n");
    printf("    head_size   sqrt(hs)   裸点积最大值   裸点积标准差   实测/理论   缩放后标准差\n");
    printf("    ---------   --------   ------------   ------------   ---------   ------------\n");

    const int n_keys = 8;
    const int n_big  = 200;   /* ★ 标准差要估得准，样本必须多。
                               *   8 个样本的标准差有 25% 左右的相对误差，
                               *   拿来验证 sqrt(d) 这种规律会看到"对不上"的假象。
                               *   200 个样本的相对误差降到 5% 以内。 */
    const int sizes[5] = { 4, 16, 64, 256, 1024 };

    for (int si = 0; si < 5; si++) {
        int d = sizes[si];
        float *qq = (float *)malloc((size_t)d * sizeof(float));
        float *kk = (float *)malloc((size_t)n_big * (size_t)d * sizeof(float));
        if (qq == NULL || kk == NULL) {
            free(qq); free(kk);
            printf("    内存不足，跳过 head_size=%d\n", d);
            continue;
        }
        fill_pseudo_random(qq, d, 20250910u + (unsigned int)d);
        fill_pseudo_random(kk, n_big * d, 880711u + (unsigned int)d);
        /* ★ 关键：把每个分量乘 sqrt(3)，让**方差正好是 1**。
         *   理由：fill_pseudo_random 产生的是 [-1,1) 均匀分布，
         *   而均匀分布 [-1,1) 的方差是 1²/3 = 1/3，不是 1。
         *   理论的 Var[dot] = head_size 前提是"每个分量方差 = 1"，
         *   不归一化的话实测标准差只有 sqrt(d/3)，和理论对不上。
         *   ★ 这就是"做数值实验之前必须先检查前提条件"的最好例子：
         *     对不上的时候，先怀疑自己的实验设置，而不是怀疑理论。 */
        for (int i = 0; i < d; i++) qq[i] *= 1.7320508f;   /* sqrt(3) */
        for (int i = 0; i < n_big * d; i++) kk[i] *= 1.7320508f;

        float max_abs = 0.0f, sum = 0.0f, sum2 = 0.0f;
        int n = 0;
        for (int t = 0; t < n_big; t++) {
            float dot = 0.0f;
            for (int i = 0; i < d; i++) dot += qq[i] * kk[t * d + i];
            if (fabsf(dot) > max_abs) max_abs = fabsf(dot);
            sum  += dot;
            sum2 += dot * dot;
            n++;
        }
        float mean = sum / (float)n;
        float var  = sum2 / (float)n - mean * mean;   /* 中心化方差 */
        float std  = sqrtf(var);

        printf("    %9d   %8.4f   %12.4f   %12.4f   %8.4f   %12.4f\n",
               d, (double)sqrtf((float)d), (double)max_abs, (double)std,
               (double)(std / (double)sqrtf((float)d)),
               (double)(std / (double)sqrtf((float)d)));

        free(qq);
        free(kk);
    }
    printf("\n  ★ 看第 4 列和第 2 列：实测标准差 ≈ sqrt(head_size)（实测/理论 ≈ 1.0）。\n");
    printf("    head_size=64 时裸点积最大值就到 ±24，1024 时到 ±80 —— 已经远离 softmax\n");
    printf("    能安全处理的量级（float32 的 exp 上限在 x ≈ 88.7）。\n");
    printf("    而最后两列恒为 1.0 —— 缩放之后点积的量级**和维度彻底无关**了。\n");

    /* --- 实验 B：不缩放 vs 缩放，softmax 权重对比 --- */
    printf("\n");
    printf("  【实验 B】dim=64 的同一组 q/k，两种缩放方式对比\n");
    printf("    （★ 下面是用可复现伪随机数据跑出来的真实结果，每次运行完全一样）\n");
    printf("\n");

    const int d = 64;
    float *qq = (float *)malloc((size_t)d * sizeof(float));
    float *kk = (float *)malloc((size_t)n_keys * (size_t)d * sizeof(float));
    if (qq == NULL || kk == NULL) {
        printf("    内存不足，跳过实验 B\n");
        free(qq); free(kk);
        return;
    }
    fill_pseudo_random(qq, d, 20250910u + (unsigned int)d);
    fill_pseudo_random(kk, n_keys * d, 880711u + (unsigned int)d);
    /* ★ 同样先归一化到方差 1（乘 sqrt(3)）。理由见实验 A 的注释：
     *   [-1,1) 均匀分布的方差是 1/3，不归一化对不上理论。
     *   归一化之后 dim=64 的点积标准差正好是 sqrt(64) = 8.0，
     *   不缩放时权重就已经开始饱和（最大权重 > 0.7），
     *   而真实训练后的模型 q/k 还会更大，饱和只会更严重。 */
    for (int i = 0; i < d; i++) qq[i] *= 1.7320508f;
    for (int i = 0; i < n_keys * d; i++) kk[i] *= 1.7320508f;

    float w_raw[8], w_scaled[8];
    printf("              ");
    for (int t = 0; t < n_keys; t++) printf("     t=%d   ", t);
    printf("\n");
    printf("    ------------------------------------------------------------------\n");

    for (int t = 0; t < n_keys; t++) {
        float dot = 0.0f;
        for (int i = 0; i < d; i++) dot += qq[i] * kk[t * d + i];
        w_raw[t]    = dot;                            /* 不缩放 */
        w_scaled[t] = dot / sqrtf((float)d);          /* 缩放 */
    }
    /* ★ 两行分数并排打：先打标签再打全部数字，不能在循环里打标签
     *   （那样会变成"标签 数字 标签 数字 ..."，眼睛根本对不齐列） */
    printf("    裸点积    ");
    for (int t = 0; t < n_keys; t++) printf(" %+10.3f", (double)w_raw[t]);
    printf("\n    缩放后    ");
    for (int t = 0; t < n_keys; t++) printf(" %+10.3f", (double)w_scaled[t]);
    printf("\n\n");

    /* 权重要各自存一份副本才能分别 softmax（softmax 是原地修改） */
    float tmp_raw[8], tmp_scaled[8];
    for (int t = 0; t < n_keys; t++) { tmp_raw[t] = w_raw[t]; tmp_scaled[t] = w_scaled[t]; }
    softmax(tmp_raw, n_keys);
    softmax(tmp_scaled, n_keys);

    printf("    不缩放权重:");
    for (int t = 0; t < n_keys; t++) printf(" %9.6f", (double)tmp_raw[t]);
    printf("\n    缩放后权重:");
    for (int t = 0; t < n_keys; t++) printf(" %9.6f", (double)tmp_scaled[t]);
    printf("\n    不缩放热图:");
    for (int t = 0; t < n_keys; t++) att_block(tmp_raw[t]);
    printf("   (空格->'.'->':'->'-'->'='->'+'->'*'->'#'->'%%'->'@' 共 10 档)\n");
    printf("    缩放后热图:");
    for (int t = 0; t < n_keys; t++) att_block(tmp_scaled[t]);
    printf("\n\n");

    float max_raw = 0.0f, max_scaled = 0.0f;
    for (int t = 0; t < n_keys; t++) {
        if (tmp_raw[t]    > max_raw)    max_raw = tmp_raw[t];
        if (tmp_scaled[t] > max_scaled) max_scaled = tmp_scaled[t];
    }
    printf("    不缩放时最大权重 = %.6f  （越接近 1 越说明 softmax 饱和了）\n", (double)max_raw);
    printf("    缩放后最大权重   = %.6f\n", (double)max_scaled);
    printf("\n");
    printf("  【结论：softmax 饱和的三个后果】\n");
    printf("    ① 注意力退化成「只看一个 token」，多头的意义全部消失\n");
    printf("    ② 反向传播时 softmax 导数 ∝ p(1-p)，p->1 时导数->0 = 梯度消失\n");
    printf("    ③ 训练时 q/k 会互相\"躲开\"以免打分爆炸，这就是 LLM 内部\n");
    printf("       logits 越往深层越大的压力，也是必须配 RMSNorm（拉回输入）\n");
    printf("       和 temperature（压平输出）的原因。\n");
    printf("\n");
    printf("  ★ 关键公式：要让标准差压到 1 -> 除以 sqrt(d)；要让方差压到 1 -> 除以 d。\n");
    printf("    √ 是\"标准差\"和\"方差\"之间的桥，所以缩放因子是 sqrt(head_size) 而不是 head_size。\n");
    printf("\n");
    printf("  ★ 顺便回答一个常见疑问：为什么**不**用可学习的缩放参数？\n");
    printf("    因为缩放因子的作用是\"抵消维度带来的量级漂移\"，\n");
    printf("    这是一个数学事实（方差相加律），不是数据相关的模式。\n");
    printf("    而 attention 里的 out projection 才是需要学习的，\n");
    printf("    它由 wo 矩阵承担（Day 12 会看到 wo 的形状是 (288, 288)）。\n");

    free(qq);
    free(kk);
}

/* ===========================================================================
 * 演示 4：多头注意力的 split / merge
 * ========================================================================*/
static void demo_multi_head(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] 多头注意力 —— 切 6 个头再拼回去\n");
    printf("========================================================\n");

    /* stories15M 的真实配置 */
    const int dim       = 288;
    const int n_heads   = 6;
    const int head_size = dim / n_heads;   /* = 48 */

    printf("\n");
    printf("  【stories15M 的真实参数】\n");
    printf("    dim       = %d\n", dim);
    printf("    n_heads   = %d\n", n_heads);
    printf("    head_size = dim / n_heads = %d / %d = %d\n", dim, n_heads, head_size);
    printf("    验证：n_heads * head_size = %d * %d = %d %s\n",
           n_heads, head_size, n_heads * head_size,
           (n_heads * head_size == dim) ? "[OK] 等于 dim" : "[FAIL] 不等于 dim！");
    printf("\n");
    printf("  【为什么参数量不变？】\n");
    printf("    单头：1 个 (288, 288) 矩阵 = %d 个权重\n", dim * dim);
    printf("    多头：6 个 (48, 288) 矩阵 = 6 * %d = %d 个权重\n", head_size * dim,
           6 * head_size * dim);
    printf("    ★ 完全一样。**免费涨表达力** —— 深度学习里最划算的交易。\n");

    /* --- split 演示 --- */
    printf("\n");
    printf("  【split：把 q 切成 %d 段，每段 %d 维】\n", n_heads, head_size);
    printf("\n");
    printf("    q (dim=%d 维，1 个连续数组)\n", dim);
    printf("    |-- q + 0*%d = [%3d..%3d]  <- 头 0\n", head_size,
           0 * head_size, 0 * head_size + head_size - 1);
    printf("    |-- q + 1*%d = [%3d..%3d]  <- 头 1\n", head_size,
           1 * head_size, 1 * head_size + head_size - 1);
    printf("    |-- q + 2*%d = [%3d..%3d]  <- 头 2\n", head_size,
           2 * head_size, 2 * head_size + head_size - 1);
    printf("    |-- q + 3*%d = [%3d..%3d]  <- 头 3\n", head_size,
           3 * head_size, 3 * head_size + head_size - 1);
    printf("    |-- q + 4*%d = [%3d..%3d]  <- 头 4\n", head_size,
           4 * head_size, 4 * head_size + head_size - 1);
    printf("    +-- q + 5*%d = [%3d..%3d]  <- 头 5  <- 最后一格正好是 %d = dim-1\n",
           head_size, 5 * head_size, 5 * head_size + head_size - 1, dim - 1);
    printf("\n");
    printf("  ★ 为什么这样切是对的？\n");
    printf("    wq 的布局是 (out, in) 行优先：wq[i*dim + j] 里 i 是输出神经元编号。\n");
    printf("    训练时 wq 就学到了「第 0~%d 行专门喂给头 0，第 %d~%d 行喂给头 1」。\n",
           head_size - 1, head_size, 2 * head_size - 1);
    printf("    所以取头 h 的 q 只需要跳过前 h*%d 行 —— 这就是 `q + h*head_size`。\n", head_size);
    printf("    ★ 是**切片**不是拷贝：6 段互不重叠，6 个头可以真正并行。\n");

    /* 真的切一次，打印首尾分量 */
    float *q = (float *)malloc((size_t)dim * sizeof(float));
    if (q == NULL) {
        printf("\n    内存不足，跳过切分演示\n");
        free(q);
        return;
    }
    fill_pseudo_random(q, dim, 20260101u);
    printf("\n  【真的切一次：每个头的首末分量】\n");
    printf("    头  h   偏移 h*%d   q[偏移]      q[偏移+%d]\n", head_size, head_size - 1);
    for (int h = 0; h < n_heads; h++) {
        const float *qh = q + h * head_size;   /* ★ 就是这一行：切片 */
        printf("    %2d   %8d   %+9.5f   %+9.5f\n",
               h, h * head_size, (double)qh[0], (double)qh[head_size - 1]);
    }
    printf("\n");
    printf("  ★ 地址验证：q + h*%d 每次前进 %d 个 float = %d 字节\n",
           head_size, head_size, head_size * 4);
    printf("    q 本身在 %p\n", (void *)q);
    printf("    q + 3*%d 在 %p  （地址差 = %ld 字节 = 3 * %d * 4）\n",
           head_size, (void *)(q + 3 * head_size),
           (long)((char *)(q + 3 * head_size) - (char *)q), head_size);
    free(q);

    /* --- merge 演示 --- */
    printf("\n");
    printf("  【merge：%d 个头拼回 %d 维 —— 代码里只有这几行】\n", n_heads, dim);
    printf("\n");
    printf("      float* xb = s->xb + h * head_size;   // 头 h 的输出写进第 h 段\n");
    printf("      memset(xb, 0, head_size * sizeof(float));\n");
    printf("      for (int t = 0; t <= pos; t++)\n");
    printf("          for (int i = 0; i < head_size; i++)\n");
    printf("              xb[i] += att[t] * v_t[i];\n");
    printf("\n");
    printf("    xb (dim=%d 维)\n", dim);
    printf("    |-- [  0.. %2d]  <- 头 0 的 %d 维输出（memset 清零后累加得到）\n",
           head_size - 1, head_size);
    printf("    |-- [%3d.. %3d]  <- 头 1\n", head_size, 2 * head_size - 1);
    printf("    |-- [%3d.. %3d]  <- 头 2\n", 2 * head_size, 3 * head_size - 1);
    printf("    |-- [%3d.. %3d]  <- 头 3\n", 3 * head_size, 4 * head_size - 1);
    printf("    |-- [%3d.. %3d]  <- 头 4\n", 4 * head_size, 5 * head_size - 1);
    printf("    +-- [%3d.. %3d]  <- 头 5  <- 最后一格正好是 %d\n",
           5 * head_size, dim - 1, dim - 1);
    printf("\n");
    printf("  ★ 为什么 merge 是「免费」的？\n");
    printf("    因为 6 个头写的区间 [h*%d, h*%d+%d) 互不重叠！\n",
           head_size, head_size, head_size);
    printf("    不需要任何额外的 memcpy：每个头各自清自己那段、各自累加，\n");
    printf("    等 6 个头都跑完，xb 里就是拼好的 %d 维向量。\n", dim);
    printf("    ★ 顺带一个细节：xb 在进循环前装的是 rmsnorm 之后的 x_b，\n");
    printf("      注意力结果**直接覆盖**它，于是省下一个 (dim,) 的缓冲区。\n");
    printf("      「用完就扔」是 C 内存管理的常用套路（Day 4 讲过）。\n");
    printf("\n");
    printf("  ★ 那 6 个头算出来的结果怎么\"融合\"成一句话？\n");
    printf("    注意力输出拼接后还要过一个 wo 矩阵：(288, 288) 的线性变换。\n");
    printf("    wo 的作用是「让 6 个头学会互相协作」—— 不加 wo 的话，\n");
    printf("    6 个头各说各的，只是简单拼接，表达力浪费。\n");
    printf("    Day 12 的第 ⑤ 步就是这次 matmul。\n");
    printf("\n");
    printf("  ★ 最后回答一个常见误解：多头 = 6 次独立的小注意力？\n");
    printf("    不是「6 个小模型」。6 个头共享同一份 x_b（输入完全相同），\n");
    printf("    只是在 **q / k / v 的投影权重**上不同（wq 的不同行段）。\n");
    printf("    所以多头是「同一个问题的 6 种看法」，而不是 6 个独立问题。\n");
}

/* ===========================================================================
 * 演示 5：GQA（多查询分组）
 * ========================================================================*/
static void demo_gqa(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] GQA 多查询分组 —— 多个 Q 头共享一组 KV\n");
    printf("========================================================\n");

    /* 先说 stories15M 的实际情况 */
    printf("\n");
    printf("  【stories15M 的真实情况：GQA 根本没生效】\n");
    printf("    n_heads    = 6\n");
    printf("    n_kv_heads = 6\n");
    printf("    kv_mul     = n_heads / n_kv_heads = 6 / 6 = 1\n");
    printf("    ★ kv_mul = 1 -> h / kv_mul = h / 1 = h，恒等映射，\n");
    printf("      6 个 Q 头各有自己的 K/V。这就是标准的多头注意力（MHA）。\n");
    printf("      所以 stories15M 的 kv_dim = dim = 288，wk/wv 形状和 wq 一样。\n");
    printf("    ★ 但代码必须完整支持 kv_mul > 1：Llama-2 7B 是 32/8 = 4。\n");

    /* 用一个 kv_mul=3 的假想配置做实验 */
    const int dim        = 288;
    const int n_heads    = 6;
    const int n_kv_heads = 2;                        /* ★ 故意设成 2，触发 GQA */
    const int head_size  = dim / n_heads;
    const int kv_mul     = n_heads / n_kv_heads;      /* = 3 */
    const int kv_dim     = (dim * n_kv_heads) / n_heads;  /* = 96 */
    const int seq_len    = 256;
    const int n_layers   = 6;

    printf("\n");
    printf("  【假想一个 GQA 配置：n_heads=6, n_kv_heads=2】\n");
    printf("    head_size = dim / n_heads           = %d / %d = %d\n", dim, n_heads, head_size);
    printf("    kv_mul    = n_heads/n_kv_heads      = %d / %d = %d\n", n_heads, n_kv_heads, kv_mul);
    printf("    kv_dim    = dim*n_kv_heads/n_heads  = %d*%d/%d = %d\n",
           dim, n_kv_heads, n_heads, kv_dim);
    printf("    ★ 关键：kv_dim = %d 只有 dim = %d 的 1/%d，GQA 省的就是这一块。\n",
           kv_dim, dim, dim / kv_dim);

    /* --- 头映射表 --- */
    printf("\n");
    printf("  【头映射表：h / kv_mul 把 %d 个 Q 头映射到 %d 个 KV 头】\n", n_heads, n_kv_heads);
    printf("\n");
    printf("     Q 头  h    h/kv_mul    读到的 KV 头   KV 在 cache 里的偏移\n");
    printf("    -----  ---  ----------   ------------  -------------------\n");
    for (int h = 0; h < n_heads; h++) {
        int kvh = kv_head_of(h, kv_mul);
        printf("      %2d   %3d       %3d            %d          (h/%d)*%d = %d\n",
               h, h, h / kv_mul, kvh, kv_mul, head_size, kvh * head_size);
    }
    printf("\n");
    printf("    ★ 验证：Q 头 0,1,2 -> KV 头 0；Q 头 3,4,5 -> KV 头 1。\n");
    printf("      这就是 GQA 的**全部**逻辑，就一行 `h / kv_mul`。\n");

    /* --- 显存对比 --- */
    printf("\n");
    printf("  【显存对比：KV cache = n_layers * seq_len * kv_dim * 4 字节 * 2】\n");
    printf("\n");
    long long mha_bytes = (long long)n_layers * seq_len * dim * 4 * 2;
    long long gqa_bytes = (long long)n_layers * seq_len * kv_dim * 4 * 2;
    printf("    标准 MHA（n_kv_heads = 6，kv_dim = %d）：\n", dim);
    printf("        %d 层 * %d 位置 * %d 维 * 4 字节 * 2 = %lld 字节 = %.2f MB\n",
           n_layers, seq_len, dim, mha_bytes, (double)mha_bytes / 1048576.0);
    printf("    GQA（n_kv_heads = 2，kv_dim = %d）：\n", kv_dim);
    printf("        %d 层 * %d 位置 * %d 维 * 4 字节 * 2 = %lld 字节 = %.2f MB\n",
           n_layers, seq_len, kv_dim, gqa_bytes, (double)gqa_bytes / 1048576.0);
    printf("    ★ 省了 %.2f 倍（正好是 kv_mul = %d）\n",
           (double)mha_bytes / (double)gqa_bytes, kv_mul);

    /* --- Llama-2 7B 的真实数字 --- */
    printf("\n");
    printf("  【放大到 Llama-2 7B，看这个优化为什么必须做】\n");
    printf("\n");
    {
        const int L = 32, SL = 4096, D = 4096, H = 32;
        printf("    7B 配置：n_layers=%d, dim=%d, n_heads=%d, seq_len=%d\n", L, D, H, SL);
        printf("\n");
        printf("    方案                     n_kv_heads  kv_dim   KV cache 大小\n");
        printf("    ----------------------   ----------  -------  ---------------\n");
        const int kvhs[3] = { 32, 8, 2 };
        for (int i = 0; i < 3; i++) {
            int kvh = kvhs[i];
            int kvd = (D * kvh) / H;
            int mul = H / kvh;
            long long bytes = (long long)L * SL * kvd * 4 * 2;
            printf("    %-22s %10d  %7d  %6.2f GB  (kv_mul=%d)\n",
                   (kvh == 32) ? "标准 MHA" : ((kvh == 8) ? "Llama-2 7B 实际" : "激进 MQA"),
                   kvh, kvd, (double)bytes / 1073741824.0, mul);
        }
        printf("\n");
        printf("    ★ 标准 MHA 4GB -> 7B 用的 1GB：上下文开到 32K 时 4GB -> 32GB，\n");
        printf("      比 7B 权重本身（13GB）还大。这就是 GQA 在 2023 年被提出的原因。\n");
        printf("      论文实测：n_kv_heads=8 vs 32 只差 0.2 个点，质量几乎不掉。\n");
    }

    printf("\n");
    printf("  【为什么共享 KV 不损失质量？—— 直觉】\n");
    printf("      关键发现：**打分只需要\"够用\"的信息，混合信息才需要\"丰富\"**。\n");
    printf("      Q 头（用来打分）需要 32 份不同的探针，才有 32 种不同的\"找法\"；\n");
    printf("      K/V 头（被匹配、被混合）用 8 份就够了 —— 一个头的输出\n");
    printf("      反正会被 4 个 Q 头的加权和共享，粗一点的信息已经够用。\n");
    printf("      这就像：4 个学生在同一份参考资料上做笔记，笔记可以共用。\n");

    /* --- 数值实验：证明头 0/1/2 读到的 K 完全一样 --- */
    printf("\n");
    printf("  【数值实验：给 %d 组 KV 头填入可区分的数据，看 Q 头读到的是哪一组】\n", n_kv_heads);
    printf("\n");

    long long cache_size = (long long)n_layers * seq_len * kv_dim;
    float *kc = (float *)calloc((size_t)cache_size, sizeof(float));
    float *vc = (float *)calloc((size_t)cache_size, sizeof(float));
    if (kc == NULL || vc == NULL) {
        printf("    内存不足，跳过数值实验\n");
        free(kc); free(vc);
        return;
    }
    /* 关键：让 KV 头 j 的每个元素都带上 j*100 + t 的"身份标记" */
    for (int l = 0; l < n_layers; l++) {
        for (int t = 0; t < seq_len; t++) {
            for (int j = 0; j < n_kv_heads; j++) {
                for (int dd = 0; dd < head_size; dd++) {
                    long long idx = ((long long)l * seq_len + t) * kv_dim + j * head_size + dd;
                    kc[idx] = (float)(j * 100 + t) + (float)dd * 0.001f;
                    vc[idx] = (float)(j * 1000 + t) + (float)dd * 0.001f;
                }
            }
        }
    }

    printf("    在 t=3 这个位置（l=0 所以 loff=0），两个 KV 头的前 4 个分量：\n");
    for (int j = 0; j < n_kv_heads; j++) {
        const float *k = kc + 3 * kv_dim + j * head_size;
        printf("      KV 头 %d 的 k = [", j);
        for (int i = 0; i < 4; i++) printf("%s%8.3f", (i > 0) ? ", " : "", (double)k[i]);
        printf("]   <- 前两位是 %d00+3，身份一目了然\n", j);
    }

    printf("\n    现在看 %d 个 Q 头分别读到了谁：\n", n_heads);
    printf("\n");
    printf("      Q 头  h   KV 头   读到的 k 的前 3 个分量        是谁的数据？\n");
    printf("     -----  ---  ------  -------------------------   ------------\n");
    for (int h = 0; h < n_heads; h++) {
        int j = kv_head_of(h, kv_mul);
        const float *k = kv_cache_load(kc, 0, 3, kv_dim, j, head_size);
        /* 身份标记：k[0] 的整数部分 / 100 就是 KV 头编号 */
        int who = (int)(k[0] / 100.0f);
        printf("        %2d   %3d     %d   %6.1f %8.1f %8.1f   %s\n",
               h, h, j, (double)k[0], (double)k[1], (double)k[2],
               (who == 0) ? "KV 头 0 的数据" : "KV 头 1 的数据");
    }
    printf("\n");
    printf("    ★ Q 头 0、1、2 读到的三个数字**完全一样**（都是 KV 头 0 的），\n");
    printf("      Q 头 3、4、5 读到的是另一组。这就是 kv_mul=%d 的直接后果。\n", kv_mul);

    /* 再用 attention_multihead 跑一次，证明 GQA 真的参与了运算 */
    printf("\n  【用 attention_multihead 跑一次真实的多头注意力（GQA 生效）】\n");
    {
        const int n_pos = 6;   /* 序列长度 6，pos = 0..5 */
        float *qq = (float *)malloc((size_t)dim * sizeof(float));
        float *xbb = (float *)calloc((size_t)dim, sizeof(float));
        float *aa = (float *)calloc((size_t)n_heads * seq_len, sizeof(float));
        if (qq == NULL || xbb == NULL || aa == NULL) {
            printf("      内存不足，跳过\n");
        } else {
            fill_pseudo_random(qq, dim, 31415u);
            attention_multihead(qq, kc, vc, n_pos - 1, n_heads, n_kv_heads,
                                head_size, kv_dim, seq_len, 0, xbb, aa);
            printf("      输入：%d 个位置的伪随机 q（dim=%d），调用 attention_multihead\n", n_pos, dim);
            printf("      注意力权重（行 = 头，列 = 位置 0..%d）：\n", n_pos - 1);
            printf("        头    ");
            for (int t = 0; t < n_pos; t++) printf("  t=%d  ", t);
            printf("\n");
            for (int h = 0; h < n_heads; h++) {
                printf("        %2d    ", h);
                for (int t = 0; t < n_pos; t++) {
                    printf("%.4f ", (double)aa[h * seq_len + t]);
                }
                printf(" (KV 头 %d)\n", kv_head_of(h, kv_mul));
            }
            float row_sum = 0.0f;
            for (int t = 0; t < n_pos; t++) row_sum += aa[0 * seq_len + t];
            printf("      验证：头 0 的 %d 个权重之和 = %.8f（必须是 1）\n", n_pos, (double)row_sum);
            printf("      ★ 注意 t=%d 那一列（pos+1 之后）的权重是 0，那是 calloc 清出来的，\n", n_pos);
            printf("        因为本轮只用 0..%d —— softmax 只处理了 pos+1 = %d 个。\n",
                   n_pos - 1, n_pos);
            printf("        ★ 真实的 forward 里这些位置是**上一次 forward 的脏数据**，\n");
            printf("          所以绝对不能写成 softmax(att, seq_len)。\n");
        }
        free(qq); free(xbb); free(aa);
    }

    /* 反证：如果写成 kv_mul / h 会怎样 */
    printf("\n  【反证实验：写反了会怎样？】\n");
    printf("      错误写法 kv_mul / h：\n");
    printf("      Q 头   h     结果      后果\n");
    printf("     -----  ---  --------  ----------------------------------\n");
    for (int h = 0; h < n_heads; h++) {
        if (h == 0) {
            printf("        0    0     除零崩溃   整数除法 3/0 = SIGFPE，程序直接死\n");
        } else {
            int wrong = kv_mul / h;
            printf("        %d    %d     %-8d  %s\n", h, h, wrong,
                   (wrong >= n_kv_heads) ? "越界！读到相邻 KV 头的数据" : "全部映射到 0，GQA 静默失效");
        }
    }
    printf("\n    ★ 正确写法必须是 h / kv_mul：Q 头多，所以**左操作数是 h**。\n");
    printf("      写成 kv_mul / h 在 h=0 时直接除零崩溃，在 h>kv_mul 时全映射到 0，\n");
    printf("      GQA 退化成\"%d 个 Q 头共用 1 组 KV\"，KV 缓存白白浪费。\n", n_heads);

    free(kc);
    free(vc);
}

/* ===========================================================================
 * 演示 6：KV cache 的价值（重算 vs 缓存，必须数值一致）
 * ========================================================================*/
static void demo_kv_cache(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [6] KV Cache —— 推理加速的核心\n");
    printf("========================================================\n");

    /* --- 6.1 内存布局 --- */
    printf("\n");
    printf("  【6.1 内存布局：三维数组怎么拍成一维】\n");
    printf("\n");
    printf("    C 没有真正的多维数组。(n_layers, seq_len, kv_dim) 只能拍平：\n");
    printf("\n");
    printf("        key_cache[(l * seq_len + t) * kv_dim + d]\n");
    printf("\n");
    printf("        图（n_layers=3, seq_len=4, kv_dim=2）：\n");
    printf("\n");
    printf("        下标    0  1 | 2  3 | 4  5 | 6  7 |  8  9 | 10 11 | 12 13 | 14 15\n");
    printf("                +----+----+----+----+----+-----+-----+-----+-----+\n");
    printf("                l=0,t=0   t=1   t=2   t=3   (l=1 从 8 开始)\n");
    printf("\n");
    printf("        这个下标公式怎么读：\n");
    printf("            l * seq_len * kv_dim  本层起点 loff（跳过前面所有层）\n");
    printf("            + t * kv_dim          跳过本层前面所有位置\n");
    printf("            + d                   层内第 d 个分量\n");

    /* 用 stories15M 的真实数字把 loff 算出来 */
    {
        const int nl = 6, sl = 256, kvd = 288;
        printf("\n");
        printf("    stories15M 的真实数字（n_kv_heads = 6 = n_heads，所以 kv_dim = dim = %d）：\n", kvd);
        printf("        loff = l * %d * %d = l * %d（float 个数）\n",
               sl, kvd, sl * kvd);
        for (int l = 0; l < nl; l++) {
            printf("          l=%d -> loff = %8d  -> 字节偏移 %10d\n",
                   l, l * sl * kvd, l * sl * kvd * 4);
        }
        long long bytes = (long long)nl * sl * kvd * 4 * 2;
        printf("\n");
        printf("        KV cache 总大小 = %d 层 * %d 位置 * %d 维 * 4 字节 * 2（key+value）\n",
               nl, sl, kvd);
        printf("                        = %lld 字节 = %.2f MB\n", bytes, (double)bytes / 1048576.0);
        printf("        ★ 对比：模型权重本身才 60MB，256 长度的 KV cache 就 3.4MB。\n");
        printf("          7B 模型上这个比例会反过来（4GB vs 13GB），所以 GQA 必须有。\n");
    }

    /* --- 6.2 写入：s->k 是一个会滑动的指针 --- */
    printf("\n");
    printf("  【6.2 写入：两行代码，\"写入即缓存\"】\n");
    printf("\n");
    printf("      int loff = l * p->seq_len * kv_dim;          // 本层起点\n");
    printf("      s->k = s->key_cache + loff + pos * kv_dim;   // 当前位置\n");
    printf("      s->v = s->value_cache + loff + pos * kv_dim;\n");
    printf("\n");
    printf("      matmul(s->k, s->xb, w->wk + l*dim*kv_dim, dim, kv_dim);\n");
    printf("                            ^ 直接把结果写进 cache 的当前格子\n");
    printf("\n");
    printf("    ★ 全篇最优雅的地方：**不需要\"算完再拷一份\"这个额外步骤**。\n");
    printf("      matmul 的输出指针就是 cache 里的那个位置，写完即缓存。\n");
    printf("    ★ 读历史时不能用 s->k（它指向 pos），要重新算偏移：\n");
    printf("          key_cache + loff + t*kv_dim + (h/kv_mul)*head_size\n");
    printf("\n");
    printf("    ★★ 一个容易踩的坑：RunState 里的 k / v 是**指针**不是数组，\n");
    printf("      malloc_run_state 根本没有给它们 calloc 空间！\n");
    printf("      它们唯一的值就是\"指向 cache 的某个位置\"。\n");
    printf("      所以 free_run_state 也不能 free(s->k) ——\n");
    printf("      free 一个 cache 内部指针，glibc 会直接 abort 进程。\n");
    printf("      Day 12 会专门讲这一点（RunState 的 13 个字段里就 k/v 是这种）。\n");

    /* --- 6.3 核心实验：重算 vs 缓存 --- */
    printf("\n");
    printf("  【6.3 核心实验：重算 vs 缓存，结果必须完全一致】\n");
    printf("\n");
    printf("    设置：一段 %d 个位置的序列（可复现的伪随机数据）\n", 12);
    printf("          dim = 64, n_heads = 4, head_size = 16, n_kv_heads = 4（kv_mul=1）\n");
    printf("    方式 A（朴素）：每一步把 0..pos 的 K/V 全部重算\n");
    printf("    方式 B（cache）：每步只算当前 pos 的 K/V，历史从 cache 读\n");
    printf("\n");

    {
        const int n_pos   = 12;
        const int dim     = 64;
        const int n_heads = 4;
        const int head_sz = dim / n_heads;   /* 16 */
        const int n_kvh   = n_heads;          /* kv_mul = 1，方便对拍 */
        const int kv_dim  = (dim * n_kvh) / n_heads;
        const int seq_len = 64;                /* cache 分配多留一点余量（真实模型是 256） */
        const int loff    = 0;                /* 只有 1 层，loff = 0 */
        /* ★ 验证：n_kv_heads == n_heads 时 kv_mul == 1，h / kv_mul == h（恒等映射），
         *   两种方式才是在对拍同一件事。GQA 生效时映射不同，
         *   但**只要两种方式用同一个映射，结果依然必须一致**。 */
        int kv_mul = n_heads / n_kvh;
        printf("    本实验 kv_mul = n_heads / n_kv_heads = %d / %d = %d\n",
               n_heads, n_kvh, kv_mul);
        printf("    Q 头 -> KV 头映射: ");
        for (int h = 0; h < n_heads; h++) printf("%d ", kv_head_of(h, kv_mul));
        printf("\n\n");

        /* 一份"真值"：所有位置的 x_b（模拟 6 层里第 0 层归一化之后的激活）
         * ★ 两种方式必须读同一份 x_b，否则比的不是同一件事 */
        float *xs = (float *)malloc((size_t)n_pos * (size_t)dim * sizeof(float));
        float *wk = (float *)malloc((size_t)dim * (size_t)kv_dim * sizeof(float));
        float *wv = (float *)malloc((size_t)dim * (size_t)kv_dim * sizeof(float));
        float *kc = (float *)malloc((size_t)seq_len * (size_t)kv_dim * sizeof(float));
        float *vc = (float *)malloc((size_t)seq_len * (size_t)kv_dim * sizeof(float));
        float *qa = (float *)malloc((size_t)dim * sizeof(float));
        float *outA = (float *)malloc((size_t)dim * sizeof(float));
        float *outB = (float *)malloc((size_t)dim * sizeof(float));
        float *attA = (float *)malloc((size_t)n_heads * (size_t)seq_len * sizeof(float));
        float *attB = (float *)malloc((size_t)n_heads * (size_t)seq_len * sizeof(float));
        float *tmpk = (float *)malloc((size_t)kv_dim * sizeof(float));
        float *tmpv = (float *)malloc((size_t)kv_dim * sizeof(float));
        float *kc2 = (float *)malloc((size_t)seq_len * (size_t)kv_dim * sizeof(float));
        float *vc2 = (float *)malloc((size_t)seq_len * (size_t)kv_dim * sizeof(float));

        if (xs == NULL || wk == NULL || wv == NULL || kc == NULL || vc == NULL ||
            qa == NULL || outA == NULL || outB == NULL ||
            attA == NULL || attB == NULL || tmpk == NULL || tmpv == NULL ||
            kc2 == NULL || vc2 == NULL) {
            printf("    内存不足，跳过实验\n");
            free(xs); free(wk); free(wv); free(kc); free(vc);
            free(qa); free(outA); free(outB); free(attA); free(attB);
            free(tmpk); free(tmpv); free(kc2); free(vc2);
            return;
        }

        fill_pseudo_random(xs, n_pos * dim, 20251101u);
        fill_pseudo_random(wk, dim * kv_dim, 12345u);
        fill_pseudo_random(wv, dim * kv_dim, 67890u);
        memset(kc,  0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
        memset(vc,  0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
        memset(kc2, 0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
        memset(vc2, 0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));

        /* ---- 统计两种方式的乘法次数 ---- */
        long long macs_A = 0, macs_B = 0;

        /* ================= 方式 A：每步重算全部历史 K/V ================= */
        /* for pos in 0..n_pos-1:
         *     for t in 0..pos:
         *         k_t = wk * x_t   （dim*kv_dim 次乘法）
         *         v_t = wv * x_t   （dim*kv_dim 次乘法）
         *     然后用这 pos+1 组的 k/v 做多头注意力
         */
        for (int pos = 0; pos < n_pos; pos++) {
            memset(kc2, 0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
            memset(vc2, 0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                /* ★ 重算：每次都从 x_t 重新投影一遍 */
                matmul(tmpk, xs + t * dim, wk, dim, kv_dim);
                matmul(tmpv, xs + t * dim, wv, dim, kv_dim);
                kv_cache_store(kc2, loff, t, kv_dim, tmpk);
                kv_cache_store(vc2, loff, t, kv_dim, tmpv);
                macs_A += 2L * dim * kv_dim;
            }
            /* 把当前 token 的 q 算出来（两种方式都一样，不计入对比） */
            matmul(qa, xs + pos * dim, wk, dim, dim);   /* 借用 wk 当 Wq，只为得到一个 q */
            attention_multihead(qa, kc2, vc2, pos, n_heads, n_kvh,
                                head_sz, kv_dim, seq_len, loff, outA, attA);
            macs_A += (long long)n_heads * (pos + 1) * head_sz * 2;  /* 打分 + 加权 */
        }

        /* ================= 方式 B：用 KV cache ================= */
        memset(kc,  0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
        memset(vc,  0, (size_t)seq_len * (size_t)kv_dim * sizeof(float));
        for (int pos = 0; pos < n_pos; pos++) {
            /* ★ 只算当前这一个 token 的 K/V，存进 cache */
            matmul(tmpk, xs + pos * dim, wk, dim, kv_dim);
            matmul(tmpv, xs + pos * dim, wv, dim, kv_dim);
            kv_cache_store(kc, loff, pos, kv_dim, tmpk);
            kv_cache_store(vc, loff, pos, kv_dim, tmpv);
            macs_B += 2L * dim * kv_dim;

            matmul(qa, xs + pos * dim, wk, dim, dim);
            attention_multihead(qa, kc, vc, pos, n_heads, n_kvh,
                                head_sz, kv_dim, seq_len, loff, outB, attB);
            macs_B += (long long)n_heads * (pos + 1) * head_sz * 2;
        }

        /* ---- 对拍：最后一步的输出 ---- */
        printf("    最后一步（pos=%d）的注意力输出前 8 维：\n", n_pos - 1);
        vec_print("方式A(每步重算)", outA, 8);
        vec_print("方式B(KV cache)", outB, 8);
        printf("\n");

        float max_err = 0.0f;
        for (int i = 0; i < dim; i++) {
            float e = fabsf(outA[i] - outB[i]);
            if (e > max_err) max_err = e;
        }
        printf("    【对拍结果】%d 个分量逐个相减，最大绝对误差 = %.3e\n", dim, (double)max_err);
        printf("    %s\n", (max_err < 1e-6f)
                   ? "[通过] 两种方式结果一致 -> KV cache 只省算力，不改结果"
                   : "[不通过] 两种方式结果不同，检查你的实现");

        /* 注意力权重也对拍一下 */
        float max_att_err = 0.0f;
        for (int h = 0; h < n_heads; h++) {
            for (int t = 0; t < n_pos; t++) {
                float e = fabsf(attA[h * seq_len + t] - attB[h * seq_len + t]);
                if (e > max_att_err) max_att_err = e;
            }
        }
        printf("    注意力权重（%d 头 * %d 位置）最大绝对误差 = %.3e\n",
               n_heads, n_pos, (double)max_att_err);

        /* ---- 计算量对比 ---- */
        printf("\n    【计算量对比】只统计 K/V 投影的乘法次数（不含注意力本身）：\n");
        printf("      方式 A（每步重算）: %lld 次\n", macs_A);
        printf("      方式 B（KV cache）: %lld 次\n", macs_B);
        printf("      节省 %.2f 倍\n", (double)macs_A / (double)macs_B);
        printf("\n    理论公式验证（N = %d）：\n", n_pos);
        long long sumA = 0, sumB = 0;
        for (int p = 0; p < n_pos; p++) { sumA += (p + 1); sumB += 1; }
        printf("      重算需要的投影次数 = 1 + 2 + ... + %d = %lld   (N(N+1)/2 = %lld)\n",
               n_pos, sumA, (long long)n_pos * (n_pos + 1) / 2);
        printf("      cache 需要的投影次数 = 1 * %d = %lld\n", n_pos, sumB);
        printf("      ★ O(N^2) vs O(N)。N=%d 时差 %.1f 倍，N=2048 时差 2048 倍。\n",
               n_pos, (double)sumA / (double)sumB);
        printf("        （2048 时：重算 %lld 次投影，cache 只要 2048 次）\n",
               2048LL * 2049LL / 2);

        free(xs); free(wk); free(wv); free(kc); free(vc);
        free(qa); free(outA); free(outB); free(attA); free(attB);
        free(tmpk); free(tmpv); free(kc2); free(vc2);
    }

    /* --- 6.4 如果不用 cache 会有什么问题 --- */
    printf("\n");
    printf("  【6.4 不用 KV cache 的三个问题】\n");
    printf("\n");
    printf("    ① **算力 O(N^2)**\n");
    printf("       每步重算全部历史 K/V，N=2048 时多算 %lld 次投影，\n",
           2048LL * 2049LL / 2);
    printf("       而这些计算的结果**和上一次一模一样**（同样的 x_b、同样的权重）。\n");
    {
        /* 7B 真实配置下的浪费量级：N(N+1)/2 次投影 × 2（k和v）× dim × kv_dim 次乘法 */
        long long proj = 2048LL * 2049LL / 2;
        double waste = (double)proj * 2.0 * 4096.0 * 1024.0;
        printf("       7B 模型（N=2048, dim=4096, kv_dim=1024）多算的乘加次数：\n");
        printf("           %lld × 2 × 4096 × 1024 = %.3e 次\n", proj, waste);
        printf("       按 CPU 每秒 1e10 次乘加算，光这一项就要 %.0f 秒 = %.1f 小时。\n",
               waste / 1e10, waste / 1e10 / 3600.0);
        printf("       ★ 这就是 KV cache 存在的全部理由：把 O(N^2) 压成 O(N)。\n");
    }
    printf("\n");
    printf("    ② **历史值根本存不下、也取不到**\n");
    printf("       x_b 是每层算完就被下一层覆盖掉的中间量，forward 返回时只剩 x。\n");
    printf("       所以不是\"懒得重算\"，是**没有地方去取**。\n");
    printf("       KV cache 就是专门为此开辟的内存。\n");
    printf("\n");
    printf("    ③ **显存占用**\n");
    printf("       KV cache = n_layers * seq_len * kv_dim * 4 字节 * 2\n");
    printf("       stories15M（seq_len=256）：3.4 MB  —— 完全可以忽略\n");
    printf("       Llama-2 7B（seq_len=4096）：4.0 GB  —— 比很多人买的显卡显存还多\n");
    printf("       上下文开到 32K：32 GB    —— 必须靠 GQA 压到 8GB 才能跑\n");
    printf("\n");
    printf("    ★ 记住这个权衡表：\n");
    printf("      模型越小、上下文越短，KV cache 越不值一提（本课程的场景）\n");
    printf("      模型越大、上下文越长，KV cache 越是大头（工业界的场景）\n");
    printf("      **同一份代码，在两个场景下的关键瓶颈完全不同。**\n");
    printf("\n");
    printf("    ★★ 最后强调一次那个容易忽略的事实：\n");
    printf("      KV cache 缓存的是 **K 和 V，不是 Q**。\n");
    printf("      因为 Q 只在当前这一步用一次（\"我在找什么\"是当下的事），\n");
    printf("      而 K 要被后面每一个位置拿去打分，V 要被后面每一个位置拿去混合。\n");
    printf("      缓存 Q 一点用都没有，反而白占 dim 份内存。\n");
}

/* ===========================================================================
 * 演示 7：真实模型上的注意力可视化
 * ===========================================================================
 *
 *  前 6 个演示全部用随机数据，可以离线跑。
 *  这个演示 mmap 打开 data/stories15M.bin，**用真实训练好的权重**
 *  跑一遍第 0 层的注意力，然后把 att 矩阵打成热力图。
 *
 *  ★ 为什么只看第 0 层？
 *    因为第 0 层的输入就是 token embedding（唯一一层"输入是已知"的层），
 *    不需要先跑完前面的层就能算。跑完第 0 层之后，
 *    要看第 1 层就得先知道第 0 层的输出 —— 那已经是 Day 12 的活了。
 *    今天的任务是把"注意力"这一个零件看懂，看懂就够了。
 *
 *  ★ 打印的是什么？
 *      行 = 6 个注意力头（head 0 ~ head 5）
 *      列 = 序列里的每个位置（每个 token）
 *      值 = 注意力权重 att[h*seq_len + t]，0~1 之间
 *    谁那一行颜色深，谁就是当前这个 token 主要在看谁。
 * ========================================================================*/
static void demo_real_attention(Transformer *t, Tokenizer *tok, const char *text)
{
    const Config *p = &t->config;
    const TransformerWeights *w = &t->weights;

    const int dim       = p->dim;
    const int n_heads   = p->n_heads;
    const int head_size = dim / n_heads;
    const int n_kvh     = p->n_kv_heads;
    const int kv_dim    = (dim * n_kvh) / n_heads;
    const int kv_mul    = n_heads / n_kvh;
    const int seq_len   = p->seq_len;
    const int loff      = 0;    /* 只看第 0 层，所以 loff = 0 */

    printf("\n");
    printf("========================================================\n");
    printf(" [7] 真实模型上的注意力可视化（第 0 层）\n");
    printf("========================================================\n");

    printf("\n");
    printf("  模型配置：dim=%d, n_layers=%d, n_heads=%d, n_kv_heads=%d, vocab=%d\n",
           dim, p->n_layers, n_heads, n_kvh, p->vocab_size);
    printf("  派生量：head_size=%d, kv_dim=%d, kv_mul=%d\n", head_size, kv_dim, kv_mul);
    printf("  ★ kv_mul = %d：", kv_mul);
    if (kv_mul == 1) {
        printf("GQA 在 stories15M 上**没有生效**，6 个头各有自己的 KV。\n");
    } else {
        printf("GQA 生效了！%d 个 Q 头共享 %d 组 KV。\n", n_heads, n_kvh);
    }

    /* --- 分词 --- */
    static int tokens[512];   /* 演示用，固定 512 足够（seq_len = 256） */
    int n_tokens = 0;
    encode(tok, text, 1, 0, tokens, &n_tokens);   /* bos=1（句首标记），eos=0 */
    if (n_tokens <= 0) {
        printf("\n  分词失败，跳过本演示。\n");
        return;
    }
    if (n_tokens > seq_len) {
        printf("\n  ⚠️ 文本太长了（%d 个 token > seq_len = %d），截断到 %d 个。\n",
               n_tokens, seq_len, seq_len);
        n_tokens = seq_len;
    }

    printf("\n  【输入文本】\"");
    /* ★ 正文里用 safe_printf（遇到不可打印的控制字符直接跳过），
     *   表格里用 escape_print（把控制字符显示成 \n 这样的两字符转义）。
     *   两个函数都在用，场景不同，别把它们合并成一个。 */
    safe_printf(text);
    printf("\"\n");
    printf("  【分词结果】%d 个 token：\n", n_tokens);
    printf("    位置  token  id    原文\n");
    printf("    ----  -----  -----  --------------------\n");
    for (int i = 0; i < n_tokens; i++) {
        char *piece = decode(tok, (i == 0) ? -1 : tokens[i - 1], tokens[i]);
        printf("    %3d   %5d  %5d  ", i, tokens[i], tokens[i]);
        /* ★ 表格里用 escape_print：BOS 词元 "\n<s>\n" 真的带换行，
         *   直接打印会把表格撑成两行，列全对不齐。 */
        escape_print(piece);
        if (piece[0] == '\0') {
            printf("<空串，比如 <0x00> 还原出来的字节>");
        } else if (piece[1] == '\0' && !isprint((unsigned char)piece[0])) {
            printf("<不可见字节>");
        }
        printf("\n");
    }

    /* --- 分配 buffer --- */
    float *x  = (float *)malloc((size_t)dim * sizeof(float));
    float *xb = (float *)malloc((size_t)dim * sizeof(float));
    float *q  = (float *)malloc((size_t)dim * sizeof(float));
    float *k  = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *v  = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *kc = (float *)calloc((size_t)seq_len * (size_t)kv_dim, sizeof(float));
    float *vc = (float *)calloc((size_t)seq_len * (size_t)kv_dim, sizeof(float));
    float *att = (float *)calloc((size_t)n_heads * (size_t)seq_len, sizeof(float));

    if (x == NULL || xb == NULL || q == NULL || k == NULL || v == NULL ||
        kc == NULL || vc == NULL || att == NULL) {
        printf("\n  内存不足，跳过本演示。\n");
        free(x); free(xb); free(q); free(k); free(v); free(kc); free(vc); free(att);
        return;
    }

    /* --- 逐个位置跑：embedding -> rmsnorm -> q/k/v -> RoPE -> 写 cache --- */
    for (int pos = 0; pos < n_tokens; pos++) {
        /* ① embedding 查表：token_embedding_table[token*dim ... token*dim+dim) */
        const float *row = w->token_embedding_table + (size_t)tokens[pos] * dim;
        memcpy(x, row, (size_t)dim * sizeof(float));

        /* ② 注意力前的 rmsnorm：第 0 层的 rms_att_weight 偏移是 l*dim = 0 */
        rmsnorm(xb, x, w->rms_att_weight, dim);

        /* ③ 三个投影（★ 第 0 层：l = 0，所有偏移都是 0） */
        matmul(q, xb, w->wq, dim, dim);
        /* k、v 直接写进 cache 的当前位置 —— 写入即缓存 */
        matmul(kc + pos * kv_dim, xb, w->wk, dim, kv_dim);
        matmul(vc + pos * kv_dim, xb, w->wv, dim, kv_dim);
        /* k、v 上面那两行等价于：matmul(k, ...); kv_cache_store(kc, loff, pos, kv_dim, k); */

        /* ④ RoPE：只旋 q 和 k，绝不旋 v。★ 每个头内部独立旋转，
         *      所以要按头循环（不能一次对整个 288 维做，那会把头 0 的尾巴和头 1 的头接上） */
        for (int h = 0; h < n_heads; h++) {
            rope(q + h * head_size, head_size, pos, 1);
        }
        for (int hh = 0; hh < n_kvh; hh++) {
            rope(kc + pos * kv_dim + hh * head_size, head_size, pos, 0);
        }
    }

    /* --- 用最后一步的 q 算注意力权重 --- */
    /* q 现在是最后一个 token 的查询向量；cache 里已经有全部 n_tokens 组 K/V */
    attention_multihead(q, kc, vc, n_tokens - 1, n_heads, n_kvh,
                        head_size, kv_dim, seq_len, loff, xb, att);

    /* --- 打印热力图 --- */
    printf("\n");
    printf("  【注意力权重热力图】行 = %d 个头，列 = %d 个位置\n", n_heads, n_tokens);
    printf("  问的是：最后一行（第 %d 个 token = \"", n_tokens - 1);
    {
        char *piece = decode(tok, (n_tokens >= 2) ? tokens[n_tokens - 2] : -1, tokens[n_tokens - 1]);
        escape_print(piece);   /* ★ 表格里用转义版，理由见上面 token 表 */
    }
    printf("\"）的 q 去和每个位置的 k 打分\n");
    printf("  字符尺：' ' < '.' < ':' < '-' < '=' < '+' < '*' < '#' < '%%' < '@'，共 10 档\n");
    printf("\n");

    /* ★ 列对齐：表头 10 个空格 + 每列 3 格，行首 "    头 h  " 恰好 10 个字符宽。
     *   两边必须用同一个常量，否则头 0 和头 5 的列会错开。 */
    printf("          ");
    for (int t = 0; t < n_tokens; t++) printf("%3d", t);
    printf("\n");
    for (int h = 0; h < n_heads; h++) {
        printf("    头 %d  ", h);
        for (int t = 0; t < n_tokens; t++) {
            att_block(att[h * seq_len + t]);
        }
        printf("\n");
    }

    /* --- 逐头打印最大的三个权重，并给出 token 原文 --- */
    printf("\n");
    printf("  【每个头最关注的 3 个位置】（在 %d 个里挑最大的 3 个权重）\n", n_tokens);
    for (int h = 0; h < n_heads; h++) {
        const float *row = att + h * seq_len;
        int best[3] = { 0, 0, 0 };
        /* ★ 手写的 top-3：扫 3 趟，每趟找当前最大值。O(3n) 比排序快得多。
         *   （n_tokens 只有几十，够用；Day 13 会讲怎么用 qsort 做 top-k）
         *   ★ 去重靠"已选过的下标不能再选"，
         *   不能靠 t > best[pick-1]（那在权重并列时会漏掉更靠前的位置）。 */
        for (int pick = 0; pick < 3 && pick < n_tokens; pick++) {
            int mi = -1;
            float mv = -1.0f;
            for (int t = 0; t < n_tokens; t++) {
                int dup = 0;
                for (int q2 = 0; q2 < pick; q2++) if (best[q2] == t) dup = 1;
                if (!dup && row[t] > mv) { mv = row[t]; mi = t; }
            }
            if (mi < 0) break;
            best[pick] = mi;
            char *piece = decode(tok, (mi >= 1) ? tokens[mi - 1] : -1, tokens[mi]);
            printf("      头 %d  第%d名  t=%-3d  权重 %.6f  token=%-6d  \"",
                   h, pick + 1, mi, (double)row[mi], tokens[mi]);
            escape_print(piece);
            printf("\"\n");
        }
    }

    /* --- 每个头在这一列的熵：越低说明这个头越"专注" --- */
    printf("\n");
    printf("  【每个头的注意力熵】H = -Σ p·ln(p)，单位 nat\n");
    printf("  熵越低 = 这个头越\"专注\"（越接近只看一个 token）\n");
    printf("  均匀分布时熵的上界 = ln(%d) = %.6f\n\n", n_tokens, (double)log((double)n_tokens));
    for (int h = 0; h < n_heads; h++) {
        const float *row = att + h * seq_len;
        float H = 0.0f;
        for (int t = 0; t < n_tokens; t++) {
            if (row[t] > 1e-9f) H -= row[t] * logf(row[t]);   /* p*ln(p) 在 p→0 时 →0，跳过 */
        }
        printf("      头 %d: H = %.6f  (%.1f%% 均匀)\n", h, (double)H,
               100.0 * (double)H / (double)log((double)n_tokens));
    }

    /* --- 打印几个关键数值，证明"跑的是真权重" --- */
    printf("\n");
    printf("  【关键数值：证明这是真实权重跑出来的，不是随机数】\n");
    printf("    最后一步 q 的前 6 维      : ");
    for (int i = 0; i < 6; i++) printf("%+9.6f ", (double)q[i]);
    printf("\n    头 0 的 attention 输出前 4 维: ");
    for (int i = 0; i < 4; i++) printf("%+9.6f ", (double)xb[i]);
    printf("\n    头 0 在 t=%d 上的 key 前 4 维 : ", n_tokens - 1);
    {
        const float *kk = kv_cache_load(kc, loff, n_tokens - 1, kv_dim, 0, head_size);
        for (int i = 0; i < 4; i++) printf("%+9.6f ", (double)kk[i]);
    }
    printf("\n\n");
    printf("    ★ 这些数字来自 data/stories15M.bin 里 mmap 出来的真实权重，\n");
    printf("      每次运行完全一样（mmap 只读，数据不会变）。\n");
    printf("    ★ 如果你改了 -O2 为 -O0 或者换了模型，这些数字都会变。\n");

    free(x); free(xb); free(q); free(k); free(v);
    free(kc); free(vc); free(att);
}

/* ===========================================================================
 * 今日小结
 * ========================================================================*/
static void print_summary(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" Day 11 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ Q = 我在找什么，K = 我是什么，V = 我携带的信息\n");
    printf("    K 只被打分，V 只被混合 —— 两次独立的投影（wk / wv）\n");
    printf("  ✓ 三步公式：scores = q·k/√d -> softmax -> Σ att[t]·v[t]\n");
    printf("  ✓ 除以 sqrt(head_size)：Var(dot) = head_size，标准差要压到 1 才除 √\n");
    printf("    不缩放时 softmax 饱和成 one-hot，注意力失去选择性且梯度消失\n");
    printf("  ✓ 多头：dim=288 切成 6×48，参数量不变（6×48×288 = 288×288）\n");
    printf("    `q + h*head_size` 是切片不是拷贝，6 个头可以真正并行\n");
    printf("  ✓ GQA：kv_mul = n_heads/n_kv_heads，`h / kv_mul` 把 Q 头映射到 KV 头\n");
    printf("    stories15M 是 6/6 = 1，GQA 没生效；7B 是 32/8 = 4，KV cache 省到 1/4\n");
    printf("  ✓ KV cache：key_cache[(l*seq_len + t)*kv_dim + d]，loff = l*seq_len*kv_dim\n");
    printf("    stories15M = 6*256*288*4*2 = 3,538,944 字节 ≈ 3.4 MB\n");
    printf("    s->k 是滑动的指针，matmul 直接写进去 = 写入即缓存，无需再拷一份\n");
    printf("  ✓ 重算 O(N^2) vs cache O(N)，实测两者输出**完全一致**（差 < 1e-6）\n");
    printf("  ★ 缓存的是 K 和 V，不是 Q：Q 只用一次，K/V 要被后面每一步反复用\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 为什么 softmax(att, pos+1) 写成 softmax(att, seq_len) 会静默算错？\n");
    printf("      错在哪一行、错完之后输出会是什么样？\n");
    printf("   2. `h / kv_mul` 写成 `kv_mul / h` 会在什么情况下崩溃、什么情况下\n");
    printf("      静默失效？后者更难发现还是更容易？为什么？\n");
    printf("   3. KV cache 缓存了 K 和 V，为什么不缓存 Q？\n");
    printf("      提示：数一数 Q 在一次 forward 之后还会被读几次，K 和 V 呢？\n");
    printf("\n");
    printf("  明日预告 Day 12：一次完整的前向传播 —— 搞清楚顺序\n");
    printf("    13 步流程图、RunState 的 13 个缓冲区、残差连接、\n");
    printf("    OpenMP 并行化实测加速比，以及真实模型跑出来的 top-10 概率。\n");
    printf("########################################################\n");
}

/* ===========================================================================
 * 命令行参数：选跑哪几个演示
 * ========================================================================*/
static void print_usage(void)
{
    printf("  用法：./day11 [演示编号]\n");
    printf("        编号 0 = 跑全部（1-7）\n");
    printf("              1 = Q/K/V 直觉\n");
    printf("              2 = 手写单头注意力（head_size=4 手算）\n");
    printf("              3 = 为什么除以 sqrt(head_size)（数值实验）\n");
    printf("              4 = 多头注意力的 split / merge\n");
    printf("              5 = GQA 多查询分组\n");
    printf("              6 = KV cache：重算 vs 缓存（数值对拍）\n");
    printf("              7 = 真实模型注意力热力图（需要 data/stories15M.bin）\n");
    printf("\n");
    printf("  例：./day11 2     只跑单头注意力手算（不需要模型文件）\n");
    printf("      ./day11       跑全部 7 个\n");
}

/* ===========================================================================
 * 程序入口
 * ========================================================================*/
int main(int argc, char **argv)
{
    printf("########################################################\n");
    printf("#  Day 11 · 词与词之间怎么互相\"看见\"\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    int which = 0;
    if (argc > 1) {
        /* ★ sscanf 检查返回值：参数不是数字时不能默默当成 0，
         *   否则用户敲了 ./day11 abc 会以为跑的是"全部"，其实是解析失败。 */
        int n = 0;
        if (sscanf(argv[1], "%d", &n) == 1 && n >= 0 && n <= 7) {
            which = n;
        } else {
            printf("\n  无法识别的参数：%s\n", argv[1]);
            print_usage();
            return 1;
        }
    }

    printf("\n");
    printf("========================================================\n");
    printf(" 今天要实现的三个函数 + 复用的四个零件\n");
    printf("========================================================\n");
    printf("  【今天新写】\n");
    printf("    void attention_single_head(q, K, V, n_keys, head_size, att, out, verbose)\n");
    printf("    void attention_multihead  (q, key_cache, value_cache, pos, n_heads,\n");
    printf("                                n_kv_heads, head_size, kv_dim, seq_len, loff,\n");
    printf("                                xb, att)\n");
    printf("    int  kv_head_of(int h, int kv_mul)\n");
    printf("    void kv_cache_store(float* cache, int loff, int pos, int kv_dim, const float* src)\n");
    printf("\n");
    printf("  【从 Day 10 复用，签名一个字都不改】\n");
    printf("    void softmax(float* x, int size)\n");
    printf("    void matmul (float* xout, float* x, float* w, int n, int d)\n");
    printf("    void rmsnorm(float* o, float* x, float* weight, int size)\n");
    printf("    void rope   (float* vec, int head_size, int pos, int is_q)\n");
    printf("\n");
    printf("  ★ attention_multihead 是把一层循环里那段三重嵌套抽成了独立函数，\n");
    printf("    数学完全等价，只是把 s-> 换成了显式参数。Day 12 会原样调用它。\n");

    if (which == 0 || which == 1) demo_qkv_intuition();      /* [1] */
    if (which == 0 || which == 2) demo_single_head();        /* [2] */
    if (which == 0 || which == 3) demo_scaling();            /* [3] */
    if (which == 0 || which == 4) demo_multi_head();         /* [4] */
    if (which == 0 || which == 5) demo_gqa();                /* [5] */
    if (which == 0 || which == 6) demo_kv_cache();           /* [6] */

    /* --- 演示 7 需要模型文件和分词器：先找路径，再决定要不要跑 --- */
    int want_real = (which == 0 || which == 7);
    if (want_real) {
        printf("\n");
        printf("========================================================\n");
        printf(" 定位模型文件与分词器\n");
        printf("========================================================\n");

        const char *m_paths[3];
        int m_n = 0;
        m_paths[m_n++] = DEFAULT_CHECKPOINT;
        m_paths[m_n++] = FALLBACK_CHECKPOINT;
        char m_chosen[256];
        const char *model = locate_file(m_paths, m_n, m_chosen, sizeof(m_chosen));

        const char *t_paths[2];
        int t_n = 0;
        t_paths[t_n++] = DEFAULT_TOKENIZER;
        t_paths[t_n++] = FALLBACK_TOKENIZER;
        char t_chosen[256];
        const char *tokenizer_path = locate_file(t_paths, t_n, t_chosen, sizeof(t_chosen));

        if (model == NULL || tokenizer_path == NULL) {
            printf("\n");
            printf("  [跳过演示 7] 找不到模型文件或分词器。\n");
            printf("  前 6 个演示**不需要任何数据文件**，可以正常学习。\n");
            printf("  要跑演示 7，请确认：\n");
            printf("    1) 站在 LLM.C/ 目录下运行（ls -l data/ 能看到 .bin 文件）\n");
            printf("    2) 或者站在 days/ 目录下运行（程序会自动试 ../data/）\n");
            printf("    3) 或者执行 tools/download_model.sh 下载模型\n");
        } else {
            printf("\n");
            printf("  [OK] 模型  ：%s\n", model);
            printf("  [OK] 分词器：%s\n", tokenizer_path);

            Transformer t;
            t.fd = -1;
            t.data = NULL;
            t.file_size = 0;
            read_checkpoint(model, &t.config, &t.weights, &t.fd, &t.data, &t.file_size);
            if (t.data == NULL) {
                printf("\n  [跳过演示 7] 模型加载失败。\n");
            } else {
                Tokenizer tok;
                memset(&tok, 0, sizeof(tok));
                if (build_tokenizer(&tok, tokenizer_path, t.config.vocab_size) != 0) {
                    printf("\n  [跳过演示 7] 分词器加载失败。\n");
                } else {
                    demo_real_attention(&t, &tok,
                                        "Lily picked up the ball and ran toward the");
                    free_tokenizer(&tok);
                }
            }
            /* ★ 收尾：munmap + close，不释放 valgrind 会报泄漏 */
            free_transformer(&t);
        }
    }

    print_summary();
    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day11_exercises.c）
 *
 *  [ ] 1. ★★  从零手写单头注意力，不看 attention_single_head 的实现。
 *          验收：head_size=4、3 个 key 的例子，输出 [0.451863, 0.274069, 0.274069, 0.0]
 *          在哪儿用得上：Day 12 的 forward() 里第 ③ 步就是它
 *
 *  [ ] 2. ★★  用小矩阵验证缩放因子：写一个 max_abs_dot(q, k, d) 函数，
 *          对 d = 4/16/64/256/1024 各跑一次，打印点积标准差，验证 ≈ sqrt(d)。
 *          在哪儿用得上：解释为什么 attention 里必须有 1/sqrt(d) 这个魔数
 *
 *  [ ] 3. ★★★ 写 dot_magnitude(int head_size) 打印不同 head_size 下的点积量级，
 *          并预测 head_size=4096 时会到多少（先写预测再运行验证）。
 *          在哪儿用得上：7B 模型 head_size=128，理解它离饱和区有多远
 *
 *  [ ] 4. ★★★ 实现 kv_head_of(int h, int kv_mul) 和它的逆映射
 *          kv_heads_using(int kv_head, int kv_mul, int n_heads)，
 *          打印 (6, 2)、(32, 8)、(32, 32) 三种配置的完整映射表。
 *          在哪儿用得上：Day 12 的 attention 循环；Day 14 换 7B 模型时靠它
 *
 *  [ ] 5. ★★★★ 手写 top-k 注意力可视化：对 att 数组写
 *          void att_topk(const float* att, int seq_len, int k, int* idx, float* val)
 *          不许用 qsort，输出每个头最关注的 k 个位置。
 *          在哪儿用得上：Day 14 的结业项目"打印每层注意力熵"就是这个的推广
 *
 *  ==========================================================================*/
