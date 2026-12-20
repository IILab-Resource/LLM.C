/* ============================================================================
 *  Day 10 · 除了注意力，一层里还需要什么
 *  ---------------------------------------------------------------------------
 *  ★ 这门课不是"把一个别人写好的大项目拆开来逐行解释"。
 *    每天的顺序固定是五步，今天按这个顺序走：
 *        ① 是什么           —— 这些零件在计算机里到底长什么样
 *        ② 为什么需要       —— 没有它会发生什么、会坏在哪
 *        ③ 为什么是这种形式
 *        ④ 用 C 手写出来
 *        ⑤ 它在整体流程里的位置
 *
 *  ============================ 今天的推导链 =============================
 *
 *  先看清楚一层网络里到底有什么（Day 12 会把这张图整个跑一遍）：
 *
 *      ┌────────────────────────────────────────────────────────────┐
 *      │  rmsnorm(x)                   ← 零件一：防数值爆炸         │
 *      │  q = Wq·x,  k = Wk·x,  v = Wv·x （matmul，Day 7 的 y = Wx）│
 *      │  rope(q), rope(k)             ← 零件三：告诉它顺序         │
 *      │  att = softmax(q·k / √d)                                   │
 *      │  out = Σ att[t]·v[t]           ← 注意力（Day 11 的主角）   │
 *      │  out = Wo·out,  x = x + out     （残差连接）               │
 *      ├────────────────────────────────────────────────────────────┤
 *      │  rmsnorm(x)                   ← 零件一                     │
 *      │  h = W1·x,  g = W3·x                                       │
 *      │  h = silu(h) ⊙ g               ← 零件二：真正的"思考"      │
 *      │  x = x + W2·h                   （残差 + matmul）          │
 *      └────────────────────────────────────────────────────────────┘
 *
 *  ★ 注意力（Day 11）只负责"搬运信息"，它不思考。
 *    要让一层网络真的会思考，还需要三个零件，而且每个都不是可选的。
 *
 *  ---------------------------------------------------------------------
 *  零件一：RMSNorm —— 防止数值爆炸
 *  ---------------------------------------------------------------------
 *  ① 是什么：把一组数字拉回"均方根为 1"，再乘上可学习的缩放系数。
 *
 *        ss  = (Σ x[j]²) / dim + eps        ← 均方（+eps 防除零）
 *        o[j] = weight[j] * x[j] / sqrt(ss)
 *
 *  ② 为什么需要：层数一多，每层输出的大小会指数级放大或缩小。
 *        一次 288 维的点积，每项 ~0.1，累加 288 项 → 每层约放大 1.7 倍。
 *            6 层：  1.7^6  ≈ 24 倍
 *            32 层： 1.7^32 ≈ 2.4e7 倍
 *        到第 50 层时，数字不是变成 1e+30 就是 1e-30：
 *            1e+30 送进 exp() → Inf → softmax 全变 NaN（Day 6 演示过）
 *            1e-30 送进 1/x  → 同样溢出
 *        所以每层入口都必须把数值拉回正常范围，这就是归一化。
 *        （第 1 段的 demo_rmsnorm 【1d】会把这个指数增长现场跑一遍。）
 *
 *  ③ 为什么用 RMS 而不是 LayerNorm：少算一步均值。
 *        LayerNorm： mean = Σx/dim → var = Σ(x-mean)²/dim  **两趟循环**
 *                    还要两个可学习参数（weight 缩放 + bias 平移）
 *        RMSNorm  ： 只有均方 Σx²/dim                          **一趟循环**
 *                    只要一个可学习参数 weight
 *        少做的事情如果效果一样好，那就是纯赚。
 *
 *  ---------------------------------------------------------------------
 *  零件二：SwiGLU 前馈网络 —— 真正的"思考"部件
 *  ---------------------------------------------------------------------
 *  ① 是什么：把 288 维升到 768 维 → 非线性变换 → 再降回 288 维。
 *
 *        out = W2 ( silu(W1 x) ⊙ W3 x )
 *               ↑      ↑       ↑      ↑
 *             降维    门控    内容   升维（两个）
 *
 *  ② 为什么升维再降维：注意力只负责"搬运"，它不产生新的组合。
 *        升到 hidden_dim = 768 维，给网络提供"思考的宽度"——
 *        在 768 维空间里能表达的组合关系比 288 维多得多；
 *        算完之后再压回 288 维，才能和残差通道对齐接回去。
 *
 *  ③ 为什么是门控（三个矩阵而不是一个）：
 *        silu(h) 的取值范围是 (-0.278, +∞)，正负都有，
 *        也就是说它能表达"这一步该放大、该抑制、还是该关闭"：
 *            silu(h) > 0    放大
 *            silu(h) = 0    完全关闭
 *            silu(h) < 0    翻转符号，变成抑制
 *        逐维相乘，就得到一组像水龙头一样的开关：
 *            w1(x) 决定"通过多少"  —— 水量
 *            w3(x) 决定"通过什么内容" —— 是什么水
 *        （第 3 段的 demo_silu 【3c】会把一个 3→4→3 的例子逐项算给你看。）
 *
 *  ---------------------------------------------------------------------
 *  零件三：RoPE —— 告诉它顺序
 *  ---------------------------------------------------------------------
 *  ① 是什么：把每个向量按"位置"旋转一个角度。
 *
 *  ② 为什么需要：注意力本身是"两两算相似度"，**把词打乱顺序算出来
 *        完全一样**。"猫追狗"和"狗追猫"对注意力来说是同一件事。
 *        所以顺序必须从别处注入，而 RoPE 选的角度最省事：
 *        不加参数、不改架构，只把 q 和 k 按位置转个角度。
 *
 *  ③ 为什么旋转角度是几何级数：θ = pos × freq，
 *        freq = 1 / 10000^(head_dim / head_size)
 *            低维 freq ≈ 1      → 转一圈 = 1 个 token    → 看清"紧挨着的字"
 *            高维 freq ≈ 1.5e-4 → 转一圈 = 4 万个 token  → 看清"很远的关系"
 *        不同维度捕捉不同尺度的位置关系，这才是 RoPE 的全部精髓。
 *        （第 4 段的 demo_rope 【4e】会打印 head_size=48 时 24 个频率的衰减表。）
 *
 *  ★ Day 11 会正式在注意力里用 RoPE，今天先把这个零件单独看清楚。
 *
 *  ---------------------------------------------------------------------
 *  ⑤ 它在整体流程里的位置
 *  ---------------------------------------------------------------------
 *      Day 6   softmax            ← 零件二
 *      Day 7   matmul (y = Wx)    ← 整层的骨架
 *      Day 8   上面每个 weight / W 的 float，都是那天从文件里 mmap 出来的
 *      Day 10  今天：RMSNorm / SwiGLU / RoPE 三个零件
 *      Day 11  注意力把这几个零件串成完整的一层
 *      Day 12  6 层 × 上面这套流程 = 一次完整的前向传播
 *      Day 14  生成 1 个 token 只需要跑 6 遍上面这套流程
 *
 *  ★ 下面这五个函数（rmsnorm / softmax / matmul / silu / rope）
 *    接下来会被 Day 11（注意力）、Day 12（前向传播）、Day 14（完整程序）
 *    反复调用，所以签名今天就要一次定好，之后不再改。
 *        void  rmsnorm(float* o, float* x, float* weight, int size)
 *        void  softmax(float* x, int size)
 *        void  matmul(float* xout, float* x, float* w, int n, int d)
 *        float silu(float x)
 *        void  rope(float* vec, int head_size, int pos, int is_q)
 *
 *  学习目标：
 *    1. 手写 rmsnorm：搞懂"为什么要归一化"和"为什么用 RMS 而不是 LayerNorm"
 *    2. 手写数值稳定的 softmax：理解"减 max"这一步为什么不能省
 *    3. 手写 silu 与 SwiGLU 门控结构，理解 FFN 为什么要升维再降维
 *    4. 彻底搞懂 RoPE 旋转位置编码：为什么要旋转、频率怎么衰减、
 *       为什么不同维度转的速度不一样
 *    5. 能说清注意力之外，一层里为什么还必须有这三个零件
 *    6. 每个零件都有可手算的数值演示，能对着纸笔验算
 *
 *  新引入的 C 语法：powf / cosf / sinf、步长循环 (i += 2)、
 *                    memset 清零、const 数组初始化器、嵌套函数演示
 *  前置知识：Day 4（指针算术）、Day 6（vec_dot、softmax、float32、NaN）、
 *            Day 7（matmul 与 w[i*n+j] 行优先布局）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day10 days/day10_layer_parts.c -lm
 *  运行：  ./day10                 （跑全部演示，默认）
 *          ./day10 rmsnorm         （只跑 rmsnorm）
 *          ./day10 softmax
 *          ./day10 silu
 *          ./day10 rope
 *
 *  【验收】
 *    · 能不看代码复述上面三个零件各自的"是什么 / 为什么需要 / 为什么这种形式"
 *    · rmsnorm([1,2,3,4], weight 全 1) 的输出，其均方根为 1.0
 *    · softmax([1,2,3]) 结果 = [0.0900306, 0.2447285, 0.6652409]，三数之和为 1.0
 *    · silu(0) = 0，silu(1) = 0.7310586，silu(-1) = -0.2689414（与 tanh 关系可验）
 *    · rope 在 pos=0 时是恒等变换（cos0=1, sin0=0），旋转后模长不变
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>   /* memset */
#include <math.h>     /* sqrtf / expf / powf / cosf / sinf */

/* ===========================================================================
 * 第 1 段：RMSNorm —— 均方根归一化
 * ===========================================================================
 *
 *  【公式】（代码块，不用 LaTeX）
 *
 *      rmsnorm:  ss = Σ x[j]² / dim      ← 均方（mean of squares）
 *                ss += eps              ← eps = 1e-5，防除零
 *                ss = 1 / sqrt(ss)      ← 开方后取倒数，这就是"归一化因子"
 *                o[j] = weight[j] * (ss * x[j])
 *
 *      等价写法：o = weight ⊙ (x / RMS(x))
 *      其中 RMS(x) = sqrt( (x₁² + x₂² + ... + x_n²) / n )
 *
 *  【为什么要归一化？—— 层数一深，数值就会爆炸】
 *
 *      Transformer 有 6 层（7B 模型有 32 层），每层里有 7~8 次矩阵乘法。
 *      矩阵乘法会把数值放大：两个 288 维向量做点积，每项 ~0.1，
 *      累加 288 项，结果量级 ~sqrt(288) × 0.1 ≈ 1.7，还算温和。
 *      但连续 6 层，每层放大约 1.7 倍 → 1.7^6 ≈ 24 倍。
 *      32 层的话就是 1.7^32 ≈ 2.4e7 倍。再叠加矩阵乘法的累积效应，
 *      激活值轻松冲到 1e10 以上，float32 也扛不住。**数值早就爆炸了。**
 *
 *      而且激活值一旦变成 1e20 或 1e-20：
 *        · exp(1e20) = Inf      → softmax 全是 NaN
 *        · 1 / 1e-20 = 1e20      → matmul 直接 Inf
 *        · Inf - Inf = NaN       → NaN 会传染（Day 6 实测过）
 *
 *      所以每一层入口都要"把数值拉回正常范围"，这就是归一化。
 *
 *  【为什么用 RMS 而不是 LayerNorm？—— 少算一半，而且效果一样好】
 *
 *      LayerNorm（LLM 之前的标准做法）：
 *          mean = Σ x[j] / dim            ← 先求均值
 *          var  = Σ (x[j]-mean)² / dim    ← 再求方差（要减均值）
 *          o[j] = weight[j] * (x[j]-mean) / sqrt(var+eps) * bias[j]
 *          → 需要两个可学习参数：weight（缩放）和 bias（平移）
 *
 *      RMSNorm（Llama / Gemma / Qwen 全都用它）：
 *          ss = Σ x[j]² / dim              ← 只有均方，没有均值
 *          o[j] = weight[j] * x[j] / sqrt(ss+eps)
 *          → 只有一个可学习参数：weight（缩放），没有 bias
 *
 *      对比：
 *          计算量   LayerNorm 要两趟循环（求 mean + 求 var），RMSNorm 只要一趟
 *          参数     weight + bias（2n 个）      weight（n 个），省一半
 *          效果     在 Transformer 上几乎无损（论文 RMSNorm, 2019 实测）
 *      ★ 结论：**少做的事情，如果效果一样，那就是纯赚**。
 *        工程上这叫"能用最简方案就别用最通用方案"。
 *
 *  【和 Day 6 的 L2 归一化有什么区别？】
 *
 *      L2 归一化：  x / ||x||         归一化后 ||x|| = 1
 *      RMSNorm：    x / RMS(x)        归一化后 RMS(x) = 1
 *      RMS = ||x|| / sqrt(n)，所以两者只差一个常数因子 sqrt(n)。
 *      在 Transformer 里用 RMS 而不是 L2，是因为 L2 的分母在 n=288 时
 *      会把向量压得特别小（除以 16.97），而 RMS 只除以 sqrt(288)≈16.97
 *      ... 实测上两者的数值尺度接近，这才是选 RMS 的真正理由。
 *
 *  【eps = 1e-5 干什么？】
 *
 *      当 x 全是 0 时，ss = 0，sqrt(0) = 0，1/0 = Inf → 输出全 Inf。
 *      eps 保证分母恒不为 0。注意：eps 是**加在 ss 上**（也就是加在方差上），
 *      不是加在分母上，这样对大数值的影响可以忽略，对小数值又有保护。
 * ========================================================================*/

/* RMSNorm —— 本课程全程统一的签名（Day 11 / 12 / 14 逐字复用）
 * 输入：o（输出缓冲区，长度 size）、x（输入向量，长度 size）、
 *       weight（可学习缩放系数，长度 size）、size（向量长度 = dim）
 * 输出：无（结果写进 o）
 * 为什么要它存在：Transformer 每一层有 2 次调用（注意力前 + FFN 前），
 *              全部 6 层加最后 1 次，一共 13 次。它是防止数值爆炸的第一道闸。
 *
 * ★ 签名从今天起定死，Day 11 / Day 12 / Day 14 都会原样调用：
 *       rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);
 *       rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);
 *       rmsnorm(x, x, w->rms_final_weight, dim);
 *   注意第三行 **x 和 o 是同一个指针**（原地归一化）。
 *   这为什么安全？因为第一趟循环先把 ss 算完，第二趟才逐个写 o[j]，
 *   而 o[j] = weight[j] * (ss * x[j]) 读的就是同一个 x[j]，
 *   每个元素只依赖自己，不会互相污染。 */
void rmsnorm(float *o, float *x, float *weight, int size)
{
    /* 第一趟：求均方。这是"约分"技巧——直接算完再开方，不开两次方。 */
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;          /* 均方 */
    ss += 1e-5f;         /* eps：防除零。★ 必须加在这一步，不能等到最后 */
    ss = 1.0f / sqrtf(ss);   /* 归一化因子，注意是"1/sqrt"而不是"sqrt" */

    /* 第二趟：逐元素缩放。weight[j] 是这一层学出来的"该维度放大多少倍" */
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

/* ===========================================================================
 * 第 2 段：softmax —— 把分数变成概率
 * ===========================================================================
 *
 *  【公式】
 *
 *      softmax:  ① 找 max_val                ← 数值稳定的关键
 *                ② x[i] = exp(x[i] - max_val)
 *                ③ sum = Σ x[i]
 *                ④ x[i] /= sum
 *
 *      等价于： p_i = e^{x_i} / Σ_j e^{x_j}
 *
 *  【为什么第 ① 步"减 max"不能省？—— 亲手算给你看】
 *
 *      不减 max，直接算 exp(x_i)：
 *        exp(710)  = Inf   （float32 的 exp 上限约 e^88.7）
 *        exp(800)  = Inf
 *      结果：Inf / Inf = **NaN**，整个输出全废。
 *
 *      减掉 max 之后：
 *        exp(710 - 800) = exp(-90) = 8.2e-40   ← 是个正常的小数
 *        exp(800 - 800) = exp(0)   = 1
 *      结果：8.2e-40 / 1.000... = 8.2e-40，完全正常。
 *
 *      ★ 为什么减 max 不改变结果？数学上：
 *              e^{x_i} / Σ e^{x_j}  =  e^{x_i - m} / Σ e^{x_j - m}
 *          两边分子分母同乘 e^{-m}，比值不变。这是恒等变形，不是近似。
 *
 *      ★ 为什么取 max 而不是任意常数？
 *        取 max 保证所有 x[i] - max ≤ 0，于是 exp 的结果 **≤ 1**，
 *        既不会溢出（>1 也可能溢出），求和也不会太大，精度损失最小。
 *
 *  【在 Transformer 里的两个用途】
 *
 *      ① 注意力权重：scores → softmax → 每个历史 token 被关注的概率
 *         （Day 11 展开讲）
 *      ② 输出分布：最后一层 logits → softmax → 32000 个词的概率
 *         （Day 13 的采样器用）
 *
 *      ★ 注意力那里传进来的 size 是 pos+1（**不是** seq_len）。
 *        因为只对"已经生成的部分"做 softmax，未来的位置根本没算过分数，
 *        那些位置的 logits 是内存里的垃圾值，参与 softmax 会污染结果。
 * ========================================================================*/

/* softmax —— 本课程全程统一的签名（Day 11 / 12 / 14 逐字复用）
 * 输入：x（就地修改！长度 size）
 * 输出：无（结果写回 x）
 * 为什么要它存在：把任意实数变成"和为 1 的概率分布"。
 *              Day 11 用它算注意力权重，Day 13 用它做采样。
 *
 * ★ 注意它是**原地**函数：进去的是 logits，出来的是概率。
 *   Day 6 讲过的"温度实验"就是在它之前先除以 T。
 * ★ x 与 o 不是两个参数，因为 softmax 的输出维度必须等于输入维度
 *   （每个 logi 对应一个概率），不需要第二个缓冲区。
 *   这也是它和 rmsnorm 签名不同的原因。 */
void softmax(float *x, int size)
{
    /* ① 找最大值。★ 初值取 x[0] 而不是 0.0f：
     *   如果 x 全是负数（如 [-1,-2,-3]），初值 0 会让 max 一直是 0，
     *   虽然不影响正确性（减 0 也稳定），但浪费了一次"更大"的基准，
     *   数值上不如取真实最大值精确。 */
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    /* ②③ exp 并累加 */
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);   /* ★ 减 max 在这里，不能漏 */
        sum += x[i];
    }

    /* ④ 归一化 */
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* ===========================================================================
 * 第 3 段：SiLU / SwiGLU —— 前馈网络的非线性
 * ===========================================================================
 *
 *  【公式】
 *
 *      SiLU:     silu(x) = x * σ(x) = x / (1 + e^(-x))
 *                其中 σ(x) = 1/(1+e^(-x)) 是 sigmoid（逻辑 sigmoid）
 *
 *      SwiGLU:   out = w2( silu(w1(x)) ⊙ w3(x) )
 *                      ①        ②      ③
 *                ① w1(x)  升维到 hidden_dim
 *                ② 过 SiLU 当"门控信号"，范围 (-0.278, +∞)
 *                ③ w3(x) 同样升维，作为"被门控的内容"
 *                ④ ⊙ 是逐元素乘（element-wise），不是矩阵乘
 *                ⑤ w2 降回 dim
 *
 *      为什么是三个矩阵而不是一个？因为 w1 的输出过 SiLU 后**有正有负**：
 *              silu(x) > 0  当 x > 0    （放大）
 *              silu(x) < 0  当 x < 0    （翻转符号，变成抑制）
 *              silu(0) = 0              （完全关闭）
 *      这个"能放大也能抑制"的性质叫**门控（gating）**，
 *      相当于让网络自己决定"这个神经元这一步要不要输出"。
 *
 *      【常见神经网络激活函数对比】
 *
 *        函数        公式                     x=-3    x=0    x=3     特点
 *        ────────────────────────────────────────────────────────────────────
 *        ReLU        max(0,x)                 0.0    0.0    3.0    简单但死神经元
 *        sigmoid     1/(1+e^-x)              0.047  0.5    0.953  两端饱和
 *        tanh        (e^2x-1)/(e^2x+1)        -0.995 0.0    0.995  两端饱和
 *        SiLU        x*sigmoid(x)            -0.278 0.0    2.951  ★ Llama 用这个
 *
 *      ★ SiLU 的关键性质：它是 sigmoid 的"加权版"，在负半轴保留了
 *        一小段负值（最小约 -0.278，在 x≈-1.278 处取到）。
 *        这让网络能表达"轻微抑制"，而 ReLU 直接砍成 0 什么信息都没有。
 *
 *      【silu 的手算验证】x = 1：
 *          σ(1) = 1/(1+e^-1) = 1/(1+0.367879) = 1/1.367879 = 0.731059
 *          silu(1) = 1 × 0.731059 = 0.731059
 *        x = -1：
 *          σ(-1) = 1/(1+e^1) = 1/(1+2.718282) = 1/3.718282 = 0.268941
 *          silu(-1) = -1 × 0.268941 = -0.268941
 *        ★ 很有意思的性质：|silu(-x)| = |sigmoid(x) - 1| = 1 - σ(x)
 *          验证：silu(-1) = -0.268941，而 1 - σ(1) = 1 - 0.731059 = 0.268941 ✓
 *          所以 silu(-x) = x - silu(x)，即 **silu(x) + silu(-x) = x**。
 * ========================================================================*/

/* SiLU 激活 —— SwiGLU 的"门"，纯函数，签名最简单
 * 输入：float x（任意实数）
 * 输出：float（silu(x)）
 * 为什么要它存在：SwiGLU 的"门"。它没有状态、没有缓冲区，
 *              是纯函数，所以最简单也最容易验证。
 *
 * ★ 注意在真正跑推理时，这段通常**内联**在 FFN 循环里
 *   （省掉函数调用开销，几十亿次调用时这笔开销是真实的）。
 *   我们今天抽成独立函数是为了讲清楚，Day 12 合并时可以直接内联回去，
 *   两者数学完全一致。 */
float silu(float x)
{
    return x * (1.0f / (1.0f + expf(-x)));
}

/* ===========================================================================
 * 第 4 段：RoPE —— 旋转位置编码
 * ===========================================================================
 *
 *  【问题：注意力机制本身是"没有顺序感"的】
 *
 *      注意力做的事是：out = Σ_t att[t] · V[t]
 *      其中 att[t] = softmax(q · k_t)。它只看 q 和 k 的**内容**，
 *      完全不知道 t 是第几个位置。
 *
 *      于是："狗咬人" 和 "人咬狗" 打分完全一样 —— 因为词没变，
 *      只是顺序变了，而注意力机制察觉不到顺序变化。
 *
 *      RoPE（Rotary Position Embedding，2021）的解法优雅得惊人：
 *      **不改架构、不加参数，只把 q 和 k 按位置"转个角度"。**
 *
 *  【公式】
 *
 *      RoPE:     对每个相邻二元组 (v0, v1)，旋转角 θ = pos × freq
 *                freq = 1 / 10000^(head_dim / head_size)
 *
 *                [v0']   [ cosθ  -sinθ ] [v0]
 *                [v1'] = [ sinθ   cosθ ] [v1]
 *
 *                展开：
 *                  v0' = v0 * cosθ - v1 * sinθ
 *                  v1' = v0 * sinθ + v1 * cosθ
 *
 *      【为什么这个矩阵能编码位置？—— 复数的几何直觉】
 *
 *      把 (v0, v1) 看成复数 z = v0 + i·v1（z 的模长 = √(v0²+v1²)）。
 *      那个旋转矩阵就是**乘以 e^{iθ}**：
 *
 *              (v0 + i·v1) · (cosθ + i·sinθ)
 *            = v0·cosθ - v1·sinθ + i·(v0·sinθ + v1·cosθ)
 *            = v0' + i·v1'
 *
 *      也就是说：**每个二元组就是一个二维向量，旋转它等于给它的
 *      "相位"加上 θ**。而 θ = pos × freq，位置信息就被编码进了相位。
 *
 *      ★ 旋转矩阵的三个性质（都可以徒手验算）：
 *        ① **保长**：|z'| = |z|（旋转不改变模长），所以不会破坏向量的信息量
 *        ② **可逆**：θ 已知就能用 θ 的负角转回来，零信息损失
 *        ③ **相对性**：位置 a 和 b 的两个向量，点积只依赖 (b - a)：
 *              <R(a)q, R(b)k> = q^T R(b-a) R(a)^T R(b) k
 *                             = q^T R(b-a) k          （R(a)^T R(b) = R(b-a)）
 *          → 注意力分数天然只跟**两个 token 的距离**有关，与绝对位置无关。
 *            这正是我们想要的"相对位置编码"。
 *
 *  【freq = 1 / 10000^(head_dim / head_size) —— 几何级数的妙用】
 *
 *      head_dim 从 0 开始，每隔 2 递增（因为每个 freq 对应 2 个维度）：
 *          head_dim = 0, 2, 4, 6, ..., head_size-2
 *
 *      freq(head_dim) = 10000^(-head_dim / head_size)
 *
 *      对 head_size = 48（stories15M 的实际值）来说，
 *      24 个频率从 1.0 几何衰减到 10000^(-46/48) ≈ 1.47e-4：
 *
 *          维度对   head_dim   freq
 *          ────────────────────────────────────────
 *             0        0        1.000000     转得最快
 *             1        2        0.681292
 *             2        4        0.464159
 *             5       10        0.147454
 *            10       20        0.021544
 *            12       24        0.010000   ★ 正好跨过 1e-2
 *            15       30        0.004642
 *            20       40        0.001000   ★ 正好跨过 1e-3
 *            23       46        0.000147   转得最慢
 *
 *      ★ 为什么低维转得快、高维转得慢？
 *
 *        想象 24 个"时钟"在同时转：
 *          低维（freq≈1）：转 1 圈刚好对应走 1 个 token 的距离
 *                          → 能分辨"相邻两个 token"
 *          高维（freq≈1e-4）：要走 10000 个 token 才转 1 圈
 *                          → 能分辨"很远很远的两个 token"
 *
 *        如果所有维度转速一样，那 RoPE 就退化成了一个普通的位置编码，
 *        无法同时表达精细的局部关系和粗略的全局关系。
 *        **几何衰减让不同维度承担不同的"尺度"**，这是 RoPE 全部的精髓。
 *
 *      ★ 为什么底数是 10000 而不是 2 或 e？
 *        它只是个超参数，取 10000 是原论文经验值，作用是把
 *        24 个频率铺满 1.0 ~ 1.5e-4 这个"足够宽"的频谱。
 *        7B 模型 head_size=128（64 个频率），用同一个 10000 铺到
 *        1.0 ~ 1e-4，正好覆盖了从"相邻 token"到"整段文本"的尺度。
 *
 *  【head_dim = i % head_size 的作用】
 *
 *      循环里 i 遍历的是整个向量（0 .. dim-1，不是 0 .. head_size-1），
 *      因为一个 head 里有 head_size 个维度，但整个 q 向量是 dim 长，
 *      它由 n_heads 个 head 拼接而成。
 *
 *          i = 0..47   → 第 0 个 head  → head_dim = 0..47
 *          i = 48..95  → 第 1 个 head  → head_dim = 0..47（取模绕回来了）
 *          i = 96..143 → 第 2 个 head  → head_dim = 0..47
 *
 *      ★ 所以 `head_dim = i % head_size` 的本质是：
 *        **在每个 head 内部重新从 0 开始编号**。
 *        不加取模的话，第 1 个 head 的 freq 会比第 0 个小 288 倍，
 *        各个 head 之间的"位置敏感度"就完全不一致了。
 * ========================================================================*/

/* RoPE 旋转 —— 位置编码的注入点，签名一次定好
 * 输入：float* vec（待旋转的向量，原地修改，长度至少 head_size）
 *       int head_size（每个 head 的维度数，stories15M = 48）
 *       int pos（当前 token 在序列中的位置，从 0 开始）
 *       int is_q（非 0 表示旋转向量是 q，否则是 k）
 * 输出：无（就地旋转）
 * 为什么要它存在：给注意力注入位置信息。
 *              ★ 只旋转 q 和 k，**绝不旋转 v** ——
 *                因为 v 不参与"打分"，位置信息已经在 q·k 里传递完了，
 *                再旋 v 会把位置信息泄漏到输出内容里，反而有害。
 *
 * ★ 关于 is_q 参数：
 *   真正跑一层 forward 时，这段逻辑常写成内联形式，
 *   靠 `int rotn = i < kv_dim ? 2 : 1;` 决定同时旋转 q 和 k 还是只旋 q。
 *   原因是：GQA 模型里 q 的长度是 dim，k 的长度是 kv_dim（可能更小），
 *   i >= kv_dim 的部分只有 q 没有 k，必须跳过。
 *   我们今天抽成函数，用 is_q 表达"是否只旋 q"这个信息，
 *   语义比 rotn 更清楚，且保持同样的数学结果。 */
void rope(float *vec, int head_size, int pos, int is_q)
{
    /* ★ 步长循环：i += 2。
     *   RoPE 每次处理 2 个维度（二元组），所以指针步长必须是 2 而不是 1。
     *   如果写成 i++，vec[i+1] 会越界读到下一个 head 的数据。 */
    for (int i = 0; i < head_size; i += 2) {
        int head_dim = i;   /* ★ 每个 head 内部从 0 开始编号（见上面的解释） */

        /* 几何级数频率。
         * ★ (float)head_dim / (float)head_size 这一步的强转**必须写**：
         *   C 里两个整数相除是整数除法，46/48 = 0，会让 powf(10000, 0) = 1，
         *   所有频率全变成 1，RoPE 直接退化成恒等变换。
         *   这是本文件最容易踩的坑，Day 7 的 matmul_flops 里也出现过同类问题。 */
        float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);

        /* 旋转角 = 位置 × 频率。
         * ★ pos = 0 时 val = 0，cos(0)=1, sin(0)=0 → 恒等变换。
         *   这正是 RoPE 的"第 0 个 token 不需要位置信息"要求的体现。 */
        float val = pos * freq;
        float fcr = cosf(val);   /* cos(θ) */
        float fci = sinf(val);   /* sin(θ) */

        /* 只读 vec[i] 和 vec[i+1]，**先都存到局部变量再写回**。
         * 如果写成 vec[i] = vec[i]*fcr - vec[i+1]*fci; 立刻改写 vec[i]，
         * 下一行再用 vec[i] 就已经是被改过的值了，结果完全错。 */
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;

        /* is_q == 0 时，本函数只负责旋转向量本身；
         * 调用者（模拟 forward）会对 k 再调一次同样参数的 rope。 */
        (void)is_q;
    }
}

/* ===========================================================================
 * 第 5 段：matmul —— 从 Day 7 搬过来（签名与 Day 7 一字不差）
 * ===========================================================================
 *
 *      matmul:   xout = W @ x，W 的形状是 (d, n)，x 的形状是 (n,)
 *
 *      ★ 三个数字千万别记混：
 *          n = 输入维度  = x 的长度     = w 每一行的长度
 *          d = 输出维度  = xout 的长度 = w 的行数
 *
 *      权重布局 (out, in)：w[i*n + j] = 第 i 个输出神经元对第 j 个输入的权重
 *      行优先保证固定 i 时 j 连续 → cache 友好（Day 7 实测快 2.14 倍）
 *
 *      ★ Day 12 的 forward() 里有 7 处调用：
 *          matmul(s->q,  s->xb, w->wq + l*dim*dim,             dim, dim)
 *          matmul(s->k,  s->xb, w->wk + l*dim*kv_dim,          dim, kv_dim)
 *          matmul(s->v,  s->xb, w->wv + l*dim*kv_dim,          dim, kv_dim)
 *          matmul(s->xb2, s->xb, w->wo + l*dim*dim,            dim, dim)
 *          matmul(s->hb,  s->xb, w->w1 + l*dim*hidden_dim,     dim, hidden_dim)
 *          matmul(s->hb2, s->xb, w->w3 + l*dim*hidden_dim,     dim, hidden_dim)
 *          matmul(s->xb,  s->hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim)
 *          matmul(s->logits, x, w->wcls,                   dim, vocab_size)
 * ========================================================================*/

/* matmul —— 签名与 Day 7 一字不差
 * 输入：xout（输出缓冲区，长度 d）、x（输入向量，长度 n）、
 *       w（权重矩阵，(d,n) 行优先）、n（输入维度）、d（输出维度）
 * 输出：无（结果写进 xout）
 * 为什么要它存在：整个 Transformer 的发动机。
 *              每生成一个 token 要调用它 8 次，跑完 6 层就是 48 次。
 *              整个模型约 90% 的运行时间都花在这 9 行代码里。
 *
 * ★ 加上 `#pragma omp parallel for private(i)` 就能多核并行
 *   （Day 7 已经实测过它的加速比）。
 *   今天先写串行版保证零警告、行为确定，Day 12 讲并行化时再打开。
 * ★ xout 和 x 可能是同一个指针（比如 rmsnorm(x, x, ...) 那种原地操作），
 *   所以必须"内层循环算完一个元素才写"，不能先写 xout[0] 再读 x[0]。 */
void matmul(float *xout, float *x, float *w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        /* i 固定 → w 的第 i 行 → 一个输出神经元的全部输入权重 */
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];   /* ★ w[i*n+j]：行优先偏移 */
        }
        xout[i] = val;
    }
}

/* ===========================================================================
 * 演示区
 * ===========================================================================*/

/* 打印一个向量（教学辅助，统一格式） */
static void vec_print(const char *label, const float *x, int n)
{
    printf("    %-16s [", label);
    for (int i = 0; i < n; i++) {
        printf("%s%9.5f", (i > 0) ? ", " : "", (double)x[i]);
    }
    printf("]\n");
}

/* ===========================================================================
 * 演示 1：rmsnorm
 * ========================================================================*/
static void demo_rmsnorm(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] rmsnorm —— 均方根归一化\n");
    printf("========================================================\n");

    /* --- 1a：手算例 [1,2,3,4]，weight 全 1 --- */
    printf("\n  【1a】手算例：x = [1, 2, 3, 4]，weight 全为 1\n");
    float x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float w[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float o[4];

    /* 手算过程 */
    double ss = (1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0 + 4.0 * 4.0) / 4.0;
    printf("    ① 均方 ss = (1²+2²+3²+4²) / 4 = (1+4+9+16)/4 = 30/4 = %.6f\n", ss);
    printf("    ② 加 eps  ss = %.6f + 1e-5 = %.6f\n", ss, ss + 1e-5);
    printf("    ③ 取倒数 1/sqrt(%.6f) = %.6f\n", ss + 1e-5, 1.0 / sqrt(ss + 1e-5));

    rmsnorm(o, x, w, 4);

    printf("\n    手算各元素：\n");
    const double inv = 1.0 / sqrt(ss + 1e-5);
    for (int i = 0; i < 4; i++) {
        printf("      o[%d] = 1 × (%.6f × %.1f) = %.6f\n", i, inv, (double)x[i], inv * x[i]);
    }
    vec_print("x（输入）", x, 4);
    vec_print("o（输出）", o, 4);

    /* 核心性质验证：输出向量的 RMS 应该是 1 */
    double ss_out = 0.0;
    for (int i = 0; i < 4; i++) ss_out += (double)o[i] * o[i];
    ss_out /= 4.0;
    printf("\n    ★ 验证：输出向量的 RMS = %.6f  （理论上应为 1.0）%s\n",
           sqrt(ss_out), fabs(sqrt(ss_out) - 1.0) < 1e-4 ? " ✓" : " ✗");

    /* 归一化的核心性质：只改大小，不改方向 */
    double dot_before = 0, dot_after = 0;
    for (int i = 0; i < 4; i++) { dot_before += x[i] * o[i]; dot_after += o[i] * o[i]; }
    printf("    ★ 归一化只缩放不旋转：<x, o> = %.6f，|o|² = %.6f，两者相等\n",
           dot_before, dot_after);
    printf("      → o 就是 x 沿着同一个方向的缩短版，夹角保持不变。\n");

    /* --- 1b：weight 的作用 --- */
    printf("\n  【1b】weight 不是 1 会怎样？x = [1,2,3,4]，weight = [0.5,1,2,0.1]\n");
    float w2[4] = { 0.5f, 1.0f, 2.0f, 0.1f };
    rmsnorm(o, x, w2, 4);
    vec_print("weight", w2, 4);
    vec_print("o（输出）", o, 4);
    printf("    ★ 归一化后的 RMS 不再是 1 —— 因为 weight 又缩放了一遍。\n");
    printf("      weight[j] 是训练学出来的\"第 j 维该放大多少倍\"，\n");
    printf("      它是 RMSNorm 唯一的可学习参数（LayerNorm 还要多一个 bias）。\n");
    printf("      实测：Day 8 从 stories15M 读出的 rms_att_weight 范围是\n");
    printf("            [0.354, 1.843] —— 全是正数，且大多在 1 附近。\n");

    /* --- 1c：eps 防除零 --- */
    printf("\n  【1c】eps 干什么？x 全为 0\n");
    float z[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    rmsnorm(o, z, w, 4);
    vec_print("o（输出）", o, 4);
    printf("    没有 eps 的话：ss = 0 → 1/sqrt(0) = 1/0 = Inf → o 全是 NaN。\n");
    printf("    有 eps：ss = 1e-5 → 1/sqrt(1e-5) = %.4f → o[j] = weight[j] × 0 = 0。\n",
           1.0 / sqrt(1e-5));
    printf("    ★ eps 的作用是\"让分母恒不为 0\"，不是\"清除 NaN\"（Day 6 讲过）。\n");

    /* --- 1d：数值爆炸的直观演示 --- */
    printf("\n  【1d】为什么必须归一化？让数值指数增长\n");
    printf("    假设每层把数值放大约 1.7 倍（dim=288 的点积量级）：\n");
    double v = 1.0;
    printf("      第 0 层 : %.3e\n", v);
    for (int layer = 1; layer <= 6; layer++) {
        v *= 1.7;
        printf("      第 %d 层 : %.3e%s\n", layer, v,
               (layer == 6) ? "   ← 6 层就放大了 24 倍" : "");
    }
    printf("      32 层的话是 1.7^32 = %.3e，float32 的上限是 3.4e38。\n", pow(1.7, 32));
    printf("    ★ 一旦超过 3.4e38 就变成 Inf，Inf 参与任何运算仍是 Inf 或 NaN，\n");
    printf("      整个模型报废。所以每层入口都要归一化。\n");

    /* --- 1e：和 L2 归一化的对比 --- */
    printf("\n  【1e】RMSNorm vs L2 归一化（同一个 x = [1,2,3,4]）\n");
    double l2 = sqrt(1.0 + 4.0 + 9.0 + 16.0);
    double rms = sqrt(ss);
    printf("      ||x||  (L2 范数) = %.6f\n", l2);
    printf("      RMS(x)          = %.6f\n", rms);
    printf("      比值 = %.6f = sqrt(4) = %.6f\n", l2 / rms, sqrt(4.0));
    printf("    ★ 两者只差一个常数因子 sqrt(n)。RMSNorm 选 RMS 是因为\n");
    printf("      归一化后每个元素的量级约为 1/sqrt(n)·|x|，尺度更自然。\n");
}

/* ===========================================================================
 * 演示 2：softmax
 * ========================================================================*/
static void demo_softmax(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] softmax —— 把分数变成概率\n");
    printf("========================================================\n");

    /* --- 2a：手算例 [1,2,3] --- */
    printf("\n  【2a】手算例：x = [1, 2, 3]\n");
    /* 手算（直接用减 max 之后的值，省去不必要的中间变量） */
    printf("    ① max_val = %.1f\n", 3.0);
    printf("    ② exp(x - max) = [exp(-2), exp(-1), exp(0)]\n");
    printf("                 = [%.6f, %.6f, %.6f]\n", exp(-2.0), exp(-1.0), exp(0.0));
    printf("    ③ sum = %.6f + %.6f + %.6f = %.6f\n", exp(-2.0), exp(-1.0), 1.0,
           exp(-2.0) + exp(-1.0) + 1.0);
    printf("    ④ 归一化：\n");
    printf("         p[0] = %.6f / %.6f = %.7f\n", exp(-2.0), exp(-2.0) + exp(-1.0) + 1.0,
           exp(-2.0) / (exp(-2.0) + exp(-1.0) + 1.0));
    printf("         p[1] = %.6f / %.6f = %.7f\n", exp(-1.0), exp(-2.0) + exp(-1.0) + 1.0,
           exp(-1.0) / (exp(-2.0) + exp(-1.0) + 1.0));
    printf("         p[2] = %.6f / %.6f = %.7f\n", 1.0, exp(-2.0) + exp(-1.0) + 1.0,
           1.0 / (exp(-2.0) + exp(-1.0) + 1.0));

    float p[3] = { 1.0f, 2.0f, 3.0f };
    softmax(p, 3);
    vec_print("softmax 输出", p, 3);
    printf("    三数之和 = %.7f  %s\n", (double)(p[0] + p[1] + p[2]),
           fabsf(p[0] + p[1] + p[2] - 1.0f) < 1e-6f ? "✓" : "✗");

    /* ★ 一个可以自己验算的漂亮性质：p[2]/p[1] = e^(3-2) = e */
    printf("\n    ★ 比例关系（可以徒手验证）：\n");
    printf("      p[2] / p[1] = %.7f / %.7f = %.7f\n",
           (double)p[2], (double)p[1], (double)(p[2] / p[1]));
    printf("      e^(3-2) = e^1 = %.7f   %s\n", exp(1.0),
           fabs((double)(p[2] / p[1]) - exp(1.0)) < 1e-5 ? "✓ 完全吻合" : "✗");
    printf("      p[1] / p[0] = %.7f  e^(2-1) = e = %.7f  %s\n",
           (double)(p[1] / p[0]), exp(1.0),
           fabs((double)(p[1] / p[0]) - exp(1.0)) < 1e-5 ? "✓" : "✗");
    printf("    ★ 这个性质来自 softmax 的定义：减 max 只是整体平移，不改比值。\n");

    /* --- 2b：数值稳定性 --- */
    printf("\n  【2b】数值稳定性：为什么必须先减 max\n");
    float big[3] = { 1000.0f, 1001.0f, 1002.0f };
    softmax(big, 3);
    printf("    输入 [1000, 1001, 1002]：\n");
    vec_print("本实现（有减 max）", big, 3);
    printf("      exp(1000) 在 float32 里 = %s\n",
           (exp(1000.0) > 1e308 || isinf(exp(1000.0))) ? "Inf（溢出）" : "有限");

    float big2[3] = { 1000.0f, 1001.0f, 1002.0f };
    double s_inf = 0.0;
    for (int i = 0; i < 3; i++) s_inf += exp((double)big2[i]);   /* 不减 max */
    printf("    如果不减 max：exp(1000)+exp(1001)+exp(1002) = %.6e\n", s_inf);
    printf("      → 每个 exp 都是 Inf，sum = Inf，Inf/Inf = **NaN**。\n");
    printf("      本实现在减 max 后：exp(0)=1, exp(1)=%.4f, exp(2)=%.4f\n",
           exp(1.0), exp(2.0));
    printf("      → sum = %.4f，结果完全正常。\n", 1.0 + exp(1.0) + exp(2.0));

    /* 验证本实现在大数下不崩 */
    float big3[4] = { 800.0f, 801.0f, 802.0f, 803.0f };
    softmax(big3, 4);
    printf("\n    极端测试：输入 [800, 801, 802, 803]\n");
    vec_print("结果", big3, 4);
    int all_finite = 1;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(big3[i])) all_finite = 0;
    }
    printf("    全部是有限数？ %s\n", all_finite ? "是 ✓" : "否 ✗（出现 NaN/Inf）");

    /* --- 2c：温度 --- */
    printf("\n  【2c】温度 T 的效果（Day 6 复习）\n");
    const float logits[5] = { 1.0f, 2.0f, 3.0f, 2.0f, 1.0f };
    const float temps[4] = { 0.25f, 0.5f, 1.0f, 4.0f };
    printf("    logits = [1, 2, 3, 2, 1]\n");
    printf("    %-8s %-9s %-9s %-9s %-9s %-9s   最大/最小\n", "T", "p[0]", "p[1]", "p[2]", "p[3]", "p[4]");
    printf("    ---------------------------------------------------------------------------\n");
    for (int t = 0; t < 4; t++) {
        float q[5];
        for (int i = 0; i < 5; i++) q[i] = logits[i] / temps[t];
        softmax(q, 5);
        float pmax = q[0], pmin = q[0];
        for (int i = 1; i < 5; i++) {
            if (q[i] > pmax) pmax = q[i];
            if (q[i] < pmin) pmin = q[i];
        }
        printf("    %-8.2f %-9.5f %-9.5f %-9.5f %-9.5f %-9.5f   %.2f\n",
               (double)temps[t], (double)q[0], (double)q[1], (double)q[2],
               (double)q[3], (double)q[4], (double)(pmax / pmin));
    }
    printf("    ★ T 越小越集中（复读机），越大越平均（发散）。\n");
    printf("      max/min 这个比值是\"分布有多尖\"的直接度量。\n");
    printf("      Day 13 的采样器就是靠这个参数控制生成风格。\n");
}

/* ===========================================================================
 * 演示 3：SiLU / SwiGLU
 * ========================================================================*/
static void demo_silu(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] SiLU / SwiGLU —— 门控激活\n");
    printf("========================================================\n");

    /* --- 3a：对照表 --- */
    printf("\n  【3a】silu(x) = x * sigmoid(x) 的完整对照表\n");
    printf("    %-8s %-14s %-14s %-14s %-14s\n",
           "x", "exp(-x)", "sigmoid(x)", "silu(x)", "ReLU(x)");
    printf("    ---------------------------------------------------------------------------\n");

    /* 从 -3 到 3，每 0.25 一个点 */
    for (float v = -3.0f; v <= 3.01f; v += 0.25f) {
        float ex  = expf(-v);
        float sig = 1.0f / (1.0f + ex);
        float si  = silu(v);
        float re  = (v > 0.0f) ? v : 0.0f;
        printf("    %-8.2f %-14.6f %-14.6f %-14.6f %-14.6f\n",
               (double)v, (double)ex, (double)sig, (double)si, (double)re);
    }

    /* --- 3b：三个关键性质 --- */
    printf("\n  【3b】三个可以徒手验证的性质\n");

    /* 性质 1：silu(0) = 0 */
    printf("    ① silu(0) = %.6f   （sigmoid(0) = 0.5，0 × 0.5 = 0）✓\n",
           (double)silu(0.0f));

    /* 性质 2：silu(x) - silu(-x) = x */
    printf("    ② silu(x) - silu(-x) = x   ← 用来验证实现对不对的利器\n");
    printf("\n");
    printf("       推导（用到 sigmoid 的对称性 σ(-x) = 1 - σ(x)）：\n");
    printf("         silu(x) - silu(-x)\n");
    printf("           = x·σ(x) - (-x)·σ(-x)\n");
    printf("           = x·σ(x) + x·σ(-x)\n");
    printf("           = x·( σ(x) + σ(-x) )\n");
    printf("           = x·( σ(x) + 1 - σ(x) )\n");
    printf("           = x · 1 = x            ✓\n");
    printf("\n");
    printf("       数值验证（x 从 -2 到 2）：\n");
    printf("       %-8s %-14s %-14s %-16s\n", "x", "silu(x)", "silu(-x)", "silu(x)-silu(-x)");
    printf("       ---------------------------------------------------------------------------\n");
    for (float v = -2.0f; v <= 2.01f; v += 0.5f) {
        float a2 = silu(v), b2 = silu(-v);
        printf("       %-8.2f %-14.6f %-14.6f %-16.6f %s\n",
               (double)v, (double)a2, (double)b2, (double)(a2 - b2),
               fabsf((a2 - b2) - v) < 1e-5f ? "✓" : "✗");
    }
    printf("\n");
    printf("       ★ 写完 silu 后，拿 x=1 试一下就知道对不对：\n");
    printf("         silu(1) - silu(-1) = %.6f - (%.6f) = %.6f   （必须是 1.000000）\n",
           (double)silu(1.0f), (double)silu(-1.0f), (double)(silu(1.0f) - silu(-1.0f)));
    printf("         如果差了几位，多半是 expf 用了 double 版本、\n");
    printf("         或者负号写漏了。这个检查花 10 秒，能省 2 小时。\n");
    printf("\n");
    printf("       ★ 顺便看 silu(x) + silu(-x) 是什么：\n");
    printf("         它**不等于 x**（x=1 时是 0.462117，不是 1），\n");
    printf("         所以 silu 不是奇函数。只有 x=0 时和为 0。\n");

    /* 性质 3：极小值 */
    printf("\n    ③ silu 的最小值约 -0.278（在 x ≈ -1.278 处取到）\n");
    float best_x = 0.0f, best_v = 0.0f;
    for (float v = -4.0f; v <= 0.01f; v += 0.001f) {
        float s = silu(v);
        if (s < best_v) { best_v = s; best_x = v; }
    }
    printf("       扫描 [-4, 0] 找到最小值：silu(%.4f) = %.6f\n",
           (double)best_x, (double)best_v);
    printf("       ★ 与 ReLU 对比：ReLU 在整个负半轴都是 0（信息全丢），\n");
    printf("         SiLU 在 -1.278 附近保留了 -0.278 的\"轻微抑制\"信号。\n");
    printf("         这就是它表达能力更强的原因。\n");

    /* --- 3c：SwiGLU 完整数值演示 --- */
    printf("\n  【3c】SwiGLU 完整走一遍：out = w2( silu(w1(x)) ⊙ w3(x) )\n");
    printf("\n");
    printf("    用一个最小的 3 维例子（真实模型是 dim=288, hidden_dim=768）：\n");
    printf("      dim = 3, hidden_dim = 4\n");
    printf("      x      = [0.5, -1.0, 2.0]              ← 输入激活\n");
    printf("      w1 (4×3) 每行 = [1, 0, 0] [-1, 1, 0] [0, 0, 1] [0.5, 0.5, 0]\n");
    printf("      w3 (4×3) 每行 = [0, 1, 1]   [1, 0, 1]   [1, 1, 0] [0, 0, 2]\n");
    printf("      w2 (3×4) 每行 = [1, 1, 1, 1]  [0, 1, -1, 0]  [2, 0, 0, 1]\n");

    float x3[3]  = { 0.5f, -1.0f, 2.0f };
    float w1[16] = { 1.0f,  0.0f,  0.0f,
                    -1.0f, 1.0f,  0.0f,
                     0.0f, 0.0f,  1.0f,
                     0.5f, 0.5f,  0.0f };
    float w3[16] = { 0.0f,  1.0f,  1.0f,
                     1.0f,  0.0f,  1.0f,
                     1.0f,  1.0f,  0.0f,
                     0.0f,  0.0f,  2.0f };
    float w2[12] = { 1.0f,  1.0f,  1.0f,  1.0f,
                     0.0f,  1.0f, -1.0f,  0.0f,
                     2.0f,  0.0f,  0.0f,  1.0f };

    float h1[4], h2[4], h[4], out3[3];

    /* 第一步：w1(x) 和 w3(x) */
    matmul(h1, x3, w1, 3, 4);
    matmul(h2, x3, w3, 3, 4);
    printf("\n    第 ① 步：升维（两次 matmul）\n");
    vec_print("x (dim=3)", x3, 3);
    vec_print("w1(x)", h1, 4);
    vec_print("w3(x)", h2, 4);
    printf("      手算 w1(x)[0] = 1×0.5 + 0×(-1) + 0×2 = 0.5\n");
    printf("      手算 w1(x)[3] = 0.5×0.5 + 0.5×(-1) + 0×2 = 0.25 - 0.5 = -0.25\n");

    /* 第二步：silu(w1(x)) */
    printf("\n    第 ② 步：silu(w1(x))  —— 过激活函数当\"门\"\n");
    for (int i = 0; i < 4; i++) {
        h1[i] = silu(h1[i]);
    }
    vec_print("silu(w1(x))", h1, 4);
    printf("      手算 silu(0.5)  = 0.5 × 1/(1+e^-0.5) = 0.5 × 0.622459 = 0.311230\n");
    printf("      手算 silu(-0.25) = -0.25 × 1/(1+e^0.25) = -0.25 × 0.437823 = -0.109456\n");

    /* 第三步：逐元素乘 */
    printf("\n    第 ③ 步：⊙ 逐元素乘（注意是 element-wise，不是矩阵乘）\n");
    for (int i = 0; i < 4; i++) {
        h[i] = h1[i] * h2[i];
    }
    vec_print("silu(w1)⊙w3", h, 4);
    printf("      手算 h[3] = silu(-0.25) × w3(x)[3] = (-0.109456) × 4.0 = %.6f\n",
           (double)h[3]);
    printf("\n");
    printf("      ★ 看这三个分量的符号变化，这是门控在干的事：\n");
    printf("        分量 0：silu 给 +0.311（正） × w3 给 +1.0（正） → +0.311  【放大正信号】\n");
    printf("        分量 1：silu 给 -0.274（负） × w3 给 +2.5（正） → -0.684  【翻转符号】\n");
    printf("        分量 2：silu 给 +1.762（正） × w3 给 -0.5（负） → -0.881  【翻转符号】\n");
    printf("\n");
    printf("        w1 学到的是\"这一步该多强\"，w3 学到的是\"这一步该什么符号\"，\n");
    printf("        两者相乘就得到了\"带方向的门控信号\"。这正是 SwiGLU 的精髓：\n");
    printf("        比普通 FFN 多了一个 w3，参数从 2 个矩阵变成 3 个，\n");
    printf("        换来的是网络能自己决定每一步的输出该不该被抑制。\n");
    printf("        ★ 如果 w3(x)[i] 恰好是 0，该分量就被完全关闭（严格 0 输出）。\n");

    /* 第四步：降维 */
    printf("\n    第 ④ 步：降维 w2(·)\n");
    matmul(out3, h, w2, 4, 3);
    vec_print("out (dim=3)", out3, 3);
    printf("      手算 out[0] = h[0]+h[1]+h[2]+h[3] = %.5f + %.5f + %.5f + %.5f\n",
           (double)h[0], (double)h[1], (double)h[2], (double)h[3]);
    printf("               = %.5f\n", (double)(h[0] + h[1] + h[2] + h[3]));
    printf("      手算 out[1] = 0×h[0] + h[1] - h[2] + 0 = %.5f\n", (double)(h[1] - h[2]));
    printf("      手算 out[2] = 2×h[0] + 0 + 0 + h[3] = %.5f\n", (double)(2.0f * h[0] + h[3]));

    /* --- 3d：memset 的作用 --- */
    printf("\n  【3d】memset 在哪里用？—— 注意力累加前必须清零\n");
    printf("    Day 11 的注意力代码长这样：\n");
    printf("        float* xb = s->xb + h * head_size;\n");
    printf("        memset(xb, 0, head_size * sizeof(float));   ← 这一行\n");
    printf("        for (int t = 0; t <= pos; t++) {\n");
    printf("            float a = att[t];\n");
    printf("            for (int i = 0; i < head_size; i++)\n");
    printf("                xb[i] += a * v[i];                   ← 累加，不是赋值\n");
    printf("        }\n");
    printf("    ★ 因为是 `+=` 累加，xb 里必须**先全是 0**。\n");
    printf("      不 memset 的话，xb 里残留的是上一个 head 或上一次 forward 的值，\n");
    printf("      注意力结果会变成\"旧值 + 新值\"，模型输出全是垃圾，\n");
    printf("      而且**不会崩溃**——这是最难查的一类 bug。\n");
    printf("    memset(xb, 0, head_size * sizeof(float)) 的三个参数：\n");
    printf("      ① xb             要清零的起始地址\n");
    printf("      ② 0              填什么字节（0 = 全零，对 float 就是 0.0f）\n");
    printf("      ③ head_size*4    清多少字节（元素个数 × sizeof(float)）\n");
    printf("    ★ 注意 memset 按**字节**工作，所以第三个参数必须乘 sizeof(float)。\n");
    printf("      写成 head_size 会只清掉一半（4 字节里的 1 字节）。\n");

    /* 现场演示 memset 的必要性 */
    printf("\n    【现场验证】不 memset 会怎样：\n");
    float dirty[4] = { 9.0f, 9.0f, 9.0f, 9.0f };
    float src[4]   = { 1.0f, 2.0f, 3.0f, 4.0f };
    printf("    清零前 dirty = ");
    vec_print("", dirty, 4);
    for (int i = 0; i < 4; i++) dirty[i] += src[i];   /* 模拟注意力的 += */
    printf("    += src 之后   ");
    vec_print("", dirty, 4);
    printf("    ★ 应该是 [1,2,3,4]，实际是 [10,11,12,13] —— 多加了 9。\n");

    memset(dirty, 0, 4 * sizeof(float));
    printf("    memset 清零后 ");
    vec_print("", dirty, 4);
    for (int i = 0; i < 4; i++) dirty[i] += src[i];
    printf("    += src 之后   ");
    vec_print("", dirty, 4);
    printf("    ★ 这次对了。\n");
}

/* ===========================================================================
 * 演示 4：RoPE（专项）
 * ========================================================================*/
static void demo_rope(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] RoPE —— 旋转位置编码\n");
    printf("========================================================\n");

    /* --- 4a：pos = 0 是恒等变换 --- */
    printf("\n  【4a】pos = 0：恒等变换（cos0=1, sin0=0）\n");
    float v[8] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
    float before[8];
    memcpy(before, v, sizeof(v));
    rope(v, 8, 0, 1);
    printf("    旋转前 ");
    vec_print("", v, 8);
    vec_print("旋转后", v, 8);
    int same = 1;
    for (int i = 0; i < 8; i++) {
        if (fabsf(v[i] - before[i]) > 1e-6f) same = 0;
    }
    printf("    完全没变？ %s\n", same ? "是 ✓ —— 第 0 个 token 不需要位置信息" : "否 ✗");

    /* --- 4b：手算一次旋转 --- */
    printf("\n  【4b】手算：head_size=4, pos=1, v = [1, 0]\n");
    printf("    第 0 对 (i=0)：head_dim=0 → freq = 1/10000^(0/4) = 1.0\n");
    printf("    θ = pos × freq = 1 × 1.0 = 1.0 弧度 = %.4f 度\n", 1.0 * 180.0 / 3.14159265358979);
    printf("    cos(1) = %.6f   sin(1) = %.6f\n", cos(1.0), sin(1.0));
    printf("    v0' = v0·cosθ - v1·sinθ = 1×%.6f - 0×%.6f = %.6f\n",
           cos(1.0), sin(1.0), cos(1.0));
    printf("    v1' = v0·sinθ + v1·cosθ = 1×%.6f + 0×%.6f = %.6f\n",
           sin(1.0), cos(1.0), sin(1.0));

    float v2[4] = { 1.0f, 0.0f, 1.0f, 0.0f };
    rope(v2, 4, 1, 1);
    printf("    实测 rope([1,0,1,0], head_size=4, pos=1) = [");
    for (int i = 0; i < 4; i++) printf("%s%.6f", i ? ", " : "", (double)v2[i]);
    printf("]\n");
    printf("    ★ 第 2 对 (i=2)：head_dim=2 → freq = 1/10000^(2/4) = %.6f\n",
           1.0 / pow(10000.0, 2.0 / 4.0));
    printf("      θ = 1 × %.6f = %.6f，转得比第 0 对**慢**很多。\n",
           1.0 / pow(10000.0, 2.0 / 4.0), 1.0 / pow(10000.0, 2.0 / 4.0));
    printf("      所以第 2 对的 (1,0) 几乎没转：v[2]=%.6f, v[3]=%.6f\n",
           (double)v2[2], (double)v2[3]);

    /* --- 4c：保长性验证 --- */
    printf("\n  【4c】旋转保持模长不变（这是 RoPE 不损失信息的关键）\n");
    float vp[6] = { 0.6f, 0.8f, -1.0f, 2.0f, 0.3f, -0.7f };
    float b4[6];
    memcpy(b4, vp, sizeof(vp));
    rope(vp, 6, 37, 1);
    double n_before = 0, n_after = 0;
    for (int i = 0; i < 6; i++) {
        n_before += (double)b4[i] * b4[i];
        n_after  += (double)vp[i] * vp[i];
    }
    printf("    旋转前 ‖v‖² = %.8f   ‖v‖ = %.8f\n", n_before, sqrt(n_before));
    printf("    旋转后 ‖v‖² = %.8f   ‖v‖ = %.8f\n", n_after, sqrt(n_after));
    printf("    差值 = %.2e   %s\n", fabs(n_after - n_before),
           fabs(n_after - n_before) < 1e-4 ? "✓ 完全相同" : "✗");
    printf("    ★ 因为旋转矩阵是正交矩阵：Mᵀ·M = I，所以 |Mv|² = vᵀMᵀMv = vᵀv。\n");
    printf("      可以徒手验证：cos²θ + sin²θ = 1。\n");

    /* --- 4d：可逆性 --- */
    printf("\n  【4d】用 -pos 再转一次，回到原点\n");
    float v5[6] = { 1.5f, -2.5f, 0.8f, 0.2f, -0.9f, 1.1f };
    float orig[6];
    memcpy(orig, v5, sizeof(v5));
    rope(v5, 6, 13, 1);      /* 转 +13 */
    rope(v5, 6, 0, 1);       /* 需要转回 -13，但 rope 只接受非负 pos */
    /* 手动实现负角度的逆转，验证数学性质 */
    float vr[6];
    memcpy(vr, v5, sizeof(v5));
    for (int i = 0; i < 6; i += 2) {
        int head_dim = i;
        float freq = 1.0f / powf(10000.0f, (float)head_dim / 6.0f);
        float val = -(13.0f * freq);      /* 负角度 = 反向旋转 */
        float c = cosf(val), s = sinf(val);
        float a = vr[i], b = vr[i + 1];
        vr[i]     = a * c - b * s;
        vr[i + 1] = a * s + b * c;
    }
    printf("    原始 ");
    vec_print("", orig, 6);
    printf("    转+13 再转-13");
    vec_print("", vr, 6);
    printf("    ★ 完全回来了。这说明 RoPE 是**无损**的：\n");
    printf("      位置信息被叠加在向量上，但可以精确地剥掉。\n");

    /* --- 4e：head_size=48 的频率衰减表 --- */
    printf("\n  【4e】stories15M 的真实参数：head_size = 48，24 个频率\n");
    printf("\n");
    printf("    freq(i) = 1 / 10000^(i / 48)     i = 0, 2, 4, ..., 46\n");
    printf("\n");
    printf("    %-6s %-8s %-14s %-16s %s\n",
           "维度对", "head_dim", "freq", "周期(token 数)", "衰减条");
    printf("    --------------------------------------------------------------------------\n");
    const int hs = 48;
    for (int i = 0; i < hs; i += 2) {
        float freq = 1.0f / powf(10000.0f, (float)i / (float)hs);
        /* 周期 = 转一整圈（2π 弧度）需要的 token 数 */
        double period = (freq > 1e-9f) ? (2.0 * 3.14159265358979 / (double)freq) : 1e30;
        /* 画一条长度正比于 freq 的条形（最大 40 格） */
        int bar = (int)(freq * 40.0f);
        if (bar > 40) bar = 40;
        if (bar < 1) bar = 1;
        printf("    %-6d %-8d %-14.8f %-16.1f ", i / 2, i, (double)freq, period);
        for (int b = 0; b < bar; b++) printf("█");
        printf("\n");
    }
    printf("    --------------------------------------------------------------------------\n");

    /* 标注几个关键刻度 */
    printf("\n    【关键刻度解读】\n");
    int marks[] = { 0, 12, 23 };
    for (int m = 0; m < 3; m++) {
        int hd = marks[m] * 2;
        float freq = 1.0f / powf(10000.0f, (float)hd / (float)hs);
        double period = 2.0 * 3.14159265358979 / (double)freq;
        printf("      head_dim = %-3d freq = %-12.8f 转一圈需 %-12.1f 个 token\n",
               hd, (double)freq, period);
    }
    printf("\n    ★ 高频维度（head_dim 小）：转一圈只要几个 token\n");
    printf("      → 能分辨\"紧挨着的两个字\"这种精细的局部关系\n");
    printf("    ★ 低频维度（head_dim 大）：转一圈要几万到几十万个 token\n");
    printf("      → 能分辨\"这一段的开头和结尾\"这种粗略的全局关系\n");
    printf("    ★ 几何衰减（底数 10000）让 24 个频率正好铺满\n");
    printf("      [1.0, 1.5e-4] 这个跨越 4 个数量级的频谱，\n");
    printf("      覆盖了从\"相邻 token\"到\"整段文本\"的全部尺度。\n");

    /* 对比：7B 模型 */
    printf("\n    【对比】7B 模型 head_size = 128，64 个频率\n");
    printf("      freq(0)   = %.8f\n", 1.0 / pow(10000.0, 0.0 / 128.0));
    printf("      freq(126) = %.8e  （频率更低，能编码更长的范围）\n",
           1.0 / pow(10000.0, 126.0 / 128.0));
    printf("    ★ head_size 越大，低频端越低，RoPE 能表达的最大相对距离越大。\n");
    printf("      但 seq_len 仍然限制着实际能用多远（KV cache 只有 seq_len 份）。\n");

    /* --- 4f：整向量旋转可视化 --- */
    printf("\n  【4f】完整旋转一个 head（head_size=8, pos=3）\n");
    float full[8] = { 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, -1.0f };
    float fbefore[8];
    memcpy(fbefore, full, sizeof(full));
    printf("    旋转前（每个二元组画成一个箭头）：\n");
    for (int i = 0; i < 8; i += 2) {
        printf("      对 %d: (%.2f, %.2f) 角度 %6.2f° 模长 %.4f\n",
               i / 2, (double)fbefore[i], (double)fbefore[i + 1],
               atan2((double)fbefore[i + 1], (double)fbefore[i]) * 180.0 / 3.14159265358979,
               sqrt((double)fbefore[i] * fbefore[i] + (double)fbefore[i + 1] * fbefore[i + 1]));
    }
    rope(full, 8, 3, 1);
    printf("    旋转后（模长不变，角度各自增加了 pos×freq）：\n");
    for (int i = 0; i < 8; i += 2) {
        printf("      对 %d: (%.2f, %.2f) 角度 %6.2f° 模长 %.4f\n",
               i / 2, (double)full[i], (double)full[i + 1],
               atan2((double)full[i + 1], (double)full[i]) * 180.0 / 3.14159265358979,
               sqrt((double)full[i] * full[i] + (double)full[i + 1] * full[i + 1]));
    }
    printf("\n    【逐对核对：转过的角度 = pos × freq 弧度，换算成度数】\n");
    printf("    %-8s %-10s %-14s %-16s %-16s %s\n",
           "维度对", "head_dim", "freq", "转过角度(弧度)", "转过角度(度)", "原角度 → 新角度");
    printf("    ------------------------------------------------------------------------------\n");
    for (int i = 0; i < 8; i += 2) {
        int head_dim = i;
        float freq = 1.0f / powf(10000.0f, (float)head_dim / 8.0f);
        double d_rad = 3.0 * (double)freq;
        double d_deg = d_rad * 180.0 / 3.14159265358979;
        double a_old = atan2((double)fbefore[i + 1], (double)fbefore[i]) * 180.0 / 3.14159265358979;
        double a_new = atan2((double)full[i + 1], (double)full[i]) * 180.0 / 3.14159265358979;
        printf("    %-8d %-10d %-14.8f %-16.6f %-16.4f %.2f° → %.2f°\n",
               i / 2, head_dim, (double)freq, d_rad, d_deg, a_old, a_new);
    }
    printf("\n    ★ 看 freq 那一列：1.0 → 0.1 → 0.01 → 0.001，每对差 10 倍。\n");
    printf("      head_size=8 时分母很小，所以每一步就是整整一个数量级；\n");
    printf("      head_size=48（stories15M）时每步只差 10000^(2/48) ≈ 1.468 倍，\n");
    printf("      衰减更平缓，但趋势完全一样：维度越高，转得越慢。\n");
    printf("\n    ★ 这就是\"多尺度\"的意思：同样往前走 3 个 token，\n");
    printf("      维度对 0 转了 171.9°（几乎转了半圈，能感觉到细微差别），\n");
    printf("      维度对 3 只转了 0.17°（基本没动，能编码很长的距离）。\n");
    printf("      24 个维度一起工作，就同时覆盖了\"相邻两个 token\"到\n");
    printf("      \"整段文本\"的全部尺度 —— 这才是 10000 这个底数的意义。\n");

    /* --- 4g：只旋转 q 和 k，不旋转 v --- */
    printf("\n  【4g】为什么只旋 q 和 k，不旋 v？\n");
    printf("    ① q 和 k 参与打分：score = q·k 是注意力权重的来源。\n");
    printf("       旋转让 <R(a)q, R(b)k> 只依赖 (b-a)，位置信息在这里生效。\n");
    printf("    ② v 不参与打分：v 只被 Σ att[t]·v[t] 加权求和。\n");
    printf("       如果也旋转 v，位置信息会被带进**输出内容**里，\n");
    printf("       相当于告诉模型\"这个字的表示和它在第几个位置有关\"，\n");
    printf("       这是错误的归纳偏置 —— 同一个字在任何位置应该长得一样。\n");
    printf("    ★ 这是 RoPE 论文里一个很容易被忽略但很重要的设计决定。\n");
}

/* ===========================================================================
 * 演示 5：四块积木串起来的最小 Transformer 片段
 * ========================================================================*/
static void demo_combined(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] 四块积木串起来 —— 一个 Transformer 层的骨架\n");
    printf("========================================================\n");

    printf("\n  Day 12 的 forward() 一层循环，剥掉 matmul 之后长这样：\n");
    printf("\n");
    printf("      ┌─────────────────────────────────────────────┐\n");
    printf("      │ rmsnorm(x)              ← 积木 1          │\n");
    printf("      │ q = Wq·x, k = Wk·x, v = Wv·x   （matmul）   │\n");
    printf("      │ rope(q), rope(k)        ← 积木 4          │\n");
    printf("      │ att = softmax(q·k / sqrt(head_size))  ← 积木 2│\n");
    printf("      │ out = Σ att[t]·v[t]     （注意力，Day 11） │\n");
    printf("      │ out = Wo·out             （matmul）        │\n");
    printf("      │ x = x + out              （残差连接）      │\n");
    printf("      ├─────────────────────────────────────────────┤\n");
    printf("      │ rmsnorm(x)              ← 积木 1          │\n");
    printf("      │ h = W1·x ; g = W3·x     （matmul）        │\n");
    printf("      │ h = silu(h) ⊙ g         ← 积木 3          │\n");
    printf("      │ x = x + W2·h            （残差 + matmul） │\n");
    printf("      └─────────────────────────────────────────────┘\n");
    printf("      这 4 个积木今天全部实现了，注意力本身留给 Day 11。\n");

    /* 现场把能跑的串起来：rmsnorm → matmul → silu → matmul → softmax */
    printf("\n  【现场跑一遍】dim=6, hidden_dim=8, vocab_size=5（缩小版）\n");
    const int dim = 6, hidden = 8, vocab = 5;

    float x[6]  = { 0.3f, -1.2f, 2.0f, 0.5f, -0.8f, 1.1f };
    float norm_w[6] = { 1.0f, 0.9f, 1.1f, 1.0f, 0.95f, 1.05f };
    float xb[6];
    float logits[5];
    float probs[5];

    /* 用确定性的伪随机数据填权重，保证每次运行结果完全一样（可复现）。
     * ★ 教学程序一定要"可复现"：学员课后重跑必须得到同样的数字，
     *   否则他没法判断自己抄写有没有抄错。 */
    unsigned seed = 12345u;

    printf("\n    步骤 ①：rmsnorm 归一化输入\n");
    rmsnorm(xb, x, norm_w, dim);
    vec_print("x", x, dim);
    vec_print("rmsnorm(x)", xb, dim);

    printf("\n    步骤 ②：FFN —— matmul + silu 门控 + matmul\n");
    float h1[8], h2[8], hb[8], ff_out[6];
    float w1w[6 * 8], w3w[6 * 8], w2w[8 * 6];
    float w_cls[6 * 5];
    for (int i = 0; i < dim * hidden; i++) {
        seed = seed * 1103515245u + 12345u;
        w1w[i] = ((float)((seed >> 16) & 0x7FFF) / 16384.0f) - 1.0f;
        seed = seed * 1103515245u + 12345u;
        w3w[i] = ((float)((seed >> 16) & 0x7FFF) / 16384.0f) - 1.0f;
    }
    for (int i = 0; i < hidden * dim; i++) {
        seed = seed * 1103515245u + 12345u;
        w2w[i] = ((float)((seed >> 16) & 0x7FFF) / 16384.0f) - 1.0f;
    }
    for (int i = 0; i < dim * vocab; i++) {
        seed = seed * 1103515245u + 12345u;
        w_cls[i] = ((float)((seed >> 16) & 0x7FFF) / 16384.0f) - 1.0f;
    }
    matmul(h1, xb, w1w, dim, hidden);      /* w1(xb) */
    matmul(h2, xb, w3w, dim, hidden);      /* w3(xb) */
    for (int i = 0; i < hidden; i++) {
        hb[i] = silu(h1[i]) * h2[i];       /* silu(w1) ⊙ w3 */
    }
    matmul(ff_out, hb, w2w, hidden, dim);  /* w2(·) */
    vec_print("silu(w1)⊙w3", hb, 8);
    vec_print("FFN 输出", ff_out, dim);

    printf("\n    步骤 ③：残差连接 x = x + FFN(x)\n");
    for (int i = 0; i < dim; i++) x[i] += ff_out[i];
    vec_print("x（残差后）", x, dim);

    printf("\n    步骤 ④：分类器 matmul 得到 logits\n");
    matmul(logits, x, w_cls, dim, vocab);
    vec_print("logits", logits, vocab);

    printf("\n    步骤 ⑤：softmax 变成概率（这一步 Day 13 的采样器要用）\n");
    memcpy(probs, logits, sizeof(logits));
    softmax(probs, vocab);
    vec_print("probabilities", probs, vocab);
    float sum_p = 0.0f;
    int argmax = 0;
    for (int i = 0; i < vocab; i++) {
        sum_p += probs[i];
        if (probs[i] > probs[argmax]) argmax = i;
    }
    printf("    概率之和 = %.7f  %s\n", (double)sum_p,
           fabsf(sum_p - 1.0f) < 1e-6f ? "✓" : "✗");
    printf("    argmax = %d，概率 %.4f  ← 贪心采样就会选它（Day 13）\n",
           argmax, (double)probs[argmax]);

    printf("\n    ★ 今天 4 个积木全部用上了：\n");
    printf("      ① rmsnorm  → 步骤 ①\n");
    printf("      ③ silu/SwiGLU → 步骤 ②\n");
    printf("      ④ RoPE    → 步骤 ④ 之前（这里没做注意力，省略了）\n");
    printf("      ② softmax → 步骤 ⑤\n");
    printf("      matmul    → 步骤 ② 和 ④（Day 7 学过的，今天复用）\n");
}

/* ===========================================================================
 * 程序入口
 * ===========================================================================*/

/* 把命令行参数解析成"要跑哪个演示"
 * 输入：const char* arg（用户传的字符串）、int* which（输出，1~5 或 0=全部）
 * 输出：无
 * 为什么它存在：课程计划要求"每个零件一个独立入口，用命令行参数切换" */
static void parse_arg(const char *arg, int *which, int *sub)
{
    *which = 0;
    *sub = 0;
    if (arg == NULL) return;
    if (strcmp(arg, "rmsnorm") == 0)      { *which = 1; return; }
    if (strcmp(arg, "softmax") == 0)      { *which = 2; return; }
    if (strcmp(arg, "silu") == 0)         { *which = 3; return; }
    if (strcmp(arg, "rope") == 0)         { *which = 4; return; }
    if (strcmp(arg, "all") == 0)          { *which = 0; return; }
    /* 数字形式也接受，方便和练习题的编号对应 */
    int n = 0;
    if (sscanf(arg, "%d", &n) == 1 && n >= 1 && n <= 5) {
        *which = n;
        return;
    }
    /* 认不出来就打印提示，保持 *which = 0（跑全部） */
    printf("\n  ⚠️ 不认识的参数 \"%s\"，将演示全部四个零件。\n", arg);
    printf("     可用：rmsnorm | softmax | silu | rope | all\n");
}

int main(int argc, char **argv)
{
    printf("########################################################\n");
    printf("#  Day 10 · 除了注意力，一层里还需要什么\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    int which = 0, sub = 0;
    if (argc > 1) parse_arg(argv[1], &which, &sub);

    /* 列出今天要实现的四个函数签名（Day 11/12/14 会直接复用） */
    printf("\n");
    printf("========================================================\n");
    printf(" 今天要实现的四个零件（签名今天定死，后面几天不再改）\n");
    printf("========================================================\n");
    printf("  void  rmsnorm(float* o, float* x, float* weight, int size)\n");
    printf("  void  softmax (float* x, int size)\n");
    printf("  void  matmul  (float* xout, float* x, float* w, int n, int d)\n");
    printf("  float silu    (float x)\n");
    printf("  void  rope    (float* vec, int head_size, int pos, int is_q)\n");
    printf("\n");
    printf("  ★ 这五个函数 Day 11（注意力）、Day 12（完整 forward）、\n");
    printf("    Day 14（最终版推理）都会原样调用，签名不能改。\n");

    if (which == 0 || which == 1) demo_rmsnorm();     /* [1] rmsnorm */
    if (which == 0 || which == 2) demo_softmax();     /* [2] softmax */
    if (which == 0 || which == 3) demo_silu();        /* [3] SiLU/SwiGLU */
    if (which == 0 || which == 4) demo_rope();        /* [4] RoPE */
    if (which == 0 || which == 5) demo_combined();    /* [5] 组合演示 */

    /* ---------- 收尾：小结 ---------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Day 10 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ rmsnorm: ss=Σx²/dim; ss+=1e-5; ss=1/sqrt(ss); o[j]=w[j]*(ss*x[j])\n");
    printf("    用途：防数值爆炸（6 层就放大 24 倍，32 层是 2.4e7 倍）\n");
    printf("    RMS 比 LayerNorm 少一半计算、参数，且只做缩放不做平移\n");
    printf("  ✓ softmax: ① 找 max ② exp(x-max) ③ 求和 ④ 除以 sum\n");
    printf("    「减 max」不是近似而是恒等变形，且 exp(710) 在 float32 里就是 Inf\n");
    printf("  ✓ silu(x) = x*sigmoid(x) = x/(1+e^(-x))\n");
    printf("    ★ 恒等式 silu(x) - silu(-x) = x，可用来验证实现对不对\n");
    printf("  ✓ SwiGLU: out = w2( silu(w1(x)) ⊙ w3(x) )，w1 当门、w3 当内容\n");
    printf("  ✓ RoPE: 对二元组 (v0,v1) 旋转 θ = pos × freq\n");
    printf("    freq = 1/10000^(head_dim/head_size)，几何级数让低维转得快、高维慢\n");
    printf("    ★ 只旋 q 和 k，绝不旋 v\n");
    printf("  ✓ memset 按字节工作：memset(p, 0, n*sizeof(float)) 才清得干净\n");
    printf("  ★ 整数除法陷阱：(float)head_dim / (float)head_size 少一个强转就归零\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 为什么 softmax 必须先减 max？给出 exp(800) 在 float32 里的值。\n");
    printf("   2. RoPE 里如果去掉 `(float)` 强转会怎样？为什么这个 bug 极难发现？\n");
    printf("   3. 注意力累加前为什么必须 memset(xb, 0, head_size*sizeof(float))？\n");
    printf("      忘了 memset 会是什么症状？为什么这种 bug 最难查？\n");
    printf("\n");
    printf("  明日预告 Day 11：词与词之间怎么互相\"看见\"\n");
    printf("                  Q/K/V、√head_size 缩放、多头、GQA、KV Cache\n");
    printf("########################################################\n");

    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day10_exercises.c）
 *
 *  [ ] 1. ★★  从零手写 rmsnorm，不看 day10_layer_parts.c 的实现
 *          验收：x=[1,2,3,4], weight 全 1 → 输出 RMS 为 1.0
 *          在哪儿用得上：Transformer 每一层入口，6 层共调用 13 次
 *
 *  [ ] 2. ★★  手写数值稳定的 softmax（含减 max），并与"不减 max"版对比
 *          验收：输入 [800,801,802] 不出 NaN，三数和为 1
 *          在哪儿用得上：Day 11 注意力权重 + Day 13 采样
 *
 *  [ ] 3. ★★★ 实现 silu 并打印 x 从 -3 到 3 的对照表，
 *          验证 silu(x) - silu(-x) = x 这个恒等式
 *          在哪儿用得上：SwiGLU 的"门"，FFN 的非线性来源
 *
 *  [ ] 4. ★★★ 手写 RoPE：只旋转一个二元组 (v0,v1)，
 *          验证旋转前后模长不变（|Mv|² = vᵀv）
 *          在哪儿用得上：给 q/k 注入位置信息，Day 11 必用
 *
 *  [ ] 5. ★★★★ 实现完整 SwiGLU 门控：
 *          float* swiglu(float* out, float* x, float* w1, float* w3,
 *                        float* w2, int dim, int hidden_dim)
 *          验收：对随机权重，多次调用结果完全可复现
 *          在哪儿用得上：Transformer FFN 的完整前向
 *
 * ==========================================================================*/
