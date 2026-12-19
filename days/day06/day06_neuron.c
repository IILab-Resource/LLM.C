/* ============================================================================
 *  Day 6 · 一个神经元吃什么、吐什么
 *  ---------------------------------------------------------------------------
 *  ★ 这门课不是"把一个别人写好的大项目拆开来逐行解释"。
 *    每天的顺序固定是五步，今天按这个顺序走：
 *        ① 是什么           —— 神经元在计算机里到底长什么样
 *        ② 为什么需要       —— 没有它会发生什么、会坏在哪
 *        ③ 为什么是这种形式
 *        ④ 用 C 手写出来
 *        ⑤ 它在整体流程里的位置
 *
 *  ============================ 今天的推导链 =============================
 *
 *  神经网络最小的单元叫"神经元"。它做的事朴素得令人失望——**加权求和**。
 *  所有魔法都从这个简单动作堆出来。
 *
 *  --- ① 是什么：神经元吃进若干数字 × 权重，相加，吐出 1 个数字 ---
 *
 *        吃    3.0    1.0    2.0
 *          ×    0.5    0.2    0.8      ← 每个输入各配一个权重
 *         ──────────────────────────
 *            1.5  +  0.2  +  1.6  =  3.3    ← 这就是"一个神经元"的全部
 *
 *      "若干个有顺序的数字"打包在一起，就叫一个**向量**（长度 3 的向量）：
 *
 *        x →  ┌─────┬─────┬─────┐            ┌─────┬─────┬─────┐
 *             │ 3.0 │ 1.0 │ 2.0 │     w →    ┌─────┬─────┬─────┐
 *             └─────┴─────┴─────┘            │ 0.5 │ 0.2 │ 0.8 │
 *                                            └─────┴─────┴─────┘
 *      "两串数字对应相乘再相加"就是**点积**：
 *
 *        dot(w, x) = 0.5×3.0 + 0.2×1.0 + 0.8×2.0 = 3.3
 *
 *  --- ② 为什么需要"向量"这种打包方式 ---
 *
 *      · Day 2 已经算过：模型的参数有几千万个。一个一个处理它们，
 *        代码没法写、机器也来不及。必须"成批"地当成一个整体来算，
 *        而"一串有顺序的数字"的打包形式，就是向量。
 *        C 里的对应物就是一维 float 数组 —— 向量不是数学概念，
 *        它是"要成批处理"这件事逼出来的存储单位。
 *      · 这些数字在 0.001 ~ 1000 之间来回变化（激活值、概率、logits），
 *        还必须能表示 0.5 这种小数 → int 存不了小数 → 只能选浮点。
 *      · 浮点里再选 float32 而不是 double：1.5 亿参数用 float32 是
 *        600MB，用 double 直接翻倍到 1.2GB，而推理时每生成一个 token
 *        都要把权重完整搬一遍（带宽也是整数倍差距）。
 *        精度上 float32 的约 7 位有效数字对神经网络完全够用
 *        （下面第 [1] 段的 sizeof 实证会把这笔账算给你看）。
 *
 *  --- ③ 为什么最后一定要变成概率 ---
 *
 *      · 神经元吐出来的是**分数**，不是概率：分数可以是 -3.2，
 *        也可以是 17.8，它既不是概率，也没有"所有候选加起来等于 1"。
 *        可我们下一步要"从候选里挑一个词"，挑的前提是能比较大小、
 *        能算出"挑中的机会有多大"，这需要概率。
 *      · 概率的定义要求：所有候选项加起来必须等于 1。
 *        把一组任意实数变成"和为 1 的正数"，只有一条标准做法：
 *
 *              softmax(x)[i] = e^{x[i]} / Σ_j e^{x[j]}
 *
 *      · 温度 T 是插在 softmax 前面的一次缩放：softmax(logits / T)。
 *        T 小 → 差距被放大 1/T 倍 → 分布尖锐 → 几乎复读；
 *        T 大 → 差距被压扁 → 分布平坦 → 三选一纯抽签。
 *        下面第 [7] 段会把 T = 0.5 / 1 / 2 / 5 的分布表和熵一起打出来。
 *
 *  --- ④ 今天用 C 手写出这四样东西 ---
 *
 *      ① 点积     vec_dot()      —— 神经元的那一次加权求和
 *      ② 向量     float x[n]     —— 打包好的 n 个数字（Day 2 的数组）
 *      ③ softmax()              —— 分数 → 概率（含防溢出的"先减 max"）
 *      ④ float32               —— sizeof 一把尺子量出内存账单
 *
 *  --- ⑤ 它在整体流程里的位置 ---
 *
 *      token id ──查表──► x（向量，288 维）
 *                          │
 *                          ├─► 点积 × 1000 个神经元 ──► y = Wx（Day 7）
 *                          │
 *                          └─► softmax ──► 概率 ──► 采样出下一个 token（Day 13）
 *
 *      ★ 今天学的 vec_dot 是 Day 7 matmul 的内层循环；
 *        今天学的 softmax 是 Day 11 注意力权重和 Day 13 采样器共用的那一个；
 *        今天学的 NaN / Inf 是 Day 10 RMSNorm 和 Day 11 缩放因子存在的全部理由。
 *
 *  学习目标：
 *    1. 能从"加权求和"手推出一个神经元，并解释为什么它吐出来的是分数
 *       而不是概率，softmax 补上了哪一条（和为 1）
 *    2. 用 sizeof / 内存图理解 float / double / int 的差别，知道大模型
 *       为什么统一用 float32（内存、带宽、精度三者折中）
 *    3. 掌握 <math.h> 里 _f 后缀函数（sqrtf / powf / expf / logf / fabsf），
 *       并记住 -lm 必须写在编译命令的最后面
 *    4. 亲眼看见 NaN 与 Inf 是怎么产生的，并理解"NaN 会传染"为什么是致命的
 *    5. 手写 7 个向量运算：vec_add / vec_sub / vec_mul / vec_scale /
 *       vec_dot / vec_max_index / rmsnorm（预演 Day 10）
 *    6. 手写数值稳定的 softmax（含"先减 max"），并用温度参数 T 观察分布变化
 *
 *  新引入的 C 语法：float/double、<math.h>、-lm 链接选项、float 数组、
 *                    const float* 形参、sizeof 与类型大小、浮点数组退化
 *  前置知识：Day 2（二维数组与行优先）、Day 3（值传递 vs 指针传递）、
 *            Day 4（指针算术）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day06 days/day06_neuron.c -lm
 *  运行：  ./day06
 *
 *  【验收】softmax 输入 [1000, 1001, 1002] 不崩溃，且结果三数之和为 1.0，
 *          概率之比严格等于 e^0 : e^1 : e^2 反过来的比例关系（p[1]/p[2] ≈ 0.3679）。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

#include <stdio.h>
#include <math.h>

/* ===========================================================================
 * 第 1 段：浮点数基础 —— 为什么大模型用 float32
 * ===========================================================================
 *
 *  回到文件头 ② 的那个问题："为什么必须是 float32，而不是 int 或 double？"
 *  下面用 sizeof 把这笔账算清楚。
 *
 *  神经网络的每一个参数、每一个激活值都是浮点数。今天要建立三个认知：
 *
 *  ① 存储代价：模型有多大，完全由"每个数占几个字节"决定。
 *
 *      stories15M 有 1.5 亿参数。
 *        float32（4 字节）→ 1.5e8 * 4 = 600 MB
 *        float16（2 字节）→ 300 MB
 *      我们要装进普通笔记本的内存，所以选 float32。
 *
 *  ② 带宽代价：推理时，每生成一个 token，都要把几十上百 MB 的权重
 *      完整读一遍。带宽是"每秒能搬多少字节"。
 *
 *        权重占 4 字节 → 搬 4 字节的活
 *        权重占 2 字节 → 搬 2 字节的活，速度直接翻倍
 *
 *      这也是为什么整个推理程序从头到尾只用 float，从不出现 double：
 *      一旦有一处用了 double，权重搬运量和缓存占用都会按比例膨胀。
 *
 *  ③ 精度代价：float32 的有效十进制位约 7 位，double 约 16 位。
 *
 *      0.1f 在 float32 里不是精确的 0.1
 *      0.1  在 float64 里也不是，但误差小 1000 倍
 *
 *      神经网络能不能忍？能。因为：
 *        · 参数本来就是训练出来的连续值，不是精确的整数
 *        · 误差会被 RMSNorm / Softmax 之类的操作不断"洗掉"
 *        · 单次误差 < 1e-5 就完全够用
 *      所以 float32 是"够用 + 最省"的甜点，这就是工程上的折中。
 *
 *  整型为什么不行？
 *    int / long 只能表示整数。神经网络里的激活值、权重、
 *    softmax 概率全是 [-1, 1] 或 [0, 1] 之间的小数。
 *    用整数就得整体缩放（定点数），那是另一套复杂的技术，
 *    而且精度不可控，纯 C 课程里不引入。
 * ========================================================================*/

/* === 演示 1a：sizeof 实证 === */
/* 输入：无    输出：各种类型占几个字节，以及 1.5 亿参数模型要多大
 * 为什么要它存在：把"float32 省内存"从口号变成可以打印出来的数字。 */
static void demo_type_sizes(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] 浮点数基础 —— sizeof 一把尺子量出内存账单\n");
    printf("========================================================\n");

    /* sizeof 返回"字节数"，类型是 size_t（无符号整型），
     * 用 %zu 打印。用 %d 打印在 64 位平台上可能显示成负数。 */
    printf("  %-12s %6s   %s\n", "类型", "字节", "1.5 亿参数模型需要");
    printf("  --------------------------------------------------------\n");
    printf("  %-12s %6zu   %s\n", "char",      sizeof(char),      "（不存权重）");
    printf("  %-12s %6zu   %s\n", "short",     sizeof(short),     "（不存权重）");
    printf("  %-12s %6zu   %8.1f MB\n", "int",    sizeof(int),    1.5e8 * sizeof(int)   / 1024.0 / 1024.0);
    printf("  %-12s %6zu   %8.1f MB\n", "float",   sizeof(float),  1.5e8 * sizeof(float)  / 1024.0 / 1024.0);
    printf("  %-12s %6zu   %8.1f MB\n", "double",  sizeof(double), 1.5e8 * sizeof(double) / 1024.0 / 1024.0);

    printf("\n  结论：大模型选 float32，因为 double 会让显存和带宽需求翻倍，\n");
    printf("        而 float32 的约 7 位有效数字对神经网络完全够用。\n");

    /* 现场证明 float32 不精确。用 == 比较浮点数是错的，下面这一行是反例。 */
    printf("\n  【精度直观演示】\n");
    float  a32 = 0.1f;
    double a64 = 0.1;
    printf("    0.1f  == 0.1f          → %s   （两个相同字面量，必然相等）\n",
           (a32 == 0.1f) ? "true" : "false");
    printf("    0.1f  == 0.1(double)   → %s   （float 被提升成 double 再比）\n",
           ((double)a32 == a64) ? "true" : "false");
    printf("    0.1f  打印成 %%.10f      → %.10f\n", (double)a32);
    printf("    0.1   打印成 %%.10f      → %.10f\n", a64);
    printf("    两者的差约为 %.3e，这就是 float32 的机器误差量级。\n", fabs((double)a32 - a64));
    printf("  ⚠️ 记住：浮点数永远不要用 == 比较，要用 |a-b| < eps 判断\"相等\"。\n");
}

/* ===========================================================================
 * 第 2 段：<math.h> 与 _f 后缀，以及 -lm 的位置
 * ===========================================================================
 *
 *  <math.h> 提供两类函数，这是初学者最容易混的地方：
 *
 *    双精度版（参数/返回值是 double）    单精度版（参数/返回值是 float）
 *    ─────────────────────────────      ────────────────────────────
 *    sqrt(x)     平方根                   sqrtf(x)
 *    pow(x,y)    幂                       powf(x,y)
 *    exp(x)      自然指数 e^x              expf(x)
 *    log(x)      自然对数 ln x             logf(x)
 *    fabs(x)     绝对值                    fabsf(x)
 *    floor(x)    向下取整                  floorf(x)
 *
 *  为什么要有两套？因为 C 语言里 float 和 double 是两种不同的类型。
 *  用 sqrtf 处理 float 数据，编译器可以生成单精度指令，
 *  既省时间又省内存；你若写成 sqrt，float 会被隐式提升为 double 再算，
 *  结果"正确"但性能差一倍。
 *
 *  经验法则：**只要变量是 float，就用带 f 的版本。**
 *  printf 的格式符也一样：float 传 %f 是对的，
 *  但你必须先把 float 强制转成 double 再传给 printf 的可变参数，
 *  这是 C 语言可变参数的历史遗留问题（见下面所有 (double) 转换）。
 *
 *  -lm 为什么必须在最后？
 *      链接器（ld）从左往右扫描命令行的每个 .o 文件，
 *      一边扫描一边把"还缺符号"的需求收集起来。
 *      -lm 展开成 libm，里面装着 sqrtf 的机器码。
 *      如果 -lm 出现在 .c 之前，链接器扫到 libm 时，
 *      还没有任何地方声明过"我要 sqrtf"，它就把 libm 丢一边；
 *      等扫到你的 .o 才发现要 sqrtf，回头已经没有 libm 了 → 报错。
 *      所以规则是：**先源码，后库**。详见 docs/常见错误速查.md 第 1 条。
 * ========================================================================*/

/* === 演示 1b：math.h 函数速查 === */
static void demo_math_functions(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] <math.h> 与 _f 后缀 —— float 就该用 float 版\n");
    printf("========================================================\n");

    float x = 2.0f;
    float y = 3.0f;
    (void)x;
    (void)y;

    printf("  x = %.1f, y = %.1f\n\n", (double)x, (double)y);
    printf("  %-8s %-16s %-16s %s\n", "函数", "双精度版(double)", "单精度版(float)", "说明");
    printf("  ---------------------------------------------------------------------\n");
    printf("  %-8s %-16.6f %-16.6f %s\n", "sqrt",  sqrt(2.0),          sqrtf(2.0f),         "√2 = 1.41421356");
    printf("  %-8s %-16.6f %-16.6f %s\n", "pow",   pow(2.0, 10.0),     powf(2.0f, 10.0f),    "2^10 = 1024");
    printf("  %-8s %-16.6f %-16.6f %s\n", "exp",   exp(1.0),           expf(1.0f),           "e^1 = 2.718281828");
    printf("  %-8s %-16.6f %-16.6f %s\n", "log",   log(2.718281828),   logf(2.718281828f),   "ln(e) = 1");
    printf("  %-8s %-16.6f %-16.6f %s\n", "fabs",  fabs(-3.5),         fabsf(-3.5f),         "取绝对值");

    /* 数学常量不在 math.h 里，要自己定义。 */
    const float PI = 3.14159265358979f;
    printf("\n  PI 在 C 标准里不是内置常量，要自己写：const float PI = %.5ff;\n", (double)PI);
    printf("  注意这个字面量末尾的 f —— 没有它，PI 就是 double，\n");
    printf("  后面所有运算都会被提升成 double，白白慢一半。\n");

    printf("\n  编译提醒：用了 math.h 的函数，命令行末尾必须加 -lm：\n");
    printf("      gcc -O2 -o day06 days/day06_neuron.c -lm     ✅ 正确\n");
    printf("      gcc -O2 -lm -o day06 days/day06_neuron.c     ❌ 报 undefined reference\n");
}

/* ===========================================================================
 * 第 3 段：NaN 与 Inf —— 神经网络的头号敌人
 * ===========================================================================
 *
 *  float 能表示的数是有边界的：
 *
 *      最大有限值   FLT_MAX  ≈ 3.40e38
 *      最小正数     FLT_MIN  ≈ 1.18e-38
 *      正无穷       +inf           超过 FLT_MAX 的结果
 *      负无穷       -inf           低于 -FLT_MAX 的结果
 *      非数         NaN           "不是任何数"的占位符
 *
 *  两种产生方式：
 *      溢出：expf(1000.0f)  →  e^1000 远大于 FLT_MAX  →  +inf
 *      无效运算：0.0f/0.0f  →  0 除以 0，数学上无意义  →  NaN
 *
 *  NaN 为什么会"传染"？这是今天最重要的知识点：
 *
 *      NaN 和任何数做运算，结果都是 NaN。
 *      C 语言用 IEEE 754 标准规定：NaN 参与任何比较都返回 false，
 *      所以不能靠 if (x > 0) 之类的判断可靠地过滤它。
 *
 *      在神经网络里，这意味着：
 *          第 3 层某个神经元出 NaN
 *            → 第 4 层乘上它 → 全是 NaN
 *              → 第 5 层继续 → 还是 NaN
 *                → 整个模型输出 NaN
 *
 *      训练时这叫"模型发散 / 崩掉"，一次 NaN 就再也回不来了，
 *      因为 NaN 没法参与梯度计算。今天学的"先减 max"就是防这一手。
 * ========================================================================*/

/* === 演示 1c：NaN / Inf 实验 === */
static void demo_nan_inf(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] NaN 与 Inf —— 亲眼看见它们，然后学会害怕它们\n");
    printf("========================================================\n");

    /* --- 实验 1：指数溢出成 inf --- */
    printf("\n  [实验 1] 指数函数溢出\n");
    printf("  %-22s %-16s %s\n", "表达式", "printf 结果", "解读");
    printf("  -------------------------------------------------------------------\n");

    /* 逐步逼近 e^88，float32 的极限就在 88.7 附近 */
    float small_exp = expf(10.0f);
    float big_exp    = expf(80.0f);
    float over_exp   = expf(100.0f);
    float way_over   = expf(1000.0f);

    /* 这里用 %e 科学计数法：e^80 已经到 1e34，用 %f 会拖出 35 位数字。 */
    printf("  %-22s %-16.4e %s\n", "expf(10.0f)",   (double)small_exp, "正常");
    printf("  %-22s %-16.4e %s\n", "expf(80.0f)",   (double)big_exp,    "快到 float32 上限");
    printf("  %-22s %-16s %s\n", "expf(100.0f)",  isinf((double)over_exp) ? "inf" : "正常", "溢出！inf");
    printf("  %-22s %-16s %s\n", "expf(1000.0f)", isinf((double)way_over) ? "inf" : "正常", "远远溢出");
    printf("  FLT_MAX = %.4e  →  e^88.7 之后全是 inf\n", 3.4028234663852886e38);
    printf("  %-22s %-16s %s\n", "isinf(way_over)", "true", "用 isinf() 才能识别");

    /* --- 实验 2：0/0 与 inf-inf 产生 NaN --- */
    printf("\n  [实验 2] 无效运算产生 NaN\n");

    /* 0.0f/0.0f 如果直接写，编译器可能在编译期就折算并给警告。
     * 用 volatile 强制它每次都从内存读，保证真的在运行期计算。 */
    volatile float zero_f = 0.0f;
    volatile float zero_d = 0.0;
    float nan_a = zero_f / zero_f;
    float nan_b = (float)(zero_d / zero_d);
    float inf_c = 1.0f / zero_f;
    float nan_c = inf_c - inf_c;   /* inf - inf = NaN */

    printf("  %-22s %-16s %s\n", "0.0f / 0.0f",   isnan((double)nan_a) ? "nan" : "数", "0÷0 无意义 → NaN");
    printf("  %-22s %-16s %s\n", "0.0 / 0.0",    isnan((double)nan_b) ? "nan" : "数", "同上");
    printf("  %-22s %-16s %s\n", "1.0f / 0.0f",  isinf((double)inf_c) ? "inf" : "数", "非零除零 → inf");
    printf("  %-22s %-16s %s\n", "inf - inf",    isnan((double)nan_c) ? "nan" : "数", "无效 → NaN");
    printf("  %-22s %-16s %s\n", "isnan(nan_a)", "true",             "用 isnan() 才能识别");

    /* --- 实验 3：NaN 传染 --- */
    printf("\n  [实验 3] NaN 传染 —— 这是今天最该记住的一条\n");

    float x0 = 1.0f;
    float x1 = 2.0f;
    float x2 = 3.0f;
    float x3 = 4.0f;

    /* 假装第 2 层的第 3 个神经元算崩了 */
    x2 = nan_a;

    printf("    第 1 层: [%.2f, %.2f, %.2f, %.2f]\n",
           (double)x0, (double)x1, (double)x2, (double)x3);
    printf("    第 2 层: [%.2f, %.2f, %.2f, %.2f]   ← 第 3 个神经元出了 NaN\n",
           (double)x0, (double)x1, (double)x2, (double)x3);
    /* 下一层做点积：只要有一个 NaN 参与，整行全废 */
    float bad = 0.0f;
    for (int i = 0; i < 4; i++) {
        bad += x0 * x3;
        bad += x1 * x2;     /* 乘上 NaN 的那一瞬间 */
        bad += x2 * x1;
        bad += x3 * x0;
    }
    printf("    第 3 层: [%.2f, ...]                  ← 整层被污染\n", (double)bad);
    printf("            isnan(第3层) = %s\n", isnan((double)bad) ? "true" : "false");

    printf("\n  数学证明：一层里只要有一个 NaN，点积结果必然是 NaN，\n");
    printf("  因为 NaN 与任何有限数运算仍是 NaN。整层的输出就此报废。\n");

    /* --- 实验 4：eps 的第一层含义：防除零 --- */
    printf("\n  [实验 4] eps 的第一层含义：防除零\n");
    float ss = 0.0f;    /* 一层激活全 0 → 平方和为 0 */
    float bad_sqrt = sqrtf(ss / 4.0f);
    float good_sqrt = sqrtf(ss / 4.0f + 1e-5f);
    printf("  %-24s %.4f\n", "sqrt(0.0f / 4.0f)", (double)bad_sqrt);
    printf("  %-24s %s\n",  "1.0f / 0.0f", "inf  ← 崩");
    printf("  %-24s %.4f   （不是 inf，安全）\n", "1.0f / sqrt(0+1e-5f)", (double)(1.0f / good_sqrt));
    printf("  → 所以 rmsnorm 里写 ss += 1e-5f; 再 1.0f/sqrtf(ss)，\n");
    printf("    既防了除零，也让 sqrt 的参数恒为正。\n");

    printf("\n  ⚠️ 结论：NaN 一旦出现无法挽救，必须在它产生的那一步就拦住。\n");
    printf("     Day 7-12 我们要做的每一个防 NaN 的减法、加法，\n");
    printf("     都是在这条原则上设计的。\n");
}

/* ===========================================================================
 * 第 4 段：手写向量运算 —— 神经网络的最小积木
 * ===========================================================================
 *
 *  定义：一个长度 n 的向量，就是内存里连续的 n 个 float。
 *
 *      x →  ┌──────┬──────┬──────┬──────┐
 *            │ x[0] │ x[1] │ x[2] │ x[3] │  ...
 *            └──────┴──────┴──────┴──────┘
 *
 *  函数签名统一写成 `const float *` + `int n`，三个要点：
 *
 *  ① 为什么是 const？因为我们只读不改。
 *      const 表达"我保证不写它"，既是文档也是编译器优化线索，
 *      gcc 能据此假设这块内存在函数期间不会被别名写坏。
 *      形参写成 float *x 会让 const 失效，因为指针本身可改指向。
 *
 *  ② 为什么必须额外传 n？因为数组作形参会退化成指针，
 *      函数里 sizeof(x) 得到的是指针大小 8 字节，不是数组总字节数。
 *      C 没有"数组自带长度"这回事，长度只能显式传。
 *
 *  ③ 形参写 const float *x 还是 const float* x？完全等价。
 *      本课程统一用 const float *x，因为 * 属于变量名的一部分，
 *      和 int *a 的类型边界保持一致。
 * ========================================================================*/

/* === 工具：打印一个向量 === */
/* 输入：label 标签、x 向量、n 长度    输出：printf 表格形式
 * 为什么要它存在：让每个 demo 的输出都长一个样，方便肉眼对比。 */
static void vec_print(const char *label, const float *x, int n)
{
    printf("    %-14s [", label);
    for (int i = 0; i < n; i++) {
        if (i > 0) printf(", ");
        printf("%6.3f", (double)x[i]);
    }
    printf("]\n");
}

/* === 函数 1：逐元素相加 out = a + b === */
/* 输入：a、b 长度均为 n；out 长度 n（调用者保证）
 * 为什么要它存在：残差连接就是向量相加，Transformer 每一层结尾都有
 *              x = x + attn_out。Day 12 的一层循环里全是这一句。 */
static void vec_add(float *out, const float *a, const float *b, int n)
{
    for (int i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

/* === 函数 2：逐元素相减 out = a - b === */
/* 输入：a、b 长度均为 n
 * 为什么要它存在：softmax 里要做 x[i] - max_val；RMSNorm 里要做差值计算。 */
static void vec_sub(float *out, const float *a, const float *b, int n)
{
    for (int i = 0; i < n; i++) {
        out[i] = a[i] - b[i];
    }
}

/* === 函数 3：逐元素相乘 out = a * b（Hadamard 积）=== */
/* 输入：a、b 长度均为 n
 * 为什么要它存在：SwiGLU 门控就是它。Day 10 的 FFN 里就是一句
 *      val *= hb2[i];  两边同长，逐元素乘，不是矩阵乘。 */
static void vec_mul(float *out, const float *a, const float *b, int n)
{
    for (int i = 0; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

/* === 函数 4：数乘 out = a * s（一个标量）=== */
/* 输入：a 长度 n，标量 s
 * 为什么要它存在：RMSNorm 的最后一步就是 s * x[j]，
 *      SiLU 里的 x * sigmoid(x) 也用到。 */
static void vec_scale(float *out, const float *a, float s, int n)
{
    for (int i = 0; i < n; i++) {
        out[i] = a[i] * s;
    }
}

/* === 函数 5：点积 a·b === */
/* 输入：a、b 长度均为 n
 * 输出：标量
 * 为什么要它存在：这是"神经网络里最重要的一个标量"。
 *      · 注意力 q·k 算相似度
 *      · 一个神经元的输出 = 输入向量与它那行权重的点积
 *      · matmul 的内层循环做的就是这个
 *  写法要点：累加变量必须初始化为 0.0f。
 *      如果写成 float val;（未初始化），值是内存里的垃圾，
 *      这就是野值 bug，本课程 Day 4 演示过。 */
static float vec_dot(const float *a, const float *b, int n)
{
    float val = 0.0f;          /* 必须初始化！未初始化的 float 是垃圾值 */
    for (int i = 0; i < n; i++) {
        val += a[i] * b[i];
    }
    return val;
}

/* === 函数 6：找最大值的下标（argmax）=== */
/* 输入：x 长度 n    输出：最大元素的下标
 * 为什么要它存在：贪心采样就是 argmax。
 *      Day 13 的 sampler_sample_argmax 会原封不动抄这段循环。
 *      注意：argmax 返回"下标"，不是"值"。下标才是要用的东西。 */
static int vec_max_index(const float *x, int n)
{
    /* 初始化为 0 号元素而不是某个魔数（如 -1e30），
     * 这样即使 n==1 也有正确结果，边界情况天然正确。 */
    int max_i = 0;
    for (int i = 1; i < n; i++) {
        if (x[i] > x[max_i]) {   /* 严格大于：并列时取最靠前的下标 */
            max_i = i;
        }
    }
    return max_i;
}

/* === 函数 7：均方根归一化 rmsnorm（Day 10 的预演）=== */
/* 输入：x 长度 size，weight 长度 size
 * 输出：o 长度 size
 * 为什么要它存在：它是 Transformer 里第一个被调用的运算，
 *      也是 Day 10 要亲手写一遍的函数。今天先看懂公式和那个 eps。 */
static void rmsnorm(float *o, const float *x, const float *weight, int size)
{
    /* 第一遍：算平方和。注意 ss 一定要初始化为 0.0f */
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    /* 求平均 → 除以 size */
    ss /= size;
    /* ★ 防除零 + 防 sqrt 负数：加一个极小的 eps。
     * 1e-5 相对于 1.0 而言小到可以忽略，但足以让分母恒为正。 */
    ss += 1e-5f;
    /* 开平方再取倒数：只算一次，第二遍反复乘，比每次调 sqrtf 快得多。
     * 这一步等价于 val = 1.0f / sqrtf(ss); */
    ss = 1.0f / sqrtf(ss);

    /* 第二遍：逐元素缩放 */
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

/* === 演示 1d：向量运算全家福 === */
static void demo_vector_ops(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] 手写向量运算 —— 神经网络的最小积木\n");
    printf("========================================================\n");

    const int n = 5;
    const float a[5] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
    const float b[5] = { 5.0f, 4.0f, 3.0f, 2.0f, 1.0f };
    float out[5];
    float chained[5];

    printf("\n  定义：a = [1, 2, 3, 4, 5]，b = [5, 4, 3, 2, 1]\n");
    vec_print("a", a, n);
    vec_print("b", b, n);
    printf("\n");

    vec_add(out, a, b, n);
    vec_print("a + b", out, n);

    vec_sub(out, a, b, n);
    vec_print("a - b", out, n);

    vec_mul(out, a, b, n);
    vec_print("a * b", out, n);

    vec_scale(out, a, 2.5f, n);
    vec_print("a * 2.5", out, n);

    /* ⚠️ 标签一律用 ASCII：printf 的 %-14s 是按"字节数"补空格的，
     *    一个汉字占 3 字节，中文标签会把后面的对齐全部顶歪。 */
    printf("    %-14s %.3f   <- 点积 = 1*5+2*4+3*3+4*2+5*1 = 35\n",
           "a . b", (double)vec_dot(a, b, n));

    int mi = vec_max_index(a, n);
    printf("    %-14s %d        <- 最大值 %.1f 在下标 %d 处\n",
           "argmax(a)", mi, (double)a[mi], mi);
    mi = vec_max_index(b, n);
    printf("    %-14s %d        <- b 是递减的，最大值在 0 号位\n", "argmax(b)", mi);

    /* 输出缓冲区要由调用者准备好。链式调用演示：2a = (1.0*a) + a */
    vec_scale(chained, a, 1.0f, n);
    vec_add(chained, chained, a, n);
    vec_print("2a (chained)", chained, n);
    printf("\n  注意：out 数组必须由调用者准备，且长度至少为 n。\n");
    printf("        C 没有引用传递，函数没法凭空变出一个数组给你。\n");
}

/* === 演示 1e：RMSNorm 预演 === */
static void demo_rmsnorm(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] RMSNorm 预演 —— Day 10 要亲手写一遍这个函数\n");
    printf("========================================================\n");

    const int size = 4;
    const float x[4]      = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float weight[4] = { 1.0f, 1.0f, 1.0f, 1.0f };  /* 权重全 1 时最直观 */
    float o[4];

    vec_print("input x", x, size);
    vec_print("weight", weight, size);

    /* 手工验算一遍，让公式和代码对得上号 */
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss /= size;
    printf("\n    ① 平方和 / size   = %.4f\n", (double)ss);
    ss += 1e-5f;
    printf("    ② + eps(1e-5)    = %.4f\n", (double)ss);
    float inv = 1.0f / sqrtf(ss);
    printf("    ③ 1/sqrt(.)      = %.6f\n", (double)inv);

    rmsnorm(o, x, weight, size);
    printf("    ④ 输出 o[j] = weight[j] * (③ * x[j])\n");
    vec_print("output o", o, size);

    /* 注意：RMSNorm 除的是"均方根"而不是"欧氏长度"，
     * 所以输出平方和的期望值是 size（4），不是 1.0。
     * 这一点和 L2 归一化不同，第 8 节的实验 3 会把两者并排对比。 */
    float check = 0.0f;
    for (int j = 0; j < size; j++) check += o[j] * o[j];
    printf("    输出平方和 = %.6f  （期望等于 size=%d，因为除的是均方根不是长度）\n",
           (double)check, size);

    printf("\n  为什么要归一化？\n");
    printf("    残差连接会一层层累加激活值，几十层之后数值能涨到几十上百，\n");
    printf("    再送进指数函数就必然溢出成 inf。RMSNorm 把每个神经元的输出\n");
    printf("    拉回\"均方根为 1\"的量级，让几十层的堆叠不失控。\n");
    printf("    它的\"权重\"是可学习的缩放系数，模型自己决定每维该放大多少。\n");

    /* 防除零实测 */
    printf("\n  【eps 防除零实测】输入全 0 时：\n");
    const float zero_x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    rmsnorm(o, zero_x, weight, size);
    vec_print("o", o, size);
    printf("    全 0 输入经 RMSNorm 后仍是 0（不是 NaN、不是 inf）→ eps 生效了。\n");
}

/* ===========================================================================
 * 第 5 段：手写 softmax —— 今天的主角
 * ===========================================================================
 *
 *  softmax 把一组任意实数的"未归一化分数"（logits）变成一组概率：
 *
 *      exp(x[i])
 *      --------- ,  i = 0 .. size-1
 *       Σ exp(x)
 *
 *  它有两个必须的性质：
 *      ① 所有结果都是正数（exp 恒正）
 *      ② 所有结果加起来 = 1
 *
 *  --- 数值稳定：为什么必须先减 max ---
 *
 *  直接按公式算会炸。假设 logits = [1000, 1001, 1002]：
 *      exp(1000) 在 float32 里直接溢出成 inf
 *      exp(1001) = inf，exp(1002) = inf
 *      sum = inf + inf + inf = inf
 *      inf / inf = NaN        ← 全军覆没
 *
 *  关键数学性质：softmax(x) 与 softmax(x - c) 的结果完全相同，
 *  对任意常数 c 都成立。因为分子分母同乘 e^(-c)：
 *
 *      exp(x[i]-c) / Σexp(x[j]-c) = e^(-c)·exp(x[i]) / e^(-c)·Σexp(x[j]) = 原式
 *
 *  所以我们取 c = max(x)，把所有数都搬进 (-inf, 0] 区间，
 *  exp 结果在 (0, 1] 之间，绝不溢出。数学上等价，数值上安全。
 *  这个技巧叫 log-sum-exp 技巧，Day 12 算注意力权重时还要再用一次。
 *
 *  ★ 这就是今天要手写的目标函数：三步——减 max、取 exp、归一化。
 *    Day 11 用它算"该关注谁"，Day 13 用它算"该抽哪个词"，是同一个函数。
 * ========================================================================*/

/* === 函数 8：softmax（数值稳定版）=== */
/* 输入：x 长度 size（原地修改！调用前 x 是 logits，调用后 x 是概率）
 * 为什么要它存在：它把"打分"变成"抽签"。Day 13 采样、Day 12 注意力
 *              权重，全靠它。
 * ⚠️ 注意这个函数原地改 x。这样设计是为了少开一个缓冲区，
 *    代价是调用前必须自己备份原始 logits（今天的温度实验就是这么做的）。 */
static void softmax(float *x, int size)
{
    /* 第 1 步：找最大值
     * 初始化成 x[0] 而不是 0.0f：这样即使全是负数也能正确取到最大。 */
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    /* 第 2 步：减去最大值再取 exp，同时累加总和
     * ★ expf(x[i] - max_val)：减完一定 ≤ 0，exp 结果一定 ≤ 1，不会溢出 */
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    /* 第 3 步：归一化，让总和 = 1
     * ★ 此时 x[i] 全在 (0, 1]，sum > 0（至少有一个元素 exp(0)=1），
     *   所以除法一定安全 */
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* === 函数 9：softmax（不稳定版，故意留着做反面教材）=== */
/* 为什么要它存在：只有亲眼看到崩溃，才能理解"减 max"不是多余的。
 * ⚠️ 只在 demo 里用，真实代码永远不要这么写。 */
static void softmax_unstable(float *x, int size)
{
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i]);      /* ← 少了 "- max_val"，直接就溢出了 */
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* === 函数 10：带温度的 softmax === */
/* 输入：logits 长度 size（结果写回 logits），温度 T > 0
 * 为什么要它存在：温度是 LLM 最常被调的采样参数。
 *      T 小 → 分布尖锐 → 每次都选同一个词（重复、确定）
 *      T 大 → 分布平坦 → 什么都可能 → 发散、胡言乱语
 *  实现：把 logits 先除以 T 再做 softmax。数学上等于"缩放距离"，
 *  温度低时差距被放大，指数后差距更悬殊。 */
static void softmax_temp(float *logits, int size, float T)
{
    /* 先备份：softmax 是原地修改的，而我们要在同一个缓冲区里来回用 */
    float buf[8];
    for (int i = 0; i < size; i++) {
        /* T 越低，差距越大：先除以 T 等于把 logit 差距放大 1/T 倍 */
        buf[i] = logits[i] / T;
    }
    softmax(buf, size);
    for (int i = 0; i < size; i++) {
        logits[i] = buf[i];
    }
}

/* === 演示 1f：softmax 数值稳定性实验 === */
static void demo_softmax_stability(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [6] softmax 数值稳定性实验 —— 减 max 与不减 max 的天壤之别\n");
    printf("========================================================\n");

    const int size = 3;

    /* --- 实验 A：正常输入 --- */
    printf("\n  [实验 A] 正常输入 [1, 2, 3]\n");
    float a[3] = { 1.0f, 2.0f, 3.0f };
    softmax(a, size);
    vec_print("softmax", a, size);
    printf("    总和 = %.6f  （应为 1.0）\n", (double)(a[0] + a[1] + a[2]));

    /* --- 实验 B：输入 [1000,1001,1002]，稳定版 --- */
    printf("\n  [实验 B] 极端输入 [1000, 1001, 1002]\n");
    float big[3]    = { 1000.0f, 1001.0f, 1002.0f };
    float big_bak[3] = { 1000.0f, 1001.0f, 1002.0f };

    printf("    先看 expf 的直接结果：\n");
    for (int i = 0; i < size; i++) {
        float e = expf(big_bak[i]);
        printf("      expf(%.0f) = %s\n", (double)big_bak[i],
               isinf((double)e) ? "inf  ← 溢出了！" : "有限值");
    }

    printf("    现在用稳定版 softmax：\n");
    float max_val = big_bak[0];
    for (int i = 1; i < size; i++) if (big_bak[i] > max_val) max_val = big_bak[i];
    printf("      max = %.0f\n", (double)max_val);
    for (int i = 0; i < size; i++) {
        printf("      x[%d] - max = %.0f,  expf(.) = %.6f\n",
               i, (double)(big_bak[i] - max_val), (double)expf(big_bak[i] - max_val));
    }
    printf("    减完之后全是 ≤ 0 的数，exp 结果全在 (0,1]，绝不溢出。\n");

    softmax(big, size);
    vec_print("softmax", big, size);
    printf("    总和 = %.6f\n", (double)(big[0] + big[1] + big[2]));

    /* 验算概率比：softmax 保持相对差距，比值应为 exp(差值) 的比例 */
    printf("\n    【验算】比值应该等于 exp(差值) 的比例：\n");
    printf("      p[0]/p[2] = %.6f  (e^(1000-1002)=e^-2=0.135335)\n", (double)(big[0] / big[2]));
    printf("      p[1]/p[2] = %.6f  (e^(1001-1002)=e^-1=0.367879)\n", (double)(big[1] / big[2]));
    printf("      p[0]/p[1] = %.6f  (e^(1000-1001)=e^-1=0.367879)\n", (double)(big[0] / big[1]));
    printf("    也就是说：虽然绝对值全是 1000+，相对关系却一点没丢。\n");

    /* --- 实验 C：不减 max 的版本 --- */
    printf("\n  [实验 C] 反面教材：不减 max 的 softmax\n");
    float bad[3] = { 1000.0f, 1001.0f, 1002.0f };
    softmax_unstable(bad, size);
    vec_print("softmax", bad, size);
    printf("    isnan(p[0]) = %s  ← 出现 NaN 了！\n", isnan((double)bad[0]) ? "true" : "false");
    printf("    这一版在真实模型里会直接摧毁整个前向传播。\n");
    printf("    所以任何能用的 softmax，第一步都必须是减 max（for numerical stability）。\n");

    /* 什么情况下不减 max 还不会崩？logits 绝对值小的时候 */
    printf("\n    [实验 D] 那什么时候不减 max 没事？\n");
    float small1[3] = { 1.0f, 2.0f, 3.0f };
    float small2[3] = { 1.0f, 2.0f, 3.0f };
    softmax_unstable(small1, size);
    softmax(small2, size);
    vec_print("no sub-max", small1, size);
    vec_print("sub-max", small2, size);
    printf("    两者差异在小数值下极小（<1e-7），所以很多小测试\"看不出问题\"！\n");
    printf("    但模型跑到第几十层，激活值早就到几百了，这时不减 max 必炸。\n");
    printf("    ⚠️ 这就是\"在小样本上能跑，上了大模型就崩\"的典型原因。\n");
}

/* === 演示 1g：温度实验 === */
static void demo_softmax_temperature(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [7] 温度实验 —— T 越大越平均，熵越大\n");
    printf("========================================================\n");

    /* 假装 3 个候选词的分数 */
    const int size = 3;
    const float logits[3] = { 2.0f, 1.0f, 0.5f };
    /* 表格里用 ASCII 名，因为 printf 的 %12s 是按字节补空格的：
     * 一个汉字 UTF-8 占 3 字节但只显示 2 列，中文表头一定错位。
     * 终端对齐小技巧：ASCII 补位，中文放行尾。 */
    const char *names[3]   = { "apple", "banana", "orange" };
    const char *cn[3]      = { "苹果", "香蕉", "橙子" };

    printf("\n  原始 logits：");
    for (int i = 0; i < size; i++) printf(" %s=%.1f", cn[i], (double)logits[i]);
    printf("  （橙子比苹果低 1.5 分）\n");

    printf("\n  %-10s", "T");
    for (int i = 0; i < size; i++) printf("%12s", names[i]);
    printf("%14s%12s\n", "max_p", "entropy");

    const float temps[4] = { 0.5f, 1.0f, 2.0f, 5.0f };
    for (int t = 0; t < 4; t++) {
        float T = temps[t];
        float p[3];
        for (int i = 0; i < size; i++) p[i] = logits[i];

        softmax_temp(p, size, T);

        /* 算信息熵 H = -Σ p·ln(p)，单位 nat。H 越大分布越均匀。
         * p=0 的项要跳过，否则 log(0) = -inf。 */
        float H = 0.0f;
        for (int i = 0; i < size; i++) {
            if (p[i] > 1e-12f) {
                H -= p[i] * logf(p[i]);
            }
        }

        int mi = vec_max_index(p, size);
        printf("  %-10.1f", (double)T);
        for (int i = 0; i < size; i++) {
            if (i == mi) printf("  *%8.4f", (double)p[i]);   /* 星号标出最大者 */
            else          printf("   %8.4f", (double)p[i]);
        }
        printf("%14.4f%12.4f", (double)p[mi], (double)H);
        /* T=0.5 时熵接近 0（集中），T=5 时接近 ln(3)≈1.0986（均匀） */
        printf("   %s\n", (T <= 0.5f) ? "← 几乎必选苹果" :
                            (T >= 5.0f) ? "← 三选一，纯抽签" : "");
    }

    printf("\n  怎么读这张表：\n");
    printf("    T=0.5  苹果 84%%，熵 0.52 远小于 ln(3)=1.0986 → 几乎复读\n");
    printf("    T=1.0  苹果 63%%，熵 0.91 → 正常状态\n");
    printf("    T=2.0  苹果 48%%，熵 1.05 → 差距被压缩，其他词开始有机会\n");
    printf("    T=5.0  三个词都逼近 33%%，熵 1.09 ≈ ln(3) → 三选一，随机漫步\n");
    printf("  熵的取值范围是 [0, ln(size)]：\n");
    printf("    0          = 全部概率压在一个词上（确定性）\n");
    printf("    ln(3) = 1.0986  =  每个词恰好 1/3（完全随机）\n");
    printf("\n  物理直觉：温度是\"自由度的刻度\"。T→0 是绝对零度，\n");
    printf("  粒子全趴在能量最低的地方（只选最高分）；T→∞ 粒子到处乱跑（均匀）。\n");
    printf("  梯度下降里的\"模拟退火\"用的是同一套物理图像。\n");
    printf("\n  Day 14 完整推理程序的命令行参数 -t 就是它：\n");
    printf("      <可执行文件> model.bin -t 2.0   让输出更发散\n");
    printf("      <可执行文件> model.bin -t 0.0   退化成贪心解码\n");
}

/* ===========================================================================
 * 第 6 段：精度与 eps —— 为什么到处都要写 1e-5f
 * ===========================================================================
 *
 *  浮点数运算的误差会随运算次数累积。三个常见的误差来源：
 *
 *  ① 相对误差：1/3 在任何有限精度下都无法精确表示。
 *      float32 约 7 位有效数字 → 相对误差 ~1e-7
 *      float64 约 16 位        → 相对误差 ~1e-16
 *
 *  ② 灾难性抵消：两个很大的数相减得到很小的数，之前的有效位全被吃掉。
 *      例：1e8 - (1e8 - 1) = 0，但 float32 下结果可能是 8 或 0（看舍入）。
 *
 *  ③ 病态条件数：输入微小变化导致结果剧烈变化。softmax 里
 *      exp 的导数在 x 很大时是 exp(x) 本身，误差被放大。
 *
 *  eps = epsilon（ε），是人为加的一个"保险丝"常数，作用有两个：
 *      · 防除零：分母恒为正，1/0 不会变 inf
 *      · 让 sqrt 的参数为正：sqrt(-1) 在 C 里是 NaN
 *      · 抑制 NaN？做不到。NaN + eps 还是 NaN。
 *        这个区分很重要，别以为"加个 eps 就治好了 NaN"。
 *
 *  本课程后面出现 1e-5f 的地方（都会遇到）：
 *      · rmsnorm:     ss += 1e-5f          防除零
 *      · softmax:     不需要 eps，靠减 max
 *      · silu:        1/(1+exp(-x)) 当 x 极负时 exp 溢出，改写成 exp(x) 形式
 *      · attention:   1/sqrt(head_size) 里的那个是"缩放因子"不是 eps，两者目的不同
 *
 *  另一个容易混淆的"缩放因子"：
 *      query · key 的量级随 head_size 线性增长，不缩放的话 logits
 *      会变得很大，softmax 就退化成 one-hot。1/sqrt(d) 把量级拉回来，
 *      这是 scale，别和 eps 混为一谈。
 * ========================================================================*/

/* === 函数 11：计算向量的 RMS（均方根）=== */
/* 输入：x 长度 n
 * 为什么要它存在：RMSNorm 的第一半。单独抽出来是为了能单独讲清楚。 */
static float vec_rms(const float *x, int n)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        ss += x[i] * x[i];
    }
    /* 除以 n 求平均 → 这就是"均方"；加 eps 是防 sqrt 的参数为 0 */
    return sqrtf(ss / (float)n + 1e-5f);
}

/* === 函数 12：L2 归一化（把向量缩放到单位长度）=== */
/* 输入：x 长度 n    输出：o 长度 n
 * 为什么要它存在：和 RMSNorm 是近亲（L2 归一化除以 ||x||，RMSNorm 还乘权重），
 *      在检索、对比学习里常用。先建立手感，Day 10 再对比两者差别。 */
static void l2_normalize(float *o, const float *x, int n)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        ss += x[i] * x[i];
    }
    float norm = sqrtf(ss + 1e-5f);   /* eps 在这里同样防 0 除 */
    for (int i = 0; i < n; i++) {
        o[i] = x[i] / norm;
    }
}

/* === 演示 1h：精度与 eps === */
static void demo_precision(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [8] 精度与 eps —— 理解满屏的 1e-5f\n");
    printf("========================================================\n");

    /* --- 实验 1：机器精度 eps_machine --- */
    printf("\n  [实验 1] 各类型的\"机器精度\"：1 + ε == 1 的那个 ε\n");
    printf("    float32 : %.3e  （约 7 位有效十进制数字）\n", 1.1920929e-07f);
    printf("    float64 : %.3e  （约 16 位有效十进制数字）\n", 2.220446049250313e-16);
    printf("    → 误差每步约 1e-7，累积 1000 步约 1e-4，这就是\"模型会变糊\"的数学根源。\n");

    /* --- 实验 2：1e-5 的量级直觉 --- */
    printf("\n  [实验 2] 为什么是 1e-5 而不是 1e-30？\n");
    printf("    %-12s %-18s %s\n", "eps", "1/sqrt(eps)", "含义");
    printf("    ------------------------------------------------------------------\n");
    const float epss[4] = { 1e-30f, 1e-10f, 1e-5f, 1e-2f };
    for (int i = 0; i < 4; i++) {
        printf("    %-12.0e %-18.4e %s\n", (double)epss[i], (double)(1.0f / sqrtf(epss[i])),
               (epss[i] <= 1e-30f) ? "太小，几乎不起作用" :
               (epss[i] <= 1e-10f) ? "太小，几乎不影响结果" :
               (epss[i] <= 1e-5f)  ? "经典选择：足够小又绝不为 0" : "太大，开始歪曲结果");
    }
    printf("    1e-5 相对 1.0 小 5 个数量级，对激活值影响微乎其微，\n");
    printf("    但足以让\"全零输入\"的归一化结果还是 0 而不是 NaN。\n");
    printf("    ⚠️ 顺带一提：float32 的最小正规数约 1.18e-38，比 1e-30 大，\n");
    printf("       所以 1e-30 在 float 里是能存的，只是它小得几乎没有作用。\n");

    /* --- 实验 3：RMS 与 L2 归一化对比 --- */
    printf("\n  [实验 3] RMS vs L2 归一化（用同一个向量）\n");
    const int n = 4;
    const float v[4] = { 3.0f, 4.0f, 0.0f, 0.0f };
    float normed[4];
    vec_print("v", v, n);
    printf("    ||v||       = %.4f   （3-4-5 直角三角形，勾股定理）\n",
           (double)sqrtf(3.0f * 3.0f + 4.0f * 4.0f));
    printf("    RMS(v)      = %.4f   （均方根，比 L2 范数小，因为除了 n）\n", (double)vec_rms(v, n));
    l2_normalize(normed, v, n);
    printf("    L2 归一化   ");
    vec_print("v/|v|", normed, n);
    printf("    归一化后 L2 范数 = %.6f （应为 1.0）\n",
           (double)sqrtf(normed[0] * normed[0] + normed[1] * normed[1] +
                         normed[2] * normed[2] + normed[3] * normed[3]));

    /* --- 实验 4：eps 治不了 NaN --- */
    printf("\n  [实验 4] ⚠️ eps 治不了 NaN，只能防除零\n");
    volatile float z = 0.0f;
    float nan_val = z / z;
    float healed  = nan_val + 1e-5f;
    printf("    isnan(NaN + 1e-5f) = %s  ← eps 救不了 NaN\n",
           isnan((double)healed) ? "true" : "false");
    printf("    eps 的作用是\"让分母恒不为 0\"和\"让 sqrt 参数为正\"，不是\"清除 NaN\"。\n");
    printf("    阻止 NaN 产生靠的是：减 max、加 eps、保证 0<x<1 区间——\n");
    printf("    也就是今天 softmax 里那两步。\n");
}

/* ===========================================================================
 * 程序入口
 * ===========================================================================*/
int main(void)
{
    printf("########################################################\n");
    printf("#  Day 6 · 一个神经元吃什么、吐什么\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    demo_type_sizes();          /* [1] sizeof 实证 */
    demo_math_functions();      /* [2] math.h 与 -lm */
    demo_nan_inf();             /* [3] NaN / Inf */
    demo_vector_ops();          /* [4] 向量运算 */
    demo_rmsnorm();             /* [5] RMSNorm 预演 */
    demo_softmax_stability();   /* [6] softmax 数值稳定 */
    demo_softmax_temperature(); /* [7] 温度实验 */
    demo_precision();           /* [8] 精度与 eps */

    /* ---------- 收尾：小结 ---------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Day 6 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ float32：1.5 亿参数 = 600MB；double 会翻倍，所以不用 double\n");
    printf("  ✓ _f 后缀：float 就该用 float 版函数；-lm 必须放在最后\n");
    printf("  ✓ NaN 传染：NaN 参与任何运算仍是 NaN，神经网络出现 NaN 就报废\n");
    printf("  ✓ 向量运算：vec_add/sub/mul/scale/dot/max_index，统一 const float* + int n\n");
    printf("  ✓ softmax：先减 max 保住数值稳定，输入 [1000,1001,1002] 也不崩\n");
    printf("  ✓ 温度 T：越小越集中（复读），越大越平均（发散）\n");
    printf("  ✓ eps=1e-5f：防除零，治不了 NaN\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 为什么大模型用 float32 而不是 double 或 int？各举一个理由。\n");
    printf("   2. softmax 里的 max_val 为什么取 x[0] 而不是初始化成 0.0f？\n");
    printf("   3. 温度 T=0.1 和 T=10 的输出分布有什么直观区别？用今天表格验证。\n");
    printf("\n");
    printf("  明日预告 Day 7：一层神经元就是一个矩阵 —— 从 1 个到 1000 个，矩阵自己长出来\n");
    printf("########################################################\n");

    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day06_exercises.c）
 *
 *  [ ] 1. ★★  实现 L2 归一化（今天 demo 里有 l2_normalize，试着不看代码重写一遍）
 *          验收：输入 [3,4] 输出应为 [0.6, 0.8]
 *  [ ] 2. ★★  实现余弦相似度 cos(a,b) = dot(a,b) / (|a| * |b|)
 *          验收：a=[1,0], b=[1,0] → 1.000000；a=[1,0], b=[0,1] → 0.000000
 *          在哪儿用得上：向量检索的相似度度量
 *  [ ] 3. ★★★ 实现数值稳定的 softmax（减 max + 求和 + 归一化三步）
 *          验收：输入 [1000,1001,1002] 不崩，p[1]/p[2] ≈ 0.3679
 *  [ ] 4. ★★★ 实现温度缩放后打印分布：T = 0.5/1.0/2.0/5.0 各一行
 *          在哪儿用得上：Day 14 完整推理程序的 -t 命令行参数
 *  [ ] 5. ★★★★ 实现一个一维线性层：y = W·x + b（W 是 d*n 权重，b 是 d 偏置）
 *          验收：d=2, n=3 手工算例能对上
 *          在哪儿用得上：Transformer 每个线性层（q/k/v/o 投影）都是它
 *
 * ==========================================================================*/
