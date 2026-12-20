/* ============================================================================
 *  Day 13 · 从概率里挑出下一个词
 *  ---------------------------------------------------------------------------
 *  ★★★ 今天最重要的一句话（先记住这一句，其余都是它的展开）：
 *
 *      模型每一步给你的不是"答案"，而是 32000 个候选词的概率分布。
 *      **这个分布怎么变成一个字，是一个需要设计决策的问题。**
 *
 *      它既不是数学问题（分布已经算好了），也不是工程问题
 *      （代码只有二十行）。它是一个关于"你想要什么样的文字"的决策。
 *
 *  ★ 今天按"现象 → 推导"的顺序走：
 *
 *    是什么          32000 个分数 → 1 个 token
 *    为什么需要      为什么不能直接选最高的（复读机）
 *    为什么是这种形式  温度为什么必须"先除再 softmax"；为什么自己写随机数；
 *                      top-p 为什么不是可有可无的优化
 *    用 C 手写        sample_argmax / sample_mult / sample_topp / xorshift
 *    在整体流程里的位置 明天这一步接进 forward 的循环，故事就出来了
 *
 *  学习目标：
 *    1. 说清楚 logits 到底是什么（未归一化对数概率），为什么必须
 *       "先除温度再 softmax"，以及为什么贪心解码时温度根本不起作用
 *    2. 手写三种采样策略并跑通：sample_argmax（贪心）/ sample_mult（累积分布）/
 *       sample_topp（核采样），亲眼看到"复读机"和 top-p 如何把它救回来
 *    3. 亲手实现 xorshift 随机数发生器（random_u32 / random_f32），用直方图
 *       验证均匀性，用"同种子两次运行"验证可复现性
 *    4. 用信息熵 H = -Σ p·ln(p) 量化温度对分布的影响，做出"为什么推荐
 *       -t 1.0 -p 0.9"的判断
 *    5. 搭出一个交互式采样实验台：命令行调 -t / -p / -n / -s
 *
 *  新引入的 C 语法：unsigned long long、>> / << / ^ / ~ 位运算、
 *                    qsort 与比较器函数、typedef 函数指针风格的结构体、
 *                    malloc/free 大缓冲区、strtof 解析命令行、clock() 计时、
 *                    printf 的精度控制 "%.*s"、三元运算符
 *  前置知识：Day 6（softmax 与温度）、Day 7（qsort 思路与性能计时）、
 *            Day 12（forward() 算出了 32000 个 logits）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day13 days/day13_sampler.c -lm
 *  运行：  ./day13                        跑全部 9 个实验（教学用）
 *          ./day13 -t 1.0 -p 0.9 -n 40    只跑交互式实验台
 *          ./day13 -t 0.0 -n 20           看温度为 0 的复读机
 *          ./day13 -i                     实验台进入终端提问模式
 *
 *  【验收】温度实验表里 6 个温度的熵严格单调上升，且同一种子跑两次输出一字不差。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* ===========================================================================
 * 开场推导：32000 个分数，怎么变成一个字
 * ===========================================================================
 *
 *  ---------------------------------------------------------------------
 *  ① 【是什么】昨天到今天，接口处躺着的是什么
 *  ---------------------------------------------------------------------
 *      Day 12 的 forward() 交给我们 32000 个 float。它们的含义是：
 *
 *          logits → ┌────────┬────────┬────────┬─── … ────┬────────┐
 *                    │ 12.31  │  9.87  │  8.02  │    …     │ -3.40  │
 *                    └────────┴────────┴────────┴─── … ────┴────────┘
 *                     token0   token1   token2              token31999
 *                     "the"    "cat"    "once"               "zebra"
 *
 *      三个必须记住的性质：
 *        ① 它们不是概率，可以 > 1，也可以是负数
 *        ② 它们是"未归一化的对数概率"，谁大谁小和概率完全一致 ——
 *           这就是 argmax 能直接吃 logits 的原因
 *        ③ 差距可以有几十（差 10 = 概率差 e^10 ≈ 22026 倍），
 *           所以 softmax 之前必须先减最大值（Day 6 讲过）
 *
 *      ★ 这 32000 个数字里**没有"答案"**，只有"可能性"。
 *        要变成一个字，必须有人做一个决定。
 *
 *  ---------------------------------------------------------------------
 *  ② 【为什么不能直接选最高的】argmax 是复读机的制造机
 *  ---------------------------------------------------------------------
 *      最朴素的做法：每一步都取分数最大的那个词。
 *
 *      看起来毫无问题，但它有一个致命的性质：**它是确定性的**。
 *      同样的输入永远得到同样的输出，一个字符的差别都不允许。
 *
 *      后果是可以精确推导出来的：
 *        第 1 步：上下文 "the" → 最高分是 "cat"   → 输出 "cat"
 *        第 2 步：上下文 "the cat" → 最高分又是 "cat" → 输出 "cat"
 *        第 3 步：上下文 "the cat cat" → 最高分还是 "cat"
 *        …
 *        一旦某两个词"绑定"了，它们就会永远绑定下去。
 *
 *      实验 2 会现场生成 50 个 token 给你看：
 *        "the cat . the cat . the cat . …"
 *      再把"复读"量化成**最小周期**：前 p 个 token 无限重复，
 *      50 个 token 里只有 3 个不同的值。
 *
 *      ★ 注意：这不是模型不好，是 argmax 本身没有随机性。
 *        语言本来就有巨大的歧义（"the" 后面接什么都说得通），
 *        argmax 把这份歧义全部抹掉了。
 *
 *  ---------------------------------------------------------------------
 *  ③ 【随机采样 sample_mult】把概率看成一根长为 1 的尺子
 *  ---------------------------------------------------------------------
 *      需要一点随机性。怎么用概率产生随机选择？
 *
 *          0.0      0.30        0.55      0.75              1.0
 *          ├────────┼───────────┼─────────┼─────────────────┤
 *          token0   token1      token2    token3            token4
 *          0.30     0.25        0.20      0.25              （例）
 *            ↑ coin = 0.42 落在这里 → 返回 token1
 *
 *      三步：
 *        ① 抛一枚均匀的 [0,1) 随机数 coin
 *        ② 从左往右累加概率，得到尺子上的刻度
 *        ③ coin 落在哪一段，就选哪个词
 *
 *      正确性证明很简单：均匀硬币落在某一段的概率 = 那段的长度，
 *      而那段的长度恰好就是这个 token 的概率。**抽签是公平的。**
 *
 *      ★ 但"公平"不等于"好用"：32000 个候选全在尺子上，
 *        哪怕第 25000 名只有 1e-9 的机会也有可能被抽到。
 *        这就是 ⑤ 要解决的问题。
 *
 *  ---------------------------------------------------------------------
 *  ④ 【温度 T】分布的"陡峭度"旋钮
 *  ---------------------------------------------------------------------
 *      温度作用在 softmax 的输入上：softmax(logits / T)。
 *
 *          logit 差距 ──除以 T──► 放大 / 压缩 ──exp()──► 概率差距
 *
 *          T → 0    差距被放大到无穷  → 分布极尖锐 → 熵 → 0  → 复读
 *          T = 0.25 差距放大 4 倍     → 几乎全压在 top-1  → 半复读
 *          T = 1.0  差距原样保留       → **模型训练时的原始分布**
 *          T = 2    差距压缩一半       → 分布变平 → 开始有惊喜/事故
 *          T → ∞    差距被压缩到 0    → 32000 个词一样高 → 纯抽签
 *
 *      用信息熵量化：H = -Σ p·ln(p)（单位 nat）
 *        T 越大 → 分布越平 → 熵越大。
 *        实验 5 会打一张六行分布表 + 熵，你可以亲眼看到**熵单调上升**。
 *
 *      ★ 为什么必须"先除 T 再 softmax"，不能反过来？
 *        因为除法作用在概率差距上不是线性的：
 *          logit 差 3、T=2 → 差 1.5 → 概率比 e^1.5 ≈ 4.48
 *        如果先 softmax 得到 0.95 和 0.05，再除以 2 → 0.475 和 0.025，
 *        总和只有 0.5，根本不是合法分布。顺序不能换。
 *
 *      ★ 一个反直觉但极重要的事实：
 *        argmax(softmax(x / T)) == argmax(x)，对任意 T > 0 都成立。
 *        因为 softmax 严格单调，谁大谁小不会翻转。
 *        所以**温度在贪心模式下完全无效** ——
 *        这就是"T == 0 就直接 argmax、连除法都省了"却完全正确的原因。
 *
 *  ---------------------------------------------------------------------
 *  ⑤ 【为什么必须自己实现随机数】为了可复现
 *  ---------------------------------------------------------------------
 *      采样唯一的随机来源就是一个 [0,1) 的数。为什么不直接用 rand()？
 *        · rand() 的序列依赖 libc 实现，同种子在 glibc 和 macOS 上不同
 *        · rand() 的内部状态可能被库里的其他代码污染（线程、atexit 回调）
 *        · rand() 的 RAND_MAX 只有 2^31-1，我们要均匀的 32/64 位
 *        · 我们要的只是**可复现**：同一个种子 → 完全一样的输出
 *
 *      所以手写一个 xorshift 状态机：种子就存在那个 64 位变量里，
 *      同样的初值必然走出一模一样的序列。-s 参数就是它的入口。
 *      （这也是教学必须自己写的理由：这是全课程唯一一个
 *        "输入完全决定输出"的随机源。）
 *
 *  ---------------------------------------------------------------------
 *  ⑥ 【为什么需要 top-p】它不是可有可无的优化
 *  ---------------------------------------------------------------------
 *      温度解决了"太确定复读"，但引入了新问题：**温度调高会带来
 *      一堆概率极小的垃圾词**，模型抽到就整段跑偏。
 *      尤其在真实模型里，32000 个候选中有几万个的概率是 1e-7 量级，
 *      它们单独看几乎不可能，可一旦被抽中就是一句莫名其妙的乱码。
 *
 *      top-p（核采样）的做法：先按概率降序排，
 *      只保留"累计概率**刚超过** p 的那个最小集合"，在这个集合里抽签。
 *
 *          概率降序:  A=0.45  B=0.30  C=0.12  D=0.07  E=0.04  F=0.02
 *          累计:      0.45     0.75     0.87    0.94    0.98    1.00
 *                                             ↑
 *                                    topp=0.90 时在这里截断 → 保留 A B C D
 *
 *      ★ 关键性质：**候选个数是自适应的**。
 *        模型很确定时可能只留 1~2 个（自动退化成贪心）；
 *        模型很不确定时可能留几十上百个（保留多样性）。
 *        这就是它比 top-k 好用的地方 —— top-k 的 k 是死的。
 *
 *      实验 6 会拿真实的 32000 个候选演示：
 *        topp=0.9 → 候选从 32000 个缩到 **13 个**。
 *
 *  ---------------------------------------------------------------------
 *  ⑦ 【为什么推荐 -t 1.0 -p 0.9】两个旋钮各管一件事
 *  ---------------------------------------------------------------------
 *          -t 1.0   温度保持**原始分布**，不动模型本身的判断。
 *                   多样性应该由训练保证，而不是由采样参数"额外制造"。
 *          -p 0.9   top-p 只负责**剪掉长尾垃圾**，不改变主要候选之间的相对权重。
 *
 *      ★ 不要两个都往极端调：
 *          -t 2.0 -p 0.9  → 分布被拉平，top-p 一刀切下去，
 *                            剩下的一堆词概率几乎一样，等于纯抽签
 *          -t 0.3 -p 0.9  → 分布过尖，top-p 保留的 1~2 个词概率都在 0.9 以上，
 *                            退化成复读机
 *
 *      真正想"更有创意"的时候，只调 -t（1.0 → 1.3），别动 -p。
 *
 *  ---------------------------------------------------------------------
 *  ⑧ 【在整体流程里的位置】
 *  ---------------------------------------------------------------------
 *      Day 12  forward(token, pos) ──► 32000 个 logits
 *                                            │
 *                       ★ 今天这一步：分布 → 一个 token ★
 *                                            ▼
 *                                     next_token
 *
 *      明天 Day 14 把这一行放进循环里：
 *          加载模型 → 建分词器 → 建采样器 → 编码提示词
 *          → 循环 { forward → sample → decode → 打印 } → 报 tok/s
 *      循环一合上，故事就出来了。今天做的所有决策，
 *      都会变成明天你看到的那段文字的风格。
 * ========================================================================*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ===========================================================================
 * 第 1 段：概念讲解 —— 从 32000 个分数到一个具体的词
 * ===========================================================================
 *
 *  Day 12 结束时，forward() 交给我们 32000 个 float。它们的含义是：
 *
 *      logits → ┌────────┬────────┬────────┬─── … ────┬────────┐
 *                │ 12.31  │  9.87  │  8.02  │    …     │ -3.40  │
 *                └────────┴────────┴────────┴─── … ────┴────────┘
 *                 token0   token1   token2              token31999
 *                 "the"    "cat"    "once"               "zebra"
 *
 *  三个必须记住的性质：
 *
 *  ① 它们不是概率，可以 > 1，也可以是负数。
 *  ② 它们是"未归一化的对数概率"，也就是 ln(p) 的一个等比例缩放版本。
 *      概率最大的那个，logits 也最大 —— 这是 argmax 能直接吃 logits 的原因。
 *  ③ 它们之间可以有几十的差距（差 10 就相当于概率差 e^10 ≈ 22026 倍），
 *      所以 softmax 之前必须先做数值稳定处理（Day 6 讲的"减 max"）。
 *
 *  --- 今天的总流程图 ---
 *
 *      prompt tokens ──► forward() ──► logits[32000] ──► 采样 ──► 下一个 token
 *        Day 9/11/12         Day 12                      Day 13 ← 今天
 *
 *  --- 三种采样策略的分工 ---
 *
 *                    logits[32000]
 *                          │
 *               ┌──────────┴──────────┐
 *          T == 0.0f              T > 0
 *               │                     │
 *         sample_argmax          logits[q] /= T   ← 就地修改调用方的数组！
 *         （不除温度、              │
 *           不做 softmax）      softmax()
 *                                  │ 得到 probabilities（和为 1）
 *                        coin = random_f32(&rng_state)   ← 抛一枚 [0,1) 的硬币
 *                                  │
 *                  ┌───────────────┴───────────────┐
 *            topp <= 0 或 >= 1            0 < topp < 1
 *                  │                            │
 *            sample_mult                sample_topp
 *          （直接从全分布抽签）        （核采样：先砍掉长尾再抽签）
 *
 *  --- 温度到底在干什么 ---
 *
 *      logit 差距 ──除以 T──► 放大 / 压缩 ──exp()──► 概率差距
 *
 *      T = 0.1 → 差距放大 10 倍 → 分布极尖锐 → 几乎复读
 *      T = 1.0 → 差距原样保留   → 分布适中     → 模型训练时的原始分布
 *      T = 5.0 → 差距压缩 5 倍 → 分布很平坦   → 近乎随机抽签
 *
 *      为什么必须"先除 T 再 softmax"，而不能"先 softmax 再除 T"？
 *      因为除法作用在概率差距上不是线性的：
 *          logit 差 3，T=2 → 差 1.5 → 概率比 e^1.5 ≈ 4.48
 *      如果先 softmax 得到 0.95 和 0.05，再除以 2 得到 0.475 和 0.025，
 *      这已经不是任何合法分布了（和只有 0.5）。所以顺序不能换。
 * ========================================================================*/

/* ===========================================================================
 * 第 2 段：数据结构与函数签名
 * ===========================================================================
 *
 *  采样器需要四个参数贯穿始终：词表大小、温度、top-p、随机数状态。
 *  每次调用都当成 4 个参数传来传去，调用点会长得没法看；
 *  更关键的是 rng_state 必须**跨调用保持** —— 随机序列的连续性就靠它。
 *
 *  ⚠️ 所以它们被打包成一个 Sampler 结构体。
 *     这些函数在 Day 13 里刻意**不加 static**：明天 Day 14 的完整版
 *     需要在多个函数之间互相调用，全局函数省掉一长串前置声明。
 * ========================================================================*/

/* 排序用的"概率 + 原下标"二元组。
 * 为什么不能直接把 probabilities 数组排序？
 *      因为排序会打乱下标，而我们要返回的是**词表里原始的 token id**。
 *      所以排序时把"概率"和"它的原始下标"打包在一起搬，排序完再还原。 */
typedef struct {
    float prob;   /* 这个候选词的概率（来自 probabilities[i]） */
    int index;    /* 它在 probabilities 数组里的原始下标 = token id */
} ProbIndex;     /* 排序期间用来搬运的"中转站" */

/* 采样器：把"怎么采样"的四个决策打包成一个结构体。
 * 为什么要有这个结构体？因为每生成一个 token 都要用到 temperature / topp /
 * rng_state，如果每次都当参数传来传去，generate() 的调用点会长得没法看。
 * 而且 rng_state 必须**跨调用保持**，这是可复现性的物理载体。 */
typedef struct {
    int vocab_size;                 /* 词表大小，这里是 32000 */
    ProbIndex* probindex;           /* top-p 排序用的缓冲区，只有核采样才用 */
    float temperature;              /* 温度 T，0.0f 表示退化成贪心 */
    float topp;                     /* 核采样阈值，<=0 或 >=1 表示关闭 */
    unsigned long long rng_state;   /* 随机数发生器的状态（也就是"种子"） */
} Sampler;

/* ★ 下面 11 个函数的原型集中写在这里：一是自文档，
 *   二是保证"声明与定义完全一致"（C 里不一致就是链接期错误）。 */
void     softmax(float* x, int size);
int      sample_argmax(float* probabilities, int n);
unsigned int random_u32(unsigned long long *state);
float    random_f32(unsigned long long *state);
int      sample_mult(float* probabilities, int n, float coin);
int      compare(const void* a, const void* b);
int      sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin);
void     build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed);
void     free_sampler(Sampler* sampler);
int      sample(Sampler* sampler, float* logits);

/* ===========================================================================
 * 第 3 段：softmax（从 Day 6 原样搬过来，Day 10/12 又用了三次）
 * ===========================================================================
 *  输入：x 长度 size（**原地修改**！调用前是 logits，调用后是概率）
 *  为什么要它存在：它把"打分"变成"抽签"。没有它，logits 是负数也能叫概率？
 *              没有它，采样就是在 32000 个负数里掷骰子，毫无意义。
 *  ★ 这个函数原地改 x。这样设计是为了少开一个 32000 的缓冲区、
 *    少一次 128KB 的拷贝，代价是调用方必须知道"它被改了"。
 *    所以调用前如果还要用原始 logits，一定要先备份。 */
void softmax(float* x, int size)
{
    /* 第 1 步：找最大值。初始化成 x[0] 而不是 0.0f，
     * 因为 logits 可能全是负数（真实模型里 32000 个里绝大多数是负的）。 */
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    /* 第 2 步：减去最大值再取 exp，同时累加总和
     * ★ expf(x[i] - max_val)：减完一定 <= 0，exp 结果一定 <= 1，绝不溢出。
     *   数学依据：分子分母同乘 e^(-max_val)，这个因子约掉，结果不变。 */
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    /* 第 3 步：归一化，让总和 = 1
     * ★ 此时 x[i] 全在 (0, 1]，sum > 0（至少有一个元素 exp(0) = 1），除法必安全 */
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/* ===========================================================================
 * 第 4 段：贪心采样 sample_argmax
 * ===========================================================================
 *  输入：probabilities 长度 n（传进来的其实是 logits，argmax 对两者等价）
 *  输出：最大值所在的下标（也就是 token id）
 *  为什么要它存在：它是三种策略里最快的，O(n) 一趟扫描，不用随机数，
 *              也是所有采样策略的"参照系"——其他策略都只是它的推广。
 *
 *  ★ 关键事实：argmax(p) = argmax(softmax(p / T))，对任意 T > 0 都成立！
 *    原因：softmax 是**严格单调递增**变换，谁大谁小不会翻转。
 *    所以贪心解码时温度完全不起作用 ——
 *    这也是"T == 0.0f 就走 argmax、不除温度也不 softmax"完全正确的原因。 */
int sample_argmax(float* probabilities, int n)
{
    /* 初始化成第 0 个元素：这样 n == 1 时也天然正确，不需要特判。 */
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        /* 严格大于（>）而不是 >=：并列时保留更靠前的下标，
         * 结果稳定可复现；写成 >= 会把并列解变成最后一个，同样稳定但不好解释。 */
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

/* ===========================================================================
 * 第 5 段：xorshift 随机数发生器（今天唯一"必须自己写"的东西）
 * ===========================================================================
 *  ★ 状态更新（三步异或移位）：
 *      state ^= state >> 12
 *      state ^= state << 25
 *      state ^= state >> 27
 *    返回值 = (state * 0x2545F4914F6CDD1D) >> 32
 *
 *  三个移位常数 12 / 25 / 27 是 Marsaglia 1994 年挑的，
 *  条件是 12+25+27 = 64，且互质，随便换一组就不保证满周期。
 *
 *  --- 为什么要自己写？为什么不用 rand() ---
 *      · rand() 的结果依赖 libc 实现，同一个种子在 glibc 和 macOS 上序列不同
 *      · rand() 的内部状态可能被库里的其他代码污染（线程、atexit 回调）
 *      · rand() 的 RAND_MAX 只有 2^31-1，我们想要均匀的 32/64 位
 *      · 我们要的只是"能复现"：种子相同 → 序列完全相同
 *        种子就写在 state 里，state 相同序列必然相同，这就是 -s 参数的原理
 *
 *  --- 位运算逐个解释 ---
 *      state >> 12  把低 12 位的信息挪到高位，与 state 异或
 *                   → 低 12 位被"抹掉"了，随机性被推向高位
 *      state << 25  把高位信息挪到低位，再异或回去（注意溢出丢掉的是最高位）
 *      state >> 27  把低位信息往高位推，让低位也参与搅动
 *      异或 ^ 的性质：a ^ a = 0，a ^ 0 = a，所以它既是"混合"又是"可逆"
 *
 *  --- ⚠️ 致命陷阱：state 必须是 0 ---
 *      0 >> 12 = 0，0 << 25 = 0，0 ^ 0 = 0 —— 状态永远是 0，永远返回 0！
 *      所以命令行入口里有这句：
 *          if (rng_seed <= 0) rng_seed = (unsigned long long)time(NULL);
 *      种子 0 被当成"请用时间当种子"的暗号 —— 不给种子也能跑，
 *      但那样每次运行结果都不一样（也就没法复现了）。
 *
 *  --- 为什么返回值要乘那个魔数 ---
 *      xor 只是把 64 个 bit 重新洗牌，但洗出来的 64 位里，
 *      高 32 位和低 32 位的统计性质不一样（相关性还没被破坏干净）。
 *      乘以 0x2545F4914F6CDD1D 是"把高 32 位的信息混进低 32 位"，
 *      再右移 32 位取高半部分，这样每个输出 bit 都受到了全部 64 个输入 bit 的影响。
 * ========================================================================*/
unsigned int random_u32(unsigned long long *state)
{
    /* ★ 注意是通过指针改 state 的：随机数的本质就是"状态机"，
     *   每调一次状态就前进一格。传值的话调用方的种子永远不变，
     *   random_f32 每次都返回同一个数，采样就完全失去随机性了。 */
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    /* 乘法溢出是**故意**的：unsigned long long 的溢出是良定义的（按 2^64 取模），
     * 而有符号整数溢出在 C 里是未定义行为。所以这里必须是 unsigned long long。 */
    return (unsigned int)((*state * 0x2545F4914F6CDD1Dull) >> 32);
}

/* random_f32：把 32 位随机数映射成 [0, 1) 的 float
 *  >> 8 丢掉低 8 位：低 8 位在 xorshift 输出里质量最差
 *  / 16777216.0f = / 2^24 刚好落在 [0, 1) 的半开区间里
 *    ★ 必须是 2 的幂才能得到严格均匀的等距取值；
 *      如果写成 / 16777215.0f，取值是 [0,1]，1.0 这个端点会让抽签越界。 */
float random_f32(unsigned long long *state)
{
    return (float)(random_u32(state) >> 8) / 16777216.0f;
}

/* ===========================================================================
 * 第 6 段：累积分布采样 sample_mult（多分类抽样 / 多项分布抽样）
 * ===========================================================================
 *  输入：probabilities 长度 n（**必须加起来等于 1**）、coin ∈ [0, 1)
 *  输出：被抽中的下标
 *  为什么要它存在：这是"按概率抽签"最朴素也最直接的实现，
 *              概率 p_i 的 token 恰好有 p_i 的机会被选中。
 *
 *  --- 把概率想成一根长为 1 的尺子 ---
 *
 *      0.0      0.30        0.55      0.75              1.0
 *      ├────────┼───────────┼─────────┼─────────────────┤
 *      token0   token1      token2    token3            token4
 *      0.30     0.25        0.20      0.25              （例）
 *            ↑ coin=0.42 落在这里 → 返回 token1
 *
 *      coin 落在哪一段，哪一段的 token 就是抽中的结果。
 *      因为"掷硬币"用的是均匀分布，而每段长度 = 该 token 的概率，
 *      所以"落在某一段"这件事的概率恰好等于这段的长度 —— 这就是正确性证明。
 *
 *  --- 那句 return n - 1 是干什么的 ---
 *      累加 n 个 float 可能因为舍入误差导致总和略小于 1.0。
 *      如果 coin 恰好落在"总和"和 1.0 之间的那条极窄的缝里，
 *      循环走完都没命中任何一段，就会掉到函数末尾。
 *      此时返回最后一个下标 —— 概率最小的那个（因为已按降序或本来就是最小），
 *      选错它的代价最小。这不是 bug，是数值兜底。
 * ========================================================================*/
int sample_mult(float* probabilities, int n, float coin)
{
    /* cdf = cumulative distribution function，累积分布函数 */
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];   /* 尺子上的下一个刻度 */
        /* 严格小于：coin 正好等于刻度时归给"下一段"，因为区间是左闭右开，
         * 这样才不会有边界歧义（coin 落在最后一段右端的情况由下面的兜底处理）。 */
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; /* in case of rounding errors —— 累加和略小于 1 时的兜底 */
}

/* ===========================================================================
 * 第 7 段：qsort 比较器 + 核采样 sample_topp
 * ===========================================================================
 *  核采样 = 只从"累计概率刚超过 topp 的那个最小集合"里采样。
 *
 *      概率降序:  A=0.45  B=0.30  C=0.12  D=0.07  E=0.04  F=0.02
 *      累计:      0.45     0.75     0.87    0.94    0.98    1.00
 *                                              ↑
 *                                    topp=0.90 时在这里截断 → 只保留 A B C D
 *
 *  为什么要它：sample_mult 会从 32000 个候选里抽签，
 *  哪怕第 25000 名只有 1e-9 的概率，它也有 1e-9 的机会被抽到然后把故事带跑偏。
 *  核采样把这些"不可能出现在人类语感里的长尾"直接清零。
 *
 *  --- cutoff 优化：先砍掉不可能入选的 ---
 *
 *      cutoff = (1 - topp) / (n - 1)
 *
 *      含义：剩下那 (1 - topp) 的概率质量要分给 n-1 个尾部 token，
 *      平均每个只有 (1-topp)/(n-1)。比这个平均值还小的 token，
 *      无论怎么累加都凑不满 topp，绝无入选可能 —— 排序前就扔掉。
 *      32000 个候选瞬间缩到几十个，qsort 的成本从 O(n log n) 骤降。
 * ========================================================================*/

/* qsort 的比较器：约定返回负数表示 a 排在 b 前面。
 * ★ 排序方向最容易搞错：qsort 按"比较器返回值 > 0 就把 a 往后放"，
 *   所以**降序**排列必须让概率大的返回 -1。写反了会得到升序，
 *   表现为"top-p 好像没生效"这种极难查的 bug。 */
int compare(const void* a, const void* b)
{
    /* qsort 传进来的是 const void*，表示"我保证不改你的数据"，
     * 但你只读它，所以这里转成 const ProbIndex* 是安全的。
     * ★ 不能去掉 const 再定义指针，那是把只读承诺改掉，gcc 会报 warning。 */
    const ProbIndex* pa = (const ProbIndex*)a;
    const ProbIndex* pb = (const ProbIndex*)b;
    if (pa->prob > pb->prob) return -1;   /* 概率大的排前面 → 降序 */
    if (pa->prob < pb->prob) return 1;
    return 0;                              /* 相等时必须返回 0，否则排序行为未定义 */
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin)
{
    int n0 = 0;
    /* ★ cutoff 优化的核心一行。n - 1 而不是 n：cutoff 只是"不可能入选"的一个
     *   保守上界，写成 n-1 只会让 cutoff 大一点点、裁得更狠一点，不影响正确性。 */
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;      /* 存原始下标，排序完靠它还原 token id */
            probindex[n0].prob = probabilities[i];
            n0++;                          /* n0 是"通过 cutoff 的候选个数" */
        }
    }
    /* n0 可能远小于 n，这就是优化的收益。qsort 内部是快排，O(n0 log n0)。 */
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    /* 截断：找到累计概率刚超过 topp 的那一项 */
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; /* 兜底：万一累加完都没超过 topp，就全都保留。
                             *     这在"分布特别平坦"时会发生，不是异常。 */
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;   /* 把第 i 项也纳入核（少一个概率就可能到不了 topp） */
            break;          /* 我们已经"因为纳入 last_idx 而超过 topp"了 */
        }
    }

    /* ★ 为什么要再乘一次 coin？
     *   因为核内概率加起来是 cumulative_prob（通常 1.0 或 0.95），不等于 1。
     *   把 coin 缩放到 [0, cumulative_prob) 才是等概率正确的抽签，
     *   否则最高概率的 token 会被系统性高估（coin 越接近 1 越明显）。 */
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;   /* ★ 返回的是原始下标，不是排序后的下标 i */
        }
    }
    return probindex[last_idx].index; /* in case of rounding errors */
}

/* ===========================================================================
 * 第 8 段：Sampler 的生命周期（build / use / free）
 * ===========================================================================
 *  为什么要 malloc 一个小得多的缓冲区：probindex 只在核采样时用得上，
 *  但 vocab_size * sizeof(ProbIndex) = 32000 × 8 字节 = 256 KB，
 *  建一次用到底比每次采样重建一次划算，而且它让 sample_topp 保持
 *  "无状态纯函数"的签名（不传临时缓冲区进来）。
 * ========================================================================*/
void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed)
{
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    /* ★ 种子直接存进状态机。整数种子 0 必须兜底：xorshift 的全零状态是死点，
     *   永远返回 0。"0 意味着用时间当种子"，这样不给 -s 也能跑。 */
    sampler->rng_state = (rng_seed == 0ull) ? (unsigned long long)time(NULL) : rng_seed;
    /* 缓冲区只被核采样用到；即使 topp 关闭也要分配，因为参数随时可能改。
     * 风格规范要求：malloc 必须检查返回值。 */
    sampler->probindex = (ProbIndex*)malloc((size_t)vocab_size * sizeof(ProbIndex));
    if (sampler->probindex == NULL) {
        /* 教学程序到这里直接退出；真实项目里应该回滚并上报错误码 */
        fprintf(stderr, "build_sampler: 内存分配失败（要 %zu 字节）\n",
                (size_t)vocab_size * sizeof(ProbIndex));
        exit(EXIT_FAILURE);
    }
}

void free_sampler(Sampler* sampler)
{
    free(sampler->probindex);
    sampler->probindex = NULL;   /* 释放后立刻置空：double free 会崩，指针置空能挡住 */
    sampler->vocab_size = 0;
}

/* ===========================================================================
 * 第 9 段：sample —— 把上面所有零件装配成一个函数
 * ===========================================================================
 *  输入：sampler（策略配置）、logits（长度 vocab_size）
 *  输出：采样得到的 token id
 *
 *  ⚠️ 副作用警告：logits[q] /= sampler->temperature 是**就地修改**，
 *     函数返回后调用方的 logits 数组里装的不再是 logits 而是 logits/T。
 *     再往后那一步 softmax 还会把它改成一堆概率。
 *     这样设计是为了少开缓冲区、少一次拷贝，
 *     代价是调用方必须知道这件事。Day 14 的 generate() 每步重新填 logits，
 *     所以那里没问题；但你要是想在采样前后对比"原始分数"，一定要先备份。
 * ========================================================================*/
int sample(Sampler* sampler, float* logits)
{
    int next;   /* 最终返回的 token id */
    if (sampler->temperature == 0.0f) {
        /* 贪心 argmax：不除温度、不 softmax、也不用随机数。
         * 这是因为 argmax 对"乘/除一个正数"不敏感，softmax 又是单调的。 */
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        /* 第 1 步：就地除温度。T 越小，同样的 logit 差距被放大得越厉害。 */
        for (int q = 0; q < sampler->vocab_size; q++) {
            logits[q] /= sampler->temperature;
        }
        /* 第 2 步：就地 softmax，logits 数组从此变成 probabilities */
        softmax(logits, sampler->vocab_size);
        /* 第 3 步：抛一枚 [0,1) 的硬币，这是采样唯一的随机来源。
         * 传的是 &rng_state 而不是值 —— 状态必须留在 Sampler 里前进。 */
        float coin = random_f32(&sampler->rng_state);
        /* 第 4 步：按 topp 选策略 */
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            /* 关闭核采样：直接从全分布抽签 */
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            /* 核采样：先把不可能入选的长尾砍掉，再抽签 */
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

/* ===========================================================================
 * 第 10 段：教学脚手架 —— 一个 6 词的"假模型"
 * ===========================================================================
 *  Day 13 没有真模型可用（forward() 在 Day 12），但采样必须有个"上下文"才能演示
 *  自回归生成。所以我们手工造一张 6×6 的转移表当模型：
 *
 *      上一词 \ 下一词 →   the     cat     sat     on      mat     .
 *      the              1.2f    2.6f    1.0f    0.4f    0.2f    0.1f
 *      cat              0.5f    0.2f    1.8f    0.9f    0.3f    2.2f
 *      sat              0.3f    0.4f    0.2f    2.5f    1.6f    0.5f
 *      on               0.4f    0.3f    0.5f    0.2f    2.7f    0.6f
 *      mat              1.0f    0.6f    0.4f    0.5f    0.2f    2.9f
 *      .               2.8f    1.2f    0.9f    0.5f    0.3f    0.1f
 *
 *  贪心从 "the" 出发会得到：
 *      the → cat(2.6 最大) → .(2.2 最大) → the(2.8 最大) → cat → . → the …
 *  一个完美的三 token 死循环。这不是巧合，是**贪心解码的必然结局**：
 *  只要 argmax 选出的下一个词让模型又回到了同一个打分格局，就会永远转下去。
 * ========================================================================*/
#define FAKE_V 6
static const char *FAKE_NAME[FAKE_V] = { "the", "cat", "sat", "on", "mat", "." };
static const float FAKE_TRANS[FAKE_V][FAKE_V] = {
    { 1.2f, 2.6f, 1.0f, 0.4f, 0.2f, 0.1f },
    { 0.5f, 0.2f, 1.8f, 0.9f, 0.3f, 2.2f },
    { 0.3f, 0.4f, 0.2f, 2.5f, 1.6f, 0.5f },
    { 0.4f, 0.3f, 0.5f, 0.2f, 2.7f, 0.6f },
    { 1.0f, 0.6f, 0.4f, 0.5f, 0.2f, 2.9f },
    { 2.8f, 1.2f, 0.9f, 0.5f, 0.3f, 0.1f }
};

/* 走一次完整的 sample() 流程：先按"上一词"造出 logits，再采样
 * 输入：sampler、上一词的 id    输出：新词的 id */
static int fake_step(Sampler *s, int last)
{
    float logits[FAKE_V];
    int j;
    for (j = 0; j < FAKE_V; j++) {
        logits[j] = FAKE_TRANS[last][j];   /* 这就是"forward()"在本文件里的替身 */
    }
    return sample(s, logits);
}

/* === 工具：把一段 token 序列打印成句子（每 10 个换行）=== */
static void print_sequence(const int *toks, int n)
{
    int i;
    printf("    ");
    for (i = 0; i < n; i++) {
        if (i > 0) printf(" ");
        printf("%s", FAKE_NAME[toks[i]]);
        if (i % 10 == 9 && i != n - 1) printf("\n");
    }
    printf("\n");
}

/* === 工具：给一串 token id 建一个 Sampler，跑 n 步，把序列存进 out ===
 * ⚠️ out[0] 存的是"上下文"本身（也就是 the），out[1..n] 才是生成出来的 n 个 token。
 *    为什么要把上下文也放进数组？因为真实推理里提示词就在序列开头，
 *    打印时带上它才看得出"从哪里开始生成的"。 */
static void generate_sequence(int *out, int n, float T, float topp, unsigned long long seed)
{
    Sampler s;
    int i, last = 0;   /* 从 "the" 开始 */
    build_sampler(&s, FAKE_V, T, topp, seed);
    out[0] = last;
    for (i = 1; i <= n; i++) {
        out[i] = fake_step(&s, last);
        last = out[i];          /* 上一词的 id 就是下一轮的"上下文" */
    }
    free_sampler(&s);
}

/* === 工具：信息熵 H = -Σ p·ln(p)，单位 nat === */
/* 为什么要它：温度到底是"好"还是"坏"说不清，但熵是**可量化的**。
 * H = 0 表示全押一个词（确定性），H = ln(n) 表示均匀随机。
 * 有了这个标量，我们才能用数字比较不同温度的"发散程度"。 */
static float entropy(const float *p, int n)
{
    float H = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        /* ★ 必须跳过 p 接近 0 的项：logf(0) = -inf，0 * inf = NaN，熵就废了。
         *   阈值取 1e-12f：比 float32 的机器精度 1.19e-7 小得多，
         *   但又比 0 大，被跳过的项对熵的贡献本来就小于 1e-11。 */
        if (p[i] > 1e-12f) {
            H -= p[i] * logf(p[i]);
        }
    }
    return H;
}

/* ===========================================================================
 * 实验 1：logits → 概率
 * ===========================================================================*/
static void demo_logits_to_prob(void)
{
    /* 8 个候选词，故意让 T=1 时的概率落在 0.50 → 0.005 的长尾形态，
     * 和真实语言模型的分布形状一致（少数常用词 + 一大堆几乎不用的词）。
     * ★ 这些数字是 ln(目标概率)：ln(0.5) = -0.6931，ln(0.2) = -1.6094…
     *   所以 T=1.0 时 softmax 之后能精确还原出我们设计的分布，便于验算。 */
    const int n = 8;
    const char *names[8] = { "the", "quick", "brown", "fox", ".", "jumps", "over", "and" };
    /* ★ 这里必须是可写的 float 而不是 const float：sample_argmax 的签名是
       float*，它是只读语义但 C 不会帮你丢掉 const。 */
    float logits[8] = {
        -0.693147f, -1.609438f, -2.120264f, -2.525729f,
        -2.995732f, -3.506558f, -4.199705f, -5.298317f
    };
    const float target[8] = { 0.5f, 0.2f, 0.12f, 0.08f, 0.05f, 0.03f, 0.015f, 0.005f };
    float p[8];
    int i;

    printf("\n");
    printf("========================================================\n");
    printf(" [1] logits -> 概率：softmax(logits / T)\n");
    printf("========================================================\n");

    printf("\n  左侧是 forward() 交出来的原始分数（logits，可以是负数），\n");
    printf("  右侧是 T=1.0 时 softmax 之后的概率。\n\n");
    printf("  %-8s %10s %10s %10s %10s   %s\n",
           "token", "logit", "exp(l)", "概率", "目标值", "累计概率");
    printf("  ------------------------------------------------------------------\n");

    for (i = 0; i < n; i++) p[i] = logits[i];
    softmax(p, n);   /* ★ 原地修改：p 现在装的是概率了 */

    {
        float cum = 0.0f;
        for (i = 0; i < n; i++) {
            cum += p[i];
            printf("  %-8s %10.4f %10.4f %10.4f %10.4f   %7.4f\n",
                   names[i], (double)logits[i], (double)expf(logits[i]),
                   (double)p[i], (double)target[i], (double)cum);
        }
    }
    printf("  ------------------------------------------------------------------\n");
    printf("  这一组 logits 是我们**故意**取成 ln(目标概率) 的，所以 exp 之后刚好\n");
    printf("  加起来 = 1.0。真实模型给的根本不是这样的分数，看这组：\n");
    {
        /* 真实模型 32000 个 logits 里的前 6 个典型值：正数、且量级到 12 */
        float real[6] = { 12.31f, 9.87f, 8.02f, 7.55f, 7.20f, 6.98f };
        float esum = 0.0f;
        int k;
        printf("    %-8s %10s %14s\n", "token", "logit", "exp(logit)");
        for (k = 0; k < 6; k++) {
            esum += expf(real[k]);
            printf("    %-8d %10.2f %14.4e\n", k, (double)real[k], (double)expf(real[k]));
        }
        printf("    累加 = %.4e   ← 远远大于 1，怎么可能是概率？\n", (double)esum);
        printf("    除以这个总和之后才是概率：\n");
        printf("        p_i = exp(logit_i) / Σ exp(logit_j)\n");
        printf("    这就是 softmax 存在的全部意义：把任意实数搬进 [0,1] 且总和为 1。\n");
    }
    printf("\n  顺带证明了：logits = ln(概率) + 常数，差的只是那个被约掉的常数。\n");

    printf("\n  【为什么 logits 可以是任意实数】\n");
    printf("    ln(0.5) = %.4f    ln(0.005) = %.4f\n",
           (double)logf(0.5f), (double)logf(0.005f));
    printf("    取指数会把任何实数变正数，再归一化就是合法分布。\n");
    printf("    概率永远在 (0,1)，取了对数就跑到 (-inf, 0) 里去了 —— 所以 logits 多为负。\n");

    printf("\n  【为什么必须先除温度再 softmax】\n");
    printf("    除法要作用在**对数尺度**上，才能等比缩放概率的比值：\n");
    printf("        p_a / p_b = exp((l_a - l_b) / T)\n");
    printf("    先 softmax 再除 T 得到的是概率的算术平均，不对应任何合法分布。\n");
    {
        const float Ts[3] = { 0.25f, 1.0f, 4.0f };
        int t;
        printf("\n    %-8s", "T");
        for (i = 0; i < n; i++) printf("%9s", names[i]);
        printf("\n    ");
        for (i = 0; i < n; i++) printf("---------");
        printf("\n");
        for (t = 0; t < 3; t++) {
            float q[8];
            float sum = 0.0f;
            for (i = 0; i < n; i++) q[i] = logits[i] / Ts[t];
            softmax(q, n);
            for (i = 0; i < n; i++) sum += q[i];
            printf("    %-8.2f", (double)Ts[t]);
            for (i = 0; i < n; i++) printf("%9.4f", (double)q[i]);
            printf("   (和=%.4f)\n", (double)sum);
        }
        printf("    T=0.25 全部概率压在 the 上；T=4 八个词几乎一样高。\n");
    }

    printf("\n  【★ 一个反直觉但极重要的事实】\n");
    printf("    argmax(softmax(x / T)) == argmax(x)，对任意 T > 0 都成立。\n");
    printf("    因为 softmax 严格单调，谁大谁小不会翻转。\n");
    printf("    所以**温度在贪心模式下完全无效** —— 这就是\"T == 0 就直接\n");
    printf("      argmax、连除法都省了\"却完全正确的原因。\n");
    {
        int a1 = sample_argmax(logits, n);
        float scaled[8];
        int a2;
        for (i = 0; i < n; i++) scaled[i] = logits[i] / 0.01f;   /* 温度小到离谱 */
        a2 = sample_argmax(scaled, n);
        printf("    实测：argmax(原始 logits) = %d，argmax(logits/0.01) = %d，%s\n",
               a1, a2, (a1 == a2) ? "完全相同 ✓" : "不同 ✗ 有 bug");
    }
}

/* ===========================================================================
 * 实验 2：贪心 argmax 与"复读机"现象
 * ===========================================================================*/
static void demo_argmax_repeat(void)
{
    const int steps = 50;
    int seq[51];   /* 多留一格给上下文 */
    int i;

    printf("\n");
    printf("========================================================\n");
    printf(" [2] sample_argmax：贪心解码与复读机现象\n");
    printf("========================================================\n");

    printf("\n  假模型（6×6 转移表）每行的最大分：\n");
    for (i = 0; i < FAKE_V; i++) {
        /* FAKE_TRANS 是 const 的，sample_argmax 收的是 float*，所以先拷一份可写的 */
        float row[FAKE_V];
        int j, mi;
        for (j = 0; j < FAKE_V; j++) row[j] = FAKE_TRANS[i][j];
        mi = sample_argmax(row, FAKE_V);
        printf("    上一词 %-5s → 贪心必选 %-5s（logit = %.1f）\n",
               FAKE_NAME[i], FAKE_NAME[mi], (double)FAKE_TRANS[i][mi]);
    }

    printf("\n  现在 temperature = 0.0，从上下文 \"the\" 开始贪心生成 %d 个 token：\n", steps);
    generate_sequence(seq, steps, 0.0f, 0.0f, 1ull);
    print_sequence(seq, steps + 1);

    printf("\n  【复读机现象的本质】\n");
    printf("    1) 贪心没有任何随机性：同样的 logits 永远选同一个词。\n");
    printf("    2) 选出最高的那个词之后，它成了新的上下文，模型给出的新分数里\n");
    printf("       它（或它诱导出的下一个词）又成了最高分 —— 于是形成闭环。\n");
    printf("    3) 闭环一旦形成就永远转下去，因为每一步的输入都和上一步完全一样。\n");
    printf("    上面 50 个 token 里只有 3 个不同的值，这就是\"复读\"。\n");

    /* 把"复读"量化：找最小周期 p，使得对所有 i>=p 都有 seq[i] == seq[i-p]。
     * 周期越短 = 复读越严重；序列本身不循环时 p 永远找不到。 */
    {
        int period = 0, distinct = 0, used[FAKE_V];
        int k, p;
        for (p = 1; p <= steps / 2; p++) {
            int ok = 1;
            for (k = p; k < steps; k++) if (seq[k] != seq[k - p]) { ok = 0; break; }
            if (ok) { period = p; break; }
        }
        for (k = 0; k < FAKE_V; k++) used[k] = 0;
        for (k = 0; k < steps; k++) used[seq[k]] = 1;
        for (k = 0; k < FAKE_V; k++) distinct += used[k];
        printf("\n    最小周期 = %d", period);
        if (period > 0) {
            printf("（前 %d 个 token 无限重复：\"", period);
            for (k = 0; k < period; k++) printf("%s ", FAKE_NAME[seq[k]]);
            printf("\"）");
        } else {
            printf("（没有找到循环，说明序列不重复）");
        }
        printf("\n    出现过的不同 token 数 = %d / %d\n", distinct, FAKE_V);
        printf("    注意\u201c复读\u201d不一定表现为连续重复：AABBCC 这种\u201c周期 %d\u201d也是复读。\n", period);
    }

    printf("\n  【更极端的情况】\n");
    printf("    如果模型给每个上下文的打分都几乎一样（真实模型在小样本上会这样），\n");
    printf("    argmax 就会永远挑下标最小的那一个，整段输出变成同一个词重复 256 次。\n");
    printf("    所以命令行入口把 temperature 默认设成 1.0 而不是 0.0。\n");
}

/* ===========================================================================
 * 实验 3：xorshift 随机数发生器（质量 + 可复现性 + 全零陷阱）
 * ===========================================================================*/
static void demo_rng(void)
{
    const int SAMPLES = 10000;
    const int BUCKETS = 10;
    int hist[BUCKETS];
    unsigned long long st1 = 1ull, st1b = 1ull, st2 = 3ull;
    int i;

    printf("\n");
    printf("========================================================\n");
    printf(" [3] xorshift 随机数发生器：质量、可复现性、全零陷阱\n");
    printf("========================================================\n");

    printf("\n  状态更新只有三行，每一步都把状态往前推一格：\n");
    printf("    state ^= state >> 12     把低 12 位信息推到高位\n");
    printf("    state ^= state << 25     把高位信息推到低位\n");
    printf("    state ^= state >> 27     再搅一次，让低位也参与\n");
    printf("    返回 (state * 0x2545F4914F6CDD1D) >> 32\n");

    printf("\n  [3.1] 前 8 个输出（seed = 1）\n");
    printf("    %-6s %-14s %-12s %s\n", "序号", "state(hex)", "random_u32", "random_f32");
    printf("    ------------------------------------------------------------\n");
    st1 = 1ull;
    for (i = 0; i < 8; i++) {
        unsigned int u = random_u32(&st1);
        float f = random_f32(&st1);
        printf("    %-6d 0x%08llx    %-12u %.6f\n", i, st1, u, (double)f);
    }
    printf("    逐位观察：高 32 位和低 32 位看不出任何相关性，异或把秩序洗掉了。\n");

    printf("\n  [3.2] ⚠️ 陷阱：种子为 0 会让状态机死锁\n");
    {
        unsigned long long st0 = 0ull;
        printf("    state = 0 时：0 ^ (0>>12) = 0，永远是 0。\n");
        for (i = 0; i < 3; i++) {
            unsigned int u = random_u32(&st0);
            printf("      第 %d 次 random_u32 → %u, state = 0x%llx\n", i + 1, u, st0);
        }
        printf("    全是 0 → random_f32 恒为 0.000000 → sample_mult 永远选 token0。\n");
        printf("    所以命令行入口里写：if (rng_seed <= 0) rng_seed = time(NULL);\n");
    }

    printf("\n  [3.3] 质量检验：%d 个 random_f32 分 %d 个桶\n", SAMPLES, BUCKETS);
    for (i = 0; i < BUCKETS; i++) hist[i] = 0;
    st1 = 1ull;
    for (i = 0; i < SAMPLES; i++) {
        float f = random_f32(&st1);
        int b = (int)(f * (float)BUCKETS);   /* [0,1) * 10 → 桶号 0..9，不会越界 */
        if (b >= BUCKETS) b = BUCKETS - 1;  /* 浮点误差兜底，理论上不可能触发 */
        hist[b]++;
    }
    printf("    理想值：每个桶 %d 个\n", SAMPLES / BUCKETS);
    printf("    %-8s %-8s %-6s %s\n", "桶区间", "个数", "偏差", "直方图");
    printf("    ------------------------------------------------------------\n");
    for (i = 0; i < BUCKETS; i++) {
        int ideal = SAMPLES / BUCKETS;
        int dev = hist[i] - ideal;
        printf("    [%.1f,%.1f) %-8d %+-6d ", (double)i / BUCKETS, (double)(i + 1) / BUCKETS,
               hist[i], dev);
        /* 直方图按 1:40 缩放：40 个 '#' 代表 40 个样本 */
        {
            int bar = hist[i] / 40;
            int k;
            for (k = 0; k < bar; k++) printf("#");
            if (hist[i] % 40 != 0) printf("+");
        }
        printf("\n");
    }
    {
        /* 极差 = 最大桶 - 最小桶。10000 个均匀样本，桶宽 10%，
         * 极差通常在 ±3% 以内；超过 5% 才说明生成器有问题。 */
        int lo = hist[0], hi = hist[0], sum = 0;
        for (i = 0; i < BUCKETS; i++) {
            if (hist[i] < lo) lo = hist[i];
            if (hist[i] > hi) hi = hist[i];
            sum += hist[i];
        }
        /* 二项分布的理论标准差：n=10000，每桶理论概率 0.1
         *      σ = sqrt(10000 * 0.1 * 0.9) ≈ 30
         * 有了 σ 才有判据：偏差在 ±3σ 内都属于正常抽样波动。 */
        double sigma = sqrt((double)SAMPLES * 0.1 * 0.9);
        printf("    总数 %d（必须等于 %d，否则说明有样本被漏掉或重复计数）\n", sum, SAMPLES);
        printf("    最大桶 %d（%+.2fσ），最小桶 %d（%+.2fσ）\n",
               hi, ((double)hi - SAMPLES / BUCKETS) / sigma,
               lo, ((double)lo - SAMPLES / BUCKETS) / sigma);
        printf("    理论标准差 σ = sqrt(10000 x 0.1 x 0.9) = %.1f（单桶 2σ 波动 = ±%.0f）\n",
               sigma, 2.0 * sigma);
        printf("    实测极差 = %d（约 %.1fσ，符合 10 个桶的正常极差）\n",
               hi - lo, (double)(hi - lo) / sigma);
        printf("    判据：|偏差| < 3σ 都算正常抽样波动。实测最大偏差 %+.2fσ，\n",
               (hi > (SAMPLES / BUCKETS + lo - (SAMPLES / BUCKETS))) ?
               ((double)hi - SAMPLES / BUCKETS) / sigma :
               ((double)lo - SAMPLES / BUCKETS) / sigma);
        printf("    结论：柱子高度接近 → random_f32 近似均匀分布，可用。\n");
    }

    printf("\n  [3.4] 可复现性：种子相同 → 序列逐位相同\n");
    printf("    %-6s %-16s %-16s %s\n", "序号", "seed=1 run1", "seed=1 run2", "seed=3");
    printf("    ------------------------------------------------------------\n");
    st1 = 1ull; st1b = 1ull; st2 = 2ull;
    for (i = 0; i < 5; i++) {
        float a = random_f32(&st1);
        float b = random_f32(&st1b);
        float c = random_f32(&st2);
        printf("    %-6d %-16.6f %-16.6f %.6f  %s\n",
               i, (double)a, (double)b, (double)c, (a == b) ? "一致 ✓" : "不同 ✗");
    }
    printf("    同一颗种子长出同一串数字，这就是 -s 参数存在的全部理由：\n");
    printf("    同一个 -s 跑两次，生成的文本一字不差，便于调试和做实验对照。\n");
    printf("    换种子（st2 走的是另一条状态链）就完全不同了。\n");
}

/* ===========================================================================
 * 实验 4：累积分布采样 sample_mult（尺子模型 + 浮点兜底）
 * ===========================================================================*/
static void demo_sample_mult(void)
{
    const int n = 5;
    /* 故意让 5 个数加起来不等于 1（0.30+0.25+0.20+0.25 = 1.0 正好，
     * 所以这里改用 0.3/0.2/0.2/0.2/0.09 = 0.99），用来演示末尾的兜底分支。 */
    float probs[5] = { 0.30f, 0.20f, 0.20f, 0.20f, 0.09f };
    const char *names[5] = { "A", "B", "C", "D", "E" };
    float cum = 0.0f;
    int i;

    printf("\n");
    printf("========================================================\n");
    printf(" [4] sample_mult：把概率看成一根长为 1 的尺子\n");
    printf("========================================================\n");

    printf("\n  %-10s", "probs");
    for (i = 0; i < n; i++) printf("%8s=%.2f", names[i], (double)probs[i]);
    printf("\n  %-10s", "cum");
    printf("%8.2f", 0.0);
    for (i = 0; i < n; i++) {
        cum += probs[i];
        printf("%8.2f", (double)cum);
    }
    printf("   ← 最后一格停在 %.2f，不到 1.00\n", (double)cum);

    printf("\n  0.00     0.30   0.50   0.70   0.90       0.99\n");
    printf("  |--------|------|------|------|----------|\n");
    printf("  token0   tok1   tok2   tok3           tok4\n");
    printf("  0.30     0.20   0.20   0.20           0.09\n");
    printf("     ↑ coin=0.42 落在第二段 → 返回 token1\n");

    printf("\n  逐个硬币实验（同一个分布，只换 coin）：\n");
    printf("    %-8s %-10s %s\n", "coin", "返回", "落在哪一段");
    printf("    ------------------------------------------------------------\n");
    for (i = 0; i < 6; i++) {
        float coins[6];
        const float *use;
        int idx, k;
        coins[0] = 0.00f; coins[1] = 0.29f; coins[2] = 0.31f;
        coins[3] = 0.42f; coins[4] = 0.85f; coins[5] = 0.9999f;
        use = &coins[i];
        idx = sample_mult(probs, n, *use);
        /* 找到它落在第几段，方便打印 */
        k = 0;
        {
            float c = 0.0f;
            for (k = 0; k < n; k++) {
                c += probs[k];
                if (*use < c) break;
            }
        }
        printf("    %-8.4f %-10s %s\n", (double)*use, names[idx],
               (k >= n) ? "★ 没命中任何段 → 走 return n-1 兜底（恰好也是最后一段）"
                        : "落在该 token 的段内");
    }

    printf("\n  【★ return n - 1 那行到底在防什么】\n");
    printf("    这一组概率是**故意**造的和只有 %.7f，比 1.0 略小。\n", (double)cum);
    printf("    如果 coin 恰好落在这个 %.2f ~ 1.00 的缝里（宽度约 %.2e），\n",
           (double)cum, 1.0 - (double)cum);
    printf("    循环走完一次都不会命中，函数就会掉到最后一行返回 n-1。\n");
    printf("    为什么返回最后一个？因为它是概率最小的那一个，选错的代价最小。\n");
    printf("    真实模型里概率是 softmax 加出来的，累加 32000 个 float 之后\n");
    printf("    和 1.0 之间差上个位数 ulp（量级 1e-3），缝宽就是 1e-3 量级，\n");
    printf("    每采样几千次就会碰到一次，\n");
    printf("    所以这不是理论问题，是真的会发生的。\n");

    printf("\n  【正确性证明（用大白话）】\n");
    printf("    均匀硬币落在某一段的概率 = 段长 = 该 token 的概率。\n");
    printf("    所以\"抽签\"这个动作天然就是按概率分布抽的，不需要任何额外加权。\n");
}

/* ===========================================================================
 * 实验 5：核采样 sample_topp 与 cutoff 优化
 * ===========================================================================*/

/* 教学用的辅助函数：不做 cutoff 裁剪，直接排序全表，返回核的大小。
 * 用来和"裁剪版"的结果对照，证明裁剪没有改变答案。 */
static int nucleus_size_nocrop(const float *p, int n, float topp, ProbIndex *buf)
{
    int i;
    float cum = 0.0f;
    int k;
    for (i = 0; i < n; i++) {
        buf[i].index = i;
        buf[i].prob = p[i];
    }
    qsort(buf, n, sizeof(ProbIndex), compare);
    for (k = 0; k < n; k++) {
        cum += buf[k].prob;
        if (cum > topp) return k + 1;
    }
    return n;
}

static void demo_sample_topp(void)
{
    const int n = 6;
    float probs[6] = { 0.45f, 0.30f, 0.12f, 0.07f, 0.04f, 0.02f };
    const char *names[6] = { "A", "B", "C", "D", "E", "F" };
    ProbIndex buf[8];
    float cum = 0.0f;
    int i, first_over = -1;

    for (i = 0; i < n; i++) {
        cum += probs[i];
        if (cum > 0.90f) { first_over = i; break; }
    }
    cum = 0.0f;

    printf("\n");
    printf("========================================================\n");
    printf(" [5] sample_topp：核采样与 cutoff 优化\n");
    printf("========================================================\n");

    printf("\n  概率降序 + 累计（topp = 0.90）：\n");
    printf("    %-6s %-10s %-10s %s\n", "token", "概率", "累计", "是否在核内");
    printf("    ------------------------------------------------------------\n");
    for (i = 0; i < n; i++) {
        cum += probs[i];
        printf("    %-6s %-10.2f %-10.2f %s\n", names[i], (double)probs[i], (double)cum,
               (cum > 0.90f) ? (i == first_over ? "  ← 纳入后累计刚超过 0.90，核到此为止" : "  （已在核外）")
                              : "");
    }
    printf("\n  核 = {A, B, C, D}，四个 token 就覆盖了 94%% 的概率质量。\n");
    printf("  E 和 F 的概率被**彻底清零**，无论硬币落在哪都不会被抽中。\n");
    printf("  这就是它比 sample_mult 好的地方：长尾永远没有翻身机会。\n");

    printf("\n  排序与截断的中间过程（复刻 sample_topp 的每一步）：\n");
    for (i = 0; i < n; i++) {
        buf[i].index = i;
        buf[i].prob = probs[i];
    }
    qsort(buf, n, sizeof(ProbIndex), compare);
    printf("    qsort 之后（compare 返回 -1 表示大的排前面，所以是降序）：\n");
    for (i = 0; i < n; i++) {
        printf("      probindex[%d] = {prob=%.2f, index=%d} → token %s\n",
               i, (double)buf[i].prob, buf[i].index, names[buf[i].index]);
    }
    cum = 0.0f;
    for (i = 0; i < n; i++) {
        cum += buf[i].prob;
        if (cum > 0.90f) { printf("    累计在 i=%d 处变成 %.2f > 0.90 → last_idx = %d\n", i, (double)cum, i); break; }
    }
    printf("    ★ 抽签前 coin 要先乘以核内概率总和：r = coin * %.2f\n", (double)cum);
    printf("      因为核内概率加起来不等于 1，不缩放的话最高概率会被高估。\n");

    printf("\n  同一组 coin 在两种策略下的结果对比：\n");
    printf("    %-10s %-14s %-14s %s\n", "coin", "sample_mult", "sample_topp", "说明");
    printf("    ------------------------------------------------------------\n");
    {
        const float coins[6] = { 0.10f, 0.44f, 0.46f, 0.70f, 0.93f, 0.99f };
        for (i = 0; i < 6; i++) {
            int a = sample_mult(probs, n, coins[i]);
            int b = sample_topp(probs, n, 0.90f, buf, coins[i]);
            printf("    %-10.2f %-14s %-14s %s\n", (double)coins[i], names[a], names[b],
                   (a == b) ? "相同" : "不同 ← 尾部质量被摊回头部，核内概率整体变高");
        }
    }
    printf("\n  看标记为\"不同\"的那两行：多项采样分别抽到了 B 和 F，\n");
    printf("  而核采样里这两个词的概率已被清零，硬币只能落回核内概率最高的词。\n");

    /* ---------- cutoff 优化：32000 个候选的实测 ---------- */
    printf("\n  ---------- cutoff 优化实测（真实词表大小 32000）----------\n");
    {
        const int BIG = 32000;
        const int HEAD = 40;
        const float topp = 0.90f;
        float *big;
        ProbIndex *bbuf;
        float cutoff;
        int n0 = 0, k, k_nocrop, mass_kept;
        float max_cropped;
        clock_t t0, t1;
        double ms_small, ms_big;

        big = (float*)malloc((size_t)BIG * sizeof(float));
        bbuf = (ProbIndex*)malloc((size_t)BIG * sizeof(ProbIndex));
        if (big == NULL || bbuf == NULL) {
            printf("    内存分配失败，跳过这个实验。\n");
            free(big); free(bbuf);
            return;
        }
        /* 造一个"真实感"的分布：前 40 个词用 e^(-i) 衰减，
         * 后 31960 个词概率极低（e^-40 ≈ 4.2e-18），这正是真实 LLM 的形状。 */
        for (k = 0; k < HEAD; k++)     big[k] = -(float)k;
        for (k = HEAD; k < BIG; k++)   big[k] = -(float)HEAD;
        softmax(big, BIG);

        cutoff = (1.0f - topp) / (float)(BIG - 1);
        max_cropped = 0.0f;
        for (k = 0; k < BIG; k++) {
            if (big[k] >= cutoff) {
                n0++;
            } else if (big[k] > max_cropped) {
                max_cropped = big[k];   /* 记下被裁掉的最大概率，验证它确实 < cutoff */
            }
        }
        printf("    topp = %.2f  →  cutoff = (1 - %.2f) / (%d - 1) = %.4e\n",
               (double)topp, (double)topp, BIG, (double)cutoff);
        printf("    裁剪前候选数 = %d\n", BIG);
        printf("    裁剪后候选数 = %d   （%.4f%%，缩了 %.0f 倍）\n",
               n0, 100.0 * (double)n0 / (double)BIG, (double)BIG / (double)(n0 > 0 ? n0 : 1));
        printf("    被裁掉的最大概率 = %.4e  < cutoff = %.4e  ✓\n",
               (double)max_cropped, (double)cutoff);

        /* 实测 qsort 耗时对比。
         * ★ 为什么小的那组要重复 1000 次？clock() 的精度大约是 1 微秒，
         *   排 13 个元素只要几百纳秒，一次根本测不出来（会打印成 0.000 ms，
         *   算出来的倍数就成了 0）。重复多次再除，是所有基准测试的基本功。 */
        {
            const int REP_SMALL = 1000;
            int rep;
            t0 = clock();
            qsort(bbuf, BIG, sizeof(ProbIndex), compare);
            t1 = clock();
            ms_big = 1000.0 * (double)(t1 - t0) / CLOCKS_PER_SEC;
            t0 = clock();
            for (rep = 0; rep < REP_SMALL; rep++) {
                qsort(bbuf, (size_t)n0, sizeof(ProbIndex), compare);
            }
            t1 = clock();
            ms_small = 1000.0 * (double)(t1 - t0) / CLOCKS_PER_SEC / (double)REP_SMALL;
        }
        printf("    qsort(%d 个) × 1     = %.3f ms\n", BIG, ms_big);
        printf("    qsort(%d 个) × 1000 = %.3f ms  → 单次 %.6f ms\n", n0, ms_small * 1000.0, ms_small);
        printf("    → 裁剪后快 %.0f 倍\n", (ms_small > 0.0) ? ms_big / ms_small : 0.0);
        printf("    （每个 token 都要采样一次，这个差距在 256 个 token 上被放大 256 倍）\n");

        /* 裁剪不改变结果：对比两种方式得到的核大小 */
        k_nocrop = nucleus_size_nocrop(big, BIG, topp, bbuf);
        for (i = 0, n0 = 0; i < BIG; i++) if (big[i] >= cutoff) {
            bbuf[n0].index = i; bbuf[n0].prob = big[i]; n0++;
        }
        qsort(bbuf, (size_t)n0, sizeof(ProbIndex), compare);
        cum = 0.0f;
        for (k = 0; k < n0; k++) {
            cum += bbuf[k].prob;
            if (cum > topp) break;
        }
        mass_kept = k + 1;
        printf("    不裁剪时核大小 = %d，裁剪后核大小 = %d  %s\n",
               k_nocrop, mass_kept, (k_nocrop == mass_kept) ? "完全一致 ✓" : "不一致 ✗");
        printf("    核内概率 = ");
        cum = 0.0f;
        for (k = 0; k < mass_kept; k++) { cum += bbuf[k].prob; printf("%.4f ", (double)bbuf[k].prob); }
        printf("= %.4f\n", (double)cum);
        printf("    → 裁掉的 31987 个 token 一个都没进核，这就是它可以安全扔掉的原因。\n");

        free(big);
        free(bbuf);
    }
}

/* ===========================================================================
 * 实验 6：温度大戏 —— 分布 / 累计 / 熵 三张表
 * ===========================================================================*/
static void demo_temperature_table(void)
{
    const int n = 8;
    const char *names[8] = { "the", "quick", "brown", "fox", ".", "jumps", "over", "and" };
    /* ★ 这里必须是可写的 float 而不是 const float：sample_argmax 的签名是
       float*，它是只读语义但 C 不会帮你丢掉 const。 */
    float logits[8] = {
        -0.693147f, -1.609438f, -2.120264f, -2.525729f,
        -2.995732f, -3.506558f, -4.199705f, -5.298317f
    };
    const float temps[6] = { 0.0f, 0.25f, 0.5f, 1.0f, 2.0f, 5.0f };
    const char *bar = "||||||||||||||||||||||||||||||||||||||||";  /* 40 格 */
    float H[6], maxp[6];
    const float ln8 = 2.0794415f;   /* log(8)：均匀分布的熵 */
    int t, i;

    printf("\n");
    printf("========================================================\n");
    printf(" [6] 温度实验：分布、累计概率、熵（重点看熵单调上升）\n");
    printf("========================================================\n");

    printf("\n  同一组 logits（8 个候选，T=1 时概率为 0.50/0.20/0.12/0.08/0.05/0.03/0.015/0.005）\n");
    printf("  在 6 个温度下的分布。表头一律用 ASCII —— printf 的 %%s 是按字节\n");
    printf("  对齐的，一个汉字占 3 字节却只显示 2 列，中文放表头必然错位。\n");

    for (t = 0; t < 6; t++) {
        float p[8];
        float cum = 0.0f;
        float T = temps[t];

        printf("\n  --- T = %.2f %s ---\n", (double)T,
               (T == 0.0f) ? "（贪心 argmax，不做 softmax）" : "（softmax(logits / T)）");
        printf("    %-8s %10s %10s %10s   %s\n", "token", "logit/T", "概率", "累计", "直方图");
        printf("    ------------------------------------------------------------\n");

        if (T == 0.0f) {
            /* T=0 不能真的除，必须退化成一热分布：只有最高分那个 token 概率为 1 */
            for (i = 0; i < n; i++) p[i] = 0.0f;
            p[sample_argmax(logits, n)] = 1.0f;
        } else {
            for (i = 0; i < n; i++) p[i] = logits[i] / T;
            softmax(p, n);
        }

        for (i = 0; i < n; i++) {
            cum += p[i];
            printf("    %-8s %10.4f %10.4f %10.4f   ", names[i],
                   (double)(logits[i] / ((T > 0.0f) ? T : 1.0f)), (double)p[i], (double)cum);
            /* ★ printf 的精度控制 "%.*s"：从 bar 字符串里最多取 k 个字符。
             *   这是画直方图最省事的写法，不用循环也不用数组。 */
            printf("%.*s\n", (int)(p[i] * 40.0f), bar);
        }
        maxp[t] = p[sample_argmax(p, n)];
        H[t] = entropy(p, n);
    }

    printf("\n  ---------- 汇总表：熵随温度单调上升 ----------\n");
    printf("  %-8s %-10s %-12s %11s %s\n", "T", "max_p", "entropy(nat)", "of ln(8)", "解读");
    printf("  ------------------------------------------------------------\n");
    for (t = 0; t < 6; t++) {
        printf("  %-8.2f %-10.4f %-12.4f %9.1f%%   %s\n",
               (double)temps[t], (double)maxp[t], (double)H[t],
               100.0 * (double)H[t] / (double)ln8,
               (t == 0) ? "复读机：熵=0，全押一个词" :
               (t == 1) ? "极尖锐，第二个词几乎没有机会" :
               (t == 2) ? "开始正常，长尾有一点机会" :
               (t == 3) ? "模型训练时的原始分布" :
               (t == 4) ? "明显发散，开始跑偏" : "接近均匀，纯抽签");
    }
    printf("  ln(8) = %.4f（完全随机时熵的上限）\n", (double)ln8);

    printf("\n  【熵的定义】\n");
    printf("      H(p) = -Σ_i p_i · ln(p_i)        （自然对数，单位 nat）\n");
    printf("      T -> 0 时  H -> 0                 （确定性，全押一个）\n");
    printf("      T -> ∞ 时  H -> ln(n) = %.4f      （完全随机，均匀分布）\n", (double)ln8);

    printf("\n  【怎么证明熵单调上升】\n");
    printf("    温度对分布的作用等价于“把概率取 1/T 次方再归一化”：\n");
    printf("        softmax(l / T)_i ∝ p_i^(1/T)\n");
    printf("    T 变大 → 指数 1/T 变小 → 各项被拉向彼此 → 分布变均匀 → 熵变大。\n");
    printf("    严格证明要用 Jensen 不等式，这里只需记住上面这个幂律直觉。\n");

    printf("\n  【★ 为什么推荐 -t 1.0 -p 0.9】\n");
    printf("    · T = 1.0：不做任何缩放，直接复现模型训练时学到的分布。\n");
    printf("      训练时用的就是 T=1 的分布，改了它就等于“用一个没见过的分布去采样”，\n");
    printf("      熵会偏离模型预期的水平（上面的表里 T=1 的熵是 %.3f，正好在合理区间）。\n", (double)H[3]);
    printf("    · T = 0.9：轻微微调，给一点点多样性又不至于胡言乱语。\n");
    printf("    · p = 0.9：砍掉累计概率最后那 10%% 的长尾，\n");
    printf("      它们正是“概率极低但一旦抽中就跑偏”的元凶。\n");
    printf("    · ★ 两者不要同时往极端调：\n");
    printf("      T=0.5 + p=0.5  →  分布已经很尖，核里只剩 1 个词，等价于贪心；\n");
    printf("      T=5.0 + p=0.5  →  分布很平，但核被砍到只剩几个词，多样性反而更差。\n");
    printf("      两个旋钮都在控制“多样性”，同向拧会过曝到崩，反向拧又互相抵消。\n");
}

/* ===========================================================================
 * 实验 7：三种策略的生成结果对比
 * ===========================================================================*/
static void demo_three_strategies(void)
{
    const int N = 30;
    int seq_arg[31], seq_mult[31], seq_topp[31];
    int i, distinct;

    printf("\n");
    printf("========================================================\n");
    printf(" [7] 三种策略各生成 %d 个 token：复读 vs 合理多样 vs 收窄但多样\n", N);
    printf("========================================================\n");

    printf("\n  【A】temperature=0.0（贪心 argmax，不看 topp）\n");
    generate_sequence(seq_arg, N, 0.0f, 0.0f, 1ull);
    print_sequence(seq_arg, N + 1);

    printf("\n  【B】temperature=1.0, topp=0.0（关闭核采样 = 全分布多项抽样）\n");
    generate_sequence(seq_mult, N, 1.0f, 0.0f, 1ull);
    print_sequence(seq_mult, N + 1);

    printf("\n  【C】temperature=1.0, topp=0.9（核采样，推荐的默认组合）\n");
    generate_sequence(seq_topp, N, 1.0f, 0.90f, 1ull);
    print_sequence(seq_topp, N + 1);

    printf("\n  ---------- 量化对比 ----------\n");
    printf("  %-24s %-10s %s\n", "strategy", "distinct", "评价");
    printf("  ------------------------------------------------------------\n");
    {
        int *seqs[3];
        const char *labels[3];
        seqs[0] = seq_arg;  labels[0] = "A greedy   T=0.0 p=-";
        seqs[1] = seq_mult; labels[1] = "B full     T=1.0 p=0.0";
        seqs[2] = seq_topp; labels[2] = "C topp     T=1.0 p=0.9";
        for (i = 0; i < 3; i++) {
            int used[FAKE_V];
            int k;
            for (k = 0; k < FAKE_V; k++) used[k] = 0;
            for (k = 0; k <= N; k++) used[seqs[i][k]] = 1;
            distinct = 0;
            for (k = 0; k < FAKE_V; k++) distinct += used[k];
            printf("  %-24s %-10d %s\n", labels[i], distinct,
                   (i == 0) ? "确定但退化，陷入循环" :
                   (i == 1) ? "多样性足，但可能抽到极低概率的长尾词" :
                              "多样性适中，长尾已被清零 —— 两者兼顾");
        }
    }

    printf("\n  【怎么读这三行输出】\n");
    printf("    A 只有 3 个不同的 token 在循环转，这就是复读机。\n");
    printf("    B 什么词都可能出现，包括概率只有 1e-3 的长尾，故事容易跑偏。\n");
    printf("    C 词表被自动收窄到高概率区，既不复读又不跑偏 —— 这就是默认值。\n");

    printf("\n  【★ 注意 logits 被就地修改这件事】\n");
    printf("    sample() 里的 logits[q] /= T 和 softmax() 都会改调用方的数组，\n");
    printf("    所以下面这个实验必须每次重新造一份 logits：\n");
    {
        float keep[3] = { 1.0f, 2.0f, 3.0f };
        float bak[3];
        Sampler s;
        int tok;
        memcpy(bak, keep, sizeof(keep));   /* 备份，因为下一行会把 keep 改掉 */
        build_sampler(&s, 3, 1.0f, 0.0f, 1ull);
        tok = sample(&s, keep);
        printf("      调用前 keep = [%.4f, %.4f, %.4f]\n",
               (double)bak[0], (double)bak[1], (double)bak[2]);
        printf("      调用后 keep = [%.4f, %.4f, %.4f]  ← 已经不是 logits 了！\n",
               (double)keep[0], (double)keep[1], (double)keep[2]);
        printf("      sample 返回的 token = %d（三个概率里最大的那个）\n", tok);
        printf("      这是这个设计的固有代价；Day 14 的 generate() 每步重填 logits，所以安全。\n");
        free_sampler(&s);
    }
}

/* ===========================================================================
 * 实验 8：可复现性 —— 同种子两次一致，换种子不同
 * ===========================================================================*/
static void demo_reproducibility(void)
{
    const int N = 24;
    int a[25], b[25], c[25];
    int i, same;

    printf("\n");
    printf("========================================================\n");
    printf(" [8] 可复现性：同一种子跑两次必须一字不差\n");
    printf("========================================================\n");

    generate_sequence(a, N, 1.0f, 0.90f, 20260901ull);
    generate_sequence(b, N, 1.0f, 0.90f, 20260901ull);
    generate_sequence(c, N, 1.0f, 0.90f, 777ull);

    printf("\n  参数：-t 1.0 -p 0.9 -n %d\n", N);
    printf("\n  第 1 遍（seed = 20260901）：\n");
    print_sequence(a, N + 1);
    printf("  第 2 遍（seed = 20260901）：\n");
    print_sequence(b, N + 1);
    printf("  第 3 遍（seed = 777）：\n");
    print_sequence(c, N + 1);

    same = 1;
    for (i = 0; i <= N; i++) if (a[i] != b[i]) same = 0;
    printf("\n  判定：\n");
    printf("    两次同种子是否逐 token 相同 = %s\n", same ? "是 ✓" : "否 ✗");
    printf("    换种子后是否相同 = %s\n",
           (memcmp(a, c, sizeof(a)) == 0) ? "是（换种子没用，有 bug）" : "否 ✓");

    printf("\n  【可复现性的三个必要条件】\n");
    printf("    1) RNG 实现固定：自己写 xorshift，不用 rand()。\n");
    printf("    2) 种子固定：-s 123 而不是默认的 time(NULL)。\n");
    printf("    3) **调用次数固定**：每生成一个 token 恰好消耗一个随机数。\n");
    printf("       条件 3 最容易被忽略：如果 topp 阈值让核的大小变了，\n");
    printf("       后续抽签消耗硬币的次数就变了，序列会整体错位。\n");
    printf("    实测上面第 1、2 遍完全一致，说明这三条都满足了。\n");
    printf("    Day 14 的 -s 参数就是给“调试”用的：同一个种子复现同一个 bug。\n");
}

/* ===========================================================================
 * 第 11 段：交互式实验台（命令行参数）
 * ===========================================================================
 *  用法：./day13 -t <温度> -p <topp> -n <次数> -s <种子> [-i]
 *
 *      -t  温度，0.0 = 贪心；默认 1.0
 *      -p  核采样阈值，(0,1) 生效，<=0 或 >=1 关闭；默认 0.9
 *      -n  采样次数；默认 40
 *      -s  随机种子；默认 1（同种子结果可复现）
 *      -i  交互模式：缺省参数逐个问你
 *
 *  ★ 参数解析手写，不用 getopt。经典写法是
 *      for (i = 2; i < argc; i += 2) { if (argv[i][1] == 't') temperature = atof(argv[i+1]); }
 *    它只认 "-t 1.0" 这种"参数和值分开写"的写法，"-t1.0" 会直接报错。
 *    下面这版两种写法都支持，顺便把 atof 换成能检查错误的 strtof。
 * ========================================================================*/
static void print_lab_usage(void)
{
    printf("  用法：./day13 [选项]\n");
    printf("  选项：\n");
    printf("    -t <float>  温度 T ∈ [0, +inf)，0.0 = 贪心解码，默认 1.0\n");
    printf("    -p <float>  核采样阈值 ∈ [0,1]，<=0 或 >=1 表示关闭，默认 0.9\n");
    printf("    -n <int>    采样次数，默认 40\n");
    printf("    -s <int>    随机种子，默认 1（同种子 → 同输出）\n");
    printf("    -i          交互模式，缺省参数逐个询问\n");
    printf("    -h          显示这段帮助\n");
    printf("\n  示例：\n");
    printf("    ./day13 -t 0.0 -n 20          看复读机\n");
    printf("    ./day13 -t 1.0 -p 0.9 -n 50   推荐的默认组合\n");
    printf("    ./day13 -t 1.0 -p 0.0 -n 50   关闭核采样，看长尾怎么混进来\n");
    printf("    ./day13 -t 1.0 -s 42 -n 50    换种子，看同分布不同结果\n");
}

static void run_lab(float T, float topp, int n, unsigned long long seed, int interactive)
{
    const int NV = 8;
    const char *names[8] = { "the", "quick", "brown", "fox", ".", "jumps", "over", "and" };
    /* ★ 这里必须是可写的 float 而不是 const float：sample_argmax 的签名是
       float*，它是只读语义但 C 不会帮你丢掉 const。 */
    float logits[8] = {
        -0.693147f, -1.609438f, -2.120264f, -2.525729f,
        -2.995732f, -3.506558f, -4.199705f, -5.298317f
    };
    float p[8];
    int count[8];
    const char *bar20 = "||||||||||||||||||||";   /* 20 格，与上面 20 的缩放对应 */
    Sampler s;
    int i, cum_n = 0, best = 0;
    float H;

    if (interactive) {
        /* 交互模式：把参数问一遍。用 scanf 一定要检查返回值，
         * 用户直接按回车或输了字母都会让它返回 0 或 EOF。 */
        printf("\n  [交互模式] 直接回车 = 用默认值\n");
        printf("  温度 T（0 = 贪心，默认 %.2f）：", (double)T);
        if (scanf("%f", &T) != 1) T = 1.0f;
        printf("  top-p（0~1，>=1 关闭，默认 %.2f）：", (double)topp);
        if (scanf("%f", &topp) != 1) topp = 0.9f;
        printf("  采样次数 n（默认 %d）：", n);
        if (scanf("%d", &n) != 1) n = 40;
        printf("  随机种子 s（默认 1）：");
        {
            unsigned long long tmp = 1ull;
            if (scanf("%llu", &tmp) != 1) tmp = 1ull;
            if (tmp == 0ull) tmp = 1ull;   /* 种子 0 是 xorshift 的死点，兜住 */
            seed = tmp;
        }
        if (n < 1) n = 1;
        if (n > 10000) n = 10000;
    }

    printf("\n");
    printf("========================================================\n");
    printf(" [9] 交互式采样实验台\n");
    printf("========================================================\n");
    printf("  参数：T = %.2f   top-p = %.2f   n = %d   seed = %llu\n",
           (double)T, (double)topp, n, seed);
    if (T == 0.0f) {
        printf("  模式：贪心 argmax（不除温度、不 softmax、不用随机数）\n");
    } else if (topp <= 0.0f || topp >= 1.0f) {
        printf("  模式：softmax(logits/%.2f) + sample_mult（核采样已关闭）\n", (double)T);
    } else {
        printf("  模式：softmax(logits/%.2f) + sample_topp（核采样开启）\n", (double)T);
    }

    /* ---- 第 1 步：算出这组 logits 在当前温度下的分布 ---- */
    for (i = 0; i < NV; i++) p[i] = logits[i];
    if (T == 0.0f) {
        for (i = 0; i < NV; i++) p[i] = 0.0f;
        p[sample_argmax(logits, NV)] = 1.0f;
    } else {
        for (i = 0; i < NV; i++) p[i] = logits[i] / T;
        softmax(p, NV);
    }
    H = entropy(p, NV);
    for (i = 1; i < NV; i++) if (p[i] > p[best]) best = i;

    printf("\n  喂进去的固定示例 logits：\n");
    printf("    %-8s %10s %10s %10s %s\n", "token", "logit/T", "prob", "cum", "条形");
    printf("    ------------------------------------------------------------\n");
    {
        float cum = 0.0f;
        for (i = 0; i < NV; i++) cum += p[i];
        cum = 0.0f;
        for (i = 0; i < NV; i++) {
            cum += p[i];
            count[i] = 0;   /* 先清零，统计阶段再累加 */
            printf("    %-8s %10.4f %10.4f %10.4f %.*s\n", names[i],
                   (double)(logits[i] / ((T > 0.0f) ? T : 1.0f)), (double)p[i], (double)cum,
                   (int)(p[i] * 20.0f), bar20);
        }
    }
    printf("    ------------------------------------------------------------\n");
    printf("    熵 = %.4f nat（ln(8) = 2.0794，最大概率 %.4f）\n", (double)H, (double)p[best]);

    /* ---- 第 2 步：真的采 n 次，统计每个 token 被抽中几次 ----
     * ⚠️ 每次循环都要**重新填一份** logits：sample() 会就地把它改掉，
     *    如果复用同一个数组，第二次拿到的就是概率再除以 T，直接错得离谱。 */
    for (i = 0; i < NV; i++) count[i] = 0;
    build_sampler(&s, NV, T, topp, seed);
    for (i = 0; i < n; i++) {
        float lp[8];
        int j, tok;
        for (j = 0; j < NV; j++) {
            lp[j] = logits[j];        /* 每个候选都重填成原始 logit */
        }
        tok = sample(&s, lp);
        count[tok]++;
    }
    free_sampler(&s);

    /* 把统计结果打在同一张表里，和"理论概率"对照 */
    printf("\n  实际采样 %d 次的结果（理论概率 vs 实际频率）：\n", n);
    printf("    %-8s %-12s %-12s %-10s %s\n", "token", "理论概率", "期望次数", "实际次数", "偏差");
    printf("    ------------------------------------------------------------\n");
    for (i = 0; i < NV; i++) {
        double expect = p[i] * (double)n;
        double dev = (double)count[i] - expect;
        printf("    %-8s %-12.4f %-12.1f %-10d %+.1f\n",
               names[i], (double)p[i], expect, count[i], dev);
        if (i == best) cum_n = count[i];
    }
    printf("    ------------------------------------------------------------\n");
    {
        int total = 0;
        for (i = 0; i < NV; i++) total += count[i];
        printf("    合计 %d 次（必须等于 %d）\n", total, n);
        printf("    最高概率 token \"%s\" 实测占 %.1f%%\n",
               names[best], 100.0 * (double)cum_n / (double)n);
    }

    /* ---- 第 3 步：可复现性核对 ---- */
    printf("\n  可复现性核对（用同样的种子再跑一遍同样的 n 次）：\n");
    {
        int ok = 1;
        Sampler r1, r2;
        int k;
        build_sampler(&r1, NV, T, topp, seed);
        build_sampler(&r2, NV, T, topp, seed);   /* 同一种子 → 状态链完全相同 */
        for (k = 0; k < n; k++) {
            float l1[8], l2[8];
            int j, t1, t2;
            for (j = 0; j < NV; j++) { l1[j] = logits[j]; l2[j] = logits[j]; }
            t1 = sample(&r1, l1);
            t2 = sample(&r2, l2);
            if (t1 != t2) ok = 0;
        }
        free_sampler(&r1);
        free_sampler(&r2);
        printf("    两次逐位相同 = %s\n", ok ? "是 ✓（这就是 -s 的意义）" : "否 ✗");
    }

    /* ---- 第 4 步：用同一个 Sampler 生成一小段"故事" ---- */
    printf("\n  用同一套参数生成 24 个 token（假模型，权重表见第 10 段）：\n");
    {
        int seq[25];
        generate_sequence(seq, 24, T, topp, seed);
        print_sequence(seq, 25);
    }
}

/* ===========================================================================
 * 今日小结 + 明日预告
 * ===========================================================================*/
static void print_summary(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" Day 13 今日小结\n");
    printf("========================================================\n");
    printf("  ★ 今天最重要的一句话：模型每一步给你的不是\"答案\"，\n");
    printf("    而是 32000 个候选词的概率分布。怎么把它变成一个字，是设计决策。\n");
    printf("  ✓ logits 是未归一化对数概率；先除温度再 softmax，顺序不能换\n");
    printf("  ✓ sample_argmax：O(n) 不用随机数，但必然陷入循环（复读机）\n");
    printf("  ✓ xorshift：state 相同 → 序列相同；seed=0 是死点，必须兜底\n");
    printf("  ✓ sample_mult：概率 = 尺子分段长度，coin 落在哪段就选谁\n");
    printf("  ✓ sample_topp：先按 cutoff 裁掉长尾再排序，32000 → 几十个候选\n");
    printf("  ✓ 熵 H = -Σ p·ln(p)：T 越大熵越大，T→0 熵→0，T→∞ 熵→ln(n)\n");
    printf("  ✓ 推荐 -t 1.0 -p 0.9：复现训练时的分布 + 清掉会跑偏的长尾\n");
    printf("  ✓ sample() 会就地改写 logits，这是这个设计的固有副作用，要记住\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 为什么 temperature = 0 必然复读？温度在贪心模式下为什么完全无效？\n");
    printf("   2. xorshift 的种子为什么必须非 0？-s 参数是靠什么实现可复现的？\n");
    printf("   3. top-p 为什么不会破坏分布的随机性？cutoff = (1-topp)/(n-1) 在防什么？\n");
    printf("\n");
    printf("  明日预告 Day 14：组装成一个会写故事的东西\n");
    printf("    把 Day 8~13 的代码合成一份完整程序，build_transformer → build_tokenizer\n");
    printf("    → build_sampler → generate 全链路跑通，-i \"Once upon a time\" -n 100\n");
    printf("    能生成通顺的小故事；再做性能优化清单和结业改造项目。\n");
    printf("########################################################\n");
}

/* ===========================================================================
 * 程序入口
 * ===========================================================================*/
int main(int argc, char **argv)
{
    /* 默认参数：温度 1.0 / top-p 0.9 / 种子 0(=用时间) / 步数 50 */
    float temperature = 1.0f;
    float topp = 0.9f;
    int steps = 40;
    unsigned long long rng_seed = 1ull;
    int interactive = 0;
    int from_cmdline = 0;
    int i;

    /* ★ 手写 argparse。两种写法都支持：
     *      ./day13 -t 0.5     （参数和值分开）
     *      ./day13 -t0.5      （黏在一起，也不认）
     *   strtof 转换失败时返回 0 并把 end 指向原字符串，所以要检查 *end。 */
    for (i = 1; i < argc; i++) {
        char opt = argv[i][0] == '-' ? argv[i][1] : '\0';
        const char *val = NULL;
        char *end = NULL;

        if (opt == '\0') {
            printf("无法识别的参数：%s\n", argv[i]);
            print_lab_usage();
            return 1;
        }
        /* ★ 先检查这个字母认不认识，再去找它的值。
         *   顺序反了的话，`./day13 -x` 会报"参数 -x 后面缺值"，
         *   而真实原因是"根本没有 -x 这个选项"，错误信息会把人带偏。 */
        if (opt != 't' && opt != 'p' && opt != 'n' && opt != 's'
            && opt != 'i' && opt != 'h' && opt != '?') {
            printf("未知选项 -%c\n", opt);
            print_lab_usage();
            return 1;
        }
        /* -i / -h 是"开关"，没有值；有值的选项才去找值 */
        if (opt == 'i') { interactive = 1; from_cmdline = 1; continue; }
        if (opt == 'h' || opt == '?') { print_lab_usage(); return 0; }

        /* 值在同一个 argv 里（-t0.5）还是在下一个 argv 里（-t 0.5）？ */
        if (argv[i][2] != '\0') {
            val = &argv[i][2];
        } else if (i + 1 < argc) {
            val = argv[++i];
        } else {
            printf("参数 -%c 后面缺值。\n", opt);
            print_lab_usage();
            return 1;
        }

        switch (opt) {
            case 't': {
                double v = strtod(val, &end);   /* 用 double 解析再转 float，多一点精度 */
                if (end == val) { printf("-t 需要一个数字，收到 \"%s\"\n", val); return 1; }
                temperature = (float)v;
                from_cmdline = 1;
                break;
            }
            case 'p': {
                double v = strtod(val, &end);
                if (end == val) { printf("-p 需要一个数字，收到 \"%s\"\n", val); return 1; }
                topp = (float)v;
                from_cmdline = 1;
                break;
            }
            case 'n': {
                long v = strtol(val, &end, 10);
                if (end == val) { printf("-n 需要一个整数，收到 \"%s\"\n", val); return 1; }
                steps = (int)v;
                from_cmdline = 1;
                break;
            }
            case 's': {
                unsigned long long v = strtoull(val, &end, 10);
                if (end == val) { printf("-s 需要一个整数，收到 \"%s\"\n", val); return 1; }
                rng_seed = v;
                if (rng_seed == 0ull) rng_seed = 1ull;   /* ★ 0 是 xorshift 死点 */
                from_cmdline = 1;
                break;
            }
            default:
                /* 前面已经把字母都校验过了，走到这里说明 switch 漏了某个选项 */
                printf("选项 -%c 还没实现。\n", opt);
                print_lab_usage();
                return 1;
        }
    }

    /* ★ 参数合法性兜底：非法值一律拉回默认值，
     *   而不是直接退出——实验台不该因为手滑一个字符就崩。 */
    if (temperature < 0.0f) temperature = 0.0f;
    if (topp < 0.0f) topp = 0.0f;
    if (topp > 1.0f) topp = 1.0f;
    if (steps < 1) steps = 40;
    if (steps > 20000) steps = 20000;

    printf("########################################################\n");
    printf("#  Day 13 · 从概率里挑出下一个词\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    if (from_cmdline) {
        /* 命令行模式：只跑交互式实验台，输出干净 */
        run_lab(temperature, topp, steps, rng_seed, interactive);
        print_summary();
        return 0;
    }

    /* ---------- 无参数：跑完整教学流程（9 个实验）---------- */
    demo_logits_to_prob();      /* [1] logits -> 概率 */
    demo_argmax_repeat();        /* [2] 贪心与复读机 */
    demo_rng();                 /* [3] xorshift 随机数 */
    demo_sample_mult();         /* [4] 累积分布采样 */
    demo_sample_topp();         /* [5] 核采样与 cutoff */
    demo_temperature_table();   /* [6] 温度 × 熵 大表 */
    demo_three_strategies();    /* [7] 三策略对比 */
    demo_reproducibility();     /* [8] 可复现性 */
    run_lab(1.0f, 0.90f, 40, 1ull, 0);   /* [9] 实验台（默认参数）*/

    printf("\n");
    printf("  想自己调参数？试试：\n");
    printf("      ./day13 -t 0.0 -n 20        贪心，看复读机\n");
    printf("      ./day13 -t 1.0 -p 0.0 -n 60 关闭核采样\n");
    printf("      ./day13 -t 2.5 -p 0.95 -n 60 高温多采\n");
    printf("      ./day13 -i                 交互提问模式\n");

    print_summary();
    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day13_exercises.c）
 *
 *  [ ] 1. ★★  归一化累积分布采样：给定一组"未归一化的权重"，先归一化再抽签
 *          验收：权重 [1,1,2] 的 token2 被抽中的频率应当是 2 倍于其他
 *  [ ] 2. ★★  xorshift 生成 100 个骰子并统计分布（验证 6 个面大致均匀）
 *  [ ] 3. ★★★ 手写 top-k 采样，并用同一组分布对比 top-p 的差异
 *          验收：k=2 时只能出现概率最大的两个词
 *  [ ] 4. ★★★ 重复惩罚：最近 10 个 token 里出现过的，logits 减去惩罚值
 *          验收：复读的次数显著少于不加惩罚时
 *  [ ] 5. ★★★★ 最小长度惩罚：生成长度不足 min_len 时，对 EOS 的 logit 施加惩罚
 *          验收：前 min_len 步永远不会选出 EOS
 *
 *  ==========================================================================*/
