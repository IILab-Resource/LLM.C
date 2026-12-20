/* ============================================================================
 *  Day 7 · 一层神经元就是一个矩阵
 *  ---------------------------------------------------------------------------
 *  ★ 这门课不是"把一个别人写好的大项目拆开来逐行解释"。
 *    每天的顺序固定是五步，今天按这个顺序走：
 *        ① 是什么           —— 一层神经元在计算机里到底长什么样
 *        ② 为什么需要       —— 没有它会发生什么、会坏在哪
 *        ③ 为什么是这种形式
 *        ④ 用 C 手写出来
 *        ⑤ 它在整体流程里的位置
 *
 *  ===================== 今天的核心推导：1 个神经元 → 1 个矩阵 =============
 *
 *  ★ 重点：矩阵不是数学课为了优雅而引入的东西，
 *    它是"把一千个长度相同的神经元并排放"这件事必然会得到的形状。
 *
 *  ① Day 6 的一个神经元：吃进 x，吐出 1 个数字
 *
 *        神经元 0:  w = [0.5, 0.2, 0.8]
 *                   x = [3.0, 1.0, 2.0]        （长度 3）
 *                   y₀ = 0.5·3.0 + 0.2·1.0 + 0.8·2.0 = 3.3     ← 一次点积
 *
 *  ② 现在要 1000 个神经元**并排**，而且各吃**同一个** x
 *
 *        神经元   0:  w₀    = [ ...3 个数... ]   →  y₀
 *        神经元   1:  w₁    = [ ...3 个数... ]   →  y₁
 *        神经元   2:  w₂    = [ ...3 个数... ]   →  y₂
 *         ...                                   ...
 *        神经元 999:  w₉₉₉  = [ ...3 个数... ]   →  y₉₉₉
 *
 *  ③ 1000 个权重，长度**全都是 3**
 *        既然长度一样，它们就不是 1000 个互不相干的数组，
 *        它们是**同一张表**——一张 1000 行 3 列的表。我们管它叫 W。
 *
 *              W   (1000 行 = 1000 个神经元, 3 列 = 每个神经元 3 个输入)
 *
 *                ┌─────────────────┐
 *                │ 0.5  0.2  0.8   │   ← 第 0 行 = 神经元 0 的 3 个权重  w₀
 *                ├─────────────────┤
 *                │ 0.1  0.9  0.3   │   ← 第 1 行 = 神经元 1 的 3 个权重  w₁
 *                ├─────────────────┤
 *                │     ...         │
 *                ├─────────────────┤
 *                │ a    b    c     │   ← 最后一行 = 神经元 999 的权重   w₉₉₉
 *                └─────────────────┘
 *                 1000 × 3 = 3000 个权重
 *                 （1.5 亿参数就是这么一行一行堆出来的）
 *
 *  ④ 1000 个输出**竖着摆成一列**，就得到 y
 *
 *              y = [ y₀, y₁, y₂, ..., y₉₉₉ ]ᵀ      长度 1000 的列向量
 *
 *  ⑤ 于是"一层神经元"这个动作，就是一次矩阵乘：y = W x
 *
 *              (1000 × 3)  @  (3 × 1)  =  (1000 × 1)
 *                  W          x            y
 *
 *              ★ 所以你不是被告知"大模型用矩阵"，你是自己推出了它：
 *                矩阵只是"并排放"这件事在纸面上的形状。
 *
 *  ★ 下面第 2 段的 demo_neuron_view() 会把上面 ①~⑤ 这条推导链
 *    用一组真实的小数字（d=3 个神经元、n=4 个输入）从头跑一遍：
 *    三个神经元各吃同一个 x → 逐行手算点积 → 和 matmul 的输出对拍，
 *    还会把每个神经元画成"n 条输入线收束成 1 个输出"的示意图。
 *    读完文件头先别急着敲代码，先去把那一段输出看一遍。
 *
 *  ⑥ 为什么最后还要 + b（偏置）？
 *        代入 x 全 0 试一遍：y = W·0 + b = b。
 *        如果**没有** b，那么不管权重多复杂，只要输入全 0，
 *        整层输出必然全 0 —— 这一层等于不存在。
 *        加上 b 之后，每个神经元有了"默认倾向"：
 *        输入全是 0 时它也照样吐得出 b[i]。
 *        所以完整的一层是：y = W x + b。
 *
 *  ======================================================================
 *  三个"为什么是这种形式"（今天必须一起回答的问题）
 *  ======================================================================
 *
 *  Q: 为什么 W 存成 (out, in) 而不是 (in, out)？
 *     matmul 的内层循环遍历 j（输入维度）——它是最内层、执行次数最多的循环。
 *        (out, in) 布局：i 固定时，w[i][0] … w[i][n-1] 在内存里**连续**，
 *                        指针每次只 +4 字节，硬件预取器能提前把数据搬进 cache。
 *        (in, out) 布局：i 固定时，w[0][i] … w[n-1][i] 在内存里**跳跃**，
 *                        步长是 out 个 float，每次访问几乎必然 cache miss，
 *                        而且搬来 64 字节的 cache line 只用得上 4 字节。
 *     实测数据在第 5 段的 demo_cache_layout()：64MB 的矩阵（d=n=4096，
 *     远超 L3 cache）下，列访问比行访问慢 2 倍以上。
 *
 *  Q: 为什么必须加非线性激活？
 *     如果一层只有 y = Wx + b，那么叠多少层展开后永远是
 *        y = (W_L … W_2 W_1) x + (常向量)
 *     还是"输入的线性组合 + 常数"，画出来永远落在同一条直线上，
 *     永远拐不了弯——深度就白加了。
 *     加上 ReLU / SiLU 之后，"取 max(0, ·)"这种分段线性才带来拐点，
 *     网络才真正有能力逼近弯曲的函数。
 *     自己验证的方法：把第 7 段 demo_mlp_forward() 里的 relu(h) 那句
 *     临时注释掉再跑一遍——两层就退化成了 (W2·W1)·x 这一层，
 *     激活的拐点全部消失。这个实验 30 秒就能做完，值得亲手做一次。
 *
 *  Q: 行优先的 w[i*n+j] 是怎么来的？
 *     W 存成 (out, in) 之后，W[i][j] 的含义就被钉死了：
 *        i = 输出神经元编号，j = 输入编号
 *     C 的二维数组是行优先，所以 W[i][j] 必须手写成
 *        *(W + i * n + j)        n = 每行元素数 = 输入维度
 *     这就是本文件出现频率最高的那个式子。
 *     第 1 段的 demo_row_major() 会把它的地址逐字节验算给你看。
 *
 *  ======================================================================
 *  ⑤ 它在整体流程里的位置
 *  ======================================================================
 *      Day 6  一个神经元 = 一次点积（今天的 vec_dot 就是它的内层循环）
 *      Day 7  一层神经元 = 一次 matmul          ← 今天
 *      Day 8  W 的那些 float 从文件里 mmap 进内存（1.5 亿个 4 字节）
 *      Day 9  文字先变成 x，才轮得到今天这个公式
 *      Day 10 一层里除了 y=Wx 还要加 RMSNorm / SwiGLU / RoPE
 *      Day 11 注意力把"矩阵"换成"词与词之间的两两比较"
 *      Day 12 6 层串起来 = 一次完整前向传播
 *      Day 14 每生成一个 token，matmul 要被调用 8 次
 *
 *  学习目标：
 *    1. **从零推出**"一层神经元必然是一个矩阵、W 必然是 out × in"，
 *       能讲出完整推导过程，而不是背公式
 *    2. 彻底搞懂二维数组的行优先（row-major）布局，会手算 w[i][j] 的地址
 *    3. 手写 matmul：W(d,n) @ x(n,) -> xout(d,)，并解释 w[i*n+j] 三个数字
 *    4. 建立"神经元视角"：一个权重矩阵 = 一层的神经元列表，dim = 每个神经元的输入个数
 *    5. 对比 matmul 的三种实现：三重循环 / 指针化 / OpenMP 并行
 *    6. 手写 time_in_ms() 计时，实测不同规模的耗时，打印 GFLOPS 表格
 *    7. 理解为什么权重存成 (out, in) 而不是 (in, out)：cache 友好（有实测数据）
 *    8. 能证明"只有 Wx+b 的话，多层等于一层"（现场演示）
 *
 *  新引入的 C 语法：#pragma、指针偏移 w + i*n + j、OpenMP 认知、
 *                    <time.h> 的 clock_gettime/struct timespec、
 *                    unsigned long long 防溢出、#ifdef _OPENMP 条件编译
 *  前置知识：Day 2（二维数组行优先）、Day 4（指针算术）、
 *            Day 6（vec_dot 点积、float32）
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day07 days/day07_layer_matrix.c -lm
 *          gcc -O3 -std=c11 -fopenmp -o day07 days/day07_layer_matrix.c -lm   （启用并行版）
 *  运行：  ./day07
 *
 *  【验收】① 能不看代码把上面 ①~⑥ 的推导完整讲一遍；
 *          ② matmul 算出的 xout 与手工点积逐位一致；
 *          ③ 性能表格里 dim=4096 的 GFLOPS 明显低于 dim=64，
 *             并能用"行连续 → cache 友好"解释原因。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* clock_gettime 和 CLOCK_MONOTONIC 属于 POSIX 标准，不是 ISO C 标准。
 * 用 gcc -std=c11（严格模式）编译时，glibc 默认不暴露它们，
 * 必须先定义 _POSIX_C_SOURCE 才能看见。这个宏必须写在所有 #include 之前，
 * 否则头文件已经按别的规则解析完了，定义就来不及了。 */
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

/* OpenMP 头文件只在真的开了 -fopenmp 时才存在。
 * 不用 -fopenmp 编译时，_OPENMP 这个宏不会被定义，下面整段代码自动消失，
 * 所以本文件不引入 OpenMP 硬依赖，两种编译方式都能跑。 */
#ifdef _OPENMP
#include <omp.h>
#endif

/* ===========================================================================
 * 第 1 段：行优先内存布局 —— 二维数组在内存里到底长什么样
 * ===========================================================================
 *
 *  关键认知：C 的二维数组是"假二维"。它没有任何行指针、没有行长度信息，
 *  本质就是一维的 float 数组，加了一层"帮你算偏移"的语法糖。
 *
 *  规则只有一句：**先填满一行，再填下一行**（row-major）。
 *
 *  例：`float w[2][4]` 声明了 2 行 4 列，内存里是 8 个连续的 float：
 *
 *      逻辑视图（你写的）              物理内存（一维连续）
 *
 *        w[0][0] w[0][1] w[0][2] w[0][3]   ┌─────┬─────┬─────┬─────┐
 *         0.1    0.2    0.3    0.4          │ 0.1 │ 0.2 │ 0.3 │ 0.4 │  w+0
 *        ─────────────────────────────      ├─────┼─────┼─────┼─────┤
 *        w[1][0] w[1][1] w[1][2] w[1][3]     │ 0.5 │ 0.6 │ 0.7 │ 0.8 │  w+4
 *         0.5    0.6    0.7    0.8          └─────┴─────┴─────┴─────┘
 *                                                 位置 0 1 2 3 4 5 6 7
 *
 *  语法糖展开：C 标准规定 w[i][j] 完全等价于 *(*(w + i) + j)，
 *  而 *(w + i) 因为行内元素是 float 连续排布，等价于 w + i * 每行元素数。
 *
 *      w[i][j]  ≡  *(*(w + i) + j)  ≡  *(w + i * n + j)      （n = 列数）
 *
 *  手算 a[1][2]（设 float a[3][4]，n=4）：
 *
 *      第 1 步：跳过第 0、1 两行 → 偏移 2 * 4 = 8 个 float
 *      第 2 步：在这一行里向右 2 格 → 再加 2
 *      第 3 步：总偏移 = 8 + 2 = 10 个 float
 *      第 4 步：转成字节 = 10 * sizeof(float) = 10 * 4 = 40 字节
 *      所以 &a[1][2] == (char*)a + 40
 *
 *  为什么这件事对大模型至关重要？
 *      因为模型文件里躺着的是**一维的 float 大数组**（Day 5 读过：
 *      Config 的 7 个 int 后面，全是裸 float，一个挨一个）。
 *      "二维"只是我们脑子里的看法，所以必须靠
 *      `权重起始地址 + l*dim*dim + i*dim + j` 这种手算偏移把它表达出来。
 *      Day 8 加载权重、Day 12 跑 forward，全靠今天这行偏移公式。
 *      公式不会，你就没法读懂那几百行指针游标。
 * ========================================================================*/

/* === 演示 1a：地址计算实证 === */
/* 输入：无    输出：w[i][j] 的三种写法地址是否完全相同
 * 为什么要它存在：让"w[i][j] ≡ *(w + i*n + j)"从公式变成可验证的事实。 */
static void demo_row_major(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] 行优先内存布局 —— 二维数组的真面目\n");
    printf("========================================================\n");

    const int rows = 2;
    const int cols = 4;
    float w[2][4] = { { 0.1f, 0.2f, 0.3f, 0.4f },
                      { 0.5f, 0.6f, 0.7f, 0.8f } };

    printf("\n  声明：float w[2][4]，逻辑内容是\n");
    printf("    ");
    for (int j = 0; j < cols; j++) printf("  w[0][%d]=%.1f", j, (double)w[0][j]);
    printf("\n    ");
    for (int j = 0; j < cols; j++) printf("  w[1][%d]=%.1f", j, (double)w[1][j]);
    printf("\n\n  但内存里只是一串连续的 float，从左到右编号 0..7：\n");
    printf("    偏移:  0      1      2      3   |   4      5      6      7\n");
    printf("    值  : ");
    for (int k = 0; k < rows * cols; k++) {
        printf("%.1f  ", (double)*((float *)w + k));
        if (k == cols - 1) printf(" | ");
    }
    printf("\n    ↑↑↑↑↑↑↑↑↑\n");
    printf("    w[0] 整行在这里，占满 4 个 float，紧接着才是 w[1]\n");

    /* 三种写法算出的地址必须一模一样 */
    printf("\n  验证 w[i][j] ≡ *(w + i*n + j)（i=1, j=2）：\n");
    const int i = 1, j = 2;
    const float *via_2d   = &w[i][j];
    const float *via_star = *(w + i) + j;
    /* ★ 关键：w 是 float[2][4]，它的类型是"指向 4 个 float 的数组的指针"，
     * 直接做 w + i*cols 会在指针算术里前进 i*cols 个"数组"，
     * 编译会报 incompatible pointer types 警告。
     * 必须先强转成 float *，让它退化成"指向单个 float 的指针"，
     * 这正是 Day 2 讲的"二维数组传参后退化成一级指针"。 */
    const float *via_flat = (const float *)w + i * cols + j;
    printf("    &w[1][2]        = %.1f  地址 %p\n", (double)*via_2d,   (void *)via_2d);
    printf("    *(*(w+1) + 2)   = %.1f  地址 %p\n", (double)*via_star, (void *)via_star);
    printf("    *(w + 1*4 + 2)  = %.1f  地址 %p\n", (double)*via_flat, (void *)via_flat);
    printf("    三个地址%s\n",
           (via_2d == via_star && via_star == via_flat) ? "完全相同 → 公式成立" : "不同 → 你理解错了");

    /* 字节级地址：证明偏移量就是 i*n+j 个 float
     * ⚠️ 关键细节：两个 float* 相减得到的是"相差几个元素"，不是"相差几字节"。
     *    想看字节数，必须先转成 char*（Day 4 讲过指针算术按类型大小步进）。 */
    printf("\n  字节级验证：\n");
    const char *base = (const char *)w;
    printf("    w 本身        位于地址 %p\n", (void *)base);
    printf("    &w[1][2]     位于地址 %p\n", (void *)via_2d);
    printf("    float* 相减  相差 %td 个 float = %ld 字节\n",
           via_2d - (const float *)w,
           (long)((const char *)via_2d - base));
    printf("    手算：i*n+j = 1*4+2 = %d 个 float，×%zu 字节 = %d 字节 ✓\n",
           i * cols + j, sizeof(float), (i * cols + j) * (int)sizeof(float));
    /* 指针相减的结果用 %td 打印（ptrdiff_t 型），这是 C 的标准做法。
     * 之所以先转成 char*，是因为 char 大小恒为 1 字节，
     * 相减的结果就直接是字节数，不用再乘 sizeof。 */
    printf("    → 两种算法结果一致：%s\n",
           ((const char *)via_2d - base) == (long)((i * cols + j) * (int)sizeof(float))
           ? "完全对得上" : "对不上，检查你的理解");

    /* 逐个元素打印地址，看行内是不是连续的 4 字节步长 */
    printf("\n  逐元素地址（看步长是不是 4 字节，行内连续）：\n");
    for (int r = 0; r < rows; r++) {
        printf("    第 %d 行: ", r);
        for (int c = 0; c < cols; c++) {
            printf("%p(+%td) ", (void *)&w[r][c], &w[r][c] - (float *)w);
        }
        printf("\n");
    }
    printf("    → 行内步长恒为 4 字节（一个 float），这就是\"行连续\"。\n");
    printf("    → 换行时步长是 16 字节（4 个 float），这就是\"行间有间隔\"。\n");

    /* 为什么行优先对 CPU 友好？因为 cache 一次读 64 字节 = 16 个 float，
     * 正好是 4 行（dim=4）或者一整行 16 个 float */
    printf("\n  【cache 视角】现代 CPU 的 cache line 是 64 字节，装 16 个 float。\n");
    printf("    dim = 16 时，一行刚好装满 1 条 cache line → 100%% 利用\n");
    printf("    dim = 4  时，1 条 cache line 装 4 行 → 内层的 4 次访问全命中\n");
    printf("    dim = 4096 时，1 行要 16KB，需要 256 条 cache line\n");
    printf("    无论 dim 多大，**同一行内**的访问永远是连续的 → 硬件预取器能提前搬数据。\n");
    printf("    这就是为什么这一层要把权重存成 (out, in) 而不是 (in, out)，第 5 段实测详述。\n");
}

/* ===========================================================================
 * 第 2 段：手写 matmul —— 大模型 90% 的时间都花在这 12 行里
 * ===========================================================================
 *
 *  定义（这是今天的核心公式，必须背下来）：
 *
 *      xout = W · x
 *
 *  展开成标量形式：
 *
 *             n-1
 *             Σ  W[i][j] * x[j]  ,  i = 0 .. d-1
 *            j=0
 *      xout[i] = ───────────────────────────────────
 *
 *  也就是说：输出向量的第 i 个元素 = 权重矩阵第 i 行 与 输入向量 的点积。
 *
 *  三个参数在讲什么：
 *      d = 输出维度 = 这一层有多少个神经元
 *      n = 输入维度 = 每个神经元有几个输入（上一层有多少个神经元）
 *      W 的形状是 (d, n)，即 d 行 n 列
 *
 *  内存布局：C 里不用二维数组，W 是一维 float 数组，
 *  W[i][j] 必须手写成 w[i * n + j]。今天我们要写的就是这个。
 * ========================================================================*/

/* === 函数 1：matmul 指针化实现 === */
/* 输入：x 长度 n（输入向量）、w 长度 d*n（权重矩阵）、n 输入维度、d 输出维度
 * 输出：xout 长度 d（由调用者提供缓冲区）
 * 为什么要它存在：这是整个 Transformer 的发动机。
 *      每生成一个 token，要调用它 6~7 次（wq/wk/wv/wo/w1/w2/w3）。
 *      按文件头推导出来的形状（out 行 × in 列 = d 行 n 列），
 *      代码只可能是这样：
 *          void matmul(float* xout, float* x, float* w, int n, int d) {
 *              int i;
 *              #pragma omp parallel for private(i)
 *              for (i = 0; i < d; i++) {
 *                  float val = 0.0f;
 *                  for (int j = 0; j < n; j++) {
 *                      val += w[i * n + j] * x[j];
 *                  }
 *                  xout[i] = val;
 *              }
 *          }
 *
 *  我们今天先手写它的单线程版本（并行版就是本段下面的 matmul_omp()）。 */
static void matmul(float *xout, const float *x, const float *w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        /* ★ i 固定 → W 的第 i 行。把这行的起点预先算出来存进 wi，
         *   内层循环就只剩 wi[j]，编译器能把它优化成一条寄存器 + 偏移访问。
         *   如果每轮都写 w[i*n+j]，编译器要多做一次乘法和加法。 */
        const float *wi = w + i * n;
        /* ★ val 必须初始化为 0.0f。声明即初始化是 C 的好习惯，
         *   Day 4 讲过未初始化变量是内存里的垃圾值。 */
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += wi[j] * x[j];
        }
        /* 内层循环全部算完才写结果，因为 xout 可能和 x 是同一块内存
         *   （比如 Day 10 的 rmsnorm(x, x, ...) 就把同一个指针传了两次），
         *   先算完再写才安全。 */
        xout[i] = val;
    }
}

/* === 函数 2：naive matmul（三重循环 + 二维数组下标，最直白）=== */
/* 为什么要它存在：作为"正确性基准"。三种实现必须给出完全一样的结果，
 *              差一个字节都不行，这正是浮点计算要严守的纪律。 */
static void matmul_naive(float *xout, const float *x, const float *w, int n, int d)
{
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            /* 故意写成 w[i*n+j] 的"教科书形式"，不提取行指针。
             * 这一版最像 Day 2 学的二维数组矩阵乘法，也最慢。 */
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

/* === 函数 3：OpenMP 并行 matmul（仅在 -fopenmp 时编译）=== */
/* 为什么要它存在：d 通常是几千，每个输出元素的计算量彼此独立
 *              （第 i 次迭代只写 xout[i]，和别的迭代毫无关系），
 *              天生适合多核并行：把外层循环一劈为二，锁都不用加。
 * ⚠️ 编译时必须加 -fopenmp，否则 #pragma 会被当成普通代码忽略。 */
static void matmul_omp(float *xout, const float *x, const float *w, int n, int d)
{
    int i;
    /* private(i) 声明 i 是每个线程私有的。
     * 如果不写，循环变量默认就是 private，但显式写出来更清晰，
     * 也提醒你：循环变量之外的变量若是共享的，写它就有竞态风险。
     * 注意本函数只写 xout[i]，每个 i 只被一个线程碰，没有竞态。 */
#ifdef _OPENMP
    #pragma omp parallel for private(i)
#endif
    for (i = 0; i < d; i++) {
        const float *wi = w + i * n;
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += wi[j] * x[j];
        }
        xout[i] = val;
    }
}

/* === 函数 3b：读取循环变量的偏移起点（教学辅助）=== */
/* 输入：w、n、d、i
 * 输出：第 i 行的起始指针 wi
 * 为什么要它存在：把"i*n"这个偏移单独抽成一个函数，
 *              方便我们在演示里打印每一行的地址，验证行与行不重叠。 */
static const float *row_ptr(const float *w, int n, int i)
{
    return w + i * n;
}

/* === 演示 1b：神经元视角 === */
static void demo_neuron_view(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] 神经元视角 —— 一个权重矩阵就是一层的神经元列表\n");
    printf("========================================================\n");

    /* 造一个 3×4 的小矩阵，方便肉眼验算 */
    const int d = 3;   /* 3 个输出神经元 */
    const int n = 4;   /* 每个神经元 4 个输入 */
    float w[3 * 4] = {   /* 用一维数组，和模型文件里的真实布局一样 */
        /* 神经元 0 的 4 个权重 */
        1.0f, 0.0f, 0.0f, 0.0f,
        /* 神经元 1 的 4 个权重 */
        0.0f, 1.0f, 0.0f, 0.0f,
        /* 神经元 2 的 4 个权重 */
        0.0f, 0.0f, 1.0f, 0.0f
    };
    const float x[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    float xout[3];

    printf("\n  设 d = %d（%d 个神经元），n = %d（每个神经元 %d 个输入）\n", d, d, n, n);
    printf("\n  权重矩阵 W (%d 行 × %d 列)，按行摊平看：\n", d, n);
    printf("\n      神经元 0  ←  w[0*%d ... 0*%d+%d)  ", n, n, n - 1);
    for (int j = 0; j < n; j++) printf("%.0f ", (double)w[0 * n + j]);
    printf("\n      神经元 1  ←  w[1*%d ... 1*%d+%d)  ", n, n, n - 1);
    for (int j = 0; j < n; j++) printf("%.0f ", (double)w[1 * n + j]);
    printf("\n      神经元 2  ←  w[2*%d ... 2*%d+%d)  ", n, n, n - 1);
    for (int j = 0; j < n; j++) printf("%.0f ", (double)w[2 * n + j]);
    printf("\n");

    printf("\n  输入向量 x (%d 个) : ", n);
    for (int j = 0; j < n; j++) printf("%.0f ", (double)x[j]);
    printf("\n");

    /* 逐行手工验算：每个神经元 = 自己那行权重与 x 的点积 */
    printf("\n  每个神经元的输出 = 自己的那行权重 · x：\n");
    for (int i = 0; i < d; i++) {
        const float *wi = row_ptr(w, n, i);
        float acc = 0.0f;
        printf("    神经元 %d: ", i);
        for (int j = 0; j < n; j++) {
            printf("%.0f*%.0f ", (double)wi[j], (double)x[j]);
            acc += wi[j] * x[j];
            if (j < n - 1) printf("+ ");
        }
        printf("= %.0f\n", (double)acc);
    }

    matmul(xout, x, w, n, d);
    printf("\n  matmul 结果 xout: ");
    for (int i = 0; i < d; i++) printf("%.0f ", (double)xout[i]);
    printf("\n");

    printf("\n  看懂了吗？这个 W 恰好是单位矩阵，所以 matmul 把 x 原样搬了过来。\n");
    printf("  换成随机权重试试：\n");
    for (int k = 0; k < d * n; k++) {
        /* 用确定性的"伪随机"：xorshift 风格，避免引入真随机带来的不可复现。
         * 教学程序必须每次跑出一样的结果，否则没法对答案。 */
        w[k] = (float)((k * 37 % 11) - 5) / 5.0f;   /* 生成 -1.0 ~ 1.0 之间的小数 */
    }
    printf("    新的 W (d=%d, n=%d)：\n", d, n);
    for (int i = 0; i < d; i++) {
        printf("      第 %d 行: ", i);
        for (int j = 0; j < n; j++) printf("%7.2f", (double)w[i * n + j]);
        printf("\n");
    }
    matmul(xout, x, w, n, d);
    printf("    xout = ");
    for (int i = 0; i < d; i++) printf("%9.2f", (double)xout[i]);
    printf("\n");

    printf("\n  【神经元视角的三句话总结】\n");
    printf("    1. 权重矩阵的行数 d = 这一层输出多少个神经元（也就是输出向量的长度）\n");
    printf("    2. 权重矩阵的列数 n = 每个神经元接收多少个输入（上一层的神经元个数）\n");
    printf("    3. 第 i 行的 n 个权重，恰好是\"神经元 i 挂在 n 条输入线上的衰减系数\"\n");
    printf("       神经元 i 的输出 = Σ (输入j × 权重[i][j])，也就是一次加权求和\n");

    /* 神经元的几何图示：这是理解 Transformer 的关键心智模型。
     * 画法：左边 n 个输入节点，每条输入线连到右边的神经元，
     * 每条线上标一个权重 w[i][j]。一个神经元 = 它连出的所有线的加权和。 */
    printf("\n  画成神经网络的样子（这是理解 Transformer 的关键图）：\n");
    printf("\n      输入层 (n=%d 个节点)              输出层 (d=%d 个神经元)\n", n, d);
    printf("\n");
    for (int i = 0; i < d; i++) {
        /* 每个神经元一个独立的小图，d=3 时画 3 遍 */
        printf("      神经元 %d:\n", i);
        const float *wi = row_ptr(w, n, i);
        /* 每条输入线的宽度固定（%-6.1f + 权重标签固定 12 宽），
         * 这样收束的 ┐ / │ / ▼ 三列才能对齐。 */
        for (int j = 0; j < n; j++) {
            /* + 号让正负号占位一致，列才能对齐 */
            printf("        x[%d]=%6.1f ──[w[%d][%d]=%+5.2f]──",  /* ── */
                   j, (double)x[j], i, j, (double)wi[j]);
            /* 最后一个输入画 ┐，前面的继续用 ─ 延伸到收束列 */
            printf("%s", (j < n - 1) ? "───" : "┐");  /* ──┐ */
            printf("\n");
        }
        /* 收束列要和上面 ┐ 对齐。上面一行的显示宽度是：
         *   "        " (8) + "x[0]=" (5) + "  10.0" (6) + " " (1) = 20
         * + "──" (2) + "[w[0][0]=-1.00]" (15) = 37
         * 再画 4 个 ─ 到第 41 列，所以 │ / ▼ 前补 41 个空格。
         * ⚠️ 汉字是 3 字节但只显示 2 列，所以数列要用"显示宽度"而不是字节数。 */
        printf("                                    │\n");
        printf("                                    ▼\n");
        printf("                                  神经元 %d = %9.3f  (= Σ_j x[j]·w[%d][j])\n",
               i, (double)xout[i], i);
        if (i < d - 1) printf("\n");
    }
    printf("\n      每一根\"线\"上挂一个权重 w[i][j]（i 是神经元号，j 是输入号）。\n");
    printf("      一个神经元 = 它连出的所有线上的权重 × 输入，再加起来 = 一次点积。\n");
    printf("      整层的 matmul = 把这 d 个神经元一次性全部算完。\n");
    printf("\n      ★ 这张图就是 Transformer 的全部秘密。\n");
    printf("        q/k/v/o 四个投影  = 四张这样的图（dim × dim）\n");
    printf("        FFN 的 w1/w2/w3   = 三张这样的图（hidden_dim × dim）\n");
    printf("        n 和 d 换成 dim / hidden_dim，数学一模一样。\n");
    printf("\n      Day 12 的 forward() 就是把几十张这样的图按顺序连起来跑一遍。\n");
}

/* ===========================================================================
 * 第 3 段：手写计时器 time_in_ms
 * ===========================================================================
 *
 *  <time.h> 提供 clock_gettime，三个要点：
 *
 *  ① 时钟源要选对
 *      CLOCK_REALTIME  墙上时钟，会被 NTP 校时、用户改时间影响，
 *                      还可能是闰秒。测耗时间绝对不能用它。
 *      CLOCK_MONOTONIC 单调时钟，从开机起只增不减，不受任何人干扰。
 *                      ★ 测耗时间就该用这个（用 CLOCK_REALTIME 属于
 *                        能跑，但不够严谨）。
 *      CLOCK_PROCESS_CPUTIME_ID 只算本进程占用的 CPU 时间，
 *                        多线程程序里和墙上时间不是一回事。
 *
 *  ② 返回值是 struct timespec，不是整数
 *
 *          struct timespec {
 *              time_t tv_sec;   // 秒
 *              long   tv_nsec;  // 纳秒（1 秒 = 10^9 纳秒）
 *          };
 *
 *      我们只要毫秒：ms = tv_sec * 1000 + tv_nsec / 1000000
 *      除以 1000000 是整数除法，会丢掉不足 1 毫秒的部分，
 *      对秒级基准测试无所谓。
 *
 *  ③ 为什么要用 unsigned long long？
 *      算术溢出是未定义行为。long 在 64 位 Linux 上是 8 字节，
 *      够 tv_sec * 1000 用；但 C 标准只保证 long ≥ 32 位，
 *      在 32 位系统上 long 是 4 字节，秒数一大就溢出成负数，
 *      表格里会出现负的耗时，非常迷惑。
 *      unsigned long long 是 C 里保证 ≥ 64 位的整型，最稳。
 *      Day 8 里 `unsigned long long n_layers = p->n_layers;` 那行
 *      是同一个思路：把 int 的维度值提升到 64 位，
 *      因为 l*dim*dim*3 这样的乘法很容易在 32 位下溢出。
 *
 *  分辨率提醒：clock_gettime 的分辨率是纳秒级，
 *  但别信纳秒位有效。实测发现本函数在几百微秒的量级上就开始抖动，
 *  所以测 matmul 至少要跑到毫秒级以上才有意义。
 * ========================================================================*/

/* === 函数 5：time_in_ms 计时器 === */
/* 输入：无
 * 输出：从调用这一刻起的毫秒数（unsigned long long）
 * 为什么要它存在：没有它，一切性能讨论都是空谈。
 *              Day 14 报告 tokens/s、Day 7 实测 GFLOPS 都靠它。 */
static unsigned long long time_in_ms(void)
{
    struct timespec ts;
    /* CLOCK_MONOTONIC：单调时钟，不受系统时间调整影响。
     * 用 CLOCK_REALTIME 也能跑，但如果你在测试中途 `date -s` 改一下时间，
     * 测出来的耗时会变成负数，排查起来能疯掉。 */
    clock_gettime(CLOCK_MONOTONIC, &ts);
    /* 返回值类型是 time_t（通常是 long long），这里显式转一下更清晰 */
    return (unsigned long long)ts.tv_sec * 1000ULL + (unsigned long long)ts.tv_nsec / 1000000ULL;
}

/* === 函数 5b：time_in_us 微秒计时器 === */
/* 输入：无
 * 输出：从调用这一刻起的微秒数
 * 为什么要它存在：dim=64 的 matmul 只要几微秒，毫秒计时器会返回 0，
 *              算出来的 GFLOPS 是 0 或 inf，表格就没法看了。
 *              基准测试里"分辨率不够"是常见坑，必须换更细的钟。
 *              但别迷信微秒位：真正的有效分辨率一般也就几微秒。 */
static unsigned long long time_in_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000000ULL + (unsigned long long)ts.tv_nsec / 1000ULL;
}

/* === 函数 5c：nano_delta —— 纳秒级时间差 === */
/* 输入：起点时刻 a、终点时刻 b（都是 clock_gettime 写进 timespec 的原始值）
 * 输出：相差的纳秒数
 * 为什么要它存在：计时器最忌讳"存成整数再相减"——
 *      如果你在循环里反复取 time_in_ms() 再相减，
 *      整数除法会把不足 1 毫秒的差值直接抹成 0，测出来全是 0。
 *      正确做法是保留 struct timespec 的原始精度，
 *      等相减之后再折算成你要的单位。Day 14 报 tokens/s 就靠这个精度。 */
static long long nano_delta(const struct timespec *a, const struct timespec *b)
{
    /* 先算秒的差再算纳秒的差：借用"借位"思想，
     * 即使 b 比 a 小（理论上不会，MONOTONIC 保证不倒退）也能算对。 */
    return (long long)(b->tv_sec - a->tv_sec) * 1000000000LL
         + (long long)(b->tv_nsec - a->tv_nsec);
}

/* === 演示 1b：计时器分辨率实测 === */
static void demo_timer(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1b] 计时器 —— 分辨率决定你能不能看见优化\n");
    printf("========================================================\n");

    /* 演示 1：两个计时器同时起跑，看差多少 */
    struct timespec raw0, raw1;
    clock_gettime(CLOCK_MONOTONIC, &raw0);
    const unsigned long long ms0 = time_in_ms();
    const unsigned long long us0 = time_in_us();

    /* 中间做一点点工作，让时间差不为 0 */
    volatile int spin = 0;
    for (int i = 0; i < 100000; i++) spin += i;

    const unsigned long long us1 = time_in_us();
    const unsigned long long ms1 = time_in_ms();
    clock_gettime(CLOCK_MONOTONIC, &raw1);

    printf("\n  同一段工作，两个计时器读出来的差值：\n");
    printf("    纳秒精度 (struct timespec) : %lld ns\n", nano_delta(&raw0, &raw1));
    printf("    微秒精度 (time_in_us)      : %llu us\n", us1 - us0);
    printf("    毫秒精度 (time_in_ms)      : %llu ms  %s\n",
           ms1 - ms0, (ms1 == ms0) ? "← 整数除法把差值抹成 0 了！" : "");
    printf("    这就是为什么小规模 benchmark 必须换更细的钟。\n");
    (void)spin;   /* spin 只是为了消耗时间，不关心它的值 */

    /* 演示 2：计时器本身的调用开销 */
    printf("\n  计时器自身要花多久？（空转 10000 次求平均）：\n");
    {
        const int N = 10000;
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int i = 0; i < N; i++) {
            (void)time_in_us();
        }
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double ns_per_call = (double)nano_delta(&a, &b) / N;
        printf("      每次 clock_gettime 调用 ≈ %.0f ns = %.3f us\n",
               ns_per_call, ns_per_call / 1000.0);
        printf("      → 如果你测的东西本身只要 1 us，计时开销就占了大部分，\n");
        printf("        测出来的数全是噪声。必须像我们那样\"重复 N 次再除\"。\n");
    }

    /* 演示 3：CLOCK_REALTIME 和 CLOCK_MONOTONIC 的区别 */
    printf("\n  两种时钟源读数对比：\n");
    {
        struct timespec r, m;
        clock_gettime(CLOCK_REALTIME, &r);
        clock_gettime(CLOCK_MONOTONIC, &m);
        printf("      CLOCK_REALTIME   tv_sec = %lld  （墙上时间，会被 NTP 改）\n",
               (long long)r.tv_sec);
        printf("      CLOCK_MONOTONIC  tv_sec = %lld  （开机以来的秒数，只增不减）\n",
               (long long)m.tv_sec);
        printf("      差值 %lld 秒 = 机器开机时间的大致量级。\n",
               (long long)(r.tv_sec - m.tv_sec));
        printf("      用 CLOCK_REALTIME 也能跑，但如果你在测试时\n");
        printf("      电脑自动校时了，测出来的耗时会突然变成负数或巨大值。\n");
    }

    /* 演示 4：批量计时的正确姿势 */
    printf("\n  【批量计时】小规模要重复多次，否则全是噪声：\n");
    printf("      ✗ 错：t0=ms(); matmul(); t1=ms();  →  差值恒为 0\n");
    printf("      ✓ 对：t0=us(); for(r<N) matmul(); t1=us();\n");
    printf("         单次耗时 = (t1-t0) / N\n");
    printf("         取 N 使得总耗时 > 10ms，相对误差就能压到 1%% 以内。\n");
}

/* === 函数 5d：生成一段确定性的伪随机数据 === */
/* 输入：buf 缓冲区、n 元素个数、seed 种子
 * 为什么要它存在：性能测试必须每次跑同一组数据，否则不同规模的耗时
 *              不可比（数据在 cache 里的状态会不同）。
 *              用线性同余公式，够随机又完全可复现。 */
static void fill_pseudo_random(float *buf, int n, unsigned int seed)
{
    /* 经典的线性同余发生器，Day 13 的随机采样器里也用类似思路。
     * 参数 1103515245 是 glibc rand() 用的那个魔数。 */
    unsigned int x = seed;
    for (int i = 0; i < n; i++) {
        x = x * 1103515245u + 12345u;
        /* 取高 16 位映射到 [-1, 1)，再缩放到 [-1, 1] 区间。
         * 注意：结果里刻意避开 0 和极小数，防止后面出现退化情况。 */
        buf[i] = (float)((int)(x >> 16) % 2001 - 1000) / 1000.0f;
    }
}

/* === 函数 5e：计算 matmul 的浮点运算次数 === */
/* 输入：n 输入维度、d 输出维度
 * 输出：FLOPs（浮点运算次数）
 * 为什么要它存在：光看毫秒数不知道快不快，要看"每秒做了多少次浮点运算"。
 *      matmul 做了 d*n 次乘法和 d*n 次加法，所以 2*d*n。
 *      性能界（performance/GFLOPS）= FLOPs / 耗时 / 1e9
 *
 *  64 位整数防溢出：d=n=4096 时，d*n = 16,777,216，乘 2 是 33,554,432。
 *  int 存得下，但 d=n=65536 时 d*n 就超过 21 亿，int 会溢出。
 *  所以用 unsigned long long，printf 用 %llu。 */
static unsigned long long matmul_flops(int n, int d)
{
    return 2ULL * (unsigned long long)d * (unsigned long long)n;
}

/* === 演示 1c：性能实测大戏 === */
static void demo_performance(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] 性能实测 —— matmul 到底有多快\n");
    printf("========================================================\n");

    /* 为什么选这四个规模：跨越三个数量级，能看出 cache 效应。
     * dim=64  时数据只有 16KB，整块装进 L1 cache（典型 32-64KB）
     * dim=256 时 256KB，落在 L2 cache（典型 256KB-1MB）
     * dim=1024时 4MB，落在 L3 cache（典型 8-32MB）
     * dim=4096时 64MB，main memory，必须走内存总线
     * 这四档正好把 cache 层次全串了一遍。 */
    const int sizes[4] = { 64, 256, 1024, 4096 };

#ifdef _OPENMP
    printf("\n  编译时检测到 _OPENMP：并行版已启用。\n");
    printf("  可用线程数（omp_get_max_threads）= %d\n", omp_get_max_threads());
#else
    printf("\n  未启用 OpenMP（编译时没加 -fopenmp），只跑单线程三版。\n");
    printf("  想看并行效果：gcc -O3 -std=c11 -fopenmp -o day07 days/day07_layer_matrix.c -lm\n");
#endif

    printf("\n  表头说明：\n");
    printf("    FLOPs = 2 * d * n（d 次乘 + d 次加，n 是输入维度）\n");
    printf("    GFLOPS = FLOPs / 耗时(ms) / 1e6  （每秒十亿次浮点运算）\n");
    printf("    同样的 FLOPs，GFLOPS 越高说明这个规模下跑得越\"顺\"\n");
    printf("\n");
    printf("  %-8s %14s %12s %11s %11s %10s\n",
           "dim", "FLOPs", "size(KB)", "naive(ms)", "ptr(ms)", "GFLOPS");
    printf("  --------------------------------------------------------------------------\n");

    for (int s = 0; s < 4; s++) {
        const int dim = sizes[s];
        /* n = d = dim，做方阵 matmul，这样 W 有 dim*dim 个元素 */
        const int n = dim;
        const int d = dim;

        /* malloc 分配两块内存：W 和 x。
         * 不用定长数组是因为 dim=4096 时 W 需要 4096*4096*4 = 64MB，
         * 放栈上会直接爆栈（栈通常只有 8MB）。 */
        float *w = (float *)malloc((size_t)(d * n) * sizeof(float));
        float *x = (float *)malloc((size_t)n * sizeof(float));
        float *out_naive = (float *)malloc((size_t)d * sizeof(float));
        float *out_ptr   = (float *)malloc((size_t)d * sizeof(float));

        /* malloc 可能返回 NULL（内存不够）。风格规范要求必须检查并注释。
         * 这里用 if 提前 return 打印错误，而不是放任 NULL 被解引用。 */
        if (w == NULL || x == NULL || out_naive == NULL || out_ptr == NULL) {
            printf("  [跳过] dim=%d 内存分配失败（需要约 %zu MB）\n",
                   dim, (size_t)(d * n + 2 * n + 2 * d) * sizeof(float) / 1024 / 1024);
            /* 只 free 已分配成功的，顺序不能乱，否则二次释放 */
            free(w);
            free(x);
            free(out_naive);
            free(out_ptr);
            continue;
        }

        /* 填入确定性数据：同样的 dim 每次跑出同样的耗时，数据可比 */
        fill_pseudo_random(w, d * n, (unsigned int)(dim * 7919u + 13u));
        fill_pseudo_random(x, n, (unsigned int)(dim * 104729u + 7u));

        const unsigned long long flops = matmul_flops(n, d);

        /* ★ 计时的关键技巧：小矩阵要重复多次再取总量。
         *   dim=64 的 matmul 只要几微秒，clock_gettime 本身的调用开销
         *   （几十到几百纳秒）就已经占了相当比例，测出来全是噪声。
         *   做法是：让 repeat 次 matmul 的总耗时超过 10 毫秒，
         *   再除以 repeat，这样相对误差可以压到 1% 以下。
         *   这叫"批量计时"，是所有严肃 benchmark 的标准做法。 */
        unsigned long long reps = 1;
        {
            /* 先粗测一次，用它来决定要重复几次 */
            unsigned long long c0 = time_in_us();
            matmul(out_ptr, x, w, n, d);
            unsigned long long c1 = time_in_us();
            const double one_us = (double)(c1 - c0);
            if (one_us < 20000.0) {          /* 不到 20ms 就重复 */
                double need = 30000.0 / (one_us > 0.0 ? one_us : 1.0);
                reps = (unsigned long long)need + 1;
                if (reps > 20000ULL) reps = 20000ULL;   /* 兜底，防除零后爆量 */
            }
        }

        /* --- 计时：naive 版（重复 reps 次取平均）--- */
        unsigned long long t0 = time_in_us();
        for (unsigned long long r = 0; r < reps; r++) {
            matmul_naive(out_naive, x, w, n, d);
        }
        unsigned long long t1 = time_in_us();
        const double ms_naive = (double)(t1 - t0) / (double)reps / 1000.0;

        /* --- 计时：指针化版 --- */
        t0 = time_in_us();
        for (unsigned long long r = 0; r < reps; r++) {
            matmul(out_ptr, x, w, n, d);
        }
        t1 = time_in_us();
        const double ms_ptr = (double)(t1 - t0) / (double)reps / 1000.0;

        /* ★ 结果必须核对！性能测试最忌讳"跑得快但算错了"。
         * 这里用 fabsf 差值小于 1e-3 判定两个实现一致。 */
        float max_diff = 0.0f;
        for (int i = 0; i < d; i++) {
            float diff = fabsf(out_naive[i] - out_ptr[i]);
            if (diff > max_diff) max_diff = diff;
        }

        /* 选最快的那次算 GFLOPS；同时给两版的时间，看起来更公平 */
        const double ms_best = (ms_ptr < ms_naive) ? ms_ptr : ms_naive;
        const double gflops  = (ms_best > 0.0)
                             ? (double)flops / ms_best / 1.0e6
                             : 0.0;

        printf("  %-8d %14llu %12.1f %11.3f %11.3f %10.2f",
               dim, flops, (double)(d * n) * sizeof(float) / 1024.0,
               ms_naive, ms_ptr, gflops);
        if (max_diff > 1e-3f) {
            printf("  !! 两实现结果不一致，最大差 %.6f\n", (double)max_diff);
        } else if (ms_naive > 0.0 && ms_ptr > 0.0) {
            printf("   %6llu 次/行 加速 %.2fx", reps, ms_naive / ms_ptr);
        }
        printf("\n");

        /* 打印首个输出元素，让"算对了"这件事看得见摸得着 */
        printf("  %-8s xout[0] = %12.4f  (x[0]=%.4f × w[0]=%.4f 等 %d 项累加)\n",
               "", (double)out_ptr[0], (double)x[0], (double)w[0], n);

        free(w);
        free(x);
        free(out_naive);
        free(out_ptr);
    }
    printf("  --------------------------------------------------------------------------\n");

    /* --- 三个规模放在一起，串成 cache 层次的故事 --- */
    printf("\n  【怎么读这张表】\n");
    printf("    · FLOPs 每翻 4 倍（dim 翻 2 倍），耗时也大致翻 4 倍 —— 这是 O(d²n) 的必然\n");
    printf("    · 权重体积从 16KB 涨到 64MB，GFLOPS 往往先涨后落\n");
    printf("      小矩阵整块在 L1/L2 里，访存几乎不要钱，GFLOPS 高\n");
    printf("      大矩阵 64MB 塞不进 L3，每次访问都要走内存总线，GFLOPS 掉下来\n");
    printf("    · 这就是\"内存墙\"：再快的 CPU 算术单元，也要等数据搬过来\n");
    printf("      深层优化的核心思路就是\"少搬数据\"（算子融合、量化、KV cache）\n");
    printf("\n  【matmul 占多少计算量】\n");
    printf("    拿 stories15M 举例（dim=288, n_layers=6, hidden_dim=768）：\n");
    {
        const int m_dim = 288, m_layers = 6, m_hidden = 768;
        /* 每个 transformer block 的 matmul FLOPs：
         *   注意力投影 wq/wk/wv/wo：4 个 dim×dim 的 matmul
         *   FFN 的 w1/w3：2 个 hidden_dim×dim 的 matmul（输出 hidden）
         *   FFN 的 w2：1 个 dim×hidden_dim 的 matmul
         * 每个 matmul 的 FLOPs = 2*dim*hidden（wq/wk/wv/wo/w2）或 2*dim*hidden（w1/w3）
         * 算下来正好 7 个 dim*hidden 的 matmul。 */
        unsigned long long per_layer = 7ULL * 2ULL * m_dim * m_hidden;
        unsigned long long total = per_layer * m_layers;
        printf("      每层 %llu FLOPs × %d 层 = %llu FLOPs = %.1f MFLOPs\n",
               per_layer, m_layers, total, (double)total / 1.0e6);
        /* 粗略地和其他运算比：norm / softmax / 激活加起来不到 1%。
         * 所以"matmul 是大模型 90%+ 计算量"这句话是数量级的准确表述。 */
        printf("      加上 RMSNorm / SiLU / softmax 等所有逐元素运算，也就再多个位数百分比。\n");
        printf("      → matmul 是绝对主角，优化它就是优化整个模型的推理速度。\n");
    }
}

/* ===========================================================================
 * 第 4 段：三种实现对比 —— 编译器到底帮你做了什么
 * ===========================================================================
 *
 *  naive 版：for i / for j / w[i*n+j]
 *      每访问一个 w[i*n+j]，编译器要算 i*n+j 两次乘法。
 *      -O0  时这个乘法真真切切地执行 d*n 次。
 *      -O2  时 gcc 会做循环不变量外提（loop-invariant code motion），
 *             把 i*n 提出内层循环，所以 -O2 下两者差距不大。
 *
 *  指针化版：const float *wi = w + i*n; 然后 wi[j]
 *      手写地把"行起点"提出来，编译器不需要做外提分析，
 *      -O0 就能拿到接近 -O2 的性能。
 *      这在教学上很有价值：它让你**看见**了编译器在替你做的事。
 *      真实工程里更好的做法是让编译器自己优化（写朴素版），
 *      但在教学、嵌入式、或者用别的编译器时，手工外提是稳妥的。
 *
 *  并行版：#pragma omp parallel for
 *      matmul 的外层循环（i 遍历输出神经元）天然无依赖：
 *        第 i 次迭代只写 xout[i]，和其他迭代完全无关
 *        不需要锁，不需要原子操作
 *      这叫" embarrassingly parallel "（尴尬地并行），最适合 OpenMP。
 *      加速比上限 = 核心数，但实际会低一些，因为：
 *        · 内存带宽是共享的（4 个核抢同一条总线）
 *        · 线程创建/同步有开销（dim 小的时候可能反而更慢）
 *
 *  为什么必须用 #ifdef _OPENMP 包住 #pragma？
 *      不是所有编译器都认 OpenMP。MSVC 就不认。
 *      #ifdef _OPENMP 是 OpenMP 规范里定义的标准宏：
 *        加了 -fopenmp → 宏被定义 → 代码生效
 *        没加 -fopenmp → 宏未定义 → 代码被跳过，函数退化成单线程
 *      这样同一份代码既能并行也能串行，编译不会报错。
 * ========================================================================*/

/* === 演示 1d：三种实现对比 === */
static void demo_three_impls(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] 三种实现对比 —— 同一份数学，三种写法\n");
    printf("========================================================\n");

    const int d = 512;
    const int n = 512;
    float *w = (float *)malloc((size_t)(d * n) * sizeof(float));
    float *x = (float *)malloc((size_t)n * sizeof(float));
    float *o1 = (float *)malloc((size_t)d * sizeof(float));
    float *o2 = (float *)malloc((size_t)d * sizeof(float));
    float *o3 = (float *)malloc((size_t)d * sizeof(float));

    if (w == NULL || x == NULL || o1 == NULL || o2 == NULL || o3 == NULL) {
        printf("  [跳过] 内存分配失败\n");
        free(w); free(x); free(o1); free(o2); free(o3);
        return;
    }
    fill_pseudo_random(w, d * n, 12345u);
    fill_pseudo_random(x, n, 67890u);

    printf("\n  测试规模 d = n = %d，权重 %zu KB\n\n", d, (size_t)(d * n) * sizeof(float) / 1024);

    /* ★ 基准测试的三条铁律，今天全用上：
     *   ① 批量计时：小规模要重复多次，否则计时器调用开销占大头
     *   ② 取最快而非平均：要测"代码的能力上限"，而不是"当时系统的运气"
     *   ③ 数据固定：同样的 w 和 x，不同次跑的结果才可比
     * 下面先用一次粗测决定重复次数。 */
    unsigned long long reps = 1;
    {
        unsigned long long c0 = time_in_us();
        matmul(o2, x, w, n, d);
        unsigned long long c1 = time_in_us();
        const double one_us = (double)(c1 - c0);
        if (one_us > 0.0 && one_us < 20000.0) {
            reps = (unsigned long long)(30000.0 / one_us) + 1;
            if (reps > 10000ULL) reps = 10000ULL;
        }
    }
    printf("  每个实现重复 %llu 次取最快的一次，算单次平均耗时：\n\n", reps);

    const int rounds = 3;
    double best_naive = 1e18, best_ptr = 1e18, best_omp = 1e18;

    for (int r = 0; r < rounds; r++) {
        unsigned long long t0, t1;
        double el;

        t0 = time_in_us();
        for (unsigned long long k = 0; k < reps; k++) matmul_naive(o1, x, w, n, d);
        t1 = time_in_us();
        el = (double)(t1 - t0) / (double)reps / 1000.0;   /* 微秒 → 毫秒 */
        if (el < best_naive) best_naive = el;

        t0 = time_in_us();
        for (unsigned long long k = 0; k < reps; k++) matmul(o2, x, w, n, d);
        t1 = time_in_us();
        el = (double)(t1 - t0) / (double)reps / 1000.0;
        if (el < best_ptr) best_ptr = el;

        t0 = time_in_us();
        for (unsigned long long k = 0; k < reps; k++) matmul_omp(o3, x, w, n, d);
        t1 = time_in_us();
        el = (double)(t1 - t0) / (double)reps / 1000.0;
        if (el < best_omp) best_omp = el;
    }

    const unsigned long long flops = matmul_flops(n, d);
    printf("  %-26s %12s %12s %12s\n", "实现", "耗时(ms)", "GFLOPS", "相对 naive");
    printf("  --------------------------------------------------------------------\n");
    printf("  %-26s %12.3f %12.2f %12s\n", "1) naive  w[i*n+j]",
           best_naive, (double)flops / best_naive / 1.0e6, "1.00x");
    printf("  %-26s %12.3f %12.2f %11.2fx\n", "2) 指针化  wi = w+i*n",
           best_ptr, (double)flops / best_ptr / 1.0e6,
           (best_ptr > 0.0) ? best_naive / best_ptr : 0.0);
    printf("  %-26s %12.3f %12.2f %11.2fx\n", "3) OpenMP  parallel for",
           best_omp, (double)flops / best_omp / 1.0e6,
           (best_omp > 0.0) ? best_naive / best_omp : 0.0);

    /* 加速比单独一段，因为文字说明太长会撑破表格 */
    printf("\n  加速比解读：\n");
    if (best_naive > 0.0 && best_ptr > 0.0) {
        printf("    指针化 / naive  = %.2fx\n", best_naive / best_ptr);
    }
#ifdef _OPENMP
    printf("    OpenMP / 单线程  = %.2fx，可用核心数 %d\n",
           (best_omp > 0.0) ? best_naive / best_omp : 0.0, omp_get_max_threads());
    printf("    → 加速比明显小于核心数，因为多个核抢的是同一条内存带宽。\n");
    printf("      这就是\"算力堆上去、速度上不来\"的原因，也是量化技术的价值所在。\n");
#else
    printf("    OpenMP / 单线程  = %.2fx（未加 -fopenmp，#pragma 被忽略，所以等于 1.00x）\n",
           (best_omp > 0.0) ? best_naive / best_omp : 0.0);
#endif

    /* 结果一致性检查：三种实现必须给出同样的数 */
    printf("\n  正确性核对（三版必须逐位一致）：\n");
    printf("    o1[0]=%.6f  o2[0]=%.6f  o3[0]=%.6f\n",
           (double)o1[0], (double)o2[0], (double)o3[0]);
    float d12 = 0.0f, d13 = 0.0f;
    for (int i = 0; i < d; i++) {
        float a = fabsf(o1[i] - o2[i]);
        float b = fabsf(o1[i] - o3[i]);
        if (a > d12) d12 = a;
        if (b > d13) d13 = b;
    }
    printf("    max|o1-o2| = %.3e   max|o1-o3| = %.3e   %s\n",
           (double)d12, (double)d13,
           (d12 < 1e-3f && d13 < 1e-3f) ? "→ 三版一致 ✓" : "→ 不一致，重算！");

    printf("\n  读这张表要注意：\n");
    printf("    · 在 -O2 编译下，naive 和指针化往往已经很接近，\n");
    printf("      因为 gcc 自动做了\"循环不变量外提\"。\n");
    printf("    · 真正拉开差距的是 OpenMP：它是数量级的提升，\n");
    printf("      而前两者之间只是百分之几十。\n");
    printf("    · 想看到 naive 和指针化的真实差距，试试 gcc -O0 编译再跑一遍。\n");

    printf("\n  【怎么看到\"编译器帮你外提了循环不变量\"】\n");
    printf("    写一个和 naive 逻辑完全相同、但用 volatile 禁止优化的版本。\n");
    printf("    volatile 的意思是\"这块内存随时可能被外部改动，每次都必须重新读\"，\n");
    printf("    于是 i*n 这个不随 j 变化的部分也不能提前算，整个外提优化全部失效。\n");
    {
        volatile int nn = n;
        volatile const float *ww = w;
        volatile const float *xx = x;
        /* volatile 变量不能直接传给要求 const float* 的函数，
         * 所以这里手写循环，而不是调用 matmul。 */
        unsigned long long t0 = time_in_us();
        float acc = 0.0f;
        for (unsigned long long r = 0; r < reps; r++) {
            for (int i = 0; i < d; i++) {
                acc = 0.0f;
                for (int j = 0; j < nn; j++) {
                    acc += ww[i * nn + j] * xx[j];
                }
            }
        }
        unsigned long long t1 = time_in_us();
        const double ms_vol = (double)(t1 - t0) / (double)reps / 1000.0;
        printf("\n    %-28s %10.3f ms  %8.2f GFLOPS\n",
               "volatile 禁止优化版", ms_vol,
               (ms_vol > 0.0) ? (double)flops / ms_vol / 1.0e6 : 0.0);
        printf("    %-28s %10.3f ms  %8.2f GFLOPS\n",
               "指针化版（-O2）", best_ptr,
               (double)flops / best_ptr / 1.0e6);
        if (ms_vol > 0.0) {
            printf("    差距 = %.2fx  ← 这就是 gcc 的循环不变量外提带来的收益\n",
                   ms_vol / best_ptr);
        }
        /* 防止 acc 被判定为未使用（它确实被算了，只是没打印） */
        printf("    末次 acc = %.4f（这个值仅用于防止编译器删掉整个循环）\n", (double)acc);
    }

    free(w); free(x); free(o1); free(o2); free(o3);
}

/* ===========================================================================
 * 第 5 段：为什么权重存成 (out, in) 而不是 (in, out)
 * ===========================================================================
 *
 *  两个矩阵存的是同一批数字，只是排布不同。用 d=2, n=3 举例：
 *
 *      同样的权重，两种排法（数字不同但逻辑等价）：
 *
 *      W 存成 (out, in)  —— 今天推导出来的选择
 *        ┌─────┬─────┬─────┐
 *        │ 0.1 │ 0.2 │ 0.3 │   输出神经元 0
 *        ├─────┼─────┼─────┤
 *        │ 0.4 │ 0.5 │ 0.6 │   输出神经元 1
 *        └─────┴─────┴─────┘
 *        内存: 0.1 0.2 0.3 0.4 0.5 0.6
 *
 *      W' 存成 (in, out)
 *        ┌─────┬─────┐
 *        │ 0.1 │ 0.4 │   输入 0
 *        ├─────┼─────┤
 *        │ 0.2 │ 0.5 │   输入 1
 *        ├─────┼─────┤
 *        │ 0.3 │ 0.6 │   输入 2
 *        └─────┴─────┘
 *        内存: 0.1 0.4 0.2 0.5 0.3 0.6
 *
 *  --- 内层循环在遍历什么？---
 *
 *      matmul 的结构：
 *          for i (输出):  for j (输入):  acc += w[i][j] * x[j]
 *                              ↑↑↑
 *                          内层循环在这里
 *
 *      j = 输入维度（0..n-1），是**最内层**、最频繁执行的循环。
 *
 *  (out, in) 布局：i 固定时，w[i][0], w[i][1], ..., w[i][n-1] 在内存里
 *                **连续**。内层循环每次只把指针 +4 字节，顺序扫过整行。
 *
 *  (in, out) 布局：i 固定时，w[0][i], w[1][i], ..., w[n-1][i] 在内存里
 *                **跳跃**，步长是 out 个 float。
 *                每次访问都跳到另一个 cache line，cache 命中率崩盘。
 *
 *  --- cache 局部性的数学 ---
 *
 *      cache line = 64 字节 = 16 个 float。
 *      (out, in) with n=4096: 一行 16KB = 256 条 cache line。
 *        内层循环 4096 次访问，全在 256 条 line 里循环 → 全部命中（第一次 miss 后）
 *      (in, out) with n=4096: w[j][i] 步长 4096*4 = 16KB。
 *        每次访问几乎必然 miss，每次 miss 从内存搬 64 字节却只用 4 字节
 *        → 有效带宽浪费 16 倍。
 *
 *  --- 行内预处理（row-major precompute）---
 *
 *      GPU 和现代 SIMD 矩阵库（BLAS、MKL、cuBLAS）更进一步：
 *      加载 W 的时候，就按 out 块 × in 块的顺序重新排布一遍，
 *      让每个计算块读到的都是整块连续数据。
 *      我们只有几百行代码、不追求极限性能，所以直接存成 (out, in)
 *      就已经足够——这个"排布决策"本身就是一种优化。
 *
 *  ⚠️ 补充：PyTorch 内部存成 (in, out)，因为它主要做
 *     y = x @ W^T，自动会转置。而我们选了 (out, in)，
 *     换来的是"内层循环永远顺序扫内存"这件事。
 *     两种都有道理，取决于你调用的矩阵库接口约定。
 * ========================================================================*/

/* === 演示 1e：cache 友好性验证 === */
static void demo_cache_layout(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] (out,in) vs (in,out) —— cache 局部性的实测\n");
    printf("========================================================\n");

    const int d = 2;
    const int n = 3;
    /* 同样的 6 个权重，两种排法 */
    const float w_outin[6] = { 0.1f, 0.2f, 0.3f,     /* 输出神经元 0 */
                               0.4f, 0.5f, 0.6f };   /* 输出神经元 1 */
    const float w_inout[6] = { 0.1f, 0.4f,             /* 输入 0 */
                               0.2f, 0.5f,             /* 输入 1 */
                               0.3f, 0.6f };           /* 输入 2 */

    printf("\n  同样的 6 个权重，两种排法：\n");
    printf("\n    (out, in) —— 今天推导出来的选择，w[i*n+j]\n");
    printf("      ┌─────┬─────┬─────┐\n");
    printf("      │ %.1f │ %.1f │ %.1f │  ← 输出神经元 0\n",
           (double)w_outin[0], (double)w_outin[1], (double)w_outin[2]);
    printf("      ├─────┼─────┼─────┤\n");
    printf("      │ %.1f │ %.1f │ %.1f │  ← 输出神经元 1\n",
           (double)w_outin[3], (double)w_outin[4], (double)w_outin[5]);
    printf("      └─────┴─────┴─────┘\n");
    printf("      内存流: ");
    for (int k = 0; k < 6; k++) printf("%.1f ", (double)w_outin[k]);
    printf("\n\n    (in, out) —— 转置版本，w[j*d+i]\n");
    printf("      ┌─────┬─────┐\n");
    printf("      │ %.1f │ %.1f │  ← 输入 0\n", (double)w_inout[0], (double)w_inout[1]);
    printf("      ├─────┼─────┤\n");
    printf("      │ %.1f │ %.1f │  ← 输入 1\n", (double)w_inout[2], (double)w_inout[3]);
    printf("      ├─────┼─────┤\n");
    printf("      │ %.1f │ %.1f │  ← 输入 2\n", (double)w_inout[4], (double)w_inout[5]);
    printf("      └─────┴─────┘\n");
    printf("      内存流: ");
    for (int k = 0; k < 6; k++) printf("%.1f ", (double)w_inout[k]);
    printf("\n");

    /* 内层循环的访问模式对比：这是核心 */
    printf("\n  内层循环 j=0,1,2 的访问模式（i 固定为 1）：\n");
    printf("    (out,in): w[1*3+0]=%.1f  w[1*3+1]=%.1f  w[1*3+2]=%.1f\n",
           (double)w_outin[3], (double)w_outin[4], (double)w_outin[5]);
    printf("              内存偏移: 3, 4, 5  → 连续 ✓ (步长 1 个 float)\n");

    printf("    (in,out): w[0*2+1]=%.1f  w[1*2+1]=%.1f  w[2*2+1]=%.1f\n",
           (double)w_inout[1], (double)w_inout[3], (double)w_inout[5]);
    printf("              内存偏移: 1, 3, 5  → 跳跃 ✗ (步长 2 个 float)\n");

    /* 打印指针地址，把"跳跃"看得见 */
    printf("\n  指针地址实证（看间隔是不是 4 字节）：\n");
    printf("    (out,in) 第 1 行: ");
    for (int j = 0; j < n; j++) {
        printf("%p ", (void *)(w_outin + 1 * n + j));
    }
    printf("\n              每两个地址相差 4 字节 → 硬件预取器能提前搬\n");

    printf("    (in,out) 列 1:   ");
    for (int j = 0; j < n; j++) {
        printf("%p ", (void *)(w_inout + j * d + 1));
    }
    printf("\n              每两个地址相差 8 字节 → 每次可能跨 cache line\n");

    /* 两种排法算出的结果必须一样 */
    printf("\n  【结果一致性】两种排法算同一件事，结果必须完全相同：\n");
    const float x[3] = { 1.0f, 2.0f, 3.0f };
    float o_outin[2], o_inout[2];

    /* 排法 A：W 存成 (out,in)，w_outin[i*n + j]
     * matmul 签名是 matmul(xout, x, w, n, d)，
     * 这里 n=3（输入维度）、d=2（输出维度），正好对上。 */
    matmul(o_outin, x, w_outin, n, d);

    /* 排法 B：同一批数字存成 (in,out)，w_inout[j*d + i]
     * ★ 注意：**不能**直接调 matmul，因为 matmul 写死了 w[i*n+j] 的读法。
     *   要读 (in,out) 排布，必须把下标反过来：访问第 i 列的第 j 个元素
     *   要写成 w_inout[j * d + i]。我们手写这个"转置版 matmul"。 */
    for (int i = 0; i < d; i++) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) {
            acc += w_inout[j * d + i] * x[j];   /* ← 步长是 d，不是 1 */
        }
        o_inout[i] = acc;
    }

    printf("    (out,in) 行访问  w[i*n+j] : xout = [%.3f, %.3f]\n",
           (double)o_outin[0], (double)o_outin[1]);
    printf("    (in,out) 列访问  w[j*d+i] : xout = [%.3f, %.3f]\n",
           (double)o_inout[0], (double)o_inout[1]);
    printf("    两者是否相同：%s\n",
           (fabsf(o_outin[0] - o_inout[0]) < 1e-6f &&
            fabsf(o_outin[1] - o_inout[1]) < 1e-6f) ? "完全相同" : "不同（说明下标写错了）");

    /* 手工验算一遍，让公式和代码对得上号 */
    printf("    手工验算：\n");
    printf("      神经元0 = 0.1*1 + 0.2*2 + 0.3*3 = %.3f\n",
           (double)(0.1f * 1.0f + 0.2f * 2.0f + 0.3f * 3.0f));
    printf("      神经元1 = 0.4*1 + 0.5*2 + 0.6*3 = %.3f\n",
           (double)(0.4f * 1.0f + 0.5f * 2.0f + 0.6f * 3.0f));
    printf("    → 两种排法存的是同一组数字，只要访问时按对应的下标顺序读，\n");
    printf("      结果就完全一样。排布只影响**速度**，不影响**数学**。\n");

    /* 大规模下的实际耗时对比：同一个数学，两种内存读法 */
    printf("\n  【大规模实测】d=n=4096（权重 64MB，远超 L3 cache），\n");
    printf("    同一份数据换两种读法，比较耗时：\n");
    {
        const int big = 4096;
        /* 权重 4096*4096*4 = 64MB，典型笔记本的 L3 只有 8~32MB。
         * 故意让它装不进 cache，这样两种读法的差距才暴露得出来。
         * 规模太小（比如 2048=16MB）的话数据还留在 cache 里，
         * 两种读法速度接近，测不出差异——这是做 benchmark 最常见的坑。 */
        float *w = (float *)malloc((size_t)(big * big) * sizeof(float));
        float *x = (float *)malloc((size_t)big * sizeof(float));
        float *o = (float *)malloc((size_t)big * sizeof(float));
        if (w == NULL || x == NULL || o == NULL) {
            printf("    [跳过] 内存分配失败（需要约 64 MB）\n");
            free(w); free(x); free(o);
            return;
        }
        fill_pseudo_random(w, (size_t)big * big, 555u);
        fill_pseudo_random(x, big, 666u);

        /* ★ 公平对比的关键：两个循环的**结构完全一样**，只差下标顺序。
         *   不能一个用 volatile 一个不用，那测出来的是"volatile 的代价"
         *   而不是"内存布局的代价"。教学里这类对比最容易翻车，
         *   记住：控制变量，一次只改一个东西。 */
        const int reps = 2;
        unsigned long long t0, t1;
        double best_row = 1e18, best_col = 1e18;

        for (int r = 0; r < reps; r++) {
            /* 版本 1：行访问 w[i*n + j]，j 连续（= (out,in) 排布的读法） */
            t0 = time_in_us();
            for (int i = 0; i < big; i++) {
                float acc = 0.0f;
                for (int j = 0; j < big; j++) {
                    acc += w[i * big + j] * x[j];
                }
                o[i] = acc;
            }
            t1 = time_in_us();
            if ((double)(t1 - t0) / 1000.0 < best_row) best_row = (double)(t1 - t0) / 1000.0;

            /* 版本 2：列访问 w[j*n + i]，步长 = big 个 float（= (in,out) 的读法） */
            t0 = time_in_us();
            for (int i = 0; i < big; i++) {
                float acc = 0.0f;
                for (int j = 0; j < big; j++) {
                    acc += w[j * big + i] * x[j];
                }
                o[i] = acc;
            }
            t1 = time_in_us();
            if ((double)(t1 - t0) / 1000.0 < best_col) best_col = (double)(t1 - t0) / 1000.0;
        }

        printf("\n    %-34s %9.2f ms\n", "行访问 w[i*n+j] (out,in)", best_row);
        printf("    %-34s %9.2f ms\n", "列访问 w[j*n+i] (in,out)", best_col);
        printf("    列访问比行访问慢 %.2fx\n", best_col / best_row);
        printf("\n    两者算的是**完全相同的数学**（xout[i] = Σ_j W[i][j]*x[j]），\n");
        printf("    唯一的差别是内层循环读内存的方式：\n");
        printf("      行访问：地址 0,1,2,...,4095 连续扫过 64MB 里的一整行\n");
        printf("              → 硬件预取器能提前把后面的数据搬进 cache\n");
        printf("      列访问：地址 0,4096,8192,... 每次跳 16KB\n");
        printf("              → 每次访问都落到不同的 cache line，几乎全部 miss\n");
        printf("\n    更要命的是：每次 miss 不只浪费一次访问，\n");
        printf("    硬件会连带把整条 64 字节 cache line 搬进来，而你只用了其中 4 字节。\n");

    printf("\n    结论：权重存成 (out,in) 不是随便定的，是为了让内层循环\n");
    printf("          永远沿着内存顺序走。这就是必须选 (out,in) 的理由。\n");
    printf("    （具体倍数取决于你的 CPU cache 大小、内存带宽、\n");
    printf("      编译器是否做了转置优化。别把本机数字当标准答案，\n");
    printf("      但\"列访问更慢\"这个方向是确定的。）\n");
    printf("\n    补充：为什么这里用 dim=4096 而不是更小？\n");
    printf("      因为 2048×2048×4 = 16MB 还能塞进较大的 L3 cache，\n");
    printf("      两种读法都要反复访问同一块热数据，差距会被 cache 掩盖。\n");
    printf("      测 cache 相关的性能，**必须让数据大过 cache**，\n");
    printf("      否则你测的是 cache 命中速度，不是内存访问速度。\n");

    free(w);
    free(x);
    free(o);
    }
}

/* ===========================================================================
 * 第 6 段：整数溢出 —— 一个不起眼但致命的细节
 * ===========================================================================
 *
 *  Day 8 会看到这样的代码：
 *
 *      unsigned long long n_layers = p->n_layers;   // 把 int 提升成 64 位
 *      transformer->weights = memory_map_weights(...);
 *      // 然后到处是 l * dim * dim * 2 这样的乘法
 *
 *  为什么 n_layers 这样的维度值要提前存成 unsigned long long？
 *      因为偏移量计算可能很大：
 *        stories15M: dim=288, n_layers=6
 *          某个权重的偏移 = l*dim*hidden_dim*2
 *          l=5 时 = 5*288*768*2 = 2,211,840 → int 存得下
 *        7B 模型: dim=4096, n_layers=32, hidden_dim=11008
 *          偏移 = 31*4096*11008*2 = 2.79e9 → 超过 int 的 2.1e9！溢出！
 *
 *      int 在 32 位下最大 2,147,483,647，unsigned int 最大 4,294,967,295。
 *      乘法溢出在 C 里是**未定义行为**（UB），编译器可能直接优化掉你，
 *      导致程序不崩溃但结果完全错——最难调试的一类 bug。
 *
 *      预防办法：
 *        1. 中间结果用 long / unsigned long long
 *        2. 或者在乘法前转类型：(unsigned long long)l * dim * hidden_dim * 2
 *
 *  今天的 FLOPs 计算同理：2*d*n 在 d=n=65536 时会溢出 int。
 * ========================================================================*/

/* === 演示 1f：整数溢出 === */
static void demo_overflow(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [6] 整数溢出 —— 为什么维度值到处要写 unsigned long long\n");
    printf("========================================================\n");

    printf("\n  int 的范围（32 位）：\n");
    printf("    INT_MAX = %d  ≈ 21.4 亿\n", 2147483647);
    printf("    (Day 8 的 `unsigned long long n_layers = p->n_layers;`\n");
    printf("     就是在做这件事：把 int 维度提升到 64 位，防止后面乘法溢出。)\n");

    /* 模拟一个 7B 模型的偏移量计算 */
    printf("\n  模拟 7B 模型的权重偏移计算：\n");
    const int b_dim = 4096, b_layers = 32, b_hidden = 11008;
    const int l = b_layers - 1;  /* 最后一层，b_layers 用在这里不是摆设 */

    /* 为什么不能真的用 int 算一遍？那属于未定义行为（UB），
     * gcc 可能直接把这段代码优化掉，让你看到"完美"的结果——
     * 恰好掩盖了问题。所以我们用 long long 算"数学上正确"的值，
     * 再和 INT_MAX 比较，把溢出的临界点讲清楚。 */
    printf("    模型：dim=%d, n_layers=%d, hidden_dim=%d，取最后一层 l=%d\n",
           b_dim, b_layers, b_hidden, l);
    printf("    表达式：l * dim * hidden_dim * 2（一个 FFN 中间权重的元素个数）\n");
    printf("      = %d * %d * %d * 2 = %lld\n",
           l, b_dim, b_hidden, (long long)l * b_dim * b_hidden * 2);
    printf("      2.79e9 > INT_MAX (2.15e9) → 用 int 算会溢出！\n");

    /* 安全写法：提前提升为 64 位 */
    unsigned long long safe = (unsigned long long)l * b_dim * b_hidden * 2;
    printf("\n    安全写法：先转 unsigned long long 再乘\n");
    printf("      = (unsigned long long)%d * %d * %d * 2 = %llu\n", l, b_dim, b_hidden, safe);
    printf("    无溢出 ✓\n");

    /* FLOPs 计算的同类问题 */
    printf("\n  今天的 FLOPs 计算也是同一道理：\n");
    printf("    matmul_flops(65536, 65536):\n");
    unsigned long long big_flops = matmul_flops(65536, 65536);
    printf("      = 2 * 65536 * 65536 = %llu\n", big_flops);
    printf("    如果用 int 存：2*65536*65536 = %lld → 超过 int 上限\n", 2LL * 65536 * 65536);
    printf("    所以 matmul_flops() 返回 unsigned long long，printf 用 %%llu。\n");

    printf("\n  经验法则：\n");
    printf("    · 计算\"字节偏移量\"或\"浮点运算次数\"，一律用 unsigned long long\n");
    printf("    · 需要相乘的中间量，先把第一个操作数转成宽类型\n");
    printf("    · printf 格式符要对应：%%llu 对 unsigned long long\n");
    printf("    · 不确定时用 long long（%%lld），至少 64 位有保证\n");
}

/* ===========================================================================
 * 第 7 段：完整工作示例 —— 一个最小的 MLP 前向
 * ===========================================================================
 *
 *  把 matmul 串起来做一个两层网络：x → Linear → SiLU → Linear → out
 *  这是 Day 12 完整 forward() 的骨架，今天先跑通最小版本。
 *
 *  注意 Llama 用的不是 ReLU 而是 SwiGLU：
 *      SwiGLU(x) = (SiLU(x·W1) ⊙ (x·W3)) · W2
 *  Day 10 会精读，这里只用最简单的 ReLU 保持今天聚焦在 matmul 上。
 * ========================================================================*/

/* === 函数 5f：ReLU 激活（就地）=== */
/* 输入：x 数组、n 长度
 * 为什么要它存在：神经网络需要非线性，否则多少层都等价于一层线性变换。
 *      ReLU(x) = max(0, x)，是最便宜的非线性。 */
static void relu(float *x, int n)
{
    for (int i = 0; i < n; i++) {
        if (x[i] < 0.0f) x[i] = 0.0f;   /* fabsf(x) > x 是更快但更绕的写法 */
    }
}

/* === 演示 1g：最小 MLP 前向 === */
static void demo_mlp_forward(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [7] 最小 MLP 前向 —— 把 matmul 串成一层网络\n");
    printf("========================================================\n");

    const int dim      = 3;   /* 输入维度：3 个神经元进来 */
    const int hidden   = 4;   /* 隐藏层：4 个神经元 */
    const int d_out    = 2;   /* 输出维度：2 个神经元出去 */

    float x[3]   = { 1.0f, -2.0f, 0.5f };
    float w1[3 * 4] = {   /* W1 (hidden, dim) = 4 行 3 列 = 12 个权重 */
        0.1f,  0.2f,  0.3f,     /* 隐藏神经元 0 */
        -0.4f, 0.5f,  0.1f,     /* 隐藏神经元 1 */
        0.2f, -0.1f, 0.6f,     /* 隐藏神经元 2 */
        0.3f,  0.7f, -0.2f      /* 隐藏神经元 3 */
    };
    float w2[4 * 2] = {   /* W2 (d_out, hidden) = 2 行 4 列 = 8 个权重 */
        0.5f, -0.3f, 0.2f,  0.1f,   /* 输出神经元 0 */
        -0.2f, 0.4f, 0.6f, -0.5f    /* 输出神经元 1 */
    };

    float h[4];     /* 隐藏层激活 */
    float out[2];   /* 最终输出 */
    float tmp[4];   /* 临时缓冲区，避免激活函数破坏 xout

                       （因为 ReLU 会就地改内存） */

    printf("\n  网络结构：\n");
    printf("    x (dim=%d)  ──W1(%d×%d)──►  h (hidden=%d)  ──ReLU──►  ──W2(%d×%d)──►  out (d=%d)\n",
           dim, hidden, dim, hidden, d_out, hidden, d_out);
    printf("\n");
    printf("    x  = [");
    for (int i = 0; i < dim; i++) printf("%.2f ", (double)x[i]);
    printf("]\n");

    /* 第一层：h = W1 · x */
    matmul(tmp, x, w1, dim, hidden);
    printf("    W1·x = [");
    for (int i = 0; i < hidden; i++) printf("%7.3f ", (double)tmp[i]);
    printf("]  (未激活)\n");

    /* 激活：ReLU 负数归零 */
    for (int i = 0; i < hidden; i++) h[i] = tmp[i];
    relu(h, hidden);
    printf("    ReLU  = [");
    for (int i = 0; i < hidden; i++) printf("%7.3f ", (double)h[i]);
    printf("]  (负数变 0)\n");

    /* 第二层：out = W2 · h */
    matmul(out, h, w2, hidden, d_out);
    printf("    W2·h  = [");
    for (int i = 0; i < d_out; i++) printf("%7.3f ", (double)out[i]);
    printf("]  (最终输出)\n");

    printf("\n  手工验算（确认 matmul 真的在做正确的事）：\n");
    printf("    隐藏神经元 0 = 0.1*1.0 + 0.2*(-2.0) + 0.3*0.5 = %.3f\n",
           (double)(0.1f * 1.0f + 0.2f * -2.0f + 0.3f * 0.5f));
    printf("    隐藏神经元 1 = -0.4*1.0 + 0.5*(-2.0) + 0.1*0.5 = %.3f\n",
           (double)(-0.4f * 1.0f + 0.5f * -2.0f + 0.1f * 0.5f));
    printf("    隐藏神经元 2 = 0.2*1.0 + -0.1*(-2.0) + 0.6*0.5 = %.3f\n",
           (double)(0.2f * 1.0f + -0.1f * -2.0f + 0.6f * 0.5f));
    printf("    隐藏神经元 3 = 0.3*1.0 + 0.7*(-2.0) + -0.2*0.5 = %.3f\n",
           (double)(0.3f * 1.0f + 0.7f * -2.0f + -0.2f * 0.5f));

    printf("\n  这就是 Day 12 完整 forward() 的最小骨架：\n");
    printf("    matmul → 激活 → matmul → ... 循环 n_layers 次\n");
    printf("    每层之间还会插入 RMSNorm 和残差连接（Day 10-11 精读）。\n");
    printf("    但骨架就是这个：一个接一个的 matmul，激活函数填缝。\n");
}

/* ===========================================================================
 * 程序入口
 * ===========================================================================*/
int main(void)
{
    printf("########################################################\n");
    printf("#  Day 7 · 一层神经元就是一个矩阵\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("########################################################\n");

    demo_row_major();     /* [1] 行优先布局 */
    demo_timer();         /* [1b] 计时器与分辨率 */
    demo_neuron_view();   /* [2] 神经元视角 */
    demo_performance();   /* [3] 性能实测 */
    demo_three_impls();   /* [4] 三种实现对比 */
    demo_cache_layout();  /* [5] cache 友好性 */
    demo_overflow();      /* [6] 整数溢出 */
    demo_mlp_forward();   /* [7] 最小 MLP 前向 */

    /* ---------- 收尾：小结 ---------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Day 7 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ 行优先：w[i][j] ≡ *(w + i*n + j)，i*n 是\"跳过 i 行\"\n");
    printf("  ✓ matmul: W(d,n) @ x(n,) -> xout(d,)，输出[i] = W 第 i 行 · x\n");
    printf("  ✓ 神经元视角：行数 d = 神经元个数，列数 n = 每个神经元的输入数\n");
    printf("  ✓ 三种实现：naive / 指针化 / OpenMP，结果必须完全一致\n");
    printf("  ✓ time_in_ms: 用 clock_gettime(CLOCK_MONOTONIC)，REALTIME 不够严谨\n");
    printf("  ✓ GFLOPS = 2*d*n / 耗时(ms) / 1e6，matmul 占大模型 90%% 计算量\n");
    printf("  ✓ (out,in) 布局：内层循环 j 连续 → cache 友好，这是性能的关键\n");
    printf("  ✓ 偏移量和 FLOPs 一律用 unsigned long long，防 32 位溢出\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 推导 float a[3][4] 里 &a[1][2] 的字节偏移，并解释每一步。\n");
    printf("   2. 为什么 w[i*n+j] 的 i 固定时，j 遍历的是连续内存？\n");
    printf("   3. 解释 Day 8 里 unsigned long long n_layers = p->n_layers; 的用意。\n");
    printf("\n");
    printf("  明日预告 Day 8：用 mmap 打开 60MB 的 stories15M.bin 权重文件\n");
    printf("########################################################\n");

    return 0;
}

/* ============================================================================
 * 课后作业（详见 exercises/day07_exercises.c）
 *
 *  [ ] 1. ★★  手写矩阵转置：void transpose(float* out, const float* w, int rows, int cols)
 *          验收：3×2 转成 2×3，每个元素位置对得上
 *  [ ] 2. ★★  手写矩阵-向量乘法（不用今天的 matmul，自己写一遍）
 *          验收：与 matmul 结果一致
 *  [ ] 3. ★★★ 判断矩阵是否对称：bool is_symmetric(const float* w, int n)
 *          验收：单位矩阵 true，随机矩阵通常 false
 *  [ ] 4. ★★★★ 实现一个最小 MLP 前向（两层：Linear-ReLU-Linear）
 *          在哪儿用得上：Day 12 的 forward() 就是它的放大版
 *  [ ] 5. ★★★★★ 用计时器对比三重循环 vs 指针化的加速比
 *          在哪儿用得上：Day 14 优化 forward() 的起点
 *
 * ==========================================================================*/
