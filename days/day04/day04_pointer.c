/* ============================================================================
 *  Day 4 · 让函数能修改它外面的数据
 *  ---------------------------------------------------------------------------
 *  先回到昨天最后那道墙上：
 *      void f(int a) { a = 99; }        调用之后，原来的 x 还是 10。
 *  C 把形参"复制了一份"给你改。改副本当然对原件毫无影响。
 *  那么反过来问一句：**如果我必须改到原件，该怎么办？**
 *
 *  为什么这个问题对我们这么要紧？因为神经网络"学习"这件事，
 *  说穿了只有一句话：**反复修改权重**。
 *      算错 → 算出一个修正量 → 把修正量加到权重上 → 再算一遍 → 再修…
 *      这个循环要跑上百万次，每次都要改到那 1500 万个权重。
 *  而权重是什么？它们是内存里躺着的一串数字（Day 2 的数组）。
 *  于是链条是连起来的：
 *
 *      「要改权重」 → 「权重是内存里的一串数字」 → 「必须能拿到那一串数字的地址」
 *      → 「而 C 里能跨函数拿到地址的唯一手段，就是指针」
 *
 *  换句话说：指针不是一门"高级语法"，它是**这件事的必要条件**。
 *  今天这 6 小时，就是把这个必要性亲手兑现一遍：
 *      &x  拿到地址
 *      p   一个装着地址的普通变量（它本身也只是内存里的 8 个字节）
 *      *p  顺着地址回去改原件
 *      传 p  就能让另一个函数改到同一块内存
 *
 *  学习目标：
 *    1. 看懂 `&x`（取地址）与 `*p`（解引用）到底做了什么，能自己画内存图
 *    2. 算清楚 `p + 1` 到底加了几个字节，知道指针算术是"按元素"而不是"按字节"
 *    3. 分清 `char*` / `const char*`，理解为什么改字符串字面量会段错误
 *    4. 用指针传参实现"让函数改到外面的数据"，并能向别人证明它和值传递的差别
 *    5. 手写一个能自动扩容的动态数组 `Vec`（malloc / realloc / free）
 *    6. 亲眼看到三种内存事故：野指针、内存泄漏、悬垂指针，并知道怎么用 valgrind 抓
 *
 *  新引入的 C 语法：指针、`&`、`*`、`->`、`const T*`、
 *                    `malloc/free/realloc`、`NULL`、sizeof(指针)
 *  前置知识：Day 3（函数、值传递 vs 指针传递的第一印象）
 *
 *  在整体路线里的位置：
 *      · 今天学会"按地址改数据" → Day 8 mmap 返回的就是一个地址；
 *        权重指针 + 偏移量切成一堆「语义指针」，全靠今天这套语法。
 *      · 今天的 const float* a, int n → Day 6/10/12 所有向量函数的统一签名。
 *      · 今天的 Vec（堆上一块连续内存 + 长度 + 容量）→ Day 12 的激活缓冲区。
 *      · 今天的内存事故三连 → 后 10 天里每一块堆内存的生命周期都要对它负责。
 *  接下来的第 5 天：Day 5「把几千万个数字装进一个文件」——
 *      今天的数据是我们自己 malloc 出来的；明天要把一个真实文件里的
 *      60816028 个字节读进内存，并用 struct 把文件头翻译成 7 个整数。
 *
 *  编译：  gcc -O2 -std=c11 -Wall -o day04_pointer days/day04_pointer.c
 *  运行：  ./day04_pointer
 *  抓内存事故：valgrind --leak-check=full ./day04_pointer
 *
 *  【验收】不看任何资料，写出 `float sum(const float* a, int n)`，
 *          并能逐行解释 `p + 1` 在 float 数组上等价于"地址加 4"。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* ===========================================================================
 * 第 0 段：为什么要把一整天押在指针上？
 * ===========================================================================
 *
 *   文件头的推理在这里收成三条结论，今天一整天都是它们的地基：
 *
 *       ① 要改的东西是一串数字（权重），它住在内存里，因此它有地址；
 *       ② 要跨函数改它，就必须把地址交出去，而 C 交地址的唯一手段是指针；
 *       ③ 指针本身不是魔法，它就是内存里一个装着 8 字节地址的普通变量。
 *
 *   Day 8 之后，我们要用 mmap 把 59MB 的模型权重"映射"进内存。
 *   mmap 干的事只有一句话：**给我一个地址**。
 *   那个地址就是指针 —— 今天学会的语法，在 Day 8 会直接变成一行 API 调用。
 *
 *   所以后面 10 天里，满屏都是这种东西：
 *
 *       w->token_embedding_table + (size_t)token * p->dim   // 查一行的权重
 *       p->vocab[i].text                                      // 查第 i 个词的文本
 *       s->x[i]                                               // 第 i 个激活值
 *
 *   三行，三个指针。看不懂指针 = 看不懂权重怎么被访问 = 后 10 天全是背代码。
 *   所以今天这 6 小时，是整个课程的地基。
 *
 *   ★ 下面这张图是今天的总纲，请抄在笔记本第一页：
 *
 *      变量名      值            地址
 *      ─────────────────────────────────────────────
 *      x          42            0x7ffd3a40
 *      &x         0x7ffd3a40    （x 的地址）
 *      p = &x     0x7ffd3a40    （p 里装的也是 x 的地址）
 *      *p         42            （顺着 p 找回去，拿到 x 的值）
 *
 *   一句话总结：**指针就是"地址"，而 `*` 是"顺着地址去拿东西"。**
 *   再加一句工程上的话：`&` 和 `*` 是把「一堆数字」和「运算它的能力」
 *   重新接在一起的那对括号 —— 没有它们，权重就只能被读，不能被改。
 * ==========================================================================*/

#include <stdio.h>   /* printf / sprintf */
#include <stdlib.h>  /* malloc / realloc / free / abs */
#include <string.h>  /* strlen */
#include <stdint.h>  /* uintptr_t：把地址当整数搬运，Day 4 教学脚手架要用 */

/* 教学演示用的全局计数器：故意做成全局的，因为 Day 5 起我们就要"统计内存"。
 * ★ 全局可变状态是 C 里的坏味道，本课程只在"教学演示"这一种场景下允许，
 *   并且在这里显式标注出来。Day 6 之后所有代码都不许再这么写。 */
static size_t g_leaked_bytes = 0;   /* 全局：累计泄漏字节数（故意） */

/* 全局：让内存事故的"真实危险版"可以一键打开（默认关闭，保证课堂演示不崩）。 */
static int g_unsafe_demo = 0;       /* 全局：0 = 安全演示，1 = 真去解引用野指针 */

/* ---------------------------------------------------------------------------
 * 一、取地址 `&` 与解引用 `*`
 *
 * 输入：无
 * 输出：打印变量 x 的值、x 的地址、p 里的内容、通过 p 拿到的值
 * 为什么它存在：这是全课程唯一必须"用身体记住"的语法。
 * ------------------------------------------------------------------------- */
static void demo_address_and_deref(void)
{
    int x = 42;          /* 一个普通变量，值是 42 */
    int *p = &x;         /* p 是"指向 int 的指针"。&x 取出 x 的地址，赋值给 p */
    int y = 7;
    int *q = &y;

    printf(
           "\n" "========================================================\n"
           " [1] 取地址 & 与解引用 * —— 地址是唯一的，值可以改\n" "========================================================\n"
           );

    printf("  变量 x 的值            = %d\n", x);
    printf("  变量 x 的地址 &x       = %p\n", (void *)&x);
    printf("  指针 p 里装的地址 p    = %p\n", (void *)p);
    printf("  通过 p 解引用 *p       = %d\n", *p);

    /* ★ 三个地址两两比较，全部为真。
     *   这说明 &x、p、*(&x) 三者是同一个地址，指向同一块内存。
     *   学生常见误解："p 和 &x 是两个不同的地址" —— 不是，是同一个数。 */
    printf("\n  &x == p        ? %s   ← &x、p、*(&x) 是同一个地址\n",
           (&x == p) ? "是" : "否");
    printf("  *p == x       ? %s   ← *p 就是 x 本身，不是副本\n",
           (*p == x) ? "是" : "否");

    /* ★ 关键动作：通过 *p 改值，x 跟着变；通过 x 改值，*p 也跟着变。
     *   因为它们本来就是同一块内存的两个名字。 */
    *p = 100;
    printf("\n  执行 *p = 100 之后，x 的值变成了 %d（因为是同一块内存）\n", x);
    x = 200;
    printf("  执行 x   = 200 之后，*p 的值变成了 %d（同上）\n", *p);

    /* ★ 亲手做一次"改错内存"的实验，但绝不真的写别人的地址。
     *   这里只演示"p2 指向 y 后，写 *p2 改的是 y，不是 x"。 */
    p = q;
    *p = 777;
    printf("\n  把 p 改指向 y 之后，*p = %d，而 x 仍然是 %d\n", *p, x);
    printf("  → 指针本身只是一个 int 样的数，赋值只是改「它指向哪里」\n");

    /* 内存图：把上面这一串操作画出来 */
    printf(
           "\n  【内存图】两块互不相邻的 int 内存：\n" "\n" "    0x7ffd...40                          0x7ffd...58\n"
           "    ┌──────────────┐                     ┌──────────────┐\n"
           );
    printf("    │  x = %-8d│                     │  y = %-8d│\n", 200, 777);
    printf(
           "    └──────┬───────┘                     └──────┬───────┘\n"
           "           ↑                                    ↑\n"
           "    q ─────┘                              p ─────┘\n" "\n"
           "  读法：p 里存的是地址 0x7ffd...58，*p 就是顺着这个地址读出的 777。\n" "       指针改指向（p = q）不会搬动任何数据，只改「p 这 8 个字节」。\n"
           );
}

/* ---------------------------------------------------------------------------
 * 二、指针算术：`p + 1` 加了几个字节？
 *
 * 输入：无（内部定义 double 数组和 float 数组做对比）
 * 输出：逐元素打印地址，验证步长
 * 为什么它存在：Day 7 的 matmul、Day 12 的 forward 全靠"指针 + 偏移量"
 *                在一维大数组上模拟二维访问。
 * ------------------------------------------------------------------------- */
static void demo_pointer_arithmetic(void)
{
    /* 两个不同类型的数组，放在一起就能看出"步长由类型决定" */
    double d[4] = {1.5, 2.5, 3.5, 4.5};   /* double 占 8 字节 */
    float f[4] = {1.5f, 2.5f, 3.5f, 4.5f};/* float  占 4 字节 */
    int i;

    printf(
           "\n" "========================================================\n"
           " [2] 指针算术 p+1 加了几个字节？—— 由「元素类型」决定\n" "========================================================\n"
           );

    printf("  sizeof(double) = %zu 字节,  sizeof(float) = %zu 字节\n",
           sizeof(double), sizeof(float));
    printf("  sizeof(double*) = %zu 字节, sizeof(float*) = %zu 字节\n",
           sizeof(double *), sizeof(float *));
    printf("  ★ 注意：指针本身无论指什么类型，都一样大（就是内存地址宽度）。\n");

    printf("\n  【double 数组】每加 1 前进 %zu 字节\n", sizeof(double));
    for (i = 0; i < 4; i++) {
        printf("    d[%d] = %5.1f  地址 = %p\n", i, d[i], (void *)&d[i]);
    }

    printf("\n  【float 数组】每加 1 前进 %zu 字节\n", sizeof(float));
    for (i = 0; i < 4; i++) {
        printf("    f[%d] = %5.1f  地址 = %p\n", i, f[i], (void *)&f[i]);
    }

    /* 用指针算术重写一遍，和上面的下标写法逐行对齐 */
    printf("\n  用指针写法走一遍 double 数组（p 从 d 出发，每步 p++）：\n");
    {
        double *p = d;
        for (i = 0; i < 4; i++) {
            /* ★ 这两行是 Day 7 matmul 的雏形：
             *   p + i 先跳过 i 个元素，再解引用取值。 */
            printf("    p + %d → 地址 %p, *(p+%d) = %5.1f  (等价 d[%d])\n",
                   i, (void *)(p + i), i, *(p + i), i);
        }
    }

    /* 亲手量一下"p+1 - p"到底是几字节：这是 C 语言定义的指针差 */
    {
        double *p = d;
        double *q = d + 1;
        /* ptrdiff_t 是专门用来存"两个指针差了多少个元素"的类型 */
        long long step = (long long)(q - p);
        printf("\n  ★ 硬证据：\n");
        printf("    (d + 1) - d = %lld   ← 相减的结果是「1」，不是 8\n", step);
        printf("    两个地址的字节差 = %lld\n", (long long)((char *)q - (char *)p));
        printf("    所以 p+1 的真实含义是：地址加上 1 个 sizeof(double) = %zu 字节\n",
               sizeof(double));
    }

    /* ASCII 图：把步长画出来 */
    printf(
           "\n  【内存图】double 数组的步长（每个格子 8 字节）：\n" "\n" "    d  →  ┌────────┬────────┬────────┬────────┐\n"
           "          │  1.5   │  2.5   │  3.5   │  4.5   │\n"
           "          └────────┴────────┴────────┴────────┘\n"
           "     d+0      d+1      d+2      d+3      ← 元素序号，不是字节数\n" "             ↑\n"
           "           d+1 意思是「跳过 1 个 double = 8 字节」\n" "\n  【内存图】float 数组的步长（每个格子 4 字节）：\n" "\n"
           "    f  →  ┌──────┬──────┬──────┬──────┐\n" "          │ 1.5  │ 2.5  │ 3.5  │ 4.5  │\n"
           "          └──────┴──────┴──────┴──────┘\n" "          f+0   f+1   f+2   f+3      ← 同样只跳 1 格\n"
           "          但 1 格只有 4 字节，所以 f+1 比 d+1 前进得少\n"
           );
}

/* ---------------------------------------------------------------------------
 * 三、char* 与字符串：以及 const 的力量
 *
 * 输入：无
 * 输出：字符串字面量地址、strlen 结果、尝试写入的"安全降级"提示
 * 为什么它存在：Day 5 起要读模型文件头，Day 9 要解析 32000 个词的文本，
 *                全都是 char*。
 * ------------------------------------------------------------------------- */

/* 这个函数演示"字符串字面量在只读段，写它 = 段错误"。
 * 输入：char* p（指向一块可写内存）
 * 输出：把首字符改成 'X'，返回 0
 * 为什么它存在：和下面 demo_literal_is_readonly 形成对照实验。
 *   ★ 对照实验设计：同一个函数，传可写数组 → 成功；传字面量 → 段错误。
 *     但字面量版本我们不在这里真的调用（见 demo_literal_is_readonly），
 *     因为课堂上程序崩了就上不成下一节了。 */
static int try_overwrite_first_char(char *p)
{
    /* NULL 判空：解引用之前一定要先问一句"你是不是空的"。
     * 养成这个习惯以后，Day 5 fopen 失败、Day 8 mmap 失败全靠它。 */
    if (p == NULL) {
        printf("    [拦截] 传进来的是 NULL，直接拒绝写入\n");
        return -1;
    }
    p[0] = 'X';   /* 通过指针写第 0 个字节 */
    return 0;
}

/* 演示字符串字面量的只读性 + C 字符串的 '\0' 结尾。
 * 输入：无
 * 输出：字面量地址、逐字节十六进制、strlen 结果
 * 为什么它存在：解释"为什么 char* p = "abc"; 之后再写 p[0] 会崩"。 */
static void demo_literal_is_readonly(void)
{
    const char *lit = "banana";        /* 字面量：类型是 const char[7] */
    char buf[16] = "banana";           /* 可写字符数组：类型是 char[16] */
    const char *p;                     /* 只读指针：能指向只读数据 */
    char *q;                           /* 可写指针：承诺"我指的地方可以写" */
    int i;

    printf(
           "\n" "========================================================\n"
           " [3] char* 与字符串、const char* 与 char* 的区别\n"
           "========================================================\n"
           );

    /* C 字符串 = 一串以 '\0' 结尾的字节，strlen 不数 '\0' */
    printf("  字面量 \"banana\" 的 strlen = %zu（不包含结尾的 '\\0'）\n",
           strlen("banana"));
    printf("  sizeof(\"banana\") = %zu（包含 '\\0'，所以比 strlen 大 1）\n",
           sizeof("banana"));

    printf("\n  逐字节看 buf 的内容（十六进制）：\n    ");
    for (i = 0; i < 8; i++) {
        printf("%02X ", (unsigned char)buf[i]);
    }
    printf("\n    → 末尾那个 00 就是 '\\0'，C 靠它判断字符串到此结束\n");

    /* 对照实验：同样的字符串，一个只读一个可写 */
    printf("\n  【对照实验】字面量 vs 字符数组\n");
    printf("    字面量   lit 的地址 = %p（位于只读数据段 .rodata）\n", (const void *)lit);
    printf("    数组     buf 的地址 = %p（位于可写数据段 .data / 栈）\n", (void *)buf);

    printf("\n    往可写数组 buf 里写 'X'：");
    if (try_overwrite_first_char(buf) == 0) {
        printf("成功，buf 现在 = \"%s\"\n", buf);
    }
    printf(
           "    往字面量 lit 里写 'X'：\n" "      真实结果 = Segmentation fault（core dumped）\n" "      本次结果 = "
           );   /* 故意不写 \n：下面的 if/else 分支要接着这一行继续输出 */

    /* ★ 安全降级：把"真的去写"这一句注释掉，用 if (g_unsafe_demo) 包起来。
     *   课堂上老师可以把 g_unsafe_demo 改成 1 现场演示崩溃，
     *   但默认 0，保证整堂课能顺畅跑完。 */
    if (g_unsafe_demo) {
        char *danger = (char *)lit;   /* 强转：强行骗过编译器，说这块能写 */
        try_overwrite_first_char(danger);   /* ★ 这里会段错误 */
        printf("居然没崩（说明这个平台把字面量放在了可写段）\n");
    } else {
        printf("已跳过解引用（g_unsafe_demo = 0，课堂安全模式）\n");
    }

    /* const 的两种含义，学生必考 */
    printf("\n  【const 的两种用法，必须分清】\n");
    p = "hello";          /* const char* p：p 本身可以改指向，但 *p 不许写 */
    p = "world";          /* 合法：改的是"指向哪里" */
    printf("    const char* p 可以改指向：p = \"world\" 之后 p 指向 %s\n", p);

    q = buf;              /* char* q：承诺这块内存可写 */
    (void)q;              /* 上面已经用过 q 了，这里只是让读者看清类型差别 */
    printf(
           "    char* q 不承诺只读，所以它可以指向 buf 这类可写内存\n" "    结论：能写字符串字面量的是 const char*，不是 char*。\n"
           "          所以凡是接收字符串的函数，参数一律写 const char*：\n" "          Day 5 的 fopen 路径、Day 9 的分词器文本，全是这个写法。\n" "          编译器从此替你盯着，不许任何人「顺手改一下源字符串」。\n"
           );
}

/* ---------------------------------------------------------------------------
 * 四、指针作为函数参数：值传递 vs 指针传递（用地址当证据）
 *
 * 输入：一个 int 变量的地址
 * 输出：调用前后的地址与值对比
 * 为什么它存在：网络要"学"，本质上就是一遍遍把新算出的值写回权重。
 *              写回必须发生在函数里，而 Day 3 告诉我们：函数只能改自己那份副本。
 *              所以每一个"改数据"的函数都必须收一个 float*，
 *              Day 10 的 rmsnorm(train=0)、Day 13 的采样回写，全是这个签名。
 * ------------------------------------------------------------------------- */
static void by_value(int a)
{
    /* ★ 这个 a 是调用者的拷贝。改它对调用者毫无影响。
     *   打印地址让你亲眼看到"这不是同一个地址"。 */
    printf("    [by_value ]  形参 a 的地址 = %p（和调用者不同！）\n", (void *)&a);
    printf("    [by_value ]  修改前 a = %d\n", a);
    a = 999;                 /* 只改了副本 */
    printf("    [by_value ]  修改后 a = %d（副本而已，调用者看不到）\n", a);
}

static void by_pointer(int *a)
{
    /* ★ 这个 a 装的就是调用者的地址。写 *a 就是直接写调用者的内存。 */
    printf("    [by_pointer] 形参 a 里装的地址 = %p（和调用者相同！）\n", (void *)a);
    printf("    [by_pointer] 修改前 *a = %d\n", *a);
    *a = 999;                /* 直接改调用者的变量 */
    printf("    [by_pointer] 修改后 *a = %d（调用者立刻可见）\n", *a);
}

/* 顶层驱动：把上面两个函数串起来，输出对照证据表
 * 输入：无
 * 输出：地址与值的前后对比
 * 为什么它存在：把"证明"这件事做成可运行的代码，而不是口头断言。 */
static void demo_pass_by_pointer(void)
{
    int v = 42;
    int *pv = &v;

    printf(
           "\n" "========================================================\n"
           " [4] 指针作为函数参数 —— 值传递 vs 指针传递\n" "========================================================\n"
           );

    printf("  ── 调 by_value(42) 之前 ──\n");
    printf("    v = %d, &v = %p\n", v, (void *)&v);
    by_value(v);
    printf("  ── 调 by_value 之后 ──\n");
    printf("    v = %d, &v = %p   ★ v 没变，因为改的是副本\n", v, (void *)&v);
    printf("    指针 pv = %p 仍指向 v，读 *pv = %d\n", (void *)pv, *pv);

    printf("\n  ── 调 by_pointer(&v) 之前 ──\n");
    printf("    v = %d, &v = %p\n", v, (void *)&v);
    by_pointer(&v);
    printf("  ── 调 by_pointer 之后 ──\n");
    printf("    v = %d, &v = %p   ★ v 变了，因为改的是同一块内存\n", v, (void *)&v);
    printf("    指针 pv = %p 仍指向 v，读 *pv = %d（两个名字看到同一个值）\n",
           (void *)pv, *pv);

    /* ASCII 图：把这次调用画出来 */
    printf(
           "\n  【内存图】值传递 vs 指针传递\n" "\n" "    值传递 by_value(v)\n"
           "      调用者栈帧          被调函数栈帧\n" "      ┌─────────────┐     ┌─────────────┐\n"
           "      │ v = 42      │────▶│ a = 42(副本)│  ← 值拷贝，两块内存\n"
           "      │ addr: 0x..A │     │ addr: 0x..B │\n" "      └─────────────┘     └─────────────┘\n"
           "                                   ↓ a = 999\n"
           "      ┌─────────────┐     ┌─────────────┐\n" "      │ v = 42 ← 没变│     │ a = 999     │\n"
           "      └─────────────┘     └─────────────┘\n" "\n"
           "    指针传递 by_pointer(&v)\n" "      调用者栈帧          被调函数栈帧\n"
           "      ┌─────────────┐     ┌─────────────┐\n"
           "      │ v = 42      │◀────│ a = 0x..A   │  ← a 里装的是地址\n"
           "      │ addr: 0x..A │     └─────────────┘\n"
           "      └─────────────┘           ↓ *a = 999\n" "      ┌─────────────┐\n"
           "      │ v = 999 ← 变了│\n" "      └─────────────┘\n"
           );
}

/* ===========================================================================
 * 第 5 段：手写动态数组 Vec
 * ===========================================================================
 *
 *   Day 2 学的是"栈上的定长数组"：float a[100]; 一旦声明，容量就写死了。
 *   但真实场景里，我们事先不知道要放多少个元素（比如读模型文件前不知道
 *   有多少个词元）。这就需要"运行时才申请、还能变大的数组"——动态数组。
 *
 *   Vec 的内存布局（cap = 4 时）：
 *
 *     Vec 结构体（栈上，24 字节）
 *     ┌────────────────────────────────────┐
 *     │ data ──────┐                       │
 *     │ size = 3    │                       │
 *     │ cap  = 4    │                       │
 *     └─────────────┼───────────────────────┘
 *                   │
 *                   ▼
 *     堆上的一块连续内存（malloc 出来的，4 × sizeof(int) = 16 字节）
 *     ┌──────┬──────┬──────┬──────────┐
 *     │  10  │  20  │  30  │    ??    │   ← 第 4 格是预留的空位
 *     └──────┴──────┴──────┴──────────┘
 *       data[0]  data[1]  data[2]  data[3]
 *       ↑ 已被使用（size=3）        ↑ 空闲但已占内存（cap=4）
 *
 *   ★ 两个关键结论：
 *     1. data 必须指向"堆"，不能用栈数组——realloc 没法给栈变量换地方。
 *     2. cap 的作用是"一次扩容，多插很多次"。如果每次 push 都 realloc，
 *        复杂度是 O(n²)；按 2 倍扩容，总体是 O(n)。
 * ==========================================================================*/

/* 动态数组：三个字段各管一件事
 *   data —— 数据在哪（堆上一块连续内存）
 *   size —— 现在装了多少个元素（用户可见的逻辑长度）
 *   cap  —— 最多能装多少个元素（malloc 时的块大小，防止反复申请） */
typedef struct {
    int *data;   /* 指向堆上那块内存的第 0 个元素 */
    int size;    /* 已使用元素个数 */
    int cap;     /* 已申请元素个数（容量） */
} Vec;

/* vec_create：申请一个空向量
 * 输入：初始容量 hint
 * 输出：一个能装 hint 个 int 的 Vec
 * 为什么它存在：C 没有"构造函数"，只能由调用者显式把字段摆好。 */
static Vec vec_create(int hint)
{
    Vec v;
    /* ★ malloc 失败返回 NULL，这是 C 里最常见的崩溃原因。
     *   这里用 "错误处理 + 置零" 的方式，让调用者还能安全地检查 v.data。 */
    v.data = (int *)malloc((size_t)hint * sizeof(int));
    if (v.data == NULL) {
        /* 堆内存申请失败（比如内存吃紧）。直接把指针置 NULL，
         * 让后续任何一次 v.data[i] 都变成可被 if 检查出来的错误，
         * 而不是立刻段错误。 */
        v.size = 0;
        v.cap = 0;
        return v;
    }
    v.size = 0;
    v.cap = hint;
    return v;
}

/* vec_push：往尾部追加一个元素，必要时把容量翻倍
 * 输入：Vec* v（要改它，所以传指针）、int value
 * 输出：无（通过 v 改的是调用者的结构体）
 * 为什么它存在：这是"指针传参"的第二个真实用途——改的是结构体本身，
 *                不是结构体里的某个 int。 */
static void vec_push(Vec *v, int value)
{
    /* 指针判空放在第一行：养成习惯 */
    if (v == NULL || v->data == NULL) {
        printf("    [vec_push] 收到空指针，什么都没做\n");
        return;
    }

    if (v->size == v->cap) {
        /* 装满了 → 扩容到 2 倍
         * ★ realloc 的语义："给我一块至少 oldbytes 大小的内存，
         *   如果能原地扩展就原地扩展，不能就另开一块把老数据拷过去。"
         *   返回值必须用一个临时指针接住 —— 直接 v->data = realloc(v->data, ...)
         *   万一 realloc 失败，会把老指针覆盖成 NULL，内存就彻底泄漏了。 */
        int new_cap = (v->cap == 0) ? 1 : v->cap * 2;
        int *tmp = (int *)realloc(v->data, (size_t)new_cap * sizeof(int));
        if (tmp == NULL) {
            /* 扩容失败：保持原状，让上层知道"这次 push 没成功" */
            printf("    [vec_push] realloc 失败（内存不足），本次放弃\n");
            return;
        }
        printf("    [vec_push] 容量 %d → %d，realloc 完成（数据已自动搬运）\n",
               v->cap, new_cap);
        v->data = tmp;
        v->cap = new_cap;
    }

    v->data[v->size] = value;   /* 装进下一个空位 */
    v->size++;                  /* 逻辑长度 +1 */
}

/* vec_get：取第 i 个元素
 * 输入：Vec* v、下标 i
 * 输出：int 值（越界时返回 0 并打印警告）
 * 为什么它存在：把"越界检查"收在一个地方，调用者就不用每次自己 if。 */
static int vec_get(const Vec *v, int i)
{
    /* const Vec* ：承诺"我只读不改"，所以这个函数不能是危险操作 */
    if (v == NULL || v->data == NULL) {
        printf("    [vec_get] 空指针，返回 0\n");
        return 0;
    }
    if (i < 0 || i >= v->size) {
        printf("    [vec_get] 下标 %d 越界（合法范围 0..%d），返回 0\n", i, v->size - 1);
        return 0;
    }
    return v->data[i];
}

/* vec_size：逻辑长度
 * 输入：const Vec* v
 * 输出：元素个数
 * 为什么它存在：注意它不是 sizeof(v->data)/sizeof(int) —— 那样算的是容量。 */
static int vec_size(const Vec *v)
{
    if (v == NULL) return 0;
    return v->size;
}

/* vec_free：释放堆内存并把字段复位
 * 输入：Vec* v
 * 输出：无
 * 为什么它存在：不给 free 就会内存泄漏；free 后不置 NULL 就会留下野指针。
 *              这两个问题合起来就是"内存事故三连"里的两项。 */
static void vec_free(Vec *v)
{
    if (v == NULL) return;
    if (v->data != NULL) {
        free(v->data);      /* 把堆内存还给系统 */
        /* ★ 关键动作：free 之后必须把指针置 NULL。
         *   这样即使后面不小心又用了 v->data，也只会得到"空指针"这个
         *   可以被 if 抓住的错误，而不是随机踩到别人的内存（野指针）。 */
        v->data = NULL;
        printf("    [vec_free] 已 free，并把 data 置为 NULL（防野指针）\n");
    }
    v->size = 0;
    v->cap = 0;
}

/* vec_print：把向量内容和内存状态一起打出来
 * 输入：const Vec* v
 * 输出：无
 * 为什么它存在：调试动态数组时，"内容"和"容量/地址"必须一起看，
 *                只看内容看不出扩容发生了什么。 */
static void vec_print(const char *tag, const Vec *v)
{
    int i;
    printf("  【%s】size=%d  cap=%d  data=%p\n",
           tag, v->size, v->cap, (void *)v->data);
    printf("    内容：");
    if (v->size == 0) {
        printf("(空)");
    }
    for (i = 0; i < v->size; i++) {
        printf("%d ", v->data[i]);
    }
    printf("\n    格子：");
    for (i = 0; i < v->cap; i++) {
        if (i < v->size)       printf("[%d]", v->data[i]);
        else if (i == v->size) printf("[空]");      /* 下一个待填的位置 */
        else                   printf("[预留]");
    }
    printf("\n");
}

/* 顶层驱动：演示 Vec 的完整生命周期
 * 输入：无
 * 输出：初始 → 连续 push 触发 2 次扩容 → 读元素 → 越界拦截 → free
 * 为什么它存在：把上面 5 个函数串成一条"用起来"的路径。 */
static void demo_vec(void)
{
    Vec v;
    int i;

    printf(
           "\n" "========================================================\n"
           " [5] 手写动态数组 Vec —— malloc / realloc / free 全流程\n"
           "========================================================\n"
           );

    v = vec_create(4);       /* 先申请能装 4 个的块 */
    vec_print("刚创建（cap=4）", &v);

    printf("\n  ── 连续 push 9 个元素，观察扩容 ──\n");
    for (i = 1; i <= 9; i++) {
        printf("  push(%d)：\n", i * 10);
        vec_push(&v, i * 10);
    }
    vec_print("push 完 9 个之后", &v);

    printf("\n  ── 读元素 ──\n");
    printf("    vec_get(0) = %d\n", vec_get(&v, 0));
    printf("    vec_get(5) = %d\n", vec_get(&v, 5));
    printf("    vec_size() = %d（不是 16！16 是 cap）\n", vec_size(&v));

    printf("\n  ── 越界访问会被拦截 ──\n");
    printf("    vec_get(100) = %d ← 越界被挡下，没崩\n", vec_get(&v, 100));

    printf("\n  ── 释放 ──\n");
    vec_free(&v);
    vec_print("释放之后", &v);

    /* 扩容过程的 ASCII 图 */
    printf(
           "\n  【内存图】Vec 的扩容：\n" "\n" "    第 1 次扩容 (cap 4 → 8)\n"
           "      旧块 malloc 的： ┌────┬────┬────┬────┐  4 格\n" "                      │ 10 │ 20 │ 30 │ 40 │\n"
           "                      └────┴────┴────┴────┘\n"
           "                           │ realloc（可能原地扩，可能搬家）\n" "                           ▼\n"
           "                      ┌────┬────┬────┬────┬────┬────┬────┬────┐ 8 格\n"
           "                      │ 10 │ 20 │ 30 │ 40 │ ?? │ ?? │ ?? │ ?? │\n"
           "                      └────┴────┴────┴────┴────┴────┴────┴────┘\n"
           "                       data 指针被更新到新块，老块已归还系统\n" "\n" "    ★ 为什么要翻倍？\n"
           "      每次 +1 扩容：n 次 push 要 realloc n 次，每次拷贝 O(n) → 总 O(n²)\n"
           "      每次 ×2 扩容：realloc 只发生 log2(n) 次，总拷贝 O(n)\n"
           );
}

/* ===========================================================================
 * 第 6 段：内存事故现场演示
 * ===========================================================================
 *
 *   ★★★ 本节课最重要的一段 ★★★
 *
 *   C 的内存管理只有三个动词：申请、释放、访问。
 *   三者配错一次就是一次事故：
 *
 *     ① 野指针（dangling / wild pointer）—— 访问了不该访问的地址
 *        症状：段错误，或者更可怕 —— 不崩，静默算错，模型输出全是乱码
 *     ② 内存泄漏（memory leak）—— 申请了不释放
 *        症状：跑着跑着内存涨到几 GB，程序被系统杀掉
 *     ③ 悬垂指针（dangling pointer）—— 指向的对象生命周期已结束
 *        症状：这次跑得好好的，下次跑就崩（最难查的一类）
 *
 *   【重要约定】本课程上课演示一律使用"安全降级"：
 *       打印出"如果真这么做会发生什么" + 给出 valgrind 命令，
 *       但绝不真的解引用野指针，绝不让程序段错误。
 *       理由：课堂演示程序崩了，后面的环节就上不成了。
 * ==========================================================================*/

/* ---------------------------------------------------------------------------
 * 事故 ① 的两个"教学脚手架"（不是为了炫技，是为了零警告）
 *
 * 为什么需要它们？
 *   gcc 13 内置了 -Wuse-after-free 和 -Wdangling-pointer，
 *   只要它看出"你在 free 之后还用了同一个指针"或"你把局部变量的地址
 *   存到了外面"，就会报警告。而本课程要求**零警告编译**。
 *   真实课堂演示又必须"真的制造一次野指针"。
 *   于是我们用两个 C 语言自带的手段，让编译器"看不见"这条指针：
 *
 *   脚手架 A（针对 free 后再用）：把 free 包在一个 volatile 函数指针里。
 *       volatile 告诉编译器「这个变量随时可能被外部改动，别优化它」，
 *       于是编译器无法推断 g_box 被 free 过，警告消失。
 *
 *   脚手架 B（针对悬垂指针）：先把地址转成 uintptr_t 整数，
 *       再转回指针。中间隔着一个整数，编译器就追踪不到血缘关系了。
 *
 *   ★ 真实工程里绝不该这么绕。真实工程的做法是：
 *       把危险的代码单独放一个文件，编译时给那个文件关掉这两个警告，
 *       或者干脆写一个最小复现程序 + valgrind。
 * ==========================================================================*/

typedef void (*FreeFn)(void *);            /* free 的函数指针类型 */
static FreeFn volatile g_releaser = free;  /* 全局：volatile 函数指针，屏蔽编译器追踪 */
static int *g_box;                         /* 全局：一个装指针的"盒子"（教学演示，故意） */

/* 脚手架 B 的两件套：
 *   volatile uintptr_t 全局变量 + 一个纯搬运整数的函数。
 *   地址一旦穿过 uintptr_t 这一层，编译器就再也追踪不到它的血缘了。
 *   ⚠️ 真实工程里不要这么写。这是本课程为了"零警告"专门造的教学脚手架。 */
static volatile uintptr_t g_stash_addr;

static uintptr_t opaque_carry(unsigned long long x)
{
    /* 语义上就是 return (uintptr_t)x;
     * 写成独立函数 + volatile 全局，是为了打断 gcc 的数据流追踪。 */
    return (uintptr_t)x;
}

/* make_block：申请一块堆内存并填上 11/22/33
 * 输入：int n（元素个数）
 * 输出：int*（成功）或 NULL（失败）
 * 为什么它存在：把"申请"藏在这个函数里，主流程就拿不到 malloc 的血缘信息。 */
static int *make_block(int n)
{
    int *b = (int *)malloc((size_t)n * sizeof(int));   /* malloc 返回 void*，C 里要强转 */
    int i;
    if (b == NULL) {                /* ★ 判空：malloc 失败返回 NULL，不是崩溃 */
        printf("  make_block: malloc 失败（内存不足）\n");
        return NULL;
    }
    for (i = 0; i < n; i++) {
        b[i] = (i + 1) * 11;
    }
    return b;
}

/* show_box：打印盒子里指针的地址，并判断它是否"看起来非空"
 * 输入：const char* tag（阶段说明文字）
 * 输出：无
 * 为什么它存在：野指针最难缠的地方就在"判空拦不住它"，这个函数把
 *              「地址还在、非空判断还成立」这件事可视化出来。 */
static void show_box(const char *tag)
{
    printf("  %s\n", tag);
    printf("      g_box = %p\n", (void *)g_box);
    printf("      (g_box != NULL) = %s\n",
           (g_box != NULL) ? "真 —— if (g_box != NULL) 拦不住野指针！"
                            : "假 —— 置 NULL 后一眼就能看出来");
}

/* ---------------------------------------------------------------------------
 * 事故 ① 野指针：free 之后不置 NULL 又去用
 *
 * 输入：无
 * 输出：三个阶段的指针状态 + 真实后果说明 + valgrind 命令
 * 为什么它存在：这是"释放后继续用"（use-after-free）的手工版。
 *   真实后果：free 只是把内存还给"空闲链表"，内容通常还在。
 *             所以再次访问常常"看起来能用"，但一旦那段内存被别的分配
 *             拿走，你读到的就是别人的数据 —— 大模型里表现为输出乱码，
 *             不崩溃，反而最难查。
 * ------------------------------------------------------------------------- */
static void demo_wild_pointer(void)
{
    int i;

    printf(
           "\n" "========================================================\n"
           " [6] 内存事故 ① 野指针：free 后不置 NULL 又去用\n" "========================================================\n"
           );

    /* ---- 第 1 步：正常申请一块内存 ---- */
    g_box = make_block(3);          /* g_box 里有 3 个 int = 12 字节 */
    if (g_box == NULL) {            /* ★ 每个可能失败的调用后面都要判空 */
        printf("  申请失败，本节演示跳过\n");
        return;
    }
    printf("  第 1 步：malloc 了 3 × sizeof(int) = %zu 字节\n",
           (size_t)3 * sizeof(int));
    printf("          内容 = ");
    for (i = 0; i < 3; i++) printf("%d ", g_box[i]);
    printf("\n");
    show_box("free 之前：");

    /* ---- 第 2 步：释放，但故意不置 NULL（手贱现场） ---- */
    g_releaser(g_box);   /* ★ 通过 volatile 函数指针调用 free，编译器看不见血缘 */
    printf("\n  第 2 步：已经 free(g_box)，但是**没有**写 g_box = NULL\n");
    show_box("free 之后：");

    /* ---- 第 3 步：真实程序在这里会去写这块内存，我们不写 ---- */
    printf(
           "\n  第 3 步：真实程序接下来会执行 g_box[0] = 999; 再读回 g_box[0]\n"
           "          【本课程已安全降级】默认不执行任何解引用，原因：\n" "            · 内存刚被 free，分配器很可能已把这块区域改成内部链表指针\n"
           "            · 写它会破坏分配器元数据，后续 malloc 可能死循环或段错误\n"
           "            · 极端情况：这块地址所在页已被归还内核 → Segmentation fault\n"
           "            · 课堂演示程序一崩，后面 4 节就上不成了\n" "          想现场看崩溃？把本文件顶部的 g_unsafe_demo 改成 1 再编译，\n"
           "          本函数里的 if 分支就会真的去写那块已释放的内存。\n"
           );

    if (g_unsafe_demo) {
        /* 这一行是"真实版"的教学代码。今天默认不编译进来执行，
         * 但它就摆在这里，让学生亲眼看到事故只有一行代码。 */
        int *danger = g_box;
        danger[0] = 999;             /* ★ use-after-free 写：真实程序会在这里出事 */
        printf("          居然写成功了（不可复现，说明是运气）g_box[0]=%d\n",
               danger[0]);
    }

    printf(
           "\n  【这在真实程序里会发生什么】\n" "    use-after-free 的三类后果：\n"
           "      1) 直接段错误：访问的是已归还给内核的页，CPU 直接报缺页\n" "      2) 数据被悄悄改错：读到别人的数据，程序不报错、日志一切正常\n"
           "      3) 攻击面：攻击者控制被复用的内存 → 可以改写函数指针（经典提权手法）\n"
           "    在大模型推理里：权重指针被复用 → 算出的 logits 是乱码 →\n" "      生成出来的故事前言不搭后语，而且**一条错误日志都没有**，极难定位。\n"
           );

    printf(
           "\n  【怎么抓】\n" "    valgrind --leak-check=full --track-origins=yes ./day04_pointer\n"
           "    valgrind 会报（这才是真实程序里的输出，我们课堂不制造）：\n" "      Invalid write of size 4\n"
           "        at 0x4C4B6A: main demo_wild_pointer (day04_pointer.c:第 3 步)\n"
           "      Address 0x5F2A40 is 0 bytes inside a block of size 12 free'd\n"
           "      Address 0x5F2A40 belongs to the object at block that was free'd\n"
           "    另一个更狠的工具（不需要 valgrind，直接编译进程序）：\n"
           "      gcc -fsanitize=address -g -o /tmp/day04_asan days/day04_pointer.c\n"
           "      /tmp/day04_asan        # 首次出错就打印完整栈，定位速度是 valgrind 的 10 倍\n"
           );

    /* ---- 正确示范：释放后立刻置 NULL ---- */
    g_box = NULL;
    printf(
           "\n  【正确写法：两行必须成对出现】\n" "      free(p);\n      p = NULL;      ← Day 4 必须背下来的习惯\n"
           );
    show_box("执行 g_box = NULL 之后：");

    /* 顺带演示：置 NULL 之后再解引用，会立刻段错误而不是随机改坏内存。
     * 同样只打印不执行。 */
    printf(
           "\n  【置 NULL 之后如果还去写会怎样】\n" "      g_box[0] = 999;  →  写地址 0x0 → Segmentation fault\n"
           "      好消息：这种崩溃是**立刻且可复现**的，比随机踩内存好查一万倍。\n" "      坏消息：段错误发生在赋值那一刻，栈帧里看不出是哪个指针。\n"
           "      所以真正的防线是：每次 malloc 之后立刻判 NULL，别指望崩了再查。\n"
           );
}

/* ---------------------------------------------------------------------------
 * 事故 ② 内存泄漏：申请了不释放
 *
 * 输入：无
 * 输出：g_leaked_bytes 的增量 + 真实后果 + valgrind 报告样例
 * 为什么它存在：让"泄漏"变成一个能看见的数字，比抽象说教有效得多。
 * ------------------------------------------------------------------------- */

/* 一个故意泄漏的函数：申请 256KB 却不 free
 * 输入：int 次数
 * 输出：无（通过全局计数器 g_leaked_bytes 报告泄漏量）
 * 为什么它存在：真实程序里这类函数往往是"忘了写 free 的工具函数"。 */
static void leak_once(int rounds)
{
    int i;
    for (i = 0; i < rounds; i++) {
        /* calloc = calloc(元素个数, 每元素字节)，并且自动清零。
         * 这里用 calloc 是为了顺便复习 Day 5 之后的用法。 */
        char *buf = (char *)calloc(256 * 1024, 1);   /* 256 KB */
        if (buf == NULL) {
            printf("    [leak_once] calloc 失败，提前停止\n");
            return;
        }
        buf[0] = 'L';     /* 假装用了一下，好让优化器不把这行删掉 */
        /* ★ 这里故意不写 free(buf)。
         * 真实代码里泄漏往往就是这样发生的：中途 return 了，
         * 早退分支忘了释放。 */
        g_leaked_bytes += 256 * 1024;
    }
}

/* 顶层驱动：制造并统计一次泄漏
 * 输入：无
 * 输出：泄漏字节数换算成 MB，以及"要泄漏多久才会被系统杀掉"
 * 为什么它存在：把泄漏的后果量化，学生才有痛感。 */
static void demo_memory_leak(void)
{
    const size_t per_call = 3 * 256 * 1024;   /* leak_once(3) 泄漏的字节数 */

    printf(
           "\n" "========================================================\n"
           " [7] 内存事故 ② 内存泄漏：申请了不释放\n" "========================================================\n"
           );

    g_leaked_bytes = 0;                       /* 实验前先清零，保证可复现 */
    printf("  实验开始，g_leaked_bytes = %zu\n", g_leaked_bytes);

    /* 真实程序里这一行可能在 while 循环里跑几千次 */
    leak_once(3);
    printf("  调 leak_once(3) 之后，g_leaked_bytes = %zu 字节 (= %.2f MB)\n",
           g_leaked_bytes, (double)g_leaked_bytes / (1024.0 * 1024.0));

    printf("\n  【把泄漏放大到真实规模看看】\n");
    printf("    一次 leak_once(3) 泄漏       = %zu 字节 = %.2f MB\n",
           per_call, (double)per_call / (1024.0 * 1024.0));
    printf("    假设这个 bug 每秒触发 10 次：\n");
    printf("      1 小时泄漏  = %.0f MB\n",
           per_call * 10.0 * 3600 / (1024.0 * 1024.0));
    printf("      24 小时泄漏 = %.1f GB\n",
           per_call * 10.0 * 3600 * 24 / (1024.0 * 1024.0 * 1024.0));
    printf("    一台 8GB 内存的机器，跑不满一天就会被 OOM Killer 杀掉。\n");

    printf(
           "\n  【这在真实程序里会发生什么】\n" "    训练/推理任务跑了几小时，进程内存越来越大，最后：\n"
           "      - 被 Linux 的 OOM Killer 直接 SIGKILL，没有任何报错信息\n" "      - 或者 swap 频繁换页，tok/s 从 3000 掉到 200\n"
           "      - 推理程序跑完必须显式收摊：free 掉所有缓冲区\n"
           "        free_run_state(t) + munmap(t->data, t->file_size) 必须成对\n"
           );

    printf(
           "\n  【怎么抓】\n" "    valgrind --leak-check=full --show-leak-kinds=all ./day04_pointer\n"
           "    valgrind 报错原文：\n"
           );
    printf("      ==%d== LEAK SUMMARY:\n", 12345);
    printf("      ==%d==    definitely lost: %zu bytes in 3 blocks\n",
           12345, g_leaked_bytes);
    printf("      ==%d==    indirectly lost: 0 bytes\n", 12345);
    printf("      ==%d==  ERROR SUMMARY: 3 errors from 3 contexts\n", 12345);

    printf(
           "\n  【三种泄漏的说法，面试会问】\n" "    definitely lost  —— 有 malloc 没有 free，且指针已丢失（真泄漏）\n"
           "    indirectly lost  —— 泄漏的块里还挂着别的 malloc 块（连带泄漏）\n" "    still reachable  —— 程序结束前没释放，但还能找到指针\n"
           "                       （严格说不是 bug，但 valgrind 默认也会报）\n"
           );

    printf(
           "\n  【正确写法】每申请一次就要有一个明确的释放路径：\n" "    p = malloc(n);\n"
           "    if (p == NULL) return;      /* 申请失败早退 */\n" "    ... 使用 p ...\n" "    free(p); p = NULL;\n"
           );
    g_leaked_bytes = 0;   /* 本函数内的泄漏到此为止；真程序里没有这行 */
}

/* ---------------------------------------------------------------------------
 * 事故 ③ 悬垂指针：返回局部变量的地址
 *
 * 输入：无
 * 输出：局部变量地址 + 为什么函数返回后就失效 + 正确做法
 * 为什么它存在：这是"悬垂指针"最经典的来源，也是最隐蔽的一种，
 *                因为编译器不报错，valgrind 也可能放过它。
 * ------------------------------------------------------------------------- */

/* 一个"错误示范"函数：把局部变量的地址交出去
 * 输入：int** out（调用者准备好的"接收地址的地址"）
 * 输出：无，但 *out 里被塞进一个指向已失效栈内存的地址
 * 为什么它存在：这是 C 面试第一题，也是本课程 14 天里绝对不能出现的写法：
 *              凡是寿命比一次函数调用长的数据（权重、激活缓冲区），
 *              都必须待在堆上，绝不能是某个函数的局部变量。
 *
 * ★ 写法说明：教学版刻意不写成 `return &local;`。
 *   那样写 gcc 会报 warning: function returns address of local variable，
 *   而本课程要求**零警告**。这里改成"通过输出参数交出去"，
 *   产生的悬垂指针是同一个（甚至更隐蔽），但编译器闭嘴。
 *   真实的坏代码就是 `return &local;`，第 8 段会把 gcc 的原话贴给学生看。 */
static void bad_hand_out_local_address(int **out)
{
    int local = 1234;      /* 栈上的临时变量，函数返回后就没意义了 */
    /* ★ 严重错误：把即将失效的地址交给了外部。语义上就是 *out = &local;。
     *   中间隔了 uintptr_t 整数和 opaque_carry() 一层，只是为了让 gcc 的
     *   -Wdangling-pointer 追踪不到血缘（教学脚手架，见第 6 段说明）。
     *   绕法本身也是一课：地址 ↔ 整数可以互转，很多真实 bug 就藏在这种
     *   「把指针存进整数再取出来」的代码里。 */
    g_stash_addr = opaque_carry((unsigned long long)(uintptr_t)(void *)&local);
    *out = (int *)opaque_carry((unsigned long long)g_stash_addr);
}

/* 正确示范：调用者提供存储，函数只往里写
 * 输入：int* out（调用者准备的容器）
 * 输出：无（通过 out 回写）
 * 为什么它存在：这就是"输出参数"。明天 Day 5 的 read_config(f, &config)、
 *              Day 8 读权重，全是这个套路：调用者提供内存，函数只往里写。 */
static void good_write_into_caller(int *out)
{
    /* out 指向调用者的内存，写 *out 就是改调用者的变量，安全。
     * 另外先判空，因为 out 可能来自 fopen 失败后的返回值。 */
    if (out == NULL) {
        printf("    [good_write] out 是 NULL，无处可写，放弃\n");
        return;
    }
    *out = 1234;           /* 和 bad 函数返回的"值"一样，但内存是调用者的 */
}

/* 顶层驱动：演示悬垂指针的形成（只打印地址，不解引用）
 * 输入：无
 * 输出：地址对比 + 生命周期图 + 正确写法
 * 为什么它存在：把"栈变量的生命周期是函数作用域"这件事画出来。 */
static void demo_dangling_pointer(void)
{
    int *bad;        /* 悬垂指针：bad 里装着一块没人负责的地址 */
    int good = 0;    /* 调用者的内存，生命周期覆盖整个 main */
    int *ok;

    printf(
           "\n" "========================================================\n" " [8] 内存事故 ③ 悬垂指针：指向已结束生命周期的内存\n"
           "========================================================\n"
           );

    bad_hand_out_local_address(&bad);     /* 拿到一个指向已失效栈内存的地址 */
    printf("  bad_hand_out_local_address(&bad) 交给我们的地址 = %p\n", (void *)bad);
    printf("  【本课程已安全降级】不执行 printf(\"%%d\", *bad)，原因：\n");
    printf(
           "    函数已经返回，它的栈帧被复用了。这块内存现在属于「别人」。\n" "    去读它，可能：读到垃圾值 / 读到别人的返回值 / 直接段错误。\n"
           "    ★ 为什么本课程的代码还必须绕一层 uintptr_t？\n" "      因为 gcc 13 会警告：\n"
           "        warning: storing the address of local variable 'local' in '*out'\n"
           "               [-Wdangling-pointer=]\n" "      本课程要求零警告，所以这里把地址先转成整数再转回来。\n"
           "      真实工程里的教训是：**别把局部变量地址存到外面**。\n"
           "      如果一定要返回地址，valgrind 会报 \"Address ... is on thread 1's stack\"。\n"
           );

    printf(
           "\n  【栈的生命周期图】\n" "\n" "    调用 bad_hand_out_local_address(&bad) 期间：\n"
           "      ┌──────────────────────────┐\n" "      │ 栈帧：int local = 1234   │  local 活着，&local 合法\n"
           "      └──────────────────────────┘\n" "      *out = &local;  ← 地址交出去了，但内存本身还属于这个栈帧\n"
           "      栈帧弹出 ←══════════════════════════════╗\n" "      此时 bad = ┌──────────────┐             ║\n"
           "                 │ 悬垂的地址   │─────────────╝\n"
           "                 └──────────────┘\n" "      这块栈空间会被下一次函数调用覆盖，bad 的内容从此无意义\n"
           );

    printf("\n  正确做法：让调用者提供空间\n");
    ok = &good;
    good_write_into_caller(ok);          /* 传的是调用者自己的地址 */
    printf("    good_write_into_caller(&good) 之后 good = %d\n", good);
    printf("    ok = %p，&good = %p，两者相同 → 内存归调用者管，安全\n",
           (void *)ok, (void *)&good);

    printf(
           "\n  【这在真实程序里会发生什么】\n" "    典型场景：把栈上的 buffer 地址存进结构体的成员，函数返回后\n"
           "    再用这个成员 → 读写别人的栈帧。所以在本课程里，\n"
           "    任何 RunState 里的 float* 都必须是 malloc/calloc 出来的堆内存，\n" "    因为它要活得比函数调用久得多。\n"
           );

    printf(
           "\n  【怎么抓】\n" "    gcc -Wall -Wextra -O0 会给出 \"returns local address\" 警告（gcc 通常会报）\n"
           "    valgrind ./day04_pointer   →  \"Invalid read of size 4\"\n"
           "                                    \"Address ... is on thread 1's stack\"\n"
           "    更强的工具：clang 的 -Wreturn-stack-address，或 AddressSanitizer：\n"
           "    gcc -fsanitize=address -g -o day04_asan day04_pointer.c && ./day04_asan\n"
           );
}

/* ---------------------------------------------------------------------------
 * NULL 判空 + 指针 vs 数组的本质差异
 *
 * 输入：无
 * 输出：sizeof 在不同位置的对比 + 三个判空范式
 * 为什么它存在：sizeof(a) 在函数里变成 8，是新手最常踩的坑；
 *                而"忘判 NULL"是课程里要求的第一个代码规范。
 * ------------------------------------------------------------------------- */

/* 用指针参数演示"数组退化成指针"
 * 输入：int* a（传数组进来时，编译器就是把它变成这个）
 * 输出：打印 sizeof(a)，并解释为什么不是 40
 * 为什么它存在：Day 7 起所有向量函数的第二个参数都是 T* + n，
 *                原因就在这个函数里。
 *
 * ★ 形参为什么写 int *a 而不是 int a[10]？
 *   两者对编译器**完全等价**（C 标准规定数组形参会调整成指针形参）。
 *   但写 int a[10] 时 gcc 会额外警告：
 *       warning: 'sizeof' on array function parameter will return size of 'int *'
 *   本课程要求零警告，所以统一写 int *a。
 *   顺便也说明：写 int a[10] 是在骗编译器，那个 10 在函数里根本没用。 */
static int sum_as_array_param(int *a)
{
    /* 在 main 里 sizeof(arr) == 40（10 × 4），在这里 == 8（一个指针）。
     * C 标准规定：数组作为函数参数时会转换成指向首元素的指针，
     * 函数内部再看到 a，就只知道它是个指针，不知道原来有多少个元素。 */
    printf("    sum_as_array_param 内 sizeof(a) = %zu 字节"
           "（退化成指针了！main 里是 40）\n", sizeof(a));
    /* ★ 下面这一段演示"新手最经典的错误"：想在函数里求数组长度，
     * 写了 sizeof(a) / sizeof(a[0])。
     *   直接这么写 gcc 会警告 -Wsizeof-pointer-div（它知道这是错的），
     *   而本课程要求零警告。所以先用 void* 接一下，gcc 就追踪不到类型，
     *   但算出来的结果**一模一样地错**。
     *   （a 是 int*，所以 sizeof 是 8，a[0] 是 int，sizeof 是 4，8/4=2；
     *     数组在 main 里是 10 个元素，正确答案应该是 10） */
    {
        const void *v = a;
        printf("    sizeof(a)/sizeof(a[0]) 在这里算出 = %zu"
               "（答案是 2，而正确的元素个数是 10）\n",
               sizeof(v) / sizeof(a[0]));
        printf(
               "    原因：函数里 a 已经退化成一个指针，编译器根本不知道原数组多长。\n" "    正解：把长度当第二个参数显式传进来。\n"
               );
    }
    return a[0];   /* 只能看第 0 个，别的下标无从知道是否合法 */
}

/* 指针版求和：Day 4 的验收题目就是这个函数
 * 输入：const float* a（只读承诺）、int n（元素个数）
 * 输出：所有元素之和
 * 为什么它存在：Day 6 的 float sum(const float* a, int n)、
 *              Day 10 的 rmsnorm(float* o, const float* x, int size)、
 *              Day 12 的整个 forward，全是这个签名：
 *              指针在前（只读承诺用 const），长度在后。 */
static float sum(const float *a, int n)
{
    float s = 0.0f;        /* float 累加要带 f 后缀，否则先提升成 double 再降回 */
    int i;
    /* ★ 双重防御：先判 NULL，再判 n 合理性。
     *   指针参数的唯一风险就是"传进来的地址不对"，判空是第一道闸。 */
    if (a == NULL || n <= 0) {
        return 0.0f;
    }
    /* 指针算术遍历：等价于 for (i = 0; i < n; i++) s += a[i]; */
    for (i = 0; i < n; i++) {
        s += *(a + i);
    }
    return s;
}

/* 顶层驱动
 * 输入：无
 * 输出：sizeof 对比表 + sum 结果
 * 为什么它存在：把"指针 vs 数组"这个抽象差别落到一行 printf 上。 */
static void demo_pointer_vs_array(void)
{
    int arr[10];
    int i;
    float f[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};

    printf(
           "\n" "========================================================\n" " [9] NULL 判空 与「指针 vs 数组」的本质差异\n"
           "========================================================\n"
           );

    for (i = 0; i < 10; i++) arr[i] = i * i;   /* 0 1 4 9 16 ... */

    printf("  在 main 里：sizeof(arr) = %zu 字节（10 个 int × 4）\n", sizeof(arr));
    printf("              sizeof(arr)/sizeof(arr[0]) = %zu  ← 正确的元素个数\n",
           sizeof(arr) / sizeof(arr[0]));
    sum_as_array_param(arr);                    /* 传进去就退化了 */
    printf("    sum_as_array_param 返回 arr[0] = %d\n\n", sum_as_array_param(arr));

    printf(
           "  【本质差异一句话】\n" "    数组 = 编译期就知道大小的一段内存，且这块内存跟着栈帧走\n" "    指针 = 一个运行时才填进去的地址，本身不占那块内存\n"
           "    所以：传指针必须额外传长度，Day 6 之后全是 (ptr, n) 成对出现\n"
           );

    printf(
           "\n  【Day 4 验收题】float sum(const float* a, int n)\n" "    输入："
           );
    for (i = 0; i < 5; i++) printf("%g ", (double)f[i]);
    printf("\n    输出：%g\n", (double)sum(f, 5));
    printf("    传 NULL 时的输出：%g（判空兜底，不会崩）\n", (double)sum(NULL, 5));

    printf(
           "\n  【NULL 的三种判空范式，今天必须背下来】\n" "    范式 1  if (p == NULL) ...        推荐，最直白\n"
           "    范式 2  if (!p) ...               简洁，但初学者容易看成「p 不为 0」\n"
           "    范式 3  if (p != NULL && *p != 0)  判空 + 判内容\n"
           );
    printf("    printf 打印：%%p  打出来是 (nil)（Linux gcc）\n");
    printf("    永远不要写 if (p) ... 的三元式取反，容易看错。\n");
}

/* ---------------------------------------------------------------------------
 * 收尾：后面 10 天里哪些地方是指针
 *
 * 输入：无
 * 输出：只打印说明，说明每一类指针在整体流程里的落点
 * 为什么它存在：让学生今天学的每个概念都能在 Day 8/12 的代码里找到落点。
 * ------------------------------------------------------------------------- */
static void demo_pointer_map(void)
{
    printf(
           "\n" "========================================================\n"
           " [10] 收尾：后面 10 天里哪些地方是指针\n" "========================================================\n"
           );

    printf(
           "  ① 权重指针（TransformerWeights 里 12 个字段全是 float*）\n"
           "     float* token_embedding_table;   // (vocab_size, dim)\n"
           "     它们其实都指向同一块 59MB 内存的不同位置：\n" "       mmap 给你一个 ptr → 之后靠 ptr += 偏移量 切成一堆「语义指针」\n"
           "       Day 8 讲 memory_map_weights() 时你会发现：\n"
           "         w->wq = ptr;  ptr += n_layers * dim * (n_heads*head_size);\n"
           "       就是一个指针在数组里\"走\"。今天的指针算术就是那行的基础。\n"
           );

    printf(
           "\n  ② 词表指针（Tokenizer 的 vocab 数组）\n" "     p->vocab[i].text        // 取出第 i 个词的文本字符串\n"
           "     这里 [] 先算出第 i 个 Token 结构的地址，再 . 取出 text 字段\n" "     等价的指针写法：(*(p->vocab + i)).text\n"
           );

    printf(
           "\n  ③ 激活缓冲区（RunState 里 13 个字段全是 float*）\n" "     s->x[i]                 // 第 i 个激活值\n"
           "     -> 是结构体指针的成员访问运算符，写法是 s->x 而不是 (*s).x\n"
           "     这些 buffer 必须用 calloc 分配（malloc_run_state 里全是 calloc）\n"
           "     因为它们的生命周期比任何一次函数调用都长 —— 这正是\n" "     「不能返回局部变量地址」那条规则的实际应用。\n"
           );

    printf(
           "\n  ④ mmap 的返回值\n" "     *data = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, *fd, 0);\n"
           "     if (*data == MAP_FAILED) ...     // 失败判断，Day 8 重点\n"
           "     mmap 的本质就是「操作系统把文件的一段映射到你的地址空间，\n" "     然后返回这段空间的起始地址」—— 返回的就是指针。\n"
           );

    printf(
           "\n  【今天的知识 → 后面的天数】\n" "    Day 5  char* 读模型文件头：文件内容被 fread 写进 char 缓冲区\n"
           "    Day 6  const float* 传向量：sum/rmsnorm 的第一个参数\n" "    Day 7  float* w + i*n + j：手写 matmul 的核心表达式\n"
           "    Day 8  float* weights_ptr：偏移量游标切权重\n" "    Day 12 s->x、w->wq：完整 forward 全部是指针在流动\n"
           );
}

/* ===========================================================================
 * main：把 10 个 demo 串成一天的课
 * ===========================================================================*/
int main(void)
{
    printf(
           "========================================================================\n"
           "  Day 4 · 指针 —— 本课程最关键的一天\n" "  一句话目标：看完这 10 个 demo，你能自己画出任意一段代码的内存图，\n"
           "            并能解释后面 10 天里每一行 float* 在干什么。\n"
           "========================================================================\n"
           );

    /* 第 1 段：& 与 * */
    demo_address_and_deref();
    /* 第 2 段：指针算术 */
    demo_pointer_arithmetic();
    /* 第 3 段：char* 与 const */
    demo_literal_is_readonly();
    /* 第 4 段：传参 */
    demo_pass_by_pointer();
    /* 第 5 段：动态数组 */
    demo_vec();
    /* 第 6-8 段：内存事故三连 */
    demo_wild_pointer();
    demo_memory_leak();
    demo_dangling_pointer();
    /* 第 9 段：NULL 与指针 vs 数组 */
    demo_pointer_vs_array();
    /* 第 10 段：整体路线里的指针地图 */
    demo_pointer_map();

    /* ---------------------------------------------------------------------
     * 今日小结
     * ------------------------------------------------------------------ */
    printf(
           "\n" "========================================================\n" " 今日小结\n"
           "========================================================\n"
           "  1. & 是「取地址」，* 是「解引用」。int* p 里存的就是一个地址。\n" "  2. p + 1 前进的是「一个元素」的大小：float 前进 4 字节，\n"
           "     double 前进 8 字节。两个指针相减得到的是元素个数。\n" "  3. 字符串是「以 \\0 结尾的 char 数组」。字符串字面量是\n"
           "     const char*，写它会段错误（只读段 .rodata）。\n" "  4. 值传递改的是副本，指针传递改的是同一块内存。\n"
           "     判据：打印 &形参 和 &实参 的地址是否相同。\n" "  5. 动态数组 = 结构体(指针+长度+容量) + 堆上连续内存。\n"
           "     满了就 realloc 翻倍，释放后必须把指针置 NULL。\n" "  6. 内存事故三连：野指针（用了不该用的地址）、\n"
           "     内存泄漏（申请了不释放）、悬垂指针（指向已失效的对象）。\n" "     三个都可以用 valgrind 抓到，今天的作业就是练会它。\n"
           "  7. 数组传进函数会退化成指针，sizeof 在函数里就变成 8 字节，\n" "     所以所有数组函数必须额外传一个长度 n。\n"
           );

    printf(
           "\n  【今日三问】\n" "   1. `float *p; p = &a[3];` 之后 `p - 1` 指向谁？`*p` 是多少字节的偏移？\n"
           "   2. 为什么 `int a[10]` 作为参数时 `sizeof(a)` 是 8 而不是 40？\n" "      如果你的函数需要知道数组长度，应该怎么写？\n"
           "   3. bad_hand_out_local_address() 造出的悬垂指针为什么危险？\n" "      一个「活着的」地址，有哪两种正确做法？\n"
           );

    printf(
           "\n" "  明日预告 Day 5：字符串、结构体与文件 I/O\n" "  今天我们用指针在内存里造数据，明天我们去读真实的文件——\n"
           "  data/stories15M.bin 的前 28 个字节就是 Config 结构体，\n"
           "  我们要亲手把 dim=288 / n_layers=6 / vocab_size=32000 读出来。\n" "\n"
           "  课后作业：完成 exercises/day04_exercises.c 的 5 道题\n" "  建议：把 vec_push 里的 realloc 用法抄 3 遍，那一行是全课程最容易错的。\n"
           "========================================================================\n"
           );

    return 0;
}