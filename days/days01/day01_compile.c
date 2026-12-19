/* ============================================================================
 *  Day 1 · 你写的代码是怎么变成程序的
 *  ---------------------------------------------------------------------------
 *  你在编辑器里存了一个文件 day01_compile.c，敲完保存，看着它躺在硬盘上。
 *  但它只是一堆**文本**——字母、数字、括号、分号。
 *  CPU 不读文本。CPU 只会按顺序去取地址上的 0 和 1，让它去读
 *  `printf("hi")` 这五个字符，它连 'p' 是什么都不知道。
 *
 *  所以中间必须有一个翻译官：**编译器**。你敲 gcc 的那一刻开始，
 *  它要把你的文本依次变成
 *      一个巨大的 .i（头文件被粘贴进来的巨型 C 文件）
 *      → 一个看不懂的 .s（汇编文本）
 *      → 一堆机器码 .o
 *      → 最后才是能双击运行的 day01_compile
 *  今天我们就把这四步**各自单独跑一遍**，把每一步的产物打开看一眼。
 *  以后你每写一行代码，都要能说出它是在哪一步被检查、被翻译的。
 *
 *  学习目标：
 *    1. 说出 gcc 把 .c 变成可执行文件的 4 步，并认出每一步的产物是什么格式
 *    2. 掌握变量、8 种基本数据类型、printf 格式符全解、scanf 输入
 *    3. 掌握 if / else if / else 与 switch / case / default / break 三种分支
 *    4. 说出 Make 是什么：它是**替 gcc 调度**的人，
 *       决定"什么时候请 gcc、请几次、带什么参数"，并会用
 *       make day01_compile / make help / make all 干活
 *
 *  新引入的 C 语法：
 *    #include、int main(void)、return、const、
 *    int / long / short / char / float / double / unsigned / void、
 *    printf、scanf、sizeof、
 *    if / else / else if、switch / case / default / break、
 *    system、popen / pclose（第 7 段要真的把 make 跑起来给你看）
 *  前置知识：无（这是全套课程的第一天，零基础可跟）
 *
 *  构建（★ 今天的第二条主线，见第 7 段）：
 *    编译命令行：gcc -O2（优化）、-std=c11（语言标准）、-Wall -Wextra（打开全部警告）
 *    构建命令行：make day01_compile、make all、make help、make clean
 *    ★ 记住这句话：「gcc 是翻译官，Make 是替他调度的人。」
 *
 *  在整体路线里的位置：Day 1–4 是"让代码能跑起来"的地基。
 *      今天确立的三条东西会跟着你走完 14 天：
 *        · float 占 4 字节 → Day 8 起那 1500 万个权重参数就是它；
 *        · scanf 读变量要写 & → Day 4 才知道那个 & 是"地址"，Day 8 用它读文件头；
 *        · Make 会替你反复去请 gcc → 后面 13 天你敲的每一条 `make dayNN`，
 *          都是它在替你决定"要不要重编、带哪些参数"。
 *  接下来的第 2 天：Day 2「一次处理一批数字」——
 *      今天一个变量只装得下一个数字，而网络的参数有几千万个，
 *      所以明天必须有"一串数字"这个新东西。
 *
 *  编译：  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day01_compile day01_compile.c -lm
 *          make day01_compile        （等价，推荐：Makefile 里有全套选项）
 *  运行：  ./day01_compile
 *
 *  ⚠️ Windows 用户注意（跟课前先读这一段）：
 *    本课程所有命令都是 Unix 风格，Windows 的 cmd / PowerShell 里并不都有：
 *    · 最省心：装 WSL2（Ubuntu），在 WSL 终端里跟课，和 Linux 完全一致；
 *    · 次选：MSYS2 的 MinGW-w64 UCRT64 终端，但 make 要叫 mingw32-make，
 *      而且 /tmp 被 MSYS2 映射到它自己的安装目录，不再是 Linux 的那个 /tmp；
 *    · 运行程序：Windows 下产物是 day01_compile.exe，
 *      要敲 .\day01_compile 或 day01_compile.exe，而不是 ./day01_compile；
 *    · -lm 在 Windows 上不需要（数学函数就在 C 运行库里）；
 *    · 可执行文件是 PE/COFF 格式而不是 ELF，目标文件扩展名是 .obj 而不是 .o；
 *    · 看退出码：cmd 用 echo %ERRORLEVEL%，PowerShell 用 $LASTEXITCODE，
 *      而不是 echo $?；
 *    · `LC_ALL=C make ...` 这种前置写法在 cmd 里不生效，要先 set LC_ALL=C；
 *    · 源码是 UTF-8 中文：MSVC 编译要加 /utf-8 选项，控制台乱码先 chcp 65001；
 *    · long 在 64 位 Windows 上只有 4 字节（Linux 上是 8 字节），
 *      很老的 MSVC 也不支持用 %zu 打印 size_t。
 *    下面每处不兼容的地方，注释里会就地再提醒一次。
 *
 *  【验收】按顺序喂入三组输入 `1.75 65` / `85` / `42`，程序必须分别打印
 *          「BMI = 21.22 + 正常」、「等级：良好 (B)」、「答案就是 42」，
 *          且结尾必须完整出现「今日三问」与「明日预告 Day 2」两段。
 *          另外在 [6] 一节里必须出现 make 的**真实原话**（不是写死的示例文本）：
 *          一次 `make --dry-run --always-make day06_neuron` 的输出、
 *          一次时间戳"跳过 / 重做"的对比、
 *          一次 .PHONY"每次都执行"的对比、
 *          以及空格缩进 Makefile 的真实报错（missing separator / 缺失分隔符）。
 *
 *  ⚠️ 本课程铁律：所有代码必须手敲，不许复制粘贴。
 * ==========================================================================*/

/* popen / system 都是 POSIX 接口，在 -std=c11 严格模式下默认不暴露，
 * 必须先定义 _POSIX_C_SOURCE，而且这一行要写在所有 #include 之前。
 * ★ 这一点你在 Day 14 会再遇到一次（那里是 mmap / clock_gettime 需要它）。
 *   记住：gcc 报 implicit declaration，第一反应就是"少了某个宏定义"。
 * ⚠️ Windows：这个宏只在 POSIX 系统（Linux/macOS）上有意义。
 *   MSVC 里 popen 本来就叫 _popen、pclose 叫 _pclose，定义这个宏也变不出来；
 *   MSYS2/MinGW 下则和 Linux 一样有效。 */
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>   /* 标准输入输出：printf / scanf / FILE ... */
#include <stdlib.h>  /* system：把一整条 shell 命令丢给操作系统去执行 */

/* === 第 1 段：编译流水线 —— 一个 .c 文件变成可执行文件经历了什么？ === */

/*
 *  先回答"是什么 / 为什么需要它"：
 *      · 编译器是什么？   一个把**文本**翻译成**机器指令**的程序。
 *                         你写的每个字符，最终都要变成一条条"从哪个地址取数、
 *                         乘一下、存到哪个地址"的二进制指令。
 *      · CPU 为什么不读 C？因为 CPU 里刻死的只有加、减、乘、跳转、读写内存
 *                         这几十条指令，"语法"这件事对它毫无意义。
 *                         同一个"加法"用哪条指令、走几个字节，全看翻译的人怎么安排。
 *      · 那四步各自在干什么？
 *
 *   day01_compile.c
 *        │
 *        │  ① 预处理 (Preprocess)     gcc -E
 *        │     把 #include 的头文件内容"文本粘贴"进来
 *        │     把 #define 的宏替换掉，把注释去掉
 *        ▼
 *   day01_compile.i        （一个巨大的 .c 文件，stdio.h 的内容全在里面）
 *        │
 *        │  ② 编译 (Compile)          gcc -S
 *        │     真正开始"翻译"：C 代码 → 汇编代码
 *        │     这一步会做：语法检查、类型检查、优化、分配寄存器
 *        ▼
 *   day01_compile.s        （x86 汇编代码，人看不懂但机器看得懂）
 *        │
 *        │  ③ 汇编 (Assemble)         gcc -c
 *        │     汇编代码 → 机器码（目标文件）
 *        ▼
 *   day01_compile.o        （ELF 格式的目标文件，含机器码 + 重定位表 + 符号表）
 *        │
 *        │  ④ 链接 (Link)             gcc -o
 *        │     把 .o 和"库"（libc、libm）拼在一起，填好所有函数地址
 *        ▼
 *   day01_compile          （可执行文件，Linux 下其实是 ELF 格式）
 *
 *  ⚠️ Windows：上面画的是 Linux 的产物链。Windows 上可执行文件是 PE/COFF 格式，
 *    目标文件扩展名是 .obj 而不是 .o，汇编默认是 Intel 语法（GNU 工具链是 AT&T 语法）。
 *
 *  你只需要记住一句话：
 *      「预处理 → 编译 → 汇编 → 链接，四步都由 gcc 一条命令完成。」
 *
 *  ★ 为什么要第一天就把这四步摊开看？因为后面 13 天报的每一个编译错误，
 *    都落在这四步里的某一步，而且每一类错误只在某一步才出现：
 *      少写一个分号 → 第 2 步语法检查报错；
 *      忘了 #include <math.h> → 第 2 步报 implicit declaration；
 *      少链 -lm → 第 4 步链接器报 undefined reference。
 *    知道错误来自哪一步，你就知道该回去检查什么。
 *
 *  ★ 顺带一句：Python 写完直接跑，中间产物你永远看不见；
 *    C 写完必须翻译成机器码，中间任何一步失败你都拿不到可执行文件。
 *    这就是"编译型语言"的代价，也是它跑得快的代价。
 *
 *  想亲眼看看每一步的产物？在终端敲（配合 file 命令看格式）：
 *      gcc -E day01_compile.c -o /tmp/s1.i && wc -l /tmp/s1.i   # 几万行
 *      gcc -S day01_compile.c -o /tmp/s2.s && head -20 /tmp/s2.s
 *      gcc -c day01_compile.c -o /tmp/s3.o && file /tmp/s3.o
 *      gcc    day01_compile.c -o /tmp/s4.bin -lm && file /tmp/s4.bin
 *
 *  ⚠️ Windows：file / wc / head 都是 Unix 命令，cmd / PowerShell 里没有，
 *    请在 WSL 或 MSYS2 终端里敲这几条。
 */

/* === 第 2 段：程序入口与基本结构 === */

/*
 *  每个 C 程序都必须有一个 main 函数，操作系统从这里开始执行你的代码。
 *
 *      int main(void)  {  ...; return 0;  }
 *         │   │          │      │
 *         │   │          │      └── 返回值：0 表示"一切正常"，非 0 表示出错
 *         │   │          └───────── 函数体，必须用一对 {} 包起来
 *         │   └───────────────────── 参数列表，void 表示"不接受任何参数"
 *         └───────────────────────── 返回类型：int（整数）
 *
 *  ★ 三个细节，今天必须问清楚：
 *    1) return 0 是"给操作系统看的"。shell 里 `echo $?` 能看到它
 *       （Windows cmd 里是 echo %ERRORLEVEL%，PowerShell 是 $LASTEXITCODE）。
 *       0 = 成功，非 0 = 出错，Day 14 的模型加载程序就用这个区分错误原因。
 *    2) 每条语句末尾的分号 `;` 是必须的。漏一个，gcc 会在**下一行**报错。
 *    3) `#include <stdio.h>` 写在 main 外面，因为它是"编译指令"，
 *       不是"运行时做的事"，预处理阶段就被处理掉了。
 */
/* === 第 3 段：八种基本数据类型 === */

/*
 *   类型        占字节   取值范围（简）           典型用途
 *   ──────────────────────────────────────────────────────────────
 *   char         1       -128 ~ 127               单个字符 / 一个字节
 *   short        2       -32768 ~ 32767           短整数（省内存）
 *   int          4       约 ±21 亿                最常用的整数
 *   long         8       约 ±922 亿亿             长整数 / 时间戳 / 文件大小
 *   float        4       约 ±3.4e38              单精度浮点数 ★ 大模型用这个
 *   double       8       约 ±1.7e308             双精度浮点数（更准但更慢）
 *   unsigned X  同上     0 ~ 上限                 无符号，永远非负
 *   void         0       无                      表示"没有返回值"或"通用指针"
 *
 *  ⚠️ Windows：64 位 Windows 是 LLP64 模型，long 只有 4 字节（和 int 一样），
 *    只有指针是 8 字节；Linux/macOS 是 LP64，long 才是 8 字节。所以 demo_types()
 *    在 Windows 上打印的 sizeof(long) 会是 4，这不是 bug。
 *    想跨平台装大整数，用 long long 或 int64_t，别用 long。
 *
 *  ★ 为什么大模型用 float 而不是 double？
 *      显存/内存装得下（参数量动辄上百亿）、带宽够快、精度已经够用。
 *      这就是后面 13 天我们写的每一行数值计算都会用 `float` 的原因，
 *      Day 6 会专门讲 float 的精度代价，Day 8 会讲 1500 万个 float 有多重。
 *
 *  内存里到底长什么样（假设 4 个 int 连续存放）：

 *    int a[4] = {10, 20, 30, 40};
 *
 *    高地址
 *      ┌────────┐
 *      │  40    │  &a[3]   偏移 12
 *      ├────────┤
 *      │  30    │  &a[2]   偏移  8
 *      ├────────┤
 *      │  20    │  &a[1]   偏移  4
 *      ├────────┤
 *      │  10    │  &a[0]   偏移  0   ← a 指向这里
 *      └────────┘
 *      低地址
 *
 *    关键结论：相邻元素地址相差 sizeof(int) = 4 字节。
 *    记住这句话，Day 2 讲数组、Day 4 讲指针时，全靠它。
 */

/* === 第 4 段：printf 格式符全解 === */

/*
 *   printf("格式串", 参数...);
 *            │        │
 *            │        └── 要打印的值（数量必须和格式符数量一致）
 *            └── 格式串里用 % 开头告诉 printf 怎么打印
 *
 *   格式符    用途              例子
 *   ──────────────────────────────────────────────────────────
 *   %d        十进制整数         printf("%d", 42);
 *   %f        浮点数（默认6位小数）printf("%f", 3.14159);
 *   %.2f      浮点数（2位小数）   printf("%.2f", 3.14159);   → 3.14
 *   %e        科学计数法         printf("%e", 12345.678);
 *   %c        单个字符           printf("%c", 'A');
 *   %s        字符串             printf("%s", "hello");
 *   %x / %X   十六进制           printf("%x", 255);        → ff
 *   %p        指针地址           printf("%p", &x);
 *   %zu       sizeof 的结果      printf("%zu", sizeof(int));
 *   %%        打印一个百分号     printf("100%%");          → 100%
 *   %-10s     左对齐占10列       printf("[%-10s]", "ab");   → [ab        ]
 *   %10s      右对齐占10列       printf("[%10s]", "ab");    → [        ab]
 *
 *  ★ 最高频的三个坑：
 *    - 把 %d 和 float 混着用：printf("%d", 3.14)  → 打印出垃圾数字。
 *    - 少给参数：printf("%d %d", 1);  → 第二个是随机值（未定义行为）。
 *    - 想打印百分号必须写 %%，单个 % 后面跟非法字符是未定义行为。
 */

/* === 第 5 段：scanf 输入 === */

/*
 *   scanf("格式串", &变量...);
 *              │        │
 *              │        └── 注意！要写 & 取地址，否则 scanf 不知道往哪写
 *              └── 和 printf 用同样的格式符
 *
 *   ⚠️ 经典陷阱：
 *      int  n;      scanf("%d", n);    // ❌ 少了 &，段错误
 *      int  n;      scanf("%d", &n);   // ✅
 *      char s[20];  scanf("%s", s);    // ✅ 数组名本身就是地址，可以不加 &
 *      char *p;     scanf("%s", p);    // ⚠️ p 必须已经指向一块合法内存
 *
 *   ⚠️ 更隐蔽的陷阱：scanf 的返回值
 *      scanf 的返回值是"成功读取了几个变量"。
 *      学生直接按回车、或输入 "abc"，它会返回 0，此时目标变量**保持原值**。
 *      忽略返回值，gcc 会报 warning: ignoring return value of 'scanf'。
 *      本课程规定：**所有 scanf 都必须检查返回值**，这是硬性规范。
 *
 *   （Day 4 讲完指针后，你会彻底理解这个 & 的意义）
 */

/* === 第 6 段：三种分支结构 === */

/*
 *  ① if / else if / else —— 适合"按范围判断"
 *
 *      if      (bmi < 18.5f)  { printf("偏瘦\n"); }
 *      else if (bmi < 24.0f)  { printf("正常\n"); }
 *      else                  { printf("偏胖\n"); }
 *
 *      从上往下判断，一旦命中一个分支，后面的分支就都不再执行。
 *
 *  ② switch / case / default —— 适合"等于若干固定值之一"
 *
 *      switch (score / 10) {
 *      case 10:                // 故意不写 break，和下一个 case 一起处理
 *      case  9: printf("A\n"); break;
 *      case  8: printf("B\n"); break;
 *      default: printf("F\n"); break;   // default 兜底，防止所有 case 都不匹配
 *      }
 *
 *      执行流程图：
 *
 *        score/10 ──10──┐
 *              │  ── 9─┴──► "A" ──► break
 *              │  ── 8────► "B" ──► break
 *              │  ── 6────► "D" ──► break
 *              └── 其它 ──► default ──► "F"
 *
 *      ⚠️ 漏写 break 的后果叫"贯穿"（fall-through）：
 *         程序会一路往下执行下一个 case 的语句，一个都不落。
 *         今天的成绩等级就故意用到了它（case 10 和 case 9 共用一段代码）。
 *
 *  ③ 什么时候用哪个？
 *      判断的是"一个值等于哪几个常量" → switch（编译器能优化成跳转表）
 *      判断的是"落在某个区间 / 满足某个表达式" → if
 */

/* === 第 7 段：什么是 Make —— 替他调度编译器的那个人 === */

/*
 *  先把两个角色钉死，今天剩下的理解就不会歪：
 *
 *      gcc   =  翻译官    只管"翻译得对不对"
 *      make  =  调度员    决定"什么时候请翻译官、请几次、带什么参数"
 *
 *          你  ──►  make  ──►  gcc  ──►  可执行文件
 *                 ↑ 谁决定要不要敲下面这一格？是他
 *                 │
 *                 └── 他看的是**文件的时间戳**，不是你的心情
 *
 *  ── ① 为什么需要"调度员"这一层？看一个 Day 7 一定会撞上的场面 ──────
 *
 *      Day 7 性能实验，同一份源码要编 4 个版本：
 *          gcc -O0 -o x  days/day07_layer_matrix.c -lm
 *          gcc -O2 -o x  days/day07_layer_matrix.c -lm
 *          gcc -O3 -fopenmp -o x days/day07_layer_matrix.c -lm
 *          gcc -O3 -Ofast -fopenmp -o x days/day07_layer_matrix.c -lm
 *
 *      手敲 4 次 × 15 天 = 60 次，每次都可能打错一个字符。
 *
 *      ★ 这不是危言耸听。第 3 次你把 -Ofast 打成了 -Ofsat，
 *        gcc 不会报错——它把 -Ofsat 当成一个"我认识的选项"照单全收，
 *        程序照样跑，只是跑得和 -O0 一样慢。
 *        然后你会花两个小时去查"为什么 -Ofast 没效果"。
 *
 *      Make 的全部价值就是：**把这几行写进一个文件，以后不再手敲。**
 *      打错的机会从"每一次手敲"降成"写一次"。
 *
 *  ── ② Makefile 的三行结构 ──────────────────────────────────────────
 *
 *      target: prerequisites        ← 目标：依赖
 *      	recipe                      ← 规则：命令（必须是 Tab 缩进）
 *
 *      三行各是什么：
 *
 *          target         我想要什么              bin/day01_compile
 *          prerequisites  做它之前必须先有什么     days/day01_compile.c
 *          recipe         怎么从依赖做出目标       gcc -O2 -o bin/day01_compile ...
 *
 *      ★ 注意 recipe 那一行**必须以一个 Tab 开头**。
 *        用空格缩进 → make 当成语法错误直接罢工。这是 100% 会出现的事故，
 *        所以本文件后面会真的造一个用空格缩进的 Makefile 给它看。
 *
 *  ── ③ 规则和依赖：配"自动变量"一起看才明白 ─────────────────────────
 *
 *      bin/day01_compile: days/day01_compile.c
 *      	gcc -O2 -o $@ $< -lm
 *             ↑目标  ↑依赖        ↑ $< = 第一个依赖
 *
 *      $@ 在规则里展开成目标名（bin/day01_compile），
 *      $< 展开成第一个依赖（days/day01_compile.c）。
 *      ★ 意义：一条规则写一次，配 14 个文件名都能用，一个字都不用改。
 *        第 3 天你学的 int a = 1 在这里是写不进 Makefile 的——
 *        Makefile 用的是 $(名字) 这种写法，不是 C 的语法。
 *
 *  ── ④ 时间戳：Make 最像人的地方 ────────────────────────────────────
 *
 *      Make 不问"我要不要重编"，它只比两个时间戳：
 *
 *          源文件  days/day01_compile.c       2026-09-01 21:10:03
 *                      ↓ 比
 *          产物  bin/day01_compile            2026-09-01 21:12:47
 *
 *          依赖更新  →  执行规则，重新编译
 *          依赖没变  →  一条命令都不执行，直接跳过
 *
 *      ★ 所以 `make all` 第二次跑是瞬间完成的：14 个可执行文件都没变过，
 *        make 全部跳过。这种"跑几次结果都一样"的性质（幂等），
 *        是所有构建系统的地基——CI 上每天跑几百次，靠的就是它。
 *
 *  ── ⑤ 变量：工程上为什么必须抽出来 ──────────────────────────────────
 *
 *          CC      = gcc
 *          CFLAGS  = -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter
 *          LDFLAGS = -lm
 *
 *      三个理由，一个比一个实际：
 *        ① 换编译器：CC 改一行，全部跟着变（clang、交叉编译工具链）
 *        ② 换优化等级：调试用 -O0 -g，出货用 -O3，只改一处
 *        ③ 少写一次：40 条规则 × 3 个参数 = 120 处重复 = 120 个错字机会
 *
 *      ★ 用法要分清：赋值时不带 $，引用时写成 $(CC)。
 *        这是 shell 变量的规矩，和 C 里的 `CC` 完全不是一回事。
 *
 *  ── ⑥ .PHONY：为什么 `make day01` 每次都会重编 ───────────────────
 *
 *      目标名的默认含义是"**磁盘上一个真实的文件**"。
 *      Make 看到 bin/day01_compile 真的存在，就认为它已经做好了，
 *      于是什么都不干——哪怕你刚刚把 Makefile 的编译选项改了。
 *
 *          .PHONY: day01_compile
 *
 *      就是提前告诉 make："day01_compile 是假目标，
 *      别去找文件，每次都执行规则。"
 *
 *      ★ 忘了写 .PHONY 的经典事故：目标叫 clean，
 *        而你仓库里真的有一个叫 clean 的文件 →
 *        `make clean` 会回答"无需做任何事"，
 *        你以为清理成功了，其实垃圾还躺在 bin/ 里。
 *
 *  ── ⑦ 本课程怎么用（这 7 条命令你要敲 14 天）──────────────────────
 *
 *          make day01_compile    编译并运行某一天
 *          make all              编译全部 14 天
 *          make check            环境自检
 *          make story            ★ 生成小故事（Day 14）
 *          make perf / threads   性能矩阵（Day 14）
 *          make help             列出所有目标
 *
 *  ★★ 下面的 demo_makefile() 会**真的执行** make 命令，
 *    把 make 的原话一行不改地打出来。屏幕上那几行不是写死的示例文本，
 *    是刚才这一秒、你这台机器上的 make 真的说过的话。
 *    没装 make 的同学会看到提示，那也是一个真实结果。
 */

/* ---------------------------------------------------------------------------
 *  演示 1：八种基本类型 + sizeof + printf 格式符
 *  输入：无
 *  输出：每种类型占的字节数，以及模型文件大小的估算
 *  为什么它存在：让你建立"类型 = 内存格子数量"的直觉，这是后面一切的基础。
 * ------------------------------------------------------------------------- */
static void demo_types(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [1] 八种基本数据类型 —— sizeof 告诉你每个类型占几个字节\n");
    printf("========================================================\n");

    /* sizeof 返回的是字节数（类型是 size_t），必须用 %zu 打印。
     * 用 %d 打印会触发 -Wformat 警告，因为 size_t 是无符号 64 位。 */
    printf("  char         占 %zu 字节\n", sizeof(char));
    printf("  short        占 %zu 字节\n", sizeof(short));
    printf("  int          占 %zu 字节\n", sizeof(int));
    printf("  long         占 %zu 字节\n", sizeof(long));
    printf("  unsigned int 占 %zu 字节（无符号，取值 0 ~ %u）\n",
           sizeof(unsigned int), 4294967295u);
    printf("  float        占 %zu 字节\n", sizeof(float));
    printf("  double       占 %zu 字节\n", sizeof(double));
    printf("  void* 指针   占 %zu 字节（64 位机器上指针是 8 字节）\n",
           sizeof(void *));
    printf("\n");

    /* 内存布局演示：4 个 int 连续存放时地址差多少。
     * 注意 &a[i] - &a[0] 得到的是"元素个数"不是"字节数"，
     * 想换算成字节还得再乘一个 sizeof(int)（指针算术的单位是元素）。 */
    int a[4] = {10, 20, 30, 40};
    printf("  int a[4] = {10, 20, 30, 40} 的内存布局：\n");
    for (int i = 0; i < 4; i++) {
        long offset = (long)((&a[i] - &a[0]) * sizeof(int));
        printf("    a[%d] = %-4d 地址 = %p   相对 a 的偏移 = %ld 字节\n",
               i, a[i], (void *)&a[i], offset);
    }
    printf("    数组总字节数 sizeof(a) = %zu，共 %zu 个元素\n",
           sizeof(a), sizeof(a) / sizeof(a[0]));
    printf("    ★ 相邻元素地址差恒等于 sizeof(int) = %zu 字节\n", sizeof(int));
    printf("\n");

    /* 格式符对比：%f / %.2f / %e / %x / %c / %s / %% */
    printf("  printf 格式符演示：\n");
    printf("    %%d -> %d   %%.2f -> %.2f   %%e -> %e   %%x -> %x（255）\n",
           42, 3.14159, 12345.678, 255);
    printf("    %%c -> %c   %%s -> %s\n", 'L', "hello llama");
    printf("    %%-8s| -> [%-8s]|   左对齐占 8 列\n", "ab");
    printf("    %%8s|   -> [%8s]|   右对齐占 8 列\n", "ab");
    printf("    100%%   -> 100%%（想打印百分号要写两个）\n");
    printf("\n");

    /* 把 sizeof 和大模型挂上钩子：这是本课程 14 天的终点预告 */
    printf("  ★ 关键结论：float 占 %zu 字节，所以 1500 万个参数的模型\n",
           sizeof(float));
    printf("    光权重就要 15000000 × %zu ≈ %zu MB\n",
           sizeof(float), 15000000UL * sizeof(float) / 1024 / 1024);
    printf("    这就是我们 Day 8 要用 mmap 打开的 stories15M.bin 的体积来源。\n");
}

/* ---------------------------------------------------------------------------
 *  演示 2：printf 的宽度控制 —— 打印一张对齐的表格
 *  输入：无（数据写死在数组里）
 *  输出：一张列对齐的「词表（vocabulary）」统计表
 *  为什么它存在：大模型一次要打印 32000 个 token 的分数，列对不齐根本没法看。
 *              Day 13 打印 top-10 采样结果时用的就是这一招。
 * ------------------------------------------------------------------------- */
static void demo_table(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [2] printf 宽度控制 —— 打印一张列对齐的表格\n");
    printf("========================================================\n");

    /* 这 6 行数据假装是「词表（vocab）」里最常见的几个「词元（token）」，
     * 名字故意长短不一，这样你才看得出宽度控制的作用。 */
    const char *names[6] = {"the", "of", "and", "to", "a", "llama"};
    int counts[6] = {13182, 9642, 7561, 6930, 5884, 21};

    /* %-14s  = 左对齐，占 14 列；%8d = 右对齐，占 8 列
     * 用 ---- 分隔列，是为了让"对齐"这件事在视觉上更明显。 */
    printf("  %-14s %8s %10s\n", "token", "count", "占比");
    printf("  --------------------------------------------\n");

    long long total = 0;
    for (int i = 0; i < 6; i++) {
        total += counts[i];
    }

    for (int i = 0; i < 6; i++) {
        /* %6.2f%% 里两个 %% 分别打印百分号，%6.2f 打印占比 */
        printf("  %-14s %8d %9.2f%%\n",
               names[i], counts[i], 100.0 * counts[i] / (double)total);
    }
    printf("\n");
    printf("  ★ 如果去掉 %%-14s，名字就会乱跳，读表的人根本对不上行。\n");
    printf("    Day 13 打印 32000 个候选 token 的概率时，全靠这套宽度语法。\n");
}

/* ---------------------------------------------------------------------------
 *  演示 3：if / else if / else —— BMI 健康计算器
 *  输入：身高（米）和体重（千克），空格分隔
 *  输出：BMI 值 + 分档诊断 + 建议
 *  为什么它存在：演示"按区间判断"的标准写法，并养成检查 scanf 返回值的习惯。
 * ------------------------------------------------------------------------- */
static void demo_bmi(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [3] if / else if / else  —— BMI 健康计算器\n");
    printf("========================================================\n");
    printf(" 请输入你的身高（米）和体重（千克），用空格分隔，例如：1.75 65\n");
    printf(" > ");

    float height = 0.0f, weight = 0.0f;

    /* 【老师批注 · 重要习惯】
     * scanf 的返回值是"成功读取了几个变量"。忽略它，gcc 会警告：
     *     warning: ignoring return value of 'scanf' [-Wunused-result]
     * 因为"用户可能直接按了回车，什么都没输入"，此时 height/weight 还是初值 0，
     * 继续算下去就会除以 0 崩掉。正确写法：检查返回值，不够就提示并 return。 */
    if (scanf("%f %f", &height, &weight) != 2) {
        printf("  输入无效，需要两个数字（身高 体重）。计算结束。\n");
        return;
    }

    /* 防御性检查：避免除以 0。
     * ★ 教训：外部输入永远不可信，凡是除法先想"分母会不会是 0"。 */
    if (height <= 0.0f) {
        printf("  身高必须为正数，计算结束。\n");
        return;
    }

    float bmi = weight / (height * height);
    printf("  你的 BMI = %.2f\n", bmi);

    /* if / else if / else 分支链：
     * 从上往下判断，一旦命中一个分支，后面的分支就都不再执行。
     * 注意边界值 18.5 / 24.0 / 28.0 都用 < 而不是 <=，
     * 这样每个 BMI 值只会落进一个分支，不会出现"既是偏瘦又是正常"。 */
    if (bmi < 18.5f) {
        printf("  诊断：偏瘦\n");
        printf("  建议：多摄入蛋白质和主食。\n");
    } else if (bmi < 24.0f) {
        printf("  诊断：正常 ✓\n");
        printf("  建议：保持现在的作息习惯。\n");
    } else if (bmi < 28.0f) {
        printf("  诊断：偏胖\n");
        printf("  建议：控制糖分和油炸食品，增加有氧运动。\n");
    } else {
        printf("  诊断：肥胖\n");
        printf("  建议：制定减重计划，必要时咨询医生。\n");
    }
}

/* ---------------------------------------------------------------------------
 *  演示 4：switch / case / default —— 成绩等级转换
 *  输入：百分制成绩（0-100）
 *  输出：等级字母
 *  为什么它存在：演示"等于若干固定值之一"的分支写法，以及 case 贯穿的技巧。
 * ------------------------------------------------------------------------- */
static void demo_switch(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [4] switch / case / default  —— 成绩等级转换\n");
    printf("========================================================\n");
    printf(" 请输入百分制成绩（0-100）：\n");
    printf(" > ");

    int score = 0;
    if (scanf("%d", &score) != 1) {
        printf("  输入无效，需要一个整数。\n");
        return;
    }

    /* switch 适合"判断一个值等于哪几个固定值之一"的情况。
     * 技巧：score / 10 把 85 变成 8，95~100 变成 9 或 10，
     * 于是 11 种原始分数被压成 6 个分支。 */
    switch (score / 10) {
    case 10:
    case 9:
        /* 上面两个 case 连着写、只在最后一个 case 后写 break，
         * 这样 90 分和 100 分共用同一段代码，这就是"贯穿"的正确用法。 */
        printf("  等级：优秀 (A)\n");
        break;
    case 8:
        printf("  等级：良好 (B)\n");
        break;
    case 7:
        printf("  等级：中等 (C)\n");
        break;
    case 6:
        printf("  等级：及格 (D)\n");
        break;
    default:
        /* default 兜底，防止所有 case 都不匹配时什么都不输出。
         * 顺带挡住了负分和 0 分（0/10 == 0，不在 6~10 里）。 */
        printf("  等级：不及格 (F)\n");
        break;
    }
    printf("  （原始分数 %d 分）\n", score);
}

/* ---------------------------------------------------------------------------
 *  演示 5：if / else + 循环 —— 猜数字游戏
 *  输入：每次猜一个整数
 *  输出：偏大 / 偏小 / 猜中
 *  为什么它存在：把 if/else 和"重复执行"拼在一起，这是写程序的最小完整形态。
 *               循环本身 Day 2 正式讲，这里只需要会读懂 while。
 * ------------------------------------------------------------------------- */
static void demo_guess(void)
{
    printf("\n");
    printf("========================================================\n");
    printf(" [5] if / else + 循环  —— 猜数字游戏\n");
    printf("========================================================\n");

    /* 用固定值代替随机数，Day 13 会正式讲随机数发生器（RNG）。
     * 今天必须可复现，否则课堂上演示时老师猜中了你没猜中，现场很尴尬。 */
    const int secret = 42;
    const int max_attempts = 10;
    int attempts = 0;
    int solved = 0;

    printf(" 我心里想了一个 1~100 的整数，你来猜！\n");
    printf(" （这次为了可复现，答案固定为 %d，Day 13 再改成随机）\n", secret);

    /* while 循环：条件为真就重复。Day 2 讲清楚，现在只需要看懂结构。 */
    while (attempts < max_attempts) {
        int guess = 0;
        printf(" 第 %d 次猜测：\n> ", attempts + 1);

        /* scanf 失败（用户输入了字母或直接 EOF）时必须 break，
         * 否则 attempts 不增加，循环永远转下去，程序假死。 */
        if (scanf("%d", &guess) != 1) {
            printf("  输入无效，游戏结束。\n");
            break;
        }
        attempts++;

        if (guess < secret) {
            printf("  %d 太小了！\n", guess);
        } else if (guess > secret) {
            printf("  %d 太大了！\n", guess);
        } else {
            printf("  恭喜！答案就是 %d，你用了 %d 次就猜中了。\n",
                   secret, attempts);
            solved = 1;
            break;   /* 猜中了就跳出循环，这就是 break 的作用 */
        }
    }

    if (!solved) {
        printf("  %d 次机会用完了，答案是 %d。下次再来！\n", max_attempts, secret);
    }
}

/* ---------------------------------------------------------------------------
 *  小工具：真的执行一条 shell 命令，把它 stdout/stderr 原样打出来
 *  输入：cmd = 一条命令字符串；indent = 每行前面缩进几个空格
 *  输出：命令的真实输出；返回值 = pclose 等到的"等待状态"，失败时 -1
 *
 *  ★ 为什么用 popen 而不是 system("cmd > /tmp/out.txt") 再 fopen 回来？
 *    popen 给你一根**双向的管子**：我们 fgets 一行、缩进、打印一行，
 *    不用管临时文件叫什么名字、要不要删，也不会在项目目录里留下垃圾
 *    （这一点很重要——Make 靠文件名和时间戳判断，地上多一个文件就可能
 *    让 make 做出和你预期不同的决定）。
 *
 *  ★ 为什么要 "2>&1"？make 的报错信息不走 stdout，走 stderr。
 *    只想看 stdout 的话，下面的 Tab/空格报错就永远看不到。
 *
 *  ⚠️ Windows：popen/pclose 是 POSIX 接口，MSVC 里分别叫 _popen/_pclose，
 *    而且 _pclose 直接返回退出码（不像 Linux 那样是"等待状态"），
 *    下面关于 pclose 返回值要 >> 8 的解释只适用于 Linux。
 *  ------------------------------------------------------------------------- */
static int run_shell_and_indent(const char *cmd, int indent)
{
    FILE *pipe_fp = popen(cmd, "r");
    if (pipe_fp == NULL) {
        printf("    ★ popen 失败了，这条命令没能执行：%s\n", cmd);
        return -1;
    }

    char line[1024];
    while (fgets(line, (int)sizeof line, pipe_fp) != NULL) {
        for (int i = 0; i < indent; i++) {
            putchar(' ');
        }
        fputs(line, stdout);   /* 一字不改 —— 我们只是把左边的缩进补上 */
    }

    /* pclose 会等命令跑完，返回的是"等待状态"。
     * ★ 它不是退出码：退出码 2 会被左移 8 位存进高位，变成 512。
     *   你只要会读"非 0 = 失败"就够了，不必现在去抠位运算。
     *   ⚠️ Windows：MSVC 的 _pclose 直接返回退出码，不做这个左移 8 位，
     *   所以同一段代码在 Windows 上读出来的数是不同的。 */
    return pclose(pipe_fp);
}

/* ---------------------------------------------------------------------------
 *  演示 6：Make —— 真的把 make 跑起来，把它说的话原样打出来
 *  输入：无（内部会真的执行 make）
 *  输出：make --dry-run 的原话 / 时间戳"跳过 vs 重做"的对比 /
 *        .PHONY"每次都执行"的对比 / 空格缩进 Makefile 的真实报错
 *  为什么它存在：本课程 14 天全部用 `make dayNN` 构建，这条命令你要敲 14 次。
 *               不懂 Makefile 的三行结构，它对你来说就只是一句咒语。
 *  ------------------------------------------------------------------------- */
static void demo_makefile(void)
{
    /* 三个临时文件的路径。全放 /tmp，：
     * ★ 原因见上面的说明——Make 靠文件名和时间戳做判断，
     *   我们的演示绝不能在这个仓库里凭空造出目标文件。
     * ⚠️ Windows：cmd / PowerShell 里没有 /tmp（MSYS2 会把它映射到自己的
     *   安装目录）。纯 Windows 环境下 fopen 会失败，下面的演示会被跳过；
     *   代码里已经处理了这种情况，程序不会崩。 */
    const char *ok_mk_path  = "/tmp/day01_demo_ok.mk";
    const char *bad_mk_path = "/tmp/day01_demo_bad.mk";
    const char *src_path    = "/tmp/day01_ts_in.txt";
    const char *out_path    = "/tmp/day01_ts_out.txt";

    /* 每次进来先把上次可能残留的文件删干净，保证下面的时间戳实验可复现。
     * ★ remove() 就是 rm，对存在的文件删、不存在也不报错，正好合用。 */
    remove(ok_mk_path);
    remove(bad_mk_path);
    remove(out_path);

    printf("\n");
    printf("========================================================\n");
    printf(" [6] 什么是 Make —— 替他调度编译器的那个人\n");
    printf("========================================================\n");

    /* ---------- 6.1 两个角色，钉死 ---------- */
    printf("\n");
    printf("  6.1 它是什么\n");
    printf("      gcc   =  翻译官    把 .c 翻译成机器码\n");
    printf("      make  =  调度员    决定什么时候请翻译官、请几次、带什么参数\n");
    printf("\n");
    printf("          你  ──►  make  ──►  gcc  ──►  可执行文件\n");
    printf("                 ↑ 他只看**文件的时间戳**来决定要不要敲 gcc\n");
    printf("\n");

    /* ---------- 6.2 为什么需要它：Day 7 的真实痛点 ---------- */
    printf("  6.2 为什么需要它（Day 7 性能实验，同一份源码要编 4 个版本）\n");
    printf("\n");
    printf("      gcc -O0 -o x  days/day07_layer_matrix.c -lm\n");
    printf("      gcc -O2 -o x  days/day07_layer_matrix.c -lm\n");
    printf("      gcc -O3 -fopenmp -o x days/day07_layer_matrix.c -lm\n");
    printf("      gcc -O3 -Ofast -fopenmp -o x days/day07_layer_matrix.c -lm\n");
    printf("\n");
    printf("      手敲 4 次 × 15 天 = 60 次，每次都可能打错一个字符。\n");
    printf("      把 -Ofast 打成 -Ofsat，gcc 不会报错，只是慢给你看。\n");
    printf("      Make 把这几行**写进一个文件**，你以后只敲 `make perf`。\n");
    printf("\n");

    /* ---------- 6.3 Makefile 的三行结构 ---------- */
    printf("  6.3 Makefile 的三行结构（recipe 那行必须以 Tab 开头）\n");
    printf("\n");
    printf("      target: prerequisites        <- 目标：依赖\n");
    printf("      \trecipe                      <- 规则：命令（Tab 缩进）\n");
    printf("\n");
    printf("      target         我想要什么            bin/day01_compile\n");
    printf("      prerequisites  做它之前必须先有什么   days/day01_compile.c\n");
    printf("      recipe         怎么从依赖做出目标     gcc -O2 -o bin/day01_compile ...\n");
    printf("\n");

    /* ---------- 6.4 规则 + 依赖 + 自动变量 ---------- */
    printf("  6.4 规则和依赖（自动变量：一条规则配 14 个文件名）\n");
    printf("\n");
    printf("      bin/day01_compile: days/day01_compile.c\n");
    printf("      \tgcc -O2 -o $@ $< -lm\n");
    printf("            ↑目标  ↑依赖          ↑ $< = 第一个依赖\n");
    printf("\n");
    printf("      ★ 赋值时不带 $，引用时写 $(CC)。这是 shell 规矩，不是 C 语法。\n");
    printf("\n");

    /* ---------- 6.5 变量 ---------- */
    printf("  6.5 变量：CC / CFLAGS / LDFLAGS 为什么必须抽出来\n");
    printf("\n");
    printf("      CC      = gcc\n");
    printf("      CFLAGS  = -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter\n");
    printf("      LDFLAGS = -lm\n");
    printf("\n");
    printf("      ① 换编译器：CC 改一行，全部跟着变（clang / 交叉编译工具链）\n");
    printf("      ② 换优化等级：调试 -O0 -g，出货 -O3，只改一处\n");
    printf("      ③ 少写一次：40 条规则 × 3 个参数 = 120 处重复 = 120 个错字机会\n");
    printf("\n");

    /* ---------- 6.6 .PHONY ---------- */
    printf("  6.6 .PHONY：为什么 `make dayNN` 每次都会重编\n");
    printf("\n");
    printf("      目标名的默认含义是\"磁盘上一个真实的文件\"。\n");
    printf("      Make 看到 bin/day01_compile 真的存在，就认为它已经做好了。\n");
    printf("          .PHONY: day01_compile     <- 告诉 make：这是假目标，每次都执行\n");
    printf("\n");
    printf("      ★ 忘了写它的经典事故：目标叫 clean，而你真有个叫 clean 的文件\n");
    printf("        -> `make clean` 回你一句\"无需做任何事\"，垃圾还躺在 bin/ 里。\n");
    printf("\n");

    /* ---------- 6.7 现场演示 ①：用本课程的 Makefile 跑一次真的 make ---------- */
    printf("  6.7 ★ 现场演示：真的执行 make（下面每一行都是 make 刚说的话）\n");
    printf("\n");

    /* 先确认我们在课程根目录。make 只认"当前目录下的 Makefile"，
     * 不在根目录就找不到它——这跟"把命令写错"是两回事，要区分清楚。 */
    FILE *probe = fopen("Makefile", "r");
    int has_project_makefile = (probe != NULL);
    if (probe != NULL) {
        fclose(probe);
    }

    if (!has_project_makefile) {
        printf("      ★ 你现在不在课程根目录，make 找不到 Makefile，跳过这条演示。\n");
        printf("        cd 回 LLM.C/ 再运行，或者干脆直接在根目录敲 make day01_compile。\n");
        printf("\n");
    } else {
        printf("      ① 先看现状：`make --dry-run day06_neuron`\n");
        printf("         （--dry-run 只打印不执行；bin/day06_neuron 编过的话，\n");
        printf("           make 会回答\"无需做任何事\"——这就是第 4 段说的时间戳判断）\n");
        run_shell_and_indent("LC_ALL=C make --dry-run day06_neuron 2>&1", 9);
        printf("\n");

        printf("      ② 加 --always-make（-B），让 make 假装一切都过期了：\n");
        printf("         `make --dry-run --always-make day06_neuron`\n");
        printf("         ★ 注意第 2 行那一条 gcc：它就是昨天你手敲过的东西，\n");
        printf("           现在被 Makefile 的变量 $(CC)/$(CFLAGS) 拼出来的。\n");
        printf("         ★ 最后那行 ./bin/day06_neuron 看着吓人——dry-run 不会执行它。\n");
        run_shell_and_indent("LC_ALL=C make --dry-run --always-make day06_neuron 2>&1", 9);
        printf("\n");

        printf("      ★ 中文终端里 make 的话会被翻译，比如\"已是最新\"、\"无需做任何事\"；\n");
        printf("        上面这几条我们统一用 LC_ALL=C 敲（= 英文原文），\n");
        printf("        是为了让你看到和所有官方文档一致的措辞。\n");
        printf("\n");
        /* ⚠️ Windows：cmd 里没有 `LC_ALL=C 命令` 这种前置写法，要先 set LC_ALL=C；
         *   PowerShell 里是 $env:LC_ALL="C"；MSYS2 的 bash 里才可以照抄。
         *   另外 Windows 上的 make 往往叫 mingw32-make（nmake 语法不同），
         *   没装 make 时会看到"不是内部或外部命令"之类的提示，那也是真实结果。 */
    }

    /* ---------- 6.8 现场演示 ②：时间戳判断 + .PHONY，用临时 Makefile 做 ----------
     *  为什么不直接用课程 Makefile 做这个实验？
     *  因为要看到"跳过"这一支，就必须保证"目标已经编好过"，
     *  而 bin/day06_neuron 编不编过取决于你这台机器的历史状态。
     *  自己造一个临时 Makefile，状态完全由我们控制，实验才可复现。
     */
    printf("  6.8 ★ 现场演示：时间戳判断 + .PHONY（自己造一个临时 Makefile）\n");
    printf("\n");
    printf("      我先写一个临时 Makefile /tmp/day01_demo_ok.mk，内容是：\n");
    printf("\n");
    printf("          /tmp/day01_ts_out.txt: /tmp/day01_ts_in.txt\n");
    printf("          \t@echo '    [规则真的执行了] 依赖比产物新 -> 重做'\n");
    printf("          \t@cp /tmp/day01_ts_in.txt /tmp/day01_ts_out.txt\n");
    printf("\n");
    printf("          .PHONY: demo_rebuild\n");
    printf("          demo_rebuild:\n");
    printf("          \t@echo '    [.PHONY 生效] 假目标不看文件，每次都执行'\n");
    printf("\n");
    printf("      ★ 为什么目标名写成 /tmp/day01_ts_out.txt 这个绝对路径？\n");
    printf("        因为 Make 认定的\"目标\"是**磁盘上一个真实的文件**，\n");
    printf("        make 会去 stat 这个文件，再和依赖的时间戳比大小。\n");
    printf("        目标写成一个从没被创建过的名字，规则就永远算\"过期\"，\n");
    printf("        每一次 make 都会重做——那样你什么也证明不了。\n");
    printf("\n");

    /* 写这个临时 Makefile。注意 "\t"：这是**真的一个 Tab**，
     * 而下面 bad 那个文件我们故意用空格，两者的差别就是 6.9 要演示的事。 */
    FILE *mk = fopen(ok_mk_path, "w");
    if (mk == NULL) {
        printf("      ★ 打不开 %s，无法做这个演示（/tmp 不可写？）。\n\n", ok_mk_path);
    } else {
        fputs("# Day 1 教学用临时 Makefile：演示时间戳判断与 .PHONY\n"
              "# ★ recipe 行首是 \\t（真的一个 Tab），不是空格\n"
              "/tmp/day01_ts_out.txt: /tmp/day01_ts_in.txt\n"
              "\t@echo '    [规则真的执行了] 依赖比产物新 -> 重做'\n"
              "\t@cp /tmp/day01_ts_in.txt /tmp/day01_ts_out.txt\n"
              "\n"
              "# .PHONY 声明：demo_rebuild 是假目标，make 不去找同名文件\n"
              ".PHONY: demo_rebuild\n"
              "demo_rebuild:\n"
              "\t@echo '    [.PHONY 生效] 假目标不看文件，每次都执行'\n"
              "\n"
              "# demo_missing 的依赖永远不存在，也没有规则能做它 -> make 直接拒绝开工\n"
              "demo_missing: /tmp/day01_never_created.txt\n"
              "\t@echo '    [这一行永远不会被执行到]  '\n",
              mk);
        fclose(mk);

        /* 先造出"依赖文件"，并确保"产物文件"不存在（第 1 次一定会执行规则）。
         * ★ 注意这里用嵌套 if 而不是 return：
         *   /tmp 写不进去时只该跳过这一小段演示，
         *   不能把后面的 Tab/空格报错演示一起吞掉。 */
        FILE *in = fopen(src_path, "w");
        if (in == NULL) {
            printf("      ★ 造不出 %s，跳过这个演示（/tmp 不可写？）。\n\n", src_path);
        } else {
            fputs("Day 1 的第 7 段：Make 只看时间戳。\n", in);
            fclose(in);

            printf("      第 1 次 make（产物还不存在 → 一定执行规则）：\n");
            run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_ok.mk"
                                 " /tmp/day01_ts_out.txt 2>&1", 9);
            printf("\n");

            printf("      第 2 次 make（依赖没比产物新 → 一条命令都不执行）：\n");
            run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_ok.mk"
                                 " /tmp/day01_ts_out.txt 2>&1", 9);
            printf("\n");

            printf("      现在用 touch 把依赖的时间戳推到最新，再 make（第 3 次）：\n");
            /* ★ touch 就是"只改时间戳、不改内容"，这正是它的全部含义。
             *   在编辑器里保存一次文件，效果和 touch 一样。
             *   ⚠️ Windows 的 cmd 里没有 touch：system() 会失败并打印提示，
             *   第 3 次 make 也就看不到变化——这是预期结果，不是你的错。 */
            if (system("touch /tmp/day01_ts_in.txt") != 0) {
                printf("        ★ touch 失败了，第 3 次可能看不到变化\n");
            }
            run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_ok.mk"
                                 " /tmp/day01_ts_out.txt 2>&1", 9);
            printf("\n");

            printf("      ★ 三次里只有第 1、3 次真的执行了规则。这就是为什么\n");
            printf("        `make all` 第二次跑是瞬间完成的。\n");
            printf("\n");

            printf("      现在看 .PHONY：`demo_rebuild` 连敲两次，两次都必须执行。\n");
            printf("      对比一下：目标名 demo_rebuild 在磁盘上**根本不存在**，\n");
            printf("      如果不写 .PHONY，make 会说\"无需做任何事\"——\n");
            printf("      因为它以为\"没有文件 = 还没做\"这件事需要它去做。\n");
            printf("\n");
            run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_ok.mk demo_rebuild 2>&1", 9);
            run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_ok.mk demo_rebuild 2>&1", 9);
            printf("\n");

            printf("      最后再演一个新手必撞的错：依赖的文件不存在，而且没有规则能做出它。\n");
            printf("      make 的规矩是：依赖行上的每一个文件，它都得**有办法拿到**。\n");
            printf("\n");
            run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_ok.mk demo_missing 2>&1", 9);
            printf("\n");
            printf("      ★ 报错指向的是那个**依赖**，不是你的规则本身。改法只有两个：\n");
            printf("        真的去准备好那个依赖，或者给它写一条能做出来的规则。\n");
            printf("\n");
        }   /* 依赖文件造出来了，才跑上面这一串 make */
    }

    /* ---------- 6.9 现场演示 ③：Tab 写成空格，报错长什么样 ---------- */
    printf("  6.9 ★ 现场演示：recipe 那一行用**空格**缩进会怎样\n");
    printf("\n");
    printf("      我写一个错误的 Makefile /tmp/day01_demo_bad.mk：\n");
    printf("\n");
    printf("          hello:\n");
    printf("              echo \"hi\"        <- 这里是 4 个【空格】，不是 Tab\n");
    printf("\n");

    FILE *bad = fopen(bad_mk_path, "w");
    if (bad == NULL) {
        printf("      ★ 打不开 %s，无法做这个演示（/tmp 不可写？）。\n\n", bad_mk_path);
    } else {
        /* 4 个空格，不是 Tab。make 看到"既不是规则也不是变量也不是目标"的一行，
         * 只能报 missing separator（缺失分隔符）然后直接 Stop。 */
        fputs("hello:\n    echo \"hi\"\n", bad);
        fclose(bad);

        printf("      现在真的去 make 一下，看它说什么：\n");
        int st = run_shell_and_indent("LC_ALL=C make -f /tmp/day01_demo_bad.mk hello 2>&1", 9);
        printf("\n");
        if (st > 0) {
            printf("        （pclose 等到的等待状态 = %d；非 0 = make 报错）\n", st);
            printf("        ★ pclose 返回的不是退出码：退出码被左移 8 位塞进高 8 位，\n");
            printf("          所以 make 明明退出了 %d，pclose 却给你 %d。\n", st >> 8, st);
        }
        printf("      ★ 报错信息每台机器上文字可能不同（中文系统显示\"缺失分隔符。\"），\n");
        printf("        但结构完全一样：**文件:行号 + *** + 一句话 + Stop。**\n");
        /* ⚠️ Windows：cat -A 是 Unix 命令（MSYS2 里有）；Windows 上可以改用
         *   PowerShell 的 Format-Hex，或 VS Code 的"显示空白字符"来检查 Tab。
         *   另外 Windows 的记事本等编辑器经常把 Tab 自动换成空格，
         *   这正是 missing separator 的高发原因。 */
        printf("      ★ 这是 Make 新手第一天撞到最多的错。记住解法：\n");
        printf("        编辑器里把 Makefile 设成\"插入 Tab\"，或者敲完 Makefile 后\n");
        printf("        用 `cat -A 文件名` 检查行首是不是 ^I（^I 就是 Tab 的显示形式）。\n");
        printf("\n");
    }

    /* 收尾：把三个临时文件全删掉，不在 /tmp 留垃圾 */
    remove(ok_mk_path);
    remove(bad_mk_path);
    remove(out_path);
    remove(src_path);

    /* ---------- 6.10 本课程怎么用 ---------- */
    printf("  6.10 本课程怎么用：这 7 条命令你要敲 14 天\n");
    printf("\n");
    printf("      make day01_compile    编译并运行某一天\n");
    printf("      make all              编译全部 14 天\n");
    printf("      make check            环境自检（gcc / CPU / 内存 / 数据文件）\n");
    printf("      make story            ★ 生成小故事（Day 14）\n");
    printf("      make perf / threads   性能矩阵（Day 14）\n");
    printf("      make help             列出所有目标\n");
    printf("\n");
    printf("      ★ 你今天手敲的那条\n");
    printf("          gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o x day01_compile.c -lm\n");
    printf("        在本课程里等价于一条 `make day01_compile`。\n");
    printf("        区别是：Make 会先比时间戳，没变就根本不敲 gcc。\n");
    printf("\n");
}

/* ===========================================================================
 *  程序入口
 *  ===========================================================================*/
int main(void)
{
    /* 开头先显示课程信息 */
    printf("########################################################\n");
    printf("#  Day 1 · 编译第一个程序，理解 C 的\"编译\"世界观\n");
    printf("#  从零到 Llama-2 · 14 天 C 语言大模型推理实战营\n");
    printf("#  今天不需要你会任何语法，只需要你会敲键盘和看报错\n");
    printf("########################################################\n");

    /* ---------- 演示 1：数据类型、内存布局、printf 格式符 ---------- */
    demo_types();

    /* ---------- 演示 2：表格对齐 ---------- */
    demo_table();

    /* ---------- 演示 3：BMI（if / else if / else） ---------- */
    demo_bmi();

    /* ---------- 演示 4：成绩（switch / case / default / break） ---------- */
    demo_switch();

    /* ---------- 演示 5：猜数字（if / else + 循环 + break） ---------- */
    demo_guess();

    /* ---------- 演示 6：Make（真的把 make 跑起来，把它的原话打出来） ---------- */
    demo_makefile();

    /* ---------- 收尾：小结 ---------- */
    printf("\n");
    printf("========================================================\n");
    printf(" Day 1 今日小结\n");
    printf("========================================================\n");
    printf("  ✓ gcc 编译四步：预处理(.i) → 编译(.s) → 汇编(.o) → 链接(可执行)\n");
    printf("  ✓ 数据类型：char/short/int/long/float/double/unsigned/void\n");
    printf("  ✓ sizeof 用 %%zu 打印；相邻 int 元素地址差 4 字节\n");
    printf("  ✓ printf 格式符：%%d %%f %%.2f %%e %%c %%s %%x %%p %%zu %%-8s\n");
    printf("  ✓ scanf 输入：读变量要写 &，并且必须检查返回值\n");
    printf("  ✓ 分支：if / else if / else、switch / case / default / break\n");
    printf("  ✓ Make 三行结构：目标: 依赖 / (Tab 缩进)命令；自动变量 $@ $< $^\n");
    printf("  ✓ Make 靠时间戳判断：源文件更新才重编，否则一条命令都不执行\n");
    printf("  ✓ 变量 CC / CFLAGS / LDFLAGS 与 .PHONY 假目标\n");
    printf("  ✓ 本课程统一用 make day01_compile / make all / make help 构建\n");
    printf("\n");
    printf("  【今日三问】\n");
    printf("   1. 一个 .c 文件变成可执行文件经历了哪 4 步？每步的产物是什么？\n");
    printf("   2. sizeof(float) 是几？为什么大模型权重用 float 不用 double？\n");
    printf("   3. 为什么 scanf 读 int 变量要写 &，读 char 数组时可以不加？\n");
    printf("   ★ 加问（今天的第 4 问）：Make 凭什么决定\"要重新编译\"还是\"可以跳过\"？\n");
    printf("     如果你在 Makefile 里把 -O2 改成 -O3，为什么还要写 .PHONY？\n");
    printf("\n");
    printf("  明日预告 Day 2：循环 + 数组 —— 手写素数筛选与矩阵乘法\n");
    printf("########################################################\n");

    return 0;   /* return 0 表示程序正常结束，shell 可以用 echo $? 看到它 */
}

/* ============================================================================
 *  课后作业（详见 exercises/day01_exercises.c）
 *
 *  [ ] 1. ★★ 闰年判断：写 int is_leap(int y)，能被 400 整除，
 *          或能被 4 整除且不能被 100 整除的年份是闰年。
 *          先试着用表达式一次算完，再试着用 if 写。
 *  [ ] 2. ★★ 输入三个整数 a b c，输出它们的和、积、最大值和平均值。
 *          平均值注意用 3.0f 而不是 3，否则整数除法会截断小数。
 *  [ ] 3. ★★★ 计算并输出 1 + 2 + 3 + ... + 100 的和
 *          （提示：for 循环，Day 2 正式讲；也可以用公式 100*101/2 反推验证）
 *  [ ] 4. ★★★ 用 printf 打印一张宽度为 20 的表格，5 行 3 列全部列对齐。
 *  [ ] 5. ★★★ 思考题：一个 int 是 4 字节，那么 4 个 int 连续的内存地址
 *          是什么关系？写程序把 &a[0] ~ &a[3] 全打出来，验证相邻差 4。
 *
 *  验收（明天的 Checkpoint）：
 *    gcc -O2 -std=c11 -Wall -o day01 day01_compile.c -lm
 *    ./day01
 *    然后合上资料，口述"一个 .c 文件变成可执行文件经历了哪 4 步，
 *    产物分别是什么"。答不上来的地方，回去看第 1 段注释。
 *
 *  ★ 今天这几件东西在整体路线里的位置：
 *      · 四步流水线 → 以后每次编译报的错误，你都能立刻判断它出在哪一步
 *      · float = 4 字节 → Day 8 起文件里那 1500 万个权重参数就是它
 *      · sizeof / 地址相差 4 字节 → Day 2 数组、Day 4 指针全部建立在它上面
 *      · 明天起，一个变量装不下模型的参数了，所以我们需要"一串数字"（数组）。
 * ==========================================================================*/
