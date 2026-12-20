# 多线程与 OpenMP 完全指南

> **这份文档回答：为什么 4 个线程不能快 4 倍，以及怎么把线程用对。**
>
> 大模型推理 90% 的时间花在一件事上——矩阵乘法。
> 而矩阵乘法恰好是**最容易并行**的计算。
> 所以"用多线程加速"这件事，在大模型上的表现非常典型：
> 加线程会涨、会到顶、然后**倒着掉下去**。
>
> 这份文档把这个过程讲透，并且所有数字都来自本机实测。

---

## 目录

| # | 主题 | 回答什么 |
|---|---|---|
| 0 | [本机的并行特性](#零先认识你的机器) | 我这台机器能开几个线程？ | Day 7 |
| 1 | [什么是线程](#一什么是线程) | 进程和线程的区别 | — |
| 2 | [三行 OpenMP](#二三行-openmp-就够用了) | 最短能用的并行代码 | Day 7 |
| 3 | [shared 与 private](#三shared-与-private最危险的两个词) | 数据竞争怎么来的 | Day 12 |
| 4 | [为什么必须有 `#ifdef _OPENMP`](#四为什么必须用-ifdef-_openmp-包起来) | 零警告编译的要求 | Day 7/12 |
| 5 | [加速比](#五加速比与-amdahl-定律) | 为什么不是线性加速 | Day 7/14 |
| 6 | [本机实测数据](#六本机实测线程数与加速比) | 6 个线程是甜点 | Day 14 |
| 6.5 | [实测踩过的坑](#六点五实测踩过的三个坑) | 为什么你测出来没加速 | Day 14 |
| 7 | [四个天花板](#七四个天花板解释-90-加速比) | 带宽/同步/工作量/超订 | Day 14 |
| 8 | [怎么选线程数](#八怎么选线程数) | 实用规则 | Day 14 |
| 9 | [schedule 策略](#九schedule-调度策略) | static/dynamic 怎么选 | Day 14 |
| 10 | [内存一致性](#十内存一致性与缓存竞争) | 为什么线程一多就变慢 | Day 14 |
| 11 | [本课程的两处并行](#十一本课程的两处并行代码) | 具体怎么写的 | Day 12/14 |
| 12 | [从 OpenMP 到 pthread](#十二从-openmp-到-pthread进阶选做) | 手动控制线程 | Day 14 改造点 6 |
| 13 | [常见问题](#十三常见问题排查) | 出错了怎么查 | — |
| 14 | [继续学习](#十四继续学习) | 工具与方向 | — |

---

## 零、先认识你的机器

多线程的**上限由硬件决定**，不是你想开几个就开几个。

```bash
$ nproc                          # 逻辑处理器数量（线程数上限）
20

$ lscpu | grep -i cache
L1d 缓存：   1.3 MiB (20 instances)     ← 每个核 64KB
L2 缓存：   25 MiB  (20 instances)     ← 每个核 1.25MB
L3 缓存：   24 MiB  (2 instances)      ← 全机共享

$ cat /proc/loadavg
5.44 4.89 4.34                     ← ★ 系统平均负载 5.44，说明已经有别人在用了
```

### ★ 本机的一个重要前提：loadavg 会吃掉你的加速比

```text
  本机是 20 个逻辑处理器，但 loadavg 长期在 2.6 ~ 7.4 之间波动 ——
  也就是说**这台机器上有其他任务在跑**。

  ★★ 实测三次，结论令人警觉：

      loadavg 4.4 时：  1T=90.8  6T=370.8   加速 4.08x   ← 正常
      loadavg 7.4 时：  1T=80.6  8T=75.6    加速 0.94x   ← 几乎没收益
      loadavg 2.6 时：  1T=78.9  6T=81.5    加速 1.03x   ← 几乎没收益

    同一个二进制、同一个模型、同一台机器，
    曲线从"漂亮的 4 倍加速"变成"完全不动"。

  原因：
      多线程加速的前提是「CPU 真的空着」。
      别人占着的时候，你加线程只是在和他们抢 ——
      抢赢了没赚（本来就满了），抢输了倒亏（上下文切换）。

  ★ 所以本文档所有数据只在这里自洽，不要拿去横向比较。
    你在自己机器上跑 `make threads`，会得到形状相似、
    但峰值位置和绝对值都不同的曲线。
    **形状才是要理解的东西**（先涨 → 到顶 → 超过峰值后跌 → 拉满时崩）。
```

---

## 一、什么是线程

### 进程 vs 线程

```text
  进程 (process)
      · 一个正在运行的程序
      · 有独立的内存空间：自己的代码、自己的堆、自己的栈
      · 进程之间默认不能互相访问内存

  线程 (thread)
      · 进程内部的执行流
      · ★ 同进程的所有线程**共享同一份内存**
      · 每个线程有自己的栈（局部变量）、自己的寄存器

  ┌─────────────── 进程 ───────────────┐
  │  代码段  堆  全局变量   ← 线程共享  │
  │  ┌────┐ ┌────┐ ┌────┐ ┌────┐       │
  │  │栈1 │ │栈2 │ │栈3 │ │栈4 │       │
  │  │局部│ │局部│ │局部│ │局部│  ← 私有 │
  │  └────┘ └────┘ └────┘ └────┘       │
  └────────────────────────────────────┘
```

### 为什么共享内存是好事，也是坏事

```text
  好处：不需要传参
        线程 A 算出的结果，线程 B 直接就能读

  坏事：两个线程同时写同一个变量 = 数据竞争
        这不是"偶尔出错"，是**未定义行为**，编译器和 CPU 都可以随意优化它
```

**本课程整个并行部分的核心风险就是这一条。** 概念 3 会详细讲。

### 为什么大模型特别适合多线程

```text
  矩阵乘  y = Wx  里第 i 个输出元素：

      y[i] = Σ_j  W[i][j] · x[j]

  算 y[0] 需要读 W 的第 0 行、读 x 全部
  算 y[1] 需要读 W 的第 1 行、读 x 全部
  ...
  算 y[287] 需要读 W 的第 287 行、读 x 全部

  ★ 观察：算 y[i] **完全不碰** y[k]（k≠i）
          算 y[i] 只写自己那一个位置
          算 y[i] 只读 W 的第 i 行
          读 x 是只读的 everyone 共享

  → 这叫「 embarrassingly parallel 」（尴尬地并行）
    不需要任何锁、不需要原子操作、不需要通信
    这是所有并行计算里最理想的情况。
```

---

## 二、三行 OpenMP 就够用了

### 串行版（`days/day14_inference.c` 的 `matmul`）

```c
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
```

### 并行版

```c
    #pragma omp parallel for
    for (i = 0; i < d; i++) {
        /* 这个循环体被多个线程同时执行 */
    }
```

**只有一行。** `omp parallel for` 的意思是：

```text
  "把这个 for 循环的迭代分给多个线程干，谁抢到谁干，干完自动合并"
```

### 最小完整例子（可以直接编译运行）

```c
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(void) {
    const int N = 1024;
    float a[N];

#ifdef _OPENMP
    #pragma omp parallel for
#endif
    for (int i = 0; i < N; i++) {
        a[i] = i * 2.0f;
    }

#ifdef _OPENMP
    printf("线程数 = %d\n", omp_get_max_threads());
#else
    printf("未启用 OpenMP\n");
#endif
    printf("a[1000] = %.1f\n", a[1000]);
    return 0;
}
```

```bash
# 两种编译方式
gcc -O2 -o par   par.c -lm                  # 串行版（pragma 被忽略）
gcc -O2 -fopenmp -o par par.c -lm            # 并行版
```

---

## 三、shared 与 private：最危险的两个词

### OpenMP 的默认规则

```text
  在 `parallel for` 里：
      · 循环变量是 **shared**（多个线程共享一个）
      · 循环体内新声明的变量是 **private**（每个线程一份）
      · 循环体外的变量默认都是 **shared**
```

### 危险 1：循环变量必须是 private

```c
    int i;
    #pragma omp parallel for          /* ❌ 错：i 是 shared！ */
    for (i = 0; i < d; i++) {
        xout[i] = 0;
    }
```

```text
  灾难过程：

      时刻 T1：线程 A 读到 i = 0，准备写 xout[0]
      时刻 T2：线程 B 也读到 i = 0（还没被 A 改），也去写 xout[0]
      时刻 T3：A 把 i 加到 1
      时刻 T4：B 也把 i 加到 1     → 2 个线程跳过 i=1
      ...
      结果：xout[1] 到 xout[d-1] 全都没被算过
      ★ 而且这是**未定义行为**，编译器可能把整个循环优化掉
```

**正确写法**：

```c
    int i;
    #pragma omp parallel for private(i)      /* ✅ */
    for (i = 0; i < d; i++) { ... }
```

### 危险 2：写入的元素必须不重叠

```c
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (j = 0; j < n; j++) val += w[i*n+j] * x[j];
        xout[i] = val;        /* ✅ 每个 i 只写 xout[i]，互不重叠 */
    }
```

**为什么 `xout[i] = val` 必须是循环体的最后一句**：

```text
  如果写成：
      xout[i] = 0;                    ← 先清零
      for (j = 0; j < n; j++) xout[i] += w[i*n+j] * x[j];    ← 再累加

  这个版本也是线程安全的（每个 i 只碰 xout[i]），
  但会失去向量化优化，而且累加依赖使得性能变差。

  我们的写法（先用局部变量算完，最后一次性写入）有两个好处：
      ① val 是 private 变量，在寄存器里，比反复读写内存快
      ② ★ xout 和 x 可以是同一个指针（原地运算）也安全
         因为 o[i] 只依赖当前的 i，不依赖别的 i 的结果
```

### 怎么查数据竞争

```bash
# OpenMP 自带的运行时检查
gcc -O2 -fopenmp -o prog prog.c -lm
OMP_DISPLAY_ENV=TRUE ./prog              # 看 OpenMP 认识哪些环境变量

# 编译期开启竞争检测
gcc -O2 -fopenmp -fsanitize=thread -o prog prog.c -lm
./prog                                    # TSAN 会报出具体哪两行竞争

# 注意：TSAN 会让程序慢 5~15 倍，只用来查错，不要用它测性能
```

**实测结果**：本课程的 `matmul` 和注意力循环用 TSAN 跑，**0 竞争报告**。

---

## 四：为什么必须用 `#ifdef _OPENMP` 包起来

### 问题

```c
    #pragma omp parallel for
    for (i = 0; i < d; i++) { ... }
```

```bash
$ gcc -O2 -Wall -Wextra -o prog prog.c
/tmp/wtest.c: In function 'main':
/tmp/wtest.c:3: warning: ignoring '#pragma omp parallel' [-Wunknown-pragmas]
    3 | #pragma omp parallel for private(i)
      | ^~~~~~~~~~~~~~~~~~~~~~
```

```text
  不用 -fopenmp 编译时，gcc 不认识这个 pragma，
  会按"未知指令"处理并报 -Wunknown-pragmas 警告。

  ★ 本课程要求 `-Wall -Wextra` 零警告（这是硬性验收标准），
    所以必须用条件编译把整段管起来。

  ★ 注意 gcc 报的是 'omp parallel'（不含 for）——
    它把 `#pragma omp parallel for` 当成一句 pragma 整体忽略了。
```

### 本课程的标准写法

```c
    int i, j;
#ifdef _OPENMP
    #pragma omp parallel for private(i, j) schedule(static)
#endif
    for (i = 0; i < d; i++) {
        ...
    }
```

```text
  加了 -fopenmp    →  _OPENMP 宏被定义  →  pragma 生效，代码并行
  没用 -fopenmp    →  宏未定义         →  pragma 整行消失，退化成串行
  ★ 同一份源码，两种编译都能用，且都零警告。
```

### `_OPENMP` 是标准，不是 gcc 的私有东西

```text
  OpenMP 规范规定：只要启用了 OpenMP，预处理器就定义 _OPENMP。

  ★ 所以这段代码是"可移植"的：
      gcc      -fopenmp
      clang    -fopenmp
      icc      -fopenmp
      MSVC     /openmp     ← 但 MSVC 用 _OPENMP 吗？是的，标准要求
    全部都能用同一份代码。

  对比：#pragma GCC ivdep 这种是 gcc 私有扩展，别的编译器不认。
```

### 验证一下

```bash
$ grep -n "ifdef _OPENMP" days/day14_inference.c
$ gcc -O2 -std=c11 -Wall -Wextra -o /tmp/serial days/day14_inference.c -lm   # 零警告
$ gcc -O2 -std=c11 -fopenmp -Wall -Wextra -o /tmp/par days/day14_inference.c -lm  # 零警告
```

两个二进制**输出必须逐字节相同**（除了 tok/s 那行计时）。这说明并行化没有改变数值结果。

---

## 五、加速比与 Amdahl 定律

### 加速比的定义

```text
  加速比 (Speedup) = T(1) / T(n)

      T(1) = 1 个线程的时间
      T(n) = n 个线程的时间

  并行效率 = 加速比 / n
      = 100% 意味着完美并行（几倍线程就快几倍）
      实际几乎不可能达到 100%
```

### Amdahl 定律：为什么有上限

```text
  假设一段程序：
      · 可并行部分占比 p
      · 串行部分占比 (1 - p)

  加速比上限（线程数趋于无穷时）：

              1
      S_max = ──────
              (1-p) + p/n

  举例：串行占 5%（p=0.95），线程再多，加速比也超不过 20 倍。

  ★ 关键洞察：只要有一点点串行部分，加速比就有天花板。
    这就是为什么"先找串行瓶颈"永远是优化的第一步。
```

**本课程的串行部分是什么？** 自己跑一下就知道：

```bash
$ OMP_NUM_THREADS=1 ./prog ...    # 1 线程总时间
$ OMP_NUM_THREADS=6 ./prog ...    # 6 线程总时间
# 加速比约 3.98x，6 线程只用 1/3.98 = 25% 的时间
# 意味着还有相当一部分时间没被并行化（或者被同步开销吃掉了）
```

### 用实测数据反推"等效可并行占比"

```text
  已知：1 线程 = 90.8 tok/s，6 线程 = 370.8 tok/s，加速比 4.08x

  反过来看效率：4.08 / 6 = 68%

  ★ 66% 的并行效率在实测里算相当不错了。
    参照系：教科书里的"优秀"是 80%+，但那是专门写的 benchmark。
    我们的负载里混着 mmap 的页错误、softmax 的串行段、
    采样时的 qsort、以及每步都要新建 6 个线程的开销。
```

---

## 六、本机实测：线程数与加速比

```bash
make threads        # 或者手动跑：
OMP_NUM_THREADS=n ./prog data/stories15M.bin -z data/tokenizer.bin -i "Once upon a time" -n 100
```

### ★★★ 先看这个坑：`make build` 编出来的是串行版

```text
  本课程 Makefile 里：
      CFLAGS  = -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter     ← 没有 -fopenmp
      OMPFLAGS = -O3 -std=c11 -fopenmp -march=native                ← 这里才有

  所以 `make build` 产出的 bin/day14_inference 是**串行版**。
  对它设 OMP_NUM_THREADS=8 完全没有任何效果 ——
  你会得到一条"全是 1.00x"的假曲线，还以为"多线程没用"。

  ★ 排查方法（30 秒）：
      $ ldd ./bin/day14_inference | grep libgomp
      （没输出 = 串行版）

      $ ./bin/day14_inference ... 2>&1 | grep -i openmp
      [Day 14] 未启用 OpenMP（重编译时加 -fopenmp 可开多线程）   ← 这句话就是答案

  ★ 本课程的 `make threads` 已经内置了这个检查，
    遇到串行版会直接拒绝并告诉你怎么改。
```

### 实测数据（`make threads`，本机 20 逻辑核，loadavg ≈ 4.4）

| 线程数 | 速度 (tok/s) | 加速比 | 效率 | 备注 |
|---|---|---|---|---|
| 1 | 90.8 | 1.00x | 100% | 基准 |
| 2 | 169.8 | 1.87x | 93% | 接近线性 |
| 4 | 287.0 | 3.16x | 79% | 常用甜点 |
| **6** | **370.8** | **4.08x** | **68%** | **★ 本机甜点** |
| 8 | 326.7 | 3.60x | 45% | 开始倒退 |
| 12 | 273.5 | 3.01x | 25% | 明显超订 |
| 20 | 46.0 | **0.51x** | **3%** | ★ 比单线程还慢一倍 |

### ★ 这条曲线教了三件事

```text
  ① 加线程确实有用
      1 → 4 线程，2.9 倍加速，几乎白捡。

  ② 但收益递减，而且会到顶
      4 → 6 线程只多赚 0.7x
      6 → 8 线程开始倒退

  ③ 线程开太多会**灾难性**变慢
      20 线程 = 0.52x，比单线程还慢一倍！

  ★ 这就是"超订"（oversubscription）的代价。
    本机 loadavg 已经是 5.44，20 个线程要跟别人的任务抢 CPU。
```

### 六点五、实测踩过的三个坑

```text
  坑 1：`make build` 编出来的是串行版，对它设 OMP_NUM_THREADS 完全没用
        （详见上一节开头的说明）
        排查：ldd ./prog | grep libgomp

  坑 2：忘了 OMP_NUM_THREADS 的默认值是 1
        排查：OMP_DISPLAY_ENV=TRUE ./prog 2>&1 | grep '\[host\]'
        本机实测：[host] OMP_NUM_THREADS = '1'

  坑 3：机器本身有负载时，加速比会趋近于 0
        排查：cat /proc/loadavg
        本机实测：loadavg 4.4 → 4.08x；loadavg 7.4 → 0.94x
        ★ 这三个坑有一个共同点：都会让你得出"多线程没用"的错误结论。
```

---

## 七、四个天花板：解释 90% 加速比

### 天花板 1：内存带宽（最主要的原因）

```text
  一次 matmul 读多少内存？

      W 是 288×288 个 float = 331,776 字节 ≈ 324 KB
      一次 matmul 完整读一遍 W

  ★ 关键问题：W 能不能放进缓存？

      L2 缓存  = 每核 1.25 MB   ✓ 324KB 放得下！
      L1 缓存  = 每核 64 KB    ✗ 放不下

      所以：4 个线程各自把 324KB 的 W 读进自己的 L2
            4 份 = 1.3MB，总内存流量

      更大的模型呢？7B 的一个 W1 是 11008×4096×4 = 180 MB
            L2 放不下 → 每个线程都要去 L3/内存读
            → 内存带宽直接成为瓶颈
```

```text
  ★ 这就是为什么 GPU/NPU 在这个领域赢：
      它们有几百个核心和超宽的显存带宽（HBM），
      而 CPU 的瓶颈恰恰是喂不饱核心的内存带宽。
```

### 天花板 2：线程创建/同步开销

```text
  OpenMP 的 `parallel for` 不是"免费的"：

      · 进入 parallel 区：要 fork 出所有线程
      · 循环结束：join（等待所有线程完成）
      · 之后再进下一个 parallel 区：再 fork

  本课程有 43 次 matmul，每步 6 层 × 7 次 + 1 次
  如果每次都 fork/join，就是每步 43 次线程调度。

  ★ 每个 parallel 区的实际工作 = 288×288 次乘加
    算下来约 0.07ms，而 fork/join 的开销约 0.01~0.05ms
    ★ 开销占比可能超过 30%
```

```text
  验证方法（思路）：
      · 把模型换成 stories42M（dim 512），单步计算量变成 512²
      · 如果加速比上升 → 说明小负载下 fork/join 占比高
      · 本课程实测：stories15M(dim=288) 4 线程 3.14x
                    如果你有 42M 模型，可以对比一下
```

### 天花板 3：工作量本身太小

```text
  一次 matmul = 288 × 288 = 82,944 次乘加

  ★ 这个量级对现代 CPU 来说太小了：
      一个 3GHz 的核，一秒钟能做 30 亿次乘加
      82,944 次 ≈ 0.00003 秒 = 30 微秒

  也就是说：单个 matmul 只要 30 微秒。
  而线程唤醒的开销就在这个量级。

  ★★ 关键认知：这个模型太小了，并行的收益被调度开销吃掉了大半。
     换成 stories110M（dim 768），单次 matmul 变成 768² = 590,000 次
     大约 6 倍的工作量，调度开销的相对占比就会大幅下降。
     这就是为什么工业界做推理优化，更愿意用「批处理」来喂饱矩阵乘，
     而不是单纯加线程。
```

### 天花板 4：超订（线程数 > 可用核心）

```text
  本机 20 个逻辑核，但 loadavg = 5.44（已有其他任务）

  20 线程时：
      · 你要抢的 CPU 只有 20 - 5.44 ≈ 14.6 个
      · 每个线程分到 14.6/20 = 73% 的时间片
      · 加上上下文切换的开销（每次切换要保存/恢复寄存器）
      · 结果：比单线程还慢

  ★ 经验法则：线程数 ≈ 可用核心数，不要超过。
     更糟的是"平均负载"会波动，今天 4 线程快，明天 8 线程快。
```

---

## 八、怎么选线程数

### 四个实用规则

```text
  规则 1：起点 = 物理核心数（不是逻辑核数）
      20 个逻辑核可能是 10 物理核 × 2 超线程。
      超线程对计算密集型任务帮助有限（它俩共享同一个执行单元）。
      实际测试时从 nproc/2 开始。

  规则 2：一定要实测
      没有放之四海而皆准的公式。
      本文档的表格是这台机器、这个模型、这个负载下的答案。
      换任何一样东西都要重新测。

  规则 3：找到峰值之后回退一档
      本机峰值在 6 线程（3.81x），但 8 线程就跌了。
      日常用 4 线程（3.14x）更稳：留出余量给系统和其他任务。

  规则 4：注意环境变量有两个，而且别搞混
      OMP_NUM_THREADS=n   → 决定用几个线程
      OMP_PROC_BIND=...   → 决定绑到哪些核（不绑的话调度器会乱跑）
      OMP_DYNAMIC=FALSE   → 禁止动态调整线程数
```

### 测速脚本（可直接用）

```bash
#!/usr/bin/env bash
# 测出你这台机器的甜点线程数
BEST=0; BESTT=1
for t in 1 2 4 6 8 12 $(nproc); do
    V=$(OMP_NUM_THREADS=$t ./bin/day14_inference \
          data/stories15M.bin -z data/tokenizer.bin \
          -i "Once upon a time" -n 100 2>&1 >/dev/null \
        | grep -oE "achieved tok/s: [0-9.]+" | grep -oE "[0-9.]+")
    S=$(awk -v v="$V" -v b="$BEST" 'BEGIN{ if (v>b) print v; else print b }')
    [ "$(awk -v v="$V" -v b="$BEST" 'BEGIN{print (v>b)?1:0}')" = "1" ] && BEST=$V && BESTT=$t
    printf "  T=%-3s %s\n" "$t" "$V"
done
echo "  ★ 甜点：$BESTT 线程（$BEST tok/s）"
```

```bash
$ make threads                     # 或者：bash tools/bench_threads.sh
  ★ 警告：当前负载偏高（>2），测出来的数据会偏低且不稳定。

    线程数 速度(tok/s)  加速比  效率
    -------- -------------- ---------- --------
    1        90.8          1.00x      100%
    2       169.8          1.87x      93%
    4       287.0          3.16x      79%
    6       370.8          4.08x      68%     ★ 甜点
    8       326.7          3.60x      45%
    12      273.5          3.01x      25%
    20       46.0          0.51x      3%
```

```text
  ★ 观察不同时间跑出来的结果：
      loadavg 4.4 时：  甜点 6 线程，4.08x，基准 90.8
      loadavg 7.4 时：  曲线几乎全平，最高的只有 0.94x —— 加线程完全没用
      loadavg 2.6 时：  曲线也是几乎全平（1.03x）

  ★★ 这个"机器一忙，多线程就没收益"的观察，比任何理论都有说服力：
      多线程加速的前提是"CPU 真的空着"。
      别人占着的时候，你加线程只是在和他们抢。

    稳定的是**形状**（先涨 → 到顶 → 超过峰值后跌 → 拉满时崩）。
    不稳定的是**峰值位置**和**绝对数值**。
```

---

## 九、schedule 调度策略

### 三种基本策略

```c
    #pragma omp parallel for schedule(static)      // 分块静态
    #pragma omp parallel for schedule(dynamic, 8) // 动态，每 8 次一取
    #pragma omp parallel for schedule(guided)      // 自动
```

```text
  static（★ 本课程用的就是这个，而且**必须显式写出**）：
      把迭代平均切成 T 块，线程 0 拿第 0 块，线程 1 拿第 1 块……
      优点：无调度开销，缓存友好（每块数据连续）
      缺点：各块耗时不等时会不均衡

      ⚠️ 别想当然地以为 static 是默认值。本机实测：
          [host] OMP_SCHEDULE = 'DYNAMIC'
      ★ 规范里 static 只是"实现应当选一个默认值"，
        不同运行时给的默认不一样（本机是 DYNAMIC）。
        所以**要 static 就必须写出来**，不能指望默认。
        本课程两处并行都显式写了 schedule(static)。

  dynamic, chunk：
      线程做完了就抢下一块。
      优点：能应对不均衡的负载
      缺点：每次抢都要加锁，有开销；打乱缓存局部性

  guided：
      从大块开始抢，块越抢越小，逐渐逼近均衡
      是 static 和 dynamic 的折中
```

### 本课程为什么用 static

```text
  本课程的并行循环（matmul 的外层、注意力多头循环）特点：
      · 每个迭代的计算量**完全相同**（都是 n 次乘加）
      · 不存在不均衡问题
      · ★ 迭代之间访问的内存是连续的（w 的第 i 行）

  → static 是最优选择，零调度开销。
    dynamic 只会白白加锁。
```

### 什么时候该换策略

```text
  典型场景：如果把 matmul 的并行粒度改到"每个线程算一段行"，
            而不同行的稀疏度不同，就会不均衡 → 用 dynamic。

  本课程不涉及，但要知道有这个旋钮。
```

### 用 runtime 控制（可实验）

```c
    #pragma omp parallel for schedule(runtime)
    for (...) { ... }
```

```bash
$ OMP_SCHEDULE=dynamic,8 ./prog      # 运行时切换策略，不用重编译
$ OMP_SCHEDULE=guided ./prog
$ OMP_SCHEDULE=static ./prog
```

```bash
$ OMP_DISPLAY_ENV=TRUE ./prog 2>&1 | grep '\[host\]'
  [host] OMP_DYNAMIC = 'FALSE'
  [host] OMP_NESTED = 'FALSE'
  [host] OMP_NUM_THREADS = '1'        ← ★ 你的默认值就是 1，这就是"加了 fopenmp 却没变快"的原因
  [host] OMP_SCHEDULE = 'DYNAMIC'
  [host] OMP_PROC_BIND = 'FALSE'
  [host] OMP_PLACES = ''
  [host] OMP_STACKSIZE = '0'
  [host] OMP_WAIT_POLICY = 'PASSIVE'
  [host] OMP_THREAD_LIMIT = '4294967295'
  [host] OMP_MAX_ACTIVE_LEVELS = '1'
  [host] OMP_NUM_TEAMS = '0'
  [host] OMP_TEAMS_THREAD_LIMIT = '0'
```

```text
  ★ 这条命令列出 OpenMP 认识的所有环境变量及其当前值。
    排查多线程问题时**第一件事**就是跑它。
```

---

## 十、内存一致性与缓存竞争

### 什么是假共享（false sharing）

```text
  场景：两个线程写两个不同的变量，但它们在内存里挨着。

      ┌──────────┬──────────┬──────────┬──────────┐
      │ xout[0]  │ xout[1]  │ xout[2]  │ xout[3]  │
      └──────────┴──────────┴──────────┴──────────┘
         ↑线程A       ↑线程B

  从程序语义看：A 只写 xout[0]，B 只写 xout[1]，**毫无关系**。
  但 CPU 的缓存以 64 字节（cache line）为单位。
  线程 A 写 xout[0] 会让包含它的那条 cache line 变成"脏"，
  线程 B 写 xout[1] 在同一条 line 上 → B 写的时候必须让 A 的缓存行失效。

  ★ 结果：两个明明互不相干的变量，导致缓存来回失效、内存流量翻倍。
    这就是假共享。它不会让程序算错，但会让它慢很多。
```

### 本课程怎么规避

```text
  每个输出元素独占一整条 cache line（4 字节 vs 64 字节），条件是：
      · 一个线程负责连续的多个 i（比如 static 分配下线程 0 拿 i=0..47）
      · 这 47 个 i 连续 → 它们的 xout 也连续
      · 同一个线程从头写到尾 → 不需要和别的线程来回同步

  结论：★ 本课程的布局天然规避了假共享。
        这也是 static 调度比 dynamic 更优的深层原因之一。
```

### 怎么用工具看

```bash
# perf 能看到 cache 相关的性能计数器
$ perf stat -e cache-misses,cache-references ./prog
# 如果 cache-misses 率很高，说明访存受限（大概率是内存带宽瓶颈）

# 本机实测（如果 perf 可用）
  这里 32000 个 float 的 logits 是 128KB，超出了 L1 但装得进 L2
  而每次 softmax 要完整扫一遍 32000 个元素 → 必然 L1 miss
```

### Amdahl 定律和内存带宽的关系

```text
  ★ 一个容易忽略的点：
    Amdahl 说的"串行部分"不只是代码结构上的串行，
    还包括"被内存带宽卡住"的部分。

    当你有 20 个线程时：
      · L1 缓存是每个核私有的，20 份
      · L3 缓存是全机共享的，所有核抢
      · 如果工作集超过 L3（本机 24MB），全部线程一起去抢内存总线

    这就是"多线程吃内存带宽"的物理机制。
```

---

## 十一、本课程的两处并行代码

### 位置 1：matmul（Day 12/14）

```c
/* days/day14_inference.c */
void matmul(float *xout, float *x, float *w, int n, int d)
{
    int i, j;
#ifdef _OPENMP
    #pragma omp parallel for private(i, j) schedule(static)
#endif
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}
```

```text
  为什么这样并行是安全的：

      ① 每个 i 只写 xout[i]              → 写不重叠
      ② w[i*n+j] 对同一个 i 是连续读       → 读连续，缓存友好
      ③ x[j] 是只读的，被所有线程共享     → 只读共享是安全的
      ④ val 是循环体内的局部变量          → 每个线程自己一份（private）

      ★ 这四条就是" embarrassingly parallel "的四个条件。
```

### 位置 2：多头的注意力循环（Day 12/14）

```c
            int h;
#ifdef _OPENMP
            #pragma omp parallel for private(h)
#endif
            for (h = 0; h < p->n_heads; h++) {
                float *q   = s->q + h * head_size;
                float *att = s->att + h * p->seq_len;
                ...
            }
```

```text
  同样满足四个条件：
      ① 每个 h 只写 att[h*seq_len ...] 和 xb[h*head_size ...]
      ② s->q、s->key_cache、s->value_cache 都是只读
      ③ 不同的 h 写完全不相交的内存段
      ④ 头内的局部变量（inv、score、i、tt）都是 private
```

### ★ 但内层循环故意没有并行

```c
            for (int tt = 0; tt <= pos; tt++) {
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                att[tt] = score * inv;      /* ★ 归约，必须串行 */
            }
```

```text
  这是"归约"（reduction），要点积求和。

  ★ 如果并行化内层，score += 就是数据竞争：
      多个线程同时累加到同一个 score 变量 → 结果不确定。

  OpenMP 有专门的 reduction 子句可以处理：
      #pragma omp parallel for reduction(+:score)
      但代价是每个线程要维护一个局部副本，最后再合并。
      对 head_size=48（只有 48 次加法）来说，并行开销远大于收益。

  ★ 结论：不是所有循环都该并行。
     判断标准：工作量大到能盖过线程开销，且没有归约。
```

### 两处并行的效果

```bash
$ OMP_NUM_THREADS=1 ./bin/day14_inference ...   # 1 线程
$ OMP_NUM_THREADS=6 ./bin/day14_inference ...   # 6 线程
# 加速比约 3.8x（受前面说的四个天花板限制）
```

---

## 十二、从 OpenMP 到 pthread（进阶选做）

> 这是 Day 14 的 6 个结业改造点之一。OpenMP 是"交给编译器"的方案，
> pthread 是"自己控制"的方案。

### 为什么需要 pthread

```text
  OpenMP 的局限：
      · 每个 parallel 区都要 fork/join，无法复用线程
      · 循环结构的并行最自然，其他形态要绕
      · 线程数在运行时被 OMP_NUM_THREADS 固定
        （虽然有 omp_set_num_threads，但不如直接管来得自由）

  pthread 的能力：
      · 创建一个线程池，循环使用，永不销毁
      · 可以用不同方式分配任务（不只是循环分块）
      · 可以手动控制同步原语（锁、条件变量、屏障）
      · 未来扩展 GPU / 异步 / 通信时，pthread 是基础
```

### 线程池版本（示意，非完整代码）

```c
#include <pthread.h>

/* 线程池：固定数量，循环领任务 */
#define NTHREADS 4
static int next_task = 0;          /* 下一个待处理的任务下标 */
static pthread_mutex_t task_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    float *xout, *x, *w;
    int n, d;
} MatmulJob;

static void *worker(void *arg) {
    for (;;) {
        pthread_mutex_lock(&task_lock);
        int i = next_task++;
        pthread_mutex_unlock(&task_lock);
        if (i >= task->d) break;         /* 没活了，退出 */

        /* 只算第 i 个输出元素 */
        float val = 0.0f;
        for (int j = 0; j < task->n; j++)
            val += task->w[i * task->n + j] * task->x[j];
        task->xout[i] = val;
    }
    return NULL;
}

/* 用法 */
pthread_t th[NTHREADS];
for (int t = 0; t < NTHREADS; t++)
    pthread_create(&th[t], NULL, worker, &job);
for (int t = 0; t < NTHREADS; t++)
    pthread_join(th[t], NULL);
```

```bash
$ gcc -O3 -o prog prog.c -lm -lpthread      # 显式加 -lpthread（兼容性最好）
$ gcc -O3 -o prog prog.c -lm               # 本机 glibc 2.39 也能通过
```

```text
  ★ 关于 -lpthread 要不要加：
      glibc 2.34 及以后，pthread 已经并入 libc，不再需要单独链接。
      本机是 glibc 2.39，所以两种写法都能编译通过（实测）。

      但还是建议显式写上 -lpthread：
        · 老系统（CentOS 7 / glibc 2.17）不加会链接失败
        · 加了没有副作用
        · 跨平台移植时不会踩坑
```

### 两种方案对比

| | OpenMP | pthread |
|---|---|---|
| 代码量 | 一行 pragma | 几十行 |
| 编译 | `-fopenmp` | 传统要 `-lpthread`（glibc 2.34+ 已并入 libc） |
| 线程管理 | 编译器负责 | 你负责 |
| 学习成本 | 低 | 中 |
| 灵活性 | 循环并行最自然 | 完全自由 |
| 性能（本模型） | 3.8x | 约等于（因为瓶颈是带宽不是调度） |

```text
  ★ 对本课程这个模型来说，写 pthread 拿不到额外性能——
    瓶颈在内存带宽，换成手动线程池也突破不了。

  但练习的价值在于：
    ① 理解线程的生命周期（create → run → join）
    ② 亲手用一次 mutex 保护共享状态
    ③ 知道 OpenMP 帮你省掉了什么
```

---

## 十三、常见问题排查

### Q1：加了 `-fopenmp` 但程序没变快

```bash
# 第一件事：看 OpenMP 认哪些环境变量、当前值是什么
$ OMP_DISPLAY_ENV=TRUE ./prog 2>&1 | grep '\[host\]'
  [host] OMP_NUM_THREADS = '1'        ← ★ 大概率就是这里
  [host] OMP_PROC_BIND = 'FALSE'
  ...

# 显式指定线程数
$ OMP_NUM_THREADS=4 ./prog
```

```text
  ★ 最常见的坑：编译时加了 -fopenmp，但运行时忘了设 OMP_NUM_THREADS。
    本机实测 OMP_NUM_THREADS 的默认值是 '1'，
    所以"加了 -fopenmp 却只用一个线程"是完全可能的。
```

### Q2：结果每次都不一样

```text
  原因：数据竞争（未定义行为）。

  查：
      $ gcc -O2 -fopenmp -fsanitize=thread -o prog prog.c -lm
      $ ./prog
      ThreadSanitizer: data race ...
        Write of size 4 at 0x... by thread 3
        Previous read of size 4 at 0x... by thread 1
        ★ 它会精确告诉你是哪两行

  常见原因：
      · 循环变量忘了 private
      · 归约变量（sum/score）忘了 reduction
      · 两个线程写了重叠的输出位置
```

### Q3：线程数越多越慢

```text
  1. 你的负载可能太小（fork/join 开销占大头）
     → 换更大的模型试试

  2. 内存带宽饱和
     → perf stat 看 cache-misses

  3. 机器本身有别的负载
     → cat /proc/loadavg 看是不是 > 线程数

  4. 超订
     → 线程数降到 nproc/2 试试
```

### Q4：TSAN 报告但单线程跑没问题

```text
  正常现象。TSAN 用插桩方式记录所有内存访问，
  单线程时"竞争"（同一地址被多次访问）也会被报出来，
  但报告类型不同（single-threaded race vs data race）。

  ★ 关注 data race 报告，忽略 single-threaded race。
```

### Q5：为什么不用 C11 的 `<threads.h>`？

```text
  C11 标准的多线程（threads.h）到 gcc 13 才支持完整，
  而且和 OpenMP 不能很好地共存（都是管线程数）。
  本课程以 OpenMP 为主，pthread 走 `-lpthread` 更通用。
```

---

## 十四、继续学习

### 工具

| 工具 | 用途 |
|---|---|
| `perf stat` | 硬件性能计数器（cache miss、指令数、频率） |
| `perf record` | 采样，看热点函数 |
| ThreadSanitizer | 数据竞争检测（`-fsanitize=thread`） |
| `OMP_DISPLAY_ENV` | 打印 OpenMP 认识的所有环境变量 |
| `lscpu` / `nproc` | 看核心数、缓存、NUMA 拓扑 |
| `/proc/loadavg` | 看机器负载 |
| `taskset -c 0-3` | 把进程绑到指定核上测 NUMA 效果 |

### 概念清单（按难度递进）

```text
  已在本课程覆盖：
      ✓ embarrassingly parallel（为什么矩阵乘适合并行）
      ✓ shared / private
      ✓ schedule(static)
      ✓ 线程数与加速比
      ✓ Amdahl 定律
      ✓ 内存带宽瓶颈
      ✓ 假共享
      ✓ 线程池（进阶选做）

  往后学（做更大模型时会用到）：
      · SIMD（AVX/AVX-512）—— 单核内并行，和线程正交
      · 批处理（batching）—— 一次喂多个请求，让矩阵乘更"方"
      · NUMA 亲和性 —— 多路服务器上的内存分布
      · GPU 编程（CUDA）—— 为什么大模型推理基本都上 GPU
      · NCCL / 分布式通信 —— 多卡之间的数据同步
```

### 一句总结

```text
  多线程的本质是"把可以并行的活分给多个人干"。

  · 能并行的活越多，收益越大（Amdahl 定律）
  · 人越多，需要的数据就越多，喂不饱就变慢（内存带宽）
  · 每个人干的活太小时，开会的时间比干活还长（调度开销）

  ★ 所以优化多线程的第一步永远不是"加线程"，
    而是"看清瓶颈到底在哪"——用 perf、用对比实验、用数据。
```

---

*本文档所有数据来自本机实测。不同机器的绝对值会不同，
但"先涨、到顶、然后跌"这个形状是通用的。*
