# Makefile 完全指南

> **定位说明**：Day 1 学"是什么"，本文档学"为什么和怎么做"。
> Day 1 的主讲义（`docs/第01天_代码怎么变成程序.md`）只讲 Make 的存在感 + 怎么用 `make dayNN`，
> 够你走完 14 天；本文档把 Make 的**所有机制**讲透，供你课后查阅，
> 以及 **Day 14 讲性能优化前回来复习**（`make perf` / `make threads` 全靠这里讲的机制才跑得起来）。
>
> 本文所有实测数据都在一台 **20 核 / aarch64 / gcc 13.3.0 / GNU Make 4.3** 的机器上跑出来，
> 输出是逐字粘贴的**真实终端内容**，不是示意。你的机器数字会不一样，**但数量级的结论必须一样**。

| 项目 | 内容 |
|---|---|
| 性质 | 选修 / 查阅型讲义，不是当天的主讲义 |
| 对象文件 | `Makefile`（523 行，本课程唯一构建入口） |
| 建议读法 | Day 1 当天只读 §一 §二 §三；其余作为参考；Day 14 前完整读一遍 |
| 配套 | 动手练习见 §十（5 题，含答案） |

---

## 一、先把两个东西分清：gcc 和 Make

### 1.1 它们根本不在一个层面

初学者最大的困惑是：「`gcc` 和 `make` 都是命令行工具，我到底在跟谁说话？」

答案是：**它们回答的是两个完全不同的问题。**

```text
  你敲下 make day06_neuron
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│  第一层：Make —— 「要不要编？编几个？带着什么参数编？」        │
│                                                              │
│    读 Makefile → 比时间戳 → 决定"要不要调 gcc"               │
│    这一次 make day06_neuron 里，Make 做了 3 件事：             │
│      1. 找到 bin/day06_neuron 这个目标                        │
│      2. 看看 days/day06_neuron.c 比它新还是旧                 │
│      3. 旧 → 打印"已是最新"就收工；新 → 把 recipe 那几行交给 shell│
└──────────────────────────────────────────────────────────────┘
        │
        │  recipe 里那一行原封不动地交给 shell：
        │
        ▼   gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter \
             -o bin/day06_neuron days/day06_neuron.c -lm
┌──────────────────────────────────────────────────────────────┐
│  第二层：gcc —— 「把 .c 变成机器码」                          │
│                                                              │
│    预处理 → 编译 → 汇编 → 链接（Day 1 上午已经讲透）           │
│    Make 完全不懂这一步，它只知道"这行命令跑成功了没有"           │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
  bin/day06_neuron  （一个能双击运行的 ELF 文件）
```

一句话记住：

```text
  gcc  是翻译官      ——  负责"译得对不对"
  Make 是他的调度员  ——  负责"该不该派人、派几个人、派去干什么"
```

> **答：**（随堂提问 1）为什么我装了 VS Code 的 C/C++ 插件，里面也有"构建"按钮，
> 还需要 Make 吗？
>
> 插件底层的"构建任务"九成就是调 `make`（或者调你写死的一条 gcc 命令）。
> Make 和编辑器是**上下层**：编辑器负责给你写代码、保存文件、跳转定义；
> Make 负责在命令行里可靠地重复同一套构建动作。
> 你在课程里用 Make，是因为**你能在任何一台机器上、任何一个终端里敲出完全一样的构建动作**，
> 而这正是"这门课可以被别人完整复现"的前提。

### 1.2 为什么两者都需要：Day 7 / Day 14 的实测痛点

课程里有两处**必须**编出多个变体做对比的实验。它们手敲出来是这样的：

**Day 7 · 验证 `-O0` 与 `-fopenmp` 的差距**（学员要亲手敲这两条）：

```bash
gcc -O3 -std=c11 -fopenmp -o day07 days/day07_layer_matrix.c -lm
OMP_NUM_THREADS=4 ./day07

gcc -O0 -std=c11 -o day07_o0 days/day07_layer_matrix.c -lm
./day07_o0
```

**Day 14 · 编译优化等级性能矩阵**（手敲就是 4 条几乎一样的命令）：

```bash
gcc -O2   -std=c11 -o bench      days/day14_inference.c -lm
gcc -O0   -std=c11 -o bench_O0   days/day14_inference.c -lm
gcc -O3   -std=c11 -o bench_O3   days/day14_inference.c -lm
gcc -Ofast -std=c11 -o bench_Ofast days/day14_inference.c -lm
./bench_O0 ; ./bench ; ./bench_O3 ; ./bench_Ofast
```

**8 条命令，4 个不同的输出文件名，4 条不同的运行命令。** 下面是这台机器上真实翻的车：

```text
=== 忘了 -lm（8 次里至少错 1 次）===
$ gcc -O2 -std=c11 -o /tmp/bench_Ofast_nolm days/day14_inference.c
/usr/bin/ld: /tmp/ccBBDVxv.o: in function `dbg_vec':
day14_inference.c:(.text+0xcf0): undefined reference to `sqrtf'
/usr/bin/ld: /tmp/ccBBDVxv.o: in function `rmsnorm':
day14_inference.c:(.text+0x10f0): undefined reference to `sqrtf'

=== 手抖打错文件名（4 个变体里打错 1 个，整个对比作废）===
$ gcc -O3 -std=c11 -o /tmp/b days/day14_inferrence.c -lm
cc1: fatal error: days/day14_inferrence.c: 没有那个文件或目录
compilation terminated.
```

> ★ **更隐蔽的一种翻车**：你手敲 `gcc -O0 ... -o bench_O0`，忘了删掉上次跑的 `./bench`。
> 于是你以为自己在测 `-O0`，其实跑的是上次的 `-O2` 二进制。
> **你以为你在做实验，其实你在读自己的记忆。** Make 消灭的就是这种错误。

对比一下交给 Make 之后：

```text
  手敲（8 条命令，8 个出错点）
  ────────────────────────────────────────────────────────────
    敲 4 次编译  ×  { 忘了 -lm / 打错文件名 / 忘了改输出名
                      / 忘了改运行的是哪个二进制 }
    敲 4 次运行  ×  { 跑错了二进制 }
    共 8 个可能出错的独立位置
    错了不报错，只是安静地给你一个错误结论 ← 最可怕
        │
        │  Make 接管
        ▼
  make perf（1 条命令，0 个出错点）
  ────────────────────────────────────────────────────────────
    for lv in O0 O1 O2 O3 Ofast; do
        gcc -$$lv ... -o bin/perf_$$lv ...   ← 编译：名字自动带等级
        ./bin/perf_$$lv ...                  ← 运行：必定是对应那个
    done
    编译与运行**不可能**对不上
    等级列表只写一遍，加一个等级改一行
```

所以课程的结论是：**Make 的价值不在于"少敲几个字"，而在于"让一整套动作成为一个不可分割的整体"。**

---

## 二、最小可用的 Makefile（15 行就够）

### 2.1 先看一个真的能跑的

在 `/tmp/mini2/` 下建两个文件（`hello.c` 一行不差，`Makefile` 里 **Tab 用 `cat -A` 可以验证**）：

```bash
mkdir -p /tmp/mini2 && cd /tmp/mini2
printf '#include <stdio.h>\nint main(void){printf("hello, make!\\n");return 0;}\n' > hello.c
```

`Makefile`（16 行，**第 8~11 行开头都是 Tab**）：

```makefile
# hello.c  ->  hello  的最小构建
CC      = gcc          # 谁来编译（换成 clang 就换编译器）
CFLAGS  = -Wall        # 编译选项
TARGET  = hello        # 目标文件名
SOURCE  = hello.c      # 源文件名

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE)
	@echo ">>> 编好了，跑一下"
	./$(TARGET)

.PHONY: clean
clean:
	rm -f $(TARGET)
```

实测（真实输出，注意变量被展开成什么样）：

```text
$ make
gcc           -Wall         -o hello         hello.c
>>> 编好了，跑一下
./hello
hello, make!

$ make
make: “hello”已是最新。

$ make clean && make
rm -f hello
gcc           -Wall         -o hello         hello.c
>>> 编好了，跑一下
./hello
hello, make!
```

### 2.2 逐行讲解

| 行 | 内容 | 作用 |
|---|---|---|
| 1 | `# hello.c -> hello` | `#` 开头是注释，Make 自己也会用（`.PHONY`、变量赋值） |
| 2 | `CC = gcc` | 定义变量 `CC` 叫 `gcc` |
| 3 | `CFLAGS = -Wall` | 定义变量 `CFLAGS` 叫 `-Wall` |
| 4 | `TARGET = hello` | **目标**的名字 |
| 5 | `SOURCE = hello.c` | **依赖**的名字 |
| 6 | （空行） | 空行无意义，只是为了好看 |
| 7 | `$(TARGET): $(SOURCE)` | ★ 规则头：`目标: 依赖` |
| 8 | `⇥$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE)` | ★ recipe 第 1 行（编译） |
| 9 | `⇥@echo ">>> 编好了"` | recipe 第 2 行；`@` = 不回显这一行 |
| 10 | `⇥./$(TARGET)` | recipe 第 3 行（运行） |
| 11 | （空行） | ← **空行也是必要的**：它把 recipe 和后面的规则隔开 |
| 12 | `.PHONY: clean` | 声明 `clean` 是"假目标"（§六 详讲） |
| 13 | `clean:` | 第 2 个规则头 |
| 14 | `⇥rm -f $(TARGET)` | recipe |
| 15 | `$(TARGET)` | 结束时建议留一个换行，某些编辑器会自动补 |

### 2.3 ★★ 规则的形状：永远是这三行

```text
        目标(target)  :  依赖(prerequisite)     ← 冒号左边要有东西
                          ⇥命令1                  ← 冒号右边的东西
                          ⇥命令2                 ← 每一条 recipe 都以 Tab 开头
                          ⇥命令3
        ─────────────────────────────────────────
        规则的形状永远是这三行。多一条依赖？还是这三行。
```

对照本课程的真实规则（`Makefile:134-138`）：

```makefile
$(BIN)/%: days/%.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)
	@echo ""
	@echo ">>> 已编译 $@ ，开始运行 <<<"
	@./$@
```

```text
  目标     $(BIN)/%            ← 待生成的模式
  依赖     days/%.c | $(BIN)    ← 两个依赖，中间用 | 分开
  命令     $(CC) ...            ← 一行 gcc
```

### 2.4 ★★ 缩进必须是 Tab，不是空格

**这是全课程最高频的 Make 错误，没有之一。**

Make 用**行首第一个字符是不是 Tab** 来判断"这一行是命令还是别的什么"。
8 个空格不是 Tab，于是 Make 觉得你在写一个叫 `echo` 的新目标，然后报：

```text
$ cd /tmp/tabdemo && printf 'hello:\n    echo "hello world"\n' > Makefile
$ cat -A Makefile
hello:$
    echo "hello world"$          ← 这里是 4 个空格（没有 ^I）
$ make
Makefile:2: *** 缺失分隔符。 停止。
exit=2
```

```text
  报错长这样：
  ─────────────────────────────────────────────
    Makefile:2: *** 缺失分隔符。 停止。
                  ↑
           "separator" 就是 recipe 前面那个 Tab
           Make 找不到分隔符 → 不知道这行是想执行什么命令
           → 整个 Makefile 直接解析失败，一个目标都不认
  ─────────────────────────────────────────────

  它和 gcc 报错完全不同：
    gcc  : 报错在**具体那行**，别的部分还能编
    make : 报错在**解析阶段**，整个文件作废
```

**怎么保证自己写的是 Tab**（三种可靠办法，任选其一）：

```text
  ① 编辑器里直接配置（本课程推荐 VS Code）：
     "editor.insertSpaces": false          ← 全局关掉自动空格
     然后在 settings.json 里再加：
     "[makefile]": { "editor.insertSpaces": false }
     打开 Makefile 时 VS Code 会显示缩进参考线：
     │	→
     ↑ 这里就该是一个 Tab

  ② 写完用命令验证（最保险，30 秒做完）：
     $ cat -A Makefile | sed -n '8,11p'
     ^I$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE)$
     ^I@echo ">>> 编好了，跑一下"$
     ^I./$(TARGET)$
     $
     有 ^I 就是 Tab，没有 ^I 就一定是空格 → 回编辑器改

  ③ 在终端里按 Ctrl+V 再按 Tab 敲 Tab
     （不要按 4 次空格"模拟"Tab）
```

> **答：**（随堂提问 2）那我干脆全部用空格行不行，反正 Python 也能用空格缩进？
>
> 不行，而且原因不是"Make 歧视空格"。Make 之所以能用 Tab 而不是空格做分隔符，
> 是因为它要兼容 **1980 年代只有 8 种终端、没有 Tab 键**的环境 ——
> Tab 是唯一一个"在任何终端里都能敲出来且有确定含义"的字符。
> 换句话说，Tab 是 Make 的**历史包袱**，但这个包袱已经写进 GNU Make 40 年了，改不掉。
> 你唯一要做的就是：**在 Makefile 里把编辑器设成不插空格**。

---

## 三、Make 的核心机制一：时间戳判断

### 3.1 这是 Make 最像人的地方

前面说过，Make 是"调度员"。调度员凭什么决定"要不要派人"？它只做一件事：**比时间。**

```text
  make 拿到一张"任务单"：

     目标：    bin/day06_neuron
     依赖：    days/day06_neuron.c
     recipe：  gcc ... -o bin/day06_neuron days/day06_neuron.c -lm

  然后它去查这两个文件的最后修改时间（mtime）：

     days/day06_neuron.c   的 mtime     ────────┐
     bin/day06_neuron      的 mtime     ────┐   │
                                              │   │
     判断流程：
                                              │   │
        ┌─────────────────────────────────────┴───┴───────────┐
        │  依赖的 mtime  >  目标的 mtime  ?                    │
        └───┬─────────────────────────────────────┬───────────┘
            是 │                                    否 │
               ▼                                     ▼
     ┌─────────────────────┐            ┌──────────────────────────┐
     │ 跑 recipe 重新生成目标 │            │ 什么都不做                │
     │ 重新生成后，目标 mtime │            │ 打印 make: "xxx" 已是最新。│
     │ 变成最新的             │            │ 这就是 make 第二次瞬间结束  │
     └─────────────────────┘            └──────────────────────────┘
```

更精确的完整流程（Make 实际做的事）：

```text
   make bin/day06_neuron
          │
          ├─ 目标文件 bin/day06_neuron 存在吗？
          │     ├─ 不存在  ──────────────────────► 必须重做
          │     └─ 存在
          │
          ├─ 依赖 days/day06_neuron.c 比它新吗？
          │     ├─ 新     ──────────────────────► 必须重做
          │     └─ 不新（一样新也算不新）
          │
          ├─ 还有别的依赖吗？（本课程还有 | bin）
          │     └─ 有 → 递归地把每个依赖也检查一遍
          │
          ▼
    必须重做？ ── 是 ──► 逐行执行 recipe（每行开一个 shell）
             └─ 否 ──► 打印 `make: "目标" 已是最新。`
```

### 3.2 实测：`make demo_touch`

这个目标就是专门做给你看的。先 `make clean`，然后：

```bash
make clean
make demo_touch
```

真实输出：

```text
============================================================
 Make 的时间戳判断：改了才重编，没改就跳过
============================================================

--- 第 1 次 make（首次编译，一定会执行）---
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm

--- 第 2 次 make（源文件没变，make 直接跳过）---
make[1]: “bin/day06_neuron”已是最新。

--- 现在把 .c 的修改时间推到最新，再 make ---
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm

★ 看清楚：只有第 1 次和第 3 次真的编译了。
  这就是为什么 'make all' 第二次跑是瞬间完成的。
```

> ★ 顺带说明：`demo_touch` 内部调的是 `$(MAKE) $(BIN)/day06_neuron`，
> 走的是 `Makefile:134` 那条模式规则，所以中间会出现
> `>>> 已编译 … 开始运行 <<<` 和 Day 6 的程序输出 —— 这是**课程主流程**，
> 用来演示"改了才重编、没改就跳过"的对比效果正合适。

**三次调用，三种结果，一个 gcc 命令都没多敲。**

★ 那句 `make all 第二次跑是瞬间完成的` 现在是**真的**，但它有个前提，
而这个前提恰恰是最容易讲漏的一环 —— **时间戳机制只在"独立目标"上生效**：

```text
  make all
     │
     └─► make build                    （Makefile:410-412 的别名转发）
             │
             └─► build: bin/.build_day01_compile … （共 14 个 stamp，Makefile:418）
                     │
                     ├─► 查 bin/.build_day01_compile 的 mtime vs days/day01_compile.c
                     │      ↓ 一样新 → 跳过，一个 gcc 都不执行
                     └─► 这 14 次比较是在【解析阶段】同时做完的（§5.5）
                            ↓
                       结果：第二次 make all ≈ 0.00 ~ 0.01 秒

  ★ 为什么依赖的是 bin/.build_* 而不是 bin/day01_compile？
    因为 stamp 目标才是"只编译"的那条路径，详见 §8.9 的 stamp 机制图。
```

如果 `all` 不是 14 个独立目标，而是"一个目标 + 一条 recipe 里写个 for 循环"，
Make 眼里就只有 1 个目标，它**根本没有机会**做这 14 次时间戳比较。
本课程把这个错误写法保留成 `make all2` 就是为了现场对照，详见 §8.9。

### 3.3 为什么这件事很重要

```text
  没有 Make 的时候：
    你改了 days/day06_neuron.c 的**第 3 行注释**
    → 手动 gcc 一次    → 跑一次
    → 你又改了第 40 行  → 手动 gcc 一次  → 跑一次
    → 你又改了第 200 行 → 手动 gcc 一次  → 跑一次
    → 第 40 次改动     → 你忘了 gcc，直接 ./bin/day06_neuron
    → 跑的是**半小时前**的旧程序
    → 你盯着屏幕上不消失的 bug 调了 40 分钟

  有 Make 的时候：
    你改完 .c，Ctrl+S，然后敲 make day06_neuron
    → Make 看了一眼时间：.c 比二进制新
    → 重编（要跑就再敲 ./bin/day06_neuron）
    → 不可能跑旧程序

  ★ Make 不是帮你"省敲命令"，它是帮你"消除一个能骗你 40 分钟的错误类别"。
```

实测这个速度（`make clean` 之后）：

```bash
$ make clean
$ time make all      # 串行编 14 个文件（all → build，14 个独立目标）
gcc -O2 ... -o bin/day01_compile days/day01_compile.c -lm
gcc -O2 ... -o bin/day02_batch    days/day02_batch.c    -lm
...
gcc -O2 ... -o bin/day14_inference days/day14_inference.c -lm

全部 14 天代码编译完成，位于 bin/
```

```text
  串行总耗时: 3.38 秒      （14 个文件从零编译）

$ time make all      # 什么文件都没改，再来一次

全部 14 天代码编译完成，位于 bin/
                              ← ★ 一行 gcc 都没有，14 次时间戳比较全部命中

  第二次总耗时: 0.00 秒    ← 时间戳判断全部命中，0 个 gcc 被执行

  ★ 3.38 秒 → 0.00 秒。这就是 Make 在本课程里最重要的一个数字。
```

多次连续实测（每次 `make clean` 后重新全编，两轮各测一次）：

```text
  串行 build ：3.38 / 3.42 s      ← 本文档统一用这组值
  第二次 build：0.00 / 0.01 s
  -j8  build ：0.69 / 0.68 s
  → 串行区间 3.3 ~ 3.5 秒、-j8 区间 0.6 ~ 0.8 秒，±5% 抖动属正常

  ★ 计时说明：`make -n` 拦不住的时间戳比较，以及 `all: build` 别名转发
    都会算进 real 时间里，所以本文记的是 `time make` 的 real 值（向上取到 0.01 秒）。
```

```text
  ★ 为什么第二次只要 0.00 ~ 0.01 秒？
    因为 build 有 14 个**独立目标**（Makefile:418 的 build: $(STAMPS)，
    展开后是 14 个 bin/.build_dayNN_xxx），
    Make 在解析阶段对每一个都比一次 mtime，全部判定"不用做"，于是直接跳到收尾。

    ★ 换成 make all2 就完全不一样 —— 它只有一条 recipe：
        $ make clean && time make all2      3.37 秒   ← 14 个都编
        $ time make all2                    3.42 秒   ← 还是 14 个都编！
      ★ all2 不吃时间戳。差别见 §8.9。
```

### 3.4 常见误解一：「我改了代码为什么没生效」

这是新手问得最多的问题，答案永远是同一个：**你改的文件和 Make 在看的文件不是同一个。**

```text
  症状：明明改了 days/day06_neuron.c，make day06_neuron 却说"无需做任何事"

  真相：make 比较的是 mtime（最后修改时间），不是文件内容哈希。
        如果 days/day06_neuron.c 的 mtime 比 bin/day06_neuron 旧
        → make 认为"源文件没变" → 跳过 → 你的改动根本没进去

  三个真实原因，从最常见到最少见：

  ① ★ 你编译的是另一个文件
       典型现场：你在 days/day06_neuron.c 里改了一整天，
       却在另一个目录下有一份旧的 day06_neuron.c，
       而 Makefile 的规则是 $(BIN)/%: days/%.c，
       它只看 days/ 目录下那一份。
       验证：$ grep -n "days/%.c" Makefile      ← 看清楚它到底吃哪个文件
             $ ls -l --time-style=full-iso days/day06_neuron.c bin/day06_neuron

  ② ★ 磁盘时间 / 文件同步
       虚拟机挂载、网盘同步、编辑器"保存失败但界面显示了改动"，
       都会导致 mtime 没跟着变。
       验证：$ touch days/day06_neuron.c && make day06_neuron
             （touch 把 mtime 推到当前时间，Make 就一定会重做）

  ③ ★ 你以为改了，其实改的是被 #include 进去的另一个文件
       本课程 14 个 .c 都是自包含单文件（风格规范里的硬要求），
       所以这条在课程内不会发生。
       但你自己写工程时一定会碰到 —— 这正是 §十一 要讲的 -MMD -MP。
```

> **答：**（随堂提问 3）那我每次都 `touch days/day06_neuron.c` 行不行？
>
> 行，但那是**放弃 Make 的时间戳机制**，等于自己手写了一个更笨的 Make。
> 正确姿势是先把 mtime 打出来看：`make why` 这个目标就是为了这件事存在的。
>
> 顺带一个必须知道的连带效果（实测）：
>
> ```bash
> $ printf '1.75 65\n85\n42\n' | make CFLAGS="-O0 -g -std=c11 -Wall" day01_compile
> gcc -O0 -g -std=c11 -Wall -o bin/day01_compile days/day01_compile.c -lm
> $ make day01_compile
> make: 对“day01_compile”无需做任何事。
> ```
>
> 你把 `CFLAGS` 换成了 `-O0 -g`，**Make 不会重编** ——
> 因为时间戳逻辑只比文件时间，**完全不知道编译选项变了**。
> 改编译选项后的正确做法是 `make clean`，或者 `touch` 一下源文件。
> 这条在 §九 的坑 5 里还会再出现一次。

### 3.5 常见误解二：「`make dayNN` 不是每次都跑程序吗」

**要看是"编译"这一步有没有被跳过。** 本课程 Makefile 的真实行为是这样的：

```bash
$ make clean
$ make day01_compile < /dev/null   # 第 1 次：bin/ 里没有 → 编译 + 运行
$ make day01_compile < /dev/null   # 第 2 次：.c 没变 → 什么都不做
make: 对“day01_compile”无需做任何事。
```

```text
  为什么？因为 day01_compile 本身没有 recipe，它只是转发：

      .PHONY: $(DAYS)
      $(DAYS): %: $(BIN)/%          ← "我什么也不干，但我依赖 bin/%"

      $(BIN)/%: days/%.c | $(BIN)   ← ★ 课程主流程：编译 + 运行（Makefile:134-138）
          $(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)
          @echo ">>> 已编译 $@ ，开始运行 <<<"
          @./$@                    ← ★ 最后这一行就是"顺便跑一下"

      所以：只要 bin/day01_compile 比 .c 新，
            整条链就都是"已完成"，一个字都不会打印。

  ★ 也就是说，"make dayNN 每次都跑程序"是**有条件的**：
    条件是"make 判断需要重新编译"。
    没改代码时 make 连 recipe 都不进，程序自然也就没跑。
    这是时间戳机制在起作用，不是 bug（§3.1）。

  ★ 实测自检（★ 这是本课程最该记住的一条 grep）：
      $ make clean && make day01_compile < /dev/null | grep -c 今日三问
      1                    ← ★ 1 = 编译并运行，课程主流程完好

      $ make clean && make all 2>&1 | grep -c '^\./bin'
      0                    ← ★ build 路径里一次程序都没跑

    这两条命令是 §8.1.1 三次踩坑的"体检指标"，每次改 Makefile 都该跑一遍。
```

---

## 四、Make 的核心机制二：变量

### 4.1 本课程用到的四个变量

`Makefile:42-52`：

```makefile
CC      = gcc
CFLAGS  = -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter
LDFLAGS = -lm
BIN     = bin

# OpenMP 多线程版用的编译选项（Day 12/14 讲）
OMPFLAGS = -O3 -std=c11 -fopenmp -march=native

# 课程自带的模型与分词器（Day 14 讲 mmap 和 BPE 时要用）
MODEL = data/stories15M.bin
TOK   = data/tokenizer.bin
```

| 变量 | 值 | 干什么 | 谁在用 |
|---|---|---|---|
| `CC` | `gcc` | 编译器是谁 | 每一处编译 |
| `CFLAGS` | `-O2 -std=c11 -Wall -Wextra -Wno-unused-parameter` | 编译期选项 | `$(BIN)/%`、stamp 规则（`$(STAMPS)`）、`all2`、`$(BIN)/day14_inference_build` |
| `LDFLAGS` | `-lm` | **链接**期选项（数学库） | 同上，**永远放最后** |
| `BIN` | `bin` | 输出目录名 | 目标名、依赖、清理命令 |
| `OMPFLAGS` | `-O3 -std=c11 -fopenmp -march=native` | 多线程版的编译选项 | `$(BIN)/day14_inference_omp_build` |
| `MODEL` | `data/stories15M.bin` | 58MB 权重文件 | `run` / `story` / `chat` / `perf` / `threads` |
| `TOK` | `data/tokenizer.bin` | 32000 条词表的分词器 | 同上 |
| `DAYS` | 14 个目标名（换行续写） | 一天一行 | `.PHONY`、`$(DAYS): %:`、`runday`、`all2` |
| `STAMPS` | `$(addprefix $(BIN)/.build_,$(DAYS))` = 14 个 **stamp 标记文件** | ★ "只编译"这条路径的全部依赖 | `build`、`$(STAMPS): $(BIN)/.build_%:` |
| `DAYS_BIN` | `$(addprefix $(BIN)/,$(DAYS))` = 14 个**可执行文件路径** | 可执行文件清单（本课程保留作对照讲解） | 讲义示例（§8.9） |

★ `DAYS` 和 `STAMPS` 这个区别是本课程最容易翻车的一处，单独讲：

```makefile
DAYS      = day01_compile day02_batch … day14_inference      # 14 个"动作"目标
STAMPS    = $(addprefix $(BIN)/.build_,$(DAYS))              # bin/.build_day01_compile …
DAYS_BIN  = $(addprefix $(BIN)/,$(DAYS))                     # bin/day01_compile …
```

```text
  DAYS      → make 找的是 Makefile:129 的 $(DAYS): %: $(BIN)/%
               再落到 Makefile:134 的模式规则 $(BIN)/%，
               那条规则最后会 @./$@      →  ★ 编译完【顺手把程序跑一遍】
               → 依赖它 = "编译并运行"

  STAMPS    → make 找的是 Makefile:468 的静态模式规则
               recipe 是 gcc + @touch $@  →  ★ 只编译，什么都不跑
               → 依赖它 = "只编译"

  DAYS_BIN  → 名字上像"可执行文件"，但那条模式规则最后一行是 @./$@
               ★ 所以依赖它【同样会运行】，这一点很多人想当然搞反
               → 本课程不用它做批量目标，保留它只为课堂上对照说明
```

所以 `build: $(STAMPS)`、`runday: $(DAYS)` ——
**同样 14 份源码，一个只编译、一个连跑。** 写反了会一次性运行全部 14 个程序
（Day 12 要读 59MB 模型文件、Day 14 会打印几百行，还有的在等 stdin 输入）。
完整演示见 §8.9，坑的清单见 §9.8。

★ 而 `STAMPS` 这个变量必须写在**文件上部**（`Makefile:62`，紧挨 `DAYS_BIN`），
引用它的 `build: $(STAMPS)` 在 `Makefile:418`。顺序反了 `build` 会什么都不编译 ——
这是本课程踩过的第三个坑，完整机制见 §8.1.3。

★ 特别注意 `CFLAGS` 和 `LDFLAGS` 的分工，这也是 Day 1 强调过的那条：

```text
  CFLAGS   →  编译阶段（-O2 -Wall -std=c11 ...）
  LDFLAGS  →  链接阶段（-lm）

  -lm 为什么必须在 -o 输出名 和 源文件 之后？
     链接器从左到右处理：看到 -lm 时还不知道谁需要 sqrtf → 丢弃。
  所以写法是固定的：   $(CC) $(CFLAGS) -o 输出 源文件 $(LDFLAGS)
                              ↑            ↑           ↑
                        编译选项      目标和依赖   库放最后
```

### 4.2 三种赋值写法

```text
  写法           语义                          本课程用了哪几个
  ────────────────────────────────────────────────────────────
  VAR = 值       立即赋值，展开成字面量          CC CFLAGS LDFLAGS BIN
                                                          OMPFLAGS MODEL TOK DAYS

  VAR := 值      立即赋值并展开（递归 vs 简单）   （本课程没用，但你该知道）
                 =  里可以引用别的变量，展开时才替换
                 := 里引用的变量当场就算出来

  VAR ?= 值      「如果还没有定义，才赋值」       （本课程没用，但很常用）
                 典型用途：给用户一个可覆盖的默认值
                     MODE ?= debug
                     CC   ?= gcc

  VAR += 值      在原值后面追加（自带一个空格）    （本课程没用）
                 FLAGS  = -O2
                 FLAGS += -Wall        →  -O2 -Wall
                 （常用于"默认选项 + 可选追加"）

  VAR != shell命令   解析阶段就跑一次 shell，捕获输出
  VAR := $(shell ...)  同上，作用几乎一样
```

`?=` 和 `+=` 在真实工程里长这样（**不是本课程 Makefile 的内容，是给你 Day 14 之后改造用的**）：

```makefile
MODE    ?= debug
CFLAGS  = -std=c11 -Wall
ifeq ($(MODE),debug)
CFLAGS += -O0 -g
else
CFLAGS += -O2 -march=native
endif

# 用法：make MODE=release  → 自动走 -O2 分支
```

> ★★ **本文档最重要的一条变量纪律（§8.1.3 有完整实测）**：
>
> **变量必须在被引用之前定义。** Make 在**解析阶段**就把 `目标: $(VAR)` 里的
> `$(VAR)` 展开掉了；等你读到第 469 行的 `STAMPS = ...` 时，第 414 行的
> `build: $(STAMPS)` 早就变成了 `build:`（空依赖列表）。
>
> ```makefile
>   ✗ 错误顺序
>     build: $(STAMPS)                       ← 第 414 行：STAMPS 还不存在 → 展开成空
>     ...
>     STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))    ← 第 469 行：太晚了
>
>   ✓ 正确顺序（★ 所有变量集中放在文件上部，本课程就是这么组织的）
>     DAYS   = day01_compile …
>     STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))
>     DAYS_BIN = $(addprefix $(BIN)/,$(DAYS))
>     ...（隔 300 多行）
>     build: $(STAMPS)                       ← 这时候展开才有内容
> ```
>
> 记住一句话：**"定义在上部，引用在下面"是 Makefile 的第一纪律。**
> 这和 C 里"先声明后使用"是同一件事，只是 Make 不会给你任何报错。

### 4.3 引用与两种 `$`

```text
  引用变量：$(VAR) 或 ${VAR} —— 两种都合法，本课程统一用圆括号
            （Makefile 里 `$(BIN)/%` = `bin/%`）

  ★★★ 注意 `$` 有两副面孔，这是全课程第二高频的坑（第一是 Tab）：

  Make 的 $   ：$(VAR)  $@  $<  $^  $$   ← 本节讲的就是它
  shell 的 $  ：$1  $(nproc) ${HOME}         ← §九 详讲

  一句话分界：Make 先把自己的 $ 处理掉，剩下的文本原样丢给 shell。
```

### 4.4 为什么工程上一定要把编译选项抽成变量

```text
  不抽变量（Day 1 讲义里的那条"全程只用这一条命令"）：
  ────────────────────────────────────────────────
    gcc -O2 -std=c11 -Wall -o day06 days/day06_neuron.c -lm
    gcc -O2 -std=c11 -Wall -o day07 days/day07_layer_matrix.c -lm
    gcc -O2 -std=c11 -Wall -o day08 days/day08_load_weights.c -lm
    ... 14 处
    某天你想加 -fstack-protector：14 处都要改，改漏 1 处 = 安全回退

  抽成变量：
  ────────────────────────────────────────────────
    CFLAGS = -O2 -std=c11 -Wall
    ...
    $(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)     ← 只有一个地方真正写了选项
    改一处，全生效；而且"选项到底有哪些"有唯一答案

  ★ 更深一层：变量还能让"临时改一个试一下"成为一条命令：
      $ make CFLAGS="-O0 -g"          ← 临时换编译选项，不动 Makefile
      $ make CC=clang                 ← 临时换编译器，不动 Makefile
```

实测（**这两条真的能跑**，`clang` 本机已装）：

```bash
$ make -n CC=clang day01_compile
mkdir -p bin
clang -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day01_compile days/day01_compile.c -lm

$ make -n CFLAGS="-O0 -g" day01_compile
mkdir -p bin
gcc -O0 -g -o bin/day01_compile days/day01_compile.c -lm
```

**注意第二条**：命令行上的 `CFLAGS=` 是**整体替换**，不是追加 ——
`-Wall -Wextra -Wno-unused-parameter` 全没了，只剩你写的 `-O0 -g`。
这是 `-n` 里就能看出来的，但**只有真跑一次才会发现**，所以养成"改选项前先 `make -n`"的习惯。

---

## 五、Make 的核心机制三：依赖与规则解析

这一节讲本课程 `Makefile` 里最值得学的三行（`Makefile:129-138`）。

### 5.1 三层规则

```text
  层 1：.PHONY: $(DAYS)        声明 14 个"假目标"
  层 2：$(DAYS): %: $(BIN)/%    静态模式规则：把名字套模板
  层 3：$(BIN)/%: days/%.c | $(BIN)   模式规则：真正编 + 跑

  展开过程（Makefile:114-127 的注释就是这个意思）：

     目标名 day01_compile
        │
        │ 层 2 的静态模式规则：把 "day01_compile" 套进 $(BIN)/%
        ▼
     依赖变成 bin/day01_compile
        │
        │ 层 3 的模式规则：把 "day01_compile" 套进 bin/%  →  套进 days/%.c
        ▼
     依赖变成 days/day06_neuron.c
        │
        │ 模式匹配：目标 bin/day06_neuron 的主干（stem）是 "day06_neuron"
        │ 把主干同时填进 目标模板 bin/%  和  依赖模板 days/%.c
        ▼
     目标 bin/day06_neuron  ← 依赖 days/day06_neuron.c ← 还有顺序依赖 bin
```

★ 这一节讲的是 `make dayNN` 那条路径。`make build` 走的是**另一条**
（层 2 + 一条静态模式规则 stamp 规则），两条路径的完整对照见 §8.9 的 ASCII 图，
两种模式规则的语法区别见 §8.1.2。

### 5.2 依赖图（Make 实际看到的东西）

```text
  你敲： make day06_neuron

  Make 解析出的依赖树（★ 这就是 Make 眼里整个项目的形状）：

   day06_neuron                 (.PHONY，不存在于磁盘)
        │
        └──────────────┐
                       ▼
            bin/day06_neuron          ★ 真文件，mtime 可比
                 │
                 ├─────────────┐
                 ▼             ▼
     days/day06_neuron.c     bin            ★ 两个依赖
     （真文件，mtime 可比）  （真文件，mtime 可比）
                                 │
                                 ▼
                             （无依赖，目录已存在 → 什么都不做）
                             （不存在  → 跑 mkdir -p bin）

  Make 的判断：
     bin 存在吗？   不存在 → 先 mkdir
     .c 比 .exe 新？  是   → 跑 recipe
```

实测（`make why` 的输出，它就是打印这个图）：

```text
============================================================
 Make 依赖关系：它是怎么知道谁该重编的？
============================================================

看这条规则：

    bin/%: days/%.c | bin
     $@        $<          $|
      |          |            |
      |          |            +-- 顺序依赖：先 mkdir -p bin
      |          +--------------- 依赖：先有 days/xxx.c
      +-------------------------- 目标：要生成 bin/xxx

三个自动变量（在规则里才展开）：
    $@  = 目标名    $<  = 第一个依赖    $^  = 所有依赖
  ↑ 上面的 $@ 是想让你看的字面量；
    真正执行规则时，make 会把它换成 bin/day06_neuron。
    这就是转义：想让 make 不展开某个美元符号，就把它写两遍。

--- make 实际会执行的命令（--dry-run 只打印不执行）---
  mkdir -p bin
  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm

--- 文件时间戳（make 就是比这两个）---
  源文件   2026-10-01 21:21:56.662633305 +0800
  可执行   2026-10-01 21:22:01.969725639 +0800
```

（`bin/` 被 `make clean` 掉之后再跑 `make why`，最后两行会变成：

```text
  源文件   2026-10-01 21:21:56.662633305 +0800
  可执行   （还没编译过，make 会执行规则）
```
）

### 5.3 普通依赖 vs 顺序依赖（`|`）

```text
  普通依赖（空格分隔）           顺序依赖（| 分隔）
  days/%.c                      days/%.c  |  bin
       │                              │         │
       ▼                              ▼         ▼
  参与时间戳比较，             只保证**先后顺序**，
  而且是"更新"依赖：           不参与 mtime 比较。
  如果你能用一个命令生成它，     用它来表达"必须先准备、
  就不会再去比时间               但它本身不是构建产物"

  为什么 bin 要用 | 而不是空格？

      如果写成  bin/%: days/%.c bin
      → Make 会比较 bin 和 bin/day06_neuron 的 mtime
      → 目录 bin 的 mtime 是"里面最后一个文件被创建/删除的时间"
      → 你刚在 bin/ 里放过任何东西，bin 的 mtime 就比目标新
      → Make 判定"源文件旧了" → 无意义地重编
      → 更糟：某些文件系统上目录的 mtime 语义还不一样

  写成 | 之后：只要 bin 存在就直接放行，不管它多旧。
  这是 GNU Make 3.82（2008）引入的语法，老版本 make 不认。
```

实测（`make -n` 就能看出 `mkdir -p bin` 被排在 gcc 前面）：

```bash
$ make --dry-run --always-make day01_compile
mkdir -p bin
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day01_compile days/day01_compile.c -lm
```

### 5.4 三个自动变量：`$@` `<` `^`

只有七个，但你只需要会三个：

```text
  $@   目标名（target）              本课程 = bin/day06_neuron
  $<   第一个依赖（first prerequisite）本课程 = days/day06_neuron.c
  $^   所有依赖，去重                 本课程 = days/day06_neuron.c bin
  $?   比目标新的依赖（只列变化了的）
  $*   模式规则里的主干（stem）        本课程 = day06_neuron
  $$   一个字面量美元符号
  $(@D) 目标所在目录                  本课程 = bin
  $(<D) 第一个依赖所在目录             本课程 = days
```

`Makefile:134-138` 是全文最该背下来的三行：

```makefile
$(BIN)/%: days/%.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)
	@echo ""
	@echo ">>> 已编译 $@ ，开始运行 <<<"
	@./$@
```

**如果不用自动变量，这三行会变成这样**（14 份手抄）：

```text
  bin/day01_compile: days/day01_compile.c | bin
      gcc -O2 ... -o bin/day01_compile days/day01_compile.c -lm
      echo ">>> 已编译 bin/day01_compile ，开始运行 <<<"
      ./bin/day01_compile
  bin/day02_batch: days/day02_batch.c | bin
      gcc -O2 ... -o bin/day02_batch days/day02_batch.c -lm        ← 抄错一个字母
      echo ">>> 已编译 bin/day02_batch ，开始运行 <<<"
      ./bin/day02_batch
  ... × 14

  用自动变量：1 份规则管 14 个文件，改编译选项只改 1 处，
             加第 15 天只要往 DAYS 里加一个词。
```

> ★ 这张图说明的就是**为什么必须用自动变量**：
> 14 份手抄里，`$@` 那一列就是 14 个可能抄错的名字。
>
> ⚠️ 但请注意：这张图里那 4 行 recipe 是**模式规则 `$(BIN)/%: days/%.c | $(BIN)`**
> （`Makefile:134-138`）的内容，它**确实**包含 `echo` 和 `./`。
> 所以"手抄 14 份"这条路在本课程是**走不通的** —— 不是因为啰嗦，
> 而是因为你没法用"只编译"的版本去覆盖它而不弄坏课程主流程（§8.1.1 的第一坑）。
> 正确的做法是**换一个名字**，也就是 §8.9 的 stamp 方案。

`$<` 和 `$^` 的区别最容易混，实测对比：

```text
  规则                              $<                 $^
  ─────────────────────────────────────────────────────────────
  bin/day06_neuron: days/day06_neuron.c | bin
                                    days/day06_neuron.c  days/day06_neuron.c bin
                                    （只取第一个）        （全部，带 | 后面的）

  ★ $^ 包含顺序依赖 bin，这在本课程无害（gcc 看到目录会跳过），
    但在"命令里直接吃 $^"的场景会出事：那个命令会多收到一个 bin/。
    规则：< 要"编译用的第一个文件"用 $<；要"所有头文件"用 $^。
```

### 5.5 ★★ 两阶段模型：Make 最容易被误解的设计

这是整份文档最重要的一段。**Make 不是一个"读到一行执行一行"的解释器。**

```text
  make 的工作被明确切成两段，中间有一堵墙：

  ┌───────────────────────────────────────────────────────────┐
  │  阶段一：解析阶段（Read / Parse）                          │
  │                                                           │
  │  · 读 Makefile，把它变成一张"图"（目标 / 依赖 / recipe）    │
  │  · 展开所有变量、模式规则、include、ifeq                  │
  │  · 递归地算出"每个目标到底要不要重做"                      │
  │  · 决定好执行顺序                                          │
  │                                                           │
  │  ★ 这一阶段一条外部命令都不执行。                          │
  │    如果解析失败（Tab 写成空格），这一阶段直接失败，         │
  │    后面根本没机会开始。                                     │
  └───────────────────────────────────────────────────────────┘
                              ▼
                    ███ 墙：一个都不许执行 ███
                              ▼
  ┌───────────────────────────────────────────────────────────┐
  │  阶段二：执行阶段（Update）                                │
  │                                                           │
  │  · 按阶段一定好的顺序，一条一条跑 recipe                    │
  │  · recipe 的每一行 = 一次 shell 调用                        │
  │  · make 自己不"执行"任何东西，它只是 spawn 一个 shell       │
  │  · 这一阶段和解析阶段没有任何因果关系                       │
  └───────────────────────────────────────────────────────────┘
```

**实测证据**（`make -d`，只看关键行，行号是我数出来的）：

```text
   7: 正在读入 makefiles...                       ← 阶段一开始
   8: 正在读入 makefile “Makefile”...
 420: 更新目标....                                ← ★ 阶段二开始（墙在这里）
 491: 必须重新制作目标“hello”。                     ← 阶段一算出的结论
 492: gcc -Wall -o hello hello.c                 ← ★ 第一条真正执行的命令
```

```text
  从第 8 行到第 420 行，Make 花了 400 多行去"想"，
  一条 gcc 都没跑。
  到第 492 行，它才开始跑。
  ★ 阶段一把所有"要不要做"全决定了；阶段二只管闷头执行。
```

两阶段模型带来四个直接后果，每一个都在本课程里能看到：

```text
  后果 ① ★ 条件判断只能看"文件/变量"，不能看上一步的结果
  ──────────────────────────────────────────────────────
    如果你在 recipe 里创建了一个文件，并想用 "文件存在吗" 来控制它，
    make 早在阶段一就问完了，recipe 里的动作对它不可见。

    证据：本课程 Makefile:474-483 的 all2 目标（故意保留的错误写法）
    ──────────────────────────────────────────────────────
      .PHONY: all2
      all2: | $(BIN)
      	@for d in $(DAYS); do \
      		echo "编译 $$d ...";
      		$(CC) $(CFLAGS) -o $(BIN)/$$d days/$$d.c $(LDFLAGS) || exit 1;
      	done

      这个 for 循环是 **shell 的**循环，不是 make 的循环。
      Make 完全不知道循环里有 14 次编译，它只看到"一个叫 all2 的目标，
      一条 recipe"。而且 days/xxx.c 一个都没作为依赖写进规则，
      所以 all2 不吃时间戳：改 CFLAGS 再 make all2 会重编全部，
      什么文件都没改再 make all2 也照样重编全部。
    ──────────────────────────────────────────────────────

    ★★ 后果 ① 还有第二层，而且更隐蔽（本课程真实踩过）：
        【变量在解析阶段就展开，"先引用后赋值"得到的是空】
      ──────────────────────────────────────────────────────
        证据：Makefile 的 STAMPS 定义与 build 对它的引用
        ──────────────────────────────────────────────────────
          STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))   ← Makefile:62（正确位置）
          ...
          build: $(STAMPS)                                 ← Makefile:418
          ...
          $(STAMPS): $(BIN)/.build_%: days/%.c | $(BIN)    ← Makefile:468

        ★ 我第一次把 STAMPS 定义写在了第 469 行（也就是 build 之后），
          结果 `make build` 什么都不编译：阶段一读到 418 行的 `$(STAMPS)` 时
          这个变量还不存在 → 展开成空 → `build:` 变成零依赖目标。

        这是"后果 ①"的极端形态：条件判断不仅看不到上一步的结果，
        连**同一份文件后面几行**的赋值都看不到。
        完整实测与诊断方法见 §8.1.3。
    ──────────────────────────────────────────────────────

  后果 ② ★ make -j 并行的粒度是"目标"，不是"recipe 里的命令行"
  ──────────────────────────────────────────────────────
    后果 ① 的直接推论：
      本课程把两种写法都保留下来了，同一份 Makefile、同样的 14 个源文件、
      同样的编译选项，唯一的差别是"编译是 14 个目标还是 1 条 recipe"：

        $ make clean && time make all      3.38 秒    ← all → build，14 个 stamp 目标
        $ make clean && time make -j8 all  0.69 秒    ← ★ 加速约 4.9 倍

        $ make clean && time make all2     3.37 秒    ← 一条 recipe 包 for 循环
        $ make clean && time make -j8 all2 3.47 秒    ← ★ 零加速

      原因：那 14 次编译发生在**同一条 recipe 里的一个 shell for 循环**中，
      对 make 来说只是一次 shell 调用，它插不上手。

      画出来：

        make -j8 all2                     make -j8 all（= build）
           │                                 │
           ├─ 目标 all2 ──────► [shell]      ├─ 目标 bin/.build_day01_compile ► gcc &
           ├─ 目标 (没有别的了)               ├─ 目标 bin/.build_day02_batch ───► gcc &
           ├─ 目标 (没有别的了)               ├─ 目标 bin/.build_day03_function ► gcc &
           ├─ 目标 (没有别的了)               ├─ 目标 bin/.build_day04_pointer ─► gcc &
           ├─ ...                             ├─ ...（14 个都能派出去）
           └─ ...                             └─ 8 个槽位全满
           │                                 │
                    ↑                          ↑
            8 个槽位，1 个有活，7 个空转   8 个槽位，8 个都在编译

      ★ 所以「-j 没加速」不一定是 make 的问题，
        先确认你并行的是**目标**还是**一条 recipe 里的命令**。
        完整对照表见 §8.9。

  后果 ③ ★ recipe 每行都是一次独立的 shell
  ──────────────────────────────────────────────────────
      你在上一行 `cd` 到某个目录，下一行还在原来的目录。
      你在上一行 `export FOO=1`，下一行看不到 FOO。

      证据：本课程 Makefile:302-328 的 perf 目标每一行都自带完整命令，
            没有任何跨行状态。第 340 行的 base="" 也是在同一行内解决的。
            为什么作者要这么写？因为多写几行，
            比"万一哪天我加了 cd 就全崩"安全得多。

      要在多行之间共享状态，两种办法：
        ① 多行合成一条（反斜杠续行），Make 只会把它们当成一条命令：
           perf: | $(BIN)
           	@base=""; \
           	for t in 1 2 4 8; do \
           		... \
           	done
        ② 或者写成 .ONESHELL:  让整个 recipe 在同一个 shell 里跑（GNU Make 3.82+）

  后果 ④ ★ 变量里的 $(shell ...) 在阶段一就跑掉了
  ──────────────────────────────────────────────────────
      Makefile:184-185：
      	@echo "  源文件   $(shell wc -l < days/day01_compile.c) 行"
      	@echo "  预处理后 $(shell wc -l < $(BIN)/demo.i) 行"

      注意第二行的 demo.i 在这一行之前才刚被生成 ——
      理论上 wc 不到。但阶段一就把整个 Makefile 读完了，
      所以 $(shell wc -l < $(BIN)/demo.i) 是在**目标还没编译时**执行的。
      实测这个目标依然能跑通，因为：
        - 上一轮 make 留下的 bin/demo.i 还在（wc 得到一个旧行数）
        - 如果 bin/demo.i 不存在，$(shell) 返回空串，printf 出空行
      ★ 这不是 Make 的 bug，是"把编译和查询混在同一个目标里"的设计味道。
        正确的工程写法是让 $(shell) 只做跟编译无关的常量查询。
```

> ★★ **把后果 ①~④ 串起来，就是本课程三次踩坑的根源**（§8.1.1 有完整记录）：
>
> | 踩的坑 | 违反了哪条 | 现象 |
> |---|---|---|
> | 显式规则覆盖模式规则 | —— （不是两阶段问题，是规则优先级问题） | `make dayNN` 不再运行程序 |
> | 静态模式规则 / 变量顺序写错 | 后果 ① | `make build` 什么都不编译 |
> | `all` 写两遍 | —— | make 每次飘两行警告 |
>
> **同一个 `build` 目标，先后被三种不同的 Make 语义坑过。**
> 这也是为什么本文档把这三次都完整记下来 —— 它们比"Makefile 怎么写"更值钱。

> **答：**（随堂提问 4）既然阶段一已经算好了，阶段二为什么还要逐行跑 shell？能不能让 make 直接调 gcc？
>
> 早期（非 GNU）Make 确实有内建的命令内置，但它会逼所有用户写成 shell 专用语法。
> GNU Make 的选择是**放弃内建命令，只保留"读文件 + 比时间 + 起进程"三件事**，
> 换来一个巨大的好处：**recipe 里写什么 shell 都行**。所以你在本课程里
> 看到的 `awk` / `sed` / `printf` / `for` / `case` / `date +%s%N` / `grep -oE`，
> 全部是 **shell 的功能，不是 Make 的功能**。Make 只负责把这些文本交给 `/bin/sh`。

---

## 六、`.PHONY` 是什么，为什么必须有

### 6.1 Make 的默认假设

```text
  Make 看到目标 hello，就先去看磁盘上有没有一个叫 hello 的东西。

     有 → "我要的目标已经存在了" → 默认什么都不用做
     没有 → 那我得用 recipe 造一个

  这个假设在"目标就是产物"时完全正确。
  但本课程有一半的目标不是产物，而是**动作**：run / story / perf / clean……
  对动作来说，"磁盘上恰好有个同名文件"纯属巧合，
  而这个巧合会让 make 彻底罢工。
```

`.PHONY` 就是声明：「我这几个目标是**动作**，不要去磁盘上找同名文件，永远执行我的 recipe。」

### 6.2 ★ 真实事故现场（本课程 Makefile 实测）

我在项目根目录手滑留了一个叫 `story` 的文件（真实原因通常是
`./bin/day14_inference ... > story` 这种重定向打错，或者编辑器备份）：

```text
  场景 A：Makefile 里 .PHONY: story 在（真 Makefile）
  ──────────────────────────────────────────────────────────
    $ touch story                       # 根目录有了个叫 story 的空文件
    $ make -n story
    make --no-print-directory bin/day14_inference_build
    gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day14_inference days/day14_inference.c -lm
    echo ""
    echo "============================================================"
    echo " 最终成果：用纯 C 代码跑通一个 15M 参数大模型"
    ...
    ✅ 完全正常。.PHONY 挡住了那个空文件。

  场景 B：把 .PHONY: story 这一行删掉，其余一字不改
  ──────────────────────────────────────────────────────────
    $ touch story
    $ make -n story
    make: “story”已是最新。
    exit=0

    ★ 完蛋：整个"生成故事"被跳过，而且**退出码是 0**。
      你以为跑了故事，其实什么都没发生，脚本/CI 也不会报错。
      ★ 这是所有构建坑里最阴的一种：不报错，只是给你一个假成功。

    $ rm story                          # 把那个文件删掉
    $ make -n story
    make --no-print-directory bin/day14_inference_build
    gcc ...                              ← 恢复正常
```

```text
  一张图总结 .PHONY 冲突：

     你敲 make story
          │
          ▼
    ┌─────────────────────────────┐   磁盘上有没有 story？
    │  .PHONY: story 的判定       │        │
    └──────┬──────────────────────┘        │
           │                               ┌───┴────┐
      有声明 │                          有文件     没文件
           │                               │         │
           ├───────────────────────────────┤         │
           │ 忽略磁盘，直接跑 recipe         │         │
           ▼                               ▼         ▼
    正常执行故事            "已是最新"，什么都不做    正常执行故事
    （空文件也拦得住）        ✗ 假成功，exit=0      （本来就没冲突）
```

### 6.3 本课程哪些目标需要 `.PHONY`

```text
  需要 .PHONY（目标是"动作"，磁盘上不该有同名文件）
  ──────────────────────────────────────────────────────
    help                            只打印文字
    $(DAYS) 的 14 个 dayNN_xxx       编译 + 运行，是动作
    demo_pipeline                    跑一遍四步流水线演示
    demo_preprocess                  只生成 .i 看内容
    demo_assemble                    只生成 .s 看内容
    demo_touch                       时间戳演示（会 touch 源文件）
    why                              依赖关系演示
run / story / chat / selftest    运行程序
    perf / threads / runomp          性能实验
    all                              all = build 的别名，只打印一行说明
    build                            ★ 批量只编译（14 个独立目标）
    runday                           ★ 批量编译并逐个运行（14 个独立目标）
    all2                             ★★ 教学对照目标，【故意保留的错误写法】
                                      一条 recipe 包 for 循环，不吃时间戳、-j 无效
    check                            自检
    clean                            ★ 最经典的：磁盘上叫 clean 的文件几乎
                                       不该存在，但它该永远能删 bin/

  不需要 .PHONY（目标是"文件"，Make 必须去磁盘上找）
  ──────────────────────────────────────────────────────
    $(BIN)                = bin                       目录，真实存在
    $(BIN)/dayNN_xxx      = bin/dayNN_xxx             可执行文件（★ 由 Makefile:134 的
                                                       模式规则产生：编译 + 运行）
    ... 共 14 个
    $(BIN)/.build_dayNN_xxx = bin/.build_dayNN_xxx    ★★ stamp 标记文件（14 个）
                                                       由 Makefile:468 的静态模式规则
                                                       touch 出来，只代表"编过了"
    $(BIN)/day14_inference_build                       ★ 注意：带 _build 后缀，
    $(BIN)/day14_inference_omp_build                      是磁盘上真的存在的
                                                           文件标记（stamp）。
                                                           用 _build 命名是为了
                                                           不和 dayNN_xxx 那 14 个
                                                           目标名撞车。

  ★★ stamp 是本课程用得最多的一个技巧，一共三处，全都是同一个思想：
       "用一个只被一条规则 touch 出来的空文件，当作'这件事做过了'的证据"
     Makefile:62/468   批量只编译 → bin/.build_dayNN_xxx
     Makefile:261      make run  → bin/day14_inference_build
     Makefile:353      make threads → bin/day14_inference_omp_build
```

★ 记住这条判断法：

```text
  目标的语义是"做一件事"      →  .PHONY
  目标的语义是"得到一个文件"  →  不要 .PHONY（要让它去比时间戳）

  反过来的坑也要知道：
    给一个真文件目标加了 .PHONY，make 就**永远**重做，时间戳机制直接失效。
    本课程的 $(BIN)/% 和 stamp 目标都绝对不能加 .PHONY。
    （实测证据：make clean 之后 make day01_compile 会重编；
      而 make day01_compile 连跑两次第二次会跳过 —— 这个跳过就来自 $(BIN)/%
      保留了时间戳机制；make build 第二次 0.00 秒同理）
```

---

## 七、常用命令速查（本课程实测）

### 7.1 日常

```bash
make                # 跑第一个目标 = help（Makefile:74 的 help 是第一个目标）
make help           # 同上，列出所有可用目标
make dayNN_xxx      # ★ 编译并运行某一天（.c 没变时两步都跳过，§3.5）
make all            # 一次性编译全部 14 天（只编译，不运行）= make build
make build          # 同上（学员日常用这个，all 只是它的别名）
make runday         # 一次性编译全部 14 天并【逐个运行】
make all2           # ★ 教学对照：故意保留的错误写法，别在项目里用
make clean          # rm -rf bin  + 打印"已清理 bin/"
make check          # 环境自检：编译器/CPU/内存/数据文件/冒烟测试 Day 1
```

实测 `make`（不带参数）的真实输出：

```text
  从零造一个大模型 · 14 天 C 语言实战营
  ========================================================

  【学习入口】
    make dayNN_xxx        编译并运行某一天的代码
    make all              编译全部 14 天（不运行，已编译的会跳过）
    make build            同上（all 的别名）
    make runday           编译全部并逐个运行
    make all2             教学对照：一条 recipe 的错误写法
    make clean            清理 bin/

  【Day 1 · 编译器与构建】
    make demo_preprocess  演示 gcc 四步流水线的第 1 步（预处理）
    make demo_assemble    演示第 3 步（汇编，看 .o 文件）
    make demo_touch       演示 Make 的时间戳判断（改了就重编，没改就跳过）
    make why              演示 Make 的依赖关系（为什么不会重复编译）

  【Day 14 · 完整程序】
    make run              跑完整版推理程序
    make story            ★ 生成一个英文小故事（最终成果）
    make chat             进入多轮对话模式

  【Day 14 · 性能优化】
    make perf             编译优化等级性能矩阵 (-O0/-O1/-O2/-O3/-Ofast)
    make threads          OpenMP 线程数加速比实测 (1/2/4/8 线程)
    make runomp           单线程 vs 4 线程对比

  【自检】
    make check            编译器 / CPU / 内存 / 数据文件 / 冒烟测试

  数据文件：
    data/stories15M.bin    神经网络权重
    data/tokenizer.bin      BPE 分词器（32000 词表）
```

### 7.2 ★ `make -n`（dry run）：只打印，不执行

```bash
make -n day01_compile                      # 这个目标会做什么
make -n --always-make day01_compile        # 忽略时间戳，假装全都要重做
make -n CC=clang CFLAGS="-O0 -g" all       # 先确认覆盖生效了再真跑
```

实测 `make -n day01_compile`（★ 记得课程主流程是"编译 + 运行"，所以有 4 行）：

```text
$ make -n day01_compile
mkdir -p bin
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day01_compile days/day01_compile.c -lm

echo ""

echo ">>> 已编译 bin/day01_compile ，开始运行 <<<"
./bin/day01_compile                                    ← ★ 主流程的最后一步
exit=0
```

对比 `--always-make`（**`-n` 下看不出差别**，因为顺序依赖 `| $(BIN)`
在 `bin/` 已存在时本来就不打印 `mkdir`）：

```text
$ make --dry-run --always-make day01_compile
（和上面完全一样）
```

> ★ 记住：`make -n` 只是把 recipe 打印出来，**它不会真的建目录**，
> 所以"第二次跑 `make -n` 会不会多一行 `mkdir`"这种问题，
> 一定要在**真的 `make` 过一次**之后再测。
>
> ★ `make -n` 在本课程最大的用途是**区分"编译"和"运行"**：
> ```bash
> $ make -n -B day01_compile | grep -c '^\./'  # 1  ← 主流程会运行
> $ make -n -B build        | grep -c '^\./'  # 0  ← build 只编译
> ```
> 这两条命令是 §8.1.1 那 4 条自查命令的骨架。

`-n` 的三条用法：

```text
  ① 不确定一个目标会发生什么 → 先 make -n
  ② 不确定变量覆盖有没有生效 → make -n CC=clang（看第一行是不是 clang）
  ③ Makefile 里已经有一处用了它：
       Makefile:244
       	@$(MAKE) --no-print-directory --dry-run --always-make $(BIN)/day06_neuron 2>&1 \
       	  | grep -E 'gcc|mkdir' | sed 's/^/  /'
     为什么 demo_pipeline/demo_preprocess 不直接跑 gcc？
     因为 Day 1 的课堂演示要**同时**看到 -E / -S / -c 三种命令，
     所以这里必须自己敲。而 why 目标只想展示 Make 会下什么命令，
     于是用 --dry-run 让 make 替它敲 —— 这比手抄一遍 gcc 命令更真实，
     因为它展示的是**这个 Makefile 真的算出来的命令**。
```

### 7.3 ★ `make -jN`：并行编译（本课程 build vs all2 实测对照）

**先说清楚它在什么情况下有效**（§5.5 后果 ②）：

```text
  make -jN  →  同时开 N 个进程去跑**目标**

      ✓ 有效：命令行 / 依赖里列了多个互相独立的目标
                $ make -j8 a.out b.out c.out d.out …
                $ make -j8 build        ← 本课程的 build（= make all）✓ 有效
      ✗ 无效：只有一个目标，而它的一条 recipe 里用 shell for 循环编 14 个
                $ make -j8 all2        ← 本课程的 all2 正是这种情况
```

★ 本课程刻意把**两种写法放在同一份 Makefile 里**（`build` / `all2`），
同样的 14 个源文件、同样的 `$(CFLAGS)`、同样的 `$(LDFLAGS)`，
唯一的差别是「那 14 次编译在 make 眼里是 14 个目标，还是 1 条 recipe」。
所以下面的对照是**严格控制变量**的：

```bash
$ make clean && time make all       3.38 秒      ← all → build，14 个 stamp 目标
$ make clean && time make -j8 all   0.69 秒      ← ★ 加速约 4.9 倍
$ make clean && time make all2      3.37 秒      ← 一条 recipe 包 for 循环
$ make clean && time make -j8 all2  3.47 秒      ← ★ 零加速
```

#### 为什么 `all2` 加 `-j` 一点不快？

```text
  Makefile:474-483

    .PHONY: all2
    all2: | $(BIN)
    	@for d in $(DAYS); do \
    		echo "编译 $$d ...";
    		$(CC) $(CFLAGS) -o $(BIN)/$$d days/$$d.c $(LDFLAGS) || exit 1;
    	done

  从 make 的角度看，all2 只有一条 recipe。
  那条 recipe 是一次 shell 调用；shell 里的 for 循环是 shell 自己的事。
  make 只有一个目标可以"派出去"，N=8 也只能派一个。

  画出来（同一个 make -j8，两种目标）：

    make -j8 all2                       make -j8 all（= build）
       │                                   │
       ├─ 目标 all2 ─────► [shell] for…do  ├─ bin/.build_day01_compile ► gcc &
       ├─ （没有别的了）                    ├─ bin/.build_day02_batch ───► gcc &
       ├─ （没有别的了）                    ├─ bin/.build_day03_function ► gcc &
       ├─ （没有别的了）                    ├─ bin/.build_day04_pointer ─► gcc &
       ├─ （没有别的了）                    ├─ bin/.build_day05_load_file ► gcc &
       ├─ （没有别的了）                    ├─ bin/.build_day06_neuron ───► gcc &
       ├─ （没有别的了）                    ├─ bin/.build_day07_layer_matrix ► gcc &
       └─ （没有别的了）                    ├─ bin/.build_day08 …          ► gcc &
                                         └─ （14 个全都能派出去）
                    ↑                                     ↑
          8 个槽位，1 个有活，7 个空转        8 个槽位全满，编译完再补下一个

  ★ 顺带一个容易忽略的推论：all2 不但 -j 无效，**时间戳也无效**
    （days/xxx.c 一个都没写进依赖），所以它连"第二次秒完成"都做不到。
    两个能力都是"1 个目标 vs 14 个目标"的同一个后果。详见 §8.9。
```

#### 为什么 `build` 加 `-j8` 能拿约 4.9 倍？

```bash
$ make clean && time make -j8 build     0.69 秒   （复测 0.68，同一个量级）
```

```text
  ★ 加速比表格（同一份 Makefile，唯一变量是「-j」和「目标是 1 个还是 14 个」）

     目标      -j      总耗时      相对各自串行   说明
     ─────────────────────────────────────────────────────────────
     build     串行    3.38 s        1.00x        基线（14 个 stamp 目标）
     build     -j8     0.69 s        4.90x        ★ 真加速
     build     串行    0.00 s          —          再跑一次：0 个 gcc 执行
     ─────────────────────────────────────────────────────────────
     all2      串行    3.37 s        1.00x        基线（1 条 recipe）
     all2      -j8     3.47 s        0.97x        ★ 零加速（略慢是噪声）
     all2      串行    3.42 s          —          再跑一次：还是 14 个全编
     ─────────────────────────────────────────────────────────────

     ⚠️ 计时本身有 ±5% 抖动（磁盘、CPU 频率、后台进程）。
        build 串行实测区间 3.3 ~ 3.5 秒、-j8 区间 0.6 ~ 0.8 秒，
        加速比落在 4.8x ~ 5.2x。换台机器或隔十分钟重跑绝对值会变，
        但「build 能加速、all2 不能」这个**定性结论**是稳定的。
        所以练习 5 要交的是比值。

  ★ 为什么 -j8 拿到约 4.9 倍，而不是 8 倍？
     ① gcc 本身就是多线程的（每个文件内部已经吃掉了几个核）
       → -j8 再叠 8 份，实际同时有远超 8 个编译线程在跑，
         内存带宽和文件锁开始互相拖慢
     ② 14 个任务分给 8 个槽位 → 最后一波只有 6 个槽位有活，
       天然的"尾部效应"，理论上限就是 14/8 ≈ 1.75 波
     ③ 所以 20 核机器上 -j8 的约 4.9 倍已经相当好；
       真的调优时把 -j 试几档（-j4 / -j8 / -j12），别只信一个数。

  ★ 14 个目标在 -j 下的真实交错顺序（把 recipe 加了 [开始]/[结束] 打印后实测）：

     [开始] out/day01_compile
     [开始] out/day02_batch          ┐
     [开始] out/day03_function       ├─ 同一时刻多个编译在跑
     [开始] out/day04_pointer        ┘
     [结束] out/day02_batch
     [开始] out/day05_load_file      ← 有人腾出槽位，立刻补进下一个
     [结束] out/day01_compile
     [开始] out/day06_neuron
     ...
     [开始] out/day13_sampler
     [开始] out/day14_inference
     [结束] out/day12_forward
     [结束] out/day11_attention
     [结束] out/day14_inference

     画成时间轴（列 = 并行槽位，行 = 时间）：

       槽1  │day01 ████│day06 ████│day09 ████│day12 ████│
       槽2  │day02 ████│day05 ████│day08 ████│day10 ████│day13 ████│
       槽3  │day03 ██████│day07 ██████│day11 ██████│day14 ████│
       槽4  │day04 ████│        │        │        │
            └────────┴────────┴────────┴────────┴───► 时间
                      总长只有串行的 1/4.9

  ★ 想在本课程的 Makefile 上亲眼看到这个交错顺序：
      $ make clean && make -j8 --trace build | head -40
    --trace 会给每条命令打上目标名和时间戳，-j8 让它们交错出现。
```

★ 课堂建议：**`-j` 和本课程的 `build` / `all2` 一起教，而且要成对教**。
这是最好的"两阶段模型"教学切入点：学生亲眼看到「同一份 Makefile、
同样的 14 个源文件，换个写法，`-j8` 就从 **0.97x 变成 4.90x**」，
比背十遍"一阶段一阶段"都管用。而这个"换个写法"的机关
（把 14 次编译从"1 条 recipe"变成"14 个 stamp 目标"）
在 §8.9 完整展开 —— 它才是本节数据的真正来源。

### 7.4 临时覆盖变量

```bash
make CC=clang                    # 临时换编译器
make CFLAGS="-O0 -g"             # 临时换编译选项
make CC=clang CFLAGS="-O0 -g" LDFLAGS="-lm -lpthread" all
make BIN=/tmp/exp1 all           # 临时换输出目录
make MODEL=/home/me/mymodel.bin story    # 临时换模型
```

实测：`make -n CC=clang day01_compile` 第一行真的变成 clang（见 §4.4）。

★ 三个必须知道的细节：

```text
  ① 命令行赋值是「整体替换」，不是追加
       make CFLAGS="-O0 -g"
       → CFLAGS 变成 "-O0 -g"，原来的 -Wall -Wextra -std=c11 全没了
       → 要保留就自己写全：make CFLAGS="-O0 -g -std=c11 -Wall -Wextra -Wno-unused-parameter"
       → 先用 make -n 确认，这是 3 秒钟的事

  ② 命令行赋值的优先级最高，压过 Makefile 里的 = 和 ?=
       即使 Makefile 写 CC := gcc，make CC=clang 也是 clang

  ③ ★ 改了编译选项必须先 make clean（或 touch 源文件）
       实测：
         $ make CFLAGS="-O0 -g -std=c11 -Wall" day01_compile
         gcc -O0 -g -std=c11 -Wall -o bin/day01_compile days/day01_compile.c -lm
         $ make day01_compile                       ← 想用默认选项重编
         make: 对“day01_compile”无需做任何事。        ← ★ 没重编！

       原因见 §3.4：时间戳逻辑只看文件时间，不知道编译选项变过。
       —— 这是 Make 最反直觉的一点，也是最常被抱怨的一点。
```

### 7.5 其它有用的开关

```bash
make -B            # = --always-make，忽略时间戳，全部重做
make -C 目录        # 先 cd 到那个目录再执行（等价于 cd 目录 && make）
make -f 别的Makefile # 用别的 Makefile（本课程的 why 目标演示里就用到 -f 的变体）
make --warn-undefined-variables    # ★ 用了没定义的变量时提醒（见下方实测）
make SHELL=/bin/bash   # 换成 bash 执行 recipe（zsh 用户偶尔需要）
make --debug=b       # 只打印"为什么不做"，非常适合学两阶段模型
make -p              # ★ 打印 make 解析出来的全部变量和规则
```

`make --debug=b` 是**自学 Make 最好的工具**。它不执行任何东西，
只告诉你每个目标是"已完成 / 必须重做 / 没找到规则"以及原因。

★ 而 `--warn-undefined-variables` 是**查"变量定义顺序"的特效药**（实测，
§8.1.3 的第三个坑就是靠它 3 秒定位的）：

```text
  $ make --warn-undefined-variables -n build      # STAMPS 定义在使用之后
  Makefile:417: 警告：未定义的变量“STAMPS”
  echo ""
  echo "全部 14 天代码编译完成，位于 bin/"
  ...
                                                    ← ★ 一条 gcc 都没有

  ★ 正常版同一条命令：0 条警告。
```

★ 三条命令配合起来，就是本课程的三件自查工具：

```text
  make -n  目标                     它打算做什么（不执行）
  make -p  | grep '^变量名'          它把 Makefile 理解成了什么
  make --warn-undefined-variables  我引用了还没定义的东西吗

  ★ "它打算做什么"和"它理解成了什么"是两个问题，必须分开看。
    §8.1.3 的第三个坑就是一个 -p 看起来完全正常、-n 却暴露一切的例子。
```

---

## 八、本课程的 Makefile 目标全解

### 8.1 全表（`Makefile` 523 行里定义的全部目标）

| 目标名 | 干什么 | 用到哪个知识点 | 什么时候学 |
|---|---|---|---|
| `help` | 列出所有可用目标（**Makefile 第一个目标 = 默认目标**） | 默认目标、变量展开、`.PHONY` | Day 1 |
| `day01_compile` … `day14_inference`（14 个） | ★ **编译并运行**某一天（课程主流程） | 静态模式规则 `$(DAYS): %:`、`$@ $<`、`*`、`_@`、`.PHONY`、`$(BIN)` | Day 1 起每天 |
| `demo_pipeline` | 把 gcc 四步流水线完整跑一遍，每步打印产物 | 变量、多行 `@echo`、`sed 's/^/    /'` 缩进输出 | Day 1 下午 |
| `demo_preprocess` | 只跑第 1 步，`.c` → `.i`，对比行数 | `$(shell ...)`（★ 注意它在解析阶段就跑了） | Day 1 下午 |
| `demo_assemble` | 只跑第 3 步，看 `main:` 对应的 x86 汇编 | 变量 | Day 1 下午 |
| `demo_touch` | **时间戳演示**：连跑 3 次 make，中间 `touch` 源文件 | 时间戳判断、嵌套 `$(MAKE)`、`.PHONY` | Day 1 下午 |
| `why` | **依赖关系演示**：打印 `bin/%: days/%.c | bin` 的三部分和三个自动变量 | `$@ $< $^`、`\|` 顺序依赖、`$$` 转义、`--dry-run` | Day 1 下午 |
| `run` | 跑完整版推理程序（120 token） | 依赖一个 stamp 目标 `$(BIN)/day14_inference_build` | Day 14 上午 |
| `story` | ★ **最终成果**：生成两个不同开头的小故事 | `.PHONY`、`\|` 顺序依赖、嵌套 `$(MAKE)`、行尾反斜杠续行 | Day 14 上午 |
| `chat` | 进入多轮对话模式 | 同 `run` | Day 14 上午 |
| `selftest` | 打印权重统计量 + 分词器自检 | 同 `run` | Day 14 上午 |
| `perf` | **编译优化等级性能矩阵**（`-O0/-O1/-O2/-O3/-Ofast`） | shell for 循环、`case`、`$$` 转义、`date +%s%N` 计时、`awk` 算比值 | **Day 14 下午** |
| `threads` | **OpenMP 线程数加速比**（1/2/4/8 线程） | `OMP_NUM_THREADS=` 前缀赋值、`base` 变量、`awk` 算比值 | **Day 14 下午** |
| `runomp` | 单线程 vs 4 线程对比 | 依赖 omp stamp 目标 | **Day 14 下午** |
| `all` | **别名**：转发给 `build`，自己只打印一行说明。★ **全文件仅此一处定义**（`Makefile:410-412`） | `.PHONY`、无 recipe 的转发目标 | Day 1 |
| `build` | ★ **只编译**全部 14 天（★ 不运行任何程序） | `$(STAMPS)` = `$(addprefix $(BIN)/.build_,$(DAYS))`（`Makefile:62`）、★ **静态模式规则**（`Makefile:468`）、14 个独立目标、时间戳、`-j` 并行、stamp 技巧 | Day 1 |
| `all2` | ⚠️ **教学对照目标，故意保留的错误写法**：一条 recipe 包 `for` 循环编 14 个 | shell for 循环、`\|\| exit 1`；**不吃时间戳、`-j` 无效** | Day 1（当反面教材） |
| `runday` | 编译全部 14 天并**逐个运行** | 依赖 `$(DAYS)`（不是 `$(STAMPS)`）→ 触发 `$(BIN)/%` 的 `@./$@` | Day 1 |
| `check` | 环境自检 7 项 | 变量、`od` 看文件头、嵌套 `$(MAKE)` | Day 1（`README` 让学员先跑它） |
| `clean` | `rm -rf bin` | `.PHONY`（最经典的假目标） | Day 1 |
| `bin` | 目录本身 | `\|` 顺序依赖 | 贯穿 |
| `bin/dayNN_xxx`（14 个） | **真文件目标**，由 `Makefile:134-138` 的**模式规则**产生 → ★ **编译 + 运行** | 模式规则、模式规则优先级最高、时间戳 | 贯穿 |
| `bin/.build_dayNN_xxx`（14 个） | ★★ **stamp 标记文件**（空文件，只被 `touch` 出来），由 `Makefile:468-470` 的**静态模式规则**产生 → ★ **只编译，不运行** | 静态模式规则、`$*`、变量必须先定义后引用（§8.1.3） | 贯穿 |
| `bin/day14_inference_build` | stamp：保证 `bin/day14_inference` 是 `-O2` 编的 | stamp 技巧（★ 见 §8.5） | Day 14 |
| `bin/day14_inference_omp_build` | stamp：保证 omp 版是 `-O3 -fopenmp` 编的 | 同上 + `$(OMPFLAGS)` | Day 14 |

★★ 现在 `build` 的 14 个依赖**既不是** `$(DAYS)` 也**不是** `$(DAYS_BIN)`，
而是**第三样东西**：`$(STAMPS)`。这是本课程理解 `build` 的关键：

```text
  ┌─────────────────┬──────────────────────────────────────┬────────────────────┐
  │ 变量            │ 展开成什么                            │ 语义               │
  ├─────────────────┼──────────────────────────────────────┼────────────────────┤
  │ $(DAYS)         │ day01_compile … day14_inference      │ ★ 编译并运行      │
  │                 │ （14 个 .PHONY 动作目标）              │   （课程主流程）   │
  ├─────────────────┼──────────────────────────────────────┼────────────────────┤
  │ $(STAMPS)       │ bin/.build_day01_compile … （14 个）   │ ★ 只编译          │
  │                 │ （14 个 stamp 标记文件）               │   （build 用）    │
  ├─────────────────┼──────────────────────────────────────┼────────────────────┤
  │ $(DAYS_BIN)     │ bin/day01_compile … （14 个）          │ ★ 也是编译并运行  │
  │                 │ （14 个可执行文件路径）                │   ★ 名字骗人！    │
  └─────────────────┴──────────────────────────────────────┴────────────────────┘

  ★ 两点必须记住：
    ① build 依赖的是 $(STAMPS)，因为它是唯一"只编译"的那条路径。
    ② $(DAYS_BIN) 这个变量名字看着最像"要编译的产物"，
       但依赖它【同样会运行程序】——因为它命中的是 Makefile:134 那条
       最后带 @./$@ 的模式规则。★ 变量名不等于语义，看 recipe。
```

★ 同一批源码，现在有**两条互不覆盖**的路径（这是本文档 §8.1.1 的最终成果）：

```text
  Makefile:129      $(DAYS): %: $(BIN)/%            ← 静态模式规则：套名字
  Makefile:134-138  $(BIN)/%: days/%.c | $(BIN)     ← 模式规则：编译 + ★ 运行
                      $(CC) ... -o $@ $< $(LDFLAGS)
                      @echo ">>> 已编译 $@ ，开始运行 <<<"
                      @./$@                          ← ★ 课程主流程要保留

  Makefile:62       STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))
  Makefile:468-470  $(STAMPS): $(BIN)/.build_%: days/%.c | $(BIN)
                      $(CC) ... -o $(BIN)/$* $< $(LDFLAGS)
                      @touch $@                      ← ★ 只编译，不运行

  ★ 两条路径的产物都是 bin/dayNN_xxx，共享的只是"编译"这个动作本身。
    没有谁覆盖谁，谁也不需要靠规则优先级去压制对方。
```

### 8.1.1 ★★★ 三次踩坑的完整记录（本课程最有价值的一节）

这一节不讲"Makefile 该怎么写"，讲**这个 `build` 目标先后被三种不同的 Make 语义坑过**。
三个坑都不是笔误，每一步在当时看都"很有道理"。这是整份讲义最值得反复读的部分。

```text
  问题的起点（一句话）
  ═══════════════════════════════════════════════════════════════
    课程主流程：  make dayNN   →  编译 + 运行   ← 必须保留
    学员日常：    make all     →  只编译，绝不运行

    但课程的模式规则（Makefile:134-138）最后一行是 @./$@，
    也就是 make dayNN 会**顺手把程序跑一遍** —— 这正是我们要的。
    于是问题变成：build 怎么才能拿到"编译"这个动作、又不触发"运行"？
  ═══════════════════════════════════════════════════════════════
```

---

#### 第一次踩：显式规则覆盖模式规则 → `make dayNN` 静默不运行了

**我当时的思路**（现在看是错的，但动机完全正当）：

```makefile
# 给 14 个文件各写一条显式的"只编译"规则，覆盖掉模式规则最后那行 @./$@
$(BIN)/day01_compile: days/day01_compile.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)
	... × 14
```

**依据的规则**（这条规则本身没记错）：

```text
  Make 规则的查找优先级（从高到低）：
    ① 显式规则（explicit rule）—— Makefile 里直接写出完整目标名的那条
    ② 模式规则（pattern rule）——  $(BIN)/%: days/%.c 这种带 % 的模板
```

**实测到的现象**（`-n` 只打印不执行，最干净）：

```bash
$ make clean
$ make -n day01_compile
mkdir -p bin
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day01_compile days/day01_compile.c -lm
                                                                    ← ★ 没有 ./bin/day01_compile 了
```

```text
  现象：make day01_compile 只编译，【不再运行】程序。

  原因链（一条一条追）：
     day01_compile （.PHONY，Makefile:129，无 recipe）
            │  依赖
            ▼
     bin/day01_compile   ← Make 找它的 recipe
            │
            ├─ 显式规则，有 recipe（一行 gcc）              ← ★ 命中这条
            └─ 模式规则，有 recipe（gcc + @./$@）          ← 被盖掉

  ★★ 致命的不是"我没写 @./$@"，而是"我【写了 recipe】，所以模式规则被整条盖掉了"。
    如果我只写目标名不写 recipe，make 会回退到模式规则、照样 @./$@（§8.9 有实测）。

  ★ 破坏范围比想象的大：
    - make day01_compile … make day14_inference  全部失去运行能力（课程主流程）
    - make runday（依赖 14 个 .PHONY 的 dayNN_xxx）也只编译不运行 ——
      它那句 echo "14 天全部编译并运行完毕" 直接变成了假话
    - 只有 make all 达到了预期目的

  ★★ 这是一个教科书级的"局部最优毁掉全局"案例：
    我加那 14 条显式规则的动机完全正当（让 build 不运行程序，§8.9），
    但 Make 的规则优先级是**全局**的 —— 它不会说"这条显式规则只对 build 生效"。
    ★ 所以在 Make 里，"新增一条更具体的规则"从来不是局部操作。
```

---

#### 第二次踩：改成 stamp 之后，静态模式规则误用 / 变量定义顺序 → `build` 什么都不编译

改用 stamp（见 §8.9）之后，`build` 一下子安静了 —— 安静得**过头**：

```bash
$ make -n build
echo ""
echo "全部 14 天代码编译完成，位于 bin/"
...
$ make -n build | grep -c gcc
0                                            ← ★ 一条 gcc 都没有
$ ls -d bin
ls: 无法访问'bin'：没有那个文件或目录      ← ★ bin/ 目录连创建都没创建
```

```text
  这个现象有**两个**独立的成因，它们都真实发生过，症状一模一样。
  ★ 所以"0 行 gcc + bin/ 没被创建"这个症状本身**不能**告诉你错在哪 ——
    必须靠 make -n / make -p 去分辨。这是排查的教训。

  成因 A：静态模式规则误用 / 模式规则误用（详见 §8.1.2）
  ───────────────────────────────────────────────────────────
    stamp 规则如果没被正确匹配上，make 会认为
    "bin/.build_dayNN_xxx 没有任何规则能生成它"。
    顺序依赖 | $(BIN) 也就跟着不会被执行 → bin/ 不存在。
    ★ 表现形式通常是 make 直接报错（"没有规则可制作目标 …"），
      所以这一条反而是比较容易查的。

  成因 B：★ 变量定义顺序（★★ 这条是本节的主角，详见 §8.1.3）
  ───────────────────────────────────────────────────────────
    STAMPS 的定义被放到了 build 之后（Makefile:469，而 build 在 414 行）
    → 解析阶段读到 build: $(STAMPS) 时变量还不存在 → 展开成空
    → build: 变成一个【零依赖目标】
    → make 觉得"我什么都不用做"，直接跑到 build 的 recipe
    → 屏幕上全是 echo，一条 gcc 都没有，而且 ★ make 不报任何错

    ★ 这才是最难查的那个：make 成功退出了（exit=0），
      所有 echo 都正常打印，只是"编译"这个动作凭空消失了。
```

**这两个成因的现场数据见 §8.1.2 和 §8.1.3。**

---

#### 第三次踩：`all: build` 写了两遍 → 每次 make 都飘两行警告

```text
  现象（每次敲 make 都会看到）：
    Makefile:409: 警告：覆盖关于目标"all"的配方
    Makefile:384: 警告：忽略关于目标"all"的旧配方

  原因：第二节和第七节的注释块里各有一份 `all: build`。
        GNU Make 用后一份、忽略前一份，并**警告**。功能上没错，
        但每次敲 make 都飘两行黄字，非常干扰注意力。

  修法：删掉重复的那一份，★ 全文件只在第七节保留一处
        （Makefile:410-412）。

  实测（当前状态）：
    $ make -n all 2>&1 | grep -c 警告
    0                              ← ★ 干净了
```

---

#### 最终方案：★ 改名，而不是覆盖

```text
  三次踩坑收敛出一条结论：

    "编译"和"运行"是**语义不同的两个动作**，
    它们本该有**两个不同的名字**。
    ★ 不该靠"规则优先级"去压制其中一条 —— 优先级是全局的，
      压制的同时会误伤所有引用这个目标的地方。

  ┌────────────────────┬──────────────────────┬──────────────────┐
  │ 名字               │ 谁生成它             │ 做什么           │
  ├────────────────────┼──────────────────────┼──────────────────┤
  │ bin/dayNN_xxx      │ Makefile:134 模式规则│ ★ 编译 + 运行   │
  │                    │ （最后一行 @./$@）   │   课程主流程     │
  ├────────────────────┼──────────────────────┼──────────────────┤
  │ bin/.build_dayNN_xxx│ Makefile:468 静态模式│ ★ 只编译        │
  │                    │ （gcc + @touch $@）   │   build 用       │
  └────────────────────┴──────────────────────┴──────────────────┘

  两条路径：
    make day01_compile  →  bin/day01_compile         → 编译并运行
    make all / build    →  bin/.build_day01_compile → 只编译
    make runday         →  bin/dayNN_xxx × 14        → 编译并逐个运行

  ★ 互不覆盖。唯一的交集是"编译"这个动作本身，
    而它由 gcc 负责，不由 Make 的规则优先级负责。
```

#### ★ 三次踩坑的复盘表

| # | 错在哪 | 违反/误解的 Make 规则 | 现象 | 自查命令 |
|---|---|---|---|---|
| 1 | 用显式规则去"压制"模式规则的 `@./$@` | 规则优先级是**全局**的；新增更具体的规则不是局部操作 | `make dayNN` 静默变成只编译不运行 | `make -n day01_compile \| grep -c '^\./bin'` → 0 就是坏了 |
| 2 | stamp 规则没匹配上 | 静态模式规则 vs 普通模式规则（§8.1.2） | `make -n build` 0 行 gcc、`bin/` 不存在 | `make -n build \| grep -c gcc` → 0 就是坏了 |
| 3 | `STAMPS` 定义写在引用之后 | 变量在**解析阶段**展开（§8.1.3） | `make -n build` 0 行 gcc、exit=0、无报错 | `make --warn-undefined-variables -n build` |
| 4 | `all: build` 写了两遍 | 一个目标只能有一条 recipe | 每次 make 飘两行警告 | `make -n all 2>&1 \| grep -c 警告` → 0 就对了 |

★ **每一次修复之后都必须重跑这 4 条自查命令。** 本文档所有"当前状态"的结论，
都是靠这 4 条命令得出来的，不是靠"读一遍觉得没问题"。

```bash
# ★★★ 四条自查命令（30 秒，每次改 Makefile 都跑一遍）
$ make -n -B day01_compile | grep -c '^\./bin'     # 期望 1  ← 课程主流程还在
$ make -n -B build | grep -c gcc                   # 期望 14 ← build 会编译
$ make --warn-undefined-variables -n build | grep -c 警告   # 期望 0
$ make -n all 2>&1 | grep -c 警告                   # 期望 0  ← all 只定义一处
```

---

### 8.1.2 ★★★ 静态模式规则 vs 普通模式规则（stamp 目标为什么选静态模式）

这是 Make 里**最容易混的一处区别**。本课程为了一个 stamp 目标在它上面栽了跟头，
下面把两种写法、`%` 真正的匹配规则、以及两个**实测**出来的差别都摊开讲。

#### 先把两种写法摆在一起

```makefile
  # ── 普通模式规则（pattern rule）────────────────────────────────
  # 左边只有一个 %，make 自己猜这个 % 该等于什么
  $(BIN)/.build_%: days/%.c | $(BIN)
  	$(CC) $(CFLAGS) -o $(BIN)/$* $< $(LDFLAGS)
  	@touch $@

  # ── 静态模式规则（static pattern rule）─────────────────────────
  # 左边把 14 个候选名全部列出来，% 的取值被"点名"确定
  $(STAMPS): $(BIN)/.build_%: days/%.c | $(BIN)
  	$(CC) $(CFLAGS) -o $(BIN)/$* $< $(LDFLAGS)
  	@touch $@
```

| | 普通模式规则 | 静态模式规则 |
|---|---|---|
| 语法 | `目标模板 : 依赖模板` | `目标清单 : 目标模板 : 依赖模板` |
| `%` 怎么定 | make 自己猜（拿目标名去套模板） | 由清单里的名字**点名**确定 |
| 适用 | "任意 xxx 都能这样造" | "就这 N 个，各有各的依赖" |
| 目标清单能变长吗 | ❌ 不能（模板只有一套） | ✅ 能（往清单里加词就行） |
| 本课程用例 | `$(BIN)/%: days/%.c`（`Makefile:134`） | `$(DAYS): %: $(BIN)/%`（`Makefile:129`）、`$(STAMPS): $(BIN)/.build_%:`（`Makefile:468`） |

★ 一句话记法：**普通模式规则是"模具"，静态模式规则是"模具 + 名单"。**

#### 关键事实：`%` 到底匹配掉了什么

这是本节的核心，也是我一开始想错的地方。**`%` 只吃掉"变化的那部分"，
字面前缀是字面量。** 所以对同一个目标 `bin/.build_day01_compile`：

```text
  模式 A：  $(BIN)/.build_%          （stamp 那条规则用的）
  ────────────────────────────────────────────────────
      bin/  .build_  [%]
      字面量  字面量    └── % 匹配到 "day01_compile"
                              → 去找 days/day01_compile.c      ✅ 存在

  模式 B：  $(BIN)/%                 （课程主流程那条）
  ────────────────────────────────────────────────────
      bin/  [%]
      字面量   └─────── % 匹配到 ".build_day01_compile"
                              → 去找 days/.build_day01_compile.c  ❌ 不存在

  ★★★ 所以：
     在 $(BIN)/.build_% 里，.build_ 是【字面前缀】，主干是干净的 day01_compile；
     ★ 而 % 真的被匹配成 ".build_day01_compile" 的，是它的邻居 $(BIN)/% ——
       也就是课程主流程那条最后带 @./$@ 的规则。
```

★ 换句话说：**"stamp 规则的主干会变成 `.build_dayNN_xxx`"这句话是不准确的。**
实测也确实如此（下面"实测结论一"）。但"主干被匹配成 `.build_dayNN_xxx`"
这个**现象**是真的 —— 只是主角是邻居那条规则。

#### ★ 那"主干被匹配成 `.build_day01_compile`"的陷阱，到底在哪？

**陷阱真实存在，但发生在它的邻居 `$(BIN)/%` 身上，而不是 stamp 规则自己身上。**

```text
  Makefile:134-138   $(BIN)/%: days/%.c | $(BIN)
                      $(CC) ... -o $@ $< $(LDFLAGS)
                      @echo ">>> 已编译 $@ ，开始运行 <<<"
                      @./$@                              ← ★ 会运行！

  ★ 当 make 为目标 bin/.build_day01_compile 找规则时，
    它**也会**去试这条模式规则（模板 bin/% 对它是匹配的），
    主干 = ".build_day01_compile"，于是去找 days/.build_day01_compile.c。

  ★ 这个文件不存在 → make 判定"这条规则用不了" → 换下一条 → 命中 .build_%。
    也就是说：★ stamp"只编译"的保证，此刻是**靠一个文件不存在**来维持的。

  这一点不能靠"我知道它不存在"来自我安慰 —— 下面三种情况都会让它变存在：
    · 一次手滑：gcc -o days/.build_day01_compile.c
    · 一次 cp 失误 / 一个顺手放的 .gitkeep
    · 一次 gcc -save-temps（会在源文件旁边留下 .i/.s）
  一旦它存在，make build 就会改用 $(BIN)/% 那条规则 → ★★ 编译并【运行】stamp。
```

#### 最小复现（`/tmp` 下 20 行，能真跑通）

```bash
$ mkdir -p /tmp/mkrepro/days && cd /tmp/mkrepro
$ printf '#include <stdio.h>\nint main(void){printf("day01_compile running\\n");return 0;}\n' > days/day01_compile.c
$ printf '#include <stdio.h>\nint main(void){printf("day02_batch running\\n");return 0;}\n' > days/day02_batch.c
```

```makefile
# Makefile.plain —— ✗ 用普通模式规则写 stamp
CC     = gcc
BIN    = bin
DAYS   = day01_compile day02_batch
STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))

.PHONY: build
build: $(STAMPS)
	@echo "build 完成"

$(BIN)/%: days/%.c | $(BIN)          # 课程主流程那条：编译 + ★ 运行
	$(CC) -o $@ $<
	@echo "  !!! $(BIN)/% 规则的最后一行：运行 ./$@"

$(BIN)/.build_%: days/%.c | $(BIN)   # ✗ 普通模式规则写 stamp
	$(CC) -o $(BIN)/$* $<
	@touch $@

$(BIN):
	@mkdir -p $(BIN)
```

```makefile
# Makefile.static —— ✓ 只改这一行
$(STAMPS): $(BIN)/.build_%: days/%.c | $(BIN)
```

★ **实测结论一：普通模式规则其实也能跑通**（这一点我一开始想错了，如实记录）

```text
$ make -f Makefile.plain -n build
mkdir -p bin
gcc -o bin/day01_compile days/day01_compile.c          ← ★ 主干是 day01_compile
touch bin/.build_day01_compile
gcc -o bin/day02_batch days/day02_batch.c
touch bin/.build_day02_batch
echo "build 完成"

$ make -f Makefile.static -n build
（输出完全一样）

  ★ 所以"普通模式规则会找不到源文件、主干会变成 .build_dayNN_xxx"这句话并不准确 ——
    在 stamp 前缀是**字面量**的情况下，两者行为一致。
    真正会把主干变成 `.build_dayNN_xxx` 的是**课程主流程那条 $(BIN)/%**，
    它在旁边虎视眈眈，只是通常因为前提文件不存在而被 make 跳过。
```

★ **实测结论二：真正可测的差别有两个** —— 这才是该用静态模式的理由

```text
  差别 A：★ 普通模式规则会"顺手接受"任何 bin/.build_* 名字
  ────────────────────────────────────────────────────────────
    准备：$ printf '...\n' > days/foo.c      # 一个不在 DAYS 里的源文件

    $ make -f Makefile.plain  -n bin/.build_foo
    mkdir -p bin
    gcc -o bin/foo days/foo.c               ← ★ 悄悄认了这个 stamp
    touch bin/.build_foo

    $ make -f Makefile.static -n bin/.build_foo
    make: *** 没有规则可制作目标"bin/.build_foo"。 停止。   ← ★ 正确地拒绝

    ★ 普通模式规则的适用面是"任意 bin/.build_xxx"，
      静态模式规则的适用面是"清单里那 14 个，一个不多"。
      这正是 §8.1 全表里"目标清单显式化"的价值。

  差别 B：★★ 抗邻居规则的"字面前缀"陷阱
  ────────────────────────────────────────────────────────────
    准备：$ printf '...\n' > days/.build_day01_compile.c    # 放一个"诱饵"

    情形 B-1：普通模式规则那条【被删掉】，只剩课程主流程的 $(BIN)/%
      $ make -f Makefile.onlybin -n build
      mkdir -p bin
      gcc -o bin/.build_day01_compile days/.build_day01_compile.c
        !!! bin/% 规则的最后一行：运行 ./bin/.build_day01_compile   ← ★★ 真的跑了
      make: *** 没有规则可制作目标"bin/.build_day02_batch"，由"build" 需求。 停止。

      ↑ 这里可以清楚看到主干 = ".build_day01_compile"，
        $(BIN)/% 那条带 @./$@ 的规则被真的用上了。
        结论：★ 只要 stamp 那个映射没被"钉死"，make 就可能退回
        课程主流程那条规则，而那条规则的语义是"编译并运行"。

    情形 B-2：普通模式规则 + 诱饵存在
      $ make -f Makefile.plain -n build
      （输出仍然正确 —— make 优先挑了那条前提存在的规则）

    情形 B-3：★★ 静态模式规则 + 诱饵存在
      $ make -f Makefile.static -n build
      mkdir -p bin
      gcc -o bin/day01_compile days/day01_compile.c         ← ★ 依然正确
      touch bin/.build_day01_compile
      gcc -o bin/day02_batch days/day02_batch.c
      touch bin/.build_day02_batch
      echo "build 完成"

      ★ 静态模式规则免疫的原因是结构性的：
        左边那 14 个名字是【显式目标】，make 根本不会把它们当成
        $(BIN)/% 这类隐含规则的候选；映射关系在写规则时就钉死了。
        所以诱饵文件在不在，都不影响它编译 days/day01_compile.c。
```

#### 为什么本课程最终选静态模式规则（三个理由）

```text
  ① 目标清单显式化，出错时报错更早（★ 实测差别 A）
     普通模式规则会接受任意 bin/.build_xxx；
     静态模式规则只认清单里那 14 个，多一个就报"没有规则可制作目标"。
     make -n build 时你能数出 14 个 gcc；写错一个名字立刻少一行，
     而不是静默匹配一个你不想要的主干。

  ② 抗邻居规则的"字面前缀"陷阱（★ 实测差别 B）
     课程主流程的 $(BIN)/% 对 bin/.build_dayNN_xxx 也是匹配的，
     主干会变成 .build_dayNN_xxx。静态模式规则把这层映射钉死，免疫。

  ③ 需要 $*
     静态模式规则里 $* 才是"点名出来的主干"，
     $(CC) -o $(BIN)/$* $< 这句才成立。stamp 的产物名由它算出，
     不需要在目标名里重复写一遍。
```

★ 而且**如果你既不用模式规则也不用静态模式规则**（也就是老老实实写 14 条显式规则），
`$*` 在显式规则里是**空**的，`$(BIN)/$*` 会塌成 `bin/` —— 那就是第一次踩的坑。
所以这三种写法是**互斥**的三选一，本课程选了第二种。

#### ★ 一条可以直接抄走的自检

```bash
$ make -n build | grep -c 'gcc'        # 期望 14（不是 0）
$ make -n -B build | grep -c '^\./'          # 期望 0（build 里不该有运行行）
$ make -n -B day01_compile | grep -c '^\./bin' # 期望 1（主流程一定要有运行行）
```

---

### 8.1.3 ★★★ 变量的定义顺序：解析阶段 vs 执行阶段

第二个坑的真正成因。这是 Make 最隐蔽的一类错误，**因为 make 一个字都不报错。**

#### 先重申两阶段模型（§5.5）

```text
  ┌───────────────────────────────────────────────────────────┐
  │  阶段一：解析阶段（Read / Parse）                          │
  │  · 读 Makefile，把它变成一张"图"（目标 / 依赖 / recipe）    │
  │  · ★ 展开所有变量                                          │
  │  · 递归地算出"每个目标到底要不要重做"                      │
  │  · ★ 这一阶段一条外部命令都不执行                          │
  └───────────────────────────────────────────────────────────┘
                    ███ 墙：一个都不许执行 ███
  ┌───────────────────────────────────────────────────────────┐
  │  阶段二：执行阶段（Update）                                │
  │  · 按阶段一定好的顺序，一条一条跑 recipe                    │
  └───────────────────────────────────────────────────────────┘

  ★★ 关键推论：
     阶段一读到 `build: $(STAMPS)` 那一行时，就把 $(STAMPS) 展开掉了。
     如果 STAMPS 的赋值写在第 469 行（也就是 build 之后），
     那么在这一刻它**还不存在** → 展开成空字符串 → 依赖列表为空。
     ★ 阶段二永远不会再回头看第 469 行 —— 那行它早就"读过"了。
```

#### 我实际踩到的现场

```makefile
  # ── 我写错的版本（STAMPS 定义在第 469 行，build 在第 414 行）─────
  # 第 414 行
  .PHONY: build
  build: $(STAMPS)                              ← ★ 此刻 STAMPS 还不存在
  	@echo ""
  	@echo "全部 14 天代码编译完成，位于 $(BIN)/"
  	...
  # 第 469 行
  STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))  ← ★ 太晚了
  $(STAMPS): $(BIN)/.build_%: days/%.c | $(BIN)
  	$(CC) $(CFLAGS) -o $(BIN)/$* $< $(LDFLAGS)
  	@touch $@
```

```bash
$ make -n build
echo ""
echo "全部 14 天代码编译完成，位于 bin/"
...
                                                    ← ★ 一条 gcc 都没有

$ make -n build | grep -c gcc
0
$ make clean && make build 2>&1 | tail -3
已清理 bin/
...
$ ls -d bin
ls: 无法访问'bin'：没有那个文件或目录       ← ★ bin/ 连创建都没创建
$ echo $?
0                                            ← ★★ 退出码 0，make 认为成功了
```

```text
  ★★ 这个错误最恶心的地方：
    ① make 成功退出（exit=0），没有一行 warning
    ② build 的 recipe 正常执行，屏幕上全是 "全部 14 天代码编译完成"
       —— 而实际上**一个文件都没编译**
    ③ make -p 看起来也完全正常（下面讲）

  唯一诚实的信号是 make -n：一个 gcc 都没有。
```

#### ★ 诊断三连（30 秒定位）

```text
  ① make -n build | grep -c gcc
     → 0 就是空依赖。看下一步。

  ② make -p 目标 | grep -A3 '^build:'
     ──────────────────────────────────────────────────────
     ★★★ 最反直觉的一步：make -p 显示 STAMPS 【有值】，而且 build 是【空的】

     $ make -p -n 2>/dev/null | grep '^STAMPS'
     STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))       ← ★ 看起来完全正常！

     $ make -p -n 2>/dev/null | grep -A3 '^build:'
     build:
     #  假目标 (.PHONY的前提)。
     #  对隐含规则的搜索尚未完成。
     #  文件不存在。
                                                    ← ★ 依赖列表一个字都没有

     ★★★ 原因：make -p 打印的是【整个文件读完之后】的最终状态。
       那时候 STAMPS 确实有值了 —— 但 build 那条规则的依赖
       在三个百行之前就已经展开成空了，改不回去了。

       ★ 所以"make -p 正常"绝不能证明"变量没问题"。
         -p 回答的是"最终状态是什么"，-n 回答的是"当时发生了什么"。
         这两个问题必须分开问。

  ③ make --warn-undefined-variables -n build          ← ★★ 3 秒定位
     ──────────────────────────────────────────────────────
     $ make --warn-undefined-variables -n build
     Makefile:417: 警告：未定义的变量"STAMPS"
     echo ""
     echo "全部 14 天代码编译完成，位于 bin/"
     ...

     ★ 它连**行号**都告诉你了：417 行引用了还没定义的 STAMPS。
       正常版本跑同一条命令：0 条警告。

     ★ 这条开关应该是每个写 Makefile 的人的默认肌肉记忆，
       尤其在改大文件的时候（-k -j2 --warn-undefined-variables）。
```

#### 三种赋值写法在这里的差别（§4.2 的补充）

```makefile
  # ✗ 先引用后赋值 —— 无论用 = 还是 :=，都来不及
  build: $(STAMPS)
  STAMPS = ...                 # 展开成空
  STAMPS := ...                # 一样展开成空（:= 只是"当场展开"，可此刻还没有值）

  # ✓ 正确：定义在上部，引用在下面
  DAYS    = day01_compile …
  STAMPS  = $(addprefix $(BIN)/.build_,$(DAYS))
  DAYS_BIN = $(addprefix $(BIN)/,$(DAYS))
  ... （隔 300 多行）
  build: $(STAMPS)

  ★ 唯一能"豁免"的写法是延迟展开的赋值 + 递归展开的引用：
      define STAMPS
        $(addprefix $(BIN)/.build_,$(DAYS))
      endef
      build: $$(STAMPS)          # ← 双 $$ 转义，把展开推迟到执行阶段
    但这在依赖列表里是**行不通**的（依赖必须在阶段一就确定），
    所以在依赖里用变量，唯一正确的办法还是"先定义、后引用"。
```

★ 顺带说一句：本课程 Makefile 把**全部**变量（`CC` `CFLAGS` `BIN` `DAYS`
`STAMPS` `DAYS_BIN` …）统一放在第一节（`Makefile:42-68`），
就是踩过这个坑之后定的规矩 —— 变量集中，引用在下，物理上不可能写反。

### 8.2 `demo_pipeline` / `demo_preprocess` / `demo_assemble`：把 Day 1 的四步做成可观察

Day 1 上午在黑板上推演四步。这三个目标让学员**自己动手看产物**：

```bash
$ make demo_pipeline       # 四步全跑，每步都打印产物的大小/类型
$ make demo_preprocess     # 只跑第 1 步，看 .i 是不是变大了
$ make demo_assemble       # 只跑第 3 步，看 x86 汇编长什么样
```

关键实现（`Makefile:151-177`）值得看的是这个"表格化输出"技巧：

```makefile
	@echo "【第 1 步 · 预处理】.c + 头文件  ->  .i   （gcc -E）"
	@$(CC) -E days/day01_compile.c -o $(BIN)/demo.i
	@wc -l days/day01_compile.c | awk '{print "    源文件   " $$1 " 行"}'
	@wc -l $(BIN)/demo.i          | awk '{print "    预处理后 " $$1 " 行  <- stdio.h 全被文本粘贴进来了"}'
```

```text
  这里有 3 个知识点叠在一起：

  ① | 管道：recipe 里的每一行都是一条 shell 命令，所以可以随便用 |
  ② $$1 ：转义后的 $1 交给 awk，awk 才能拿到"第一列"
     （写成 $1 的话 make 会把它当成变量 $1 展开成空，awk 就报错了）
  ③ `sed 's/^/    /'` : 给每一行加 4 个空格缩进，
     这是"把命令输出变成表格"的通用手法，Makefile 里用了 7 次
```

### 8.3 `demo_touch`：时间戳演示

见 §3.2 完整实测。教学价值排序第一 —— **这是整个 Makefile 里唯一一个"讲 Make 本身"的目标**。

### 8.4 `why`：依赖关系演示

见 §5.2 完整实测。它把整份 Makefile 最核心的那一行规则用 ASCII 图拆开，
并且用 `--dry-run` 让 make 亲手把它会执行的两条命令打印出来。

★ `why` 目标里的 `$$` 是本课程踩过的一个真实坑，§九 会专门讲。

### 8.5 ★ `run` / `story` / `chat` / `selftest` 与 stamp 目标

这四个目标都需要"先把 `bin/day14_inference` 编出来"。有两种写法，本课程选了更稳的第二种：

```text
  写法 A（直觉但有坑）：
  ────────────────────────────────────────────────────────
      run: bin/day14_inference
      	@./bin/day14_inference $(MODEL) -z $(TOK) -i "Once upon a time" -n 120

      坑：bin/day14_inference 这个文件可以用三种方式产生
          （$(BIN)/% 模式规则用 -O2 编、all 用 -O2 编、perf 用 -Ofast 编…）
      make 不知道你这次想用哪个。

  写法 B（本课程的选择 —— stamp 目标）：
  ────────────────────────────────────────────────────────
      run: $(BIN)/day14_inference_build
      	@./$(BIN)/day14_inference $(MODEL) -z $(TOK) -i "Once upon a time" -n 120

      $(BIN)/day14_inference_build: days/day14_inference.c | $(BIN)
      	$(CC) $(CFLAGS) -o $(BIN)/day14_inference days/day14_inference.c $(LDFLAGS)
      	@echo ""

      ★ 关键：真正的规则里没有加 $(BIN)/day14_inference 这个文件名，
        所以"用 -Ofast 编出来的那个"不会被误认为"这个目标已经做完了"。
        只有跑过这条 recipe（也就是用 $(CFLAGS) 编过一次），
        bin/day14_inference_build 这个 stamp 文件才存在。

      命名约定：stamp 目标一律加 _build 后缀，
      这样它永远不会和 14 个 dayNN_xxx 的 $(BIN)/% 目标撞名。

  ★★★ 本课程一共有三处 stamp，命名各有讲究，值得一起看：
  ────────────────────────────────────────────────────────
    位置                          名字                       谁依赖它
    Makefile:261-263              bin/day14_inference_build      run / story / chat
    Makefile:353-354              bin/day14_inference_omp_build  threads / runomp
    Makefile:62 / 468-470         bin/.build_dayNN_xxx           build / all（14 个）

    ★ 后者用 `.build_` 前缀而不是 `_build` 后缀，是因为它的"产物"根本不是
      一个有意义的东西 —— 它是一个纯标记文件，永远不会被直接执行。
      前缀形式让 `ls bin/` 一眼就能把它们和真正的可执行文件分开：

        $ ls -a bin/ | head -5
        .  ..  .build_day01_compile  .build_day02_batch  .build_day03_function
                                                  ↑ 开头是点的就是 stamp

    ★ 两种命名都达到了同一个目的：**永远不会和课程主流程的目标名撞车。**
      这正是 §8.1.1 第一次踩的坑教会我们的。
```

实测 `make story` 的真实输出：

```text
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day14_inference days/day14_inference.c -lm

============================================================
 最终成果：用纯 C 代码跑通一个 15M 参数大模型
============================================================
[Day 14] 模型 data/stories15M.bin | vocab=32000 | T=1.00 | top-p=0.90 | top-k=0 | 残差=开 | seed=1790861211
[Day 14] 未启用 OpenMP（重编译时加 -fopenmp 可开多线程）
Once upon a time, there was a little girl named Lily who loved to play outside. One day, she went to the park with her mommy and daddy. She was so excited to play on the swings and slide.
While Lily was playing, she saw a squirrel running up a tree. She thought the squirrel was so cool! But then she noticed that the squirrel was filthy and needed to take a bath.
Lily went home to her mommy and daddy and told them about the squirrel. They decided to bring some shampoo to wash the dirt away. They washed the squirrel and it was very happy. Theachieved tok/s: 78.711041

========================================================
 ★★★ 结业清单 · Day 14 Complete ★★★
========================================================
  [1/5] 模型加载      ✓  mmap 60816028 字节，12 个权重指针已就位
  [2/5] 分词器        ✓  词表 32000 条，最长词元 27 字节
  [3/5] 前向传播      ✓  6 层 × (7 次 matmul + RoPE + 注意力) + 1 次分类
  [4/5] 采样          ✓  T=1.00 top-p=0.90 top-k=0 seed=1790861211
  [5/5] 生成          ✓  推进 150 步 = 提示词 15 + 生成 135
--------------------------------------------------------
  参数量（有效）      15191712 个 float = 60766848 字节 (58.0 MB)
  文件内 float 总数  15204000（= 有效参数 15191712 + 废弃 RoPE 遗留区 12288）
  每次 forward        43 次 matmul，约 30.38 MFLOPs
  KV cache 大小       3538944 字节 = 6 层 × 256 位 × 288 维 × 4 字节 × 2
  性能                78.7 tok/s（1 线程）
```

### 8.6 ★★ `perf`：编译优化等级性能矩阵（Day 14 下午）

`Makefile:311-324`。核心是这段（**这是 Make 的"循环"**）：

```makefile
	@for lv in O0 O1 O2 O3 Ofast; do \
		case $$lv in \
			Ofast) note="-Ofast：放开所有保守假设，最快" ;; \
			O0)    note="-O0：不优化，看编译器什么都不干" ;; \
			*)     note="-$$lv：标准优化等级" ;; \
		esac; \
		printf "  %-10s " "$$lv"; \
		t0=$$(date +%s%N); \
		$(CC) -$$lv -std=c11 -o $(BIN)/perf_$$lv days/day14_inference.c $(LDFLAGS) 2>/dev/null; \
		t1=$$(date +%s%N); \
		cms=$$(( (t1 - t0) / 1000000 )); \
		tps=$$(./$(BIN)/perf_$$lv $(MODEL) -z $(TOK) -i "Once upon a time" -n 60 2>&1 >/dev/null | grep -oE "[0-9]+\.[0-9]+" | tail -1); \
		printf "%-12s %-14s %s\n" "$${cms}ms" "$$tps" "$$note"; \
	done
	@rm -f $(BIN)/perf_*
```

`Makefile:297-301` 里作者自己写了讲解，很值得读：

```text
  写法讲解（这就是 make 的"循环"）：
      for lv in O0 O1 O2 O3 Ofast; do ... done
      $$(lv)     →  转义后的 $(lv)，在 shell 里就是变量 lv
      $$^        →  在 make 里等于 $(^)，但这里在 for 循环里要转义成 $$ 给 shell
```

★ 这段同时是 **`$$` 转义（§九）** 和 **"make 没有循环，只有 shell 有循环"** 两个知识点的现场。

**实测数据 · 本机（20 核）连续跑了 4 次 `make perf`：**

```text
  等级     编译耗时 生成速度(tok/s) 说明
  ---------- ------------ -------------- ----------
  O0         133ms        19.224503     -O0：不优化
  O1         249ms        81.267218     -O1
  O2         411ms        77.124183     -O2
  O3         529ms        91.614907     -O3
  Ofast      638ms       191.558442     -Ofast：最快

  ── 第 2 次 ──
  O0         120ms        19.155844
  O1         239ms        79.514825
  O2         376ms        77.427822
  O3         520ms        97.520661
  Ofast      582ms       180.981595

  ── 第 3 次 ──
  O0         119ms        18.940610
  O1         240ms        80.163043
  O2         384ms        75.351213
  O3         553ms        93.949045
  Ofast      607ms       192.182410

  ── 第 4 次 ──
  O0         143ms        19.581812
  O1         277ms        75.159236
  O2         422ms        77.225131
  O3         599ms        96.721311
```

**四条结论（都要能自己解释）**：

```text
  结论 ① ★ 编译时间和运行时间方向相反（这是 Make 帮我做的第一件大事）
  ────────────────────────────────────────────────────────────────
      O0    编译 119~143ms    运行 18.9~19.6 tok/s     ← 编得快，跑得慢到难受
      Ofast 编译 582~638ms    运行 181.0~192.2 tok/s    ← 编得慢，跑得快 10 倍

      ★ 这正是 make perf 存在的理由：把"编译选项 → 二进制 → 速度"这条
        链路自动化了。Day 14 讲义里那张手抄的表格，现在是一条命令。

  结论 ② ★★ benchmark 有抖动，单次测量不可靠 —— 看整体趋势
  ────────────────────────────────────────────────────────────────
      -O1 的 tok/s：81.27 / 79.51 / 80.16 / 75.16
      -O2 的 tok/s：77.12 / 77.43 / 75.35 / 77.23

      前 3 次是 -O1 比 -O2 快，第 4 次反过来了。
      为什么？因为 -n 60 只生成 60 个 token，总共才 1 秒多，
      一次 CPU 频率波动 / 一次后台进程抢占就能造成 ±5% 的差别。

      ★ 正确做法：
        - 每个配置至少跑 3 次取中位数（或跑 -n 300 让样本足够长）
        - 只相信"数量级差异"：O0→Ofast 是 10 倍，这个不会骗人
        - -O1 和 -O2 在本模型上**没有可测差异**，都是 ~78±3 tok/s，
          不要因为某一次 -O1 快 5% 就下结论说 "-O1 比 -O2 好"
        - 测之前先 `make clean` 确认用的是哪个二进制（§3.5）

  结论 ③ -Ofast 快 1.8~2 倍不是白得的
  ────────────────────────────────────────────────────────────────
      -Ofast = -O3 -ffast-math -fallow-store-data-races，
      它的语义是"允许 gcc 改变浮点运算的结果"（Day 6 讲过 NaN 的事）。
      Day 14 讲义里实测过：本模型在 -n 60 下四种优化输出 md5 相同，
      但那是"恰好"——matmul 的 d 一旦变成 4096（7B 模型）就不保证了。
      ★ 所以铁律不变：benchmark 用 -Ofast，验收用 -O2。

  结论 ④ 计时用 date +%s%N（纳秒），不用 time
  ────────────────────────────────────────────────────────────────
      t0=$$(date +%s%N)   ← nanoseconds，19 位，Linux 特有
      cms=$$(( (t1-t0)/1000000 ))   ← 换算成毫秒
      ★ 因为 recipe 已经在 shell 里了，直接用 shell 的 time 关键字也行，
        但 date +%s%N 能把"编译耗时"单独摘出来变成表格里的一列，
        这正是结论 ① 要讲的东西。
```

### 8.7 ★★ `threads`：线程加速比（Day 14 下午）

`Makefile:341-346`。和 `perf` 相比，变量是**运行期**的而不是编译期的：

```makefile
	@for t in 1 2 4 8; do \
		tps=$$(OMP_NUM_THREADS=$$t ./$(BIN)/day14_inference_omp $(MODEL) -z $(TOK) -i "Once upon a time" -n 60 2>&1 >/dev/null | grep -oE "[0-9]+\.[0-9]+" | tail -1); \
		if [ -z "$$base" ]; then base=$$tps; fi; \
		spd=$$(awk -v a="$$tps" -v b="$$base" 'BEGIN{printf "%.2fx", a/b}'); \
		printf "  %-10s %-14s %s\n" "$$t" "$$tps" "$$spd"; \
	done
```

```text
  ★ 一个知识点在这里：OMP_NUM_THREADS=$$t ./程序
    这是 **shell 的"变量前缀赋值"**语法（VAR=value cmd），
    效果等同于：先 export OMP_NUM_THREADS=1，再执行 ./程序。
    必须在**同一条命令**里用 —— 这正好印证 §5.5 后果 ③
    （recipe 每行是独立的 shell，跨行 export 无效）。

  ★ 另一个知识点：base="" 的懒初始化
    if [ -z "$$base" ]; then base=$$tps; fi;
    第一次循环 base 是空的 → 记下第一档的 tok/s 当基线
    后面每档都拿自己除以 base → 这就是"相对单线程"
    awk -v a=... -v b=... 'BEGIN{printf "%.2fx", a/b}'
    （awk 的除法要显式写 a/b，写 a%b 是取模）
```

**实测数据 · 本机（20 核）连续跑了 3 次 `make threads`：**

```text
  线程数  速度(tok/s)  相对单线程
  ---------- -------------- ------------
  1          99.662162      1.00x
  2          176.646707     1.77x
  4          244.813278     2.46x
  8          388.157895     3.89x

  ── 第 2 次 ──
  1          92.043682      1.00x
  2          168.091168     1.83x
  3.19x ← 4
  4          293.532338     3.19x
  8          383.116883     4.16x

  ── 第 3 次 ──
  1          94.400000      1.00x
  2          170.028818     1.80x
  4          296.482412     3.14x
  8          202.054795     2.14x      ← ★ 严重抖动，见下
```

**结论（比 Day 14 讲义更悲观的两个发现）**：

```text
  结论 ① 加速比稳定低于线程数，且 2→4 之后收益急剧衰减
  ────────────────────────────────────────────────────────────────
      线程数    tok/s 区间（3 次实测）              加速比区间
      ─────────────────────────────────────────────────────────
        1        90.8 ~ 99.7                       1.00x
        2       168.1 ~ 176.6                       1.77 ~ 1.83x
        4       244.8 ~ 296.5                       2.46 ~ 3.19x
        8       202.1 ~ 388.2                       2.14 ~ 4.16x   ★ 极不稳定
      ─────────────────────────────────────────────────────────

      前三档（1/2/4）相当稳，第四档（8）跨度 1.9 倍 —— 说明
      "线程越多越好"这个直觉在内存带宽面前是错的。

  结论 ② ★ 8 线程那一档的抖动幅度，值得专门讲一节课
  ────────────────────────────────────────────────────────────────
      同样一条 make threads，8 线程跑出 383 / 388 / 202 三种结果。

      202 tok/s 只有 383 的 53%。原因大概是这台 20 核机器上
      同时还有别的东西在抢内存带宽（编译器、浏览器、教学投屏…）。
      也就是说：**共享机器上的多线程 benchmark 天生不可靠。**

      ★ 这就是 Makefile:348-351 那三条提示存在的意义，
        而且现在你有了数据支撑它们：
          1. 内存带宽共享 —— 4 个核抢同一条总线
          2. 线程创建与同步开销 —— 每次 parallel for 都要 fork/join
          3. 工作量太小 —— 本模型只有 43 次 matmul，拆分的粒度有限
        第 3 条尤其关键：-n 60 × 43 次 matmul，总共才几十毫秒的并行区，
        fork/join 的开销占比很高。换 -n 300 会稳得多。

  结论 ③ Make 在这里的贡献
  ────────────────────────────────────────────────────────────────
      这张表如果手敲，你要：
        ① 先决定编 -O3 -fopenmp（和 perf 里编的那几个二进制不一样，
           所以手敲时你得自己记得重新编，而且不能混）
        ② 手敲 4 行 OMP_NUM_THREADS=1/2/4/8 ./程序 ...
        ③ 手算 4 个比值，或者写个小程序算
      make threads 把这三步收成一条命令，而且它强制先编 omp 版
      （Makefile:332 的 `$(MAKE) $(BIN)/day14_inference_omp_build`），
      ★ 这一点手敲时最容易忘：你可能拿 -O2 单线程的二进制去测 4 线程，
        OpenMP 代码根本没编进去，测出来必然还是单线程速度。
```

### 8.8 `all` / `build` / `clean`：批量编译与清理

`all` 只是 `build` 的别名（`Makefile:410-412`，★ **全文件仅此一处定义**），
真正的逻辑在 `build`：

```makefile
.PHONY: all
all: build
	@echo "（all 是 build 的别名。想看差别，对比下面的 all2）"

.PHONY: build
build: $(STAMPS)                  # ← Makefile:418，展开后是 14 个 stamp 目标
	@echo ""
	@echo "全部 14 天代码编译完成，位于 $(BIN)/"
	...
```

```text
  ★ 三句话讲清 make all 现在做了什么：

    ① make all  ≡  make build（别名转发，Makefile:410-412，全文件只写了一遍）
    ② make build 依赖 14 个**独立目标**（Makefile:418 的 build: $(STAMPS)）
    ③ 这 14 个目标是 14 个 **stamp 标记文件**，由 Makefile:468-470 的
       静态模式规则生成，recipe 是 gcc + @touch   → ★ 只编译，不运行
       （机制和 ASCII 图见 §8.9）

    实测：
      $ make clean && time make all        3.38 秒    ← 14 个 stamp 目标，串行
      $ time make all                      0.00 秒    ← ★ 时间戳全命中
      $ make clean && time make -j8 all    0.69 秒    ← ★ 加速约 4.9 倍

  ★ 和"错误写法"的对照（all2）：
      $ make clean && time make all2       3.37 秒    ← 一条 recipe 包 for 循环
      $ time make all2                     3.42 秒    ← ★ 还是 14 个全编
      $ make clean && time make -j8 all2   3.47 秒    ← ★ -j 零加速

    ★ 同一份 Makefile、同样的 14 个 .c、同样的 $(CFLAGS)/$(LDFLAGS)，
      唯一的差别是"那 14 次编译在 make 眼里是 14 个目标还是 1 条 recipe"。
      完整机制见 §8.9。

  ★ 三条必须验证的行为（别只信文字）：
      $ make clean && make day01_compile < /dev/null | grep -c 今日三问
      1                    ← ★ 课程主流程：编译并运行
      $ make clean && make all 2>&1 | grep -c '^\./bin'
      0                    ← ★ build 只编译，一次程序都没跑
      $ make -n all 2>&1 | grep -c 警告
      0                    ← ★ all 只定义一处，没有"覆盖配方"的警告
```

> ★ **一个已经修掉的小毛病**（§8.1.1 的第三次踩坑，留作教材）：
>
> ```text
>   修之前，每次敲 make 都会飘两行：
>     Makefile:409: 警告：覆盖关于目标"all"的配方
>     Makefile:384: 警告：忽略关于目标"all"的旧配方
>
>   原因：all: build 这条规则在第二节和第七节各写了一遍。
>         GNU Make 用后一份、忽略前一份并警告。功能上没错，
>         但每次敲 make 都飘两行黄字，非常干扰注意力。
>
>   修法：删掉重复的那一份，★ 只在第七节保留一处（Makefile:410-412）。
>   实测：make -n all 2>&1 | grep -c 警告  →  0
>
>   ★ 记住这条通用诊断：`make -n 目标 2>&1 | grep 警告`
>     是查"同一个目标是不是写了多遍"最快的办法。
> ```

```makefile
.PHONY: clean
clean:
	rm -rf $(BIN)
	@echo "已清理 bin/"
```

```text
  clean 是全课程最值得模仿的 5 行：

  ① 必须 .PHONY     —— 否则磁盘上有个叫 clean 的文件（.gitignore？备份？）就废了
  ② 必须带 $(BIN)   —— 删哪个目录不该硬编码在三条不同的规则里
  ③ 必须回显       —— 不回显的话 make clean 之后屏幕一片空白，
                      你会怀疑到底删了没有
  ④ 用 rm -rf 而不是 rm -r：删目录必须带 -f，
                      否则目录里有 .gitkeep 之类只读文件就会卡住问你 y/n
  ⑤ 用变量而不是 rm -rf bin/*：
                      rm -rf $(BIN) 连目录本身一起删；
                      rm -rf $(BIN)/* 留下空目录、留下隐藏文件、
                      而且如果 $(BIN) 拼错一个字母，
                      rm -rf 拼错的目录是"静默成功"，你永远发现不了

  ★ 而 clean 一把删掉 bin/，也顺手把 14 个 stamp 一起清了 ——
    这是必须的：stamp 是"编过了"的证据，删了二进制却留下 stamp，
    make build 就会以为不用编，然后你 ./bin/day01_compile 就跑的是旧程序。
    （实测过：只删 bin/day* 不删 bin/.build_* 就会这样，§9.5）
```

### 8.9 ★★★ 三种批量编译写法的对比（stamp 机制，本节是全文档核心）

本课程为了教学，**故意在一份 Makefile 里保留了三种批量编译写法**。
它们编译的是同一批 14 个源文件、用的是同一组 `$(CFLAGS)` / `$(LDFLAGS)`，
唯一的差别是"那 14 次编译在 make 眼里长什么样"。

| 目标 | 依赖 | make 眼里的目标数 | 吃时间戳 | `-j` 生效 | 会运行程序 |
|---|---|---|---|---|---|
| `all2`（教学对照，错） | 顺序依赖 `\| $(BIN)` | **1 个目标** | ❌ 每次全编 | ❌ 0x | ❌ 不会 |
| `build`（`all` 是它的别名） | `$(STAMPS)` | **14 个独立 stamp 目标** | ✅ 0.00s | ✅ 约 4.9x | ❌ 不会 |
| `runday` | `$(DAYS)` | 14 个独立目标 | ✅ | ✅ | ✅ ★ 会逐个运行 |

★ 三行速记：

```text
  all2    →  1 条 recipe 里一个 for 循环   →  两样能力都没有（时间戳、-j）
  build   →  14 个 stamp 目标              →  两样都有，而且【不运行】
  runday  →  14 个 dayNN 目标              →  两样都有，而且【逐个运行】
```

---

#### ★ 先看 stamp 机制的全图（这一节的核心）

```text
                      days/day01_compile.c
                              │
                              │  （同一份源文件，两条路径都读它）
              ┌───────────────┴───────────────┐
              │                               │
              ▼                               ▼
  ┌────────────────────────┐        ┌────────────────────────┐
  │ 路径 A：课程主流程       │        │ 路径 B：只编译          │
  │ make day01_compile      │        │ make all  (= build)     │
  ├────────────────────────┤        ├────────────────────────┤
  │ Makefile:129            │        │ Makefile:62             │
  │  $(DAYS): %: $(BIN)/%   │        │  STAMPS = $(addprefix    │
  │  （静态模式规则：套名字）│        │           $(BIN)/.build_,│
  │        ↓                │        │           $(DAYS))      │
  │ Makefile:134            │        │        ↓                │
  │  $(BIN)/%: days/%.c     │        │ Makefile:468            │
  │  （模式规则）            │        │  $(STAMPS): $(BIN)/.build_%: │
  │      ↓                 │        │           days/%.c      │
  │  ① gcc -o bin/day01_…  │        │  （★ 静态模式规则）      │
  │  ② echo "已编译…"      │        │      ↓                 │
  │  ③ ./bin/day01_…  ★运行 │        │  ① gcc -o bin/day01_…   │
  │      ↓                 │        │  ② touch bin/.build_day01│
  │  产物：                 │        │      ↓                 │
  │   bin/day01_compile     │        │  产物：                │
  │   （★ 真可执行文件）     │        │   bin/.build_day01_compile│
  │                         │        │   （★ 0 字节标记文件）   │
  └────────────────────────┘        └────────────────────────┘
              │                               │
              └───────────────┬───────────────┘
                              ▼
              ★★ 两条路径共享的只有"第 ① 步 gcc"这一个动作，
                 共享的产物是 bin/day01_compile 这个文件本身。
                 ★ 它们各有各的名字、各有各的目标、
                   谁也不覆盖谁、谁也不需要压制谁。
```

★ 把这张图翻译成磁盘上的样子：

```text
  $ make clean && make all && ls -a bin/ | head -6
  .build_day01_compile    ← stamp：只被 touch 出来，0 字节
  .build_day02_batch
  ...
  day01_compile           ← 真正的可执行文件
  day02_batch
  ...

  $ file bin/.build_day01_compile
  bin/.build_day01_compile: empty        ← ★ 它不是程序，就是个"做过"的收据

  ★ 这就是 stamp 的全部含义：【用一个"做过就 touch 一下"的文件，
    代替"我到底该不该重做"这个判断本身】。
    mtime 比对照旧由 make 完成（§3.1），stamp 只是给它一个可命名的落点。
```

---

#### 写法一（错，教学对照）：`all2` —— 一条 recipe 包住 14 次编译

```makefile
.PHONY: all2
all2: | $(BIN)
	@for d in $(DAYS); do \
		echo "编译 $$d ...";
		$(CC) $(CFLAGS) -o $(BIN)/$$d days/$$d.c $(LDFLAGS) || exit 1;
	done
```

```text
  为什么不行？画给 make 看：

    make 看到的：                      make 看不到的：
    ──────────────────────────         ──────────────────────────
    目标 all2                          编译 day01_compile
      依赖 | bin                         编译 day02_batch
      recipe = 1 行                       编译 day03_function
              （一条 shell 命令）           ...
                                         ↑ 这些全发生在 recipe 内部的
                                           shell for 循环里。★ 那是 shell 的循环，
                                           make 在阶段一（§5.5）就把整份
                                           Makefile 读完了，它对
                                           "循环体会执行几次" 一无所知。

  后果有两个，都是同一个原因：
    ① days/xxx.c 一个都没作为依赖写进规则 → make 没有任何 mtime 可比
       → 什么文件都没改，make all2 也照样重编全部 14 个（实测 3.37 → 3.42 秒）
    ② -j 的并行粒度是"目标" → make 只能派出 all2 这一个
       → make -j8 all2 零加速（实测 3.47 秒）

  ★ 这个写法唯一的好处：一条命令、不用在 Makefile 里重复 14 遍。
    它是 shell 顺手写惯了的顺手写法，★ 但那不是 make 的写法。

  ★★ 注意 all2 恰好也"不会运行程序" —— 但那是蒙对的，不是设计对的：
    它的 recipe 里本来就没有 @./$@。它的问题不在运行，
    在于丢掉了时间戳和 -j 这两个能力。
```

---

#### 写法二（正确）：`build` —— 14 个 stamp 目标

```makefile
STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))    # Makefile:62（★ 必须在引用之前）

.PHONY: build
build: $(STAMPS)                                 # Makefile:418

$(STAMPS): $(BIN)/.build_%: days/%.c | $(BIN)    # Makefile:468（★ 静态模式规则）
	$(CC) $(CFLAGS) -o $(BIN)/$* $< $(LDFLAGS)
	@touch $@
```

```text
  展开后 build 那一行就是一行普通的 make 依赖：

    build: bin/.build_day01_compile bin/.build_day02_batch … bin/.build_day14_inference
            └────────────── 14 个 stamp 目标 ──────────────┘

  make 现在能做的事（阶段一全部算完，阶段二再执行）：
    ① 时间戳：对 14 个"bin/.build_xxx ← days/xxx.c"各比一次
       → 全都没变 → 一次 gcc 都不执行（实测 0.00 秒）
       → 改了 day09 一个字 → 只有 bin/.build_day09_tokenizer 重编
    ② 并行：14 个目标 → -j8 时 8 个槽位全满，谁编完谁让位（实测 0.69 秒，约 4.9x）
    ③ 增量：单独 make bin/.build_day11_attention 也照样工作（它就是个真文件目标）
    ④ ★ 不运行：recipe 是 gcc + touch，最后没有 @./$@

  ★★ 为什么不用 $(DAYS) 也不用 $(DAYS_BIN)？
  ──────────────────────────────────────────────────────
    build: $(DAYS)
      → day01_compile 是 .PHONY 目标，依赖 bin/day01_compile
      → 命中 Makefile:134 的模式规则 → gcc … 然后 ★ @./day01_compile
      → ★★ 结果：make build 会把 14 个程序【全部运行一遍】。
        Day 12 要 mmap 读 59MB 模型、Day 14 会打印几百行、
        还有好几个在等 stdin 输入 —— make build 看上去像是"卡死了"。

    build: $(DAYS_BIN)          ← ★ 名字骗人
      → bin/day01_compile 还是命中 Makefile:134 那条模式规则
      → 同样会 @./$@ ★ 同样会运行

    build: $(STAMPS)            ← ★✓ 本课程的选择
      → 命中 Makefile:468 的静态模式规则（recipe 里没有 @./$@）
      → 只编译，不运行
  ──────────────────────────────────────────────────────

  ★ 顺带回答一个常见疑问：「只写目标名不写 recipe，让 make 回退到模式规则行不行？」
    行不通 —— 显式规则没有 recipe 时，make 会回退到模式规则、照样 @./$@。
    实测证据见本节末尾的最小复现。
```

★ **"没有 recipe 的显式规则会回退到模式规则"—— 最小实测**

```makefile
  # /tmp 下 20 行，两组规则并存
  all: out/b

  out/b: b.c | out          # ★ 显式规则，但【没写 recipe】

  out/%: %.c | out          # 模式规则，最后一行会"运行"
  	$(CC) -o $@ $<
  	@echo "  >>> 模式规则最后一行：运行 ./$@"

  out:
  	@mkdir -p out
```

```text
  $ make all
  gcc -o out/b b.c
    >>> 模式规则最后一行：运行 ./out/b      ← ★ out/b 的显式规则没写 recipe，
                                               make 回退到模式规则，把"运行"也执行了

  ★★ 也就是说：
    只写  $(BIN)/day01_compile: days/day01_compile.c | $(BIN)
    这一行（没有 recipe）是【不够】的 —— make 会回退到 $(BIN)/%，照样 @./$@。

    唯一能"覆盖"掉运行行为的办法，是在显式规则里【真的写出 recipe】。
    ★ 而那条 recipe 一旦写出来，它就是【全局】生效的，
      连带把 make dayNN 的运行能力也一起覆盖掉了 —— §8.1.1 第一次踩的坑。

  ★ 教学结论（比"记住语法"重要得多）：
      在 Make 里，【新增一条更具体的规则】从来不是局部操作。
      它会改变 make 对这个目标的解析结果，而且这个改变对【所有】
      引用该目标的地方同时生效。
      而 stamp 方案之所以干净，是因为它根本不去碰别人的目标名。
```

---

#### 写法三（正确）：`runday` —— 14 个独立目标 + 逐个运行

```makefile
.PHONY: runday
runday: $(DAYS)
	@echo ""
	@echo "14 天全部编译并运行完毕。"
	@echo ""
```

```text
  它和 build 的差别【只有依赖那一个词】：
    build:  $(STAMPS)    bin/.build_day01_compile …   → 走 Makefile:468，只编译
    runday: $(DAYS)      day01_compile …             → 走 Makefile:134，编译 + 运行

  ★ 这就是"改名"带来的好处：两个目标在 Makefile 里长得几乎一样，
    读代码的人一眼就能看出它们的语义差别在哪一个字上。
    相比之下"14 条显式规则去覆盖模式规则"那种写法，
    你得读完 14 条规则才能发现 make dayNN 变了行为。
```

---

#### 三目标的实测数据对照（本机 20 核 / aarch64 / gcc 13.3.0 / Make 4.3）

```bash
$ make clean && time make all        # build（stamp 版），串行
$ time make all                      # 第二次，什么都没改
$ make clean && time make -j8 all    # build，-j8
$ make clean && time make all2       # 教学对照，串行
$ time make all2                     # 第二次
$ make clean && time make -j8 all2   # 教学对照，-j8
```

```text
   目标    -j      总耗时   相对基线   吃时间戳  -j 生效  运行程序
   ────────────────────────────────────────────────────────────────
   build   串行    3.38 s     1.00x       ✅        —       ❌
   build   串行    3.42 s       —         ✅        —       ❌   ← 复测
   build   串行    0.00 s       —         ✅ 全命中  —       ❌   ← 第二次
   build   串行    0.01 s       —         ✅ 全命中  —       ❌   ← 第二次复测
   build   -j8     0.69 s     4.90x       ✅        ✅       ❌
   build   -j8     0.68 s       —         ✅        ✅       ❌   ← 复测
   ────────────────────────────────────────────────────────────────
   all2    串行    3.37 s     1.00x       ❌        —       ❌
   all2    串行    3.42 s       —         ❌ 仍全编  —       ❌   ← 第二次
   all2    -j8     3.47 s     0.97x       ❌        ❌       ❌   ← 零加速

   复测样本（各 2~6 次）：build 串行 3.3 ~ 3.5 秒；build -j8 0.6 ~ 0.8 秒；
   all2 串行 3.3 ~ 3.5 秒；all2 -j8 3.4 ~ 3.7 秒。

   ⚠️ 计时有 ±5% 抖动（磁盘、CPU 频率、后台进程）。加速比按中位算得
      约 4.9x，按区间两端算是 4.8x ~ 5.2x。绝对值会变，
      但「build 能吃时间戳 + 能吃 -j，all2 两样都不吃」是稳定的定性结论。
```

★ **行为验证（比时间更重要的一条证据）**：

```bash
  $ make clean && make day01_compile < /dev/null | grep -c 今日三问
  1                            ← ★ 编译并运行（课程主流程完好）

  $ make clean && make all 2>&1 | grep -c '^\./bin'
  0                            ← ★ build 一次程序都没跑
  $ make clean && make all 2>&1 | grep -c '^gcc'
  14                           ← ★ 14 个 gcc，一条不少
```

```text
  ★ 把这张表读成一句话：
      差别不在 shell 怎么写循环，而在【那 14 次编译是不是 make 眼里的 14 个目标】。

      是 14 个目标 → 时间戳能比、-j 能派、能单独增量编译
      是 1 条 recipe → 两样都没有，而且 make 连"你在循环里干了什么"都看不见

  ★ 再加上第二句话（★ 这才是 stamp 方案的价值）：
      差别也不在"编译的是不是同一个文件"，
      而在【"只编译"和"编译并运行"是不是两个不同的名字】。

      同一个名字 → 只能靠规则优先级去压制，而优先级是全局的，会误伤
      两个名字   → 各走各的规则，谁也不干涉谁
```

> **答：**（随堂提问 5）那我直接写 `build: $(DAYS_BIN)` 不就行了？反正名字里也有"bin"。
>
> 不行，而且这正是**变量名不等于语义**的典型。`$(DAYS_BIN)` 展开出来是
> `bin/day01_compile` 这些**可执行文件路径**，它们命中的是 `Makefile:134`
> 那条最后一行带 `@./$@` 的模式规则 —— 所以依赖它们**同样会运行程序**。
>
> 正确姿势只有一条：`build: $(STAMPS)`，让它命中 `Makefile:468` 的
> 静态模式规则（gcc + touch，没有 `@./$@`）。
>
> ★ 记住一句话：**在 Make 里，"编译"和"运行"必须是两个不同的目标。**
> ★ 而"两个不同的目标"最可靠的实现方式，是**两个不同的名字**，
>   不是两条不同优先级的规则（§8.1.1 第一次踩的坑就是反例）。

---

## 九、Make 的常见坑（对照本课程真实踩过的）

### 9.1 ★★ 坑 1：Tab vs 空格（最高频）

见 §2.4。真实报错：

```text
Makefile:2: *** 缺失分隔符。 停止。
```

```text
  英文环境 / 老版本 make 的报错：
    Makefile:2: *** missing separator.  Stop.
```

**三个补充细节：**

```text
  ① 报错行号可能和你的直觉对不上
     因为 Make 在"找规则"的时候会往回看，
     有时它把真正出问题的那行报出来了，有时报的是它放弃的那一行。
     排查方法：$ make -d 2>&1 | head -40    看它解析到哪一步断的

  ② 有一种办法可以合法地用空格：改前缀符
     Makefile:1
         .RECIPEPREFIX = >
     之后所有 recipe 用 > 开头而不是 Tab。
     ★ 不推荐初学者用。看起来"高级"，但：
       - 所有查资料的教程、Stack Overflow 答案都用 Tab
       - 你在 VS Code 里打开会看到满屏标红
       - 混用 Tab 和 > 是重灾区

  ③ ★ VS Code 默认给 Makefile 插空格
     很多人是先在别的文件里设成"4 空格"，然后发现 Makefile 也变了。
     解决办法（在 VS Code 里做，不是改 Makefile）：
       设置 → 搜索 "insertSpaces" → 关闭
       或 settings.json 里加：
         "[makefile]": { "editor.insertSpaces": false }
     然后在打开的 Makefile 里按 Alt+Z（格式化文档），
     VS Code 会自动把所有缩进转成 Tab。
```

### 9.2 ★★ 坑 2：`$` 转义（第二高频）

**先讲清一件事：`$` 有两副面孔，而 Make 的 `$` 排在 shell 的 `$` 前面。**

```text
  规则里的一行文本，要经过两层展开：

     Makefile 里写的：            @echo "tok/s = $$RATE"

            │  第一层：Make 展开（发生在把文本交给 shell 之前）
            ▼
     shell 收到的：              echo "tok/s = $RATE"

            │  第二层：shell 展开
            ▼
     屏幕上打印的：              tok/s = 20

  ★ 所以规则永远是："先把 make 的 $ 处理掉，剩下的再交给 shell。"
    你在 Makefile 里写的每一个 $，都先被 make 看一眼。
    想让一个 $ 原样活到 shell 那一步，就写两个：$$。
```

**实测：本课程的 `why` 目标踩的就是这个坑。**

`Makefile:217-221` 里作者留了注释：

```makefile
# 演示依赖关系：为什么不会重复编译
# 注意下面用了 printf '%s\n' 而不是 echo "..."：
#     echo "$@" 里的 $@ 会被 shell 当成"位置参数"而展开成空，
#     再加上双引号被吃掉就变成了语法错误。
#     printf 的格式串用单引号，$ 和 @ 都原样保留。
```

**三种写法的真实效果（全部实测输出）：**

```makefile
t1:
	@echo "① Makefile 里写 $$@  -> make 展开成 $(@)  -> shell 看到 \"$@\""
	@echo "   结果: [$(@)]"
t2:
	@printf '%s\n' '② 想打印字面量 $$@  -> 单引号包起来'
	@printf '%s\n' "   结果: [$$@]"
t3:
	@printf '%s\n' '③ $$(shell) 是 make 的：$(shell echo hi)'
	@echo "   结果: [$(shell echo hi)]"
t4:
	@echo "④ $$(nproc) 会被 make 展开成 $$(nproc) 再交给 shell"
	@echo "   结果: [$$(nproc)]"
t5:
	@echo "⑤ 完全不转义的代价：价格 $100 -> make 看到 $$1"
	@echo "   结果: [价格 $100]"
```

```text
$ make t1 t2 t3 t4 t5

① Makefile 里写 $@  -> make 展开成 t1  -> shell 看到 "$@"
   结果: [t1]          ← ★ 你想打印的是字面量 "$@"，
                          却变成了目标名 t1（或者是目标名 "why"）
② 想打印字面量 $@  -> 单引号包起来
   结果: [$@]          ← ✅ 单引号里 shell 一个字都不展开

③ $(shell) 是 make 的：hi
   结果: [hi]          ← $(shell ...) 在【解析阶段】就执行了

④ $(nproc) 会被 make 展开成 $(nproc) 再交给 shell
   结果: [20]          ← 两层展开各干各的，互不干扰

⑤ 完全不转义的代价：价格 00 -> make 看到 $1
   结果: [价格 00]      ← ★ 你写的是"价格 $100"，
                          make 看到 $1（变量 1，没定义 → 空），
                          剩下 "00"，于是打印"价格 00"
```

**⑤ 才是真正的杀伤力所在**：`$` 不转义时 **make 一个错都不报**，
它安静地给你一个错的字符串。上面那条 `-lm` 忘了不会静默（gcc 会报错），
但 `$` 转义错了会静默 —— 和 §6.2 那个 `.PHONY` 事故是同一类错误。

### 9.3 ★★ 坑 3：`echo "$@"` 被 shell 吃掉 → 用 `printf '%s\n'`

先看 `echo` 版本到底发生了什么（实测）：

```text
$ cat > Makefile <<'MKEOF'
target_a:
	@echo "1) echo \"$$@\"        -> [$(@)]"
MKEOF
$ make target_a
1) echo ""        -> []

  过程：
     Makefile 里写   echo "$$@"
     make 展开 $$ → $，交给 shell：  echo "$@"
     shell 看到 "$@"，当成 shell 自己【位置参数】第 0 个
     规则里的 shell 是新起的进程，一个位置参数都没有
     → "$@" 展开成空
     → echo 打印空行
     ★ 注意 Make 完全不知道这件事，也不会报错
```

`printf '%s\n'` 为什么对：

```text
     Makefile 里写   printf '%s\n' '$$@'
     make 展开 $$ → $，交给 shell：  printf '%s\n' '$@'
     shell 看到 '%s\n' 是格式串（单引号，% 不展开）
     shell 看到 '$@'（单引号里，$ 原样保留）
     → 打印字面的  $@

  两条铁律：
     ① 格式串永远用单引号  'printf "%s\n"' → 改成 "printf '%s\n'"
     ② 要打印的内容里如果可能有 $，就用单引号  '...'
     ③ 顺便：echo 在不同 shell 里行为不一致（有的支持 -e，
        有的 -n 要两个参数，有的 POSIX 模式会吃掉反斜杠），
        printf 的行为是标准规定的。★ 所以本课程 Makefile 里 15 处用了 printf，
        只有需要输出中文标题的固定文案才用 echo。
```

### 9.4 ★ 坑 4：shell 的 `$` 和 make 的 `$` 是两套

一张表就够了：

```text
  你在 Makefile 里写     Make 展开成         shell 展开成          最终屏幕
  ──────────────────────────────────────────────────────────────────────
  $(BIN)                 bin/                （没有 $ 了）        bin/
  $(MODEL)               data/stories15M.bin                    data/stories15M.bin
  $$@                    $@                  "" （位置参数空）     （空）
  '@$$@'                 '@$@'               $@                  $@
  $$(nproc)              $(nproc)            20                  20
  $(shell nproc)         20   ← 解析阶段就跑   —                  20
  $$1                    $1                  ""                   （空）
  $$HOME                 $HOME               /home/wjj            /home/wjj
  $$RATE                 $RATE               20（若已 export）     20
  $100                   （空）              00                   00
  $$(lv)                 $(lv)               （shell 循环变量）      当前等级
```

**记住这条判断法**：

```text
  我想用的是 make 的能力（变量、自动变量、函数）→ 写单 $  →  $(CC)  $@  $(shell ...)
  我想用的是 shell 的能力（环境变量、命令替换、循环变量）→ 写双 $  →  $$(nproc)  $$lv  $$1
  我想让一个 $ 原样出现在屏幕上 → 写双 $ + 单引号           →  printf '%s\n' '$$@'
```

### 9.5 ★★ 坑 5：改了编译选项但没重编

见 §3.4 和 §7.4 细节 ③。复现：

```text
$ printf '1.75 65\n85\n42\n' | make CFLAGS="-O0 -g -std=c11 -Wall" day01_compile
gcc -O0 -g -std=c11 -Wall -o bin/day01_compile days/day01_compile.c -lm
   ...
$ make day01_compile                       ← 想用默认 CFLAGS 重编
make: 对“day01_compile”无需做任何事。        ← ★ 没重编
```

```text
  时间戳逻辑长这样：

      days/day01_compile.c  ──── mtime ────┐
                                          ├──▶  make 只看这一对关系
      bin/day01_compile     ──── mtime ────┘
      （bin/day14_inference_omp 更晚，但它不是依赖，make 不管）

      ✗ CFLAGS 完全不在这张图里
      ✗ CC     完全不在这张图里
      ✗ 链接进哪个 .so 完全不在这张图里

  画成一张"make 不知道的事"的清单：

     make 知道：                        make 不知道：
     ─────────────────────               ─────────────────────
     文件存不存在                        编译选项变了没
     谁比谁新                            换编译器了没
     某个变量当前是什么值                文件内容改了但 mtime 没变
     依赖图长什么样                      磁盘满了 / 权限变了
                                       上一次是不是编失败了

  ★ 解决办法（本课程的标准做法）：
      make clean && make all                    ← 全清重来，最保险
      make clean && make dayNN_xxx              ← 只清重来一个
      touch days/dayNN_xxx.c && make dayNN_xxx  ← 最轻量

  ★ 正式工程怎么解决？用"配置戳文件"：
      （这是 §十一 的内容，但值得先提一句）
      编译时把配置写进一个 bin/.config 里，Makefile 第一条规则是
      "如果 .config 里的配置和当前变量不一致，就 touch 所有源文件"。
      CMake / Meson 全都是这么干的。
```

### 9.6 坑 6：目标名和真实文件名冲突 → `.PHONY`

见 §6.2 完整实测（`make: "story"已是最新。` + `exit=0` 的假成功）。

### 9.7 ★ 坑 7：依赖没写对 → 改代码不重编

本课程 14 个 `.c` 都是**自包含单文件**（课程风格规范的硬要求），
所以依赖只要写 `days/%.c` 一个就够。但你自己写工程时一定会碰到：

```makefile
  ✗ 漏了头文件依赖：
      prog: prog.c helper.c
      	gcc -o prog prog.c helper.c
      ★ 你改了 helper.h，make 不重编 —— 因为它根本不在图里。

  ✓ 正解（本课程规模用不上，但要知道）：
      -MMD -MP 自动生成 .d 依赖文件（实测见 §十一）
  ✓ 手写也行：
      prog: prog.c helper.c helper.h config.h
  ✓ 更狠一点：图省事全写上
      prog: $(wildcard *.c *.h)
```

**一个更隐蔽的写法错误**（本课程的 Makefile 里就有一个正面例子）：

```makefile
  ✗ 用了 | 却在 recipe 里拿它当普通依赖：
      $(BIN)/%: days/%.c | $(BIN)
      	$(CC) ... $< ...          ← $< 只给 days/%.c，$^ 会带上 bin

  ✓ 本课程这样用是对的：编译命令只用 $<（第一个依赖），
    bin/ 只用来保证"目录存在"，不参与 $^
```

### 9.8 ★★★ 坑 8：批量目标里 `$(DAYS)` 和 `$(STAMPS)` 的区别（本课程真实踩到）

这两个变量展开出来都是 14 个名字，但**语义完全相反**：

```text
  DAYS      = day01_compile day02_batch … day14_inference
  STAMPS    = $(addprefix $(BIN)/.build_,$(DAYS))       # bin/.build_day01_compile …
  DAYS_BIN  = $(addprefix $(BIN)/,$(DAYS))              # bin/day01_compile …
```

```text
  依赖 $(DAYS)
    → 依赖 14 个 .PHONY 目标（Makefile:129 的静态模式规则）
    → 它们各自依赖 bin/dayNN_xxx
    → bin/dayNN_xxx 命中 Makefile:134 的模式规则
    → ★ 那条规则最后一行是 @./$@          →  会【运行】程序
    → Day 12 要 mmap 读 59MB 模型、Day 14 刷几百行、还有的等 stdin
    → 终端看上去像是"卡死了"

  依赖 $(STAMPS)
    → 依赖 14 个 stamp 标记文件
    → 命中 Makefile:468 的静态模式规则
    → recipe 是 gcc + @touch，没有 @./$@    →  ★ 只【编译】

  依赖 $(DAYS_BIN)            ← ★★ 名字骗人
    → 展开出来就是 bin/dayNN_xxx
    → 和上面第一种完全一样命中 Makefile:134
    → ★ 同样会【运行】程序
```

`Makefile:60-68` 里作者自己留了这段对照注释：

```makefile
# 14 个 stamp 目标（"只编译"的标记文件）。定义必须放在 build 之前 ——
# Make 在**解析阶段**就展开依赖列表，变量在引用之后才赋值就来不及了。
STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))

# ★ 一个容易踩的坑：DAYS 里的目标不只是"编译"，它们还会**运行程序**
#   （见第四节 $(BIN)/% 那条规则的最后一行 @./$@）
#   所以"只编译不运行"的批量目标必须依赖 stamp 清单（STAMPS），
#   而不是依赖 $(DAYS)。这个区别在第七节的 build / runday 里有对照演示。
DAYS_BIN = $(addprefix $(BIN)/,$(DAYS))
```

★ **实测对照（这三条命令是本课程"批量目标会不会误运行"的自查）**：

```bash
  $ make -n -B build  | grep -c '^\./bin'   # 0   ← build 只编译 ✅
  $ make -n -B runday | grep -c '^\./bin'   # 14  ← runday 会运行 14 个 ✅
  $ make -n -B build  | grep -c gcc         # 14  ← 而且 14 个 gcc 一个不少 ✅

  ★ 为什么要加 -B：时间戳全命中时 make -n 只打印"无需做任何事"，
    grep 出来全是 0。-B（--always-make）让它无视时间戳重新走一遍规则。
```

```text
  ★ 两个"14"在这里含义完全不同：
     runday 的 14 是"14 次运行"，build 的 14 是"14 次编译"。
     ★★ 这就是为什么必须 grep 一下 —— 光数行数根本分不出来。

  ★★ 反向事故（本课程真实发生，见 §8.1.1 第一次踩坑）：
    一度有人想靠"给 bin/dayNN_xxx 加 14 条只编译的显式规则"来解决这个坑，
    结果 ★ make day06_neuron 也跟着不再运行程序了
    （实测 make -n day06_neuron | grep -c '^\./bin' → 0），
    runday 也一起废了 —— 因为显式规则是【全局】生效的。

    ★ 所以这个坑不是"依赖写错"，而是
      【Make 里新增一条更具体的规则绝不可能是局部操作】。
      正确答案是换一个名字（stamp），而不是加一条更具体的规则。
```

| 你想要 | 依赖哪个 | 命中哪条规则 | 还需要什么 |
|---|---|---|---|
| 只编译 14 天 | `$(STAMPS)` | `Makefile:468` 静态模式规则 | 变量必须先定义后引用（§9.9） |
| 编译并逐个运行 | `$(DAYS)` | `Makefile:134` 模式规则 | 什么都不需要（这就是默认行为） |
| ~~只编译 14 天~~ | ~~`$(DAYS_BIN)`~~ | `Makefile:134` 模式规则 | ❌ 会运行程序，别用 |

★ **一条可以直接抄走的自查（5 秒）**：

```bash
  $ make -n 你的批量目标 | grep -n '^\./'
  有输出 → 你的目标会运行程序（每行一个被运行的二进制）
  没输出 → 只会编译。
```

★ 这个 grep 是本课程最值得记住的自查动作。因为"编译"和"运行"在终端上
都是一堆 gcc / 程序输出，不 grep 一下根本分不清哪个是哪个。
（§5.2 里 `make why` 目标用的就是这个思路：让 make 自己把它会下的命令列出来。）

---

### 9.9 ★★★ 坑 9：变量的定义顺序（先引用后赋值 = 空）

**这是 Make 最隐蔽的一类错误：make 一个字都不报错，`exit=0`，但什么都没做。**

#### 现场（§8.1.3 有完整推导，这里只列现象和诊断）

```makefile
  # ✗ 我写错的版本
  build: $(STAMPS)                              # 第 414 行：STAMPS 还不存在
  	@echo ""
  	@echo "全部 14 天代码编译完成，位于 $(BIN)/"
  	...
  STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))  # 第 469 行：★ 太晚了
```

```bash
  $ make -n build | grep -c gcc
  0                                              ← ★ 一条 gcc 都没有
  $ make clean && make build >/dev/null && ls -d bin
  ls: 无法访问'bin'：没有那个文件或目录           ← ★ bin/ 都没被创建
  $ echo $?
  0                                              ← ★★ 退出码 0，make 认为成功了
```

#### 为什么会这样（两阶段模型，§5.5）

```text
  Make 在【解析阶段】就把 `目标: $(变量)` 里的 $(变量) 展开掉了。
  读到 build: $(STAMPS) 那一行时 STAMPS 还没被赋值 → 展开成空
  → build: 变成一个【零依赖目标】→ make 什么都不用做。

  ★ 阶段二不会回头看第 469 行：那行它早就"读过"了。
```

#### ★ 诊断三连（30 秒）

```text
  ① make -n build | grep -c gcc
     → 0 就是空依赖。这是唯一的"诚实信号"，
       因为 make 自己的退出码和 -p 输出都会骗你。

  ② make -p | grep -A3 '^build:'
     ★★★ 最反直觉的一步：-p 显示 STAMPS【有值】，而 build 是【空的】
        STAMPS = $(addprefix $(BIN)/.build_,$(DAYS))    ← 看起来完全正常
        build:
        #  假目标 (.PHONY的前提)。
        #  对隐含规则的搜索尚未完成。                    ← ★ 依赖一个字都没有

        原因：make -p 打印的是【整个文件读完之后】的最终状态。
        那时 STAMPS 确实有值了，但 build 的依赖早就展开成空、改不回去了。
        ★ 所以"make -p 正常"不能证明变量没问题：
          -p 回答"最终状态是什么"，-n 回答"当时发生了什么"。

  ③ make --warn-undefined-variables -n build     ← ★★ 3 秒定位，还带行号
     ──────────────────────────────────────────────────────
     Makefile:417: 警告：未定义的变量"STAMPS"
     echo ""
     echo "全部 14 天代码编译完成，位于 bin/"
     ...

     ★ 正常版跑同一条命令：0 条警告。
     ★ 这条开关应该成为写 / 改 Makefile 时的默认肌肉记忆。
```

#### 铁律

```text
  ★★ 变量必须在被引用之前定义。这是 Makefile 的第一纪律，
     和 C 里"先声明后使用"是同一件事 —— 只是 Make 不给你任何报错。

  本课程的落地规矩：全部变量集中在文件第一节（Makefile:42-68），
  后面 400 多行只引用、不定义。物理上就不可能写反。
```
---

### 9.10 坑速查表（贴到显示器边上）

```text
  现象                          最可能的原因                       怎么确认
  ────────────────────────────────────────────────────────────────────────────
  *** 缺失分隔符。 停止。         recipe 用了空格而不是 Tab          cat -A 看 ^I
  *** No targets. 停止.          规则拼错了 / 变量没展开成空         make -n 看看
  覆盖关于目标"xxx"的配方          同一个目标写了两次 recipe          make -n xxx 2>&1 | grep 警告
  make: xxx 已是最新。             时间戳判断认为不用做                 make -B 强制做
  make: xxx 无需做任何事。          同上（依赖已是最新）                stat 看两个 mtime
  改了 .c 却没重编                 .c 不在依赖里 / mtime 没变         grep -n '%.c' Makefile
  改了 CFLAGS 却没重编             Make 只比文件时间                   make clean
  ★ 批量目标把程序全跑了          依赖了 $(DAYS) 而不是 $(STAMPS)   make -n 目标 | grep '^\./'
  ★ make dayNN 不运行程序了         有人给 bin/dayNN 加了显式规则       make -n dayNN | grep '^\./'
                                     覆盖了模式规则的 @./$@          （期望 1，是 0 就坏了）
  ★★ make -n 目标 一条 gcc 都没有  ★★ 变量定义在引用之后 → 依赖展开成空  make -p | grep -A3 '^目标:'
                                     （★ exit=0，不报任何错）         make --warn-undefined-variables
  ★ stamp 规则不生效               模式规则用错 / 该用静态模式规则     make -n build | grep -c gcc
  ★ make -j 零加速                并行的是一条 recipe 里的 shell 循环   make build（14 个目标）
  ★ make 第二次还是全编            目标只有 1 个，.c 没进依赖          对比 make build / make all2
  ★ "已编译完成"但 bin/ 是空的     同上：零依赖目标                    ls bin/
  ★ 删了 bin/dayNN_xxx 但 make    stamp 还在，make 看不见产物没了       rm -f bin/dayNN_xxx bin/.build_dayNN_xxx
    build 说"完成"、二进制没回来
  echo 出来的 $@ / $^ 是空的        shell 吃掉了位置参数                 换 printf '%s\n' '$$@'
  printf 打出乱码或吃掉字符         格式串用了双引号                    换单引号 'printf %s\n'
  make: *** [xxx] 错误 1           上一个 gcc 真的报错了               往上翻找第一行报错
  跑出来是旧程序                   改的不是 Makefile 依赖的那个文件      make -n 看它读哪个文件
```

★ **收工前的 4 条体检（本课程 Makefile 改完之后必须跑）**：

```bash
  $ make -n -B day01_compile | grep -c '^\./bin'           # 期望 1  主流程完好
  $ make -n -B build | grep -c gcc                         # 期望 14 build 会编译
  $ make --warn-undefined-variables -n build | grep -c 警告  # 期望 0
  $ make -n all 2>&1 | grep -c 警告                        # 期望 0  all 只定义一处
```

★ 最后一条是 stamp 方案**唯一的真实软肋**，值得单独讲清楚：

```text
  $ make clean && make all          # 编出 14 个二进制 + 14 个 stamp
  $ rm -f bin/day01_compile         # ★ 只删了二进制，stamp 还在
  $ make -n build | grep -c gcc
  0                                ← ★★ make build 什么都不做！

  $ make build                      # 真跑也一样：什么都不做，exit=0
  全部 14 天代码编译完成，位于 bin/       ← ★ 这句话现在是假话
  $ ls bin/day01_compile
  ls: 无法访问'bin/day01_compile'：没有那个文件或目录
```

```text
  ★★ 为什么？因为 stamp 规则的依赖是 days/day01_compile.c，
     【不是】bin/day01_compile。make 只看得到 .c 的 mtime 和 stamp 的 mtime，
     它完全不知道 bin/day01_compile 这个文件被谁删了。

     这就是"用一个标记文件代替产物判断"的固有代价：
     ★ 标记文件能证明"我编过"，但不能证明"产物还在"。

  ★ 三种正确的应对（按优先级）：
     ① 用 make clean（rm -rf bin，连 stamp 一起删）★ 本课程标准做法
     ② 要单独重建，就删对应的 stamp：
         rm -f bin/day01_compile bin/.build_day01_compile && make all
     ③ 或者根本别手动删 —— 需要重建时直接 touch 源文件：
         touch days/day01_compile.c && make all

  ★ 而 make day01_compile 在这个场景下【是对的】：
     $ make day01_compile
     gcc -O2 ... -o bin/day01_compile days/day01_compile.c -lm   ← ★ 它重编了
    因为 dayNN 路径的目标就是 bin/dayNN_xxx 本身，删了它 make 看得见。
    ★ 这又是一次"两个名字各自诚实"的好处。
```

---

## 十、动手练习（5 题，含答案）

> 做之前先 `make clean`，全部做完后 `make clean && make all` 收尾。
> 建议总用时 60~90 分钟。

### 练习 1 ★★☆ 给本课程的 Makefile 加一个自己的目标（不许改坏原来的）

**要求**：加一个目标 `words`，它统计 `days/*.c` 的总行数和总字节数，
并按行数从多到少列出前 5 名。

```bash
# 验收命令
$ make words
```

**思路提示**：参考 `Makefile:495-518` 的 `check` 目标（它已经在用 `wc` / `ls` / `free` 了）。
目标声明要写 `.PHONY: words`。

<details>
<summary>参考答案</summary>

```makefile
.PHONY: words
words:
	@echo "=== days/ 下各文件行数（前 5 名）==="
	@wc -l days/*.c | grep -v 总计 | sort -rn | head -5
	@echo ""
	@echo "=== 总计 ==="
	@printf "  文件数 %s\n" "$$(ls days/*.c | wc -l)"
	@printf "  总行数 %s\n" "$$(cat days/*.c | wc -l)"
	@printf "  总字节 %s\n" "$$(du -ch days/*.c | tail -1 | cut -f1)"
```

实测输出（本课程当前状态）：

```text
=== days/ 下各文件行数（前 5 名）===
   3134 days/day12_forward.c
   3011 days/day14_inference.c
   2676 days/day11_attention.c
   1874 days/day13_sampler.c
   1825 days/day09_tokenizer.c

=== 总计 ===
  文件数 14
  总行数 22974
  总字节 1.2M
```

三个必踩的坑（都属于 §九）：

```text
  ① $$(ls ...) 的双 $$ —— shell 的命令替换，不是 make 的
  ② sort -rn  —— sort -n 数字排序（不加 -n 会把 "1000" 排在 "999" 前面），
                 sort -r 反序。两个字母缺一不可。
  ③ ★ 必须先把 wc 的"总计"那一行滤掉（grep -v 总计）
     不滤的话它会排到第一行去：
        $ wc -l days/*.c | sort -rn | head -6
          22974 总计                    ← ★ 中文行在 sort 里被当字符串，
           3134 days/day12_forward.c      直接跑到最前面去了
           ...
     很多学员就卡在这里，以为 sort 坏了。
```

</details>

### 练习 2 ★★☆ 故意用空格缩进，观察报错

**要求**：在 `/tmp` 下造一个 Makefile，用 4 个空格写 recipe，跑一遍，把**完整报错**抄下来；
然后改成 Tab，再跑一遍。

```bash
# 你的操作
$ mkdir -p /tmp/tabp && cd /tmp/tabp
$ printf 'demo:\n    echo "我是空格缩进"\n' > Makefile
$ cat -A Makefile          # ← 记下输出
$ make                     # ← 记下报错
```

<details>
<summary>参考答案</summary>

```text
$ cat -A Makefile
demo:$
    echo "我是空格缩进"$        ← 没有 ^I，$ 结尾说明换行正常

$ make
Makefile:2: *** 缺失分隔符。 停止。
$ echo $?
2                          ← 退出码非 0，这点很重要

改成 Tab（用 printf 的 \t 或者编辑器）：
$ printf 'demo:\n\techo "我是 Tab 缩进"\n' > Makefile
$ cat -A Makefile
demo:$
^Iecho "我是 Tab 缩进"$       ← ^I 就是 Tab

$ make
echo "我是 Tab 缩进"
我是 Tab 缩进
$ echo $?
0
```

**再进一步（可选，加分项）**：
造一个混用的 —— 第 2 行 Tab、第 3 行空格，看 Make 报的行号是第几行。
你会发现它报的是**第一处出错的行**，后面的规则全部作废：

```text
demo:
	echo "第一行 OK"
    echo "第二行是空格"
	echo "第三行 OK"

$ make
Makefile:3: *** 缺失分隔符。 停止。

★ 虽然第 4 行是合法的，但整份 Makefile 一个目标都不认。
  这就是"两阶段模型"：解析阶段失败 → 执行阶段根本没开始。
```

</details>

### 练习 3 ★★★ 用 `make -n` 预测，再真跑一遍对比

**要求**：
1. `make -n day06_neuron` 写下你预测会发生什么（有几条命令？第一条是什么？）
2. `make -n --always-make day06_neuron` 再预测一次（和 1 比，多了什么？）
3. `make -n CC=clang day06_neuron`，预测编译器是谁
4. `make -n build | grep -c gcc`，预测这个数字
5. 真跑 `make day06_neuron < /dev/null`，和你的预测逐条对照
6. 再真跑 `make CC=clang day06_neuron`，对照第 3 条

<details>
<summary>参考答案</summary>

```text
第 1 步预测（先 make clean，所以 bin/day06_neuron 不存在）：
$ make -n day06_neuron
mkdir -p bin                                                    ← 顺序依赖先跑
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm
echo ""
echo ">>> 已编译 bin/day06_neuron ，开始运行 <<<"
./bin/day06_neuron

  ★ 5 条命令，来源只有两处：
      mkdir -p bin      ← Makefile:141-142 的 $(BIN) 规则（顺序依赖 | $(BIN)）
      gcc / echo / ./   ← Makefile:134-138 的【模式规则】$(BIN)/%: days/%.c
    ★ 注意最后那一行 ./bin/day06_neuron —— 这就是课程主流程"编译并运行"。

  ★ 另一个注意点：make -n 只影响【recipe 的执行】，
    像 $(shell ...) 这种【解析阶段】的函数它拦不住。
    所以第 1 步之前的那次 $(shell wc -l ...) 可能已经把文件读过了。

第 2 步预测（--always-make = -B）：
$ make -n --always-make day06_neuron
（和上面【完全一样】，5 条）

  ★ 原因是 -n 只打印不执行，bin/ 实际并没被建出来，所以两次看到的是同一个状态。
    ★ 真正能看出 -B 差别的是"真跑过一次之后"：这时 bin/ 已存在，
      `| $(BIN)` 这个顺序依赖在不加 -B 时不再执行（目录已在），
      加 -B 则强制重做。学员可以两种情况各试一次（§5.3）。

第 3 步预测：
$ make -n CC=clang day06_neuron
mkdir -p bin
clang -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm
...
  ★ 编译器那行变成 clang，因为命令行赋值优先级最高（§7.4）。
    ★ 结尾那几行（echo / ./）完全不变 —— 换编译器不改变目标语义。

第 4 步预测：
$ make -n build | grep -c gcc
14                                 ← ★ build 依赖 14 个 stamp（Makefile:418），
                                       每个 stamp 规则里正好一行 gcc

  ★ 反过来更有价值的一问：make -n build | grep -c '^\./'
    答案是 0 —— build 里没有任何运行行（§8.9 的 stamp 机制图）。

第 5、6 步：真跑，逐条对上。⚠️ 第 5 步之前先想清楚一件事：
  如果 bin/day06_neuron 已经是最新的，真跑 make day06_neuron 会【什么都不做】：
  $ make -n day06_neuron
  make: 对"day06_neuron"无需做任何事。
  所以要先 $ touch days/day06_neuron.c 或者 $ make clean。

  ★ 第 6 步记得把输入喂进去（Day 6 会读 stdin）：
      printf '1.75 65\n85\n42\n' | make CC=clang day06_neuron

  ★ 最后拿这 4 条当收工体检（§9.10）：
      $ make -n -B day01_compile | grep -c '^\./bin' # 1
      $ make -n -B build | grep -c gcc               # 14
      $ make --warn-undefined-variables -n build | grep -c 警告   # 0
      $ make -n all 2>&1 | grep -c 警告              # 0
```

</details>

### 练习 4 ★★★★☆ 写一个自己的 Makefile 编译 Day 6 的代码

**要求**：在 `/tmp/my6/` 下写一个**自己的** Makefile（不许复制课程 Makefile 的变量），
要求满足：

- 用 3 个自己的变量名（不叫 `CC` / `CFLAGS`，自己起名）
- 输出到 `./build/` 而不是 `bin/`
- 提供 4 个目标：`make`、`make up`、`make run`、`make mr`（clean 的缩写）
- `make mr` 能同时删掉 `build/` 和 `build/demo.i` `build/demo.s` `build/demo.o`
- 编译必须零警告

```bash
$ mkdir -p /tmp/my6 && cd /tmp/my6
$ gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o /tmp/my6/x /path/to/days/day06_neuron.c -lm   # 先确认源文件能零警告编过
$ cp /path/to/days/day06_neuron.c day06.c     # ★ 先复制一份，别去改课程的 days/
```

<details>
<summary>参考答案</summary>

```makefile
# 我自己的 Day 6 构建文件（不抄课程的变量名）
MYC     := gcc
MYOPTS  := -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter
MYLIB   := -lm
OUTDIR  := build
PROG    := $(OUTDIR)/day06
SRC     := day06.c
ARTIFACTS := $(OUTDIR)/demo.i $(OUTDIR)/demo.s $(OUTDIR)/demo.o

all: $(PROG)                 # 第一个目标 = 默认目标，所以 make 一条就够
	@echo "build 完成：$(PROG)"

up: all                     # up = update，一个别名

run: all
	@./$(PROG) 2>/dev/null | head -30

mr:                          # mr = make clean 的缩写
	rm -rf $(OUTDIR)
	rm -f  $(ARTIFACTS)
	@echo "已删除 $(OUTDIR)/ 及其全部中间产物"

$(PROG): $(SRC) | $(OUTDIR)
	$(MYC) $(MYOPTS) -o $@ $< $(MYLIB)

# 三步流水线的中间产物，交给 make 管而不是 rm 手敲
$(OUTDIR)/demo.i: $(SRC) | $(OUTDIR)
	$(MYC) -E $< -o $@
$(OUTDIR)/demo.s: $(SRC) | $(OUTDIR)
	$(MYC) -S $< -o $@
$(OUTDIR)/demo.o: $(SRC) | $(OUTDIR)
	$(MYC) -c $< -o $@

$(OUTDIR):
	mkdir -p $(OUTDIR)

.PHONY: all up run mr
```

```text
  这份答案里值得注意的四点：

  ① := 而不是 =
     := 是"当场展开"。MYOPTS 如果写成 = 而里面有 $(OUTDIR)，会晚一步才展开。
     这里内容简单，:= 和 = 效果一样，但先习惯 :=。

  ② 我用了 $(OUTDIR)/demo.i 而不是裸 demo.i
     ★ 这就是【正确】的中间产物路径写法。
       写在目标名里的路径，make 才知道去哪儿删它（make clean 的自动依赖分析）。
       如果你手敲 rm demo.i，源文件删了 .i 就永远删不掉。

  ③ | $(OUTDIR) 是顺序依赖，$(SRC) 是普通依赖 —— §5.3 的区分
  ④ .PHONY: all up run mr 放最后一行也完全可以
     （GNU Make 会先读完整个文件再解析目标，不要求声明在前）

  ★ 加分玩法：给它加一个 make howbig 目标，
    用 awk 求出 days/ 里行数最多的 3 个文件（用 $$( 而不是 $）。
```

</details>

### 练习 5 ★★★☆ 实测 `make -j` 的加速比

**要求**：写一个 Makefile，把 `days/` 下 14 个 `.c` 变成 **14 个独立目标**（只编译、不运行），
然后分别测 `串行` / `-j4` / `-j8` 的耗时，算出加速比；再解释为什么课程 Makefile 的
`all2`（教学对照目标）没有加速，而 `build`（= `all`）能加速。
最后加一问：为什么 `build` 依赖的是 `$(STAMPS)` 而不是 `$(DAYS)`？

```bash
$ mkdir -p /tmp/j14 && cd /tmp/j14
```

<details>
<summary>参考答案</summary>

```makefile
# 14 个独立目标（只编译，不运行 —— 这是 -j 能生效的前提）
MYC    = gcc
MYOPTS = -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter
MYLIB  = -lm
SRC    = /home/.../LLM.C/days
OUT    = out

NAMES = day01_compile day02_batch day03_function day04_pointer day05_load_file \
        day06_neuron day07_layer_matrix day08_load_weights day09_tokenizer \
        day10_layer_parts day11_attention day12_forward day13_sampler day14_inference
BINS  = $(addprefix $(OUT)/,$(NAMES))

.PHONY: all
all: $(BINS)

$(OUT)/%: $(SRC)/%.c | $(OUT)
	@echo "[开始] $@"; $(MYC) $(MYOPTS) -o $@ $< $(MYLIB); echo "[结束] $@"

$(OUT):
	@mkdir -p $(OUT)
```

> ★★ 注意 `BINS = $(addprefix ...)` 写在 `all: $(BINS)` **上面** ——
> 这正是 §8.1.3 那个坑。你可以把两行对调一下，
> 再跑一次 `make -n all | grep -c gcc`，亲手体会"0"是什么滋味。

```bash
for j in "" "-j4" "-j8"; do
  rm -f out/*
  label="串行  "; [ -n "$j" ] && label="$j   "
  t=$( { /usr/bin/time -f "%e" make $j all >/dev/null; } 2>&1 )
  echo "$label : ${t} 秒"
done
```

**本机真实结果（20 核，同一轮里连续测完）**：

```text
串行   : 3.57 秒
-j4    : 0.95 秒     ← 3.76x
-j8    : 0.65 秒     ← 5.49x
（-j16 : 0.61 秒     ← 5.85x）

再跑一次（文件没变）：
串行   : 0.00 秒     ← 时间戳全命中，一次 gcc 都没执行

★ 换一个时间跑，同样的 Makefile 我还量到过 3.54 / 1.03 / 0.66。
  ★ 绝对值有 ±5% 抖动是正常的，所以作业里要交【比值】而不是秒数。
    比值（3.4x ~ 5.5x）非常稳定，这才是"并行有效"的证据。
  ★ 你自己那份 Makefile 测出来的加速比一定和这里不一样，
    因为 gcc 版本、CPU、文件大小都不同 —— 交比值就对了。

★★ 第 3 问的额外加分项：把上面 Makefile 里的
     BINS  = $(addprefix $(OUT)/,$(NAMES))
     这两行对调位置（让 all: $(BINS) 出现在 BINS 定义之前），再跑：
     $ make -n all | grep -c gcc
     0
  ★ 亲眼看一次"变量定义顺序"造成的后果，比读十遍 §8.1.3 都管用。
```

**第 2 问的解释（写进作业里）**：

```text
  ★ 先更正题目：现在 make all 是【能加速】的。
    make all 只是 build 的别名，而 build 是 14 个 stamp 目标；
    旧版 Makefile 的 all 才是一锅 for 循环（现在保留成 all2）。

  课程的 Makefile 同时保留了两种写法，可以直接对照（实测，本机 20 核）：

     写法              make 眼里几个目标   串行      -j8      加速比   吃时间戳
     ──────────────────────────────────────────────────────────────────────────
     make all (=build)     14 个 stamp 目标   3.38 s   0.69 s    4.90x     ✅
     make all2              1 个目标         3.37 s   3.47 s    0.97x     ❌

  all2 是【一个目标 + 一条 recipe】，那条 recipe 里是一个 shell for 循环
  做 14 次编译。make -j 的并行粒度是【目标】，all2 只有一个目标，
  所以不管 -j4 还是 -j8 还是 -j16，make 都只能派出一个进程，
  那一个进程里再由 shell 串行地做 14 次 gcc。

  实测证据：
     $ make clean && time make all       3.38 秒
     $ make clean && time make -j8 all   0.69 秒    ← 约 4.9x
     $ make clean && time make all2      3.37 秒
     $ time make all2                    3.42 秒    ← ★ 第二次还是全编
     $ make clean && time make -j8 all2  3.47 秒    ← 零加速

  ★ 这题真正的考点不是 -j，是【两阶段模型】——
    make 在【解析阶段】就决定了"执行哪些目标"，
    它不可能知道一条 recipe 里的 shell 循环会做几次事。
    -j 只能在"目标"这一层开并行，因为它在阶段二只能看到目标，
    看不到目标内部的命令结构。

  ★ 而 build 为什么能加速、为什么第二次秒完成，也是同一个原因的两面：
    14 个独立目标 → make 在阶段一能做 14 次 mtime 比较（时间戳生效）
                 → 阶段二能派出 8 个进程（-j 生效）
    把"那 14 次编译"藏进一条 recipe，这两件事同时消失。
    完整机制见 §8.9。
```

**加分的第 3 问（★ 本课程特有的隐藏考点）**：

```text
  如果把课程的 build 改成  build: $(DAYS)   （去掉 .build_ 前缀），
  猜猜会发生什么？提示：make -n build | grep -c '^\\./bin'

  实测：14。那 14 个程序会被【全部运行一遍】。
     因为 $(DAYS) 里的 dayNN_xxx 是 .PHONY 目标，
     它们各自依赖 bin/dayNN_xxx，而 Makefile:134 的模式规则最后一行是 @./$@。

  ★★ 而且还有一个更隐蔽的"看似可行"的写法：
     build: $(DAYS_BIN)    ← 名字里明明有 bin！
     结果一样是 14。
     因为 bin/dayNN_xxx 命中的还是 Makefile:134 那条带 @./$@ 的模式规则。
     ★★ 变量名不等于语义 —— 要看 recipe 里有没有 @./$@。

  ★ 所以"只编译"的批量目标必须依赖 $(STAMPS)（stamp 清单）。
    完整的坑清单见 §9.8。

  ★★ 最后把这个坑和 §8.1.1 的三次踩坑连起来看：
    - 坑 1：想用"显式规则覆盖"来压制 @./$@
            → make dayNN 也一起不运行了（规则优先级是全局的）
    - 坑 2：换成 stamp，但规则类型用错 → make -n build 一条 gcc 都没有
    - 坑 3：STAMPS 定义写在引用之后 → 依赖展开成空，同样一条 gcc 都没有

    ★★ 三个坑的最终答案都是同一句话：
      【在 Make 里，"编译"和"运行"必须是两个不同的名字，
        而不是同一条规则上的两种优先级。】
```

</details>---

## 十一、继续学习

### 11.1 更复杂的构建系统：Make 之后是什么

```text
  Make 能做什么、不能做什么（很多人没想清楚这一点）：

  它能做的：                                       它做不好的：
  ─────────────────────────────                    ─────────────────────────────
  表达"谁依赖谁"                                     平台差异（Windows 用 nmake，
  按时间戳增量重建                                     MSVC 用 nmake / devenv）
  几百个文件的项目                                     几十个平台 × 几十种编译配置
  十几个人一起改                                     自动下载依赖
  教学/实验/脚本                                      找到系统里的库（zlib 在哪？）
  ★ 本课程 14 个文件、1 个库                            生成 IDE 工程文件

  工具链的演进（按"上手难度"排，不是按"能力强"排）：

    make            ← 你在这里
    │                1 个文件，手写规则，0 个配置
    │ 规模：< 100 文件，< 20 人
    ▼
   CMake           跨平台、自动找库、生成各平台工程文件
    │                一个 CMakeLists.txt（几十行）→ 生成 Makefile
    │                ★ 它的产物之一就是 Makefile —— 你现在学的没白学
    │ 规模：100 ~ 10000 文件，几百人
    ▼
   Meson           CMake 的现代替代品，语法是 Python 方言，写起来最舒服
    │                默认后端是 Ninja
    │ 规模：同上
    ▼
   Ninja           ★ 不是"描述项目"的，是"执行构建"的
    │                只认一个 build.ninja，所有文件内容极简，MD5 增量
    │                特点：并行调度器极强（本课程 -j4 只拿到 3.5x，Ninja 常拿满）
    │ 定位：CMake/Meson 的默认执行引擎，也可以直接手写 build.ninja
    ▼
   Bazel / Buck    跨语言、跨仓库、远程执行与缓存（大规模单体仓库的标准答案）
    │                一个 Bazel 文件可以同时描述 C++ / Java / Go / TS
    ▼
   固件/RTOS 生态   Make / Kconfig（Linux 内核自己那一套）
                     ★ 有兴趣可以去看 Linux 内核顶层那个只有 2000 行的 Makefile，
                       那是"用 Make 管理一个 3000 万行项目"的巅峰作品
```

```text
  你现在应该做的取舍：

  · 单文件 / 十几个文件 / 教学项目  →  Make。永远不要为了"更现代"上 CMake。
  · 跨平台 + 自动找库 + 多配置      →  CMake（会生成 Makefile，你的知识直接复用）
  · 想要更好的并行 + 更快的增量      →  Meson（+ Ninja）
  · Linux 内核 / 驱动               →  Make + Kconfig

  ★ 判断标准只有一条：**你的项目有几个文件、几个人改、要跑在几个平台上。**
    14 个文件用 CMake，是拿高射炮打蚊子，而且你会花两小时和
    find_package 报错较劲。
```

### 11.2 依赖管理：`-MMD -MP`

§9.7 说过"漏了头文件依赖"这个坑。gcc 有一个选项能**自动**解决它（实测）：

```bash
$ cat > m.c
#include "h.h"
int main(void){return f();}

$ cat > h.h
int f(void);

$ cat > f.c
int f(void){return 0;}

$ gcc -c -MMD -MP -o m.o m.c
$ ls *.d
m.d
$ cat m.d
m.o: m.c h.h
h.h:
```

```text
  m.d 就是 gcc 自动生成的依赖文件。两行分别是：

    m.o: m.c h.h      ← m.o 依赖 m.c 和 h.h（★ 这就是 Make 需要的全部信息）
    h.h:              ← ★ 这行是 -MP 加的"空规则"

  为什么需要第二行那个空的 `h.h:`？
    因为 h.h 是一个【被 include 的头文件】，
    如果哪天你 #include "h.h" 改成了 #include "g.h"，
    而 g.h 还没被创建 —— 旧规则里还留着 h.h: 这行，
    make 就知道"h.h 不存在，但我有办法处理（什么都不做）"，
    而不是报错说"No rule to make target 'h.h'"。
    这叫【哑规则 / dummy rule】，是 -MP 的全部意义。
    去掉 -MP 就会真的报错，坑得很隐蔽。

  怎么接进 Makefile（标准写法）：

    # 1. 编译规则里加 -MMD -MP，并指定 .d 名字
    $(BIN)/%.o: days/%.c
    	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

    # 2. 把 .d 文件包进来（-include 找不到不报错）
    -include $(BIN)/*.d

    # 3. clean 时用 $(RM) $(wildcard ...) 或直接删整个 bin/
    clean:
    	rm -rf $(BIN)

  ★ 5 秒就能装上，装上以后你再也不会因为"改了 .h 没重编"被坑。
    这也是为什么 CMake / Meson 生成的构建文件里到处是 -MMD。
```

### 11.3 交叉编译：`make CC=aarch64-linux-gnu-gcc`

Make 变量最大的价值就在这里 —— **换平台只改一行**。

```bash
$ make -n CC=aarch64-linux-gnu-gcc day01_compile
mkdir -p bin
aarch64-linux-gnu-gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day01_compile days/day01_compile.c -lm
```

```text
  交叉编译 = 在 A 机器上编出只能在 B 机器上跑的程序。
  宿主（host）  = 你现在这台        本机：aarch64
  目标（target）= 你要编给谁        上面那条命令的目标：aarch64-linux-gnu

  ★ 因为 $(CC) 是个变量，编译器从哪来完全由变量决定：
      本机 gcc          → make day01_compile
      aarch64 gcc       → make CC=aarch64-linux-gnu-gcc day01_compile
      以后要 ARM 的      → make CC=arm-linux-gnueabihf-gcc
      要 x86 Windows 的  → make CC=x86_64-w64-mingw32-gcc
      要 RISC-V 的       → make CC=riscv64-linux-gnu-gcc

    ★ Makefile 里一个字符都不用改。这就是为什么变量是工程实践的底线。

  ⚠️ 但交叉编译不是"换个 CC 就完了"，还有三件事必须一起改：

    ① 字节序 / 对齐 / 浮点格式
         ARM 默认小端、8 字节对齐；x86 是 8 字节；有些嵌入式 MCU 是 4 字节。
         → 权重要按目标机器重新转格式，不能直接拷 .bin
         → float 的处理可能不一样

    ② 工具链前缀不是只换编译器
         ld（链接器）、ar（打包）、objcopy（转二进制）都来自同一套工具链。
         所以正规做法是定义一个前缀变量，让所有工具都跟着变：

             PREFIX ?=
             CC      = $(PREFIX)gcc
             LD      = $(PREFIX)ld
             AR      = $(PREFIX)ar
             OBJCOPY = $(PREFIX)objcopy

             make PREFIX=aarch64-linux-gnu- all
         ★ 这就是变量设计的"教科书答案"：把所有会变的东西集中到一处，
           由一个 ?= 变量控制，其余全部引用它。

    ③ 头文件搜索路径
         目标机器的 libc 头文件和你的不一样。
         正解是 sysroot，不要手写一堆 -I（那是坑）：
             make CC=aarch64-linux-gnu-gcc CFLAGS="... --sysroot=/usr/aarch64-linux-gnu" all

  ★ 本课程没有交叉编译任务（14 个文件都是本机跑）。
    但你必须知道：你在 Day 1 学的"一条 gcc 命令"，
    在真实世界里是一个由 5~8 个工具组成的工具链，
    而 Make 正是用来把这堆工具的调用关系管理好的东西。
```

### 11.4 一份"自己查得到"的清单

```text
  ★ Make 没有官方教程，只有 info 手册，但够用：

    $ man make            # GNU Make 手册（很长，但"Finding Targets"那章必读）
    $ info make           # 同上，更完整
    $ make --help         # 所有命令行选项
    $ make -p             # ★ 打印 make 解析出来的【全部】变量和规则
                         #   这是排查"变量为什么是这个值"的最强工具

  ★ 三个"我想知道 make 到底怎么想"的命令（全部实测）：

    make -n  目标        它打算做什么（不执行）
    make -d  目标        它为什么这么做（打印决策过程）
    make -p              它把 Makefile 理解成了什么（打印全部内部状态）

    make -p 2>/dev/null | grep -nE "^CFLAGS"
      → 371:CFLAGS = -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter

    ★ 注意：--debug=b 只在"真的要做决定"时才说话。
      如果目标已经是最新，它只会打四行版权信息就退出，看着像"没生效"。
      配上 -B（强制全部重做）才能看到完整决策过程：

        $ make --debug=b -B day06_neuron
        GNU Make 4.3
        为 aarch64-unknown-linux-gnu 编译
        ...
        正在读入 makefiles...
        正在更新 makefile....
        更新目标....
         文件“day06_neuron”不存在。
           文件“bin/day06_neuron”不存在。
            必须重新制作目标“bin”。        ← 顺序依赖先被检查
            必须重新制作目标“bin/day06_neuron”。

  ★ 还有两个必须知道的"反 Make"工具（都实测过）：

    $ touch -d "2020-01-01 12:00:00" days/day06_neuron.c
      伪造一个旧的 mtime，用来验证"时间戳判断是不是真的在工作"。
      ★ 这是调 Makefile bug 的终极武器：让所有目标都变"旧"，
        看 make 到底还重不重做。

        # .c 设到 2020 年（比二进制旧）→ 判定"不用做"
        $ make -n day06_neuron
        make: 对“day06_neuron”无需做任何事。        ← ★ 判断逻辑生效了

        # .c 设到 2030 年（未来）→ 判定"要做"，而且 make 会警告你
        $ make -n day06_neuron
        make: 警告：文件“days/day06_neuron.c”的修改时间在未来 102599008 秒后
        gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm
        ...
        ★ 顺带记一笔：以后你看到"修改时间在未来 N 秒后"这种警告，
          就知道是某次跨机器拷贝文件或者时钟不同步把 mtime 搞坏了，
          修复就是 `touch` 一下源文件。

      做完记得 `touch days/day06_neuron.c` 把时间戳恢复成现在。

    $ make -W days/day06_neuron.c day06_neuron
      -W = --what-if：假装这个文件刚被改过，但不改它的真实时间戳。
      比 touch 干净，不用恢复现场。★ 调"改代码不重编"这类问题最方便。

        $ make -W days/day06_neuron.c -n day06_neuron
        gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o bin/day06_neuron days/day06_neuron.c -lm
        ← 即使真实 mtime 没变，make 也老老实实重编
```

### 11.5 本课程 14 天的 Make 时间线

```text
  Day 1   知道 make 是"调度员"，会用 make dayNN_xxx / make help / make clean
          跑 make demo_touch、make why，看懂时间戳和依赖图
          （本文件 §一 §二 §三 §五 §六）

  Day 1-13 每一天  敲 make dayNN_xxx。不用再想 Make 的存在，
                    它已经和 gcc 一样自然了
                    （本文件 §七 §八）

  Day 14  上午  make story —— 一次命令跑出结业成果
          下午  make perf → 编译优化等级矩阵（§8.6）
                make threads → 线程加速比（§8.7）
                make runomp → 单线程 vs 4 线程
                make -n -j8 all2 → 对比 make -j8 all，
                                想搞明白为什么 -j 对 one-recipe 目标无效（§5.5 后果 ② / §8.9）

  结业后  你已经能读懂任何一个项目的 Makefile，
          能自己写一个 15 行的，能解释"为什么 make 不重编"，
          能把 Make 的知识迁移到 CMake / Meson / Bazel。
          ★ 这就是"Day 1 学一天，用 14 天"的意思。

  ★★ 但这份讲义里最值钱的部分不在 Day 1 也不在 Day 14，
     而在 §8.1.1 —— 那个 `build` 目标先后被坑了三次：
        ① 用显式规则去"压制"模式规则的 @./$@ → make dayNN 也坏了
        ② stamp 规则没用对 → make -n build 一条 gcc 都没有
        ③ STAMPS 定义写在引用之后 → 依赖展开成空，exit=0 且不报错
        ④ all: build 写了两遍 → 每次 make 飘两行警告
     ★ 真实的错误排查过程比"正确写法"更值得反复读 ——
        因为正确写法你已经会了，而这些坑你迟早会自己踩一遍。
```

### 11.6 ★ 本课程 Makefile 的设计决策一览（改过三轮之后的最终状态）

```text
  决策 1：make dayNN  = 编译 + 运行（一条模式规则，不加额外规则）
  ──────────────────────────────────────────────────────────────
    为什么？因为这是课程主流程，学员 14 天里敲了几百次。
    ★ 代价是它和"只编译"需求天然冲突 → 逼出了决策 2。

  决策 2：只编译走 stamp（bin/.build_dayNN_xxx），不碰 dayNN 的目标名
  ──────────────────────────────────────────────────────────────
    为什么？因为在 Make 里"新增一条更具体的规则"是全局操作（决策 1 的教训）。
    ★ 只有"换名字"才是真正的局部操作。

  决策 3：stamp 规则用**静态模式规则**，不用普通模式规则
  ──────────────────────────────────────────────────────────────
    为什么？因为 stamp 目标名 bin/.build_xxx 会被课程主流程的
    $(BIN)/% 模式规则误匹配（主干 = .build_xxx）。
    静态模式规则把这层映射钉死，免疫（§8.1.2 的实测 B）。

  决策 4：所有变量集中在文件第一节（Makefile:42-68）
  ──────────────────────────────────────────────────────────────
    为什么？因为变量在解析阶段展开，先引用后赋值得到空（§8.1.3）。
    ★ 物理上集中 = 不可能写反。

  决策 5：all 只在第七节定义一处
  ──────────────────────────────────────────────────────────────
    为什么？因为同一个目标写两遍 recipe，make 每次都警告（§8.1.1 第三次踩坑）。

  ──────────────────────────────────────────────────────────────
  ★ 这 5 条决策的共同主题只有一句：
        【在 Make 里，"命名"比"覆盖"可靠，"顺序"比"补救"可靠。】
```

---

## 附录：本文所有实测命令清单（可逐条重跑）

```bash
cd /home/wjj/Desktop/教学/longcheng/LLM.C

# ——— ★★★ 收工体检：这 4 条每次改 Makefile 都要跑（§9.10）———
make -n -B day01_compile | grep -c '^\./bin'              # 期望 1   主流程会运行
make -n -B build | grep -c gcc                            # 期望 14  build 会编译
make --warn-undefined-variables -n build | grep -c 警告   # 期望 0   §8.1.3
make -n all 2>&1 | grep -c 警告                           # 期望 0   all 只定义一处

# —— 基础 ——
make                        # = make help
make clean
make day01_compile < /dev/null   # ★ 编译并运行（课程主流程）
make all                    # = make build，只编译全部 14 天
make build                  # 14 个 stamp 目标，时间戳 + -j 都生效
make runday                 # ★ 编译并逐个运行（会真的跑 14 个程序）
make all2                   # ⚠️ 教学对照的错误写法，别在项目里用
make check                  # 最后一步会跑 Day 1，需要输入
make story                  # 跑两个故事，约 10~20 秒

# —— Day 1 的四个演示目标 ——
make demo_pipeline
make demo_preprocess
make demo_assemble
make demo_touch             # ★ 时间戳
make why                    # ★ 依赖关系

# —— 变量覆盖与 dry run ——
make -n day01_compile
make --dry-run --always-make day01_compile
make -n CC=clang day01_compile
make -n CFLAGS="-O0 -g" day01_compile
printf '1.75 65\n85\n42\n' | make CC=clang day01_compile          # 真的用 clang 编
printf '1.75 65\n85\n42\n' | make CFLAGS="-O0 -g" day01_compile  # 然后再 make day01_compile 看它不重编

# —— 性能（Day 14）——
make perf                   # 约 10 秒
make threads                # 约 20 秒
make runomp

# —— 并行 + 批量编译三写法对照（核心实测，§8.9）——
make clean && time make all          # build，串行：14 个 stamp 目标
time make all                        # 第二次，什么都没改：时间戳全命中
make clean && time make -j8 all      # ★ 真加速
make clean && time make all2         # 教学对照，串行
time make all2                       # 第二次：仍然全编（不吃时间戳）
make clean && time make -j8 all2     # ★ 零加速
#   实测（本机 20 核，两轮各一次）：all 3.38s → 0.00s；-j8 all 0.69s（约 4.9x）；
#                                   all2 3.37s → 3.42s；-j8 all2 3.47s（零加速）
#   ⚠️ 计时 ±5% 抖动；绝对值会变，比值（≈4.9x）是稳定的结论

# —— 三种批量写法会不会运行程序（★ 5 秒自查，§9.8）——
make -n -B build  | grep -c '^\./bin'     # 0  = build 只编译 ✅
make -n -B build  | grep -c gcc           # 14 = 14 个 gcc 一个不少 ✅
make -n -B runday | grep -c '^\./bin'     # 14 = runday 逐个运行 ✅
make -n -B day06_neuron | grep -c '^\./bin' # 1 = 课程主流程会运行 ✅

# —— stamp 机制的软肋：删了二进制但 stamp 还在（§9.10）——
make clean && make all >/dev/null
rm -f bin/day01_compile
make -n build | grep -c gcc            # ★ 0 —— make 看不见产物没了
rm -f bin/day01_compile bin/.build_day01_compile && make -n build | grep -c gcc   # 1 ✅
#   （这一条故意不加 -B：正因为时间戳命中才是这个现象）

# —— 变量定义顺序（§8.1.3，§9.9）——
make -p | grep '^STAMPS'               # 看变量的值（★ 正常时这里看不出问题）
make -p | grep -A3 '^build:'          # ★ 看 build 展开后的依赖（应该是 14 个 stamp）
make --warn-undefined-variables -n build    # ★ 3 秒定位"先引用后赋值"

# —— 静态模式规则 vs 普通模式规则（§8.1.2，自行复现）——
# 见 §8.1.2 里 /tmp/mkrepro 那两份 Makefile.plain / Makefile.static

# —— 两阶段模型 ——
make --debug=b day06_neuron     # 只打印决策，不执行
cd /tmp/mini2 && make -d        # 看"正在读入 makefiles"和"更新目标...."的分界

# —— .PHONY 冲突（会在项目根目录造文件，做完立刻删）——
touch story && make -n story && rm -f story       # 有 .PHONY：正常
sed 's/^\.PHONY: story$/#/' Makefile > /tmp/np.mk
touch story && make -n -f /tmp/np.mk story && rm -f story   # 无 .PHONY：已是最新，exit=0
```

```text
  ════════════════════════════════════════════════════════════════
   ★ 全部跑完收工：  make clean
  ════════════════════════════════════════════════════════════════
```