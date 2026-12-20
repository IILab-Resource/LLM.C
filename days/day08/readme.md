# 第 8 天 · 参数怎么进到内存里

> **一句话目标**：磁盘上那 60MB 只是一串裸字节，没有任何一个数字带着名字。
> 今天要回答三件事：这些字节**长什么样**（7 个 int + 15,204,000 个 float）、
> **怎么进到内存里**（`read` 要拷两次，`mmap` 零拷贝）、
> **怎么变成能用的矩阵**（用一个指针游标切出 12 个语义指针），
> 最后手算核对 `15,204,000` 这个参数量。

 
---

## 一、为什么要学这个 

今天按五步走：**① 是什么 → ② 为什么需要 → ③ 为什么是这种形式 → ④ 用 C 手写 → ⑤ 在整体流程里的位置**。

### 1.1 ① 是什么：磁盘上那 60MB 到底长什么样

Day 5 我们已经打开过一次 `data/stories15M.bin`，当时只读了开头 28 个字节。
今天把整件事补齐——**这个文件里没有一个字节是多余的，也没有一个数字带着名字**：

```text
  字节 0 ────── 27              字节 28 ─────────────── 文件末尾
  ┌──────────────────┬──────────────────────────────────────────┐
  │ 7 个 int = 28 字节│ 15,204,000 个 float，一个挨着一个       │
  │ Config「身份证」  │ 嵌入表 / RMSNorm / 权重矩阵 / 全在里面   │
  └──────────────────┴──────────────────────────────────────────┘
     dim hidden    ┌── 没有目录
     n_layers      ├── 没有名字
     n_heads       ├── 没有长度字段
     n_kv_heads    ├── 没有对齐填充
     vocab_size    └── 没有压缩头
     seq_len
```

开头的 7 个 `int` 是模型超参数；剩下的 60,815,996 字节全是 4 字节小端 `float`，
**没有一个字节浪费在"格式信息"上**。

> **★ 于是今天的问题就变得非常具体了：**
> 文件里有 1520 万个数字，但没有一个数字带着名字。
> 哪个是嵌入表？哪个是第 3 层的 `wq`？全靠开头那 7 个 `int` 推出来。
> 我们要做的，就是把这条"裸字节流"翻译成"12 个有名字的矩阵"。

### 1.2 ② 为什么需要：为什么不能一股脑 `read` 进来

最直白的做法是：申请 60MB 堆内存，`read()` 一次，读完就能用。哪里错了？

```text
    文件（磁盘 / page cache）            进程堆内存
    ┌──────────────────────────┐        ┌──────────────────────────┐
    │ 00 01 02 03 ... 59 5A    │ read() │ w0 w1 w2 w3 ...           │
    │ ...                      │ ─────> │ ...                       │
    └──────────────────────────┘ 拷贝   └──────────────────────────┘
          ↑                              ↑
     数据在这里                       又复制一份
    （本来就有）                    （再占 58MB）
```

三个具体代价：

1. **内存占用翻倍**：页缓存里本来就有一份，再往用户空间拷一份，峰值内存 ×2。
2. **多等 60MB 的 memcpy**：按 10GB/s 也要 6 毫秒，而程序启动时你什么都还没干。
3. **变量偏移没法用指针算术**：`read` 进来的是"数据"，要访问第 3 层的 `wq`
   还是得 `w + 496320` 这样算，和直接映射没有区别。

`mmap` 换了个思路：**不拷数据，只在进程的虚拟地址空间里贴一张标签**，
说"这段地址对应文件的前 60,816,028 个字节"。详见 §3.1。

### 1.3 ③ 为什么是这种形式：为什么一个 `float*` 游标就够

假设你已经用 `mmap` 拿到了整块内存的基址 `data`。接下来的问题是：
**怎么从这一块里切出 12 个矩阵？**

很多人的第一反应是 `malloc` 12 块：

```text
  ✗ 直觉（12 块互不相干的内存）

  [嵌入表 36MB]        [wq 2MB]         [w1 5MB]      ...
  ██████████████████  ████████████     █████████████
  malloc()           malloc()         malloc()


  ✓ 事实（1 块内存的 12 个切片）

  ████████████████████████████████████████████████████████████████████████
  ↑            ↑        ↑                    ↑                          ↑
data+0     +9216000  +9217728              +11210112              +15191424
  嵌入表     rms_att    wq                    w1                  rms_final
```

**这块内存从头到尾只有一份**。`mmap` 一次，12 个指针全部指向它的不同位置——
这就是"零拷贝"的字面含义，一个字节都没有复制。
于是实现方式自然就定下来了：**一个指针从头走到尾，路上每到一个关键位置就"截"一个指针出来，给它起个名字**。
这正是 §3.3 的"偏移量游标模式"，也是今天最值得记住的一个技巧。

顺带解释一个后面一定会遇到的困惑：Day 12 的 `forward()` 里有这么两行——

```c
float* forward(Transformer* transformer, int token, int pos) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
```

`w->wq` 是什么？它不是数组，是**一个指针**。指向哪里？
指向文件第 36,870,940 个字节。今天不搞清楚它，后面 6 天的每一行都在读天书。

### 1.4 ④⑤ 用 C 手写之后，它在整体里的位置

手写出来其实只有五行主线（`§3.1`）：

```
  open(path)  →  mmap(...)  →  【ptr 游标切 12 段】  →  munmap(...)  →  close(fd)
```

拼起来之后，今天的东西在整体流程里的位置是这样的：

```text
  data/stories15M.bin  (60MB，一串裸字节)
            │
            ▼  ★ 今天：Day 8 —— 贴标签 + 切名字
       ┌──────────────────────────────────────────────┐
       │  Config        { dim=288, n_layers=6, ... }  │  ← 7 个 int
       │  权重指针 ×12   全部指向同一块映射区          │
       └──────────────────────────────────────────────┘
            │
            ├─► Day 12  forward() 拿 w->wq 去做矩阵乘
            └─► Day 14  整个推理程序的第 1 步：把这 60MB 装进来
```

到今天为止，"神经网络就是几千万个 `float`"这件事，已经**彻底没有神秘感**了。

### 1.5 一个提前预警：文件格式不是你能改的

文件末尾有一段 `freq_cis_real` / `freq_cis_imag`，共 12,288 个 float（49KB）。
**代码一行都没读。** 学员看到这里的第一反应通常是："这没用，删掉！"

删了就完了。`wcls` 会指向一堆随机数据，输出全是乱码，而且**不崩溃**。

今天先把这条记下来（§3.6 会详细讲）：**读一个已经定好的格式，不兼容就跳过，不要"顺手优化"。**

---

## 二、必备知识速查

### 2.1 `Config`：7 个 int = 28 字节

```text
  文件偏移  0    4     8     12    16    20    24
           ┌────┬─────┬─────┬─────┬─────┬─────┬────┐
           │dim │hid  │ L   │ H   │n_kv │vocab│seq │
           └────┴─────┴─────┴─────┴─────┴─────┴────┘
           288  768   6     6     6    32000 256

  sizeof(Config) = 7 × sizeof(int) = 7 × 4 = 28 字节
```

**注意是 28 不是 24**——很多资料漏算 `seq_len`。Day 5 已经踩过一次。

### 2.2 `stories15M.bin` 的实测数据

| 项目 | 值 |
|---|---|
| 文件大小 | 60,816,028 字节（≈ 58 MB） |
| Config 头 | 28 字节 |
| 权重区 | 60,816,000 字节 = 15,204,000 个 float |
| dim | 288 |
| hidden_dim | 768 |
| n_layers | 6 |
| n_heads | 6 |
| n_kv_heads | 6 |
| vocab_size | 32000（**正数** → 权重共享） |
| seq_len | 256 |
| head_size = dim/n_heads | **48** |
| kv_dim = dim·n_kv_heads/n_heads | **288** |
| kv_mul = n_heads/n_kv_heads | **1**（GQA 未生效） |

### 2.3 POSIX 四件套

```c
#include <fcntl.h>      /* open / O_RDONLY */
#include <unistd.h>     /* close */
#include <sys/mman.h>   /* mmap / munmap / MAP_PRIVATE / PROT_READ / MAP_FAILED */

int fd = open(path, O_RDONLY);                    /* ① 打开 */
void* p = mmap(NULL, len, PROT_READ,              /* ② 映射 */
               MAP_PRIVATE, fd, 0);
  munmap(p, len);                                   /* ③ 解除 */
  close(fd);                                        /* ④ 关闭 */
```

> **⚠️ Windows**：这四件套原生 Windows 并不都有（MSVC 缺全部，MinGW 缺 `mmap`）。
> 请用 WSL2 跟课；完整的 API 对照和坑见文末**附录 A**。

### 2.4 `MAP_FAILED` 不是 `NULL`

```c
  mmap 失败返回的不是 NULL，而是 (void*)-1：

      void *data = mmap(...);

      if (data == NULL) {           /* ✗ 永远拦不住！ */
          fprintf(stderr, "失败\n");
      }

      if (data == MAP_FAILED) {     /* ✓ 正确 */
          fprintf(stderr, "失败\n");
      }

  为什么？因为 0 和 -1 是两个完全不同的地址。
  0 是"空指针"，内核不会用它表示 mmap 失败。
  MAP_FAILED 定义在 <sys/mman.h> 里，值就是 (void*)-1。
```

> **⚠️ Windows 正好相反**：`MapViewOfFile` 失败时返回 `NULL`。所以"不能只判 NULL"
> 这条结论只在 POSIX 上成立——换平台必须重新对照文档（见附录 A）。

### 2.5 内存页与页对齐

```text
  mmap 的地址和长度必须是【页】的整数倍。
  Linux 上通常是 4096 字节。

  文件大小        = 60,816,028 字节
  向上对齐到页     = ceil(60816028 / 4096) × 4096
                   = 14848 × 4096 = 60,817,408 字节
  差额            = 1,380 字节（最后一个不满的页）
                   ↑ 访问这一段会收到 SIGBUS 信号

  所以"映射两次量出的距离"是 60,817,408，不是 60,816,028。
```

### 2.6 `unsigned long long` 防溢出

```c
  /* 切权重时参与乘法的那一项，先提升到 64 位 */
  unsigned long long n_layers = p->n_layers;

  为什么必须写？13B 模型：
      n_layers=40, dim=5120, hidden_dim=13824
      40 × 5120 × 13824 = 2,829,619,200
                                 ↑ 超过 INT_MAX = 2,147,483,647

  int 溢出在 C 里是【未定义行为】：
      gcc 可能直接把这个乘法优化掉，程序不崩溃，
      但后面所有指针全错，最终以"输出乱码"的形式爆炸。
```

### 2.7 负 `vocab_size` 是暗号

```text
  文件里只存了一个 vocab_size，没有"是否共享权重"这个字段。
  于是约定：

      vocab_size > 0  →  输入嵌入和输出分类器【共享】同一份权重
      vocab_size < 0  →  不共享，文件末尾有独立的 wcls

  代码：
      int shared_weights = config->vocab_size > 0 ? 1 : 0;   ← 先用符号
      config->vocab_size = abs(config->vocab_size);          ← 再去掉符号

  ★ 顺序不能反！先 abs 了就看不出正负了。

  stories15M 存的是 +32000，所以 wcls == token_embedding_table，
  同一个地址，省下 36,864,000 字节（35.2 MB）。
```

---

## 三、核心概念详解

### 3.1 `read()` 与 `mmap()`：复制 vs 贴标签

**`read()` 路线**

```text
   文件（磁盘 / page cache）            进程堆内存
   ┌──────────────────────────┐        ┌──────────────────────────┐
   │ 00 01 02 03 ... 59 5A    │ read() │ w0 w1 w2 w3 ...           │
   │ ...                      │ ─────> │ ...                       │
   └──────────────────────────┘ 拷贝   └──────────────────────────┘
             ↑                              ↑
        数据在这里                       又复制一份
       （本来就有）                    （再占 58MB）

  代价：① 内存占用 ×2
        ② 58MB 的 memcpy，按 10GB/s 也要 6 毫秒
```

**`mmap()` 路线**

```text
   文件（磁盘 / page cache）            进程虚拟地址空间
   ┌──────────────────────────┐        ┌──────────────────────────┐
   │ 00 01 02 03 ... 59 5A    │ mmap() │ data[0] data[1] ...      │
   │ ...                      │ ─────> │ data[2] ...              │
   └──────────────────────────┘ 贴标签 └──────────────────────────┘
                            （零字节拷贝）

  好处：① 零拷贝，mmap 调用本身几十微秒
        ② 内存占用 ×1（虚拟地址免费，物理页用时才分配）
        ③ 天生随机访问：data[i] 就是文件第 i 个字节
```

**关键澄清**：`mmap` 立刻完成 ≠ 58MB 立刻都在内存里。

```text
  mmap 的"按需分页"：

    mmap() 返回 ────────► 虚拟地址区间已经划好
                            但物理页还没分配！

    你第一次读 data[0] ─► 缺页中断（page fault）
                            ↓
                         内核现在才把第 1 页从磁盘读进物理内存
                            ↓
                         返回 0x...

    所以真正的开销在你【碰到数据的时刻】，不在 mmap 调用本身。
    day08 的演示 1 会实测这个时间差。
```

### 3.2 fd 和虚拟内存区：两个独立的生命周期

这是本文件最容易搞混的地方。

```text
   open(path, O_RDONLY)  ──►  fd = 3
                                  │
                                  │   ┌─────────────────────────────────┐
                                  ├──►│ 进程文件描述符表的第 4 格      │
                                  │   └─────────────────────────────────┘
                                  │              │
                                  │              ├─► close(fd)：把这格标记成空
                                  │              │   ★ 已经建立的映射【不会失效】
                                  │              │     （POSIX 明确规定的行为）
                                  │              ▼
                                  │        munmap(data, size)
                                  │              │  把那段虚拟地址还给操作系统
                                  ▼              ▼
     进程地址空间 ┌───────────────┐   文件在磁盘 / page cache 里始终存在
                 │ 0x7f... 映射区 │  ← munmap 撤销的是"映射"，
                 └───────────────┘     不是"文件"，文件一个字节都不会变
```

**两个常见误解**

| 误解 | 真相 |
|---|---|
| "close 了 fd，映射就失效了" | 错。POSIX 明确规定 `mmap` 之后 fd 可以立刻关闭 |
| "`munmap` 会删掉文件" | 错。它只解除地址映射，不动磁盘内容 |

**为什么必须 `munmap`**

1. `mmap` 划出的是进程虚拟地址空间里的一块区域。不 `munmap`，这块地址永远被占着。加载一次占 58MB 虚拟地址，反复加载 100 次就地址空间耗尽了。
2. valgrind 追踪的是"进程向操作系统要过的内存"。`mmap` 要了一块它就记一笔，没有 `munmap` 就永远没有对应的"还"，于是报泄漏。

```bash
  # 验证方法：今天的代码写对了，valgrind 会输出 0 errors
  valgrind --leak-check=full ./day08
  # 如果看到 "still reachable" / "definitely lost" 里有 mmap 相关项，
  # 就是忘了 munmap。
```

### 3.3 `memory_map_weights`：偏移量游标模式

本文件的心脏。核心只有一句话：

> **让一个叫 `ptr` 的指针从内存开头一路"走"到尾，每到一个关键位置就"截"一个指针出来，给它起个语义名字。**

```text
  ptr ──► [emb 9,216,000 个]
           │
           ├─ w->token_embedding_table = ptr   ← 截一个！名字叫"嵌入表"
           │  ptr += vocab_size * dim          ← 走 9,216,000 步
           ▼
         [rms_att 1,728 个]
           │
           ├─ w->rms_att_weight = ptr
           │  ptr += n_layers * dim
           ▼
         [wq 497,664 个] ...
```

这个模式和 Day 7 学的 `w[i*n+j]` 是**同一个思想的两个尺度**：

| 尺度 | 写法 | 作用 |
|---|---|---|
| 一层矩阵内部 | `w[i * n + j]` | 按二维索引定位一个元素 |
| 整个文件内部 | `ptr += n_layers * dim * hidden_dim` | 按块偏移定位一个切片 |

今天学的这行 `ptr +=` 就是把 Day 7 的偏移公式套到了 1520 万个元素上。

### 3.4 `stories15M.bin` 的完整内存排布

```text
  字节偏移              float 下标      内容                        个数         字节数
  ───────────────────────────────────────────────────────────────────────────────────────
  0                     ─              Config（7 个 int）            7           28
  ───────────────────────────────────────────────────────────────────────────────────────
  28                    0              token_embedding_table       9,216,000    36,864,000
                                          (32000 词 × 288 维)           占 60.62%
  36,864,028            9,216,000      rms_att_weight              1,728        6,912
                                          (6 层 × 288)
  36,870,940            9,217,728      wq                          497,664      1,990,656
  38,861,596            9,715,392      wk                          497,664      1,990,656
  40,852,252            10,213,056     wv                          497,664      1,990,656
  42,842,908            10,710,720     wo                          497,664      1,990,656
  44,833,564            11,208,384     rms_ffn_weight              1,728        6,912
  44,840,476            11,210,112     w1                          1,327,104    5,308,416
  50,148,892            12,537,216     w2                          1,327,104    5,308,416
  55,457,308            13,864,320     w3                          1,327,104    5,308,416
  60,765,724            15,191,424     rms_final_weight            288          1,152
  ───────────────────────────────────────────────────────────────────────────────────────
  60,766,876            15,191,712     freq_cis_real（已废弃）      6,144        24,576
  60,791,452            15,197,856     freq_cis_imag（已废弃）      6,144        24,576
  ───────────────────────────────────────────────────────────────────────────────────────
  60,816,028            15,204,000     文件结束

  合计 15,204,000 个 float × 4 字节 + 28 字节头 = 60,816,028 字节 ✓

  ★ wcls：不占空间！vocab_size = +32000 > 0 → 权重共享
          wcls 就是 token_embedding_table 的同一个地址（data + 0）
```

**参数量分布**

```text
  权重                       float 个数     占比
  ─────────────────────────────────────────────────
  token_embedding_table        9,216,000    60.62%   ← 词表占了六成
  wq / wk / wv / wo 各         497,664       3.27%   ← 注意力 13.09%
  w1 / w2 / w3 各             1,327,104       8.73%   ← FFN 26.20%
  rms_att / rms_ffn           1,728          0.01%
  rms_final_weight              288          0.00%
  RoPE 遗留区                  12,288        0.08%
  ─────────────────────────────────────────────────
  合计                        15,204,000   100.00%

  ★ 三块大的：嵌入表 60.6%、FFN 26.2%、注意力 13.1%。
    Day 12 优化性能时，重点就是这三块。
```

### 3.5 `wq` 内部的三维排布

`wq` 的 shape 是 `(n_layers, dim, n_heads*head_size)` = `(6, 288, 288)`。行优先摊平后：

```text
  wq[l][i][j]  ≡  wq[l * 288 * 288 + i * 288 + j]

  wq ──► ┌─────────────────────────────┐ l=0 第 0 层
         │ wq[0][0][0..287]   第 0 个输出神经元  ┐ 288 个 float 连续
         │ wq[0][1][0..287]   第 1 个输出神经元  │
         │ ...                              │      共 288 行 = 82,944 个 float
         │ wq[0][287][0..287] 第 287 个         ┘
         ├─────────────────────────────┤ l=1（偏移 82,944）
         │ ...                     │ ...  依次类推，共 6 层
         └─────────────────────────────┘ 结束于 497,664

  三级偏移展开：
      l  →  l * 288 * 288      跳过前 l 层
      i  →  i * 288            跳过前 i 行
      j  →  j                  第 j 个权重

  为什么 dim = n_heads*head_size = 288？
      stories15M 是标准 MHA（n_kv_heads == n_heads），每个头都要完整的 288 维。
      7B 模型是 GQA：n_kv_heads=2, head_size=128, dim=4096
          wq: (32, 4096, 128*32=4096)  → 输出 4096 = 输入 4096
          wk: (32, 4096, 128*2=256)    → 输出 256 << 输入 4096，这就是省显存的地方
```

### 3.6 RoPE 遗留区：为什么跳过而不是删掉

```text
  跳过它们的那两行：

      ptr += p->seq_len * head_size / 2;   // skip what used to be freq_cis_real
      ptr += p->seq_len * head_size / 2;   // skip what used to be freq_cis_imag

  这段数据算出来：256 × 48 / 2 = 6,144 个 float × 2 = 12,288 个 float = 49,152 字节

  【三个必须跳过的理由】

  ① 文件格式兼容
     早期版本的权重导出工具把预计算的旋转频率（cos/sin）存进了文件。
     现在改成 pos 到达时现算（Day 10 讲 RoPE），这块数据成了没人读的死数据。
     ★ 但文件格式不能改——改了所有已发布的 .bin 权重全部作废。
       这就是"读别人定的格式，不兼容就跳过，不要改造"。

  ② 指针必须走到正确的位置
     不跳过它们，ptr 停的地方就错了。
     wcls 会被指向一堆垃圾数据，输出全是随机数，而且不崩溃。

  ③ 它是一个"向后兼容的锚点"
     如果将来又有新的废弃字段，还是同样的处理方式：
     在 memory_map_weights 里加一行 ptr += ...。
     这个函数的"职责"就明确为："把文件从头到尾走一遍，途中命名每一段"。
```

---

## 四、代码精读（`day08_load_weights.c` 逐段讲解）

### 4.1 第 1 段：read vs mmap 的概念铺垫

纯粹的注释块，包含两张 ASCII 图（复制一份 vs 贴标签）和页对齐说明。

**为什么放在代码最前面**：因为 `mmap` 的行为和 `malloc` 差别太大，不先建立"虚拟地址"这个心智模型，后面每一行都会觉得魔法。

### 4.2 第 2 段：`Config`

```c
typedef struct {
    int dim;         /* 隐藏状态维度 */
    int hidden_dim;  /* FFN 隐藏维度 */
    int n_layers;    /* 层数 */
    int n_heads;     /* 注意力头数 */
    int n_kv_heads;  /* KV 头数 */
    int vocab_size;  /* 词表大小（负值是暗号） */
    int seq_len;     /* 最大序列长度 */
} Config;
```

**关键点：字段顺序绝对不能改。** `fread` 是按内存里的字节顺序读的，字段顺序一变，读出来的值全部错位，而且**程序不会报错**。

```bash
  # 验证字段顺序（不用写代码就能看）
  od -A d -t d4 -N 28 data/stories15M.bin
  # 预期：
  #    0   288
  #    4   768
  #    8     6
  #   12     6
  #   16     6
  #   20  32000
  #   24   256
  #   28  <EOF>
  #
  # ★ 少读了 4 个字节：只给了 -N 28，应该是 7 个 int 而不是 6 个。
  #   这就是 seq_len 容易漏的原因。
```

### 4.3 第 3 段：`TransformerWeights`

```c
typedef struct {
    float *token_embedding_table;   /* (vocab_size, dim)          */
    float *rms_att_weight;          /* (n_layers, dim)            */
    float *rms_ffn_weight;          /* (n_layers, dim)            */
    float *wq;                      /* (n_layers, dim, n_heads*head_size) */
    float *wk;                      /* (n_layers, dim, n_kv_heads*head_size) */
    float *wv;                      /* (n_layers, dim, n_kv_heads*head_size) */
    float *wo;                      /* (n_layers, n_heads*head_size, dim) */
    float *w1;                      /* (n_layers, dim, hidden_dim) */
    float *w2;                      /* (n_layers, hidden_dim, dim) */
    float *w3;                      /* (n_layers, dim, hidden_dim) */
    float *rms_final_weight;        /* (dim,) */
    float *wcls;                    /* (dim, vocab_size) */
} TransformerWeights;
```

**注意 `wo` 的形状和其他三个不一样**：`wo` 是 `(n_heads*head_size, dim)` 而不是 `(dim, n_heads*head_size)`。

原因：`wq/wk/wv` 是"输入 dim 维 → 输出 n_heads*head_size 维"，`wo` 是反向的"把拼接后的多头结果投回 dim 维"。

在 stories15M 里 `dim == n_heads*head_size == 288`，形状看起来一样；但在 7B 模型里 `wo` 是 `(32, 4096, 4096)`，语义完全不同。

### 4.4 第 4 段：`memory_map_weights`

```c
void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights)
{
    int head_size = p->dim / p->n_heads;
    unsigned long long n_layers = p->n_layers;   /* ★ 64 位防溢出 */

    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    /* ... 中间略 ... */
    ptr += p->seq_len * head_size / 2;   /* skip freq_cis_real */
    ptr += p->seq_len * head_size / 2;   /* skip freq_cis_imag */

    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}
```

**整个函数不到 40 行，但每一行都有讲究。** 详见第三节 3.3 和 `days/day08_load_weights.c` 里的注释。

### 4.5 第 5 段：`read_checkpoint`

```c
void read_checkpoint(const char *checkpoint, Config *config, TransformerWeights *weights,
                     int* fd, float** data, long long* file_size)
```

四步流水线：

```text
  ┌─────────────────────────────────────────────────────────────────┐
  │ 第 1 步   fopen + fread      读 28 字节 Config 头                │
  │           ★ 为什么用 fread？头小（28 字节），用最省事的         │
  ├─────────────────────────────────────────────────────────────────┤
  │ 第 2 步   fseek + ftell      算出文件总字节数                    │
  │           ★ 为什么必须知道大小？mmap 的第 2 个参数要它，         │
  │             munmap 时也必须传同一个值                            │
  ├─────────────────────────────────────────────────────────────────┤
  │ 第 3 步   fclose             立刻关掉 FILE*                      │
  │           ★ 这个 FILE* 和后面 open() 拿到的 fd 是两套完全不同的  │
  │             句柄，各有各的生命周期                               │
  ├─────────────────────────────────────────────────────────────────┤
  │ 第 4 步   open + mmap        用 POSIX 把整个文件贴进地址空间      │
  │           ★ open 要判 -1，mmap 要判 MAP_FAILED                 │
  └─────────────────────────────────────────────────────────────────┘

  最后一步：跳过 Config 头
      float* weights_ptr = *data + sizeof(Config) / sizeof(float);
                       ↑ 28 / 4 = 7 个 float 的宽度
      ★ 为什么这么写？因为我们的指针类型是 float*（步长 4 字节），
        必须换算成"7 个 float"才能正确跳过文件头。
        写成 sizeof(Config) 或 sizeof(Config)+1 都会让所有权重错位 3 个 float。
```

### 4.6 第 6 段：`free_transformer`

```c
static void free_transformer(Transformer *t)
{
    if (t->data != NULL && t->data != MAP_FAILED) {
        munmap(t->data, (size_t)t->file_size);
        t->data = NULL;
    }
    if (t->fd != -1) {
        close(t->fd);
        t->fd = -1;
    }
}
```

**三个必查点**

1. `munmap` 的长度必须和 `mmap` 时**完全一致**。用同一个 `file_size` 变量，不要临时重算。
2. `free` 之后立刻置 `NULL`（防悬垂指针，Day 4 讲过）。
3. 顺序无所谓（两者互不依赖），但习惯上先解除映射再关 fd。

### 4.7 演示 1：`read()` vs `mmap()` 实测

```c
  路线 A  read()：把 N 字节复制进堆内存，耗时 X ms
  路线 B  mmap()：只贴一个标签，耗时 Y ms

  ★ 然后演示"第一次读 m[0] 触发缺页中断；第二次读只需 Z ms"
    这才是 mmap 的真实成本模型。
```

**期望的实测结果**：mmap 调用本身 0.01~0.05 ms，read 复制 1MB 要 0.5~1 ms。差一个数量级以上。

### 4.8 演示 2：映射两次，用指针相减量出长度

```text
  两次独立的 mmap(NULL, map_len, ...)
    Linux 的 mmap 从映射基址往【低地址方向】生长，
    连续两次请求同样大小的映射，第二块通常紧挨着第一块下方。
    于是两个首地址之差恰好等于映射长度（页对齐后）。

  m2 - m1              = -15204352 个 float   （m2 在 m1 下方）
  (char*)m2 - (char*)m1 = -60817408 字节
  取绝对值              = 60817408 字节
  我们请求的映射长度     = 60817408 字节   ✓

  ★ 注意量出来的是 60817408 而不是 60816028：
    差的 1380 字节是最后一个不满的页。
  ★ 方向不保证（m2 也可能在上面），所以代码取绝对值。
  ★ 如果两块没紧挨着（中间有别的映射），距离就不等于长度。
    **别把这个技巧当成 API**，生产代码里文件大小一律用 fseek/ftell。
```

### 4.9 演示 3：完整内存布局表

打印 12 个权重的地址 / 形状 / 元素数 / 字节数，并逐个验证：

```text
  【验证：指针偏移 ≡ Config 头 + 累计 float 数】
  基准：sizeof(Config)/sizeof(float) = 28/4 = 7 个 float

  token_embedding_table  偏移             7 float  累计应为 7             ✓
  rms_att_weight         偏移       9216007 float  累计应为 9216007       ✓
  wq                     偏移       9217735 float  累计应为 9217735       ✓
  ...
  rms_final_weight       偏移      15191431 float  累计应为 15191431      ✓
```

**注意基准是 7 不是 0**——`data` 指向文件第 0 字节，也就是 Config 结构体的开头。Config 是 7 个 int = 7 个 float 的宽度，所以第一个权重的偏移恰好是 7。

### 4.10 演示 4：从 mmap 真实读出权重值

**这一段必须真实读数据，不能造假。** 实测输出：

```text
  【4a】token_embedding_table 前 8 个元素 = 词 <unk>（id=0）的向量前 8 维
       -0.059825  -0.014561   0.106149   0.021650  -0.004335  -0.006966   0.009423   0.029097
    整行统计量（288 维）：均值 0.004812  RMS 0.046466  最小 ...  最大 ...

  【4b】rms_att_weight 前 8 个元素（第 0 层的缩放系数）
        0.798294   0.796979   0.886408   0.687521   0.627717   0.740647   0.719551   0.947159
    范围 [0.354077, 1.843047]  → 全是正数，这就是 RMSNorm 的"可学习增益"

  【4c】wq 第 0 层前 8 个元素（WQ[0][0][0..7]）
        0.039633  -0.063102   0.070511   0.010311  -0.016915  -0.059086  -0.058186  -0.036129
    第 0 层最后一个元素 wq[0][287][287] = 0.012222

  【4e】rms_final_weight 前 8 个元素（最后的归一化增益）
        7.676849   7.187980   9.270302   6.815886   7.080070   7.095048   7.125637   6.837677
```

**能从这些真实数字读出的信息**：

| 观察 | 说明 |
|---|---|
| 嵌入向量均值 ≈ 0（0.0048） | 训练好的嵌入天然是中心化的 |
| `rms_att_weight ∈ [0.35, 1.84]` | RMSNorm 的增益是正数且大多在 1 附近 |
| `rms_final_weight ∈ [6.8, 9.3]` | 最后一层归一化的增益很大（**Day 10 会用到**） |
| `wq` 元素量级 ~0.05 | 权重初始化得比较小，激活值靠残差累加 |

### 4.11 演示 5：参数总量三方对账

**这是本天的【验收】**，三种独立算法必须给出同一个数：

```text
  三本账统一口径：只数权重，不数开头 28 字节的 Config 头（= 7 个 float）

  账本 A  逐块相加        = 15204000 个 float
  账本 B  文件大小反推    = 15204000 个 float  （(60816028 - 28) / 4）
  账本 C  data 指针走到底 = 15204000 个 float  （(末尾地址 - 首地址) / 4）

  期望值（手算）      = 15204000 个 float = 60816028 字节
  实际文件            = 60816028 字节（ls -l 可自行核对）

  ✓✓✓ 三方对账全部一致，权重切分正确！
```

**账本 C 有一个易错点**：

```c
  /* ✓ 正确：让指针相减先发生，单位是"float 个数" */
  const float* end_ptr = t->data + (t->file_size - sizeof(Config)) / 4;
  long long from_cursor = (long long)(end_ptr - t->data);

  /* ✗ 错误：两个整数相减，单位变成了【字节】，答案会大 4 倍 */
  long long wrong = (long long)end_ptr - (long long)t->data;   /* 60816000！ */
```

---
 
**验证三方对账**：

```bash
cd LLM.C
gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -o day08 days/day08_load_weights.c -lm
./day08
# 演示 5 必须打印：
#   ✓✓✓ 三方对账全部一致，权重切分正确！
```

**验证 valgrind 干净**（可选，需要装 valgrind；Windows 上不可用，改用 Dr. Memory，见附录 A）：

```bash
valgrind --leak-check=full ./day08 2>&1 | tail -5
# 期望：0 errors from 0 contexts
# 如果报 mmap 相关泄漏，说明 munmap 漏了或长度传错
```

**在 `days/` 目录下也能跑**：

```bash
cd days && ./day08          # 自动找 ../data/stories15M.bin
```

--- 

##  常见错误

### 1. `if (data == NULL)` 判 mmap 失败

**原因**：mmap 失败返回 `MAP_FAILED`（`(void*)-1`），不是 `NULL`。

```c
  /* ✗ 错误 */
  void *data = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (data == NULL) { fprintf(stderr, "mmap failed!\n"); exit(1); }

  /* ✓ 正确 */
  void *data = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(1); }
```

**检查**：`grep -n "MAP_FAILED" 你的代码`，一处都不能少。

### 2. 漏掉 `rms_att_weight`，所有权重偏移 6912 字节

**原因**：`wq` 前面有两块，不是一块。

```text
  wq 的起始位置 = Config头 + 嵌入表 + rms_att_weight
                    28      9216000    1728
                    ↑ 漏了这一块就偏 1728 × 4 = 6912 字节
```

**症状**：程序正常运行，但推理输出全是乱码，**且不崩溃**。最难查的一类 bug。

**验证方法**：

```bash
  od -A d -t f4 -j 36864028 -N 4 data/stories15M.bin    # 漏了 rms_att_weight
  # 输出：0.79829437   ← 这是 rms_att_weight[0]，不是 wq[0][0][0]

  od -A d -t f4 -j 36870940 -N 4 data/stories15M.bin    # 正确的 wq[0][0][0]
  # 输出：0.03963275
```

### 3. 忘了 `munmap`，valgrind 报泄漏

**症状**：`still reachable: 60,816,028 bytes in 1 blocks`。程序能跑，但每次加载都泄漏一次。

**修法**：在 `free_transformer` 里加

```c
  munmap(t->data, (size_t)t->file_size);
  t->data = NULL;
```

**检查**：`munmap` 的长度必须和 `mmap` 时一致，不要临时重算。

### 4. `munmap` 的长度用了错误的值

**症状**：`munmap` 返回 -1（如果不检查返回值就完全没症状），地址空间继续被占。

```c
  /* ✗ 临时重算，因为整数除法可能少几个字节 */
  munmap(t->data, t->file_size / 4);        /* 少 4 倍！ */

  /* ✓ 用存下来的同一个变量 */
  munmap(t->data, (size_t)t->file_size);
```

### 5. `mmap` 用了 `MAP_PRIVATE` 但想写回

**症状**：`SIGSEGV`。

```c
  mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0)
                              ↑ 只读       ↑ 改动不写回
```

**修法**：如果真的要改文件内容，需要 `PROT_READ|PROT_WRITE` + `MAP_SHARED`（这样改动会写回文件）。**但模型权重永远不需要修改**，用 `PROT_READ` + `MAP_PRIVATE` 才对——写一个 58MB 的 `.bin` 文件毫无意义。

### 6. 在 `days/` 目录下运行找不到文件

**症状**：`Could not open file data/stories15M.bin`。

**原因**：相对路径是相对于**当前工作目录**的，不是相对于可执行文件的位置。

**修法**：`day08_load_weights.c` 里的 `locate_checkpoint()` 按三级尝试：

```c
  ① argv[1]                      命令行指定
  ② "data/stories15M.bin"        在 LLM.C/ 下运行
  ③ "../data/stories15M.bin"     在 days/ 下运行
```

**更好的做法**：用 `__FILE__` 宏推导编译时的路径，但那个会写死编译路径，反而不便携。课程统一用"多路径依次尝试"。

### 7. `fopen` 用了 `"r"` 而不是 `"rb"`

**症状**：Linux/macOS 上完全正常，学员的 Windows 机器上 100% 乱码。

**原因**：Windows 文本模式会把 `\n`（0x0A）翻译成 `\r\n`（0x0D 0x0A）。而模型权重里 0x0A 字节到处都是。

**修法**：无条件写 `"rb"`。

**检查**：`grep -n 'fopen(' 你的代码`，后面必须跟 `"rb"`。

### 8. 偏移量用 `int` 计算，换大模型就溢出

**症状**：stories15M 上完全正常，7B/13B 上算出负数或荒谬的值。

```c
  /* ✗ 危险 */
  ptr += p->vocab_size * p->dim;                  /* 32000 × 288 = 9,216,000，int 够 */

  /* ✓ 先把参与乘法的那一项提升到 64 位 */
  unsigned long long n_layers = p->n_layers;      /* 提前提升到 64 位 */
  ptr += n_layers * p->dim * p->hidden_dim;
  /* 70B 模型：40 × 8192 × 28672 = 9.4e9 > INT_MAX，必炸 */
```

**检查**：搜 `* dim`、`* vocab_size`、`* hidden_dim`，看左边有没有 64 位类型。

### 9. `sizeof(Config)` 算成 24

**原因**：漏了 `seq_len` 字段（Day 5 的老坑）。

**症状**：跳过文件头时少跳 4 字节，所有权重错位 1 个 float。

```c
  printf("sizeof(Config) = %zu\n", sizeof(Config));
  /* 必须是 28。如果是 24，说明你的结构体少了一个字段。 */
```

### 10. 指针偏移验证的基准搞错

**症状**：验证时发现 `token_embedding_table` 的偏移是 7 而不是 0，以为程序错了。

```text
  基准：sizeof(Config)/sizeof(float) = 28/4 = 7 个 float

  data 指向文件第 0 字节 = Config 的开头
  所以第一个权重（嵌入表）的偏移恰好是 7，不是 0。
```
 

---

## 附录 A：Windows 用户注意事项

> **先给结论**：这一天的代码依赖 `mmap` 这一整套 POSIX 接口，是**全课程里和 Windows 差异最大的一天**。
> 原生 Windows 编译不过，请装 WSL2（Ubuntu），在 WSL 终端里跟课。
> 下面这些差异是用来"读懂概念"的，不是要求你把代码移植到 Windows。

### A.1 为什么原生 Windows 编译不过

- `open` / `mmap` / `munmap` / `close` / `sysconf` / `clock_gettime` 以及 `<unistd.h>`、`<sys/mman.h>` 都是 POSIX 接口。
- **MSVC（Visual Studio）**：完全没有，连 `<unistd.h>` 都没有。
- **MinGW-w64（MSYS2 的原生目标）**：有 `<unistd.h>`，但**没有 `mmap`**，也没有 `<sys/mman.h>`。
- **Cygwin**：带一层 POSIX 模拟，有 `mmap`，能跑；但路径风格（`/cygdrive/c/...`）和课程不同，不推荐。
- **WSL2**：就是真正的 Linux 内核，代码原样可跑，**首选**。

典型报错：

```text
days/day08_load_weights.c:...:10: fatal error: sys/mman.h: No such file or directory
```

### A.2 POSIX 与 Windows API 对照

```text
  POSIX                           Windows
  ──────────────────────────────────────────────────────────────────────
  open(path, O_RDONLY)            CreateFileA(path, GENERIC_READ, ...)
  int fd                          HANDLE hFile
  mmap(NULL, len, ...)            CreateFileMapping(hFile, ...) → HANDLE hMap
                                  MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0)
  munmap(addr, len)               UnmapViewOfFile(addr)      ← 没有长度参数！
  close(fd)                       CloseHandle(hFile)
                                  （还要 CloseHandle(hMap)，多一个句柄）
  sysconf(_SC_PAGESIZE)           GetSystemInfo → si.dwPageSize
  clock_gettime(CLOCK_MONOTONIC)  QueryPerformanceCounter / QueryPerformanceFrequency
  SIGSEGV / SIGBUS               EXCEPTION_ACCESS_VIOLATION / EXCEPTION_IN_PAGE_ERROR
  valgrind                        Dr. Memory / Visual Studio 诊断工具
  od                              PowerShell: Format-Hex（Git Bash / MSYS2 里有 od）
  ls -l                           PowerShell: Get-ChildItem
```

### A.3 四个最反直觉的差异

**① `MapViewOfFile` 失败返回 `NULL`，不是 `MAP_FAILED`。**
和 POSIX 正好相反，所以 §2.4 的结论只在 POSIX 上成立。

**② `UnmapViewOfFile` 只收地址，没有长度。**
§4.6 的"长度必须和 `mmap` 一致"这条教训在 Windows 上不存在；但 Windows 多了一个映射对象句柄（`hMap`），同样必须关。

**③ `long` 只有 4 字节（LLP64）。**
64 位 Windows 上 `long` 是 32 位，只有指针和 `long long` 是 64 位。代码里 `(unsigned long)(size_t)m` 再 `%lx` 打印地址会被**截断**；看地址一律用 `%p`。

**④ `ftell` 返回 `long`。**
超过 2GB 的文件（Llama-2 7B 的权重约 27GB）会溢出；Windows 上要改用 `_fseeki64` / `_ftelli64`（MSVC/MinGW）或 `fseeko` / `ftello`（Cygwin）。stories15M 只有 58MB，今天不会触发。

### A.4 如果只能在 Windows 上跑

| 方案 | 能跑今天吗 | 说明 |
|---|---|---|
| WSL2（Ubuntu） | ✓ | 首选，和 Linux 完全一致；建议把仓库拷到 WSL 的 `~/` 下，经 `/mnt/c` 访问的 IO 很慢 |
| Cygwin | ✓（要适应） | 有 `mmap`；路径和终端风格不同 |
| MSYS2（MinGW-w64） | ✗ | 没有 `mmap`，必须改代码 |
| MSVC / Visual Studio | ✗ | 必须重写整个加载层 |

另外：

- 运行程序是 `.\day08.exe` 或 `day08.exe`，不是 `./day08`。
- 编译时 `-lm` 可以去掉（Windows 的数学函数就在 C 运行库里）。
- 在 WSL 里跟课时，`make`、`gcc`、`valgrind`、`od` 全部和 Linux 一模一样。

### A.5 文本模式与编码的坑（所有 C 文件都适用）

1. **`fopen` 必须带 `b`**：Windows 文本模式会把 `\n` 翻译成 `\r\n`，还会把 `0x1A`（Ctrl+Z）当成 EOF。模型权重里这两种字节到处都是，所以必须 `"rb"`（见第七节常见错误 7）。
2. **控制台中文乱码**：先 `chcp 65001` 把代码页切成 UTF-8。
3. **中文路径**：`fopen` 用的是 ANSI 代码页（中文 Windows 是 GBK），UTF-8 编码的中文路径可能打不开，需要 `_wfopen`。
4. **`%zu` / `%lld`**：VS2015 之前的 MSVC 不支持，要写成 `%Iu` / `%I64d`（本课程用 gcc，不受影响）。
