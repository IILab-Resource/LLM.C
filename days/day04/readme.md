# 第 4 天 · 让函数能修改它外面的数据

> **一句话目标**：能自己画出任意一段代码的内存图，并解释后面 10 天里每一行 `float*` 在干什么。


---

## 一、为什么要学这个 

### 1.1 ① 是什么：先回到昨天最后那道墙上

昨天你会遇到这个问题：

```c
void f(int a) { a = 99; }        /* 调用之后，原来的 x 还是 10 */
```

C 把形参**复制了一份**给你改。改副本当然对原件毫无影响。
昨天我们用一句话记住了它的解法："要改调用者的数据，参数就必须是指针"。

今天要正面回答的是昨天欠下的那个问题：**凭什么？**

### 1.2 ② 为什么需要它：这条链条会一路通到"神经网络要学习"

把今天要学的东西和我们要造的东西接起来，你会看到指针不是一个孤立知识点：

```text
「网络要'学习'」                说穿了只有一句话：反复修改权重
                                      算错 → 算出一个修正量 → 加到权重上 → 再算一遍
                                      这个循环要跑上百万次，每次都要改那 1520 万个权重
    ↓
「权重是什么」                  内存里躺着的一串数字（Day 2 的数组）
    ↓
「要改一串数字」                必须能定位到它 —— 必须能拿到那一串数字的地址
    ↓
「C 里能跨函数拿到地址的手段」     只有一个：指针
```

**所以指针不是一门"高级语法"，它是这件事的必要条件。**
换句话说：如果语言不提供指针，你就**造不出会学习的神经网络**
（除非把整个权重数组按值复制进每个函数，但那意味着每生成一个 token 要拷贝 60MB）。

### 1.3 ②' 如果今天不讲指针，后面 10 天会发生什么

```text
没有指针的世界观：
  「数据住在变量里，变量住在函数里，函数返回了数据就没了」

Day 6–13 你会遇到的代码：
  float sum(const float *a, int n)     ← 传进来的是数组副本？不对，是指针
  void rmsnorm(float *x, ...)           ← x 改了，调用者为什么没变？
  float *w = mmap(...);                 ← mmap 返回了什么？凭什么让 59MB 文件像普通内存？
  p->vocab[i].text                      ← -> 是什么？和 . 有什么区别？
  s->x[i] += something                  ← 模型凭什么能"记住"上一步算的东西？

结果：Day 6–13 的 90% 代码只能背诵。Day 14 改 bug 时发现每行都不需要理解、
      只需照抄 —— 这就是"从零手写"变成"抄书"的分界线。
```

### 1.4 ③ 为什么是这种形式：`p` 到底是什么、`p+1` 到底加几字节

C 里的指针是**两个 8 字节的东西**：一堆编号连续的内存格子，加上"格子编号"这个数字。

```text
    p 这个变量本身也是一个格子，它的内容恰好是另一个格子的编号
```

于是三件事就同时被决定了：

```text
① p 自己也要占 8 字节     → sizeof(int *) == 8，不是 4
② p + 1 前进一个"元素"    → 地址 += sizeof(*p)，float* 就是 +4，不是 +1
③ p == NULL 是"编号 0"    → 一个必定无效的地址，用来表示"什么都没有"
```

这不是设计者随手定的，而是"格子有宽度"这件事的直接后果。
今天下午你会用 `double` 和 `float` 两个数组把第 ② 条当场量出来。

### 1.5 ④ 用 C 手写出来：今天 6 小时要兑现的 5 个动作

```text
&x      拿到地址
p       一个装着地址的普通变量（它本身也只是内存里的 8 个字节）
*p      顺着地址回去改原件
传 p    就能让另一个函数改到同一块内存
free    把申请来的内存还回去（还必须成对）
```

### 1.6 ⑤ 它在整体流程里的位置

```text
今天的"按地址改数据"          → Day 8 mmap 返回的就是一个地址
                                权重指针 + 偏移量切成一堆语义指针
今天的 const float* a, int n  → Day 6/10/12 所有向量函数的统一签名
今天的 Vec（堆上一块 + 长度 + 容量）→ Day 12 的激活缓冲区
今天的内存事故三连            → 后 10 天里每一块堆内存的生命周期都要对它负责
今天的"不能返回局部变量地址"   → 激活缓冲区必须用 calloc 的原因
```

**今天的验收就是能回答这三个问题：**

1. `int *p = &x;` 里，`p` 本身占多少字节？里面装的是什么？
2. `p + 1` 加了几个字节？为什么答案取决于 `p` 指向的类型？
3. 为什么 `void f(int a)` 改不了调用者的变量，而 `void f(int *a)` 可以？

---

## 二、必备知识速查

### 2.1 指针语法表

| 写法 | 读作 | 含义 | 内存里发生了什么 |
|---|---|---|---|
| `&x` | 地址符 | 取变量 x 的地址 | 得到一个地址值 |
| `int *p` | 指针声明 | p 是"指向 int 的指针" | p 自己占 8 字节 |
| `p = &x` | 赋值 | 让 p 记住 x 的地址 | 把地址写进 p 的 8 字节 |
| `*p` | 解引用 | 顺着 p 去拿那块内存的值 | 按 p 里的地址读 4 字节 |
| `*p = 5` | 写入 | 修改那块内存 | 按 p 里的地址写 4 字节 |
| `p + 1` | 指针算术 | 前进**一个元素** | 地址 += sizeof(*p) |
| `p - q` | 指针相减 | 隔了几个元素 | 返回元素个数，不是字节数 |
| `p == NULL` | 空指针判空 | 是否指向 0 号地址 | 布尔 |
| `a[i]` | 下标 | 等价于 `*(a + i)` | 地址 += i × sizeof(a[0]) |

### 2.2 malloc 家族

| 函数 | 作用 | 失败返回 | 典型错误 |
|---|---|---|---|
| `malloc(n)` | 申请 n 字节，**内容未初始化** | `NULL` | 忘了判空 |
| `calloc(k,n)` | 申请 k×n 字节，**全部清零** | `NULL` | 比 malloc 慢一点点 |
| `realloc(p,n)` | 把 p 的块扩/缩到 n 字节 | `NULL`（**老块仍有效**） | `p = realloc(p, n)` |
| `free(p)` | 归还内存 | 无返回值 | free 后又用；没置 NULL |

> **★ Day 4 必须背下来的三行**
> ```c
> p = malloc(n);
> if (p == NULL) return;      /* 申请失败早退 */
> free(p); p = NULL;          /* 释放 + 置 NULL，成对出现 */
> ```

### 2.3 指针 vs 数组（最容易混的一对）

| | 数组 `int a[10]` | 指针 `int *p` |
|---|---|---|
| 大小 | 编译期确定（40 字节） | 运行时才知道（8 字节） |
| 位置 | 通常在栈帧上 | 堆、栈、全局区都可能 |
| 函数传参 | **退化成 `int *`** | 就是 `int *` |
| 传参后能算长度吗 | 函数里不能（sizeof 变 8） | 本来就不能 |
| 写法 | `void f(int a[10])` ≡ `void f(int *a)` | 完全一样 |
| 能改指向吗 | 数组名不可改 | `p = q` 随时可改 |

---

## 三、核心概念详解

### 3.1 一切皆地址：`&` 与 `*`

**定义**：`&` 把变量变成"它的地址"，`*` 把地址变成"那块内存里的值"。

```
变量名        值              地址
─────────────────────────────────────────
x            42              0x7ffd3a40
&x           0x7ffd3a40      （x 的地址）
p = &x       0x7ffd3a40      （p 里装的也是 x 的地址）
*p           42              （顺着 p 找回去，拿到 x 的值）

内存图（两块不相邻的内存）：
    0x7ffd3a40                0x7ffd3a50
    ┌────────────┐            ┌────────────┐
p → │ 42         │ ←── x ──→  │ 0          │
    └────────────┘            └────────────┘
     这 4 个字节                  p 自己占 8 字节（在另一个地址）
```

**最小代码**

```c
int x = 42;
int *p = &x;
printf("%d\n", *p);        /* 42 */
*p = 100;
printf("%d\n", x);         /* 100 —— x 被改了！ */
```

**关键事实：`&x`、`p`、`*p` 三者指向同一块内存。**

**常见坑**

- ❌ `int *p = x;`（漏 `&`）→ gcc 报错，这是好事
- ❌ `int p = &x;`（多 `&`）→ gcc 也报错
- ❌ 以为 `p` 里存的是"数据" → `p` 里**只有地址**，一个 bit 的数据都没有

---

### 3.2 指针算术：`p + 1` 加了几个字节

**定义**：C 的指针算术以**元素**为单位。`p + n` 前进 `n × sizeof(*p)` 字节。

```
double 数组（每格 8 字节）：
  d →  ┌────────┬────────┬────────┬────────┐
       │  1.5   │  2.5   │  3.5   │  4.5   │
       └────────┴────────┴────────┴────────┘
      d+0      d+1      d+2      d+3
     d+0 → d+1  前进 1 格 = 8 字节

float 数组（每格 4 字节）：
  f →  ┌──────┬──────┬──────┬──────┐
       │ 1.5  │ 2.5  │ 3.5  │ 4.5  │
       └──────┴──────┴──────┴──────┘
      f+0   f+1   f+2   f+3
     f+0 → f+1  前进 1 格 = 4 字节

硬证据（day04_pointer.c 里真的跑过）：
  (d + 1) - d = 1        ← 差是「1 个元素」，不是 8
  两地址字节差 = 8        ← 真实前进 8 字节
```

**最小代码**

```c
double d[4] = {1.5, 2.5, 3.5, 4.5};
double *p = d;
printf("%f\n", *(p + 1));    /* 2.5 —— 和 d[1] 一模一样 */
```

**为什么这条最重要**：Day 7 的 matmul、Day 8 的权重切分、Day 12 的 forward，全靠这一行在一维大数组上模拟二维访问：

```c
float *content_row = w->token_embedding_table + (size_t)token * p->dim;
```

看懂 `p + n`，就看懂了 `*(p + i * dim + j)`。

---

### 3.3 `char*` 与字符串、`const char*` vs `char*`

**定义**：C 字符串 = **以 `'\0'` 结尾的 char 字节序列**。`strlen` 不数 `'\0'`，`sizeof` 数。

```
char s[16] = "token";      内存布局：
  s → ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬······
      │ 't' │ 'o' │ 'k' │ 'e' │ 'n' │'\0' │     │     │ 未使用
      └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴······
      s[0] s[1] s[2] s[3] s[4] s[5]
                             ↑ 字符串到此结束
      sizeof(s) = 16,  strlen(s) = 5

.rodata 只读段（编译进可执行文件，加载后映射为 PROT_READ）：
  ┌─────┬─────┬─────┬─────┐
  │ 't' │ 'o' │ 'k' │'\0' │   "tok"
  └─────┴─────┴─────┴─────┘
   往这里写 → CPU 报写保护错误 → Segmentation fault
```

| 写法 | 能改指向吗 | 能改内容吗 | 用在哪 |
|---|---|---|---|
| `const char *p` | ✅ `p = "world"` | ❌ | 函数只读字符串：参数首选 |
| `char *const p` | ❌ | ✅ | 指针固定写一个缓冲区 |
| `const char *const p` | ❌ | ❌ | 全局常量表 |

**只读字符串的参数一律用第一种**，例如查词表时那个签名：

```c
int str_lookup(const char *str, const Token *vocab, int n_tokens);
/*                             ↑ const：函数只读不改这张词表 */
```

**常见坑**

- ❌ 没 `'\0'` 的 char 数组当字符串用 → `strlen` 一路读到越界
- ❌ `char s[16] = "a very long string";` 刚好多一个字符 → `s[16]` 的 `'\0'` 被吃掉

---

### 3.4 指针作为函数参数：真正的"引用传递"

**定义**：C 只有**值传递**一种传参方式。所谓"引用传递"是约定俗成的叫法——本质是**把地址作为值传进去**，函数再顺着地址改内存。

```
值传递   void by_value(int a)
  调用者栈帧              被调函数栈帧
  ┌─────────────┐        ┌─────────────┐
  │ v = 42      │──拷贝──▶│ a = 42      │  两块独立内存
  │ addr 0x..A  │        │ addr 0x..B  │
  └─────────────┘        └─────────────┘
                                ↓ a = 999
  ┌─────────────┐        ┌─────────────┐
  │ v = 42 ← 没变│        │ a = 999     │  函数一返回，副本就没了
  └─────────────┘        └─────────────┘

指针传递 void by_pointer(int *a)
  调用者栈帧              被调函数栈帧
  ┌─────────────┐        ┌─────────────┐
  │ v = 42      │◀──地址──│ a = 0x..A  │  a 里装的是地址，不是数据
  │ addr 0x..A  │        └─────────────┘
  └─────────────┘              ↓ *a = 999
  ┌─────────────┐
  │ v = 999 ← 变了│      同一块内存被两个名字看见
  └─────────────┘
```

**判据是打印地址**：`&形参` 与 `&实参` 是否相等。

**一个最小的示意实现**：一个只干一件事的小函数 —— "把文件大小告诉调用者"。

```c
/* 一个最小的示意实现：只演示"往调用者的变量里写东西"这一个要点 */
static int read_file_size(const char *path, FILE **out_file, long *out_size)
{
    /* ① 只读的东西用 const char*，并且我们只读它 */
    /* ② 要写的两个东西必须是指针：out_file 让调用者拿到句柄，
          out_size 让调用者拿到大小                                      */
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;                 /* 失败：什么都不写，调用者的变量保持原值 */
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    *out_size = ftell(f);                    /* ★ 顺着指针写回调用方的栈上变量 */
    *out_file = f;
    return 1;
}
```

调用它的样子：

```c
FILE *fp = NULL;
long  sz  = 0;
if (read_file_size("data/stories15M.bin", &fp, &sz)) {
    printf("文件有 %ld 字节\n", sz);   /* sz 真的被填上了 */
}
```

**为什么几乎每个参数都是指针**：因为这个函数的价值就是"往调用者的变量里写东西"。
如果它只能返回值，那最多只能返回一个数；有了 `out_file` / `out_size` 两个指针，
一次调用就能填 3 个调用方的格子。**"要写就必须给地址"** —— 这就是铁律的用处。

⚠️ 顺带注意：**失败时一个格子都不写**。这是所有输出参数函数的共同纪律，
否则调用方会拿到"一半新一半旧"的垃圾状态，排查起来极其痛苦。

**常见坑**：❌ 传指针却忘了传地址 `f(&a)` 写成 `f(a)`；❌ 往指针参数写却把形参声明成 `const`（编译器报错，这是它在帮你）。

---

### 3.5 动态数组 `Vec`：malloc / realloc / free 全流程

**为什么需要它**：Day 2 的 `float a[100]` 容量写死。真实场景事先不知道要装多少元素（读模型文件前不知道有多少词元），所以需要"运行时才申请、还能变大"的数组。

```
Vec 结构体（栈上，24 字节）        堆上的一块连续内存
┌───────────────────────┐         ┌──────┬──────┬──────┬──────────┐
│ data ────┐            │         │  10  │  20  │  30  │    ??    │
│ size = 3 │            │ ──────▶ └──────┴──────┴──────┴──────────┘
│ cap  = 4 │            │         data[0] data[1] data[2] data[3]
└───────────┼───────────┘            ↑ 已使用(size=3)   ↑ 空闲(cap=4)
            │
  data ─ 数据在哪（堆上一块连续内存）
  size ─ 现在装了多少个（用户可见的逻辑长度）
  cap  ─ 最多能装多少（malloc 时的块大小，防反复申请）
```

**扩容过程**

```
第 1 次扩容 (cap 4 → 8)
  旧块 ┌────┬────┬────┬────┐  4 格
       │ 10 │ 20 │ 30 │ 40 │
       └────┴────┴────┴────┘
            │ realloc（可能原地扩，可能搬家）
            ▼
       ┌────┬────┬────┬────┬────┬────┬────┬────┐  8 格
       │ 10 │ 20 │ 30 │ 40 │ ?? │ ?? │ ?? │ ?? │
       └────┴────┴────┴────┴────┴────┴────┴────┘
        data 指针被更新到新块

为什么要翻倍？
  每次 +1 扩容：n 次 push 要 realloc n 次，每次拷贝 O(n) → 总 O(n²)
  每次 ×2 扩容：realloc 只发生 log₂(n) 次，总拷贝 O(n)
```

**五个函数的签名（Day 4 作业就抄这个）**

```c
Vec  vec_create(int hint);          /* 申请一个能装 hint 个的块 */
void vec_push(Vec *v, int value);   /* 追加一个，满了就翻倍 */
int  vec_get(const Vec *v, int i);  /* 读第 i 个，带越界检查 */
int  vec_size(const Vec *v);        /* 逻辑长度（不是 cap） */
void vec_free(Vec *v);              /* 释放并复位、data 置 NULL */
```

**★ `vec_push` 里最容易错的一行**

```c
int new_cap = (v->cap == 0) ? 1 : v->cap * 2;
int *tmp = (int *)realloc(v->data, (size_t)new_cap * sizeof(int));
if (tmp == NULL) {
    printf("    [vec_push] realloc 失败（内存不足），本次放弃\n");
    return;                     /* ★ 失败时 v->data 保持不变，状态安全 */
}
v->data = tmp;                  /* ★ 只有成功才更新指针 */
v->cap  = new_cap;
```

**常见坑**：❌ `v->data = realloc(...)`（失败时永久泄漏）；❌ `vec_size` 写成 `sizeof(v->data)/sizeof(int)`（算出来是 cap）；❌ `data` 用栈数组（`realloc` 没法给栈变量换地方）。

---

### 3.6 内存事故三连（本节课最重要的一节）

C 的内存管理只有三个动词：**申请、释放、访问**。三者配错一次就是一次事故。

```
      申请 malloc ──┐
                    │
      访问 *p ──────┼──► 出了错就是事故
                    │
      释放 free ────┘
```

#### 事故 ① 野指针（dangling / wild pointer）

**定义**：访问了不该访问的地址。最常见来源是 free 之后没置 NULL 又去用。

```
  第 1 步：p = malloc(12)，内容 11 22 33，p = 0xc1f6f9a6f2a0
  第 2 步：free(p)，但没有 p = NULL
          p 仍然是 0xc1f6f9a6f2a0（内容上是野指针）
          此刻 if (p != NULL) 判断为「非空」→ 防不住！
  第 3 步：真实程序在这里执行 p[0] = 999 —— 本课程【安全降级】跳过
```

**真实后果**

```
1) 直接段错误：访问已归还给内核的页，CPU 报缺页
2) 数据被悄悄改错：读到别人的数据，程序不报错、日志一切正常
3) 攻击面：攻击者控制被复用的内存 → 可改写函数指针（经典提权手法）
4) 在大模型推理里：权重指针被复用 → logits 是乱码 → 生成的故事前言不搭后语，
   而且一条错误日志都没有，极难定位
```

**怎么抓**

```bash
valgrind --leak-check=full --track-origins=yes ./day04_pointer
```

```
Invalid write of size 4
  at 0x4C4B6A: main demo_wild_pointer (day04_pointer.c:第 3 步)
Address 0x5F2A40 is 0 bytes inside a block of size 12 free'd
Address 0x5F2A40 belongs to the object at block that was free'd
```

**更快的工具**

```bash
gcc -fsanitize=address -g -o /tmp/day04_asan days/day04_pointer.c
/tmp/day04_asan     # 首次出错就打印完整栈，定位速度是 valgrind 的 10 倍
```

**正确写法（Day 4 必须背下来）**

```c
free(p);
p = NULL;      /* ← 这一行是习惯，不是可选项 */
```

置 NULL 之后如果还写，会**立刻且可复现**地段错误（写地址 0x0），比随机踩内存好查一万倍。

#### 事故 ② 内存泄漏（memory leak）

**定义**：申请了不释放。用一个 `g_leaked_bytes` 计数器把泄漏量变成能看见的数字。

```
实验：leak_once(3) 每次申请 256 KB 且故意不 free
结果：g_leaked_bytes = 786432 字节 = 0.75 MB

放大到真实规模（假设这个 bug 每秒触发 10 次）：
  1 小时泄漏  = 2.8 GB
  24 小时泄漏 = 68.6 GB   ← 一台 8GB 内存的机器跑不满一天就被 OOM Killer 杀掉
```

**真实后果**：训练/推理跑几小时后被 OOM Killer 直接 SIGKILL，没有任何报错信息；或 swap 频繁换页，tok/s 从 3000 掉到 200。整个推理程序跑完必须有一个"逆序释放"的收尾函数，把激活缓冲区逐块 `free`、把 60MB 的映射 `munmap` —— `munmap` 和 `mmap` 必须成对。

**怎么抓 + 三种泄漏的说法**

```bash
valgrind --leak-check=full --show-leak-kinds=all ./day04_pointer
```

```
==12345== LEAK SUMMARY:
==12345==    definitely lost: 786432 bytes in 3 blocks
==12345==    indirectly lost: 0 bytes
==12345==  ERROR SUMMARY: 3 errors from 3 contexts
```

| 术语 | 含义 | 是真 bug 吗 |
|---|---|---|
| `definitely lost` | 有 malloc 没 free，且指针已丢失 | ✅ 是 |
| `indirectly lost` | 泄漏块里还挂着别的 malloc 块 | ✅ 是 |
| `still reachable` | 程序结束前没释放，但还能找到指针 | ⚠️ 严格说不是 |

**三种常见泄漏写法（背下来对号入座）**

```c
/* ① 中途 return 忘了释放 */
p = malloc(n);
if (bad) return;          /* ← 漏了 free(p) */
... use p ...
free(p);

/* ② 写成了 p = realloc(p, n)：失败就永久泄漏 */
int *tmp = realloc(p, n);
if (tmp == NULL) return;  /* ✅ 老块仍然有效 */
p = tmp;

/* ③ 循环里反复申请，只在循环外释放一次 */
for (i = 0; i < 1000; i++) { p = malloc(n); ... }   /* 999 次泄漏 */
```

#### 事故 ③ 悬垂指针（dangling pointer）

**定义**：指向的对象生命周期已结束。最经典的来源是**返回局部变量的地址**。

```
  bad_hand_out_local_address(&bad) 交给我们的地址 = 0xffffdfe953d0
  【本课程已安全降级】不执行 printf("%d", *bad)

  栈的生命周期图：
    调用期间：
      ┌──────────────────────────┐
      │ 栈帧：int local = 1234   │   local 活着，&local 合法
      └──────────────────────────┘
      *out = &local;  ← 地址交出去了，但内存本身还属于这个栈帧
      栈帧弹出 ══════════════════════════════╗
      此时 bad = ┌──────────────┐             ║
                 │ 悬垂的地址   │─────────────╝
                 └──────────────┘
      这块栈空间会被下一次函数调用覆盖，bad 的内容从此无意义
```

**注意最阴的一点**：gcc 会警告 `warning: storing the address of local variable 'local' in '*out' [-Wdangling-pointer=]`。本课程要求**零警告**，所以 `day04_pointer.c` 里把地址先转成 `uintptr_t` 整数再转回来（中间隔着一个整数，编译器追踪不到血缘）。这是**教学脚手架**，真实工程里不要这么绕。

**正确做法（两种）**

```c
/* 写法 A：调用者提供空间（推荐：不需要 malloc，也就永远不会忘记 free） */
void fill(int *out) { if (out == NULL) return; *out = 1234; }

/* 写法 B：返回值 + 堆内存（局部变量必须先 malloc/calloc） */
int* make(void) { int *p = malloc(sizeof(int)); if (p) *p = 1234; return p; }
```

**真实后果**：把栈上 buffer 的地址存进结构体成员，函数返回后再用 → 读写别人的栈帧。**推理程序里那些存放激活值的 `float*` 必须用 `calloc` 分配**，因为 prompt 有几个 token 决定它们要活多久 —— 那比任何一次函数调用都长得多。一旦有个缓冲区用栈数组，下一个函数一返回它就悬垂了。

#### 3.6.4 valgrind 用法速查

```bash
# 1. 安装
sudo apt install valgrind        # Debian/Ubuntu
brew install valgrind            # macOS

# 2. 编译时带 -g（保留行号，valgrind 才能报出第几行）
gcc -O0 -g -std=c11 -Wall -o /tmp/day04 days/day04_pointer.c

# 3. 最常用的三条命令
valgrind ./day04                                             # 只看总览
valgrind --leak-check=full ./day04                           # 查内存泄漏
valgrind --leak-check=full --show-leak-kinds=all ./day04     # 全部泄漏类型

# 4. 读懂输出
#   ① definitely lost → 真泄漏，去补 free
#   ② Invalid read/write → 越界或野指针，看它报的**行号**
#   ③ ERROR SUMMARY: 0 errors → 这一项就过关了

# 5. valgrind 会让程序慢 20~50 倍，跑大文件时要有心理准备
#    所以：valgrind 用来查逻辑错误，测性能要用 ./day04
```

**如果机器上没装 valgrind**，用 AddressSanitizer 替代（编译进程序，不需要外部工具）：

```bash
gcc -fsanitize=address -g -o /tmp/day04_asan days/day04_pointer.c
/tmp/day04_asan     # 首次出错就打印完整栈
```

#### 3.6.5 课堂安全约定（重要）

**本课程演示内存事故时，一律"打印警告 + 跳过实际解引用"**，绝不真的让程序段错误。原因只有一个：课堂演示程序崩了，后面 4 节就上不成了。

```c
static int g_unsafe_demo = 0;   /* 0 = 安全演示；改成 1 会真的去写野指针 */
```


---

### 3.7 NULL 判空与数组退化成指针

**三种判空范式（今天必须背下来）**

```c
if (p == NULL) ...          /* 范式 1：推荐，最直白 */
if (!p) ...                 /* 范式 2：简洁，但初学者容易看成「p 不为 0」 */
if (p != NULL && *p != 0)   /* 范式 3：判空 + 判内容 */
printf("%p", p);            /* Linux gcc 打出来是 (nil) */
```

**NULL 的三个主要来源**

| 来源 | 场景 |
|---|---|
| `malloc` / `calloc` / `realloc` 失败 | 内存不足（每处申请后都要立刻判空并给出人话提示） |
| `fopen` / `mmap` 失败 | 路径错 / 权限不足 / `MAP_FAILED`（Day 8） |
| 没赋值就被使用 | 新手最常见的段错误原因 |

**数组退化**

```c
int arr[10];
sizeof(arr)                    /* main 里：40 字节 ✓ */
sizeof(arr) / sizeof(arr[0])   /* main 里：10 ✓ */

void f(int *a) {                /* 或者写 int a[10]，完全等价 */
    sizeof(a)                  /* 函数里：8 —— 一个指针的大小 ✗ */
    sizeof(a) / sizeof(a[0])   /* 函数里：2 —— 答案完全错 ✗ */
}
```

C 标准规定：数组作为函数参数时会**调整成指向首元素的指针**。所以函数内部完全不知道原数组多长。

**结论**：所有数组函数必须额外传长度，这就是后面所有向量函数里 `(ptr, n)` 成对出现的根本原因：

```c
void rmsnorm(float* x, float* weight, int size);
void matmul(float* xout, float* x, float* w, int n, int d);
void softmax(float* x, int size);
float sum(const float* a, int n);       /* Day 4 验收题 */
```

---

## 四、代码精读（`day04_pointer.c` 逐段讲解）

文件共 10 个 demo，`main()` 里按顺序调用。

| # | 函数 | 行数量级 | 解决什么问题 |
|---|---|---|---|
| 1 | `demo_address_and_deref` | ~60 | `&x` 和 `*p` 到底是什么 |
| 2 | `demo_pointer_arithmetic` | ~80 | `p+1` 加几个字节，double vs float 对比 |
| 3 | `demo_literal_is_readonly` | ~70 | 字符串字面量为什么不能写 |
| 4 | `demo_pass_by_pointer` | ~90 | 值传递 vs 指针传递，用地址当证据 |
| 5 | `demo_vec` + 5 个 Vec 函数 | ~180 | 动态数组的完整生命周期 |
| 6 | `demo_wild_pointer` | ~90 | 事故①野指针 |
| 7 | `demo_memory_leak` | ~75 | 事故②内存泄漏 |
| 8 | `demo_dangling_pointer` | ~75 | 事故③悬垂指针 |
| 9 | `demo_pointer_vs_array` | ~50 | NULL 判空 + sizeof 退化 |
| 10 | `demo_pointer_map` | ~50 | 今天学的每个概念在后面 10 天里的落点 |

### 4.1 精读 `demo_address_and_deref`

**关键几行为什么这么写**

```c
int x = 42;  int *p = &x;  int y = 7;  int *q = &y;

printf("  &x == p        ? %s\n", (&x == p) ? "是" : "否");   /* 地址比较得真 */
printf("  *p == x       ? %s\n", (*p == x) ? "是" : "否");   /* 值比较得真 */

*p = 100;
printf("  执行 *p = 100 之后，x 的值变成了 %d\n", x);         /* x 变成 100 */
x = 200;
printf("  执行 x = 200 之后，*p 的值变成了 %d\n", *p);         /* *p 变成 200 */

p = q;              /* ★ 关键：改指向不搬数据 */
*p = 777;
printf("  把 p 改指向 y 之后，*p = %d，而 x 仍然是 %d\n", *p, x);
```

**★ 学生必问**：「`p = q` 会不会把 y 的数据搬到 x 的地址上？」

**答案：不会。** 指针赋值只是改 `p` 这 8 个字节的内容，不搬任何数据。数据还在原地址上，只是我们从此通过另一个名字看它。

### 4.2 精读 `demo_pointer_arithmetic`

**硬证据代码**

```c
double d[4] = {1.5, 2.5, 3.5, 4.5};     /* 8 字节/格 */
float  f[4] = {1.5f, 2.5f, 3.5f, 4.5f};/* 4 字节/格 */

/* 逐元素打印地址，肉眼就能看出步长 */
for (i = 0; i < 4; i++) printf("    d[%d] = %5.1f  地址 = %p\n", i, d[i], (void *)&d[i]);

double *p = d;
double *q = d + 1;
long long step  = (long long)(q - p);            /* = 1（元素个数） */
long long bytes = (long long)((char *)q - (char *)p);  /* = 8（真实字节） */
```

**为什么要同时算两个**：`q - p` 演示「C 定义的指针差」，`(char*)` 强转演示「真实字节差」。两个数字摆在一起，学生一眼明白 `p+1` 的两层含义。

**注意 `long long` 而不是 `int`**：指针差类型是 `ptrdiff_t`（64 位），存进 `int` 在超大数组上会溢出。

### 4.3 精读 `demo_pass_by_pointer`

```c
static void by_value(int a)
{
    printf("    [by_value ]  形参 a 的地址 = %p（和调用者不同！）\n", (void *)&a);
    a = 999;      /* 只改了副本 */
}

static void by_pointer(int *a)
{
    printf("    [by_pointer] 形参 a 里装的地址 = %p（和调用者相同！）\n", (void *)a);
    *a = 999;     /* 直接改调用者的变量 */
}
```

**判据**：两个函数都打印形参地址，和 `&v` 对比——`by_value` 里 `&a ≠ &v`（两块内存，改副本）；`by_pointer` 里 `a == &v`（同一块内存，改原件）。

**为什么两个函数都要打印**：只打印值的话，学生会怀疑「是不是 printf 时机不对」。打印**地址**才是硬证据。

### 4.4 精读 `vec_push`（全课程最容易错的 15 行）

```c
static void vec_push(Vec *v, int value)
{
    if (v == NULL || v->data == NULL) {          /* ① 双重判空 */
        printf("    [vec_push] 收到空指针，什么都没做\n");
        return;
    }
    if (v->size == v->cap) {                     /* ② 满了？ */
        int new_cap = (v->cap == 0) ? 1 : v->cap * 2;
        int *tmp = (int *)realloc(v->data, (size_t)new_cap * sizeof(int));  /* ③ */
        if (tmp == NULL) {                       /* ④ realloc 失败 */
            printf("    [vec_push] realloc 失败（内存不足），本次放弃\n");
            return;                               /*    保持原状，状态安全 */
        }
        printf("    [vec_push] 容量 %d → %d，realloc 完成（数据已自动搬运）\n",
               v->cap, new_cap);
        v->data = tmp;                            /* ⑤ 只有成功才更新 */
        v->cap  = new_cap;
    }
    v->data[v->size] = value;                     /* ⑥ 装进下一个空位 */
    v->size++;                                    /* ⑦ 逻辑长度 +1 */
}
```

| 行 | 为什么这么写 |
|---|---|
| ① | Day 4 铁律：`v` 可能是 `&some_vec`，`v->data` 可能是从未 `vec_create` 过的野值 |
| ② | `size == cap` 是"已满"的判断条件，两者分别代表"用了多少"和"能装多少" |
| ③ | ★ 必须用**临时指针** `tmp` 接 realloc 的返回值 |
| ④ | 失败时**什么都不改**，函数安全返回，上层 `size`/`cap` 和 `data` 仍一致 |
| ⑤ | 只有确认成功才写回。写成 `v->data = realloc(...)` 就毁了 |
| ⑥⑦ | `size` 既是下标（下一个空位）也是"用了几格"，与 `cap` 不能混 |

> **★ 建议老师让学生把 `vec_push` 抄 3 遍。** 那一行 `int *tmp = realloc(...)` 是全课程最容易写错、也最难 debug 的代码。

### 4.5 精读 `demo_wild_pointer`

**两个教学脚手架（真实工程里不要这么写）**

```c
typedef void (*FreeFn)(void *);
static FreeFn volatile g_releaser = free;  /* volatile 函数指针 */
static int *g_box;                         /* 全局"盒子"装指针 */
static int *make_block(int n);             /* 把 malloc 藏起来 */
static void show_box(const char *tag);     /* 打印地址 + 判空结果 */
```

**为什么需要它们**：gcc 13 内置了 `-Wuse-after-free` 和 `-Wdangling-pointer`，只要它看出「free 之后还用了同一个指针」就报警告。**本课程要求零警告**，所以：脚手架 A（野指针）把 `free` 包在 `volatile` 函数指针里；脚手架 B（悬垂指针）把地址转成 `uintptr_t` 整数再转回来。

**真实工程应该怎么做**：把危险代码单独放一个文件，编译时给那个文件关掉这两个警告；或者写最小复现程序 + valgrind。

### 4.6 精读 `demo_pointer_map`（收尾：后面 10 天里哪些地方是指针）

```
① 权重指针（TransformerWeights 里 12 个字段全是 float*）
   都指向同一块 59MB 内存的不同位置。Day 8 的 memory_map_weights()：
       w->wq = ptr;
       ptr += n_layers * p->dim * (p->n_heads * head_size);
   就是一个指针在数组里「走」—— 今天的指针算术就是那行的基础。

② 词表指针（Tokenizer 的 vocab 数组）
   p->vocab[i].text          // 取出第 i 个词的文本
   等价的纯指针写法：(*(p->vocab + i)).text

③ 激活缓冲区（RunState 里 13 个字段全是 float*）
   s->x[i]                   // 第 i 个激活值
   -> 是结构体指针的成员访问运算符，写法是 s->x 而不是 (*s).x
   必须用 calloc 分配（malloc_run_state 里全是 calloc），
   因为生命周期比任何一次函数调用都长 —— 这正是「不能返回局部变量地址」
   那条规则的实际应用。

④ mmap 的返回值
   *data = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
   if (*data == MAP_FAILED) ...     // 失败判断，Day 8 重点
   mmap 的本质就是「操作系统把文件的一段映射到你的地址空间，
   然后返回这段空间的起始地址」—— 返回的就是指针。
```

---
 
 

##  常见错误

### 1. `Segmentation fault (core dumped)` 找错地方

**99% 是内存出错**，按这个顺序排查：

| 可能原因 | 怎么检查 | 怎么修 |
|---|---|---|
| 数组越界 | 看下标有没有 `>= 长度` | 加边界判断 |
| 空指针解引用 | 打印 `%p` 看是不是 `(nil)` | 加 `if (p == NULL) return;` |
| free 后继续用 | `valgrind` | free 后立刻置 NULL |
| 返回了局部变量地址 | 编译器警告 / valgrind | 改用输出参数或 calloc |
| 栈溢出（递归太深） | 递归深度 | 改成循环 |

### 2. `p = realloc(p, n)` —— C 语言第一大坑

```c
/* ❌ 失败时永久泄漏 */
p = realloc(p, n * sizeof(int));

/* ✅ 永远这样写 */
int *tmp = realloc(p, n * sizeof(int));
if (tmp == NULL) { /* 处理失败，p 仍然有效 */ }
p = tmp;
```

### 3. `int *p = malloc(3); p[3] = 1;` —— 越界但不报错

`malloc(3)` 只保证 `[0]`~`[2]` 合法。写 `[3]` 在很多机器上"能用"（堆后面还有别的块），但越界到页边界就段错误。**valgrind 第一时间抓出来。**

### 4. `const char *p = "abc"; p[0] = 'X';` —— 段错误

字符串字面量在 `.rodata` 只读段。必须用 `char buf[] = "abc";` 才能写。

### 5. `printf("%p", p)` 没强转

`%p` 的参数应该是 `void*`，传 `int*` 在 `-Wall` 下会警告。统一写 `printf("%p", (void *)p)`。

### 6. 用 `sizeof(指针参数)` 求数组长度

函数里 `sizeof(a) / sizeof(a[0])` 恒等于 2（8/4），永远算不对。必须传 `n`。

### 7. 忘记判 `malloc` 的返回值

```c
int *p = malloc(3 * sizeof(int));
p[0] = 1;          /* malloc 失败时这里就是段错误 */
```

申请后**第一件事**就是判空。

### 8. 交换两个数忘了临时变量

```c
a = b; b = a;      /* 两边都变成 b 的老值 */
t = a; a = b; b = t;   /* ✅ */
```

### 9. `for (i = 0; i <= n; i++)` 的 off-by-one

`i <= n` 会访问 `a[n]`，越界一个元素。多写一个 `float*` 参数时几乎必错。

---
 
