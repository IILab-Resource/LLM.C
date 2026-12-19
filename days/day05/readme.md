# 第 5 天 · 把几千万个数字装进一个文件

> **一句话目标**：从 59MB 的 `data/stories15M.bin` 里读出前 28 个字节，知道这个模型有 6 层、288 维、32000 词的词表，并手算校验文件大小。

---

## 一、为什么要学这个（15 分钟）

### 1.1 ① 是什么：一个训好的神经网络，在计算机里长什么样

```text
★ 一个训好的神经网络，没有意识，没有灵魂，它就是一个文件。

  59MB 的 stories15M.bin，里面全是 0 到 255 的字节，
  没有任何一处写着"请给我讲个故事"。
  它自己不会运行，自己什么也做不了。

  你写的那个程序之所以能写故事，唯一的区别是：
  它把这个文件读进了内存。
```

所以**顺序是死的**：

```text
先有文件 → 先把文件读进来 → 才知道有几个权重、权重怎么排
         → 才知道该往第几个地址写 → 才谈得上"算"
```

我们造了 4 天的内存、指针、函数，全都是为了伺候这一个文件。

### 1.2 ② 为什么需要它：如果不读这个文件会怎样

```text
没有这个文件：
  你的程序里没有任何一个数字是有来历的
  你甚至不知道"这个模型该用几维的向量"
  故事无论怎么写都是你编的，不是模型生成的
```

读进来之后，你拿到的第一样东西是这个：

```text
偏移 0                    偏移 28
├──────────────────────┤ ├──────────────────────────────────────────┤
│ Config：7 个 int      │ │ 15,204,000 个 float 的权重                │
│ = 7 × 4 = 28 字节     │ │ = 60,816,000 字节                        │
└──────────────────────┘ └──────────────────────────────────────────┘
```

读完这 28 字节，你就知道这个 59MB 文件里剩下的 99.99% 是什么了——而且能**手算证明**：

```text
28 + 15,204,000 × 4 = 60,816,028 字节   ← 与 ls -l 的结果完全一致
```

这就是"我们真的读懂了这个文件"的第一份证据。

### 1.3 ③ 为什么是这种形式：文件落到内存里只有三种形态

今天要搞清一件很具体的事：**"文件"落到内存里到底是什么？**
答案只有三种，每一种对应一个 C 类型，今天全部亲手见一遍：

```text
文件里的形态          内存里的形态              C 的类型
────────────────────────────────────────────────────────
文本                  以 '\0' 结尾的字节序列      char[] / char*        ← 第 1~2 段
结构化数据（若干整数）  一个打包的整体            struct                ← 第 3 段
原始字节（模型权重）    连续的 float 数组          float* / mmap        ← 第 4~6 段
```

**为什么这三种都要会**：因为后面 8 天每天都要用到其中一种 ——
分词器读词表文件用 `char*`（文本），加载模型头用 `struct`，映射权重用 `float*`。

### 1.4 ④ 用 C 手写出来：今天的落点很硬

```c
FILE *f = fopen("data/stories15M.bin", "rb");
Config cfg;
fread(&cfg, sizeof(Config), 1, f);      /* 读出 7 个超参数 */
```

然后手算 `28 + 15204000×4 == 60816028`，和 `ftell` 拿到的真实文件大小对账。
**分毫不差的那一刻，你就算真正读懂了这个文件。**

### 1.5 ⑤ 它在整体流程里的位置

```text
今天的这 7 个 int 从文件里一读出来，就是 struct Config
  → Day 8 加载权重的第一个参数就是它
  → 后面 6 天所有的循环层数、维度、词表大小，全都从这 7 个数字里取

今天用 fread 只读 28 字节，Day 8 用 mmap 映射整份 60MB
  → 同一个文件、两种读法，区别只是"要多少，读多少"

今天这个"必须先把文件读进来才能算"的前提，就是整个推理程序的第 0 步
  → 到 Day 14 你会看到，main() 的前三行仍然是今天的 read_config()
```

---

## 二、必备知识速查

### 2.1 字符与字符串

| 写法 | 类型 | 能否写 | 位于 |
|---|---|---|---|
| `char c = 'A';` | 单个字符 | ✅ | 栈 |
| `char s[16] = "token";` | 字符数组 | ✅ | 栈 |
| `char *p = s;` | 指向数组首元素 | ✅ | — |
| `const char *p = "token";` | 指向字面量 | ❌ | `.rodata` 只读段 |
| `char *p = "token";` | 危险写法 | 写了就崩 | `.rodata` 只读段 |

**C 字符串的定义只有一条：结尾必须有一个 `'\0'`（值为 0 的字节）。**

| | `strlen("token")` | `sizeof("token")` |
|---|---|---|
| 结果 | 6 | 7 |
| 差别 | 不数 `'\0'` | 数 `'\0'`（字面量类型是 `const char[7]`） |

### 2.2 五个字符串函数

| 函数 | 作用 | ★ 最容易错的点 |
|---|---|---|
| `strlen(s)` | 数长度（到 `'\0'` 为止，不含） | 传进来的数组必须有 `'\0'` |
| `strcmp(a,b)` | 比大小 | **相等返回 0**，所以判断相等要写 `== 0` |
| `strcpy(dst,src)` | 拷贝 | **会覆盖 dst 且不检查容量** |
| `sprintf(buf,fmt,...)` | 格式化写进 buf | 不检查长度，会写爆 buf |
| `sscanf(str,fmt,...)` | 从 str 解析出多个值 | **返回值必须检查** |

| `strcmp` 返回 | 含义 |
|---|---|
| `0` | 相等 |
| 负数 | a < b |
| 正数 | a > b |

> ❌ `if (strcmp(a, b))` —— 把"相等"当成了"不等"，逻辑完全反了。必须写 `if (strcmp(a, b) == 0)`。

### 2.3 结构体与 typedef

| 写法 | 含义 |
|---|---|
| `struct Config { int a; };` | 定义一个结构体类型 |
| `typedef struct Config Config;` | 起别名，之后写 `Config` 而不用 `struct Config` |
| `typedef struct { int a; } Config;` | 定义 + 别名一步到位（本课程用法） |
| `p->field` | 访问**结构体指针**的字段（等价于 `(*p).field`） |
| `s.field` | 访问**结构体变量**的字段 |

### 2.4 文件 I/O

| 函数 | 作用 | ★ 注意 |
|---|---|---|
| `fopen(path, "rb")` | 二进制读 | 读模型文件**必须**用 `rb` |
| `fopen(path, "wb")` | 二进制写 | 文件不存在会创建，存在会清空 |
| `fread(p, size, n, f)` | 读 n 个 size 字节的元素 | 第三参数是**元素个数**；返回值必须检查 |
| `fwrite(p, size, n, f)` | 写 n 个元素 | 同上 |
| `fseek(f, 0, SEEK_END)` | 移到文件末尾 | 与 `ftell` **必须配对** |
| `ftell(f)` | 当前位置（= 文件总大小） | 单独调用只能拿到当前位置 |
| `rewind(f)` | 移回文件开头 | 等价于 `fseek(f, 0, SEEK_SET)` |
| `fclose(f)` | 关闭并 flush | 每个 `fopen` 都要配一个 |

**格式符**

| 写法 | 输出 |
|---|---|
| `%02X` | 2 位十六进制（打印单字节） |
| `%08X` | 8 位十六进制（打印文件偏移） |
| `%.2f` | 保留 2 位小数 |
| `%-6d` | 左对齐占 6 列 |

---

## 三、核心概念详解

### 3.1 字符数组 vs 字符串 vs 字符串字面量

**定义**：C 字符串 = **以 `'\0'` 结尾的 char 字节序列**。

**图示**

```
char s[8] = "AB";
  ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
s →│ 'A' │ 'B' │'\0' │  ?  │  ?  │  ?  │  ?  │  ?  │
  └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
  s[0] s[1] s[2]
        ↑ '\0' 之后是未使用的空间（不是字符串的一部分）

字符串字面量 "AB" 在只读数据段 .rodata：
  ┌─────┬─────┬─────┐
  │ 'A' │ 'B' │'\0' │   ← 编译进可执行文件，加载后映射为 PROT_READ
  └─────┴─────┴─────┘     试图写它 → CPU 报写保护错误 → Segmentation fault

char empty[8] = {'a', 'b'};     ← 没有 '\0' 的字符数组
  ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
  │ 'a' │ 'b' │  0  │  ?  │  ?  │  ?  │  ?  │  ?  │   C 语言会帮你补 0
  └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
  ⚠️ 这个例子恰好安全。若逐字节填成全非 0，对它调 strlen/printf("%s")
     会一路读下去，直到撞上数组外某个碰巧为 0 的字节 → 越界读、可能乱码。
     这就是 buffer overread 的经典形态：没崩，但你拿到的是垃圾。
```

**最小代码 + 为什么 `const` 很重要**

```c
const char *p = "hello";   /* ✅ 类型上禁止你写 */
char *q = "hello";         /* ⚠️ gcc 警告（-Wwrite-strings），写了就崩 */
```

**两种 `const` 用法**

| 写法 | 能改指向吗 | 能改内容吗 | 用在哪 |
|---|---|---|---|
| `const char *p` | ✅ `p = "world"` | ❌ | 函数只读字符串：参数首选 |
| `char *const p` | ❌ | ✅ | 指针固定写一个缓冲区 |

**查词表这类只读字符串的参数一律用第一种**：

```c
int str_lookup(const char *str, const Token *vocab, int n_tokens);
/*                             ↑ const：只读这张词表，一个字节都不改 */
```

**常见坑**

- ❌ 没 `'\0'` 的 char 数组当字符串用
- ❌ `char s[16] = "a very long token text";` 刚好多一个字符 → `s[16]` 的 `'\0'` 被吃掉
- ❌ 往字面量写 → 段错误（今天第 1 个 demo 会安全降级演示这一点）

---

### 3.2 `strlen / strcmp / strcpy`

**`strcmp` 的返回值语义（最常错的地方）**

```c
strcmp("llama", "llama")   = 0      /* 相等 */
strcmp("llama", "llamabc") = 负数   /* a 是 b 的前缀 */
strcmp("llamabc", "llama") = 正数   /* b 是 a 的前缀 */
```

所以判断相等**只能**写 `if (strcmp(a, b) == 0)`。

**手写一遍 strcmp 的核心洞察**

```c
int i = 0;
while (a[i] != '\0' && b[i] != '\0' && a[i] == b[i]) i++;
return a[i] - b[i];        /* 一行统一处理全部四种情况 */
```

循环停下来只有四种情况：

| 停下原因 | `a[i] - b[i]` | 结果 |
|---|---|---|
| 都不是 `'\0'` 但不相等 | 差值 | 大小关系正确 |
| 两个都是 `'\0'` | 0 | 相等 |
| 只有 a 是 `'\0'` | `0 - 正数` = 负 | a 更短 |
| 只有 b 是 `'\0'` | `正数 - 0` = 正 | b 更短 |

> ★ 循环条件里**必须同时判 `!= '\0'`**，否则两个空串比较时 `'\0' == '\0'` 永远成立，会死循环。这是练习第 1 题的核心考点。

**`strcpy` 的两个危险**

```c
char dst[32];
memset(dst, '?', sizeof(dst));      /* 先用脏数据填满 */
strcpy(dst, "tokenizer");           /* 覆盖前 9 个字节 */
```

- ❌ **会覆盖** dst 原来的内容
- ❌ **不知道 dst 有多大**：`dst` 只有 4 字节而 src 有 30 字节 → 缓冲区溢出 → 踩坏栈

**安全替代**：`snprintf(dst, sizeof(dst), "%s", src)`（自己写容量）。

---

### 3.3 `sprintf` / `sscanf`：C 的格式化黑魔法

**为什么分词器重度依赖它们**

```
合并两个 token 的文本：sprintf(buf, "%s%s", left, right);
解析命令行参数：      sscanf(arg, "-t%f", &temperature);
调试打印一行配置：    sprintf(line, "dim=%d vocab=%d", dim, vocab);
```

**最小代码**

```c
char line[128];
int dim = 288, n_layers = 6;
float temperature = 0.8f;

sprintf(line, "stories15M: dim=%d, n_layers=%d, T=%.1f", dim, n_layers, (double)temperature);
/* → "stories15M: dim=288, n_layers=6, T=0.8" */

int n = sscanf(line, "dim=%d layers=%d temp=%f", &dim, &n_layers, &temperature);
/* n = 3（成功解析 3 项） */
```

**格式串里的空格很关键**

| 格式串 | 能匹配 | 不能匹配 |
|---|---|---|
| `"%f %d"` | `"1.75 65"`、`"1.75    65"`、`"1.75\n65"` | `"1.7565"`（会被当成一个数） |
| `"%f%d"` | `"1.7565"` | `"1.75 65"`（遇到空格就停） |

`sscanf` 里的空格表示"这里允许任意多个空白"；而 `%f` 本身也会自动跳过前导空白。

**sscanf 返回值实测（solutions 里有完整程序）**

| 输入 | 返回值 n | 结论 |
|---|---|---|
| `"1.75 65"` | 2 | 两项都成功 |
| `"1.75"` | 1 | `w` 是**未定义值，绝不能用** |
| `"abc"` | 0 | 两个变量都是未定义值 |
| `""` | -1（EOF） | 字符串已到末尾 |
| `"1.75 65 extra 文字"` | 2 | 多余输入不影响前面的解析 |

> ★ **返回值为 0 时变量保持旧值或未定义。** 不检查返回值就拿去做 BMI 计算，程序会带着垃圾参数继续跑——这是 C 里最阴的一类 bug。

---

### 3.4 结构体 `Config`：今天的主角

**为什么需要结构体**

前面用 7 个独立 `int` 存超参数有两个致命问题：

1. **传参麻烦**：`void build(dim, hidden_dim, n_layers, ...)` 一长串
2. **顺序容易错**：第 3 个参数到底是不是 `n_layers`？只能靠数

结构体把它们打包成一个整体，可以整体传、整体存、整体读写文件。

**逐字段看 stories15M.bin 的 7 个超参数**

| 字段 | 值 | 含义 |
|---|---|---|
| `dim` | 288 | 隐藏状态维度：一次 matmul 之后的向量长度 |
| `hidden_dim` | 768 | 前馈网络（FFN）内部维度 |
| `n_layers` | 6 | Transformer 层数（这个模型只有 6 层，非常小） |
| `n_heads` | 6 | 注意力头数 → `head_size = dim / n_heads = 288/6 = 48` |
| `n_kv_heads` | 6 | KV 头数（< `n_heads` 时启用 GQA；这里相等，没生效） |
| `vocab_size` | 32000 | 词表大小（BPE 分词器的 token 总数） |
| `seq_len` | 256 | 最大序列长度（一次最多看多少个 token） |

**为什么这 7 个字段全用 `int`（4 字节）而不是 `long`（8 字节）？**

1. **范围够**：词表 32000、层数 6，最大的也就几万，`int` 的 ±21 亿绰绰有余
2. **省一半**：`sizeof(Config)` 直接决定文件头大小，7 个 `long` 就是 56 字节
3. **无对齐浪费**：7 个 `int` 正好 28 字节，一个空洞都没有
4. **和 Python 侧解耦**：`PyTorch` 的 `nn.Linear` 参数是 `int64`，但这些是"配置常量"不是"数据量"

**结构体定义（必须与 `.bin` 文件完全一致）**

```c
typedef struct {
    int dim;         /* 隐藏状态维度 dim：一次矩阵乘法后的向量长度 */
    int hidden_dim;  /* 前馈网络隐藏维度：FFN 内部把 dim 升维到这么大 */
    int n_layers;    /* 层数 n_layers：Transformer 堆了几层 */
    int n_heads;     /* 注意力头数 n_heads：dim 必须能被它整除 */
    int n_kv_heads;  /* KV 头数 n_kv_heads：< n_heads 时启用 GQA 省显存 */
    int vocab_size;  /* 词表大小：负值是「权重不共享」的暗号 */
    int seq_len;     /* 最大序列长度：一次推理最多能看多少个 token */
} Config;
```

> ★ **字段顺序绝对不能改。** 因为 `fread` 是"按内存字节顺序"读进来的，顺序一变读出来的值就全错位了。这就是"数据结构即文件格式"。

**文件头的字节布局（小端 little-endian）**

```
偏移 0   4   8   12  16  20  24
  dim  hid  nl   nh  nkv  vs   sl

文件里的实际字节（288 = 0x120，小端存成 20 01 00 00）：
偏移 0x00: 20 01 00 00    ← dim = 288
偏移 0x04: 00 03 00 00    ← hidden_dim = 768
偏移 0x08: 06 00 00 00    ← n_layers = 6
偏移 0x0C: 06 00 00 00    ← n_heads = 6
偏移 0x10: 06 00 00 00    ← n_kv_heads = 6
偏移 0x14: 00 7D 00 00    ← vocab_size = 32000（0x7D00）
偏移 0x18: 00 01 00 00    ← seq_len = 256
偏移 0x1C: B0 0A 75 BD    ← 第 0 个权重 float 的头 4 个字节
```

**★ 小端存储解释**

```
288 的十六进制是 0x00000120，按「高字节 → 低字节」写是：00 00 01 20
但 x86 和 ARM 都是小端：低位字节放低地址，所以文件里存的是：20 01 00 00

这正是 fread 读进内存后能被 int 直接当整数用的原因：
CPU 读内存也是小端，两边字节顺序天然一致，零转换成本。

反过来：把这种 .bin 搬到大端机器上跑，dim 会变成 0x20010000
= 536956928，一 malloc 就段错误。
```

**`vocab_size` 的负值暗号**：这一个字段同时携带了两个信息，**符号位是暗号**。

为什么要这样设计？因为"输出分类器的权重要不要单独存一份"这个开关，
不值得为它多定义一个字段；而它在文件里只影响"末尾还有没有多一坨数据"，
必须和词表大小一起传下去。于是最省的办法是**借 `vocab_size` 的符号位**：

```c
/* 一个最小的示意实现：先记下符号，再把大小恢复成正数 */
int shared_weights = (config->vocab_size > 0) ? 1 : 0;   /* ① 先记暗号 */
config->vocab_size = abs(config->vocab_size);             /* ② 再取绝对值当大小用 */
```

| 文件里存的值 | 含义 | 后果 |
|---|---|---|
| `+32000` | **权重共享** | `wcls` 复用 `token_embedding_table`，不额外占空间 |
| `-32000` | **权重不共享** | 文件末尾还存着一份独立的 `wcls`（`vocab_size × dim` 字节） |

`stories15M.bin` 存的是 `+32000`，说明输出层和嵌入表共享权重——这是 LLM 的标准做法，也是模型能训得动、文件能瘦下来的关键。

---

### 3.5 文件 I/O：为什么模型文件必须用 `"rb"`

**文本模式在 Windows 上会做"翻译"**

```
读的时候：把文件里的 '\n' (0x0A) 变成 '\r\n' (0x0D 0x0A)
写的时候：把 '\n' 变成 '\r\n'
```

也就是说，`fread` 想读 28 字节，读回来可能只有 32 字节的内容被"改写"过。

**对 `stories15M.bin` 的后果（每一处都会算错）**

| 后果 | 解释 |
|---|---|
| `Config` 的 7 个 `int` 被改坏 | `dim` 读出来是垃圾值 → `malloc` 巨大数字 → 段错误 |
| `fread` 返回字节数对不上 | 权重全部错位 → 输出乱码 |
| 权重里的 `0x0A` 被当成换行 | 随机浮点数里到处都是 `0x0A`，全被污染 |

> ★ **在 Linux/macOS 上 `"r"` 和 `"rb"` 效果一样**，所以你在自己电脑上测不出来，但学员的 Windows 机器上 100% 会崩。**这就是必须无条件写 `"rb"` 的原因。**

**文件大小的正确拿法**

```c
if (fseek(f, 0, SEEK_END) != 0) { /* 失败处理 */ }
long real_size = ftell(f);      /* 移到末尾后 ftell 就是总字节数 */
rewind(f);                      /* 送回开头，不影响后续操作 */
```

`fseek` + `ftell` **必须配对**：只 `ftell` 不 `fseek`，拿到的是当前位置不是文件大小。

**通用工具函数应该"保存并恢复现场"**

```c
long save_pos = ftell(f);                        /* 记住 */
fseek(f, 0, SEEK_END);
long size = ftell(f);
fseek(f, save_pos, SEEK_SET);                    /* 放回 */
```

调用前后状态不变，这样这个函数才是安全的通用工具。

**fopen 失败绝不能直接 exit**

```c
/* ❌ 不推荐：直接崩，学员看不到任何有用信息 */
if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }

/* ✅ 本课程的做法：给一句人话 + 备用路径 + 正常返回 */
FILE *f = fopen(path, "rb");
if (f == NULL) {
    printf("  ✗ 打不开：%s（文件不存在 / 路径不对 / 没有读权限）\n", path);
    f = fopen("../data/stories15M.bin", "rb");   /* 备用路径 */
    if (f != NULL) return f;
    printf("  请确认你在 LLM.C 目录下运行：ls -l data/\n");
    return NULL;    /* ← 返回 NULL，让调用者决定；最差也只是没有文件数据 */
}
```

**路径处理策略（今天新增的实用经验）**

1. 命令行参数优先：`./day05 别的模型.bin`
2. 参数没给就用默认 `"data/stories15M.bin"`
3. 默认路径失败再试 `"../data/stories15M.bin"`（从 `days/` 目录里运行的情况）
4. 全失败给出清晰提示并正常退出（`return 1`），而不是崩在半路

---

## 四、代码精读（`days/day05_load_file.c` 逐段讲解）

文件共 7 个 demo，`main()` 里按顺序调用。

| # | 内容 | 解决什么问题 |
|---|---|---|
| 1 | `demo_char_array_vs_string` | 字符数组 vs 字符串 vs 字面量 |
| 2 | `demo_str_functions` | `strlen` / `strcmp` / `strcpy` |
| 3 | `demo_sprintf_sscanf` | 格式化读写的正反两面 |
| 4 | `open_model_file` + `file_open_hint` | 路径兜底 + 人话错误提示 |
| 5 | `hexdump` | 三列 hexdump（偏移 + 十六进制 + ASCII） |
| 6 | `read_config` + `print_config` | 读出并翻译 7 个超参数 |
| 7 | `verify_file_size` | 手算校验：28 + 15204000×4 == 60816028 |
| 8 | `demo_fwrite_roundtrip` | 结构体 ↔ 二进制是双向的 |

### 4.1 精读 `hexdump`

**核心循环**

```c
unsigned char buf[256];
size_t got = fread(buf, 1, (size_t)n, f);   /* ★ 先读到 buf */
if (got != (size_t)n) { /* 提示文件可能到此为止 */ }

for (i = 0; i < (int)got; i += 16) {
    printf("  %08X   ", i);                 /* 偏移量：8 位十六进制 */
    for (k = 0; k < 16; k++) {
        if (i + k < (int)got) {
            printf("%02X ", buf[i + k]);     /* ★ 强转 (unsigned char) 很关键 */
        } else {
            printf("   ");                    /* 末尾补空格对齐 */
        }
        if (k == 7) printf(" ");              /* 中间多一个空格，人眼分组 */
    }
    printf("  ");
    for (k = 0; k < 16 && i + k < (int)got; k++) {
        unsigned char ch = buf[i + k];
        printf("%c", (ch >= 0x20 && ch <= 0x7E) ? (char)ch : '.');  /* 不可打印打成 '.' */
    }
    printf("\n");
}
rewind(f);   /* ★ 送回开头，保持"不改调用者状态" */
```

| 细节 | 为什么 |
|---|---|
| `unsigned char` 而不是 `char` | x86 上 `char` 有符号，`0xB0` 会被当 `-80`，`%X` 打出来是 `FFFFFFF0` 而不是 `B0` |
| ASCII 列过滤 `0x20~0x7E` | 权重是随机浮点数，直接打印会把终端搞得一团糟 |
| `(int)got` 强转 | `got` 是 `size_t`（无符号），和 `int` 比较会触发符号转换警告 |
| 末尾 `rewind` | 让调用者可以继续 `fread`，函数不改外部状态 |

**真实输出（我们的程序跑出来的前 4 行）**

```
偏移量    十六进制（16 字节/行）                     ASCII
--------  ----------------------------------------  ------------------------
00000000   20 01 00 00 00 03 00 00  06 00 00 00 06 00 00 00    ...............
00000010   06 00 00 00 00 7D 00 00  00 01 00 00 B0 0A 75 BD   .....}........u.
00000020   48 92 6E BC C5 64 D9 3D  B1 5B B1 3C A2 10 8E BB   H.n..d.=.[.<....
00000030   80 42 E4 BB 60 61 1A 3C  BE 5C EE 3C 3D 80 C5 3C   .B..`a.<.\.<=..<
```

对照命令：`xxd -l 256 data/stories15M.bin`

### 4.2 精读 `read_config`

```c
static int read_config(FILE *f, Config *out)
{
    size_t n;

    if (f == NULL || out == NULL) {            /* ★ 双重判空 */
        printf("  [错误] 文件或目标指针是 NULL，无法读取 Config\n");
        return 0;
    }

    n = fread(out, sizeof(Config), 1, f);
    if (n != 1) {                             /* ★ 返回值必须检查 */
        printf("  [错误] 读取 Config 失败：只读到 %zu 个元素（文件可能太短）\n", n);
        return 0;
    }
    printf("  ✓ fread 成功：读到 1 个 Config，占 %zu 字节\n", sizeof(Config));
    return 1;
}
```

**★ `fread` 三个参数的含义**

```c
fread(out, sizeof(Config), 1, f);
/*     ↑目标地址  ↑每个元素多大  ↑读几个元素 */
```

等价于 `fread(out, sizeof(Config) * 1, 1, f)`，但前一种写法更能表达意图"读 1 个 Config"。

**为什么不检查返回值很危险**：读失败时 `out` 里是**未初始化内存**。拿着它去 `malloc` 一个几百万字节的数组 = 大概率段错误，而且错误发生在很远的地方，极难定位。

### 4.3 精读 `estimate_param_count`（手算校验的核心）

```c
static long long estimate_param_count(const Config *p)
{
    long long head_size;
    long long kv_head_size;
    long long total;

    if (p == NULL) return 0;
    head_size    = p->dim / p->n_heads;          /* 288/6 = 48 */
    kv_head_size = p->n_kv_heads * head_size;     /* 6×48 = 288 */

    total = 0;
    total += (long long)p->vocab_size * p->dim;                        /* 嵌入表      */
    total += (long long)p->n_layers * p->dim * 2;                      /* 两个 RMSNorm */
    total += (long long)p->n_layers * p->dim * p->n_heads * head_size * 3;  /* wq/wk/wv */
    total += (long long)p->n_layers * p->dim * kv_head_size;           /* wo         */
    total += (long long)p->n_layers * p->dim * p->hidden_dim * 3;     /* w1/w2/w3   */
    total += p->dim;                                                   /* 最后的 RMSNorm */
    total += (long long)p->seq_len * head_size / 2 * 2;                /* RoPE 遗留区 */
    /* 输出分类器 wcls：本模型权重共享，不额外占空间 */
    return total;
}
```

**★ 为什么必须写 `long long` 强转**

```
13B 模型的 n_layers × dim × hidden_dim = 40 × 5120 × 13824 = 2,829,772,800
已经超过 int 的上限 2,147,483,647 —— 溢出后变成负数！

这就是加载权重时必须写 `unsigned long long n_layers = p->n_layers;` 的原因：
先把 `int` 维度提升到 64 位，再参与乘法。
```

**RoPE 遗留区（第 6 项）是干什么的**

```c
ptr += p->seq_len * head_size / 2;   // skip what used to be freq_cis_real (for RoPE)
ptr += p->seq_len * head_size / 2;   // skip what used to be freq_cis_imag (for RoPE)
```

早期 Llama 把 RoPE 的频率表预计算后存在文件里。现在改成运行时现算，但**文件格式保留了这块空间**，所以读取时 `ptr +=` 直接跳过：`256 × 48 / 2 × 2 = 12,288` 个 float。

### 4.4 精读 `verify_file_size`

```c
params        = estimate_param_count(p);                    /* 15,204,000 */
header_bytes  = (long long)sizeof(Config);                  /* 28 */
expected      = header_bytes + params * (long long)sizeof(float);  /* 60,816,028 */

/* 问文件系统要真实大小 */
if (fseek(f, 0, SEEK_END) != 0) { /* 失败处理 */ }
real_size = ftell(f);
rewind(f);

if ((long long)real_size == expected) {
    printf("\n  ✅ 完全吻合！这证明：\n");
    printf("     · 我们的 Config 结构体字段顺序和数量与文件完全一致\n");
    printf("     · 我们对文件布局的理解没有偏差\n");
    printf("     · 剩下的 %lld 个 float 就是 Day 8 要用 mmap 映射的权重\n", params);
} else {
    long long diff = (long long)real_size - expected;
    printf("\n  ❌ 不吻合，差 %lld 字节\n", diff);
    printf("       · 读到的不是 stories15M.bin（换一个模型，参数就变了）\n");
    printf("       · 模型权重不共享：文件末尾多了一份 wcls = vocab_size × dim\n");
}
```

**这个校验为什么重要**：它是"用数学证明我们读懂了文件"。

- 吻合 → 我们的 `Config` 定义和文件**逐字节一致**（字段顺序、数量、类型全对）
- 不吻合 → 差值本身就是线索（差 `vocab_size × dim` × 4 就是权重不共享）

**实际运行结果**

```
参数量（手算）        = 15204000 个
sizeof(Config)        = 28 字节
sizeof(float)         = 4 字节
权重占用的字节        = 15204000 × 4 = 60816000 字节
预期文件总大小        = 28 + 60816000 = 60816028 字节 (58.00 MB)
ftell 拿到的真实大小  = 60816028 字节 (58.00 MB)
✅ 完全吻合！
```

---
 

##  常见错误

### 1. `fopen` 用 `"r"` 读二进制文件

```
现象：Linux 上正常，Windows 上必崩。
原因：文本模式把 '\n' (0x0A) 翻译成 '\r\n' (0x0D 0x0A)。
解决：一律用 "rb" / "wb"，没有例外。
```

### 2. `fopen` 失败后直接 `exit`

```c
/* ❌ 学员只看到 "Couldn't open file"，不知道该改哪 */
if (!file) { fprintf(stderr, "Couldn't open file\n"); exit(EXIT_FAILURE); }

/* ✅ 给一句人话 + 备用路径 + 正常返回 */
if (f == NULL) { printf("打不开 %s，请确认在 LLM.C 目录下运行\n", path); return NULL; }
```

### 3. 忽略 `fread` / `fwrite` 的返回值

返回值是"实际读/写了多少个元素"。文件太短、磁盘满了都会少，此时缓冲区里是**未定义值**。

```c
if (fread(&config, sizeof(Config), 1, f) != 1) {
    printf("读取 Config 失败\n");
    return 0;
}
```

### 4. 忘记 `fclose`

`fclose` 会 flush 写入缓冲区。`FILE*` 是有限资源，泄漏多了 `fopen` 会返回 `NULL`（`EMFILE`）。每个 `fopen` 都要配一个 `fclose`。

### 5. `sscanf` 不检查返回值

```c
float h; int w;
sscanf(str, "%f %d", &h, &w);   /* ❌ 如果只解析出 1 项，w 是垃圾 */
if (sscanf(str, "%f %d", &h, &w) != 2) return;   /* ✅ */
```

### 6. `strcpy` 拷进定长数组

```c
char text[16];
strcpy(text, "a very long token text");   /* ❌ 写爆栈 */
strncpy(text, src, sizeof(text) - 1);     /* ✅ */
```

### 7. 结构体里放指针字段然后写文件

指针是 8 字节地址，写进文件读回来毫无意义。词表里的 `Token` 用 `char*`，
是因为**读文件之后才 `malloc`** 分配真实内存。

### 8. `fseek` + `ftell` 不配对 / 不恢复位置

量完文件大小忘了 `rewind`，后续 `fread` 会从文件末尾开始，读到 0 个元素。

### 9. 改了 `Config` 的字段顺序

`fread` 是按内存字节顺序读的，字段顺序一变，读出来的值全部错位——`dim` 可能变成 `n_layers` 的值。这个错误很难发现，因为**不会报错，只会算错**。

---
 
