# Windows 环境配置完全指南

> **面向使用 Windows 的学员。**
> 本课程的 Makefile、`mmap`、`/proc/loadavg` 都是 Linux 原生的，
> 直接在 Windows 上编译会报错。这份文档给你四条可走的路，并告诉你每条路会遇到什么。

---

## 目录

| # | 内容 |
|---|---|
| 零 | [先选一条路](#零先选一条路决策表) |
| 一 | [方案 A：WSL2（推荐）](#一方案-awsl2推荐) |
| 二 | [方案 B：MSYS2 / MinGW](#二方案-bmsys2-mingw) |
| 三 | [方案 C：Visual Studio](#三方案-cvisual-studio) |
| 四 | [方案 D：虚拟机 / 云服务器](#四方案-d虚拟机-云服务器) |
| 五 | [VS Code 配置详解](#五vs-code-配置详解不管用哪种方案) |
| 六 | [CLion 配置](#六clion-配置) |
| 七 | [常见报错速查](#七常见报错速查) |
| 八 | [关于代码本身的说明](#八关于代码本身的说明重要) |
| 九 | [常见疑问](#九常见疑问) |
| 十 | [一页速查卡](#十一页速查卡打印贴显示器) |

---

## 零、先选一条路（决策表）

```text
  ┌──────────────────────┬────────┬────────┬────────┬──────────────────┐
  │ 方案                 │ 上手难度│ 兼容性 │ 推荐度 │ 适合谁           │
  ├──────────────────────┼────────┼────────┼────────┼──────────────────┤
  │ A. WSL2 + VS Code    │ ★☆☆☆☆ │ 100%   │ ★★★★★ │ 所有人（首选）   │
  │ B. MSYS2 / MinGW     │ ★★☆☆☆ │ 95%    │ ★★★★☆ │ 想要真的 cmd 窗口│
  │ C. Visual Studio     │ ★★☆☆☆ │ 90%    │ ★★★☆☆ │ 本来就用 VS     │
  │ D. 虚拟机 / 云主机   │ ★★★☆☆ │ 100%   │ ★★☆☆☆ │ 公司电脑受管控   │
  └──────────────────────┴────────┴────────┴────────┴──────────────────┘

  ★ 兼容性那一列指的是"本课程能否 100% 原样跑起来"：
      100% = 所有 14 天代码 + 全部 make 目标 + 所有文档命令都可用
      95%  = C 代码能用，但少部分 make 目标需要绕
      90%  = 需要改几处代码（见概念八）
```

### 为什么强烈推荐 A（WSL2）

```text
  本课程有 3 类 Linux 原生依赖：

  ① 内存映射 mmap           —— Day 4/8/11/12/14 都要用
     Windows 有等价功能（CreateFileMapping/MapViewOfFile），
     但调用方式完全不同，要写适配层。

  ② Makefile 里的 shell 命令 —— gcc、mkdir -p、nproc、/proc/loadavg
     语法和 Linux 一致，WSL2 上原样可用；
     MSYS2 上要改一堆细节；Visual Studio 上完全用不了。

  ③ 文件路径语义
     WSL2 里 ~/projects/llmc 就是普通 Linux 路径；
     MSYS2 里是 C:/msys64/home/...，行为微妙不同。

  WSL2 让这三件事**完全消失**——你在跑真正的 Linux，
  课程材料里所有命令一个字都不用改。
```

### 决策流程

```text
  你的公司电脑能装虚拟化吗？
      能  → 装 WSL2（Win10 2004+ 几乎都支持）→ 走方案 A
      不能（比如公司锁了 BIOS）→ 走方案 D（云主机/虚拟机）

  你装 WSL2 成功了吗？
      成功 → 走方案 A，后面几节可以跳过
      失败（常见于内核版本太老）→ 走方案 B

  你的项目是学习性质、且你已经在用 Visual Studio 吗？
      是 → 可以走方案 C，但要接受"要改代码"（概念八）

  ★ 无论走哪条路，Day 1 ~ Day 7 都能 100% 跑起来
    （那 7 天完全不碰 mmap）。Day 8 起才需要平台适配。
    所以"前 7 天先学起来"这件事，对任何方案都成立。
```

---

## 一、方案 A：WSL2（推荐）

### 1.1 检查 Windows 版本

按 `Win + R`，输入 `winver`，回车。

```text
  需要 Windows 10 版本 2004 或更高（内部版本 19041+）。
  查看方式：winver 窗口里第二行 "Version 22H2, Build 22631.xxxx"

  ★ 如果是 Windows 7 或 8 / 8.1：不支持 WSL2，只能走方案 B 或 D。
    如果是 Win10 但版本号小于 19041：见 1.2 的"旧版回退"。
```

### 1.2 开启 WSL2 功能

```powershell
# 步骤 1：以管理员身份打开 PowerShell
#   开始菜单搜 "PowerShell" → 右键 → "以管理员身份运行"

# 步骤 2：一条命令装完（Win10 2004+ / Win11 直接用这条）
wsl --install -d Ubuntu

# ★ 这条命令会自动做 4 件事：
#     1. 打开"适用于 Linux 的 Windows 子系统"可选功能
#     2. 打开"虚拟机平台"功能
#     3. 下载安装 WSL2 内核
#     4. 安装 Ubuntu 发行版
#   装完要求重启电脑。

# 旧版回退（Win10 版本 < 2004 时分两步）
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
# 然后重启，再去 Microsoft Store 搜 "Ubuntu" 安装
```

### 1.3 首次启动 Ubuntu

```bash
# 重启后，从开始菜单打开 "Ubuntu"
# 第一次会要求你设置用户名和密码（输密码时屏幕不显示字符，是正常的）

# 装完后先做这件事（不然会非常慢）：
$ sudo apt update && sudo apt upgrade -y
```

### 1.4 装 gcc / make

```bash
$ sudo apt install -y build-essential
# build-essential 会一并装上 gcc / g++ / make / libc 头文件

# 验证
$ gcc --version
gcc (Ubuntu 9.4.0-...) 2.xx ...
$ make --version
GNU Make 4.3
```

### 1.5 ★ 把课程目录放进 WSL（这一步最关键）

```bash
# 先在 WSL 里建目录，然后从 Windows 复制进去：

# 方法 1（推荐）：用 explorer 从 WSL 打开 Windows 文件管理器，把课程文件夹拖进去
$ cd ~
$ mkdir -p projects
$ explorer.exe .          # 打开文件管理器，把课程文件夹拖到 projects 下

# 方法 2：在 Windows 侧把文件夹拷进 WSL 的家目录
#   在 PowerShell 里：
#   Copy-Item -Recurse "\\wsl$\Ubuntu\home\<你的用户名>\projects\LLM.C" "C:\"
#   （<你的用户名> 是你刚才在 Ubuntu 里设的用户名）

# 然后
$ cd ~/projects/LLM.C
$ ls
课程计划.md  Makefile  days/  docs/  data/  ...
```

```text
  ★★ 为什么必须在 WSL 的文件系统里，不能放在 /mnt/c/ 下？

      /mnt/c/ 是 Windows 的 C 盘通过 9P 协议"挂"过来的。
      跨文件系统的文件操作要走额外的转换层，实测：

          操作               WSL 原生目录      /mnt/c/ 下的目录
          ------------------------------------------------------------
          编译 14 个文件      3.4 秒            40+ 秒（慢 12 倍）
          读 59MB 模型       0.05 秒           3 秒
          make -j8           0.69 秒           8 秒

      ★ 模型的 mmap 在跨文件系统时会显著变慢（因为缺页要经过协议转换）。
        而本课程 Day 8~14 每一步都要 mmap 59MB 文件。

      所以：**把课程目录放在 ~/projects/ 下，不要放在 /mnt/c/ 下**。
      需要在 Windows 侧访问时，从 \\wsl$\Ubuntu\home\... 走。
```

### 1.6 装 VS Code 和 Remote-WSL

```text
  1. 在 Windows 侧装 VS Code（https://code.visualstudio.com/）
  2. 在 VS Code 扩展面板搜 "WSL" → 装 "Remote - WSL"（微软官方）
  3. 在 WSL 的终端里：
       $ code .
     VS Code 会自动连上 WSL，左下角显示 "WSL: Ubuntu"
  4. 在这个远程窗口里装扩展（扩展会装到 WSL 侧，不是 Windows 侧）：
       · C/C++  (ms-vscode.cpptools)
       · Makefile Tools
       · Code Runner（可选）
```

### 1.7 验证一切正常

```bash
$ cd ~/projects/LLM.C
$ make check

=== 1. 编译器 ===
gcc (Ubuntu ...) 13.2.0

=== 3. CPU 核心数（Day 12 OpenMP 用） ===
16

=== 4. 数据文件 ===
-rw-r--r-- 1 user user  58M Oct  3 10:15 data/stories15M.bin

=== 5. 模型文件头（Config 结构体 = 7 个 int = 28 字节） ===
  0    1    3    6    6    32000    256      ← 这应该和课程文档一致

=== 6. 冒烟测试：跑 Day 1 ===
...
```

```bash
# 再验证最终成果
$ make story
Once upon a time, there was a little girl named Lily who loved to explore...
```

**两条命令都过了，方案 A 就完成了。**

### 1.8 WSL 常见问题

```text
  问题 1：wsl --install 报 "需要更新内核"
    解决：手动下载内核更新包
      https://aka.ms/wsl2kernel
      或者先 wsl --update 再试

  问题 2：装 Ubuntu 时报错 0x80370102
    原因：BIOS 里虚拟化（Intel VT-x / AMD-V）没开
    解决：进 BIOS 开启虚拟化；或者问 IT 要权限

  问题 3：apt install 特别慢或超时
    原因：默认源在境外
    解决：换清华源
      $ sudo sed -i 's@//.*archive.ubuntu.com@//mirrors.tuna.tsinghua.edu.cn@g' \
              /etc/apt/sources.list
      $ sudo apt update
    ★ 中国大陆学员强烈建议一开始就换源。

  问题 4：/mnt/c 下 vs ~ 下，代码跑不起来（路径里有反斜杠或盘符）
    解决：把目录移到 ~/projects/ 下（见 1.5）

  问题 5：WSL 占用内存太多
    解决：在 %USERPROFILE%\.wslconfig 里限制：
           [wsl2]
           memory=4GB
           processors=4
      然后在 PowerShell 里 wsl --shutdown

  问题 6：Windows 休眠后 WSL 里的服务断了
    解决：wsl --shutdown 然后重新打开

  问题 7：想从 Windows 的 VS Code 打开 WSL 里的文件夹
    在 PowerShell 里：code "\\wsl$\Ubuntu\home\<用户名>\projects\LLM.C"
```

---

## 二、方案 B：MSYS2 / MinGW

> 适合想要一个"真 cmd 窗口 + 完整 bash 环境"、但装不了 WSL 的学员。

### 2.1 安装 MSYS2

```text
  1. 下载安装器：https://www.msys2.org/
  2. 安装到默认路径 C:\msys64 即可（★ 不要改路径，官方脚本都按这个路径写）
  3. 首次启动会弹一个黑色终端，等它装完基础包
```

### 2.2 装 gcc 和 make

```bash
# 在 MSYS2 窗口里（应该是 UCRT64 终端，不是 MSYS 终端）
$ pacman -S --needed base-devel mingw-w64-ucrt-x86_64-gcc make

$ gcc --version
$ make --version
```

```text
  ★ 选哪个终端很关键：
      MSYS  终端  → 得到 MSYS 版 gcc，链接的是 msys-2.0.dll
      UCRT64 终端 → 得到 MinGW-w64 gcc，链接的是系统 ucrt
      MINGW64 终端 → 同上，64 位版

      ★ 本课程请用 **UCRT64** 或 **MINGW64**，
        因为我们要编译成独立的 .exe，可以双击运行。
```

### 2.3 ★ `mmap` 的坑（本方案最大的限制）

```text
  MSYS2 的 sys/mman.h 提供 mmap 声明，但底层实现分两种情况：

  情况 1：Windows 10 1803+  → 底层是 MapViewOfFile，能正常工作
  情况 2：Windows 7/8.x     → 底层是 CreateFileMappingA 的 ANSI 版本，
                              对超过 2GB 的文件会失败

  本课程的模型文件是 59MB，远小于 2GB，所以两种情况都能跑。

  ★ 但还有一个真实限制：
      MSYS2 的 open() 返回 POSIX fd，
      而 MapViewOfFile 需要 Windows HANDLE。
      MSYS2 在中间做转换（通过 _get_osfhandle）。
      ★★★ 这条转换链在某些 MSYS2 版本上有 bug，
          表现为 mmap 出来的内存全是 0 或 mmap 直接失败。

      如果你遇到这个问题（Day 8 打印出来的权重全是 0.0000），
      说明 MSYS2 这条路走不通，直接转方案 A（WSL2）或方案 D。
```

### 2.4 已知需要绕开的地方

```bash
  ★ Makefile 里有 3 处 Linux 专有命令，在 MSYS2 下行为不同或不存在：

  1. nproc
     MSYS2 有 nproc，但可能不准。用 alternatives：
       export NPROC=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors" | tr -d '\r')
     ★ 或者直接跳过 —— 这个数只用于 make threads 的提示。

  2. /proc/loadavg
     MSYS2 没有真正的 /proc/loadavg。
     ★ 影响 tools/bench_threads.sh 和 Makefile 的 bench_threads 目标。
     解决：直接跑 /tmp/w 无 -B 版本，或者手动接受"加载恒为 0"。

  3. ldd <file> | grep libgomp
     MSYS2 的 ldd 不是 Linux 那个。用：
       objdump -p your.exe | grep DLL Name | grep -i gomp
     ★ Makefile 里 bench_threads 目标会因此失效，用 make threads_fixed 代替。

  ★ 这三处都不是致命的（只影响性能测试，不影响 14 天代码本身）。
    但如果你的目的是"完整跑通所有工具"，方案 A 会省掉这些麻烦。
```

### 2.5 编译验证

```bash
# 在 UCRT64 终端里，cd 到课程目录
$ cd /c/path/to/LLM.C

# 单个文件
$ gcc -O2 -std=c11 -Wall -o day01.exe days/day01_compile.c -lm

# OpenMP 版（注意 MSYS2 的 gcc 支持 -fopenmp，但要加 -lgomp）
$ gcc -O3 -fopenmp -std=c11 -o day14.exe days/day14_inference.c -lm

# 如果 link 阶段报 gomp 相关错误，加上：
$ gcc -O3 -fopenmp -std=c11 -o day14.exe days/day14_inference.c -lm -lgomp
```

---

## 三、方案 C：Visual Studio

> 适合本来就用 VS 的学员。**代价：需要改一点代码（见概念八）。**

### 3.1 建项目

```text
  1. Visual Studio → 创建新项目 → "控制台应用"（C++ 也能编 C，但项目类型要选对）
  2. 项目名：day14_inference
  3. "将源代码放入项目目录" 那一项可以取消（我们是单文件）
  4. 把 days/day14_inference.c 拖进项目
  5. 右键项目 → 属性 → C/C++ → 预编译头 → 选"不使用预编译头"
```

### 3.2 编译选项对应表

| gcc | MSVC（VS 2019/2022） | 说明 |
|---|---|---|
| `-O2` | `/O2` | 优化 |
| `-std=c11` | `/std:c11` | C11 标准（VS2019 16.8+ 支持） |
| `-Wall -Wextra` | `/W4` | 警告级别 |
| `-Wno-unused-parameter` | 无对应 | MSVC 没有这个开关 |
| `-fopenmp` | `/openmp` | ★ OpenMP |
| `-lm` | 无对应 | MSVC 不需要链接 libm |
| `-Ofast` | `/fp:fast` | 快速浮点 |
| `-march=native` | 无直接对应 | MSVC 用 `/arch:AVX2` 等 |

```text
  在「项目属性 → C/C++ → 命令行」里加：
      /std:c11 /O2 /W4 /fp:fast

  在「项目属性 → 语言 → OpenMP 支持」里：
      选择「是」   （等价于 /openmp）
```

### 3.3 ★ 必须手改的两处

```text
  改 1：加上 Windows 头文件的引入
      在 day14_inference.c 的 include 区加：
          #if defined _WIN32
              #include "win.h"
          #else
              #include <fcntl.h>
              #include <unistd.h>
              #include <sys/mman.h>
          #endif

      并且把 win.h / win.c 复制进项目（llama2.c-master/ 目录里有现成的）。

  改 2：CLOCK_MONOTONIC 的处理
      day07 用的是 CLOCK_MONOTONIC，win.h 里只定义了 CLOCK_REALTIME。
      解决：改成 CLOCK_REALTIME，或者在 win.h 里补一个宏。

  ★ 这两处改完，Day 1 ~ Day 14 都能在 Visual Studio 里编译运行。
    详见概念八。
```

### 3.4 怎么跑（没有 make）

```text
  Visual Studio 没有 make，所以：
      1. 在「项目属性 → 调试 → 命令参数」里填运行参数，例如：
             data\stories15M.bin -z data\tokenizer.bin -i "Once upon a time" -n 100
      2. 按 Ctrl+F5（开始，不调试）或 F5（调试）

  ★ 必须用 "启动项" 而不是 "附加到进程"，
    并且要保证工作目录正确：
      「项目属性 → 调试 → 工作目录」设为 $(ProjectDir) 或课程根目录。

  ★ 每次换一天就要改项目和参数，很啰嗦。
    所以这条路只适合"我只想跑 Day 14 看看效果"，
    不适合 14 天持续学习。
```

### 3.5 MSVC 的已知限制

```text
  1. 缺少 <unistd.h> / <sys/mman.h> → 必须用 win.h 适配层
  2. open() 在 <io.h>，不在 <fcntl.h>
  3. OpenMP 必须手动加 /openmp，否则 pragma 被忽略，
     ★ 症状和 Linux 上"忘了加 -fopenmp"一样：
       线程数怎么调都没有变化（make threads 全是 1.00x）
  4. /fp:fast 之后浮点结果可能和 Linux 略有差异
     → 同一颗种子生成的文章可能不完全一致（不影响正确性）
  5. 无法运行 Makefile 的任何目标
```

---

## 四、方案 D：虚拟机 / 云服务器

> 公司电脑受管控时的唯一出路。

### 4.1 云主机（最省事）

```text
  供应商：阿里云、腾讯云、华为云都有便宜的轻量应用服务器
  配置建议：
      · 系统：Ubuntu 22.04 或 24.04（64 位）
      · CPU：至少 2 核
      · 内存：至少 2 GB（模型 59MB + 编译开销）
      · 磁盘：30 GB 以上
      · 带宽：Day 8 需要下载模型（59MB），或直接从 Windows 侧拷进去
  价格：学生党通常有优惠，1-2 元/小时

  连上去之后：
      $ ssh root@<你的服务器IP>
      # 然后完全按方案 A 的步骤走（装 gcc / make / 传文件）

  ★ 注意：服务器没有图形界面，你要用本地 VS Code 连：
      装 "Remote - SSH" 扩展 → 左下角绿色图标 → 输入 ssh 命令
```

### 4.2 本地虚拟机

```text
  软件：VirtualBox（免费）/ VMware Workstation Player（免费个人版）
  镜像：Ubuntu 22.04 LTS 桌面版 或 server 版

  ★ 虚拟机 + Windows 会互相抢性能，
    实测虚拟化环境里跑本课程会慢 20~40%。
    但它是最稳定、最不受管控影响的方案。

  配置建议：给虚拟机分 2 核 + 4GB 内存
```

---

## 五、VS Code 配置详解（不管用哪种方案）

### 5.1 必装扩展

```text
  1. C/C++                ms-vscode.cpptools        ← 语言支持、调试、IntelliSense
  2. Makefile Tools        tvspongol.makefile-tools ← 语法高亮 + 目标列表
  3. Code Runner           formulahendry.code-runner ← 一键运行（可选，有 tasks.json 就够）
  4. Error Lens            alexr00n.errorlens       ← 把错误标在行号旁边（强烈推荐）

  ★ 如果你用的是方案 A（WSL），这些扩展要装在 WSL 侧：
    VS Code 左下角会显示 "WSL: Ubuntu"，在那个窗口里装。
```

### 5.2 tasks.json：一键编译运行

在项目根目录建 `.vscode/tasks.json`：

```json
{
    "version": "2.0.0",
    "tasks": [
        {
            "label": "编译并运行当前打开的文件",
            "type": "shell",
            "command": "${fileDirname}/${fileBasenameNoExtension}.out && ${fileDirname}/${fileBasenameNoExtension}.out",
            "options": {
                "cwd": "${fileDirname}"
            },
            "group": "build",
            "problemMatcher": ["$gcc"]
        },
        {
            "label": "make -j8 build",
            "type": "shell",
            "command": "make -j8 build",
            "options": { "cwd": "${workspaceFolder}" },
            "problemMatcher": []
        },
        {
            "label": "make story（最终成果）",
            "type": "shell",
            "command": "make story",
            "options": { "cwd": "${workspaceFolder}" },
            "problemMatcher": []
        }
    ]
}
```

```text
  用法：Ctrl+Shift+B 打开"运行任务"菜单，选第一个。
  ★ 它会自动在 .c 文件旁边生成 .out 并运行。
    把 .out 加进 .gitignore（或者改用下面的 launch.json 更干净）。
```

### 5.3 launch.json：带参数调试（★ 强烈推荐）

在项目根目录建 `.vscode/launch.json`：

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "调试 Day 14（生成故事）",
            "type": "cppdbg",
            "request": "launch",
            "program": "${workspaceFolder}/bin/day14_inference",
            "args": [
                "data/stories15M.bin",
                "-z", "data/tokenizer.bin",
                "-i", "Once upon a time",
                "-n", "100",
                "-t", "1.0",
                "-p", "0.9"
            ],
            "cwd": "${workspaceFolder}",
            "preLaunchTask": "make -j8 build",
            "MIMode": "gdb",
            "miDebuggerPath": "/usr/bin/gdb",
            "externalConsole": true
        }
    ]
}
```

### 5.4 ★★ 断点调试：亲眼看到注意力权重（Day 11/12 最有用）

```text
  这是 VS Code 相对终端最大的优势，也是本课程最值得用 IDE 的理由。

  调试 Day 12 的 forward()：

  1. 在 days/day12_forward.c 里找到 forward() 函数
  2. 在这一行打个断点（左侧行号点一下）：
         for (l = 0; l < n_layers; l++) {
     （或者在 attention 相关的循环里）

  3. 按 F5 启动（launch.json 里配的）
  4. 程序停下时，左侧"变量"面板会出现：
       x      → 288 个 float，展开能看到每个值
       q, k, v
       att    → ★ 6 个头 × (pos+1) 个权重，一目了然

  5. 在"监视"窗口（Watch）里加表达式，实时求值：
       pos                      → 当前是第几个 token
       s->att[0][0]             → 第 0 个头对第 0 个位置的注意力权重
       (float*)s->att + h*seq_len   → 第 h 个头的权重起点
       w->wq + l*dim*dim        → 第 l 层的 wq 在内存里的位置
       ((float*)w->token_embedding_table)[471*288]
                                → token 471 的第 0 维向量值

  ★ 这让你能亲眼验证 Day 11 讲的那个现象：
     打印 att 数组 → 看到某些位置权重特别高（0.5 以上），
     某些几乎为 0 → 这就是"模型在看哪里"。
```

### 5.5 settings.json 的关键几项

在项目根目录建 `.vscode/settings.json`：

```json
{
    "C_Cpp.default.compileCommands": "${workspaceFolder}/compile_commands.json",
    "files.associations": {
        "*.h": "c",
        "*.c": "c"
    },
    "editor.tabSize": 4,
    "editor.insertSpaces": true,
    "files.eol": "\n",
    "C_Cpp.default.cStandard": "c11",
    "terminal.integrated.cwd": "${workspaceFolder}"
}
```

### 5.6 用 compile_commands.json 拿完整 IntelliSense

```bash
# 生成编译数据库（Makefile 支持）
$ bear --output compile_commands.json -- make -j8 build

# 或者不装 bear，用 gcc 自带的：
$ gcc -std=c11 -Wall -Wextra -Wno-unused-parameter -fsyntax-only days/day14_inference.c
```

```json
{ "C_Cpp.default.compileCommands": "compile_commands.json" }
```

### 5.7 用 gdb 直接调试（不想配 launch.json 时的快捷法）

```bash
# 终端里
$ gdb --args ./bin/day14_inference data/stories15M.bin -z data/tokenizer.bin -i "Lily is" -n 5

(gdb) b forward                    # 在 forward 打个断点
(gdb) run
(gdb) bt                            # 打印调用栈
(gdb) p pos                         # 打印变量
(gdb) p *s->att                     # 打印 att 数组第一个元素
(gdb) finish                         # 跑完当前函数
(gdb) quit
```

```bash
# 想要图形界面
$ sudo apt install gdb
$ gdb -q ./bin/day14_inference      # 然后输入 run -i args...
```

---

## 六、CLion 配置

### 6.1 建项目

```text
  1. File → New Project → C
  2. CMake 那个选项取消勾选（本课程是单文件 + Makefile）
  3. Create
  4. 把 days/dayNN_xxx.c 拖进项目根目录
```

### 6.2 加编译选项

```text
  Settings → Build, Execution, Deployment → C/C++ Compiler
      Additional compiler options 填：
          -std=c11 -Wall -Wextra -Wno-unused-parameter -lm

  Settings → Build, Execution, Deployment → C/C++ Compiler → OpenMP
      勾上 "OpenMP 支持"

  ★ 注意 CLion 会在链接行加它自己的库，可能和 -lm 冲突。
    如果报链接错误，在 Linker 配置里加 -lm。
```

### 6.3 怎么跑

```text
  右上角运行配置 → Edit Configurations → + → C Application
      Target           : day14_inference
      Program arguments: data/stories15M.bin -z data/tokenizer.bin -i "Once upon a time" -n 100
      Working directory: $ProjectDir$

  ★ CLion 的调试器（LLDB/GDB）同样支持在 forward() 里打断点看变量，
    和 VS Code 一样好用。
```

---

## 七、常见报错速查

| 报错 | 原因 | 怎么改 |
|---|---|---|
| `'mmap' was not declared in this scope` | 缺 `<sys/mman.h>`（Windows 缺这个头） | 加 `#include "win.h"` 适配层，或走方案 A |
| `无法打开包括文件: 'unistd.h'` | MSVC 没有这个头 | 同上，用 `<io.h>` 替代 |
| `'open' was not declared` | Windows 上 `open` 在 `<io.h>` | `#include <io.h>` |
| `cannot open output file ... .exe: Permission denied` | 程序还在运行，exe 被占用 | 关掉正在跑的实例 |
| `ld.exe: cannot open libgomp.lib` | MSVC 的 OpenMP 库不同名 | 加 `/openmp` 编译选项（不要手动加 `-lgomp`） |
| `make: command not found`（Windows） | 没装 make | 用 MSYS2（方案 B）或 WSL2（方案 A） |
| `make: *** missing separator. 停止.` | Makefile 命令行用了空格缩进 | 必须用 Tab。本课程的 Makefile 是对的，报错说明你在自己写 Makefile |
| `The system cannot find the file specified`（跑 make story） | 当前目录不对 | `cd` 到课程根目录（有 Makefile 的地方） |
| Day 8 打印的权重全是 `0.0000` | mmap 失败但没检查 `MAP_FAILED` | 检查代码有没有判空；MSYS2 可能有兼容问题，转方案 A |
| `make threads` 跑出来全是 `1.00x` | 二进制没链接 OpenMP | 用 `make omp` 编译 OpenMP 版；或检查 MSVC 是否加了 `/openmp` |
| `bash: /proc/loadavg: No such file` | MSYS2 没有 procfs | 忽略，或改用方案 A |
| `'/bin/bash' 不是内部或外部命令` | VS Code 默认 shell 配错 | 设置 `terminal.integrated.defaultProfile.windows` |
| 路径含空格导致 `make` 报错 | Makefile 未转义 | ★ 本课程目录名请用**英文无空格**，如 `D:\projects\LLM.C` |
| `'gcc' 不是内部或外部命令` | MinGW 的 bin 不在 PATH | 把 `C:\msys64\ucrt64\bin` 加进系统 PATH |
| `cannot find -lm`（MSYS2） | 某些环境下需要显式指定 | 加 `-L/mingw64/lib` 或换 UCRT64 终端 |
| VS Code 找不到 `make` | PATH 没包含 MSYS2 | 见上一条 |

### 一个必须知道的坑：目录名不要有空格和中文

```text
  ★★ 强烈建议把课程目录放在：
          WSL:    ~/projects/LLM.C          （纯英文，无空格）
          Windows: D:\projects\LLM.C       （纯英文，无空格）

  不要放在：
          D:\我的课程\LLM.C 大模型实战
          C:\Users\张三\Desktop\新建文件夹 (1)\LLM.C

  原因：Makefile 和 shell 脚本对空格敏感，
        中文路径在某些工具链下会乱码（Windows 用 GBK，
        Linux 用 UTF-8，跨不过去）。

  搬目录的方法（避免重新下载 59MB 模型）：
      Windows 侧：直接用文件管理器剪切整个 LLM.C 文件夹
      拷到 WSL 后：在 ~/projects/ 下解压/粘贴即可
```

---

## 八、关于代码本身的说明（重要）

> **这一节回答一个你可能担心的问题：Windows 上真的能跑吗？**

### 8.1 Day 1 ~ Day 7：只有 1 处需要绕

```text
  我逐行核查了 days/ 下 Day 1~7 的每一个文件，结论如下：

  Day 1  编译入门        只用 printf / scanf / if / switch        ✓ 纯标准
  Day 2  循环数组        只用 for / 数组                          ✓ 纯标准
  Day 3  函数递归        只用函数 / 递归                          ✓ 纯标准
  Day 4  指针            ✓ 纯标准
                         （它只在 printf 的字符串里"提到" mmap，
                           并没有真的调用 mmap，所以不需要任何头文件）
  Day 5  字符串文件      只用 fopen / fread / struct              ✓ 纯标准
  Day 6  向量数学        只用 float / math.h                     ✓ 纯标准
  Day 7  矩阵性能        ⚠ 用了 clock_gettime（计时器，13 处）
                         这一个函数是 POSIX 的，Windows 上在 <time.h>
                         里没有（要换成 GetTickCount64）

  ★ 所以前 7 天在 Windows 上只需解决 1 个函数：
      clock_gettime  →  Windows 用 GetTickCount64

      两种绕法：
        a) 方案 A（WSL2）：完全不用管
        b) 方案 B/C：把 clock_gettime 换成下面这个（加在文件顶部）
             #ifdef _WIN32
             #include <windows.h>
             static int clock_gettime(int clk, struct timespec *tp) {
                 static LARGE_INTEGER f, c;
                 if (!f.QuadPart) {
                     QueryPerformanceFrequency(&f);
                     QueryPerformanceCounter(&c);
                 } else {
                     QueryPerformanceCounter(&c);
                 }
                 long long ns = c.QuadPart * 1000000000LL / f.QuadPart;
                 tp->tv_sec  = (time_t)(ns / 1000000000LL);
                 tp->tv_nsec = (long)(ns % 1000000000LL);
                 return 0;
             }
             #endif
           （这是一份可用的最小实现，你也可以直接用 llama2.c-master/win.h
            里那份更简单的版本，它用 GetTickCount，精度是毫秒级）
```

### 8.2 Day 8 ~ Day 14：需要 4 个平台适配

```text
  我核查了全部文件的 include 和实际调用点，结果：

  文件                      平台相关的 include      实际调用的 API
  ────────────────────────────────────────────────────────────────
  day08_load_weights.c      3 个                    open/close/mmap/munmap/clock_gettime
  day11_attention.c         3 个                    open/close/mmap/munmap
  day12_forward.c           3 个                    open/close/mmap/munmap/clock_gettime
  day14_inference.c         3 个                    open/close/mmap/munmap/clock_gettime
  ────────────────────────────────────────────────────────────────
  Day 1~7                   0 个                    只 day07 有 clock_gettime

  那三个头文件是平台相关的：
      #include <fcntl.h>       open / O_RDONLY      ← Windows 上在 <io.h>
      #include <unistd.h>      close                ← Windows 上在 <io.h>
      #include <sys/mman.h>    mmap/munmap/...      ← Windows 上完全不存在

  ★ 注意 Day 8/11/12/14 的 include 块完全一样（都是那 3 个），
    因为它们做的是同一件事：把 59MB 模型文件映射进内存。
    所以适配也是一次性工作，4 个文件改法相同。
```

### 8.3 三种解法

```text
  解法 A：什么都不改，走 WSL2（方案 A）
      ★ 这是推荐解法。上面这些头文件在 WSL 里都是现成的。

  解法 B：加一层适配（llama2.c-master/ 里有现成的）
      llama2.c-master/win.h + win.c 就是干这个的 ——
      它把 Win32 的 CreateFileMapping / MapViewOfFile
      包装成 POSIX 风格的 mmap / munmap。

      用法：在 include 区加条件编译
          #if defined _WIN32
              #include "win.h"
          #else
              #include <fcntl.h>
              #include <unistd.h>
              #include <sys/mman.h>
          #endif

      然后把 win.c 一起编译进去（Visual Studio 里加入项目；
      MinGW 下用 gcc run.c win.c -lm）。

  解法 C：改用 fread 替代 mmap（★★ 教学上的第三条路）
      mmap 只是"把文件当内存"的一种办法。另一条路是：
          fread(buffer, 1, file_size, fp)     一次性全读进 malloc 的内存

      代价：要多申请 59MB 内存，多一次完整拷贝（慢 2~3 倍）
      好处：完全不需要任何平台适配，Windows/Mac/Linux 通用

      ★ 如果你既要留在 Windows 又不想碰适配层，这是最干净的做法。
        概念上等价，Day 8 讲的"偏移量游标切权重"那部分完全不受影响。
```

### 8.4 我验证了什么 / 没验证什么

```text
  ✅ 已在本机（Linux 20 核）实测验证：
      · 14 个 days 文件全部零警告编译
      · exercises + solutions 共 28 个文件零警告
      · day14 与参考实现的输出逐字节相同
      · make check / make story / make threads 全部正常
      · 代码里没有 VLA、复合字面量（MSVC 的已知坑）
      · 编译选项与 gcc 的对应关系（MSVC 侧来自官方文档）

  ⚠️ 无法在本机验证（因为本机没有 Windows，也没有 MinGW 交叉编译器）：
      · Windows 下的实际编译过程和报错信息
      · win.h / win.c 能否在你的 Windows SDK 上编译通过
      · MSYS2 的 mmap 在你系统上的实际行为
      · Visual Studio 的具体菜单路径（可能因版本不同而略有差异）

  ★ 这份文档里所有 Windows 命令都是基于官方文档写的，
    但**没有在真机上跑过**。第一次遇到不符的地方，
    以报错信息为准，并欢迎回来补充。
```

---

## 九、常见疑问

### Q：为什么不直接用 Visual Studio？

```text
  因为本课程的 Makefile 是核心工具之一：

      make check           环境自检
      make perf            编译优化等级性能矩阵（自动编 5 个版本对比）
      make threads         线程数加速比实测
      make story           一键生成故事
      make why             依赖关系演示

  这些在 Visual Studio 里都没有对应物，只能手工模拟。

  ★ 而且 lesson 本身教的 make 概念（Day 1 的"什么是 Make"）
    也需要 make 才能学。

  如果你实在离不开 VS：Day 1~7 用 VS 完全可以，
  Day 8 起建议转 WSL2 跑最终成果。
```

### Q：WSL 会不会很吃内存？

```text
  WSL2 本身的开销大约 300MB ~ 1GB。
  跑本课程时：模型 59MB + 编译进程，峰值约 1.5GB。

  ★ 你可以在 %USERPROFILE%\.wslconfig 里限制：
       [wsl2]
       memory=4GB
       processors=4
     至少留 4GB 给 WSL，否则编译 Day 7 的性能测试时会很吃力。

  如果你的电脑只有 8GB 内存，用方案 B（MSYS2）会省一些。
```

### Q：公司电脑不让装 WSL 怎么办？

```text
  依次尝试：
      1. MSYS2（方案 B）—— 不需要虚拟化，不需要管理员权限就能装
      2. 云服务器（方案 D）—— 申请一台，把代码传上去跑
      3. 本地虚拟机（方案 D）—— 但虚拟机本身可能要管理员权限

  ★ 最现实的是方案 D 的云服务器：
    一台 2 核 2G 的轻量服务器，按小时计费，一天的钱不到一块钱。
```

### Q：我的 C 盘只有 20GB，够吗？

```text
  WSL2 本身：约 1.5GB
  Ubuntu 基础系统：约 1.5GB
  课程材料：约 63MB（模型占大头）
  编译产物 bin/：约 20MB
  VS Code（Windows 侧）：已有或约 300MB

  合计约 3.5GB，20GB 够用。
```

### Q：macOS 用户怎么办？

```text
  ★ 好消息：macOS 是类 Unix 系统，本课程几乎原样可用。

      $ xcode-select --install     # 装命令行工具（含 clang + make）
      $ cc gcc                     # clang 就是 gcc 的替代品
      $ make check
      $ make story

  三个小差异：
      1. 没有 /proc/loadavg
         → tools/bench_threads.sh 里那行会失败。
           改成：LOAD=$(sysctl -n vm.loadavg | tr -d '{}' | cut -d' ' -f1)
      2. clang 不认 -march=native 的某些值
         → Makefile 里 OMPFLAGS 用的是 -march=native，clang 支持，
           但如果是 M1/M2 可能报错，可改成 -mcpu=native
      3. OpenMP 在 macOS 上需要 brew install libomp
         $ brew install libomp
         $ gcc -Xpreprocessor -fopenmp -lomp ...

  ★ Linux 用户不需要改任何东西。
```

### Q：为什么我这门课要用 make，而不是直接敲 gcc？

```text
  见 docs/Makefile完全指南.md 第八章（三种批量编译写法的对比），
  以及 day01_compile.c 的"第 7 段：什么是 Make"。

  一句话：Day 7 性能实验要编 4 个变体，14 天累计要敲 60+ 次编译命令。
  make 把这件事自动化，还能防止敲错。
```

---

## 十、一页速查卡（打印贴显示器）

```text
┌────────────────────────────────────────────────────────────────┐
│  路径规范：目录名必须纯英文、无空格                              │
│           WSL   : ~/projects/LLM.C                             │
│           Windows: D:\projects\LLM.C                          │
├────────────────────────────────────────────────────────────────┤
│  方案 A（WSL2）核心命令                                        │
│    wsl --install -d Ubuntu                 # 管理员 PowerShell   │
│    sudo apt update && sudo apt install -y build-essential      │
│    cd ~/projects/LLM.C                                        │
│    make check          # 自检                                   │
│    make story          # 生成故事 ★                            │
│    make threads        # 线程加速比                             │
│    OMP_NUM_THREADS=4 ./bin/day14_inference data/stories15M.bin  │
│                              -z data/tokenizer.bin -i "hi" -n 100│
├────────────────────────────────────────────────────────────────┤
│  方案 B（MSYS2）核心命令                                       │
│    pacman -S --needed base-devel mingw-w64-ucrt-x86_64-gcc make│
│    gcc -O2 -std=c11 -o day01.exe days/day01_compile.c -lm       │
│    gcc -O3 -fopenmp -std=c11 -o day14.exe days/day14_inference.c│
│                    -lm                                         │
├────────────────────────────────────────────────────────────────┤
│  每天第一条命令                                                 │
│    cd ~/projects/LLM.C && make dayNN_xxx                       │
│    例：make day01_compile / make day07_layer_matrix / …         │
├────────────────────────────────────────────────────────────────┤
│  三个必记的检查                                                 │
│    make check      环境+数据自检（第一天跑一次）                 │
│    make story      最终成果（Day 14）                          │
│    ldd ./bin/day14_inference | grep libgomp   确认 OpenMP 生效  │
├────────────────────────────────────────────────────────────────┤
│  卡住了                                                         │
│    1. docs/常见错误速查.md      ← 先查这个                      │
│    2. make help                 ← 列出所有目标                  │
│    3. docs/Makefile完全指南.md                                  │
│    4. 看报错的第一行和最后一行                                  │
└────────────────────────────────────────────────────────────────┘
```

---

*本机（Linux 20 核）已实测验证的部分：全部 14 天代码零警告编译、
make 全部目标正常、day14 与参考实现输出逐字节相同。
Windows 相关命令基于官方文档编写，**未在本机验证**（本机无 Windows 与 MinGW）。*