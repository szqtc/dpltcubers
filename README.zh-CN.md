# dpltcubers

[English](README.md) · 简体中文

使用 DAMPE 航天器数据和事件文件中的有效时间区间（GTI）生成 livetime cube。

## 用法

从 GitHub Releases 下载与系统和处理器架构匹配的 Linux 或 macOS 压缩包，解压后运行以下命令。

```sh
./dpltcubers -s sc.fits -e events.fits -o ltcube.fits -r 6 -t 20 -p 1 -z 100 -n 8
```

航天器文件须包含 `SC_DATA` 表，并覆盖完整的 GTI 时间范围。事件文件的 `GTI` 表须含 `START`、`STOP` 和 `FD` 列。**程序会覆盖已有输出文件，请将输出和输入设为不同路径。**

| 选项 | 含义 | 默认值 |
|---|---|---|
| `-r` | HEALPix 阶数，NSIDE = 2^order | 6 |
| `-t` | 入射角分箱数 | 20 |
| `-p` | 方位角分箱数 | 1 |
| `-z` | 最大天顶角（度） | 100 |
| `-n` | 请求的工作线程数 | 1 |
| `-l` | 使用线性 cos θ 分箱 | 关闭 |

Rayon 在线程间动态分配 HEALPix 像素块。各线程共享只读的航天器和 GTI 数据，只写入自己负责的像素。进度条显示所有线程的总进度。

## 编译和测试

准备稳定版 Rust、C 编译器和 make，在仓库根目录执行以下命令，构建独立命令行程序并运行样例。

```sh
cargo build --release --locked --no-default-features --features cli --bin dpltcubers
cargo test --release --locked --no-default-features --features cli
./target/release/dpltcubers -s tests/testfiles/test_sc.fits -e tests/testfiles/test_ev.fits -o target/example.fits -r 5 -p 2 -n 4
```

默认的 `cargo build --release` 还会编译 PyO3 扩展，需要兼容的 Python 环境。发布压缩包包含独立命令行程序、中英文说明和 [MIT 许可证](LICENSE)。
