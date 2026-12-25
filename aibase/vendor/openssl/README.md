# OpenSSL 源码依赖

- 版本：OpenSSL 3.5.9，3.5 LTS 分支（支持至2030-04-08）。
- 官方发布：2026-09-29，https://github.com/openssl/openssl/releases/tag/openssl-3.5.9
- 源码：openssl-3.5.9.tar.gz，https://github.com/openssl/openssl/releases/download/openssl-3.5.9/openssl-3.5.9.tar.gz
- SHA256：`603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a`，下载时与官方GitHub release asset digest核对；build-tls.sh每次使用前再次核验。
- 许可证：Apache-2.0，完整 LICENSE.txt 从同一个源包提取。源包保留全部上游材料，没有只交付来历不明的.a文件。

scripts/build-tls.sh离线解压到构建目录，用宿主指定CC/AR/RANLIB构建静态libssl/libcrypto，复制到本项目构建输出；不运行make install，不安装OpenSSL命令，不使用系统libssl-dev。

构建需要已有Perl>=5.10与make；这些不是产品运行依赖。TLS无共享模块/DSO、engine或自动配置加载；保留内置default/base provider与主流TLS/证书算法。见docs/HTTPS.md。

静态链接意味着安全补丁需重新构建/发布；固定版本不能代替后续安全维护。更新源码包时同步版本、hash、脚本/CMake依赖路径、许可和HTTPS回归，不在用户运行时自动下载。
