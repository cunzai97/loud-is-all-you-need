# 原生 HTTPS（自0.2.0起）

HTTPS 在 OpenAI adapter 实现，不进入通用 core，不需要代理、系统 libssl、系统证书库或旁置公开 CA 文件。TLS 代码和公开根证书嵌入静态可执行文件。

## 使用

```sh
AI_BASE_URL=https://api.example.com/v1 \
AI_BASE_MODEL=your-model \
./run.sh '你好'
```

API Key 仍由 `AI_BASE_API_KEY` 提供，不放命令行、不持久化。支持 `/v1`、`/api`、完整 `/chat/completions` URL，默认 HTTPS 端口443。

公司内网/自签 CA：

```sh
./run.sh --base-url https://ai.company.example/v1 --model your-model \
  --ca-file /path/to/company-ca.pem '你好'
# 或
AI_BASE_CA_FILE=/path/to/company-ca.pem ./run.sh ...
```

`--ca-file` 优先于环境变量；空路径显式选择内置公开根。显式 PEM **替换**公开根，不是静默合并。要同时信任多个 CA，应由宿主明确提供经过审核的完整 PEM 集合，不让模型选择信任源。

SDK：

```cpp
OpenAIConfig config;
config.base_url = "https://api.example.com/v1";
// 不设置 ca_file：使用嵌入的公开根。
// 公司 CA：config.ca_file = "/path/to/company-ca.pem";
OpenAIModel model(config);
```

三个示例也读取 `AI_BASE_CA_FILE`。CA 是连接配置，不进入模型消息或 Session。

## 默认安全策略

- 证书链、有效期和主机身份验证开启；DNS 域名使用 SNI，IP 地址检查 IP SAN。
- 最低 TLS1.2，支持 TLS1.3；RSA/ECDSA 服务端证书均有本地握手测试。
- 不提供 insecure，不把证书失败降级成HTTP；缺失/空/格式错误 CA 直接失败，不回退到另一信任库。
- 内置 Mozilla SERVER_AUTH 公开根，关闭系统 CA 加载，不让 `SSL_CERT_FILE/SSL_CERT_DIR/OPENSSL_CONF` 偷换信任源。
- 不跟随重定向，包括 HTTPS→HTTP 或另一 HTTPS 地址。拒绝 URL userinfo，不把 Key 放进 URL。
- 证书验证通过之后才发送 HTTP/Bearer。证书/域名/协议错误不作为普通瞬时网络重试目标。

CA PEM 是 Mozilla 数据转换结果，不包含全部 NSS/Firefox 额外用途/域名限制；不能宣称与浏览器验证策略完全一致。当前也不提供浏览器式联网吊销/OCSP更新、客户端证书认证、证书pinning或自动信任发现。

## 取消与 SDK 宿主

cpp-httplib 在握手阶段持有 socket mutex，普通 stop() 会等握手结束。adapter 在 socket_options 回调钉住 dup fd，watcher 通过 shutdown 同一socket身份中断握手/读取，不关闭或复用库的原fd，不并发操作SSL对象。

OpenSSL socket BIO 可能用没有 MSG_NOSIGNAL 的 write。请求线程使用RAII屏蔽SIGPIPE，覆盖握手、写入和client析构；只消费非预先pending且原来未屏蔽的本次SIGPIPE，再恢复原mask。不会给嵌入宿主全局设置SIG_IGN。独立SDK子进程回归在调用后再次raise(SIGPIPE)，确认默认策略真实恢复。

Callback.cancelled 可能在watcher线程执行，须线程安全。请求deadline与已创建socket的取消受adapter控制；系统DNS resolver本身不提供硬实时取消保证。同步JSONL仍用SIGINT中止，不因此引入后台任务或运行中并发prompt。

## 离线构建

- OpenSSL **3.5.9 LTS** 官方源码包随项目保存；每次TLS构建先核对SHA256。
- 已有Perl>=5.10和make用于开发构建；没有系统安装，不运行make install，不在线下载。
- static build使用包内musl；CMake用宿主C编译器重建同一源码，避免ABI混用。
- no-shared/no-module/no-dso/no-engine/no-legacy/no-autoload-config；default/base provider内置，不能依赖provider .so或openssl.cnf。
- 只构建libssl/libcrypto；关闭tests/apps/docs、DTLS/QUIC、压缩和TLS1.0/1.1，保留主流TLS与证书算法。
- CA以固定raw string编进adapter，checksum/source/license保留在vendor/ca。

```sh
./scripts/build.sh
./check.sh
```

静态API库手动链接需要在core/HTTP库后加 `lib/libssl.a lib/libcrypto.a -ldl -pthread`；CMake target会自动传递。TLS及根证书使CLI从HTTP-only版约1.36MiB增加到约6.11MiB，这是内置代码/数据体积，不是新的外部运行时依赖。

## 来源与更新

- OpenSSL：`vendor/openssl/README.md`、LICENSE.txt、固定源码包。3.5 LTS支持至2030-04-08，不表示某个补丁版本可一直不更新。
- 公开根：`vendor/ca/README.md`、cacert.pem、SHA256SUMS、MPL-2.0文本。当前冻结Mozilla数据日期2026-09-25。
- 后续TLS安全更新、撤销/移除根CA都要审核源码和校验文件，重新静态构建并发布；不在用户机器自动下载更新。

本次测试只用临时PKI和loopback假服务，没有调用真实模型或读取真实Key，也没有把本地证书测试说成所有公网API已实测。
