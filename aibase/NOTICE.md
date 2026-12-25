# 来源、授权与交付边界

## 本项目与原项目

本项目按原项目所有者的要求，在独立目录构建。通用接口及运行循环重新实现，HTTP/SSE处理参考原项目；三个IC算法和原有IC Skills从 `ic-design-agent-offline` 抽取。原项目的 `licenses/panyu-create-in-cansemi` 只含作者标识 `panyu`，没有可据以宣布整个新项目为 MIT/Apache 的许可证。

**本次没有替原作者选择新的开源许可证。**如需对外发布，请先明确本项目及原有代码的授权、归属和公司内部材料的发布范围。README使用“基座”描述技术定位，不代表已获得公开分发授权。

## 源码依赖

- nlohmann/json 3.12.0：MIT，版权及 SPDX 标识保留在头文件；许可证见 `vendor/nlohmann/LICENSE.MIT`，来源 `https://github.com/nlohmann/json/blob/v3.12.0/LICENSE.MIT`。
- cpp-httplib：从原项目 vendor 原样复制，MIT，见 `vendor/cpp-httplib/LICENSE`。

- OpenSSL 3.5.9：Apache-2.0，固定官方源包、hash和 LICENSE.txt 在 `vendor/openssl/`；仅静态构建，无系统安装或运行时共享模块。
- Mozilla公开CA数据（curl转换，2026-09-25）：MPL-2.0，源PEM/hash/许可和来源记录在 `vendor/ca/`；随静态二进制嵌入，不替整个项目选择新的开源许可证。

没有增加运行时下载、外部模型 SDK 或遥测客户端。

## 离线构建工具链

`toolchain/` 原样复制原项目所附 x86_64-linux-musl GCC 11.2.1 工具链，供本机断网重建；不是新安装的软件，也不是可执行程序的外部运行依赖。

这份原工具链目录未发现完整的分发许可文本或对应源码包。本次未补造工具链出处/许可证。**对外再分发开发包或二进制前，应核对 GCC/binutils/musl/libstdc++ 等构建与链接组件的许可义务，补齐许可证、适用的源码提供方式和来源记录。**静态链接不消除第三方许可义务。

## 不迁移的内容

未复制原项目 provider.json、API Key、Session、Web、预编译旧Agent、Multica产品、模型或私有运行数据。三个IC Skills是显式的领域示例，不属于默认system prompt。
