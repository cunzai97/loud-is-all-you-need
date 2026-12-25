# 嵌入的公开 CA 数据

- 来源：https://curl.se/ca/cacert.pem
- 固定日期版：https://curl.se/ca/cacert-2026-09-25.pem
- Mozilla数据日期：2026-09-25（原始头部保留）。
- SHA256：`a41b5d356aea97a529fe27e0f7316d2f9d946d75927476cf9cf1b90637d00505`，与https://curl.se/ca/cacert.pem.sha256及日期版校验文件核对。
- 121个公开根，默认用于HTTPS服务端身份认证；不是客户端证书/代码签名/邮件信任库。
- 授权：Mozilla Public License 2.0。不是curl源码许可证。旁置LICENSE.MPL-2.0是MPL正文（SPDX文本镜像https://raw.githubusercontent.com/spdx/license-list-data/main/text/MPL-2.0.txt；官方https://www.mozilla.org/MPL/2.0/）。

MPL-2.0覆盖的CA源数据就在本目录，随构建源码提供。不要因嵌入而删除许可证/来源；它不替整个独立项目选择MPL许可证。

官方说明：https://curl.se/docs/caextract.html 。转换PEM没有携带Mozilla/NSS全部额外域名/信任约束，因此不是“与Firefox完全相同的验证”。证书自身X.509扩展由TLS库验证。

scripts/embed-ca.sh验证SHA256SUMS后生成C++raw string，公开根直接在二进制中；产品无需读取本文件。显式OpenAIConfig.ca_file/--ca-file会替换内置信任根。

更新是开发/发布流程：下载官方新数据并验证hash、审阅新增和移除根、更新本目录的源数据/日期/hash说明、重新构建和回归、发布新二进制。不自动在线更新，不仅追加旧CA。
