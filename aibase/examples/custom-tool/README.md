# custom-tool

`main.cpp` 显式注册唯一的 `add` 工具，然后调用 `Runtime.run`。工具只做两个有限范围整数相加，确定性、无文件或进程副作用，因此 `requires_approval=false`。不注册任何产品 extensions。

```sh
AI_BASE_URL=http://127.0.0.1:8080/v1 AI_BASE_MODEL=local ./bin/custom-tool
```

终端答案与错误输出使用 JSON 引号/转义表示，避免执行模型返回的终端控制序列。

模型需要支持 OpenAI function/tool calling。连接与 key 仅取 `AI_BASE_URL`、`AI_BASE_MODEL`、`AI_BASE_API_KEY`；第一个位置参数可覆盖提示。示例不保证模型一定调用工具，但注册、验证和执行由 Runtime 完成。

通过项目构建系统把本源文件链接到 ai-base 库即可；无需增加依赖。
