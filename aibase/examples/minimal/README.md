# minimal

`main.cpp` 只构造 `OpenAIModel` 和 `ModelRequest`，直接调用 `complete`。不创建 Runtime、不注册工具、不读写会话或配置。

终端答案与错误输出使用 JSON 引号/转义表示，避免执行模型返回的终端控制序列。

连接参数来自 `AI_BASE_URL`、`AI_BASE_MODEL`、`AI_BASE_API_KEY`；API key 不放在命令行。默认提示为一句问候，第一个位置参数可指定提示。

```sh
AI_BASE_URL=http://127.0.0.1:8080/v1 AI_BASE_MODEL=local ./bin/minimal-chat 'Hello'
```

通过项目构建系统把本源文件链接到 ai-base 库即可；无需增加依赖。
