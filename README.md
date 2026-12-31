# LLM Deploy Lab

从 Hugging Face 下载模型，在云端 GPU 上用 vLLM 启动推理服务，再通过压测找到适合业务的并发量。本文用 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 演示单卡部署。

## 1. 准备云主机

使用一台能访问 Hugging Face 的 Linux 云主机，配备一张 [vLLM 支持的 NVIDIA GPU](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)。预先安装 NVIDIA 驱动、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 curl。以下命令都在云主机上执行。

先用 `nvidia-smi` 确认系统能识别显卡，再用 uv 创建独立的 Python 环境。

```bash
nvidia-smi
uv venv "$HOME/.venvs/llm-deploy-lab" --python 3.12
source "$HOME/.venvs/llm-deploy-lab/bin/activate"
uv pip install 'vllm[bench]' huggingface_hub --torch-backend=auto
```

## 2. 下载并校验模型

将权重和分词器保存在仓库外。若云主机使用独立数据盘，可将 `MODEL_DIR` 改为数据盘上的目录。

```bash
MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DIR="$HOME/models/$MODEL_ID"
hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
hf cache verify "$MODEL_ID" --local-dir "$MODEL_DIR" --fail-on-missing-files
```

校验通过后再启动服务。需要复现实验时，给下载和校验命令都加上 `--revision`，指定同一个模型提交哈希。

## 3. 启动并验证服务

在同一终端执行以下命令。服务只监听云主机本机，无需向公网开放 8000 端口。`--max-model-len` 限制单次请求的输入和输出总长度，单位为 token，即模型处理文本的基本单元。

```bash
vllm serve "$MODEL_DIR" \
  --served-model-name qwen-lab \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --max-num-seqs 8
```

保持服务运行。在同一台云主机上另开一个终端，等服务启动完成后发送请求。

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen-lab",
    "messages": [{"role": "user", "content": "用一句话解释什么是推理吞吐量。"}],
    "max_tokens": 128
  }'
```

响应中的 `choices[0].message.content` 应包含模型生成的回答。

## 4. 测试并发对延迟和吞吐量的影响

在第二个终端运行压测。若修改过模型目录，请同步修改 `--tokenizer` 的路径。

```bash
source "$HOME/.venvs/llm-deploy-lab/bin/activate"
vllm bench serve \
  --backend openai-chat --endpoint /v1/chat/completions \
  --model qwen-lab --tokenizer "$HOME/models/Qwen/Qwen2.5-1.5B-Instruct" \
  --dataset-name random --random-input-len 512 --random-output-len 128 \
  --num-prompts 100 --max-concurrency 1 --seed 42
```

先预热一次，再将客户端并发上限 `--max-concurrency` 依次设为 1、4、8。保持模型、显卡和请求长度不变，记录每轮的成功请求数、首个 token 等待时间（TTFT）、每秒输出 token 数和显存占用。

| 观察结果 | 下一步实验 |
| --- | --- |
| 并发增加后，每秒输出量提高，首个 token 等待时间仍可接受 | 保留该并发量，用真实业务的输入长度复测 |
| 吞吐量几乎不变，等待时间明显增加 | 回到上一档并发，减少请求排队 |
| 长请求与短请求混跑时显存紧张 | 将服务端每轮最多处理的序列数 `--max-num-seqs` 从 8 降到 4，重启服务后用相同负载复测 |

在线对话优先满足首个 token 的等待时间要求，再从符合要求的配置中选择吞吐量最高的一组。随机输入适合比较配置，实际容量需要用业务样本验证。

## 参考文档

- [Hugging Face CLI 下载与校验](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
- [vLLM 快速入门](https://docs.vllm.ai/en/stable/getting_started/quickstart/)
- [vLLM 服务参数](https://docs.vllm.ai/en/stable/cli/serve/)
- [vLLM 在线压测参数](https://docs.vllm.ai/en/stable/cli/bench/serve/)
