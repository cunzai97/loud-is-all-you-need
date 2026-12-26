"""Configuration-only validation: no downloads, model loading or network access."""

from __future__ import annotations
import json
from pathlib import Path
from urllib.parse import urlsplit
import unicodedata


def safetensor_header(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        n = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= n <= 16 * 1024**2 or n + 8 >= size:
            raise ValueError("权重头部缺失或文件不完整：" + path.name)
        try:
            header = json.loads(f.read(n))
        except (ValueError, UnicodeError, RecursionError):
            raise ValueError("权重头部无效：" + path.name) from None
    if not isinstance(header, dict):
        raise ValueError("权重头部无效")
    ranges = []
    keys = set()
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if (
            not isinstance(meta, dict)
            or not isinstance(meta.get("dtype"), str)
            or not isinstance(meta.get("shape"), list)
        ):
            raise ValueError("权重张量元数据无效")
        a = meta.get("data_offsets")
        if (
            not isinstance(a, list)
            or len(a) != 2
            or any(type(x) is not int for x in a)
            or not 0 <= a[0] <= a[1] <= size - 8 - n
        ):
            raise ValueError("权重文件被截断或偏移无效：" + path.name)
        ranges.append(tuple(a))
        keys.add(name)
    cursor = 0
    for a, b in sorted(ranges):
        if a != cursor:
            raise ValueError("权重文件张量不连续：" + path.name)
        cursor = b
    if not keys or cursor != size - 8 - n:
        raise ValueError("权重文件不完整：" + path.name)
    return keys


def local_asr_directory(value, expected=None, *, details=False):
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError("请选择已完整下载的 Qwen3-ASR 本地模型目录")

    def small_json(name):
        p = path / name
        if not p.is_file() or p.stat().st_size > 8 * 1024**2:
            raise ValueError(f"模型缺少或无法校验 {name}")
        try:
            return json.loads(p.read_text("utf8"))
        except (OSError, ValueError, UnicodeError):
            raise ValueError(f"无法读取 {name}") from None

    cfg = small_json("config.json")
    if (
        not isinstance(cfg, dict)
        or cfg.get("model_type") != "qwen3_asr"
        or "Qwen3ASRForConditionalGeneration" not in cfg.get("architectures", [])
    ):
        raise ValueError("仅支持 Qwen3-ASR 0.6B/1.7B 的 Transformers HF 格式")
    audio = cfg.get("audio_config", {})
    text = cfg.get("text_config", {})
    if not isinstance(audio, dict) or not isinstance(text, dict):
        raise ValueError("模型配置结构无效")
    sig = (audio.get("d_model"), audio.get("encoder_layers"), text.get("hidden_size"))
    variant = {(896, 18, 1024): "0.6B", (1024, 24, 2048): "1.7B"}.get(sig)
    if not variant:
        raise ValueError("模型结构不是首发支持的 0.6B 或 1.7B")
    if expected and expected != variant:
        raise ValueError(f"目录实际是 Qwen3-ASR {variant}，请选择对应型号")
    for name in ("tokenizer_config.json",):
        small_json(name)
    processor = next(
        (
            n
            for n in ("processor_config.json", "preprocessor_config.json")
            if (path / n).is_file()
        ),
        None,
    )
    if not processor:
        raise ValueError("缺少 processor/preprocessor 配置")
    small_json(processor)
    if not any(
        (path / n).is_file() and (path / n).stat().st_size > 0
        for n in ("tokenizer.json", "vocab.json", "tokenizer.model")
    ):
        raise ValueError("缺少 tokenizer 文件")
    index = path / "model.safetensors.index.json"
    weights = []
    mapping = None
    if index.is_file():
        payload = small_json(index.name)
        mapping = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("权重索引无效")
        if any(not isinstance(v, str) for v in mapping.values()):
            raise ValueError("权重索引无效")
        for name in set(mapping.values()):
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise ValueError("权重索引包含不安全文件名")
            weights.append(path / name)
    elif (path / "model.safetensors").is_file():
        weights = [path / "model.safetensors"]
    if not weights or any(not p.is_file() or p.stat().st_size == 0 for p in weights):
        raise ValueError("缺少完整 safetensors 权重文件；不会自动下载")
    present = {p.name: safetensor_header(p) for p in weights}
    if mapping is not None and any(
        k not in present.get(name, set()) for k, name in mapping.items()
    ):
        raise ValueError("分片权重与索引不一致")
    if details:
        return str(path), variant, sum(p.stat().st_size for p in weights)
    return str(path)


def loopback(address):
    try:
        return urlsplit(address).hostname in {"127.0.0.1", "localhost", "::1"}
    except ValueError:
        return False


def endpoint_url(text):
    if (
        not isinstance(text, str)
        or len(text) > 512
        or any(c.isspace() or unicodedata.category(c).startswith("C") for c in text)
    ):
        raise ValueError("服务地址格式无效")
    try:
        u = urlsplit(text)
        _port = u.port
    except ValueError:
        raise ValueError("服务地址或端口无效") from None
    if (
        u.scheme not in ("http", "https")
        or not u.hostname
        or u.username
        or u.password
        or u.query
        or u.fragment
    ):
        raise ValueError(
            "请输入不含用户名、密钥、查询参数的 HTTP(S) API 基地址，例如 http://127.0.0.1:8080/v1"
        )
    if u.scheme != "https" and not loopback(text):
        raise ValueError("非本机回环的服务请使用 HTTPS，以免明文发送转写及密钥")
    return text.rstrip("/")


def build_route(
    original,
    inherited,
    *,
    name,
    address,
    model,
    enabled,
    new_key="",
    clear_key=False,
    new=False,
    consent=False,
):
    """Preserve unknown fields; never carry credentials to a changed origin."""
    route = dict(original)
    effective = dict(inherited) | route
    base = endpoint_url(address.strip())
    name = name.strip()
    model = model.strip()
    for text in (name, model, new_key):
        if len(text) > 4096 or any(
            unicodedata.category(c).startswith("C") for c in text
        ):
            raise ValueError("名称、模型或密钥包含无效字符")
    # Identity can be blank (automatic /models resolution), just as before.
    route.update(name=name, base_url=base, model=model, enabled=bool(enabled))
    moved = base != str(effective.get("base_url", "")).rstrip("/")
    activating = bool(enabled) and not original.get("enabled", True)
    if enabled and (new or moved or activating) and not consent:
        raise ValueError("请先确认允许该服务接收语音转写文本")
    if consent or (not moved and original.get("allow_text_forwarding")):
        route["allow_text_forwarding"] = True
    elif moved or new:
        route["allow_text_forwarding"] = False
    if moved or new or clear_key or new_key:
        route.update(api_key="", api_key_env="", api_key_file="")
        if new_key:
            route["api_key"] = new_key
    return route
