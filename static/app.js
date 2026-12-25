const $ = (s) => document.querySelector(s);
const stateNames = {idle:"待命",listening:"正在听",transcribing:"正在识别",thinking:"正在思考",speaking:"正在说话"};
let socket, context, source, processor, stream, listening = false, currentAssistant = null;
let audioQueue = [], playing = false;
const latency = {asr:"—", llm:"—", tts:"—"};
let previewUrl = null;
let ttsTestUrl = null;
let settingsCache = null;
let allowBargeIn = false;
let micSuppressedUntil = 0;

function setEngineState(dotSelector, statusSelector, ready, text) {
  const dot = $(dotSelector);
  dot.classList.toggle("live", ready);
  $(statusSelector).textContent = text;
}

function renderSpeechHealth(data) {
  const deviceName = data.speech_device === "cpu" ? "CPU" : "CUDA / V100";
  setEngineState(
    "#llmDot",
    "#llmStatus",
    Boolean(data.llm),
    data.llm ? "外部 API 已连接" : "请在设置中填写 API 地址、Key 和模型名"
  );
  $("#ttsName").textContent = data.tts_model || "TTS";
  setEngineState(
    "#asrDot",
    "#asrStatus",
    Boolean(data.asr_service_ready),
    data.asr_service_ready ? `${deviceName} · 工作进程已就绪` : "ASR 服务未启动或仍在加载"
  );
  const ttsReady = Boolean(data.tts_service_ready && data.tts_model_available && data.voice_reference_ready);
  const ttsText = !data.tts_service_ready
    ? `${data.tts_model} 工作进程未启动`
    : !data.tts_model_available
    ? "TTS 模型尚未安装"
    : data.voice_reference_ready
      ? (data.tts_loaded ? `${deviceName} · 模型与参考音频已加载` : `${deviceName} · 首次使用时加载`)
      : "模型已安装 · 等待导入参考音频";
  setEngineState("#ttsDot", "#ttsStatus", ttsReady, ttsText);
  if (!$("#cloneState").classList.contains("busy")) {
    if (data.voice_reference_ready) setCloneState("已导入 / READY", true);
    else if (data.tts_model_available) setCloneState("缺少参考音频");
    else setCloneState("TTS 模型未安装");
  }
}

async function refreshSpeechHealth() {
  try {
    const response = await fetch("/api/health");
    if (response.ok) renderSpeechHealth(await response.json());
  } catch (_) {}
}

function setCloneState(text, ready=false, busy=false) {
  const clone = $("#cloneState");
  clone.textContent = text;
  clone.classList.toggle("ready", ready);
  clone.classList.toggle("busy", busy);
}

function showEmotion(name) {
  const tag = $("#emotionTag");
  tag.textContent = `语气 · ${name}`;
  tag.classList.add("show");
}

function setState(value) {
  $("#state").textContent = stateNames[value] || value;
  if (value !== "speaking") { $("#emotionTag").classList.remove("show"); }
  $("#stateDot").style.background = value === "idle" ? "#63d68a" : value === "speaking" ? "#ffb45e" : "#f2b950";
  $("#stateDot").style.boxShadow = `0 0 10px ${value === "idle" ? "rgba(99,214,138,.7)" : value === "speaking" ? "rgba(255,180,94,.7)" : "rgba(242,185,80,.7)"}`;
}

function metric() { $("#metrics").textContent = `ASR ${latency.asr} · LLM ${latency.llm} · TTS ${latency.tts}`; }

function addMessage(role, text="", ms=0) {
  $(".empty")?.remove();
  const el = document.createElement("div");
  el.className = `message ${role}`;
  const label = role === "user" ? "你" : "小鱼";
  el.innerHTML = `<div class="avatar">${role === "user" ? "你" : "🐾"}</div><div class="bubble"><div class="meta"><span class="role">${label}</span><small></small></div><div class="text"></div></div>`;
  el.querySelector(".text").textContent = text;
  if (ms) el.querySelector("small").textContent = ms + "ms";
  $("#messages").appendChild(el);
  $("#messages").scrollTop = $("#messages").scrollHeight;
  return el;
}

function socketUrl() {
  // 默认连当前页面所在端口（旧主进程 8765）；
  // 开发期可用 ?ws_port=8769 把前端接到 pipecat bot 上。
  const override = new URLSearchParams(location.search).get("ws_port");
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${location.hostname}:${override || location.port || 80}/ws`;
}

function connect() {
  socket = new WebSocket(socketUrl());
  socket.onopen = () => setState("idle");
  socket.onclose = () => { setState("连接断开，正在重试"); setTimeout(connect, 1500); };
  socket.onmessage = async (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "state") setState(msg.value);
    if (msg.type === "level") $("#meter").style.width = `${Math.round(msg.value*100)}%`;
    if (msg.type === "transcript") { latency.asr = msg.latency_ms ? msg.latency_ms+"ms" : "—"; metric(); addMessage("user",msg.text,msg.latency_ms); currentAssistant=null; }
    if (msg.type === "assistant_delta") { if (!currentAssistant) currentAssistant=addMessage("assistant"); currentAssistant.querySelector(".text").textContent += msg.text; $("#messages").scrollTop=$("#messages").scrollHeight; }
    if (msg.type === "assistant_done") { latency.llm=msg.latency_ms+"ms"; metric(); currentAssistant=null; }
    if (msg.type === "audio") { latency.tts=msg.latency_ms+"ms"; metric(); if (msg.emotion) showEmotion(msg.emotion); audioQueue.push(msg.data); playNext(); }
    if (msg.type === "stop_audio") stopAudio();
    if (msg.type === "error") { addMessage("assistant",`错误：${msg.message}`); currentAssistant=null; }
    if (msg.type === "hello") {
      allowBargeIn = Boolean(msg.allow_barge_in);
      refreshSpeechHealth();
    }
  };
}

function downsample(input, fromRate, toRate=16000) {
  if (fromRate === toRate) return input;
  const ratio = fromRate/toRate, length = Math.round(input.length/ratio), output = new Float32Array(length);
  for (let i=0;i<length;i++) { const start=Math.round(i*ratio), end=Math.round((i+1)*ratio); let sum=0; for(let j=start;j<end&&j<input.length;j++) sum+=input[j]; output[i]=sum/Math.max(1,end-start); }
  return output;
}

function toPCM16(float32) { const out=new Int16Array(float32.length); for(let i=0;i<float32.length;i++) out[i]=Math.max(-1,Math.min(1,float32[i]))*32767; return out.buffer; }

async function startMic() {
  stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
  context = new AudioContext(); source=context.createMediaStreamSource(stream); processor=context.createScriptProcessor(4096,1,1);
  processor.onaudioprocess = e => {
    if (socket.readyState !== 1) return;
    if (!allowBargeIn && (playing || performance.now() < micSuppressedUntil)) return;
    socket.send(toPCM16(downsample(e.inputBuffer.getChannelData(0),context.sampleRate)));
  };
  source.connect(processor); processor.connect(context.destination); listening=true; $("#mic").classList.add("active"); $("#mic small").textContent="STOP"; setState("listening");
}

function stopMic() { processor?.disconnect(); source?.disconnect(); stream?.getTracks().forEach(t=>t.stop()); context?.close(); listening=false; $("#mic").classList.remove("active"); $("#mic small").textContent="START"; setState("idle"); }

function notifyPlayback(type) {
  if (socket?.readyState === 1) socket.send(JSON.stringify({type}));
}

function finishPlayback() {
  playing = false;
  window.currentAudio = null;
  micSuppressedUntil = performance.now() + 450;
  if (!allowBargeIn) notifyPlayback("playback_end");
}

async function playQueuedAudio() {
  if (!audioQueue.length) { finishPlayback(); return; }
  const data = audioQueue.shift();
  const audio = new Audio(`data:audio/wav;base64,${data}`);
  window.currentAudio = audio;
  audio.onended = () => playQueuedAudio();
  audio.onerror = () => playQueuedAudio();
  try { await audio.play(); } catch (_) { playQueuedAudio(); }
}

function playNext() {
  if (playing || !audioQueue.length) return;
  playing = true;
  if (!allowBargeIn) notifyPlayback("playback_start");
  playQueuedAudio();
}

function stopAudio() {
  const wasPlaying = playing;
  audioQueue = [];
  if (window.currentAudio) {
    window.currentAudio.onended = null;
    window.currentAudio.onerror = null;
    window.currentAudio.pause();
    window.currentAudio.currentTime = 0;
  }
  if (wasPlaying) finishPlayback();
}

async function browserAudioToWav(file) {
  const audioContext = new AudioContext();
  try {
    const decoded = await audioContext.decodeAudioData(await file.arrayBuffer());
    const mono = new Float32Array(decoded.length);
    for (let channel=0; channel<decoded.numberOfChannels; channel++) {
      const source = decoded.getChannelData(channel);
      for (let i=0; i<mono.length; i++) mono[i] += source[i] / decoded.numberOfChannels;
    }
    const buffer = new ArrayBuffer(44 + mono.length * 2), view = new DataView(buffer);
    const write = (offset, text) => [...text].forEach((char,index)=>view.setUint8(offset+index,char.charCodeAt(0)));
    write(0,"RIFF"); view.setUint32(4,36+mono.length*2,true); write(8,"WAVE"); write(12,"fmt ");
    view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
    view.setUint32(24,decoded.sampleRate,true); view.setUint32(28,decoded.sampleRate*2,true);
    view.setUint16(32,2,true); view.setUint16(34,16,true); write(36,"data"); view.setUint32(40,mono.length*2,true);
    for (let i=0; i<mono.length; i++) view.setInt16(44+i*2,Math.max(-1,Math.min(1,mono[i]))*32767,true);
    return new File([buffer], `${file.name.replace(/\.[^.]+$/,"")}.wav`, {type:"audio/wav"});
  } finally { await audioContext.close(); }
}

$("#mic").onclick = async () => { try { listening ? stopMic() : await startMic(); } catch(e) { addMessage("assistant",`无法打开麦克风：${e.message}`); } };
$("#textForm").onsubmit = e => { e.preventDefault(); const input=$("#textInput"); const text=input.value.trim(); if(text&&socket.readyState===1){socket.send(JSON.stringify({type:"text",text}));input.value="";} };
$("#clear").onclick = () => { socket.send(JSON.stringify({type:"clear"})); $("#messages").innerHTML='<div class="empty">对话记录将出现在这里</div>'; stopAudio(); };

$("#refAudio").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  $("#audioName").textContent = file.name;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $("#audioPreview").src = previewUrl;
  $("#audioPreview").hidden = false;
  setCloneState("正在保存…", false, true);
  $("#cloneHint").textContent = "正在解码并转换为通用 WAV，不运行音色提取。";
  const form = new FormData();
  try {
    const uploadFile = await browserAudioToWav(file);
    form.append("audio", uploadFile);
    const response = await fetch("/api/voice-reference", {method:"POST", body:form});
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "导入失败");
    setCloneState("已导入 / READY", true);
    await refreshSpeechHealth();
    $("#cloneHint").textContent = `已从 ${file.name} 转换并保存 · ${result.duration_seconds} 秒 · 仅在本机`;
  } catch (error) {
    setCloneState("导入失败");
    $("#cloneHint").textContent = error.message;
  }
};

fetch("/api/voice-reference").then(response => response.json()).then(result => {
  if (!result.ready) return;
  setCloneState("已导入 / READY", true);
  if (result.source_name) $("#audioName").textContent = result.source_name;
  if (result.duration_seconds) $("#cloneHint").textContent = `本地参考音频 · ${result.duration_seconds} 秒 · 重启后自动恢复`;
}).catch(() => {});

async function api(url, options={}) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || "请求失败");
  return result;
}

async function loadSettings() {
  settingsCache = await api("/api/settings");
  $("#llmBaseUrl").value = settingsCache.llm.base_url || "";
  $("#llmApiKey").value = "";
  $("#llmApiKey").placeholder = settingsCache.llm.has_api_key ? "已保存密钥；留空不修改" : "sk-…";
  $("#llmModel").value = settingsCache.llm.model || "";
  $("#systemPrompt").value = settingsCache.llm.system_prompt || "";
  updateSystemPromptCount();
  $("#ttsEngine").value = settingsCache.models.tts_engine || "qwen3";
  $("#ttsInstruction").value = settingsCache.models.tts_instruction || "";
  $("#speechDevice").value = settingsCache.models.speech_device || "cuda";
  $("#allowBargeIn").checked = Boolean(settingsCache.models.allow_barge_in);
  allowBargeIn = $("#allowBargeIn").checked;
  renderTtsEngineHint();
  $("#modelDirectory").value = settingsCache.models.directory || "";
  $("#downloadSource").value = settingsCache.models.download_source || "modelscope";
  $("#modelMirror").value = settingsCache.models.mirror || "";
  $("#memoryEnabled").checked = Boolean(settingsCache.memory.enabled);
  $("#memoryLimit").value = settingsCache.memory.recall_limit || 4;
  await Promise.all([loadModels(), loadMemory()]);
}

async function loadModels() {
  const data = await api("/api/models");
  const sourceName = (settingsCache?.models?.download_source || "modelscope") === "modelscope" ? "MODELSCOPE" : "HUGGING FACE";
  const engine = settingsCache?.models?.tts_engine || "qwen3";
  const selectedModel = engine === "indextts2_5"
    ? "tts-indextts-2.5"
    : engine === "cosyvoice3"
      ? "tts-cosyvoice3-0.5b"
      : "tts-qwen3-1.7b-base";
  $("#modelList").innerHTML = data.items.map(item => `<article class="${item.id===selectedModel?"selected":""}"><div><b>${item.name}</b><small>${item.kind.toUpperCase()} · ${item.size_gb} GB · ${sourceName}${item.id===selectedModel?" · SELECTED":""}</small></div><button data-model="${item.id}" ${item.installed||item.status==="downloading"?"disabled":""}>${item.status==="downloading"?"下载中…":item.installed?"已安装":"下载"}</button>${item.error?`<em>${item.error}</em>`:""}</article>`).join("");
  document.querySelectorAll("[data-model]").forEach(button => button.onclick = async () => {
    button.disabled=true; button.textContent="下载中…";
    await api("/api/models/download",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:button.dataset.model})});
    setTimeout(loadModels,1500);
  });
  if (data.items.some(item => item.status === "downloading")) setTimeout(loadModels, 2000);
}

function renderTtsEngineHint() {
  const engine = $("#ttsEngine").value;
  const cpuSelected = $("#speechDevice").value === "cpu";
  $("#ttsEngineHint").textContent = engine === "indextts2_5"
    ? `情绪优先 · IndexTTS-2.5 · ${cpuSelected ? "CPU FP32，会明显慢于实时速度" : "V100 使用 GPT FP16 + S2Mel FP16 编译加速"} · 自动结合回复内容与情绪指令。`
    : engine === "cosyvoice3"
      ? `实时优先 · 0.5B · ${cpuSelected ? "CPU 不适合实时使用" : "V100 FP16"} · 支持声音克隆与情绪/语速指令。`
      : `高质量 1.7B · Qwen3-TTS 使用 ${cpuSelected ? "CPU FP32" : "CUDA FP16"}；所有引擎共用参考音频。`;
}

function updateSystemPromptCount() {
  $("#systemPromptCount").textContent = $("#systemPrompt").value.length;
}

async function saveSpeechSettings() {
  const result = await api("/api/settings", {method:"PUT", headers:{"Content-Type":"application/json"}, body:JSON.stringify({models:{directory:$("#modelDirectory").value.trim(), download_source:$("#downloadSource").value, mirror:$("#modelMirror").value.trim(), tts_engine:$("#ttsEngine").value, tts_instruction:$("#ttsInstruction").value.trim(), speech_device:$("#speechDevice").value, allow_barge_in:$("#allowBargeIn").checked}})});
  settingsCache = result;
  allowBargeIn = Boolean(result.models.allow_barge_in);
  $("#speechSettingsHint").textContent = "语音设置已应用；旧 TTS 已卸载。";
  await Promise.all([loadModels(), refreshSpeechHealth()]);
}

$("#ttsEngine").onchange = renderTtsEngineHint;
$("#speechDevice").onchange = renderTtsEngineHint;
$("#systemPrompt").oninput = updateSystemPromptCount;
$("#saveSpeechSettings").onclick = async () => {
  try { await saveSpeechSettings(); }
  catch (error) { $("#speechSettingsHint").textContent = error.message; }
};
$("#testTts").onclick = async () => {
  const button = $("#testTts");
  const text = $("#ttsTestText").value.trim();
  if (!text) return;
  button.disabled = true;
  button.textContent = "生成中…";
  $("#ttsTestHint").textContent = "首次使用需要加载模型，请稍候";
  try {
    if (settingsCache?.models?.tts_engine !== $("#ttsEngine").value) await saveSpeechSettings();
    const started = performance.now();
    const response = await fetch("/api/tts/synthesize", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({text})});
    if (!response.ok) {
      const result = await response.json();
      throw new Error(result.detail || "试听生成失败");
    }
    if (ttsTestUrl) URL.revokeObjectURL(ttsTestUrl);
    ttsTestUrl = URL.createObjectURL(await response.blob());
    const audio = $("#ttsTestAudio");
    audio.src = ttsTestUrl;
    audio.hidden = false;
    $("#ttsTestHint").textContent = `${$("#ttsEngine").selectedOptions[0].textContent.split(" · ")[0]} · ${Math.round(performance.now()-started)}ms`;
    await audio.play();
    await refreshSpeechHealth();
  } catch (error) {
    $("#ttsTestHint").textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = "生成试听";
  }
};

async function loadMemory() {
  const data = await api("/api/memory?limit=12");
  $("#memoryCount").textContent = data.count;
  $("#memoryList").innerHTML = data.items.map(item=>`<p><b>${item.user}</b><span>${item.assistant}</span></p>`).join("") || "<small>还没有长期记忆</small>";
}

$("#openSettings").onclick = async () => { $("#settingsDialog").showModal(); try { await loadSettings(); } catch(e) { $("#settingsHint").textContent=e.message; } };
$("#saveSettings").onclick = async () => {
  try {
    await api("/api/settings",{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({llm:{base_url:$("#llmBaseUrl").value.trim(),api_key:$("#llmApiKey").value.trim(),model:$("#llmModel").value.trim(),system_prompt:$("#systemPrompt").value},models:{directory:$("#modelDirectory").value.trim(),download_source:$("#downloadSource").value,mirror:$("#modelMirror").value.trim(),tts_engine:$("#ttsEngine").value,tts_instruction:$("#ttsInstruction").value.trim(),speech_device:$("#speechDevice").value,allow_barge_in:$("#allowBargeIn").checked},memory:{enabled:$("#memoryEnabled").checked,recall_limit:Number($("#memoryLimit").value)}})});
    $("#settingsHint").textContent="设置已保存，即时生效。"; await loadSettings();
    await refreshSpeechHealth();
  } catch(e) { $("#settingsHint").textContent=e.message; }
};
$("#testLlm").onclick = async () => { try { $("#settingsHint").textContent="正在测试…"; const r=await api("/api/settings/test-llm",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({llm:{base_url:$("#llmBaseUrl").value.trim(),api_key:$("#llmApiKey").value.trim(),model:$("#llmModel").value.trim()}})}); $("#settingsHint").textContent=`连接成功 · ${r.model} · ${r.latency_ms}ms`; } catch(e) { $("#settingsHint").textContent=e.message; } };
$("#clearMemory").onclick = async () => { if(!confirm("确定清空全部长期记忆？此操作不可撤销。")) return; await api("/api/memory",{method:"DELETE"}); await loadMemory(); };

connect(); metric(); refreshSpeechHealth(); setInterval(refreshSpeechHealth, 5000);
